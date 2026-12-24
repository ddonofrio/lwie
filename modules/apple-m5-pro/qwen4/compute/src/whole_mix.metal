// A whole mix in one dispatch. whole_mix.rs puts the functions of stream_mix.metal
// before it, once for each half: `down` and `up` are namespaces with macros of
// their own.
//
// The groups of the dispatch come in three stages: the scales, which can first add
// the output of the last block into the streams, the first half and the second.
// Without the stage of the scales (GIVEN 0) each group of the first half computes
// them. A group waits for the whole stage before its own, not for a barrier. So the
// second half starts beside the last groups of the first, with no gap between two
// dispatches.
//
// The marks are those of lwie_expert_pass. `states` holds the parts of each stage
// that have ended, an unused cell and a mark for each part of the two halves. A part
// polls its mark a bounded number of times. If it is not READY, the part leaves its
// work to the group that ends the stage before, which sees LEFT when it sets the
// mark. So a mix ends however the device orders the groups. `states` starts at zero,
// and the group that ends the last stage puts it back.
//
//   GIVEN      1 has the stage of the scales
//   UP_MATRIX  1 the second half multiplies in the matrix units
//   PRELOAD    1 the groups of the second half read their weights before they wait,
//                which brings them into the caches

constant constexpr uint READY = 1, LEFT = 2, POLLS = 4096;
constant constexpr uint COUNTS = 4, UNUSED = 3;  // `states` before the marks
constant constexpr uint GROUP_THREADS = down_half::THREADS;
// The parts of a stage: 65 for groups of 4 outputs.
constant constexpr uint MOST_PARTS = 65;

typedef down_half::Squares Squares;

struct Stages {
    down_half::Shape down;
    up_half::Shape up;
    uint scales, downs, ups;  // groups of each stage
    uint adds;                // 1 adds `branch` into the streams
};

// Counts a part that ended. True in every thread of the group that ends the stage.
inline bool ends(device atomic_uint *count, uint parts, threadgroup uint &ended, uint thread_index) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (thread_index == 0) ended = atomic_fetch_add_explicit(count, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool last = ended == parts - 1;
    if (last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return last;
}

// Lets the parts of a stage go. The ones that did not wait stay LEFT in `mine`.
inline void release(device atomic_uint *marks, uint parts, threadgroup uint *mine, uint thread_index) {
    for (uint i = thread_index; i < parts; i += GROUP_THREADS) mine[i] = atomic_exchange_explicit(marks + i, READY, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Waits for the stage before. False if the part stays with the group that ends it.
inline bool ready(device atomic_uint *mark, threadgroup uint &mine, uint thread_index) {
    if (thread_index == 0) {
        uint state = 0;
        for (uint poll = 0; poll < POLLS && state != READY; ++poll) state = atomic_load_explicit(mark, memory_order_relaxed);
        if (state != READY) state = atomic_exchange_explicit(mark, LEFT, memory_order_relaxed);
        mine = state;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool own = mine == READY;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return own;
}

#if PRELOAD
// Reads a word of each 64 bytes of a group's weights. Its store never runs in
// practice and changes nothing, but the compiler has to keep the reads for it.
inline void preload(device const uchar *matrix, device atomic_uint *unused, uint group, uint thread_index) {
    constexpr uint OWN = UP_MATRIX ? 32 : GROUP_THREADS / 4, BYTES = OWN * up_half::BLOCK, LINES = BYTES / 64;
    uint seen = 0;
    for (uint i = thread_index; i < 4 * LINES; i += GROUP_THREADS) {
        const uint first = (i / LINES * up_half::WIDTH + group * OWN) * up_half::BLOCK;
        seen ^= *(device const uint *)(matrix + first + i % LINES * 64);
    }
    if (seen == 0x9e3779b9u) atomic_store_explicit(unused, 0u, memory_order_relaxed);
}
#endif

kernel void lwie_whole_mix(device const uchar *down [[buffer(0)]],
                           device const uchar *up [[buffer(1)]],
                           device const float *norm [[buffer(2)]],
                           HANDOFF float *streams [[buffer(3)]],
                           device const float *branch [[buffer(4)]],
                           HANDOFF float *low [[buffer(5)]],
                           HANDOFF float *weights [[buffer(6)]],
                           HANDOFF float *scales [[buffer(7)]],
                           device float *output [[buffer(8)]],
                           device atomic_uint *states [[buffer(9)]],
                           constant Stages &stages [[buffer(10)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint simd [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    // The sums of the parts, of either half.
    threadgroup float memory[GROUP_THREADS * ROWS];
#if GIVEN
    threadgroup float squares[SIMDS];
    threadgroup Squares *all_squares = nullptr;
#else
    threadgroup Squares squares;
    threadgroup Squares *all_squares = &squares;
#endif
    threadgroup uint mine[MOST_PARTS];
    threadgroup uint ended;
    const uint thread_index = simd * 32 + lane;
    device atomic_uint *down_marks = states + COUNTS, *up_marks = down_marks + stages.downs;
    uint stage = group < stages.scales ? 0 : group < stages.scales + stages.downs ? 1 : 2;
    uint part = group - (stage == 0 ? 0 : stage == 1 ? stages.scales : stages.scales + stages.downs), end = part + 1;

#if GIVEN
    if (stage == 0) {
        if (stages.adds) {
            down_half::scale_group<true>(streams, branch, weights, scales, squares, part, simd, lane);
        } else {
            down_half::scale_group<false>(streams, branch, weights, scales, squares, part, simd, lane);
        }
        if (!ends(states, stages.scales, ended, thread_index)) return;
        release(down_marks, stages.downs, mine, thread_index);
        stage = 1;
        part = 0;
        end = stages.downs;
    } else if (stage == 1) {
        if (!ready(down_marks + part, mine[part], thread_index)) return;
        if (thread_index == 0) mine[part] = LEFT;
    }
#else
    if (stage == 1 && thread_index == 0) mine[part] = LEFT;
#endif

    // From here on, LEFT marks the parts that this group computes.
    if (stage == 1) {
        bool last = false;
        for (; part < end; ++part) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (mine[part] != LEFT) continue;
            down_half::down_group(down, streams, norm, low, weights, scales, stages.down, (threadgroup down_half::Partial *)memory,
                                  all_squares, part, simd, lane);
            last |= ends(states + 1, stages.downs, ended, thread_index);
        }
        if (!last) return;
        // Other threads may still read the mark of the last part.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        release(up_marks, stages.ups, mine, thread_index);
        part = 0;
        end = stages.ups;
    } else {
#if PRELOAD
        preload(up, states + UNUSED, part, thread_index);
#endif
        if (!ready(up_marks + part, mine[part], thread_index)) return;
        if (thread_index == 0) mine[part] = LEFT;
    }

    bool last = false;
    for (; part < end; ++part) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (mine[part] != LEFT) continue;
#if UP_MATRIX
        up_half::up_group(up, low, streams, norm, scales, output, weights, stages.up, (threadgroup up_half::Gates *)memory, nullptr, part, simd, lane);
#else
        up_half::up_group(up, low, streams, norm, scales, output, weights, stages.up, nullptr, part, thread_index / 4, thread_index % 4);
#endif
        last |= ends(states + 2, stages.ups, ended, thread_index);
    }
    if (!last) return;
    for (uint i = thread_index; i < COUNTS + stages.downs + stages.ups; i += GROUP_THREADS)
        atomic_store_explicit(states + i, 0u, memory_order_relaxed);
}
