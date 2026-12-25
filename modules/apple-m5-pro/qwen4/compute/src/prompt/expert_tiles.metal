// The two products of the routed experts, each SIMD group on its own 32 outputs of
// a tile. The host compiles this after experts.metal, whose tiles it runs. A lane
// takes the rows from where they lie, so no group copies them, and keeps the sums of
// every set in the registers of the matrix units.
//
//   BOTH    1: one SIMD group multiplies gate and up, and reads a row once for both.
//           0: one multiplies gate and hands its sums to another, which multiplies up
//   OUT_SIMDS    SIMD groups of a threadgroup of down
//   OUT_TURNS    times that such a threadgroup runs, each over other outputs
//   STEP         inputs that a product of the matrix units takes, 16 or 32
//   NARROW       as in ../expert_pass.metal
//   SCALES_ONCE  1: a lane decodes the scales of one output of down, for the four
//                lanes that use them. 0: each lane decodes those of its four outputs
//   IN_SCALES_ONCE  the same for gate and up

#ifndef BOTH
#define BOTH 0
#endif
#ifndef OUT_SIMDS
#define OUT_SIMDS 2
#endif
#ifndef OUT_TURNS
#define OUT_TURNS 1
#endif
#ifndef SCALES_ONCE
#define SCALES_ONCE 0
#endif

#ifndef IN_SCALES_ONCE
#define IN_SCALES_ONCE 0
#endif

// How the matrices of a tile lie: those of a room as in the file.
constant constexpr uint GATE_FORMAT = FROM_ROOM ? IQ4_XS | STORED : IQ4_XS, DOWN_FORMAT = FROM_ROOM ? Q4_K | STORED : Q4_K;
constant constexpr uint PARTS = STEP / 16, STEPS = 64 / STEP;

// The weights of a run that a lane holds. `staged` has the scales of eight groups.
template <uint F, bool STAGES_SCALES>
inline void tile_weights(device const uchar *matrix, uint rows, uint inputs, uint first, uint run, uint2 at, Pairs pairs,
                         threadgroup const GroupScales *staged, thread half4 (&weights)[4][4]) {
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const auto column = place<F>(matrix, rows, inputs, first + at.y + 8 * j, run);
        const Steps codes = steps<F>(column, at.x, pairs);
        Scales scale;
        if (STAGES_SCALES) {
#pragma unroll
            for (uint half_run = 0; half_run < 2; ++half_run) {
                const float2 both = staged[0][run % 4 * 2 + half_run][at.y + 8 * j];
                scale.scale[half_run] = both.x;
                scale.minimum[half_run] = both.y;
            }
        } else {
            scale = scales<F>(column, run);
        }
#pragma unroll
        for (uint s = 0; s < 4; ++s) weights[s][j] = half4(float4(codes.v[s]) * scale.scale[s / 2] - scale.minimum[s / 2]);
    }
}

// The tensors of the matrix units are no elements of an array, so each set of rows
// has names: its first sums, and its second ones where a SIMD group multiplies two
// matrices. `each_set` runs a function on those of every set of the tile.
#define TILE_TENSORS \
    matmul2d<MATRIX, execution_simdgroup> op; \
    auto left = op.template get_left_input_cooperative_tensor<bfloat, Weight, float>(); \
    auto right = op.template get_right_input_cooperative_tensor<bfloat, Weight, float>()
#define SET_SUMS(name) auto name = op.template get_destination_cooperative_tensor<Operand<decltype(left)>, Operand<decltype(right)>, float>()
#define TILE_SUMS(name) SET_SUMS(name##0); SET_SUMS(name##1); SET_SUMS(name##2); SET_SUMS(name##3); \
    SET_SUMS(name##4); SET_SUMS(name##5); SET_SUMS(name##6); SET_SUMS(name##7)
#define EACH_SET(name, one, two) const auto name = [&](auto run_set) __attribute__((always_inline)) { \
        run_set(0u, one##0, two##0); \
        if constexpr (SETS > 1) if (sets > 1) run_set(1u, one##1, two##1); \
        if constexpr (SETS > 2) if (sets > 2) run_set(2u, one##2, two##2); \
        if constexpr (SETS > 2) if (sets > 3) run_set(3u, one##3, two##3); \
        if constexpr (SETS > 4) if (sets > 4) run_set(4u, one##4, two##4); \
        if constexpr (SETS > 4) if (sets > 5) run_set(5u, one##5, two##5); \
        if constexpr (SETS > 4) if (sets > 6) run_set(6u, one##6, two##6); \
        if constexpr (SETS > 4) if (sets > 7) run_set(7u, one##7, two##7); \
    }

// The two rows of a set that a lane loads, from its first input on. Rows past the
// last one of the tile are that one again, and their sums go nowhere.
struct SetRows {
    device const bfloat *row[SETS][2];

    template <typename Left>
    void load(thread Left &left, uint set, uint input) const thread {
#pragma unroll
        for (uint t = 0; t < PARTS; ++t)
#pragma unroll
            for (uint both = 0; both < 2; ++both) {
                const bfloat4 values = *(device const bfloat4 *)(row[set][both] + input + t * SET);
#pragma unroll
                for (uint i = 0; i < 4; ++i) left[ushort(8 * t + 4 * both + i)] = values[i];
            }
    }
};

#if BOTH
constant constexpr uint IN_SIMDS = 1;
#else
constant constexpr uint IN_SIMDS = 2;
#endif

kernel void lwie_prompt_tiles_in(device const LwieChunk *chunks [[buffer(0)]],
                                 device const uchar *room [[buffer(1)]],
                                 device const bfloat *input [[buffer(2)]],
                                 device const ushort *routes [[buffer(3)]],
                                 device const Work *work [[buffer(4)]],
                                 device bfloat *hidden [[buffer(5)]],
                                 constant half2 *pairs [[buffer(6)]],
                                 constant Part &part [[buffer(7)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint simd [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half2 local_pairs[256];
#if IN_SCALES_ONCE
    threadgroup GroupScales staged[2];
    threadgroup GroupScales *scales_at = staged + simd, *up_scales_at = staged + 1;
#else
    threadgroup GroupScales *scales_at = nullptr, *up_scales_at = nullptr;
#endif
#if !BOTH
    threadgroup half gates[TILE][32];
#endif
    const PromptTile tile = tile_at(work, part.most, group / IN_BLOCKS);
    const uint first = group % IN_BLOCKS * 32, sets = (tile.rows + SET - 1) / SET;
    const Matrices own = matrices(chunks, room, part, tile.source);
    const uint2 at = matrix_place(lane);
    for (uint i = simd * LANES + lane; i < 256; i += IN_SIMDS * LANES) local_pairs[i] = pairs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    SetRows rows;
    for (uint t = 0; t < SETS; ++t)
        for (uint both = 0; both < 2; ++both) {
            const uint row = min(t * SET + at.y + 8 * both, tile.rows - 1);
            rows.row[t][both] = input + routes[tile.first + row] / USED * WIDTH + at.x;
        }

    TILE_TENSORS;
    TILE_SUMS(one);
    TILE_SUMS(two);
    EACH_SET(each_set, one, two);
    each_set([&](uint, thread auto &first_sums, thread auto &second_sums) __attribute__((always_inline)) {
        clear(first_sums);
        if (BOTH) clear(second_sums);
    });
    for (uint run = 0; run < WIDTH / 64; ++run) {
        device const uchar *matrix = simd == 0 ? own.gate : own.up;
#if IN_SCALES_ONCE
        if (run % 4 == 0) {
            stage_scales(Header<GATE_FORMAT>{matrix, INNER, WIDTH, first + lane}, run / 4, *scales_at, lane);
            if (BOTH) stage_scales(Header<GATE_FORMAT>{own.up, INNER, WIDTH, first + lane}, run / 4, *up_scales_at, lane);
        }
#endif
        half4 weights[4][4];
        tile_weights<GATE_FORMAT, IN_SCALES_ONCE>(matrix, INNER, WIDTH, first, run, at, local_pairs, scales_at, weights);
#if BOTH
        half4 up_weights[4][4];
        tile_weights<GATE_FORMAT, IN_SCALES_ONCE>(own.up, INNER, WIDTH, first, run, at, local_pairs, up_scales_at, up_weights);
#endif
        each_set([&](uint t, thread auto &first_sums, thread auto &second_sums) __attribute__((always_inline)) {
#pragma unroll
            for (uint s = 0; s < STEPS; ++s) {
                rows.load(left, t, run * 64 + s * STEP);
#pragma unroll
                for (uint p = 0; p < PARTS; ++p) set_right(right, weights[s * PARTS + p], p);
                op.run(left, right, first_sums);
#if BOTH
#pragma unroll
                for (uint p = 0; p < PARTS; ++p) set_right(right, up_weights[s * PARTS + p], p);
                op.run(left, right, second_sums);
#endif
            }
        });
    }
    // The gate rounds to FP16 in every form, so all give the same bits.
    const auto finish = [&](uint t, uint e, float gate, float up) __attribute__((always_inline)) {
        const uint2 to = sum_place(at, e);
        const uint row = t * SET + to.x;
        if (row < tile.rows) hidden[(tile.first + row) * INNER + first + to.y] = bfloat(activation(gate, up));
    };
#if BOTH
    each_set([&](uint t, thread auto &gate, thread auto &up) __attribute__((always_inline)) {
#pragma unroll
        for (uint e = 0; e < HELD; ++e) finish(t, e, float(half(gate[ushort(e)])), up[ushort(e)]);
    });
#else
    if (simd == 0)
        each_set([&](uint t, thread auto &sums, thread auto &) __attribute__((always_inline)) {
#pragma unroll
            for (uint e = 0; e < HELD; ++e) {
                const uint2 to = sum_place(at, e);
                gates[t * SET + to.x][to.y] = half(sums[ushort(e)]);
            }
        });
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) return;
    each_set([&](uint t, thread auto &sums, thread auto &) __attribute__((always_inline)) {
#pragma unroll
        for (uint e = 0; e < HELD; ++e) {
            const uint2 to = sum_place(at, e);
            finish(t, e, float(gates[t * SET + to.x][to.y]), sums[ushort(e)]);
        }
    });
#endif
}

kernel void lwie_prompt_tiles_out(device const LwieChunk *chunks [[buffer(0)]],
                                  device const uchar *room [[buffer(1)]],
                                  device const bfloat *hidden [[buffer(2)]],
                                  device const ushort *routes [[buffer(3)]],
                                  device const Work *work [[buffer(4)]],
                                  device Output *outputs [[buffer(5)]],
                                  constant Part &part [[buffer(6)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint simd [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
#if SCALES_ONCE
    threadgroup GroupScales staged[OUT_SIMDS];
    threadgroup GroupScales *scales_at = staged + simd;
#else
    threadgroup GroupScales *scales_at = nullptr;
#endif
    const PromptTile tile = tile_at(work, part.most, group / OUT_BLOCKS);
    const uint sets = (tile.rows + SET - 1) / SET;
    const Matrices own = matrices(chunks, room, part, tile.source);
    const uint2 at = matrix_place(lane);
    SetRows rows;
    for (uint t = 0; t < SETS; ++t)
        for (uint both = 0; both < 2; ++both)
            rows.row[t][both] = hidden + (tile.first + min(t * SET + at.y + 8 * both, tile.rows - 1)) * INNER + at.x;

    TILE_TENSORS;
    TILE_SUMS(one);
    EACH_SET(each_set, one, one);
    for (uint turn = 0; turn < OUT_TURNS; ++turn) {
        const uint first = ((group % OUT_BLOCKS * OUT_TURNS + turn) * OUT_SIMDS + simd) * 32;
        each_set([&](uint, thread auto &sums, thread auto &) __attribute__((always_inline)) { clear(sums); });
        for (uint run = 0; run < INNER / 64; ++run) {
#if SCALES_ONCE
            if (run % 4 == 0) stage_scales(Header<DOWN_FORMAT>{own.down, WIDTH, INNER, first + lane}, run / 4, *scales_at, lane);
#endif
            half4 weights[4][4];
            tile_weights<DOWN_FORMAT, SCALES_ONCE>(own.down, WIDTH, INNER, first, run, at, nullptr, scales_at, weights);
            each_set([&](uint t, thread auto &sums, thread auto &) __attribute__((always_inline)) {
#pragma unroll
                for (uint s = 0; s < STEPS; ++s) {
                    rows.load(left, t, run * 64 + s * STEP);
#pragma unroll
                    for (uint p = 0; p < PARTS; ++p) set_right(right, weights[s * PARTS + p], p);
                    op.run(left, right, sums);
                }
            });
        }
        each_set([&](uint t, thread auto &sums, thread auto &) __attribute__((always_inline)) {
#pragma unroll
            for (uint e = 0; e < HELD; ++e) {
                const uint2 to = sum_place(at, e);
                const uint row = t * SET + to.x;
                if (row < tile.rows) outputs[routes[tile.first + row] * WIDTH + first + to.y] = TO_OUTPUT(float(sums[ushort(e)]));
            }
        });
    }
}
