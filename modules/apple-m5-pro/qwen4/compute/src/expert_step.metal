// The expert step of a block, from the mixed rows to the streams, in three
// dispatches: route, the products of gate and up, and the product of down with
// the sum. This source follows expert_store/slots.metal and expert_pass.metal.
//
// The last two dispatches are encoded before the routes are known. `route`
// writes what they need, their size too. A tile of an expert that is not in the
// store comes last. Its threadgroups of gate and up wait for the host to read
// the expert, put it into its slot in the order `tiles`, and go on.
//
//   ROWS    the most rows of a pass: 1, 2, 4, 8 or 16
//   SYSTEM  1 lets a running kernel see what the host writes. It needs a memory
//           scope that Metal's public headers leave out, so the source has to
//           start with `#pragma METAL internals : enable`. With 0 the host has
//           to write before the command starts
//   LATER   1 computes a missing expert in the order of the file, from where the
//           host read it, and converts it beside the products of down. With 0,
//           and in a block that misses more than the staging memory holds, its
//           threadgroups of gate and up convert it first
//   PLAIN   1 lets the probe read as the products do, for a step whose products
//           read what the host writes
//   JOINED  1 as in the title. 0 gives the choice of the experts and the sum
//           dispatches of their own
//   GUESSES 1 also writes, for each row, the best expert of the block that is
//           neither in the store nor used by the pass. 2 adds the best eight of
//           the next block's router on the same row. The host can read ahead
//           from them. 0 leaves both out
#ifndef ROWS
#define ROWS 16
#endif
#ifndef LATER
#define LATER 0
#endif
#ifndef PLAIN
#define PLAIN 0
#endif
#ifndef GUESSES
#define GUESSES 0
#endif
#ifndef SYSTEM
#define SYSTEM 0
#endif

#if SYSTEM
constant constexpr thread_scope WITH_HOST = static_cast<thread_scope>(3);
typedef volatile coherent(system) device uint *HostWords;
typedef volatile coherent(system) device const uint *FromHost;
typedef coherent(system) device const packed_uint2 *Staged;
typedef coherent(system) device const packed_uint4 *StagedVectors;
#else
constant constexpr thread_scope WITH_HOST = thread_scope_device;
typedef volatile device uint *HostWords;
typedef volatile device const uint *FromHost;
typedef device const packed_uint2 *Staged;
typedef device const packed_uint4 *StagedVectors;
#endif

constant constexpr uint EXPERT_COUNT = 256, USED = 8, PLACES = USED + 1, MOST_ROWS = 16, TILE_ROWS = 8;
constant constexpr uint MOST_USED = MOST_ROWS * USED, SCORES = EXPERT_COUNT + 1, STREAMS = 4;
// Threadgroups of the router product, with 16 outputs each.
constant constexpr uint ROUTE_GROUPS = 16, ROUTE_OUTPUTS = EXPERT_COUNT / ROUTE_GROUPS, ROUTE_SIMDS = 4;
// In place of its slot, a missing expert has this bit and its number among the missing.
constant constexpr uint WAITING = 0x80000000u;
// Experts that the staging memory holds.
constant constexpr uint ROOMS = 8;

// ../src/expert_step/shared.rs repeats the three structures below.
struct Pass {
    uint ticket;  // no other step has it
    uint rows;
    uint key;     // of the block's first expert
    uint polls;   // how often a threadgroup looks for a missing expert
    uint tiles;   // the tiles of a dispatch: ALL, RESIDENT or MISSING
    uint next;    // whether another block follows, for GUESSES 2
};
constant constexpr uint RESIDENT = 1, MISSING = 2;

struct Step {
    uint groups[3][2][3];      // threadgroups of gate and up, and of down, for each choice of tiles
    uint tiles;                // those of resident experts first
    uint resident;
    uint later;                // missing experts that the dispatch of down converts
    atomic_uint stalled;       // 1 once an expert did not come. Later steps then do nothing
    atomic_uint routed;        // router parts that ended
    atomic_uint summed[16];    // tiles that ended, for each part of the outputs
    // For each missing expert, the threadgroups that still read it, and then its slot.
    atomic_uint converting[MOST_USED];
    uint slot[MOST_USED];
    Tile tile[MOST_USED + 2];
    uint routes[MOST_ROWS * PLACES];
    uint place[MOST_ROWS * PLACES];     // the route of each expert of a row, best first, then the shared one
    float weights[MOST_ROWS * PLACES];
    uint chosen[MOST_USED];
};

// The guesses of a row, in words: the expert of this block or LWIE_ABSENT, its
// score and the score of the row's last chosen expert, and then the experts of
// the next block and their scores. They are there once the record is.
constant constexpr uint GUESS_WORDS = 19, GUESS_SCORE = 1, GUESS_LAST = 2, GUESS_NEXT = 3, GUESS_NEXT_SCORES = 11;
// Where the scores of the next block start, after those of this one.
constant constexpr uint NEXT_SCORES = MOST_ROWS * SCORES;
#if GUESSES
#define GUESS_ARGUMENTS HostWords guesses [[buffer(8)]], device const float4 *next_router [[buffer(9)]],
#define PASS_BUFFER 10
#else
#define GUESS_ARGUMENTS
#define PASS_BUFFER 8
#endif

// What the host reads of a step, in words: the experts used in key order, each
// one its key and its rows, then how many, how many of them are missing, whether
// the pass has stalled, and the ticket once the rest is there.
constant constexpr uint RECORD_USED = MOST_USED, RECORD_MISSING = MOST_USED + 1, RECORD_STALLED = MOST_USED + 2,
                        RECORD_TICKET = MOST_USED + 3;
// What the host writes for a missing expert, in words. The ticket comes last. An
// absent slot tells that the expert will not come. The staging memory holds the
// matrices from the given bytes on, unless the slot has them converted already.
constant constexpr uint ARRIVAL_WORDS = 8, ARRIVAL_SLOT = 1, ARRIVAL_KEY = 2, ARRIVAL_EVICTED = 3, ARRIVAL_GATE = 4,
                        ARRIVAL_UP = 5, ARRIVAL_DOWN = 6, ARRIVAL_CONVERTED = 7;

inline void fence_with_host() { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, WITH_HOST); }

// Whether this is the last of `all` threadgroups. It then sees what the others
// wrote to coherent memory, and the count is ready for another step.
inline bool ends(device atomic_uint &count, uint all, uint thread_index, threadgroup uint &before) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (thread_index == 0) {
        before = atomic_fetch_add_explicit(&count, 1u, memory_order_relaxed);
        if (before == all - 1) atomic_store_explicit(&count, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (before != all - 1) return false;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return true;
}

// Polls until the word has the ticket. Returns the polls that found another one.
inline uint wait_for(FromHost word, uint ticket, uint polls, device atomic_uint &stalled) {
    for (uint poll = 0; poll < polls; ++poll) {
        fence_with_host();
        if (*word == ticket) return poll;
        if (atomic_load_explicit(&stalled, memory_order_relaxed)) return polls;
    }
    return polls;
}

// ---- route ----

typedef float Partial[ROUTE_SIMDS][ROUTE_OUTPUTS + 1][ROWS];

// Multiplies 16 outputs of a router, and in `extra` one more if there are 17.
inline void multiply(device const float4 *router, device const float4 *extra, uint outputs, thread const float4 (&x)[ROWS][4],
                     device coherent(device) float *scores, uint stride, uint rows, uint group, uint simd, uint lane,
                     threadgroup Partial &partial) {
    const uint thread_index = simd * 32 + lane, at = thread_index * 4;
    for (uint o = 0; o < outputs; ++o) {
        device const float4 *weights = (o < ROUTE_OUTPUTS ? router + (group * ROUTE_OUTPUTS + o) * (WIDTH / 4) : extra) + at;
        float4 w[4];
#pragma unroll
        for (uint i = 0; i < 4; ++i) w[i] = weights[i];
#pragma unroll
        for (uint r = 0; r < ROWS; ++r) {
            const float sum = simd_sum(dot(w[0], x[r][0]) + dot(w[1], x[r][1]) + dot(w[2], x[r][2]) + dot(w[3], x[r][3]));
            if (lane == 0) partial[simd][o][r] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint index = thread_index; index < outputs * rows; index += ROUTE_SIMDS * 32) {
        const uint o = index / rows, r = index % rows;
        float sum = 0.0f;
#pragma unroll
        for (uint part = 0; part < ROUTE_SIMDS; ++part) sum += partial[part][o][r];
        scores[r * stride + (o < ROUTE_OUTPUTS ? group * ROUTE_OUTPUTS + o : EXPERT_COUNT)] = sum;
    }
}

// The scores of 16 experts for every row, and in the first threadgroup those of
// the shared expert's gate. Each thread multiplies 16 inputs. The threadgroups
// also round the rows for the expert passes, one each. `next_router` is null
// without a block to guess for.
inline void score(device const float4 *router, device const float4 *shared_router, device const float4 *next_router,
                  device const float4 *input, device bfloat4 *rounded, device coherent(device) float *scores, uint rows,
                  uint group, uint simd, uint lane, threadgroup Partial &partial) {
    const uint at = (simd * 32 + lane) * 4;
    float4 x[ROWS][4];
#pragma unroll
    for (uint r = 0; r < ROWS; ++r) {
        device const float4 *row = input + min(r, rows - 1) * (WIDTH / 4) + at;
#pragma unroll
        for (uint i = 0; i < 4; ++i) x[r][i] = row[i];
        if (r == group && r < rows) {
#pragma unroll
            for (uint i = 0; i < 4; ++i) rounded[r * (WIDTH / 4) + at + i] = bfloat4(x[r][i]);
        }
    }
    multiply(router, shared_router, ROUTE_OUTPUTS + (group == 0 ? 1 : 0), x, scores, SCORES, rows, group, simd, lane, partial);
#if GUESSES == 2
    if (next_router == nullptr) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    multiply(next_router, nullptr, ROUTE_OUTPUTS, x, scores + NEXT_SCORES, EXPERT_COUNT, rows, group, simd, lane, partial);
#endif
}

struct Chosen {
    uint expert[MOST_ROWS][USED];
    float score[MOST_ROWS][USED];
    atomic_uint rows[EXPERT_COUNT];  // a bit for each row that chose the expert
};

// The best of 256 scores but for the ones that the lanes have taken, eight
// experts a lane. The lower index goes first among equals. The lane that has it
// takes it.
inline uint best_left(thread const float (&own)[8], thread uint &taken, uint lane, thread float &best) {
    best = -FLT_MAX;
#pragma unroll
    for (uint i = 0; i < 8; ++i)
        if (!(taken >> i & 1)) best = max(best, own[i]);
    best = simd_max(best);
    uint first = EXPERT_COUNT - 1;  // a score that is no number leaves this one
#pragma unroll
    for (uint i = 8; i-- > 0;)
        if (!(taken >> i & 1) && own[i] == best) first = lane * 8 + i;
    first = simd_min(first);
    if (first / 8 == lane) taken |= 1u << first % 8;
    return first;
}

#if GUESSES
// The guesses of this SIMD group's rows, once every row has chosen its experts.
inline void guess(device coherent(device) const float *scores, device const uint *table, HostWords guesses, constant Pass &pass,
                  uint simd, uint lane, threadgroup Chosen &chosen) {
    uint used = 0;  // the experts in the store and those of this pass
#pragma unroll
    for (uint i = 0; i < 8; ++i) {
        const uint expert = lane * 8 + i;
        if (table[expert] != LWIE_ABSENT || atomic_load_explicit(&chosen.rows[expert], memory_order_relaxed) != 0) used |= 1u << i;
    }
    const bool any = simd_or(used ^ 0xFFu) != 0;
    for (uint r = simd; r < pass.rows; r += ROUTE_SIMDS) {
        const HostWords out = guesses + r * GUESS_WORDS;
        float own[8], best;
#pragma unroll
        for (uint i = 0; i < 8; ++i) own[i] = scores[r * SCORES + lane * 8 + i];
        uint taken = used;
        const uint expert = best_left(own, taken, lane, best);
        if (lane == 0) {
            out[0] = any ? expert : LWIE_ABSENT;
            out[GUESS_SCORE] = as_type<uint>(best);
            out[GUESS_LAST] = as_type<uint>(chosen.score[r][USED - 1]);
        }
#if GUESSES == 2
        if (!pass.next) continue;
#pragma unroll
        for (uint i = 0; i < 8; ++i) own[i] = scores[NEXT_SCORES + r * EXPERT_COUNT + lane * 8 + i];
        taken = 0;
        for (uint k = 0; k < USED; ++k) {
            const uint next = best_left(own, taken, lane, best);
            if (lane == 0) {
                out[GUESS_NEXT + k] = next;
                out[GUESS_NEXT_SCORES + k] = as_type<uint>(best);
            }
        }
#endif
    }
    fence_with_host();
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
}
#endif

// The dispatch of down also has the groups that convert `later` experts.
inline void set_groups(device Step *step, uint choice, uint tiles, uint later) {
#pragma unroll
    for (uint product = 0; product < 2; ++product) {
        step->groups[choice][product][0] = product == 0 ? tiles * GATE_UP_GROUPS : (tiles + later) * DOWN_GROUPS;
        step->groups[choice][product][1] = step->groups[choice][product][2] = 1;
    }
}

// Picks the best experts of each row from all scores, and writes the work of the
// passes and the record for the host. One threadgroup of four SIMD groups.
inline void choose(device coherent(device) const float *scores, device const uint *table, device Step *step, HostWords record,
                   HostWords guesses, constant Pass &pass, uint simd, uint lane, threadgroup Chosen &chosen) {
    const uint thread_index = simd * 32 + lane, rows = pass.rows;
    // Each lane keeps eight experts of a row and offers its best one.
    for (uint r = simd; r < rows; r += ROUTE_SIMDS) {
        float own[8];
#pragma unroll
        for (uint i = 0; i < 8; ++i) own[i] = scores[r * SCORES + lane * 8 + i];
        uint taken = 0;
        for (uint k = 0; k < USED; ++k) {
            float best;
            const uint first = best_left(own, taken, lane, best);
            if (lane == 0) {
                chosen.expert[r][k] = first;
                chosen.score[r][k] = best;
            }
        }
    }
    for (uint e = thread_index; e < EXPERT_COUNT; e += ROUTE_SIMDS * 32) atomic_store_explicit(&chosen.rows[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint index = thread_index; index < rows * USED; index += ROUTE_SIMDS * 32) {
        const uint expert = chosen.expert[index / USED][index % USED];
        atomic_fetch_or_explicit(&chosen.rows[expert], 1u << index / USED, memory_order_relaxed);
        step->chosen[index] = expert;
    }
    if (thread_index < rows) {
        const uint r = thread_index;
        float weights[USED], sum = 0.0f;
#pragma unroll
        for (uint k = 0; k < USED; ++k) sum += weights[k] = precise::exp(chosen.score[r][k] - chosen.score[r][0]);
#pragma unroll
        for (uint k = 0; k < USED; ++k) step->weights[r * PLACES + k] = weights[k] / sum;
        step->weights[r * PLACES + USED] = 1.0f / (1.0f + precise::exp(-scores[r * SCORES + EXPERT_COUNT]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#if GUESSES
    guess(scores, table, guesses, pass, simd, lane, chosen);
#endif
    if (simd != 0) return;

    // Tiles and routes of the resident experts and of the missing ones.
    uint4 own = 0;
    uint2 used = 0;  // experts, and those that are missing
    uint own_rows[8], own_slot[8];
#pragma unroll
    for (uint i = 0; i < 8; ++i) {
        own_rows[i] = atomic_load_explicit(&chosen.rows[lane * 8 + i], memory_order_relaxed);
        own_slot[i] = table[lane * 8 + i];
        const uint count = popcount(own_rows[i]), tiles = (count + TILE_ROWS - 1) / TILE_ROWS;
        if (count == 0) continue;
        const bool missing = own_slot[i] == LWIE_ABSENT;
        own += missing ? uint4(0, 0, tiles, count) : uint4(tiles, count, 0, 0);
        used += uint2(1, missing ? 1 : 0);
    }
    const uint4 total = simd_sum(own);
    const uint2 all_used = simd_sum(used);
    uint4 next = simd_prefix_exclusive_sum(own);
    uint2 next_used = simd_prefix_exclusive_sum(used);
    const uint later = LATER && all_used.y <= ROOMS ? all_used.y : 0;
    // The shared expert goes first, which is faster at any number of rows (issue 52).
    const uint shared_tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    next += uint4(shared_tiles, rows, total.x + shared_tiles, total.y + rows);
    for (uint i = 0; i < 8; ++i) {
        const uint count = popcount(own_rows[i]);
        if (count == 0) continue;
        const uint expert = lane * 8 + i;
        const bool missing = own_slot[i] == LWIE_ABSENT;
        uint tile = missing ? next.z : next.x, route = missing ? next.w : next.y;
        const uint slot = missing ? WAITING | next_used.y : own_slot[i], tiles = (count + TILE_ROWS - 1) / TILE_ROWS;
        record[next_used.x] = (pass.key + expert) | count << 16;
        if (missing) {
            atomic_store_explicit(&step->converting[next_used.y], later > 0 ? DOWN_GROUPS : tiles * GATE_UP_GROUPS, memory_order_relaxed);
            step->slot[next_used.y] = LWIE_ABSENT;
        }
        for (uint t = 0; t < tiles; ++t) step->tile[tile + t] = Tile{slot, route + t * TILE_ROWS, min(count - t * TILE_ROWS, TILE_ROWS), 0};
        uint at = route;
        for (uint r = 0; r < rows; ++r) {
            if (!(own_rows[i] >> r & 1)) continue;
            uint k = 0;
            while (k < USED - 1 && chosen.expert[r][k] != expert) ++k;
            step->routes[at] = r;
            step->place[r * PLACES + k] = at++;
        }
        next += missing ? uint4(0, 0, tiles, count) : uint4(tiles, count, 0, 0);
        next_used += uint2(1, missing ? 1 : 0);
    }
    if (lane < rows) {
        step->routes[lane] = lane;
        step->place[lane * PLACES + USED] = lane;
    }
    if (lane < shared_tiles)
        step->tile[lane] = Tile{0, lane * TILE_ROWS, min(rows - lane * TILE_ROWS, TILE_ROWS), 1};
    fence_with_host();
    simdgroup_barrier(mem_flags::mem_device);
    if (lane != 0) return;
    const uint stalled = atomic_load_explicit(&step->stalled, memory_order_relaxed);
    const uint resident = total.x + shared_tiles, tiles = resident + total.z;
    step->tiles = tiles;
    step->resident = resident;
    step->later = later;
    set_groups(step, 0, stalled ? 0 : tiles, stalled ? 0 : later);
    set_groups(step, RESIDENT, stalled ? 0 : resident, 0);
    set_groups(step, MISSING, stalled ? 0 : total.z, stalled ? 0 : later);
    record[RECORD_USED] = all_used.x;
    record[RECORD_MISSING] = all_used.y;
    record[RECORD_STALLED] = stalled;
    fence_with_host();
    record[RECORD_TICKET] = pass.ticket;
    fence_with_host();
}

// The grid is ROUTE_GROUPS threadgroups of 128 threads.
kernel void lwie_expert_route(
    device const float4 *router [[buffer(0)]],
    device const float4 *shared_router [[buffer(1)]],
    device const float4 *input [[buffer(2)]],
    device const uint *table [[buffer(3)]],
    device bfloat4 *rounded [[buffer(4)]],
    device coherent(device) float *scores [[buffer(5)]],
    device Step *step [[buffer(6)]],
    HostWords record [[buffer(7)]],
    GUESS_ARGUMENTS
    constant Pass &pass [[buffer(PASS_BUFFER)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
#if !GUESSES
    const HostWords guesses = nullptr;
#endif
#if GUESSES == 2
    const device float4 *next = pass.next ? next_router : nullptr;
#else
    const device float4 *next = nullptr;
#endif
    threadgroup Partial partial;
    score(router, shared_router, next, input, rounded, scores, pass.rows, group, simd, lane, partial);
#if JOINED
    threadgroup uint before;
    threadgroup Chosen chosen;
    if (ends(step->routed, ROUTE_GROUPS, simd * 32 + lane, before)) choose(scores, table, step, record, guesses, pass, simd, lane, chosen);
#endif
}

#if !JOINED
// One threadgroup of 128 threads, with the places of `lwie_expert_route`.
kernel void lwie_expert_choose(
    device const uint *table [[buffer(3)]],
    device coherent(device) float *scores [[buffer(5)]],
    device Step *step [[buffer(6)]],
    HostWords record [[buffer(7)]],
    GUESS_ARGUMENTS
    constant Pass &pass [[buffer(PASS_BUFFER)]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
#if !GUESSES
    const HostWords guesses = nullptr;
#endif
    threadgroup Chosen chosen;
    choose(scores, table, step, record, guesses, pass, simd, lane, chosen);
}
#endif

// ---- the passes ----

// Waits for a missing expert. False if it does not come.
inline bool arrives(FromHost arrival, device Step *step, constant Pass &pass, uint thread_index, threadgroup uint &found) {
    if (thread_index == 0) {
        found = wait_for(arrival, pass.ticket, pass.polls, step->stalled) < pass.polls && arrival[ARRIVAL_SLOT] != LWIE_ABSENT;
        if (!found) atomic_store_explicit(&step->stalled, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    fence_with_host();
    return found;
}

// Writes one of 16 parts of an expert that has arrived, 32 rows of gate and of
// up and 128 of down, into its slot, and returns the slot. The last threadgroup
// that reads the expert's room tells the host.
inline uint store_part(FromHost arrival, device const uchar *staging, HostWords freed, device const LwieChunk *chunks,
                       device uint *table, device Step *step, constant Pass &pass, uint missing, uint part, uint thread_index,
                       threadgroup uint4 *copy) {
    const uint slot = arrival[ARRIVAL_SLOT], key = arrival[ARRIVAL_KEY], evicted = arrival[ARRIVAL_EVICTED];
    device uchar *expert = const_cast<device uchar *>(lwie_slot(chunks, slot));
    if (!arrival[ARRIVAL_CONVERTED]) {
#pragma unroll
        for (uint matrix = 0; matrix < 2; ++matrix)
            convert_gate_up_rows((Staged)(staging + arrival[ARRIVAL_GATE + matrix] + part * (GATE_BYTES / GATE_UP_GROUPS)),
                                 expert + matrix * GATE_BYTES, part, thread_index);
        constexpr uint down_tiles = WIDTH / 32 / GATE_UP_GROUPS;
        for (uint tile = part * down_tiles; tile < (part + 1) * down_tiles; ++tile) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            convert_down_rows((StagedVectors)(staging + arrival[ARRIVAL_DOWN] + tile * DOWN_TILE),
                              (device packed_uint4 *)(expert + 2 * GATE_BYTES + tile * DOWN_TILE), copy, thread_index);
        }
    }
    fence_with_host();
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (thread_index == 0) {
        // The host writes the same into the table. A later kernel of this
        // command is sure to see what the device writes.
        if (part == 0) {
            if (evicted != LWIE_ABSENT) table[evicted] = LWIE_ABSENT;
            table[key] = slot;
            step->slot[missing] = slot;
        }
        if (atomic_fetch_sub_explicit(&step->converting[missing], 1u, memory_order_relaxed) == 1) {
            fence_with_host();
            freed[missing] = pass.ticket;
            fence_with_host();
        }
    }
    return slot;
}

#if LATER
// The products of an expert in the order of the file. Below MATRIX_FROM rows the
// lanes share an output there, because its bytes are consecutive.
inline void stored_gate_up(device const uchar *gate, device const uchar *up, GateRows source, HiddenOut hidden, uint simd_group,
                           Pairs pairs, uint lane, threadgroup Exchange *exchange) {
    constexpr uint F = IQ4_XS | STORED;
#if MATRIX_FROM <= 8
    if (source.rows >= MATRIX_FROM) {
        gate_up_tile<F>(gate, up, source, hidden, simd_group, pairs, lane, nullptr, exchange);
        return;
    }
#endif
    const uint first = simd_group * (32 / PIECES);
    if (source.rows == 1) gate_up_rows<F, 1>(gate, up, source, hidden, first, pairs, lane);
    else if (source.rows == 2) gate_up_rows<F, 2>(gate, up, source, hidden, first, pairs, lane);
#if MATRIX_FROM > 3
    else if (source.rows <= 4) gate_up_rows<F, 4>(gate, up, source, hidden, first, pairs, lane);
    else gate_up_rows<F, 8>(gate, up, source, hidden, first, pairs, lane);
#endif
}

inline void stored_down(device const uchar *down, HiddenRows source, OutputRows output, uint first, uint lane,
                        threadgroup RowSums &sums, threadgroup GroupScales *staged) {
    constexpr uint F = Q4_K | STORED;
#if MATRIX_FROM <= 8
    if (source.rows >= MATRIX_FROM) {
        down_tile<F>(down, source, output, first, nullptr, lane, sums, staged);
        return;
    }
#endif
    if (source.rows == 1) down_rows<F, 1>(down, source, output, first, nullptr, lane);
    else if (source.rows == 2) down_rows<F, 2>(down, source, output, first, nullptr, lane);
#if MATRIX_FROM > 3
    else if (source.rows <= 4) down_rows<F, 4>(down, source, output, first, nullptr, lane);
    else down_rows<F, 8>(down, source, output, first, nullptr, lane);
#endif
}
#endif

// The grid is GATE_UP_GROUPS threadgroups for each tile.
kernel void lwie_expert_step_in(
    device const LwieChunk *chunks [[buffer(0)]],
    device const uchar *shared_gate [[buffer(1)]],
    device const uchar *shared_up [[buffer(2)]],
    device const bfloat *input [[buffer(3)]],
    device Hidden *hidden [[buffer(4)]],
    constant half2 *pairs [[buffer(5)]],
    device Step *step [[buffer(6)]],
    device uint *table [[buffer(7)]],
    FromHost arrivals [[buffer(8)]],
    device const uchar *staging [[buffer(9)]],
    HostWords freed [[buffer(10)]],
    constant Pass &pass [[buffer(11)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint index = (pass.tiles == MISSING ? step->resident : 0) + group / GATE_UP_GROUPS, part = group % GATE_UP_GROUPS;
    Tile tile = step->tile[index];
    threadgroup uint found;
    threadgroup uint4 copy[DOWN_VECTORS];
    // The tile keeps its bit, because each threadgroup has a part to convert.
    const bool missing = tile.slot & WAITING, later = LATER && missing && step->later > 0;
    const FromHost arrival = arrivals + (missing ? tile.slot & ~WAITING : 0) * ARRIVAL_WORDS;
    if (missing) {
        if (!arrives(arrival, step, pass, simd * 32 + lane, found)) return;
        if (!later)
            tile.slot = store_part(arrival, staging, freed, chunks, table, step, pass, tile.slot & ~WAITING, part, simd * 32 + lane, copy);
    }
    threadgroup half2 local_pairs[256];
    for (uint i = simd * 32 + lane; i < 256; i += SIMDS * 32) local_pairs[i] = pairs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup Exchange exchange[SIMDS];
    const GateRows source{input, step->routes + tile.first_route, tile.rows};
    const HiddenOut rows = hidden + tile.first_route * INNER;
    const uint simd_group = part * SIMDS + simd;
    if (tile.shared) {
        gate_up_tile<Q8_0>(shared_gate, shared_up, source, rows, simd_group, local_pairs, lane, nullptr, exchange);
        return;
    }
#if LATER
    if (later) {
        stored_gate_up(staging + arrival[ARRIVAL_GATE], staging + arrival[ARRIVAL_UP], source, rows, simd_group, local_pairs, lane, exchange);
        return;
    }
#endif
    device const uchar *expert = lwie_slot(chunks, tile.slot);
    gate_up_tile<IQ4_XS>(expert, expert + GATE_BYTES, source, rows, simd_group, local_pairs, lane, nullptr, exchange);
}

// Adds 128 outputs of every row into its streams, each expert times its weight:
// the best one first and the shared one last.
inline void add_outputs(device const Step *step, device coherent(device) const float *outputs, device const float *stream_weights,
                        device float *streams, uint rows, uint column) {
    for (uint r = 0; r < rows; ++r) {
        float sum = 0.0f;
#pragma unroll
        for (uint k = 0; k < PLACES; ++k)
            sum += outputs[step->place[r * PLACES + k] * WIDTH + column] * step->weights[r * PLACES + k];
#pragma unroll
        for (uint s = 0; s < STREAMS; ++s) streams[(r * STREAMS + s) * WIDTH + column] += stream_weights[r * STREAMS + s] * sum;
    }
}

// The grid is DOWN_GROUPS threadgroups for each tile. The last one of all tiles
// for its 128 outputs adds them into the streams. DOWN_GROUPS more follow for
// each expert that is converted here.
kernel void lwie_expert_step_out(
    device const LwieChunk *chunks [[buffer(0)]],
    device const uchar *shared_down [[buffer(1)]],
    device const Hidden *hidden [[buffer(2)]],
    device coherent(device) float *outputs [[buffer(3)]],
    device Step *step [[buffer(4)]],
    device const float *stream_weights [[buffer(5)]],
    device float *streams [[buffer(6)]],
    device uint *table [[buffer(7)]],
    FromHost arrivals [[buffer(8)]],
    device const uchar *staging [[buffer(9)]],
    HostWords freed [[buffer(10)]],
    constant Pass &pass [[buffer(11)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint index = (pass.tiles == MISSING ? step->resident : 0) + group / DOWN_GROUPS;
    const uint part = group % DOWN_GROUPS;
#if LATER
    static_assert(DOWN_GROUPS == GATE_UP_GROUPS, "an expert is converted in as many parts");
    threadgroup uint4 copy[DOWN_VECTORS];
    if (pass.tiles != RESIDENT && index >= step->tiles) {
        const uint missing = index - step->tiles;
        if (atomic_load_explicit(&step->stalled, memory_order_relaxed)) return;
        fence_with_host();
        store_part(arrivals + missing * ARRIVAL_WORDS, staging, freed, chunks, table, step, pass, missing, part, simd * 32 + lane, copy);
        return;
    }
#endif
    const Tile tile = step->tile[index];
    const uint first = (part * SIMDS + simd) * 32;
    threadgroup RowSums sums[SIMDS];
    threadgroup GroupScales staged[STAGES ? SIMDS : 1];
    threadgroup GroupScales *own = staged + (STAGES ? simd : 0);
    const HiddenRows source{hidden + tile.first_route * INNER, tile.rows};
    const OutputRows rows = (OutputRows)(outputs + tile.first_route * WIDTH);
    if (tile.shared) {
        down_tile<Q8_0>(shared_down, source, rows, first, nullptr, lane, sums[simd], own);
    } else if (LATER && tile.slot & WAITING && step->later > 0) {
#if LATER
        fence_with_host();
        const FromHost arrival = arrivals + (tile.slot & ~WAITING) * ARRIVAL_WORDS;
        if (!atomic_load_explicit(&step->stalled, memory_order_relaxed))
            stored_down(staging + arrival[ARRIVAL_DOWN], source, rows, first, lane, sums[simd], own);
#endif
    } else {
        // A stalled pass has no slot here, and its outputs do not count.
        const uint slot = tile.slot & WAITING ? step->slot[tile.slot & ~WAITING] : tile.slot;
        const Tile local{0, 0, tile.rows, 0};
        if (slot != LWIE_ABSENT) down_part(lwie_slot(chunks, slot), nullptr, local, part, source, rows, simd, lane, sums[simd], own);
    }
#if JOINED
    threadgroup uint before;
    const uint thread_index = simd * 32 + lane;
    if (ends(step->summed[part], step->tiles, thread_index, before))
        add_outputs(step, outputs, stream_weights, streams, pass.rows, part * SIMDS * 32 + thread_index);
#endif
}

#if !JOINED
// 16 threadgroups of 128 threads, with the places of `lwie_expert_step_out`.
kernel void lwie_expert_sum(
    device coherent(device) const float *outputs [[buffer(3)]],
    device const Step *step [[buffer(4)]],
    device const float *stream_weights [[buffer(5)]],
    device float *streams [[buffer(6)]],
    constant Pass &pass [[buffer(7)]],
    uint column [[thread_position_in_grid]]) {
    add_outputs(step, outputs, stream_weights, streams, pass.rows, column);
}
#endif

#if SYSTEM
// Shows that a waiting kernel sees what the host writes, and the memory that it
// has read before too. With `round.waits` 0 the grid reads the staging memory.
// With 1 the first threadgroup calls the host, and all wait for the ticket and
// read again. 64 threadgroups of 128 threads.
struct Round {
    uint ticket, polls, vectors, waits;
};

kernel void lwie_expert_probe(
    device const uchar *staging [[buffer(0)]],
    FromHost arrival [[buffer(1)]],
    HostWords called [[buffer(2)]],
    device packed_uint4 *found [[buffer(3)]],
    device atomic_uint *stalled [[buffer(4)]],
    constant Round &round [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
    if (round.waits) {
        if (thread_index == 0) {
            if (group == 0) {
                *called = round.ticket;
                fence_with_host();
            }
            if (wait_for(arrival, round.ticket, round.polls, *stalled) == round.polls)
                atomic_store_explicit(stalled, 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        fence_with_host();
    }
#if PLAIN
    device const packed_uint4 *stored = (device const packed_uint4 *)staging;
#else
    const StagedVectors stored = (StagedVectors)staging;
#endif
    for (uint at = group * 128 + thread_index; at < round.vectors; at += 64 * 128) found[at] = packed_uint4(stored[at]);
}
#endif
