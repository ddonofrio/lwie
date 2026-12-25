// The expert step of a block, from the mixed rows to the streams, in three
// dispatches: route, the products of gate and up, and the product of down with
// the sum. This source follows expert_store/slots.metal and expert_pass.metal.
//
// The last two dispatches are encoded before the routes are known. `route`
// writes what they need, their size too. A tile of an expert that is not in the
// store comes last. Its threadgroups of gate and up wait for the host to read
// the expert, put it into its slot in the order `tiles`, and go on. A block can
// have both products in one dispatch instead, see FORMS.
//
//   ROWS    the most rows of a pass: 1, 2, 4, 8 or 16
//   SYSTEM  1 lets a running kernel see what the host writes, as in the expert
//           pass. With 0 the host has to write before the command starts
//   LATER   1 computes a missing expert in the order of the file, from where the
//           host read it, and converts it beside the products of down. With 0,
//           and in a block that misses more than the staging memory holds, its
//           threadgroups of gate and up convert it first. In two dispatches the
//           converting threadgroups free the room, while products of the same
//           dispatch may still read it. The host has to refill a room only after
//           the route of a later block, which runs after this dispatch
//   EACH_ROW  1 adds a row into the streams once its last expert has ended, so that
//           threadgroups share the rows. 0 adds all rows after the last expert. The
//           host takes that for one and two rows, which gain nothing from the other
//   ROUTE_GROUPS  threadgroups that share the experts of a router: 16, 32 or 64
//   SLICED  1 gives the router product threadgroups of its own for each four rows,
//           from five on
//   PACKED  1 adds the lanes of four rows in one reduction, from three rows on
//   JOINED  1 as in the title. 0 gives the choice of the experts and the sum
//           dispatches of their own
//   GUESSES 1 also writes, for each row, the best expert of the block that is
//           neither in the store nor used by the pass. 2 adds the best eight of
//           the next block's router on the same row. The host can read ahead
//           from them. 0 leaves both out
//   FORMS   which blocks get both products from one dispatch, whose down starts
//           beside the last threadgroups of gate and up: 0 none, 1 those that
//           miss no expert, 2 all. Its kernels are compiled apart, with CHAINED 2.
//           With LATER 1 they compute every missing expert in the order of the
//           file, and with 0 the threadgroups of gate and up convert it first, so
//           that a row rounds as if its experts had been there. They go in turns
//           if the staging memory does not hold all of a block
#ifndef ROWS
#define ROWS 16
#endif
#ifndef FORMS
#define FORMS 0
#endif
#ifndef LATER
#define LATER 0
#endif
#ifndef GUESSES
#define GUESSES 0
#endif
#ifndef SIGNALS
#define SIGNALS 0
#endif
#ifndef EACH_ROW
#define EACH_ROW 1
#endif
#ifndef ROUTE_GROUPS
#define ROUTE_GROUPS 16
#endif
#ifndef SLICED
#define SLICED 1
#endif
#ifndef PACKED
#define PACKED 1
#endif
// 1: less code runs for the choice of the experts and the lists after it. The results stay.
#ifndef SHORT_ROUTE
#define SHORT_ROUTE 0
#endif

// The rows of down that a threadgroup converts. Others of a chained dispatch read them.
#if CHAINED
typedef device coherent(device) packed_uint4 *DownVectors;
#else
typedef device packed_uint4 *DownVectors;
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
// Threadgroups of the router product. Each also rounds one row, so there are at least 16.
constant constexpr uint ROUTE_OUTPUTS = EXPERT_COUNT / ROUTE_GROUPS, ROUTE_SIMDS = 4;
// In place of its slot, a missing expert has this bit and its number among the missing.
constant constexpr uint WAITING = 0x80000000u;
// Experts that the staging memory holds.
constant constexpr uint ROOMS = 8;
// Threadgroups of 64 threads that a chained pass has for each tile, and those that
// convert an expert there.
constant constexpr uint CHAINED_IN = 16, CHAINED_DOWN = 32, CONVERTERS = 16;

// ../src/expert_step/shared.rs repeats the three structures below.
struct Pass {
    uint ticket;  // no other step has it
    uint rows;
    uint key;     // of the block's first expert
    uint polls;   // how often a threadgroup looks for a missing expert
    uint tiles;   // the tiles of a dispatch: ALL, RESIDENT or MISSING
    uint next;    // whether another block follows, for GUESSES 2
    uint plain;   // 1 writes the output of a row as it is, for a kernel after the step
                  // that adds it into the streams. `streams` is then a row and not four
    uint mixed;   // what the counts of the rows reach, for a route beside their mix
};
constant constexpr uint RESIDENT = 1, MISSING = 2;

struct Step {
    // Threadgroups of gate and up, of down, and of both chained, for each choice of tiles.
    uint groups[3][3][3];
    uint tiles;                // those of resident experts first
    uint resident;
    uint missing;              // missing experts
    uint later;                // those that the dispatch of down converts
    atomic_uint stalled;       // 1 once an expert did not come. Later steps then do nothing
    atomic_uint routed;        // router parts that ended
    // For each part of the outputs, the experts of each row that ended. Without
    // EACH_ROW the first count is of tiles.
    atomic_uint summed[32][MOST_ROWS];
    // For each missing expert, the threadgroups that have not left it, and then its slot.
    atomic_uint converting[MOST_USED];
    uint slot[MOST_USED];
    Tile tile[MOST_USED + 2];
    uint routes[MOST_ROWS * PLACES];
    uint place[MOST_ROWS * PLACES];     // the route of each expert of a row, best first, then the shared one
    float weights[MOST_ROWS * PLACES];
    uint chosen[MOST_USED];
    // Of a chained pass, for each tile: the parts of gate and up that ended, and
    // a mark for each part of down. All are zero between passes.
    atomic_uint states[(MOST_USED + 2) * (1 + CHAINED_DOWN)];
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
#define EARLY_ARGUMENTS device Counts &counts [[buffer(10)]], constant Pass &pass [[buffer(11)]],
#else
#define GUESS_ARGUMENTS
#define PASS_BUFFER 8
#define EARLY_ARGUMENTS device Counts &counts [[buffer(8)]], constant Pass &pass [[buffer(9)]],
#endif
// The rows of the mix, which can still be writing them.
#if SIGNALS
typedef device coherent(device) const float4 *MixedRows;
#define ROUTE_PASS EARLY_ARGUMENTS
#else
typedef device const float4 *MixedRows;
#define ROUTE_PASS constant Pass &pass [[buffer(PASS_BUFFER)]],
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

// The rows that a threadgroup of the router product takes.
constant constexpr uint SCORED = SLICED && ROWS > 4 ? 4 : ROWS;
typedef float Partial[ROUTE_SIMDS][ROUTE_OUTPUTS + 1][SCORED];

// Adds each value over the lanes.
inline void add_lanes(thread float (&values)[SCORED]) {
#if PACKED && ROWS >= 4
#pragma unroll
    for (uint first = 0; first < SCORED; first += 4) {
        const float4 all = simd_sum(float4(values[first], values[first + 1], values[first + 2], values[first + 3]));
#pragma unroll
        for (uint i = 0; i < 4; ++i) values[first + i] = all[i];
    }
#else
#pragma unroll
    for (uint r = 0; r < SCORED; ++r) values[r] = simd_sum(values[r]);
#endif
}

// Multiplies the outputs of a threadgroup, and in `extra` one more if `outputs` says so.
inline void multiply(device const float4 *router, device const float4 *extra, uint outputs, thread const float4 (&x)[SCORED][4],
                     device coherent(device) float *scores, uint stride, uint rows, uint group, uint simd, uint lane,
                     threadgroup Partial &partial) {
    const uint thread_index = simd * 32 + lane, at = thread_index * 4;
    for (uint o = 0; o < outputs; ++o) {
        device const float4 *weights = (o < ROUTE_OUTPUTS ? router + (group * ROUTE_OUTPUTS + o) * (WIDTH / 4) : extra) + at;
        float4 w[4];
#pragma unroll
        for (uint i = 0; i < 4; ++i) w[i] = weights[i];
        float sums[SCORED];
#pragma unroll
        for (uint r = 0; r < SCORED; ++r) sums[r] = dot(w[0], x[r][0]) + dot(w[1], x[r][1]) + dot(w[2], x[r][2]) + dot(w[3], x[r][3]);
        add_lanes(sums);
        if (lane != 0) continue;
#pragma unroll
        for (uint r = 0; r < SCORED; ++r) partial[simd][o][r] = sums[r];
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

// The scores of ROUTE_OUTPUTS experts for every row, and in the first threadgroup
// those of the shared expert's gate. Each thread multiplies 16 inputs. The threadgroups
// also round the rows for the expert passes, one each. `next_router` is null
// without a block to guess for.
inline void score(device const float4 *router, device const float4 *shared_router, device const float4 *next_router,
                  MixedRows input, device bfloat4 *rounded, device coherent(device) float *scores, uint first, uint rows,
                  uint group, uint simd, uint lane, threadgroup Partial &partial) {
    const uint at = (simd * 32 + lane) * 4;
    float4 x[SCORED][4];
#pragma unroll
    for (uint r = 0; r < SCORED; ++r) {
        const MixedRows row = input + min(r, rows - 1) * (WIDTH / 4) + at;
#pragma unroll
        for (uint i = 0; i < 4; ++i) x[r][i] = row[i];
        if (r == group && r < rows) {
#pragma unroll
            for (uint i = 0; i < 4; ++i) rounded[r * (WIDTH / 4) + at + i] = bfloat4(x[r][i]);
        }
    }
    multiply(router, shared_router, ROUTE_OUTPUTS + (group == 0 ? 1 : 0), x, scores + first * SCORES, SCORES, rows, group, simd, lane, partial);
#if GUESSES == 2
    if (next_router == nullptr) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    multiply(next_router, nullptr, ROUTE_OUTPUTS, x, scores + NEXT_SCORES + first * EXPERT_COUNT, EXPERT_COUNT, rows, group, simd, lane, partial);
#endif
}

struct Chosen {
    uint expert[MOST_ROWS][USED];
    float score[MOST_ROWS][USED];
    atomic_uint rows[EXPERT_COUNT];  // a bit for each row that chose the expert
    uint route[EXPERT_COUNT];        // the first route of each expert used
#if SHORT_ROUTE
    float power[MOST_ROWS][PLACES];  // of each score, and of the shared expert's gate
#endif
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

// Rows that a SIMD group chooses for at once, so that they share the waits of a
// reduction.
constant constexpr uint TOGETHER = ROWS > ROUTE_SIMDS ? ROWS / ROUTE_SIMDS : 1;

inline void most(thread float (&values)[TOGETHER]) {
#if ROWS <= 4
    values[0] = simd_max(values[0]);
#elif ROWS == 8
    const float2 all = simd_max(float2(values[0], values[1]));
    values[0] = all.x;
    values[1] = all.y;
#else
    const float4 all = simd_max(float4(values[0], values[1], values[2], values[3]));
#pragma unroll
    for (uint i = 0; i < 4; ++i) values[i] = all[i];
#endif
}

inline void least(thread uint (&values)[TOGETHER]) {
#if ROWS <= 4
    values[0] = simd_min(values[0]);
#elif ROWS == 8
    const uint2 all = simd_min(uint2(values[0], values[1]));
    values[0] = all.x;
    values[1] = all.y;
#else
    const uint4 all = simd_min(uint4(values[0], values[1], values[2], values[3]));
#pragma unroll
    for (uint i = 0; i < 4; ++i) values[i] = all[i];
#endif
}

// The best experts of rows simd, simd + 4 and so on, in the order of `best_left`.
inline void choose_rows(device coherent(device) const float *scores, uint rows, uint simd, uint lane, threadgroup Chosen &chosen) {
    float own[TOGETHER][8], best[TOGETHER];
    uint taken[TOGETHER], first[TOGETHER];
#pragma unroll
    for (uint t = 0; t < TOGETHER; ++t) {
        const uint r = min(simd + t * ROUTE_SIMDS, rows - 1);
#pragma unroll
        for (uint i = 0; i < 8; ++i) own[t][i] = scores[r * SCORES + lane * 8 + i];
        taken[t] = 0;
    }
#if SHORT_ROUTE
#pragma nounroll
    for (uint k = 0; k < USED; ++k) {
        float lane_best[TOGETHER];
        uint lane_first[TOGETHER];
#pragma unroll
        for (uint t = 0; t < TOGETHER; ++t) {
            // Strictly better, so the first of equal scores stays.
            lane_best[t] = -FLT_MAX;
            lane_first[t] = 0;
#pragma unroll
            for (uint i = 0; i < 8; ++i)
                if (!(taken[t] >> i & 1) && own[t][i] > lane_best[t]) {
                    lane_best[t] = own[t][i];
                    lane_first[t] = i;
                }
            best[t] = lane_best[t];
        }
        most(best);
#pragma unroll
        for (uint t = 0; t < TOGETHER; ++t) {
            const uint left = ~taken[t] & 0xFFu;
            first[t] = EXPERT_COUNT - 1;
            // Of scores that are no numbers the first ones go, so no expert comes twice.
            if (best[t] == -FLT_MAX) {
                if (left != 0) first[t] = lane * 8 + ctz(left);
            } else if (lane_best[t] == best[t]) {
                first[t] = lane * 8 + lane_first[t];
            }
        }
        least(first);
#pragma unroll
        for (uint t = 0; t < TOGETHER; ++t) {
            const uint r = simd + t * ROUTE_SIMDS;
            if (first[t] / 8 == lane) taken[t] |= 1u << first[t] % 8;
            if (lane == 0 && r < rows) {
                chosen.expert[r][k] = first[t];
                chosen.score[r][k] = best[t];
            }
        }
    }
#else
    for (uint k = 0; k < USED; ++k) {
#pragma unroll
        for (uint t = 0; t < TOGETHER; ++t) {
            best[t] = -FLT_MAX;
#pragma unroll
            for (uint i = 0; i < 8; ++i)
                if (!(taken[t] >> i & 1)) best[t] = max(best[t], own[t][i]);
        }
        most(best);
#pragma unroll
        for (uint t = 0; t < TOGETHER; ++t) {
            // Of scores that are no numbers the first ones go, so no expert comes twice.
            first[t] = EXPERT_COUNT - 1;
#pragma unroll
            for (uint i = 8; i-- > 0;)
                if (!(taken[t] >> i & 1) && (own[t][i] == best[t] || best[t] == -FLT_MAX)) first[t] = lane * 8 + i;
        }
        least(first);
#pragma unroll
        for (uint t = 0; t < TOGETHER; ++t) {
            const uint r = simd + t * ROUTE_SIMDS;
            if (first[t] / 8 == lane) taken[t] |= 1u << first[t] % 8;
            if (lane == 0 && r < rows) {
                chosen.expert[r][k] = first[t];
                chosen.score[r][k] = best[t];
            }
        }
    }
#endif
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

// The dispatch of down also has the groups that convert `later` experts. A
// chained block has two dispatches that run beside each other: one for its
// resident experts and one for those it misses.
inline void set_groups(device Step *step, uint choice, uint tiles, uint later, uint chained) {
    const uint sizes[3] = {tiles * GATE_UP_GROUPS, (tiles + later) * DOWN_GROUPS, chained};
#pragma unroll
    for (uint product = 0; product < 3; ++product) {
        step->groups[choice][product][0] = sizes[product];
        if (!SHORT_ROUTE) step->groups[choice][product][1] = step->groups[choice][product][2] = 1;
    }
}

// The tiles of an expert with `count` rows.
inline uint tiles_of(uint count) {
    if (SHORT_ROUTE && ROWS <= TILE_ROWS) return 1;
    return (count + TILE_ROWS - 1) / TILE_ROWS;
}

// The tiles of the used experts and their entries of the record, for the lanes of
// one SIMD group. `total` has the tiles and rows of the resident experts and of the
// missing ones, and `all_used` how many experts there are and how many are missing.
inline void set_tiles(device const uint *table, device Step *step, HostWords record, constant Pass &pass, uint lane,
                      uint shared_tiles, thread uint4 &total, thread uint2 &all_used, threadgroup Chosen &chosen) {
    const uint rows = pass.rows;
    uint4 own = 0;
    uint2 used = 0;  // experts, and those that are missing
#if SHORT_ROUTE
    // The slots wait in the place of the routes: another load could find another slot.
#pragma nounroll
    for (uint expert = lane * 8; expert < lane * 8 + 8; ++expert) {
        const uint count = popcount(atomic_load_explicit(&chosen.rows[expert], memory_order_relaxed));
        if (count == 0) continue;
        const uint slot = table[expert], tiles = tiles_of(count);
        const bool missing = slot == LWIE_ABSENT;
        chosen.route[expert] = slot;
        own += missing ? uint4(0, 0, tiles, count) : uint4(tiles, count, 0, 0);
        used += uint2(1, missing ? 1 : 0);
    }
#else
    uint own_rows[8], this_slot[8];
#pragma unroll
    for (uint i = 0; i < 8; ++i) {
        own_rows[i] = atomic_load_explicit(&chosen.rows[lane * 8 + i], memory_order_relaxed);
        this_slot[i] = table[lane * 8 + i];
        const uint count = popcount(own_rows[i]), tiles = tiles_of(count);
        if (count == 0) continue;
        const bool missing = this_slot[i] == LWIE_ABSENT;
        own += missing ? uint4(0, 0, tiles, count) : uint4(tiles, count, 0, 0);
        used += uint2(1, missing ? 1 : 0);
    }
#endif
    total = simd_sum(own);
    all_used = simd_sum(used);
    uint4 next = simd_prefix_exclusive_sum(own);
    uint2 next_used = simd_prefix_exclusive_sum(used);
    const bool chained = FORMS == 2 || (FORMS == 1 && all_used.y == 0);
    const uint later = LATER && !chained && all_used.y <= ROOMS ? all_used.y : 0;
    next += uint4(shared_tiles, rows, total.x + shared_tiles, total.y + rows);
    for (uint i = 0; i < 8; ++i) {
        const uint expert = lane * 8 + i;
#if SHORT_ROUTE
        const uint count = popcount(atomic_load_explicit(&chosen.rows[expert], memory_order_relaxed)), own_slot = chosen.route[expert];
#else
        const uint count = popcount(own_rows[i]), own_slot = this_slot[i];
#endif
        if (count == 0) continue;
        const bool missing = own_slot == LWIE_ABSENT;
        const uint tile = missing ? next.z : next.x, route = missing ? next.w : next.y;
        const uint slot = missing ? WAITING | next_used.y : own_slot, tiles = tiles_of(count);
        record[next_used.x] = (pass.key + expert) | count << 16;
        if (missing) {
            const uint leaving = chained ? (LATER ? CONVERTERS + tiles * CHAINED_DOWN : tiles * CHAINED_IN) : later > 0 ? DOWN_GROUPS : tiles * GATE_UP_GROUPS;
            atomic_store_explicit(&step->converting[next_used.y], leaving, memory_order_relaxed);
            step->slot[next_used.y] = LWIE_ABSENT;
        }
        for (uint t = 0; t < tiles; ++t) step->tile[tile + t] = Tile{slot, route + t * TILE_ROWS, min(count - t * TILE_ROWS, TILE_ROWS), 0};
        chosen.route[expert] = route;
        next += missing ? uint4(0, 0, tiles, count) : uint4(tiles, count, 0, 0);
        next_used += uint2(1, missing ? 1 : 0);
    }
    if (lane < shared_tiles)
        step->tile[lane] = Tile{0, lane * TILE_ROWS, min(rows - lane * TILE_ROWS, TILE_ROWS), 1};
}

// Picks the best experts of each row from all scores, and writes the work of the
// passes and the record for the host. One threadgroup of four SIMD groups.
inline void choose(device coherent(device) const float *scores, device const uint *table, device Step *step, HostWords record,
                   HostWords guesses, constant Pass &pass, uint simd, uint lane, threadgroup Chosen &chosen) {
    const uint thread_index = simd * 32 + lane, rows = pass.rows;
    choose_rows(scores, rows, simd, lane, chosen);
    for (uint e = thread_index; e < EXPERT_COUNT; e += ROUTE_SIMDS * 32) atomic_store_explicit(&chosen.rows[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint index = thread_index; index < rows * USED; index += ROUTE_SIMDS * 32) {
        const uint expert = chosen.expert[index / USED][index % USED];
        atomic_fetch_or_explicit(&chosen.rows[expert], 1u << index / USED, memory_order_relaxed);
        step->chosen[index] = expert;
    }
#if SHORT_ROUTE
    for (uint index = thread_index; index < rows * PLACES; index += ROUTE_SIMDS * 32) {
        const uint r = index / PLACES, k = index % PLACES;
        chosen.power[r][k] = precise::exp(k < USED ? chosen.score[r][k] - chosen.score[r][0] : -scores[r * SCORES + EXPERT_COUNT]);
    }
    if (thread_index < 9) step->groups[thread_index / 3][thread_index % 3][1] = step->groups[thread_index / 3][thread_index % 3][2] = 1;
#else
    if (thread_index < rows) {
        const uint r = thread_index;
        float weights[USED], sum = 0.0f;
#pragma unroll
        for (uint k = 0; k < USED; ++k) sum += weights[k] = precise::exp(chosen.score[r][k] - chosen.score[r][0]);
#pragma unroll
        for (uint k = 0; k < USED; ++k) step->weights[r * PLACES + k] = weights[k] / sum;
        step->weights[r * PLACES + USED] = 1.0f / (1.0f + precise::exp(-scores[r * SCORES + EXPERT_COUNT]));
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
#if SHORT_ROUTE
    if (thread_index < rows) {
        const uint r = thread_index;
        float sum = 0.0f;
#pragma nounroll
        for (uint k = 0; k < USED; ++k) sum += chosen.power[r][k];
#pragma nounroll
        for (uint k = 0; k < USED; ++k) step->weights[r * PLACES + k] = chosen.power[r][k] / sum;
        step->weights[r * PLACES + USED] = 1.0f / (1.0f + chosen.power[r][USED]);
    }
#endif
#if GUESSES
    guess(scores, table, guesses, pass, simd, lane, chosen);
#endif

    // Tiles and routes of the resident experts and of the missing ones. The first
    // SIMD group counts them, and then all threads place the experts of the rows.
    // The shared expert goes first, which is faster at any number of rows (issue 52).
    const uint shared_tiles = (rows + TILE_ROWS - 1) / TILE_ROWS;
    uint4 total = 0;
    uint2 all_used = 0;
    if (simd == 0) set_tiles(table, step, record, pass, lane, shared_tiles, total, all_used, chosen);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint index = thread_index; index < rows * USED; index += ROUTE_SIMDS * 32) {
        const uint row = index / USED, expert = chosen.expert[row][index % USED];
        const uint before = atomic_load_explicit(&chosen.rows[expert], memory_order_relaxed) & ((1u << row) - 1);
        const uint route = chosen.route[expert] + popcount(before);
        step->routes[route] = row;
        step->place[row * PLACES + index % USED] = route;
    }
    if (thread_index < rows) {
        step->routes[thread_index] = thread_index;
        step->place[thread_index * PLACES + USED] = thread_index;
    }
    fence_with_host();
    threadgroup_barrier(mem_flags::mem_device);
    if (thread_index != 0) return;
    const bool chained = FORMS == 2 || (FORMS == 1 && all_used.y == 0);
    const uint later = LATER && !chained && all_used.y <= ROOMS ? all_used.y : 0;
    const uint stalled = atomic_load_explicit(&step->stalled, memory_order_relaxed);
    const uint resident = total.x + shared_tiles, tiles = resident + total.z;
    step->tiles = tiles;
    step->resident = resident;
    step->missing = all_used.y;
    step->later = later;
    const uint apart = stalled || chained ? 0 : 1, together = stalled || !chained ? 0 : 1;
    // In turns, the converters follow each tile and not each expert.
    const uint converters = LATER ? (all_used.y > ROOMS ? total.z : all_used.y) * CONVERTERS : 0;
    set_groups(step, 0, apart * tiles, apart * later, 0);
    set_groups(step, RESIDENT, apart * resident, 0, together * resident * (CHAINED_IN + CHAINED_DOWN));
    set_groups(step, MISSING, apart * total.z, apart * later, together * (total.z * (CHAINED_IN + CHAINED_DOWN) + converters));
    record[RECORD_USED] = all_used.x;
    record[RECORD_MISSING] = all_used.y;
    record[RECORD_STALLED] = stalled;
    fence_with_host();
    record[RECORD_TICKET] = pass.ticket;
    fence_with_host();
}

// The grid is ROUTE_GROUPS threadgroups of 128 threads, with SLICED for each four rows.
// With SIGNALS it starts beside the mix that writes its rows, and a SIMD group waits
// for its 512 columns.
kernel void lwie_expert_route(
    device const float4 *router [[buffer(0)]],
    device const float4 *shared_router [[buffer(1)]],
    MixedRows input [[buffer(2)]],
    device const uint *table [[buffer(3)]],
    device bfloat4 *rounded [[buffer(4)]],
    device coherent(device) float *scores [[buffer(5)]],
    device Step *step [[buffer(6)]],
    HostWords record [[buffer(7)]],
    GUESS_ARGUMENTS
    ROUTE_PASS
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
#if SIGNALS
    await(counts, (simd * 32 + lane) * 16, pass.mixed, pass.polls, lane);
#endif
    threadgroup Partial partial;
#if SLICED
    const uint first = group / ROUTE_GROUPS * SCORED, groups = (pass.rows + SCORED - 1) / SCORED * ROUTE_GROUPS;
    score(router, shared_router, next, input + first * (WIDTH / 4), rounded + first * (WIDTH / 4), scores, first,
          min(pass.rows - first, SCORED), group % ROUTE_GROUPS, simd, lane, partial);
#else
    const uint groups = ROUTE_GROUPS;
    score(router, shared_router, next, input, rounded, scores, 0, pass.rows, group, simd, lane, partial);
#endif
#if JOINED
    threadgroup uint before;
    threadgroup Chosen chosen;
    if (ends(step->routed, groups, simd * 32 + lane, before)) choose(scores, table, step, record, guesses, pass, simd, lane, chosen);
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

// Counts a threadgroup that has read an expert's room for the last time. The last
// of them tells the host. One thread calls this, after a barrier.
inline void leave_room(HostWords freed, device Step *step, constant Pass &pass, uint missing) {
    if (atomic_fetch_sub_explicit(&step->converting[missing], 1u, memory_order_relaxed) != 1) return;
    fence_with_host();
    freed[missing] = pass.ticket;
    fence_with_host();
}

// Writes one of 16 parts of an expert that has arrived, 32 rows of gate and of
// up and 128 of down, into its slot, leaves its room and returns the slot. Of an
// expert with two tiles, the threadgroups of both write each part. That is no race
// that matters: the bytes are equal, so a reader finds them whoever came last.
inline uint store_part(FromHost arrival, device const uchar *staging, HostWords freed, device const LwieChunk *chunks,
                       device uint *table, device Step *step, constant Pass &pass, uint missing, uint part, uint thread_index,
                       threadgroup uint4 *copy) {
    const uint slot = arrival[ARRIVAL_SLOT], key = arrival[ARRIVAL_KEY], evicted = arrival[ARRIVAL_EVICTED];
    device uchar *expert = const_cast<device uchar *>(lwie_slot(chunks, slot));
    if (!arrival[ARRIVAL_CONVERTED]) {
#pragma unroll
        for (uint matrix = 0; matrix < 2; ++matrix)
            convert_gate_up_rows<SIMDS * 32>((Staged)(staging + arrival[ARRIVAL_GATE + matrix] + part * (GATE_BYTES / CONVERTERS)),
                                             expert + matrix * GATE_BYTES, part, thread_index);
        constexpr uint down_tiles = WIDTH / 32 / CONVERTERS;
        for (uint tile = part * down_tiles; tile < (part + 1) * down_tiles; ++tile) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            convert_down_rows<SIMDS * 32>((StagedVectors)(staging + arrival[ARRIVAL_DOWN] + tile * DOWN_TILE),
                                          (DownVectors)(expert + 2 * GATE_BYTES + tile * DOWN_TILE), copy, thread_index);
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
        leave_room(freed, step, pass, missing);
    }
    return slot;
}

#if LATER
typedef Bytes<STORED> FromStaging;

// The products of an expert in the order of the file. Below MATRIX_FROM rows the
// lanes share an output there, because its bytes are consecutive.
inline void stored_gate_up(FromStaging gate, FromStaging up, GateRows source, HiddenOut hidden, uint simd_group,
                           Pairs pairs, uint lane, threadgroup Exchange *exchange) {
    constexpr uint F = IQ4_XS | STORED;
#if MATRIX_FROM <= 8
    if (source.rows >= MATRIX_FROM) {
        gate_up_tile<F>(gate, up, source, hidden, simd_group, pairs, lane, nullptr, exchange);
        return;
    }
#endif
    const uint first = simd_group * (32 / PIECES);
    const uint rows = form_rows(source.rows);
    if (rows == 1) gate_up_rows<F, 1>(gate, up, source, hidden, first, pairs, lane);
    else if (rows == 2) gate_up_rows<F, 2>(gate, up, source, hidden, first, pairs, lane);
#if MATRIX_FROM > 3
    else if (rows <= 4) gate_up_rows<F, 4>(gate, up, source, hidden, first, pairs, lane);
    else gate_up_rows<F, 8>(gate, up, source, hidden, first, pairs, lane);
#endif
}

inline void stored_down(FromStaging down, HiddenRows source, OutputRows output, uint first, uint lane,
                        threadgroup RowSums &sums, threadgroup GroupScales *staged) {
    constexpr uint F = Q4_K | STORED;
#if MATRIX_FROM <= 8
    if (source.rows >= MATRIX_FROM) {
        down_tile<F>(down, source, output, first, nullptr, lane, sums, staged);
        return;
    }
#endif
    const uint rows = form_rows(source.rows);
    if (rows == 1) down_rows<F, 1>(down, source, output, first, nullptr, lane);
    else if (rows == 2) down_rows<F, 2>(down, source, output, first, nullptr, lane);
#if MATRIX_FROM > 3
    else if (rows <= 4) down_rows<F, 4>(down, source, output, first, nullptr, lane);
    else down_rows<F, 8>(down, source, output, first, nullptr, lane);
#endif
}
#endif

// Adds an output of a row into its streams, each expert times its weight: the
// best one first and the shared one last. Or writes it, if `plain`.
inline void add_output(device const Step *step, device coherent(device) const Output *outputs, device const float *stream_weights,
                       device float *streams, bool plain, uint r, uint column) {
    float sum = 0.0f;
#pragma unroll
    for (uint k = 0; k < PLACES; ++k)
        sum += FROM_OUTPUT(outputs[step->place[r * PLACES + k] * WIDTH + column]) * step->weights[r * PLACES + k];
    if (plain) {
        streams[r * WIDTH + column] = sum;
        return;
    }
#pragma unroll
    for (uint s = 0; s < STREAMS; ++s) streams[(r * STREAMS + s) * WIDTH + column] += stream_weights[r * STREAMS + s] * sum;
}

// Counts the rows of a tile that has ended for one part of the outputs. Adds
// those that no other expert is still missing.
inline void end_rows(device Step *step, Tile tile, uint part, device coherent(device) const Output *outputs,
                     device const float *stream_weights, device float *streams, bool plain, uint simd, uint lane, uint column,
                     threadgroup uint &ready) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (simd == 0) {
        uint own = 0;
        if (lane < tile.rows) {
            device atomic_uint &count = step->summed[part][step->routes[tile.first_route + lane]];
            if (atomic_fetch_add_explicit(&count, 1u, memory_order_relaxed) == PLACES - 1) {
                atomic_store_explicit(&count, 0u, memory_order_relaxed);
                own = 1u << lane;
            }
        }
        own = simd_or(own);
        if (lane == 0) ready = own;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ready == 0) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint left = ready; left != 0; left &= left - 1)
        add_output(step, outputs, stream_weights, streams, plain, step->routes[tile.first_route + ctz(left)], column);
}

inline void add_outputs(device const Step *step, device coherent(device) const Output *outputs, device const float *stream_weights,
                        device float *streams, bool plain, uint rows, uint column) {
    for (uint r = 0; r < rows; ++r) add_output(step, outputs, stream_weights, streams, plain, r, column);
}

#if !CHAINED
static_assert(GATE_UP_GROUPS == CONVERTERS && (!LATER || DOWN_GROUPS == CONVERTERS), "an expert is converted in as many parts");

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
        stored_gate_up((FromStaging)(staging + arrival[ARRIVAL_GATE]), (FromStaging)(staging + arrival[ARRIVAL_UP]),
                       source, rows, simd_group, local_pairs, lane, exchange);
        return;
    }
#endif
    device const uchar *expert = lwie_slot(chunks, tile.slot);
    gate_up_tile<IQ4_XS>(expert, expert + GATE_BYTES, source, rows, simd_group, local_pairs, lane, nullptr, exchange);
}

// The grid is DOWN_GROUPS threadgroups for each tile. The last one of all tiles
// for its 128 outputs adds them into the streams. DOWN_GROUPS more follow for
// each expert that is converted here.
kernel void lwie_expert_step_out(
    device const LwieChunk *chunks [[buffer(0)]],
    device const uchar *shared_down [[buffer(1)]],
    device const Hidden *hidden [[buffer(2)]],
    device coherent(device) Output *outputs [[buffer(3)]],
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
            stored_down((FromStaging)(staging + arrival[ARRIVAL_DOWN]), source, rows, first, lane, sums[simd], own);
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
    const uint column = part * SIMDS * 32 + thread_index;
#if EACH_ROW
    end_rows(step, tile, part, outputs, stream_weights, streams, pass.plain, simd, lane, column, before);
#else
    if (ends(step->summed[part][0], step->tiles, thread_index, before))
        add_outputs(step, outputs, stream_weights, streams, pass.plain, pass.rows, column);
#endif
#endif
}
#else
static_assert(GATE_UP_GROUPS == CHAINED_IN && DOWN_GROUPS == CHAINED_DOWN, "the route counts these threadgroups");

struct Dense {
    device const uchar *gate, *up, *down;
};

// The products of a tile, for a threadgroup of either chained kernel. `Missing`
// says which one, and `arrival` tells where a missing expert is.
struct Chained {
    device const LwieChunk *chunks;
    Dense shared;
    device const bfloat *input;
    HiddenOut hidden;
    device coherent(device) Output *outputs;
    device Step *step;
    device const float *stream_weights;
    device float *streams;
    device uint *table;
    FromHost arrivals;
    device const uchar *staging;
    HostWords freed;
    constant Pass *pass;
    uint simd, lane;

    // Of a missing expert, the slot if it has the converted bytes.
    template <bool Missing>
    bool in_store(Tile tile, thread FromHost &arrival, thread uint &slot) const thread {
        slot = tile.slot;
        if (!Missing) return true;
        arrival = arrivals + (tile.slot & ~WAITING) * ARRIVAL_WORDS;
        slot = arrival[ARRIVAL_SLOT];
        return !LATER || arrival[ARRIVAL_CONVERTED];
    }

    template <bool Missing>
    void gate_up(Tile tile, uint part, Pairs pairs, threadgroup Exchange *exchange) const thread {
        const GateRows source{input, step->routes + tile.first_route, tile.rows};
        const HiddenOut rows = hidden + tile.first_route * INNER;
        const uint simd_group = part * SIMDS + simd;
        if (tile.shared) {
            gate_up_tile<Q8_0>(shared.gate, shared.up, source, rows, simd_group, pairs, lane, nullptr, exchange);
            return;
        }
        FromHost arrival;
        uint slot;
        if (in_store<Missing>(tile, arrival, slot)) {
            device const uchar *expert = lwie_slot(chunks, slot);
            gate_up_tile<IQ4_XS>(expert, expert + GATE_BYTES, source, rows, simd_group, pairs, lane, nullptr, exchange);
        } else {
#if LATER
            stored_gate_up((FromStaging)(staging + arrival[ARRIVAL_GATE]), (FromStaging)(staging + arrival[ARRIVAL_UP]),
                       source, rows, simd_group, pairs, lane, exchange);
#endif
        }
    }

    // One part of down. The last one of all tiles for its outputs adds them into
    // the streams. `found` is false for an expert that has not come.
    template <bool Missing>
    void down(Tile tile, uint part, bool found, threadgroup DownMemory &memory, threadgroup uint &before) const thread {
        const uint first = (part * SIMDS + simd) * 32, thread_index = simd * 32 + lane;
        const HiddenRows source{hidden + tile.first_route * INNER, tile.rows};
        const OutputRows rows = (OutputRows)(outputs + tile.first_route * WIDTH);
        // Without LATER, threadgroups of this dispatch convert a missing expert.
        constexpr uint Weights = Missing && !LATER ? Q4_K | FRESH : Q4_K;
        threadgroup RowSums &sums = memory.sums[simd];
        threadgroup GroupScales *staged = memory.staged + (STAGES ? simd : 0);
        FromHost arrival;
        uint slot;
        if (tile.shared)
            down_tile<Q8_0>(shared.down, source, rows, first, nullptr, lane, sums, staged);
        else if (found && in_store<Missing>(tile, arrival, slot))
            down_tile<Weights>((Bytes<Weights>)(lwie_slot(chunks, slot) + 2 * GATE_BYTES), source, rows, first, nullptr, lane, sums, staged);
#if LATER
        else if (found)
            stored_down((FromStaging)(staging + arrival[ARRIVAL_DOWN]), source, rows, first, lane, sums, staged);
#endif
        if (LATER && Missing && found) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (thread_index == 0) leave_room(freed, step, *pass, tile.slot & ~WAITING);
        }
#if JOINED
        const uint column = part * SIMDS * 32 + thread_index;
#if EACH_ROW
        end_rows(step, tile, part, outputs, stream_weights, streams, pass->plain, simd, lane, column, before);
#else
        if (ends(step->summed[part][0], step->tiles, thread_index, before))
            add_outputs(step, outputs, stream_weights, streams, pass->plain, pass->rows, column);
#endif
#endif
    }
};

struct ChainedMemory {
    PassMemory pass;
    uint marks[DOWN_GROUPS];
    uint before, found;
};

// A threadgroup of gate and up. The last one of a tile sets a mark for each part
// of down, and computes those whose threadgroups have given up their wait.
template <bool Missing>
inline void chained_in(Chained at, Tile tile, uint part, device atomic_uint *state, constant half2 *pairs,
                       threadgroup ChainedMemory &memory, threadgroup uint4 *copy) {
    const uint thread_index = at.simd * 32 + at.lane;
    bool found = true;
    if (Missing) {
        const FromHost arrival = at.arrivals + (tile.slot & ~WAITING) * ARRIVAL_WORDS;
        found = arrives(arrival, at.step, *at.pass, thread_index, memory.found);
    }
    if (found) {
        for (uint i = thread_index; i < 256; i += SIMDS * 32) memory.pass.gate_up.pairs[i] = pairs[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if !LATER
        // Each threadgroup multiplies with the part of gate and up that it converts.
        if (Missing) {
            const uint missing = tile.slot & ~WAITING;
            store_part(at.arrivals + missing * ARRIVAL_WORDS, at.staging, at.freed, at.chunks, at.table, at.step, *at.pass,
                       missing, part, thread_index, copy);
        }
#endif
        at.gate_up<Missing>(tile, part, memory.pass.gate_up.pairs, memory.pass.gate_up.exchange);
    }
    if (!ends(*state, GATE_UP_GROUPS, thread_index, memory.before)) return;
    if (thread_index < DOWN_GROUPS) {
        const uint mark = atomic_exchange_explicit(state + 1 + thread_index, READY, memory_order_relaxed);
        if (mark == LEFT) atomic_store_explicit(state + 1 + thread_index, 0u, memory_order_relaxed);
        memory.marks[thread_index] = mark;
    }
    for (uint down = 0; down < DOWN_GROUPS; ++down) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (memory.marks[down] == LEFT) at.down<Missing>(tile, down, found, memory.pass.down, memory.before);
    }
}

// A threadgroup of down. It polls its mark a bounded number of times, and then
// leaves its work to the threadgroup that ends gate and up.
template <bool Missing>
inline void chained_down(Chained at, Tile tile, uint part, device atomic_uint *state, threadgroup ChainedMemory &memory) {
    const uint thread_index = at.simd * 32 + at.lane;
    device atomic_uint *own = state + 1 + part;
    if (thread_index == 0) {
        uint mark = 0;
        for (uint poll = 0; poll < POLLS && mark != READY; ++poll) mark = atomic_load_explicit(own, memory_order_relaxed);
        if (mark != READY) mark = atomic_exchange_explicit(own, LEFT, memory_order_relaxed);
        if (mark == READY) atomic_store_explicit(own, 0u, memory_order_relaxed);
        memory.marks[0] = mark;
        // The threads have to agree. The pass is lost if any expert has not come.
        memory.found = !Missing || !atomic_load_explicit(&at.step->stalled, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (memory.marks[0] != READY) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (Missing) fence_with_host();
    threadgroup_barrier(mem_flags::mem_device);
    at.down<Missing>(tile, part, memory.found, memory.pass.down, memory.before);
}

#define CHAINED_ARGUMENTS                                       \
    device const LwieChunk *chunks [[buffer(0)]],               \
    device const uchar *shared_gate [[buffer(1)]],              \
    device const uchar *shared_up [[buffer(2)]],                \
    device const uchar *shared_down [[buffer(3)]],              \
    device const bfloat *input [[buffer(4)]],                   \
    HiddenOut hidden [[buffer(5)]],                             \
    device coherent(device) Output *outputs [[buffer(6)]],       \
    constant half2 *pairs [[buffer(7)]],                        \
    device Step *step [[buffer(8)]],                            \
    device const float *stream_weights [[buffer(9)]],           \
    device float *streams [[buffer(10)]],                       \
    device uint *table [[buffer(11)]],                          \
    FromHost arrivals [[buffer(12)]],                           \
    device const uchar *staging [[buffer(13)]],                 \
    HostWords freed [[buffer(14)]],                             \
    constant Pass &pass [[buffer(15)]],                         \
    uint group [[threadgroup_position_in_grid]],                \
    uint simd [[simdgroup_index_in_threadgroup]],               \
    uint lane [[thread_index_in_simdgroup]]
#define CHAINED_VALUES                                                                                                     \
    const Chained at{chunks, Dense{shared_gate, shared_up, shared_down}, input, hidden, outputs, step, stream_weights,      \
                     streams, table, arrivals, staging, freed, &pass, simd, lane}

// The resident experts of a block, first the threadgroups of gate and up of every
// tile and then those of down. The idea is Splash's.
kernel void lwie_expert_step_resident(CHAINED_ARGUMENTS) {
    CHAINED_VALUES;
    threadgroup ChainedMemory memory;
    const uint all_in = step->resident * CHAINED_IN;
    const uint index = group < all_in ? group / CHAINED_IN : (group - all_in) / CHAINED_DOWN;
    device atomic_uint *state = step->states + index * (1 + CHAINED_DOWN);
    if (group < all_in) chained_in<false>(at, step->tile[index], group % CHAINED_IN, state, pairs, memory, nullptr);
    else chained_down<false>(at, step->tile[index], (group - all_in) % CHAINED_DOWN, state, memory);
}

// The missing experts, beside them. After the two products come the threadgroups
// that convert each expert into its slot. If the staging memory does not hold all
// experts, the host reads them in turns, and all threadgroups of a tile come
// before those of the next: a later turn waits for the rooms of an earlier one.
kernel void lwie_expert_step_missing(CHAINED_ARGUMENTS) {
    CHAINED_VALUES;
    constexpr uint each = CHAINED_IN + CHAINED_DOWN + (LATER ? CONVERTERS : 0);
    const uint tiles = step->tiles - step->resident, all_in = tiles * CHAINED_IN, products = all_in + tiles * CHAINED_DOWN;
    uint index, part;  // the tile, or without turns the expert to convert
    bool begins, converts;
    if (step->missing > ROOMS) {
        index = group / each;
        part = group % each;
        begins = part < CHAINED_IN;
        converts = part >= CHAINED_IN + CHAINED_DOWN;
        part -= begins ? 0 : converts ? CHAINED_IN + CHAINED_DOWN : CHAINED_IN;
    } else {
        begins = group < all_in;
        converts = group >= products;
        const uint first = begins ? 0 : converts ? products : all_in, share = begins ? CHAINED_IN : converts ? CONVERTERS : CHAINED_DOWN;
        index = (group - first) / share;
        part = (group - first) % share;
    }
    threadgroup ChainedMemory memory;
    threadgroup uint4 copy[DOWN_VECTORS];
    if (converts) {
        uint missing = index;
        if (step->missing > ROOMS) {
            const device Tile *tile = step->tile + step->resident + index;
            if (index > 0 && tile[-1].slot == tile->slot) return;  // more rows of the same expert
            missing = tile->slot & ~WAITING;
        }
        const FromHost arrival = arrivals + missing * ARRIVAL_WORDS;
        if (!arrives(arrival, step, pass, simd * 32 + lane, memory.found)) return;
        store_part(arrival, staging, freed, chunks, table, step, pass, missing, part, simd * 32 + lane, copy);
        return;
    }
    const Tile tile = step->tile[step->resident + index];
    device atomic_uint *state = step->states + (step->resident + index) * (1 + CHAINED_DOWN);
    if (begins) chained_in<true>(at, tile, part, state, pairs, memory, copy);
    else chained_down<true>(at, tile, part, state, memory);
}
#endif

#if !JOINED
// 16 threadgroups of 128 threads, with the places of `lwie_expert_step_out`.
kernel void lwie_expert_sum(
    device coherent(device) const Output *outputs [[buffer(3)]],
    device const Step *step [[buffer(4)]],
    device const float *stream_weights [[buffer(5)]],
    device float *streams [[buffer(6)]],
    constant Pass &pass [[buffer(7)]],
    uint column [[thread_position_in_grid]]) {
    add_outputs(step, outputs, stream_weights, streams, pass.plain, pass.rows, column);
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
    const StagedVectors stored = (StagedVectors)staging;
    for (uint at = group * 128 + thread_index; at < round.vectors; at += 64 * 128) found[at] = packed_uint4(stored[at]);
}
#endif
