// The routed experts for the rows of a prompt chunk. The host compiles this after
// ../expert_store/slots.metal and ../expert_pass.metal, whose decoders it uses.
//
// A tile is an expert with up to 16 * SETS of its rows. The experts of a block run
// in parts: those of the store and those that lie in a staging room, in the order
// of the file. Both kinds have their own list of tiles and their own compilation:
//
//   LAYOUT  4 reads the slots of the store, 0 a staging room
//   SETS    sets of 16 rows that share one decode of an expert
//   IN_BLOCKS, OUT_BLOCKS  threadgroups of a tile for gate with up, and for down
//   OUTPUT_BF16  1 stores the output rows in BF16
//   SUM_EIGHTS   1: with OUTPUT_BF16, the sum loads eight values at once, and the
//                weights of a row once

#ifndef SETS
#define SETS 4
#endif
#ifndef IN_BLOCKS
#define IN_BLOCKS 4
#endif
#ifndef OUT_BLOCKS
#define OUT_BLOCKS 8
#endif
#define FROM_ROOM (LAYOUT == 0)

constant constexpr uint EXPERT_COUNT = 256, USED = 8, PLACES = USED + 1;
constant constexpr uint SET = 16, TILE = SETS * SET, HELD = 16, GROUP_SIMDS = 8, LANES = 32;
constant constexpr uint ROOM = 32;                       // experts of a staging room
constant constexpr uint NOT_NOW = 0xFFFFFFFFu, IN_ROOM = 0x80000000u;

// plan.rs has the numbers of a part in the same order.
struct Part {
    uint rows;
    uint first;                // whether the block has no sum of an earlier part
    uint most;                 // tiles that the memory holds
    uint sources[EXPERT_COUNT];  // a slot, a place in the room with IN_ROOM, or NOT_NOW
    uint places[ROOM][3];      // where gate, up and down start in the room
};

struct PromptTile {
    uint source;
    uint first;  // its rows in the list of routes
    uint rows;
};

struct Work {
    uint groups[2][2][3];  // of slots and of the room, for gate with up and for down
    PromptTile tiles[1];   // those of slots, and from the last one back those of the room
};

// Sorts the routes of a chunk by expert, and those of an expert by row. Every
// thread scans all of them for its own expert, so the order never changes.
//
// `firsts` has where the routes of each expert start, and then their number.
kernel void lwie_prompt_sort(device const ushort *chosen [[buffer(0)]],
                             device uint *firsts [[buffer(1)]],
                             device ushort *routes [[buffer(2)]],
                             constant uint &rows [[buffer(3)]],
                             uint expert [[thread_index_in_threadgroup]]) {
    threadgroup uint counts[EXPERT_COUNT];
    const uint all = rows * USED;
    uint count = 0;
    for (uint i = 0; i < all; ++i) count += chosen[i] == expert ? 1 : 0;
    counts[expert] = count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint at = 0;
    for (uint e = 0; e < expert; ++e) at += counts[e];
    firsts[expert] = at;
    if (expert == EXPERT_COUNT - 1) firsts[EXPERT_COUNT] = all;
    for (uint i = 0; i < all; ++i)
        if (chosen[i] == expert) routes[at++] = ushort(i);
}

// The same on as many threadgroups as the device has places for. A group takes
// eight experts, a SIMD group one of them, and a lane one of 32 pieces of the rows.
kernel void lwie_prompt_sort_spread(device const ushort4 *chosen [[buffer(0)]],
                                    device uint *firsts [[buffer(1)]],
                                    device ushort *routes [[buffer(2)]],
                                    constant uint &rows [[buffer(3)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint expert = group * GROUP_SIMDS + simd, piece = (rows + LANES - 1) / LANES * (USED / 4);
    const uint first = lane * piece, end = min(first + piece, rows * (USED / 4));
    uint4 own = 0, lower = 0;
    for (uint i = first; i < end; ++i) {
        const uint4 four = uint4(chosen[i]);
        own += select(uint4(0), uint4(1), four == expert);
        lower += select(uint4(0), uint4(1), four < expert);
    }
    const uint count = own.x + own.y + own.z + own.w;
    const uint start = simd_sum(lower.x + lower.y + lower.z + lower.w);
    uint at = start + simd_prefix_exclusive_sum(count);
    if (lane == 0) firsts[expert] = start;
    if (lane == 0 && expert == EXPERT_COUNT - 1) firsts[EXPERT_COUNT] = rows * USED;
    if (count == 0) return;
    for (uint i = first; i < end; ++i) {
        const uint4 four = uint4(chosen[i]);
#pragma unroll
        for (uint j = 0; j < 4; ++j)
            if (four[j] == expert) routes[at++] = ushort(4 * i + j);
    }
}

// Lists the tiles of a part, for the products of slots and of the room.
kernel void lwie_prompt_tiles(device const uint *firsts [[buffer(0)]],
                              device Work *work [[buffer(1)]],
                              constant Part &part [[buffer(2)]],
                              uint expert [[thread_index_in_threadgroup]]) {
    threadgroup uint counts[EXPERT_COUNT];
    const uint source = part.sources[expert], first = firsts[expert], rows = firsts[expert + 1] - first;
    const uint own = source == NOT_NOW ? 0 : (rows + TILE - 1) / TILE;
    const bool staged = source & IN_ROOM;
    counts[expert] = staged ? own << 16 : own;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = 0, all = 0;
    for (uint e = 0; e < EXPERT_COUNT; ++e) {
        if (e == expert) before = all;
        all += counts[e];
    }
    const uint at = staged ? before >> 16 : before & 0xFFFFu;
    for (uint t = 0; t < own; ++t) {
        device PromptTile &tile = work->tiles[staged ? part.most - 1 - (at + t) : at + t];
        tile.source = source;
        tile.first = first + t * TILE;
        tile.rows = min(rows - t * TILE, TILE);
    }
    if (expert != 0) return;
    for (uint kind = 0; kind < 2; ++kind) {
        const uint tiles = kind == 0 ? all & 0xFFFFu : all >> 16;
        work->groups[kind][0][0] = tiles * IN_BLOCKS;
        work->groups[kind][1][0] = tiles * OUT_BLOCKS;
        for (uint product = 0; product < 2; ++product) work->groups[kind][product][1] = work->groups[kind][product][2] = 1;
    }
}

struct Matrices {
    device const uchar *gate, *up, *down;
};

inline Matrices matrices(device const LwieChunk *chunks, device const uchar *room, constant Part &part, uint source) {
#if FROM_ROOM
    const uint index = source & ~IN_ROOM;
    device const uchar *own = room + ulong(index) * (EXPERT_BYTES + 3 * 16384);
    return {own + part.places[index][0], own + part.places[index][1], own + part.places[index][2]};
#else
    device const uchar *own = lwie_slot(chunks, source);
    return {own, own + GATE_BYTES, own + 2 * GATE_BYTES};
#endif
}

inline PromptTile tile_at(device const Work *work, uint most, uint index) {
    return work->tiles[FROM_ROOM ? most - 1 - index : index];
}

// The weights of a run that a lane holds, for its four columns.
template <uint F>
inline void run_weights(device const uchar *matrix, uint rows, uint inputs, uint first, uint run, uint2 at, Pairs pairs,
                        thread half4 (&weights)[4][4]) {
#if NIBBLES
    if (F == Q4_K) {
#pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const Place column = place<F>(matrix, rows, inputs, first + at.y + 8 * j, run);
            const Scales scale = scales<F>(column, run);
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                // Eight inputs to a word, and 32 to a row of a tile.
                const uint input = s * 16 + at.x;
                device const uchar *codes = column.codes + input / 32 * 512 + input % 32 / 8 * 4;
                half4 low, high;
                nibble_pairs(*(device const uint *)codes, low, high);
                weights[s][j] = half4(float4(input / 4 % 2 ? high : low) * scale.scale[s / 2] - scale.minimum[s / 2]);
            }
        }
        return;
    }
#endif
    matrix_weights<F>(matrix, rows, inputs, first, run, at, pairs, weights);
}

// The row and the column of sum e in the set, as in dense_product.metal.
inline uint2 sum_place(uint2 at, uint e) { return uint2(at.y + e / 4 % 2 * 8, at.x + e / 8 * 16 + e % 4); }

typedef matmul2d<MATRIX, execution_simdgroup> Multiply;

// Half of the SIMD groups multiply gate and half up, 128 outputs of a tile. The
// group copies the rows of the tile, because they lie apart.
kernel void lwie_prompt_experts_in(device const LwieChunk *chunks [[buffer(0)]],
                                   device const uchar *room [[buffer(1)]],
                                   device const bfloat4 *input [[buffer(2)]],
                                   device const ushort *routes [[buffer(3)]],
                                   device const Work *work [[buffer(4)]],
                                   device bfloat *hidden [[buffer(5)]],
                                   constant half2 *pairs [[buffer(6)]],
                                   constant Part &part [[buffer(7)]],
                                   uint group [[threadgroup_position_in_grid]],
                                   uint simd [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint HALF = GROUP_SIMDS / 2, THREADS = GROUP_SIMDS * LANES;
    threadgroup bfloat4 staged[TILE][16];
    threadgroup half gates[HALF][TILE][32];
    threadgroup half2 local_pairs[256];
    const uint thread_index = simd * LANES + lane;
    const PromptTile tile = tile_at(work, part.most, group / IN_BLOCKS);
    const uint first = group % IN_BLOCKS * (HALF * 32) + simd % HALF * 32, sets = (tile.rows + SET - 1) / SET;
    const Matrices own = matrices(chunks, room, part, tile.source);
    device const uchar *matrix = simd < HALF ? own.gate : own.up;
    for (uint i = thread_index; i < 256; i += THREADS) local_pairs[i] = pairs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    Multiply op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, Weight, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, Weight, float>();
    auto sums = op.template get_destination_cooperative_tensor<Operand<decltype(left)>, Operand<decltype(right)>, float>();
    const uint2 at = matrix_place(lane);
    float totals[SETS][HELD];
#pragma unroll
    for (uint t = 0; t < SETS; ++t)
#pragma unroll
        for (uint e = 0; e < HELD; ++e) totals[t][e] = 0.0f;

    for (uint run = 0; run < WIDTH / 64; ++run) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = thread_index; i < tile.rows * 16; i += THREADS)
            staged[i / 16][i % 16] = input[routes[tile.first + i / 16] / USED * (WIDTH / 4) + run * 16 + i % 16];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        half4 weights[4][4];
        run_weights<IQ4_XS>(matrix, INNER, WIDTH, first, run, at, local_pairs, weights);
#pragma unroll
        for (uint t = 0; t < SETS; ++t) {
            if (t >= sets) break;
#pragma unroll
            for (uint e = 0; e < HELD; ++e) sums[ushort(e)] = totals[t][e];
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
                // Rows past the last hold old values, and their sums go nowhere.
#pragma unroll
                for (uint both = 0; both < 2; ++both) {
                    const bfloat4 row = staged[t * SET + at.y + 8 * both][s * 4 + at.x / 4];
#pragma unroll
                    for (uint i = 0; i < 4; ++i) left[ushort(4 * both + i)] = row[i];
                }
                set_right(right, weights[s]);
                op.run(left, right, sums);
            }
#pragma unroll
            for (uint e = 0; e < HELD; ++e) totals[t][e] = float(sums[ushort(e)]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd < HALF) {
        for (uint t = 0; t < sets; ++t)
            for (uint e = 0; e < HELD; ++e) {
                const uint2 to = sum_place(at, e);
                gates[simd][t * SET + to.x][to.y] = half(totals[t][e]);
            }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd < HALF) return;
    for (uint t = 0; t < sets; ++t)
        for (uint e = 0; e < HELD; ++e) {
            const uint2 to = sum_place(at, e);
            const uint row = t * SET + to.x;
            if (row < tile.rows)
                hidden[(tile.first + row) * INNER + first + to.y] = bfloat(activation(float(gates[simd - HALF][row][to.y]), totals[t][e]));
        }
}

// Each SIMD group multiplies 32 outputs of a tile, and writes them to the place of
// the row's choice.
kernel void lwie_prompt_experts_out(device const LwieChunk *chunks [[buffer(0)]],
                                    device const uchar *room [[buffer(1)]],
                                    device const bfloat4 *hidden [[buffer(2)]],
                                    device const ushort *routes [[buffer(3)]],
                                    device const Work *work [[buffer(4)]],
                                    device Output *outputs [[buffer(5)]],
                                    constant Part &part [[buffer(6)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const PromptTile tile = tile_at(work, part.most, group / OUT_BLOCKS);
    const uint first = (group % OUT_BLOCKS * GROUP_SIMDS + simd) * 32, sets = (tile.rows + SET - 1) / SET;
    const Matrices own = matrices(chunks, room, part, tile.source);
    Multiply op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, Weight, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, Weight, float>();
    auto sums = op.template get_destination_cooperative_tensor<Operand<decltype(left)>, Operand<decltype(right)>, float>();
    const uint2 at = matrix_place(lane);
    float totals[SETS][HELD];
#pragma unroll
    for (uint t = 0; t < SETS; ++t)
#pragma unroll
        for (uint e = 0; e < HELD; ++e) totals[t][e] = 0.0f;

    for (uint run = 0; run < INNER / 64; ++run) {
        half4 weights[4][4];
        run_weights<Q4_K>(own.down, WIDTH, INNER, first, run, at, nullptr, weights);
#pragma unroll
        for (uint t = 0; t < SETS; ++t) {
            if (t >= sets) break;
#pragma unroll
            for (uint e = 0; e < HELD; ++e) sums[ushort(e)] = totals[t][e];
#pragma unroll
            for (uint s = 0; s < 4; ++s) {
#pragma unroll
                for (uint both = 0; both < 2; ++both) {
                    const uint row = min(t * SET + at.y + 8 * both, tile.rows - 1);
                    const bfloat4 values = hidden[(tile.first + row) * (INNER / 4) + run * 16 + s * 4 + at.x / 4];
#pragma unroll
                    for (uint i = 0; i < 4; ++i) left[ushort(4 * both + i)] = values[i];
                }
                set_right(right, weights[s]);
                op.run(left, right, sums);
            }
#pragma unroll
            for (uint e = 0; e < HELD; ++e) totals[t][e] = float(sums[ushort(e)]);
        }
    }
    for (uint t = 0; t < sets; ++t)
        for (uint e = 0; e < HELD; ++e) {
            const uint2 to = sum_place(at, e);
            const uint row = t * SET + to.x;
            if (row < tile.rows) outputs[routes[tile.first + row] * WIDTH + first + to.y] = TO_OUTPUT(totals[t][e]);
        }
}

// Adds the experts of a part into the output of the block, which holds the shared
// expert's before the first part. One group a row.
//
// A row adds its experts in the order of their numbers, and a part has all those
// between two numbers. So the bits do not depend on where the parts are cut.
kernel void lwie_prompt_experts_sum(device const ushort *chosen [[buffer(0)]],
                                    device const float *weights [[buffer(1)]],
                                    device const vec<Output, 4> *outputs [[buffer(2)]],
                                    device float4 *output [[buffer(3)]],
                                    constant Part &part [[buffer(4)]],
                                    uint row [[threadgroup_position_in_grid]],
                                    uint thread_index [[thread_index_in_threadgroup]]) {
    constexpr uint THREADS = 128, VECTORS = WIDTH / 4;
#if SUM_EIGHTS && OUTPUT_BF16
    uint from[USED];
    float weight[USED];
    bool runs[USED];
#pragma unroll
    for (uint k = 0; k < USED; ++k) {
        const uint route = row * USED + k, own = chosen[route];
        uint place = 0;
#pragma unroll
        for (uint other = 0; other < USED; ++other) place += chosen[row * USED + other] < own ? 1 : 0;
        from[place] = route;
        weight[place] = weights[row * PLACES + k];
        runs[place] = part.sources[own] != NOT_NOW;
    }
    const float shared = part.first ? weights[row * PLACES + USED] : 1.0f;
    for (uint i = thread_index; i < VECTORS / 2; i += THREADS) {
        device float4 *to = output + row * VECTORS + 2 * i;
        float4 low = to[0] * shared, high = to[1] * shared;
#pragma unroll
        for (uint n = 0; n < USED; ++n) {
            if (!runs[n]) continue;
            const uint4 eight = ((device const uint4 *)outputs)[from[n] * (VECTORS / 2) + i];
            low += float4(as_type<bfloat4>(uint2(eight.xy))) * weight[n];
            high += float4(as_type<bfloat4>(uint2(eight.zw))) * weight[n];
        }
        to[0] = low;
        to[1] = high;
    }
    return;
#endif
    uint order[USED];
    for (uint k = 0; k < USED; ++k) {
        uint place = 0;
        for (uint other = 0; other < USED; ++other) place += chosen[row * USED + other] < chosen[row * USED + k] ? 1 : 0;
        order[place] = k;
    }
    for (uint i = thread_index; i < VECTORS; i += THREADS) {
        float4 sum = output[row * VECTORS + i];
        if (part.first) sum *= weights[row * PLACES + USED];
        for (uint n = 0; n < USED; ++n) {
            const uint k = order[n], route = row * USED + k;
            if (part.sources[chosen[route]] != NOT_NOW) sum += float4(outputs[route * VECTORS + i]) * weights[row * PLACES + k];
        }
        output[row * VECTORS + i] = sum;
    }
}
