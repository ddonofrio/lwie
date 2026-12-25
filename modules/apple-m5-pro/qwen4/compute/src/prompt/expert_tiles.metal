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
//   EIGHTS  1: a tile of at most eight rows runs products of eight rows, not of 16
//   HOLDS   inputs whose weights wait in operands of the matrix units while all sets of
//           rows take them, 32 or 64. 0: each set writes the weights into the operand again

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
#ifndef HOLDS
#define HOLDS 0
#endif
#ifndef EIGHTS
#define EIGHTS 0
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

#if HOLDS
typedef float HeldSums[SETS][HELD];

// As `scales` of ../expert_pass.metal for one group of 32 inputs, counted along the row:
// its scale and its minimum.
template <uint F>
inline float2 group_scale(uint4 h, uint group) {
    static_assert((F & 3) == IQ4_XS || (F & 3) == Q4_K, "Only the formats of the routed experts");
    group %= 8;
    const float scale = float(as_type<half>(ushort(h.x & 0xFFFFu)));
    if ((F & 3) == IQ4_XS) {
        const uint low = (h.y >> (4 * group)) & 15u, high = (h.x >> (16 + 2 * group)) & 3u;
        return float2(scale * float(int(low | (high << 4)) - 32), 0.0f);
    }
    const float minimum = float(as_type<half>(ushort(h.x >> 16)));
    const uint shift = 8 * (group % 4);
    const uint2 six = uint2(h.y, h.z) >> shift;
    const uint2 both = group < 4 ? six & 63u : ((uint2(h.w) >> (shift + uint2(0, 4))) & 15u) | ((six >> 6 & 3u) << 4);
    return float2(scale * float(both.x) * CODE_UNIT<F>, minimum * float(both.y));
}

// As `tile_weights` for HOLDS inputs, 16 to a step.
template <uint F, bool STAGES_SCALES>
inline void held_weights(device const uchar *matrix, uint rows, uint inputs, uint first, uint unit, uint2 at, Pairs pairs,
                         threadgroup const GroupScales *staged, thread half4 (&weights)[HOLDS / 16][4]) {
#if HOLDS == 64
    tile_weights<F, STAGES_SCALES>(matrix, rows, inputs, first, unit, at, pairs, staged, weights);
#else
#pragma unroll
    for (uint j = 0; j < 4; ++j) {
        const auto column = place<F>(matrix, rows, inputs, first + at.y + 8 * j, unit / 2);
        const float2 scale = STAGES_SCALES ? staged[0][unit % 8][at.y + 8 * j] : group_scale<F>(header_of<F>(column), unit);
        half4 codes[2];
        if ((F & 3) == IQ4_XS) {
            iq4_pairs(load<F, uint>(column.codes + unit % 2 * 16 + at.x), pairs, codes[0], codes[1]);
        } else {
#pragma unroll
            for (uint s = 0; s < 2; ++s) {
                if (TILED<F>) {
                    const ushort4 four = (ushort4(load<F, ushort>(column.codes + unit % 2 * 512 + s * 8 + at.x / 2)) >> ushort4(0, 4, 8, 12)) & ushort(15);
                    codes[s] = NARROW ? as_type<half4>(four) : half4(four);
                } else {
                    codes[s] = half4(as_type<uchar4>(load<F, uint>(column.codes + s * 16 + at.x) >> (4 * (unit % 2)) & 0x0F0F0F0Fu));
                }
            }
        }
#pragma unroll
        for (uint s = 0; s < 2; ++s) weights[s][j] = half4(float4(codes[s]) * scale.x - scale.y);
    }
#endif
}

#if EIGHTS
// The sums of a tile of at most eight rows. Such a product takes its rows from memory only.
// It keeps the weights and the sums where one of 16 rows does, and leaves the sums of the
// second row of a lane empty. The rows lie apart, so a SIMD group copies 32 inputs of each.
constant constexpr auto SHORT = matmul2d_descriptor(8, 32, STEP, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
typedef bfloat4 ShortRows[8][HOLDS / 4];
typedef tensor<threadgroup bfloat, extents<int, STEP, 8>, tensor_inline> ShortLeft;

template <uint F, bool STAGES_SCALES, bool TWO>
inline void short_walk(device const uchar *matrix, device const uchar *second, uint outputs, uint inputs, uint first, uint2 at, uint lane,
                       Pairs pairs, threadgroup GroupScales *staged, threadgroup ShortRows &copy, thread const SetRows &rows,
                       thread HeldSums &sums, thread HeldSums &second_sums) {
    matmul2d<SHORT, execution_simdgroup> op;
    auto right = op.template get_right_input_cooperative_tensor<bfloat, Weight, float>();
    auto total = op.template get_destination_cooperative_tensor<ShortLeft, Operand<decltype(right)>, float>();
    auto second_total = op.template get_destination_cooperative_tensor<ShortLeft, Operand<decltype(right)>, float>();
    clear(total);
    if (TWO) clear(second_total);
    const auto multiply = [&](thread half4 (&weights)[HOLDS / 16][4], thread auto &into) __attribute__((always_inline)) {
#pragma unroll
        for (uint s = 0; s < HOLDS / STEP; ++s) {
#pragma unroll
            for (uint p = 0; p < PARTS; ++p) set_right(right, weights[s * PARTS + p], p);
            ShortLeft left((threadgroup bfloat *)&copy[0][0] + s * STEP, extents<int, STEP, 8>(), array<int, 2>{1, HOLDS});
            op.run(left, right, into);
        }
    };
    for (uint unit = 0; unit < inputs / HOLDS; ++unit) {
        if (STAGES_SCALES && unit % 8 == 0) {
            stage_scales(Header<F>{matrix, outputs, inputs, first + lane}, unit / 8, staged[0], lane);
            if (TWO) stage_scales(Header<F>{second, outputs, inputs, first + lane}, unit / 8, staged[1], lane);
        }
        half4 weights[HOLDS / 16][4];
        held_weights<F, STAGES_SCALES>(matrix, outputs, inputs, first, unit, at, pairs, staged, weights);
        simdgroup_barrier(mem_flags::mem_threadgroup);  // the products before have read the copy
#pragma unroll
        for (uint t = 0; t < HOLDS / SET; ++t)
            copy[at.y][(t * SET + at.x) / 4] = *(device const bfloat4 *)(rows.row[0][0] + unit * HOLDS + t * SET);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        multiply(weights, total);
        if (TWO) {
            held_weights<F, STAGES_SCALES>(second, outputs, inputs, first, unit, at, pairs, staged + 1, weights);
            multiply(weights, second_total);
        }
    }
#pragma unroll
    for (uint e = 0; e < HELD; ++e) {
        if (e / 4 % 2) continue;  // no row there
        sums[0][e] = total[ushort(e)];
        if (TWO) second_sums[0][e] = second_total[ushort(e)];
    }
}
#else
typedef uchar ShortRows;
#endif

// The sums of 32 outputs of a matrix, or of two with BOTH, for COUNT sets of rows. The
// weights stay in the operands while every set takes them, and no branch lies in the walk.
template <uint F, bool STAGES_SCALES, bool TWO, uint COUNT>
inline void held_walk(device const uchar *matrix, device const uchar *second, uint outputs, uint inputs, uint first, uint2 at, uint lane,
                      Pairs pairs, threadgroup GroupScales *staged, thread const SetRows &rows, thread HeldSums &sums, thread HeldSums &second_sums) {
    constexpr uint PRODUCTS = HOLDS / STEP, BLOCK = 256 / HOLDS;
    TILE_TENSORS;
#define HELD_RIGHT(name) auto name = op.template get_right_input_cooperative_tensor<bfloat, Weight, float>()
    HELD_RIGHT(one0); HELD_RIGHT(one1); HELD_RIGHT(one2); HELD_RIGHT(one3);
    HELD_RIGHT(two0); HELD_RIGHT(two1); HELD_RIGHT(two2); HELD_RIGHT(two3);
#undef HELD_RIGHT
    TILE_SUMS(sum);
    TILE_SUMS(other);
    const auto each_set = [&](auto run_set) __attribute__((always_inline)) {
        run_set(0u, sum0, other0);
        if constexpr (COUNT > 1) run_set(1u, sum1, other1);
        if constexpr (COUNT > 2) { run_set(2u, sum2, other2); run_set(3u, sum3, other3); }
        if constexpr (COUNT > 4) {
            run_set(4u, sum4, other4); run_set(5u, sum5, other5); run_set(6u, sum6, other6); run_set(7u, sum7, other7);
        }
    };
    const auto each_product = [&](auto run_product) __attribute__((always_inline)) {
        run_product(0u, one0, two0);
        if constexpr (PRODUCTS > 1) run_product(1u, one1, two1);
        if constexpr (PRODUCTS > 2) { run_product(2u, one2, two2); run_product(3u, one3, two3); }
    };
    each_set([&](uint, thread auto &total, thread auto &second_total) __attribute__((always_inline)) {
        clear(total);
        if (TWO) clear(second_total);
    });
    for (uint unit = 0; unit < inputs / HOLDS; ++unit) {
        if (STAGES_SCALES && unit % BLOCK == 0) {
            stage_scales(Header<F>{matrix, outputs, inputs, first + lane}, unit / BLOCK, staged[0], lane);
            if (TWO) stage_scales(Header<F>{second, outputs, inputs, first + lane}, unit / BLOCK, staged[1], lane);
        }
        half4 weights[HOLDS / 16][4], second_weights[HOLDS / 16][4];
        held_weights<F, STAGES_SCALES>(matrix, outputs, inputs, first, unit, at, pairs, staged, weights);
        if (TWO) held_weights<F, STAGES_SCALES>(second, outputs, inputs, first, unit, at, pairs, staged + 1, second_weights);
        each_product([&](uint s, thread auto &right_one, thread auto &right_two) __attribute__((always_inline)) {
#pragma unroll
            for (uint p = 0; p < PARTS; ++p) {
                set_right(right_one, weights[s * PARTS + p], p);
                if (TWO) set_right(right_two, second_weights[s * PARTS + p], p);
            }
        });
        each_set([&](uint t, thread auto &total, thread auto &second_total) __attribute__((always_inline)) {
            each_product([&](uint s, thread auto &right_one, thread auto &right_two) __attribute__((always_inline)) {
                rows.load(left, t, unit * HOLDS + s * STEP);
                op.run(left, right_one, total);
                if constexpr (TWO) op.run(left, right_two, second_total);
            });
        });
    }
    each_set([&](uint t, thread auto &total, thread auto &second_total) __attribute__((always_inline)) {
#pragma unroll
        for (uint e = 0; e < HELD; ++e) {
            sums[t][e] = total[ushort(e)];
            if (TWO) second_sums[t][e] = second_total[ushort(e)];
        }
    });
}

// Runs the walk for as many sets as the tile has: 1, 2, 4 or 8, the next number up. `few`
// says that the tile has at most eight rows, and `copy` holds them then.
template <uint F, bool STAGES_SCALES, bool TWO>
inline void held_product(uint sets, bool few, device const uchar *matrix, device const uchar *second, uint outputs, uint inputs, uint first, uint2 at,
                         uint lane, Pairs pairs, threadgroup GroupScales *staged, threadgroup ShortRows *copy, thread const SetRows &rows,
                         thread HeldSums &sums, thread HeldSums &second_sums) {
#define HELD_WALK(count) held_walk<F, STAGES_SCALES, TWO, count>(matrix, second, outputs, inputs, first, at, lane, pairs, staged, rows, sums, second_sums)
#if SETS > 4
    if (sets > 4) { HELD_WALK(8); return; }
#endif
#if SETS > 2
    if (sets > 2) { HELD_WALK(4); return; }
#endif
#if SETS > 1
    if (sets > 1) { HELD_WALK(2); return; }
#endif
#if EIGHTS
    if (few) {
        short_walk<F, STAGES_SCALES, TWO>(matrix, second, outputs, inputs, first, at, lane, pairs, staged, *copy, rows, sums, second_sums);
        return;
    }
#endif
    HELD_WALK(1);
#undef HELD_WALK
}
#endif

#if EIGHTS
#define SHORT_COPY (copies + simd)
#else
#define SHORT_COPY nullptr
#endif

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
#if EIGHTS
    threadgroup ShortRows copies[IN_SIMDS];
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

#if HOLDS
    HeldSums held, second_held;
    held_product<GATE_FORMAT, IN_SCALES_ONCE, BOTH>(sets, tile.rows <= 8, simd == 0 ? own.gate : own.up, own.up, INNER, WIDTH, first, at, lane, local_pairs,
                                                    scales_at, SHORT_COPY, rows, held, second_held);
    const auto each_set = [&](auto run_set) __attribute__((always_inline)) {
#pragma unroll
        for (uint t = 0; t < SETS; ++t) if (t < sets) run_set(t, held[t], second_held[t]);
    };
#else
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
#endif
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
#if EIGHTS
    threadgroup ShortRows copies[OUT_SIMDS];
#endif
    const PromptTile tile = tile_at(work, part.most, group / OUT_BLOCKS);
    const uint sets = (tile.rows + SET - 1) / SET;
    const Matrices own = matrices(chunks, room, part, tile.source);
    const uint2 at = matrix_place(lane);
    SetRows rows;
    for (uint t = 0; t < SETS; ++t)
        for (uint both = 0; both < 2; ++both)
            rows.row[t][both] = hidden + (tile.first + min(t * SET + at.y + 8 * both, tile.rows - 1)) * INNER + at.x;

#if !HOLDS
    TILE_TENSORS;
    TILE_SUMS(one);
    EACH_SET(each_set, one, one);
#endif
    for (uint turn = 0; turn < OUT_TURNS; ++turn) {
        const uint first = ((group % OUT_BLOCKS * OUT_TURNS + turn) * OUT_SIMDS + simd) * 32;
#if HOLDS
        HeldSums held;
        held_product<DOWN_FORMAT, SCALES_ONCE, false>(sets, tile.rows <= 8, own.down, nullptr, WIDTH, INNER, first, at, lane, nullptr, scales_at, SHORT_COPY, rows, held, held);
        const auto each_set = [&](auto run_set) __attribute__((always_inline)) {
#pragma unroll
            for (uint t = 0; t < SETS; ++t) if (t < sets) run_set(t, held[t], held[t]);
        };
#else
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
#endif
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
