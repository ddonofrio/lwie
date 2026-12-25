// The attention over a row's list of blocks in the matrix units. attention.rs
// puts attention.metal before this source, with `TILE` 8 and `CHOSEN` 1.
//
//   STEP  blocks of four tokens that a group reads at once
#ifndef STEP
#define STEP 16
#endif

constant constexpr uint HELD = STEP * POOL, SIMDS_PER_GROUP = 8, THREADS = SIMDS_PER_GROUP * LANES;
// The matrix units need 16 rows or columns in a product. So a SIMD group scores a
// quarter of the tokens by one half of the dimensions.
constant constexpr uint HALF = HEAD / 2, SCORED = 2 * HELD / SIMDS_PER_GROUP;
static_assert(SCORED % 16 == 0, "the matrix units need a multiple of 16 tokens for eight queries");
typedef tensor<device bfloat, extents<int, HALF, TILE>, tensor_inline> HalfQueries;
typedef tensor<threadgroup int8_t, extents<int, HALF, SCORED>, tensor_inline> HeldKeys;
typedef tensor<threadgroup int8_t, extents<int, HELD, LANES>, tensor_inline> HeldValues;
typedef tensor<threadgroup bfloat, extents<int, HELD, TILE>, tensor_inline> HeldWeights;
constant constexpr auto SCORE_HELD =
    matmul2d_descriptor(TILE, SCORED, HALF, false, true, false, matmul2d_descriptor::mode::multiply);
constant constexpr auto ADD_HELD =
    matmul2d_descriptor(TILE, LANES, HELD, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);

// Every row has a list of its own. So a group multiplies the eight query heads of
// one row that share a key head, by a part of the list, `STEP` blocks at a time. It
// copies their keys together, scores them, and then copies their values to the
// same place. Nothing depends on the other rows, so a row of a tree has the bits of
// its plain step when both have as many parts.
//
//   constants: block, committed tokens, the table of 16 rows, rows, parts
kernel void lwie_attention_chosen(device const Extent *kept [[buffer(0)]],
                                  device bfloat *queries [[buffer(1)]],
                                  device const float *queries_in [[buffer(2)]],
                                  device Attended *output [[buffer(3)]],
                                  device float *partial [[buffer(4)]],
                                  device const ushort *chosen [[buffer(5)]],
                                  constant uint *constants [[buffer(6)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint thread_index [[thread_index_in_threadgroup]],
                                  uint simd [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 held[HELD * HEAD / 16];
    threadgroup float2 scores[2][TILE * HELD / 2];
    threadgroup bfloat2 weights[TILE * HELD / 2];
    threadgroup float factors[TILE];

    const uint committed = constants[1], rows = constants[2 + 3 * ROWS], parts = constants[3 + 3 * ROWS];
    const uint side = group % KV_HEADS, part = group / KV_HEADS % parts, row = group / KV_HEADS / parts;
    const Row place = row_of(constants + 2, row);
    device const ushort *list = chosen + row * LIST;
    const uint tokens_seen = committed + place.depth + 1, taken = min(tokens_seen / POOL, BUDGET);
    const uint tokens = taken * POOL + tokens_seen % POOL, blocks = (tokens + POOL - 1) / POOL;
    const uint share = ((blocks + STEP - 1) / STEP + parts - 1) / parts * STEP;
    const uint first_block = part * share, last_block = min(blocks, first_block + share);
    const ulong region = constants[0] * REGION;
    const ulong keys = region + side_at(KEYS, side, HEAD), values = region + side_at(VALUES, side, HEAD);
    const ulong key_scales = region + side_at(KEY_SCALES, side, 4), value_scales = region + side_at(VALUE_SCALES, side, 4);

    float highest = -MAXFLOAT, total = 0;
    matmul2d<SCORE_HELD, execution_simdgroup> score;
    matmul2d<ADD_HELD, execution_simdgroup> add;
    auto sums = add.template get_destination_cooperative_tensor<HeldWeights, HeldValues, float>();
#pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) {
        sums[e] = 0.0f;
    }
    const uint part_of_head = simd / (SIMDS_PER_GROUP / 2), scored = simd % (SIMDS_PER_GROUP / 2) * SCORED;
    HalfQueries left(queries + query_at(rows, row, side * SHARED) + part_of_head * HALF, extents<int, HALF, TILE>(),
                     array<int, 2>{1, int(HEAD)});
    HeldKeys own_keys((threadgroup int8_t *)held + scored * HEAD + part_of_head * HALF,
                      extents<int, HALF, SCORED>(), array<int, 2>{1, int(HEAD)});
    HeldValues own_values((threadgroup int8_t *)held + simd * LANES * HELD, extents<int, HELD, LANES>(), array<int, 2>{1, int(HELD)});
    HeldWeights own_weights((threadgroup bfloat *)weights, extents<int, HELD, TILE>(), array<int, 2>{1, int(HELD)});

    for (uint start = first_block; start < last_block; start += STEP) {
        const uint first = start * POOL, limit = min(tokens, last_block * POOL);
        // The keys of a token are 16 pieces of 16 bytes.
        for (uint i = thread_index; i < HELD * HEAD / 16; i += THREADS) {
            const uint token = first + i / (HEAD / 16);
            uint4 piece = 0;
            if (token < limit) {
                const uint slot = slot_of(place, committed, uint(list[token / POOL]) * POOL + token % POOL);
                piece = *(device const uint4 *)(kept[slot / EXTENT].bytes + keys + key_at(slot % EXTENT, i % (HEAD / 16) * 16));
            }
            held[i] = piece;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Each SIMD group scores its tokens by its half.
        auto found = score.template get_destination_cooperative_tensor<HalfQueries, HeldKeys, float>();
        score.run(left, own_keys, found);
#pragma unroll
        for (ushort e = 0; e < found.get_capacity(); ++e) {
            if (found.is_valid_element(e)) {
                const auto at = found.get_multidimensional_index(e);
                ((threadgroup float *)scores[part_of_head])[at[1] * HELD + scored + at[0]] = found[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // The values of a block are four bytes for each dimension, one dimension after
        // the other, so a SIMD group reads 128 bytes that lie together. Those of tokens
        // after the committed ones do not lie together.
        for (uint i = thread_index; i < HEAD * STEP; i += THREADS) {
#if LINED
            const uint own_block = i / HEAD, dimension = i % HEAD;
#else
            const uint own_block = i % STEP, dimension = i / STEP;
#endif
            const uint four = first + own_block * POOL;
            uint piece = 0;
            if (four < limit) {
                const uint token = uint(list[four / POOL]) * POOL;
                if (four + POOL <= limit && token + POOL <= committed) {
                    piece = *(device const uint *)(kept[token / EXTENT].bytes + values + value_at(token % EXTENT, dimension));
                } else {
                    for (uint j = 0; j < POOL && four + j < limit; ++j) {
                        const uint slot = slot_of(place, committed, token + j);
                        piece |= uint(kept[slot / EXTENT].bytes[values + value_at(slot % EXTENT, dimension)]) << (8 * j);
                    }
                }
            }
            ((threadgroup uint *)held)[dimension * STEP + own_block] = piece;
        }

        // Each SIMD group weighs the tokens of one query, two for each lane.
        const uint token = first + 2 * lane;
        const uint pair = simd * (HELD / 2) + lane;
        const float2 whole = scores[0][pair] + scores[1][pair];
        float2 value_scale = 0, own = -MAXFLOAT;
        const bool2 used = {token < limit, token + 1 < limit};
        for (uint j = 0; j < 2; ++j) {
            if (used[j]) {
                const uint slot = slot_of(place, committed, uint(list[(token + j) / POOL]) * POOL + (token + j) % POOL);
                device const uchar *extent = kept[slot / EXTENT].bytes;
                own[j] = whole[j] * ((device const float *)(extent + key_scales))[slot % EXTENT] * 0.0625f;
                value_scale[j] = ((device const float *)(extent + value_scales))[slot % EXTENT];
            }
        }
        const float before = highest;
        highest = max(highest, simd_max(max(own.x, own.y)));
        const float factor = highest == before ? 1.0f : exp(before - highest);
        const float2 weight = select(float2(0.0f), exp(own - highest), used);
        total = total * factor + simd_sum(weight.x + weight.y);
        weights[simd * (HELD / 2) + lane] = bfloat2(weight * value_scale);
        if (lane == 0) {
            factors[simd] = factor;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Each SIMD group adds 32 dimensions.
#pragma unroll
        for (ushort e = 0; e < sums.get_capacity(); ++e) {
            if (sums.is_valid_element(e)) {
                sums[e] = float(sums[e]) * factors[sums.get_multidimensional_index(e)[1]];
            }
        }
        add.run(own_weights, own_values, sums);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // As `lwie_attention_units` does. A part without blocks leaves a weight of zero.
    if (lane == 0) {
        factors[simd] = parts == 1 ? 1.0f / total : 1.0f;
        if (parts > 1) {
            device float2 *weighed = (device float2 *)(partial + PARTED * HEADS * HEAD);
            weighed[(row * HEADS + side * SHARED + simd) * parts + part] = float2(highest, total);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) {
        if (!sums.is_valid_element(e)) {
            continue;
        }
        const auto at = sums.get_multidimensional_index(e);
        const uint index = row * HEADS + side * SHARED + at[1], dimension = simd * LANES + at[0];
        if (parts == 1) {
            const float gate = queries_in[(2 * index + 1) * HEAD + dimension];
            output[index * HEAD + dimension] = Attended(ZEROS ? 0.0f : float(sums[e]) * factors[at[1]] / (1.0f + exp(-gate)));
        } else {
            partial[(index * parts + part) * HEAD + dimension] = sums[e];
        }
    }
}
