#include <metal_stdlib>
using namespace metal;

// Selects the best tokens of each row of scores, the higher score first and the
// lower ID first among equals. The two kernels of the selection are exact for any scores.
//
// The vocabulary is cut into blocks of 32 tokens, and those into groups of 32
// blocks. The first kernel writes the best score of each block. The second takes
// the best `keep` groups, then the best `keep` blocks of those, then the best
// `keep` tokens of those. Nothing is lost on the way: a part that is left out has
// `keep` parts before it, and the best token of each comes before all of its own.
//
// Scores are compared as integers, so the math mode of the compiler changes
// nothing: a higher score has a higher key, zeros of both signs share one, and
// key 0 stands for no token. A NaN and a token that is not admitted have key 0.
//
//   SIMDS  SIMD groups in a threadgroup of the first kernel
//   MOST   the most tokens that the second kernel selects, 32, 64 or 128
#ifndef SIMDS
#define SIMDS 4
#endif
#ifndef MOST
#define MOST 32
#endif

constant constexpr uint WIDTH = 32;
constant constexpr uint NO_KEY = 0, NO_TOKEN = 0xFFFFFFFF, MINUS_INFINITY = 0xFF800000;

struct Shape {
    uint vocabulary, blocks, rows;
    uint stride;    // scores between two rows
    uint keep;
    uint admitted;  // whether there is a mask, with a bit for each token
};

inline uint key_of(uint bits) {
    const uint size = bits & 0x7FFFFFFFu;
    if (size > 0x7F800000u) return NO_KEY;
    if (size == 0) return 0x80000000u;
    return bits >> 31 ? ~bits : bits | 0x80000000u;
}

inline uint score_of(uint key) { return key >> 31 ? key & 0x7FFFFFFFu : ~key; }

// The key of one token of a block.
inline uint token_key(device const uint *scores, device const uint *mask, constant Shape &shape, uint row, uint block, uint lane) {
    const uint token = block * WIDTH + lane;
    if (token >= shape.vocabulary) return NO_KEY;
    if (shape.admitted && !((mask[row * shape.blocks + block] >> lane) & 1u)) return NO_KEY;
    return key_of(scores[row * shape.stride + token]);
}

// ---- the best key of each block ----

constant constexpr uint SPAN = SIMDS * 32;  // blocks of a threadgroup

kernel void lwie_best_blocks(device const uint *scores [[buffer(0)]],
                             device const uint *mask [[buffer(1)]],
                             device uint *blocks [[buffer(2)]],
                             constant Shape &shape [[buffer(3)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint spans = (shape.blocks + SPAN - 1) / SPAN;
    const uint row = group / spans, first = group % spans * SPAN;
    for (uint block = first + simd; block < min(first + SPAN, shape.blocks); block += SIMDS) {
        const uint best = simd_max(token_key(scores, mask, shape, row, block, lane));
        if (lane == 0) blocks[row * shape.blocks + block] = best;
    }
}

// ---- the best tokens of a row ----

constant constexpr uint THREADS = 256, SORTERS = THREADS / WIDTH;
// The lists of 64 parents fill 24 of the 32 KiB of a threadgroup, so more parents
// take turns: each part of them leaves its best `keep` entries, and a last turn
// merges those.
constant constexpr uint PART = MOST < 64 ? MOST : 64, PARTS = MOST / PART, ENTRIES = PART * WIDTH;

struct Lists {
    uint keys[2][ENTRIES];
    ushort places[2][ENTRIES];
};

// One threadgroup selects one row.
kernel void lwie_best_tokens(device const uint *scores [[buffer(0)]],
                             device const uint *mask [[buffer(1)]],
                             device const uint *blocks [[buffer(2)]],
                             device uint2 *best [[buffer(3)]],
                             constant Shape &shape [[buffer(4)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint thread_index [[thread_index_in_threadgroup]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup Lists lists;
    // What the last level chose, by rank and then by index.
    threadgroup uint chosen[MOST], parents[MOST];
#if MOST > 64
    threadgroup uint kept_keys[PARTS * MOST];
    threadgroup ushort kept_places[PARTS * MOST];
#endif
    const uint keep = shape.keep;
    device const uint *own = blocks + row * shape.blocks;

    // Level 0 chooses groups of blocks, level 1 blocks and level 2 tokens. An
    // entry is one of 32 children of a parent, and its place is parent * 32 +
    // child. Parents are in the order of their index, so a lower place is a lower ID.
    for (uint level = 0; level < 3; ++level) {
        const uint groups = (shape.blocks + WIDTH - 1) / WIDTH;
        const uint total = level == 0 ? (groups + WIDTH - 1) / WIDTH : keep, parts = (total + PART - 1) / PART;
        uint now = 0, length = 0;
        for (uint part = 0; part < (parts > 1 ? parts + 1 : 1); ++part) {
            uint runs;
            now = 0;
#if MOST > 64
            if (part == parts) {
                runs = parts;
                length = keep;
                for (uint i = thread_index; i < runs * length; i += THREADS) {
                    lists.keys[0][i] = kept_keys[i];
                    lists.places[0][i] = kept_places[i];
                }
            } else
#endif
            {
                const uint before = part * PART;
                runs = min(PART, total - before);
                length = min(WIDTH, keep);
                // Each SIMD group sorts the children of a parent.
                for (uint at = simd; at < runs; at += SORTERS) {
                    const uint run = before + at;
                    uint key = NO_KEY;
                    if (level == 0) {
                        const uint first = (run * WIDTH + lane) * WIDTH;
                        for (uint block = first; block < min(first + WIDTH, shape.blocks); ++block) key = max(key, own[block]);
                    } else if (parents[run] != NO_TOKEN) {
                        if (level == 2)
                            key = token_key(scores, mask, shape, row, parents[run], lane);
                        else if (parents[run] * WIDTH + lane < shape.blocks)
                            key = own[parents[run] * WIDTH + lane];
                    }
                    uint rank = 0;
                    for (uint step = 1; step < WIDTH; ++step) {
                        const uint from = (lane + step) % WIDTH, other = simd_shuffle(key, ushort(from));
                        rank += other > key || (other == key && from < lane);
                    }
                    if (rank < length) {
                        lists.keys[0][at * length + rank] = key;
                        lists.places[0][at * length + rank] = ushort(run * WIDTH + lane);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Pairs of sorted runs become one, cut at `keep`.
            while (runs > 1) {
                const uint merged = min(2 * length, keep), next = 1 - now;
                for (uint i = thread_index; i < runs * length; i += THREADS) {
                    const uint run = i / length, place = i % length, other = run ^ 1, to = run / 2 * merged;
                    const uint key = lists.keys[now][i];
                    uint low = 0;
                    if (other < runs) {
                        // The entries of the other run that come before this one.
                        uint high = length;
                        while (low < high) {
                            const uint middle = (low + high) / 2, there = lists.keys[now][other * length + middle];
                            if (other < run ? there >= key : there > key) low = middle + 1;
                            else high = middle;
                        }
                    } else if (place + length < merged) {
                        lists.keys[next][to + place + length] = NO_KEY;
                        lists.places[next][to + place + length] = 0;
                    }
                    if (place + low < merged) {
                        lists.keys[next][to + place + low] = key;
                        lists.places[next][to + place + low] = lists.places[now][i];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                runs = (runs + 1) / 2;
                length = merged;
                now = next;
            }
#if MOST > 64
            if (parts > 1 && part < parts) {
                for (uint i = thread_index; i < keep; i += THREADS) {
                    kept_keys[part * keep + i] = i < length ? lists.keys[now][i] : NO_KEY;
                    kept_places[part * keep + i] = i < length ? lists.places[now][i] : 0;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
#endif
        }

        if (thread_index < keep) {
            const uint key = thread_index < length ? lists.keys[now][thread_index] : NO_KEY;
            uint index = NO_TOKEN;
            if (key != NO_KEY) {
                index = lists.places[now][thread_index];
                if (level > 0) index = parents[index / WIDTH] * WIDTH + index % WIDTH;
            }
            chosen[thread_index] = index;
            if (level == 2) best[row * keep + thread_index] = uint2(index, key == NO_KEY ? MINUS_INFINITY : score_of(key));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (thread_index < keep) {
            const uint index = chosen[thread_index];
            uint rank = 0;
            for (uint other = 0; other < keep; ++other)
                rank += chosen[other] < index || (chosen[other] == index && other < thread_index);
            parents[rank] = index;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- the weight of the whole vocabulary ----

// Adds exp((score - best) / temperature) over the tokens of a row, where `best` is
// its highest score. A sampler that keeps more tokens than the selection holds
// needs this sum to know which part of the odds the selected ones have.
//
// A thread adds up to about 1,000 numbers, so rounding stays under 1e-4 of the sum.
struct Whole {
    Shape shape;
    float temperature;
};

kernel void lwie_whole_weight(device const uint *scores [[buffer(0)]],
                              device const uint *mask [[buffer(1)]],
                              device const uint *blocks [[buffer(2)]],
                              device float *weights [[buffer(3)]],
                              constant Whole &whole [[buffer(4)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constant Shape &shape = whole.shape;
    threadgroup uint highest[SORTERS];
    threadgroup float parts[SORTERS];
    device const uint *own = blocks + row * shape.blocks;
    uint key = NO_KEY;
    for (uint block = simd * WIDTH + lane; block < shape.blocks; block += THREADS) key = max(key, own[block]);
    key = simd_max(key);
    if (lane == 0) highest[simd] = key;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint other = 0; other < SORTERS; ++other) key = max(key, highest[other]);
    const float best = as_type<float>(score_of(key));

    float sum = 0;
    for (uint block = simd; block < shape.blocks; block += SORTERS) {
        const uint there = token_key(scores, mask, shape, row, block, lane);
        // Minus infinity has no weight, and neither has a row without a finite score.
        if (there != NO_KEY && score_of(there) != MINUS_INFINITY)
            sum += precise::exp((as_type<float>(score_of(there)) - best) / whole.temperature);
    }
    sum = simd_sum(sum);
    if (lane == 0) parts[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0 && lane == 0) {
        for (uint other = 1; other < SORTERS; ++other) sum += parts[other];
        weights[row] = sum;
    }
}
