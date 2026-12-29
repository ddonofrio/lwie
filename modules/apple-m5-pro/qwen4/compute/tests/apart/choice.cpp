// Runs the three ways to choose 512 blocks over made histories and compares each list with
// a scalar choice. `../choice_apart.rs` puts `metal.h` and the kernels before this source.
// The process ends with 1 if a row chooses other blocks.

struct Noise {
    uint64_t state;

    float next() {
        state += 0x9e3779b97f4a7c15;
        uint64_t mixed = (state ^ (state >> 30)) * 0xbf58476d1ce4e5b9;
        mixed = (mixed ^ (mixed >> 27)) * 0x94d049bb133111eb;
        return float(mixed >> 40) / float(1 << 23) - 1.0f;
    }
};

typedef std::vector<float> Floats;

// A product in the order of sums that the reference states.
static float product(const float *a, const float *b) {
    float parts[SUMS] = {}, sum = 0;
    for (uint i = 0; i < INDEX_HEAD; ++i) {
        parts[i % SUMS] += a[i] * b[i];
    }
    for (float part : parts) {
        sum += part;
    }
    return sum;
}

// The history of some rows that follow each other, and what the kernels read of it.
struct Text {
    uint first, rows;
    bool pass;
    Choice choice = {};
    Floats queries, norm, rotations, keys, expected;
    std::vector<uchar> bytes;
    std::vector<Extent> kept;

    // A pass scores the blocks that it completes apart. Those of a prompt are stored before.
    Text(uint tokens, uint rows, bool pass, Noise &noise) : first(tokens - rows), rows(rows), pass(pass) {
        const uint blocks = tokens / POOL, extents = (blocks + BLOCKS - 1) / BLOCKS;
        choice.first = first;
        choice.rows = rows;
        choice.stored = pass ? first / POOL : blocks;
        choice.stride = extents * BLOCKS;
        for (uint i = 0; i < rows * QUERY; ++i) {
            queries.push_back(noise.next());
        }
        for (uint i = 0; i < INDEX_HEAD; ++i) {
            norm.push_back(1.0f + noise.next() / 4);
        }
        for (uint i = 0; i < rows * 2 * PAIRS; ++i) {
            const double angle = (first + i / (2 * PAIRS)) * pow(1e7, -2.0 * (i % PAIRS) / (2 * PAIRS));
            rotations.push_back(float(i / PAIRS % 2 == 0 ? cos(angle) : sin(angle)));
        }
        // Every second key is one of 40, so equal scores stand across the last place.
        std::vector<ushort> shared, stored;
        for (uint i = 0; i < 40 * INDEX_HEAD; ++i) {
            shared.push_back(bf16(noise.next()));
        }
        for (uint i = 0; i < blocks * INDEX_HEAD; ++i) {
            const uint block = i / INDEX_HEAD;
            stored.push_back(block % 2 == 0 ? shared[block * 7919 % 40 * INDEX_HEAD + i % INDEX_HEAD] : bf16(noise.next()));
            keys.push_back(as_type<float>(uint(stored.back()) << 16));
        }
        bytes.resize(extents * REGION);
        for (uint extent = 0; extent < extents; ++extent) {
            const uint count = min(blocks - extent * BLOCKS, BLOCKS);
            memcpy(&bytes[extent * REGION + INDEX], &stored[extent * BLOCKS * INDEX_HEAD], count * INDEX_HEAD * sizeof(ushort));
            kept.push_back({&bytes[extent * REGION]});
        }
        score();
    }

    // The scalar scores of every row.
    void score() {
        expected.assign(rows * choice.stride, 0);
        for (uint row = 0; row < rows; ++row) {
            Floats own(&queries[row * QUERY], &queries[row * QUERY] + QUERY);
            for (uint head = 0; head < INDEX_HEADS; ++head) {
                float *query = &own[head * INDEX_HEAD];
                const float scale = 1.0f / sqrtf(product(query, query) / float(INDEX_HEAD) + 1e-6f);
                for (uint i = 0; i < INDEX_HEAD; ++i) {
                    query[i] = query[i] * scale * norm[i];
                }
                for (uint i = 0; i < PAIRS; ++i) {
                    const float x = query[i], y = query[PAIRS + i];
                    const float cosine = rotations[row * 2 * PAIRS + i], sine = rotations[row * 2 * PAIRS + PAIRS + i];
                    query[i] = x * cosine - y * sine;
                    query[PAIRS + i] = x * sine + y * cosine;
                }
            }
            for (uint block = 0; block < complete_of(choice, row); ++block) {
                float score = 0;
                for (uint head = 0; head < INDEX_HEADS; ++head) {
                    score += max(product(&own[head * INDEX_HEAD], &keys[block * INDEX_HEAD]), 0.0f);
                }
                expected[row * choice.stride + block] = score * (1.0f / sqrtf(float(INDEX_HEAD)));
            }
        }
    }

    // The best blocks of a row in the order of the text, and the block after the last one.
    std::vector<ushort> best(uint row) const {
        const uint complete = complete_of(choice, row);
        const float *scores = &expected[row * choice.stride];
        std::vector<ushort> order;
        for (uint block = 0; block < complete; ++block) {
            order.push_back(ushort(block));
        }
        std::stable_sort(order.begin(), order.end(), [&](ushort a, ushort b) { return scores[a] > scores[b]; });
        order.resize(min(complete, BUDGET));
        std::sort(order.begin(), order.end());
        order.push_back(ushort(complete));
        return order;
    }

    // The memory of the scores, with those of the blocks that a pass completes.
    Floats scores() const {
        Floats all(rows * choice.stride, -7);
        for (uint i = 0; i < all.size(); ++i) {
            const uint block = i % choice.stride;
            if (block >= choice.stored && block < complete_of(choice, i / choice.stride)) {
                all[i] = expected[i];
            }
        }
        return all;
    }

    bool agrees(const char *way, const std::vector<ushort> &lists) const {
        uint wrong = 0;
        for (uint row = 0; row < rows; ++row) {
            const std::vector<ushort> list = best(row);
            wrong += !std::equal(list.begin(), list.end(), &lists[row * LIST]);
        }
        if (wrong != 0) {
            printf("%s, %s of %u rows, %u tokens, SIMD groups %s: %u rows choose other blocks\n", way, pass ? "a pass" : "a prompt",
                   rows, first + rows, apart::backward ? "backward" : "in order", wrong);
        }
        return wrong == 0;
    }

    bool exact() {
        Floats scores = this->scores();
        std::vector<ushort> lists(rows * LIST);
        const float waited = 0;
        choice.run = 256;
        const uint runs = (choice.stored + choice.run - 1) / choice.run;
        apart::dispatch(runs * ((rows + TOGETHER - 1) / TOGETHER), SCORERS * LANES, [&](uint group, uint, uint simd, uint lane) {
            lwie_choice_score(queries.data(), norm.data(), rotations.data(), &waited, kept.data(), scores.data(), choice, group, simd, lane);
        });
        apart::dispatch(rows, COUNTERS * LANES, [&](uint row, uint index, uint simd, uint lane) {
            lwie_choice_select((const uint *)scores.data(), lists.data(), choice, row, index, simd, lane);
        });
        return agrees("exact", lists);
    }

    bool near() {
        Floats scores = this->scores(), exact(rows * QUERY), bounds(rows), sizes(choice.stride);
        std::vector<ushort> lists(rows * LIST), rounded(rows * QUERY);
        std::vector<float2> peaks(rows * choice.stride / NEIGHBORS);
        const float waited = 0;
        apart::dispatch(rows, INDEX_HEADS * LANES, [&](uint row, uint, uint head, uint lane) {
            lwie_choice_queries(queries.data(), norm.data(), rotations.data(), exact.data(), rounded.data(), bounds.data(), choice, row, head, lane);
        });
        const uint runs = (choice.stored + NEAR_RUN - 1) / NEAR_RUN;
        apart::dispatch(runs * ((rows + NEAR_ROWS - 1) / NEAR_ROWS), NEAR_RUN, [&](uint group, uint, uint simd, uint lane) {
            lwie_choice_near((bfloat *)rounded.data(), &waited, kept.data(), scores.data(), sizes.data(), peaks.data(), bounds.data(), choice,
                             group, simd, lane);
        });
        apart::dispatch(rows, NEAR_RUN, [&](uint row, uint index, uint simd, uint lane) {
            lwie_choice_settle(exact.data(), bounds.data(), sizes.data(), peaks.data(), kept.data(), scores.data(), lists.data(), choice,
                               row, index, simd, lane);
        });
        return agrees("near", lists);
    }

    bool sifted() {
        Floats scores = this->scores(), exact(rows * QUERY), bounds(rows), peaks(rows * choice.stride / BESIDE * 2);
        std::vector<ushort> lists(rows * LIST);
        std::vector<half> rounded((rows + SET) * QUERY);
        const float waited = 0;
        uint longest = 0;
        apart::dispatch(rows, INDEX_HEADS * LANES, [&](uint row, uint, uint head, uint lane) {
            lwie_sift_queries(queries.data(), norm.data(), rotations.data(), exact.data(), rounded.data(), bounds.data(), &longest, choice,
                              row, head, lane);
        });
        const uint runs = (choice.stored + SIFT_RUN - 1) / SIFT_RUN;
        apart::dispatch(runs * ((rows + NEAR_ROWS - 1) / NEAR_ROWS), SIFT_RUN, [&](uint group, uint, uint simd, uint lane) {
            lwie_sift_near(rounded.data(), &waited, kept.data(), scores.data(), (atomic_uint *)&longest, peaks.data(), choice, group, simd, lane);
        });
        apart::dispatch(rows, NEAR_RUN, [&](uint row, uint index, uint simd, uint lane) {
            lwie_sift_settle(exact.data(), bounds.data(), (const float *)&longest, peaks.data(), kept.data(), scores.data(), lists.data(),
                             choice, row, index, simd, lane);
        });
        return agrees("sifted", lists);
    }
};

int main() {
    // A lost wait can also leave a loop without its end.
    alarm(600);
    bool good = true;
    // Below and above the length from which the sifted choice counts its peaks first.
    for (const uint tokens : {2070u, 2600u, 9001u, 24002u}) {
        Noise noise = {tokens};
        for (const bool pass : {false, true}) {
            Text text(tokens, 16, pass, noise);
            for (const bool backward : {false, true}) {
                apart::backward = backward;
                good &= text.exact();
                good &= text.near();
                good &= text.sifted();
            }
        }
    }
    return good ? 0 : 1;
}
