// Replays synthetic routes with Splash's own slot recycler, at
// 4250b8664936b2cfb21d556bea517c9dfe1961a8, and prints what it reads.
// `../../routing.rs` makes the same routes and compares. Build and run from
// this folder, with the checkout in $SPLASH:
//
//   c++ -std=c++20 -O2 -I"$SPLASH/runtime" generate.cpp "$SPLASH/runtime/model/SlotRecycler.cpp" -o /tmp/generate
//   /tmp/generate > adaptive.tsv
//
// A line holds the slots, the rows of a pass, the experts read by prompts, and
// the misses of each quarter of the three replies.
#include "model/SlotRecycler.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

static const int BLOCKS = 40, EXPERTS = 256, USED = 8;
static const int SESSIONS = 3, TOKENS = 440, PROMPT = 120, CHUNK = 100, PARTS = 4;

static uint64_t state = 49;

// splitmix64
static uint64_t draw() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

int main() {
    // Few experts of each block take most uses, and they change along the text.
    std::vector<int> routes;
    for (int session = 0; session < SESSIONS; ++session)
        for (int token = 0; token < TOKENS; ++token)
            for (int block = 0; block < BLOCKS; ++block) {
                bool seen[EXPERTS] = {};
                for (int used = 0; used < USED;) {
                    const uint64_t u = draw() >> 48;
                    const int expert = int((u * u * u >> 40) + block * 37 + session * 20 + token / 64 * 3) % EXPERTS;
                    if (seen[expert]) continue;
                    seen[expert] = true;
                    routes.push_back(expert);
                    ++used;
                }
            }

    for (const uint32_t slots : {700u, 2000u, 5000u})
        for (const int width : {1, 4}) {
            splash::model::SlotRecycler recycler(slots);
            std::vector<uint64_t> misses(SESSIONS * PARTS);
            uint64_t load = 0, prompts = 0;
            for (int session = 0; session < SESSIONS; ++session)
                for (int token = 0; token < TOKENS;) {
                    const bool reply = token >= PROMPT;
                    const int left = (reply ? TOKENS : PROMPT) - token, most = reply ? width : CHUNK;
                    const int rows = left < most ? left : most;
                    const bool chunk = rows * USED >= 3 * EXPERTS;
                    for (int block = 0; block < BLOCKS; ++block) {
                        bool routed[EXPERTS] = {};
                        for (int row = token; row < token + rows; ++row)
                            for (int used = 0; used < USED; ++used)
                                routed[routes[((session * TOKENS + row) * BLOCKS + block) * USED + used]] = true;
                        ++load;
                        std::vector<uint64_t> missing;
                        for (int expert = 0; expert < EXPERTS; ++expert) {
                            if (!routed[expert]) continue;
                            const uint64_t key = uint64_t(block) << 32 | uint64_t(expert);
                            if (const auto slot = recycler.find(key)) recycler.touch(*slot, load, chunk);
                            else missing.push_back(key);
                        }
                        for (const uint64_t key : missing) (void)recycler.claim(key, load, chunk);
                        if (reply) misses[session * PARTS + (token - PROMPT) * PARTS / (TOKENS - PROMPT)] += missing.size();
                        else prompts += missing.size();
                    }
                    token += rows;
                }
            std::printf("%u\t%d\t%llu", slots, width, (unsigned long long)prompts);
            for (const uint64_t count : misses) std::printf("\t%llu", (unsigned long long)count);
            std::printf("\n");
        }
}
