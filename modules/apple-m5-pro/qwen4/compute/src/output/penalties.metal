#include <metal_stdlib>
using namespace metal;

// Changes the scores of the tokens that a text already has. A text of any length
// has each token once in the list, so the threads never meet at a score.
//
// A row of a pass that tests guesses has a text of its own: that of the list and the
// tokens of its path. Those have their own entries, which count in place of the
// entries of the list.

struct Penalties {
    uint entries;  // of the path and then of the list
    uint stride;   // scores between two rows
    float presence, frequency, repetition;
};

kernel void lwie_penalize(device float *scores [[buffer(0)]],
                          device const uint2 *list [[buffer(1)]],
                          device const uint2 *paths [[buffer(2)]],
                          constant Penalties &penalties [[buffer(3)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint thread_index [[thread_index_in_threadgroup]]) {
    const uint groups = (penalties.entries + THREADS - 1) / THREADS;
    const uint row = group / groups, place = group % groups * THREADS + thread_index;
    if (place >= penalties.entries) return;
    device const uint2 *path = paths + row * PATH;
    const uint2 entry = place < PATH ? path[place] : list[place - PATH];
    // An empty place of a path.
    if (entry.x == 0xFFFFFFFFu) return;
    if (place >= PATH) {
        for (uint other = 0; other < PATH; ++other)
            if (path[other].x == entry.x) return;
    }
    device float &score = scores[row * penalties.stride + entry.x];
    float value = score;
    value *= value > 0.0f ? 1.0f / penalties.repetition : penalties.repetition;
    if (entry.y) value -= penalties.frequency * float(entry.y) + penalties.presence;
    score = value;
}
