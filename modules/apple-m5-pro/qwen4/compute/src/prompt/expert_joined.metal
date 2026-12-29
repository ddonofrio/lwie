// Both products of a tile of the routed experts in one threadgroup of eight SIMD
// groups. The host compiles this after expert_tiles.metal, with HOLDS, for
// `ExpertForm::joined` only. Each SIMD group walks the matrices as the kernels there
// do, so the bits are theirs. Four pairs of SIMD groups take gate and up over 128
// outputs a turn. Then all eight take down.
//
// The hidden rows go through the memory of the device. The threads that read them are
// in the threadgroup that wrote them, so a barrier is enough and no memory is coherent.
constant constexpr uint JOINED_SIMDS = 8, JOINED_PAIRS = JOINED_SIMDS / 2;
constant constexpr uint IN_TURNS = INNER / (JOINED_PAIRS * 32), DOWN_TURNS = WIDTH / (JOINED_SIMDS * 32);

kernel void lwie_prompt_tiles_joined(device const LwieChunk *chunks [[buffer(0)]],
                                     device const uchar *room [[buffer(1)]],
                                     device const bfloat *input [[buffer(2)]],
                                     device const ushort *routes [[buffer(3)]],
                                     device const Work *work [[buffer(4)]],
                                     device bfloat *hidden [[buffer(5)]],
                                     constant half2 *pairs [[buffer(6)]],
                                     device Output *outputs [[buffer(7)]],
                                     constant Part &part [[buffer(8)]],
                                     uint group [[threadgroup_position_in_grid]],
                                     uint simd [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half2 local_pairs[256];
    threadgroup GroupScales staged[JOINED_SIMDS];
    threadgroup half gates[JOINED_PAIRS][TILE][32];
    const PromptTile tile = tile_at(work, part.most, group);
    const uint sets = (tile.rows + SET - 1) / SET, pair = simd / 2;
    const bool gate_side = simd % 2 == 0;
    const Matrices own = matrices(chunks, room, part, tile.source);
    const uint2 at = matrix_place(lane);
    local_pairs[simd * LANES + lane] = pairs[simd * LANES + lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    SetRows rows;
    for (uint t = 0; t < SETS; ++t)
        for (uint both = 0; both < 2; ++both) {
            const uint row = min(t * SET + at.y + 8 * both, tile.rows - 1);
            rows.row[t][both] = input + routes[tile.first + row] / USED * WIDTH + at.x;
        }
    HeldSums sums;
    for (uint turn = 0; turn < IN_TURNS; ++turn) {
        const uint first = (turn * JOINED_PAIRS + pair) * 32;
        held_product<GATE_FORMAT, IN_SCALES_ONCE, false>(sets, gate_side ? own.gate : own.up, nullptr, INNER, WIDTH, first, at, lane,
                                                         local_pairs, staged + simd, rows, sums, sums);
        if (gate_side)
            for (uint t = 0; t < sets; ++t)
                for (uint e = 0; e < HELD; ++e) {
                    const uint2 to = sum_place(at, e);
                    gates[pair][t * SET + to.x][to.y] = half(sums[t][e]);
                }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!gate_side)
            for (uint t = 0; t < sets; ++t)
                for (uint e = 0; e < HELD; ++e) {
                    const uint2 to = sum_place(at, e);
                    const uint row = t * SET + to.x;
                    if (row < tile.rows)
                        hidden[(tile.first + row) * INNER + first + to.y] = bfloat(activation(float(gates[pair][row][to.y]), sums[t][e]));
                }
        // The next turn writes the gates again, and after the last one down reads the rows.
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }

    for (uint t = 0; t < SETS; ++t)
        for (uint both = 0; both < 2; ++both)
            rows.row[t][both] = hidden + (tile.first + min(t * SET + at.y + 8 * both, tile.rows - 1)) * INNER + at.x;
    for (uint turn = 0; turn < DOWN_TURNS; ++turn) {
        const uint first = (turn * JOINED_SIMDS + simd) * 32;
        held_product<DOWN_FORMAT, SCALES_ONCE, false>(sets, own.down, nullptr, WIDTH, INNER, first, at, lane, nullptr,
                                                      staged + simd, rows, sums, sums);
        for (uint t = 0; t < sets; ++t)
            for (uint e = 0; e < HELD; ++e) {
                const uint2 to = sum_place(at, e);
                const uint row = t * SET + to.x;
                if (row < tile.rows) outputs[routes[tile.first + row] * WIDTH + first + to.y] = TO_OUTPUT(sums[t][e]);
            }
    }
}
