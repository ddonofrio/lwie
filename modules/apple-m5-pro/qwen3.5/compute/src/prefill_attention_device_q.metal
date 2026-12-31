// Appended to the optional register reader source for its shared score map and softmax.
kernel void lwie_prefill_attention_block_half_device_q(
    device const float *query_gate [[buffer(0)]], device const half *keys [[buffer(1)]],
    device const half *values [[buffer(2)]], device float *output [[buffer(3)]],

    device const half *packed_q [[buffer(4)]], constant uint2 &p [[buffer(5)]], uint group [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
    constexpr uint R = 8, C = 64;
    threadgroup half weights[4 * R * C];
    threadgroup float stats[3 * 4 * R];
    threadgroup uint rescaled[4];
    threadgroup float2 max_peers[64], sum_peers[32];

    constexpr uint ROWS = 4 * R;
    const uint first = p.x, n = p.y;
    const uint tiles = (n + R - 1) / R;
    const uint kv = group / tiles;
    const uint tile = group % tiles;
    const uint p0 = tile * R;
    const uint live = min(R, n - p0);
    // Keys visible to the threadgroup's last live position.
    const uint visible = first + p0 + live;
    threadgroup float *maximum = stats, *sum = stats + ROWS, *scale = stats + 2 * ROWS;

    if (t < ROWS) { maximum[t] = -INFINITY; sum[t] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto Q = tensor((device half *)packed_q + group * ROWS * BLOCK_HEAD,
                    dextents<int, 2>(BLOCK_HEAD, ROWS), array<int, 2>{1, BLOCK_HEAD});
    auto K = tensor((device half *)keys + kv * BLOCK_HEAD, dextents<int, 2>(BLOCK_HEAD, visible), array<int, 2>{1, 1024});
    auto V = tensor((device half *)values + kv * BLOCK_HEAD, dextents<int, 2>(BLOCK_HEAD, visible), array<int, 2>{1, 1024});
    auto P = tensor(weights, dextents<int, 2>(C, ROWS), array<int, 2>{1, C});

    // S = Q K^T over one chunk; O = P V over the same chunk, accumulated.
    matmul2d<matmul2d_descriptor(ROWS, C, BLOCK_HEAD, false, true, false),
             execution_simdgroups<BLOCK_THREADS / 32>> qk;
    matmul2d<matmul2d_descriptor(ROWS, BLOCK_HEAD, C, false, false, false,
                                 matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<BLOCK_THREADS / 32>> pv;
    auto O = pv.template get_destination_cooperative_tensor<decltype(P), decltype(V), float>();
    #pragma unroll
    for (uint16_t i = 0; i < O.get_capacity(); ++i) {
        if (O.is_valid_element(i)) O[i] = 0.0f;
    }

    for (uint key0 = 0; key0 < visible; key0 += C) {
        auto Kc = K.slice(0, key0);
        auto S = qk.template get_destination_cooperative_tensor<decltype(Q), decltype(Kc), float>();
        qk.run(Q, Kc, S);
        const ScorePacks original = {float4(S[0],S[1],S[2],S[3]), float4(S[4],S[5],S[6],S[7]),
                                     float4(S[8],S[9],S[10],S[11]), float4(S[12],S[13],S[14],S[15])};
        fragment_softmax(transpose_packs(original, t), first, p0, live, key0, t,
                         stats, weights, max_peers, sum_peers, rescaled);
        if (rescaled[0] | rescaled[1] | rescaled[2] | rescaled[3]) {
            #pragma unroll
            for (uint16_t i = 0; i < O.get_capacity(); ++i) {
                if (O.is_valid_element(i)) O[i] *= scale[O.get_multidimensional_index(i)[1]];
            }
        }
        auto Vc = V.slice(0, key0);
        pv.run(P, Vc, O);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint16_t i = 0; i < O.get_capacity(); ++i) {
        if (!O.is_valid_element(i)) continue;
        const auto at = O.get_multidimensional_index(i);
        const uint col = at[0], r = at[1], position = r / 4, head = kv * 4 + r % 4;
        if (position >= live) continue;
        const float gate = query_gate[(p0 + position) * 8192 + head * 512 + BLOCK_HEAD + col];
        output[(p0 + position) * 4096 + head * BLOCK_HEAD + col] = (O[i] / sum[r]) / (1.0f + exp(-gate));
    }
}


kernel void lwie_prefill_attention_device_q_probe(
    device uint *status [[buffer(0)]], uint t [[thread_index_in_threadgroup]]) {
    // These tensors establish operand types only. The probe reads no inputs.
    auto Q = tensor(reinterpret_cast<device half *>(status), dextents<int, 2>(256, 32), array<int, 2>{1, 256});
    auto K = tensor(reinterpret_cast<device half *>(status), dextents<int, 2>(256, 64),
                    array<int, 2>{1, 1024});
    auto Kc = K.slice(0, 0);
    matmul2d<matmul2d_descriptor(32, 64, 256, false, true, false), execution_simdgroups<4>> qk;
    auto scores = qk.get_destination_cooperative_tensor<decltype(Q), decltype(Kc), float>();
    bool matches = scores.get_capacity() == 16;
    for (uint i = 0; i < scores.get_capacity(); ++i) {
        if (!scores.is_valid_element(i)) {
            matches = false;
            continue;
        }
        const uint2 expected = register_origin(t, i / 4) + uint2(i % 4, 0);
        const auto actual = scores.get_multidimensional_index(i);
        matches &= uint(actual[0]) == expected.x && uint(actual[1]) == expected.y;
    }
#ifdef LWIE_TEST_REGISTER_LAYOUT_MISMATCH
    if (t == 0) matches = false;
#endif
    status[t] = matches ? 1u : 0u;
}

kernel void lwie_prefill_pack_device_q(device const float *query_gate [[buffer(0)]], device half *packed_q [[buffer(1)]],
    constant uint2 &p [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
    constexpr uint R = 8, CHANNELS = 256, ROWS = 4 * R, LANES = 128;
    const uint tiles = (p.y + R - 1) / R, kv = group / tiles, tile = group % tiles;
    for (uint i = t; i < ROWS * CHANNELS / 4; i += LANES) {
        const uint row = i / (CHANNELS / 4), col = (i % (CHANNELS / 4)) * 4;
        const uint position = tile * R + row / 4, head = kv * 4 + row % 4;
        const float4 q = *(device const float4 *)(query_gate + position * 8192 + head * 512 + col);
        *(device half4 *)(packed_q + (group * ROWS + row) * CHANNELS + col) = half4(q);
    }
}
