// The product of a stored matrix with the many rows of a prompt chunk, over weights
// that wait in threadgroup memory. The host compiles it after dense_product.metal,
// whose weights it decodes.
//
// A SIMD group multiplies HEIGHT rows, which the matrix units read from the buffer,
// by the 32 outputs that its own threads decode, BATCH inputs at a time. While they
// multiply one batch, the bytes of the next one come from memory. Two batches of
// weights take turns, so no group waits for another.
//
//   HEIGHT   rows of a product in the matrix units: 16, 32, 48 or 64
//   SIMDS    SIMD groups in a threadgroup, 1, 2 or 4
//            Each has 32 outputs of its own, and all of them the same rows
//   SHARES   SIMD groups that share the inputs of the same 32 outputs, 1, 2 or 4. More than
//            one needs SIMDS 1 and GATHER, and then adds their sums. A chunk of few rows
//            has fewer threadgroups than cores, and each then ends sooner
//   BATCH    inputs that a decode takes, 64 or 32. 32 halves the threadgroup memory
//   STEP_INPUTS  inputs of a product, 32 or 64, at most BATCH
//   GATHER   how the outputs leave the matrix units. 0 each lane stores the ones it
//            holds, 1 they meet in threadgroup memory, and a lane stores four at once
//   WALK     threadgroups of rows that lie side by side for the same outputs, before
//            the next outputs. 0 all of them
//   RESULT   stores the outputs in 0 FP32, 1 FP16, 2 BF16
//   DECODE   0, 8 or 9, as in dense_product.metal
//   MIX      1 is the first product of a mix. It gives the low rows and the weights of
//            the streams, silu(sum / 4) and 2 sigmoid(sum / 4)
//            2 is the second one, and gives the mean of the streams, each normed and
//            gated with sigmoid(sum)
//   INJECTED  1 leaves the weights of the streams out of the first product, because
//            mix_norm.metal has computed them
//   EXACT    what those gates multiply: 1 the streams in FP32, with their scales and
//            the norm, 0 the normed rows in BF16
//   PEAK     only measurements use it, and the outputs are then wrong.
//            1 decodes one batch and multiplies it in place of all the others
//            2 also multiplies the same rows, the first ones of the chunk
//
// Whole products read rows past the last one, up to the next multiple of 64. That
// memory has to exist.
#ifndef BATCH
#define BATCH 64
#endif
#ifndef GATHER
#define GATHER 0
#endif
#ifndef SHARES
#define SHARES 1
#endif
#ifndef STEP_INPUTS
#define STEP_INPUTS 32
#endif
#ifndef WALK
#define WALK 0
#endif
#ifndef RESULT
#define RESULT 0
#endif
#ifndef MIX
#define MIX 0
#endif
#ifndef INJECTED
#define INJECTED 0
#endif
#ifndef EXACT
#define EXACT 0
#endif
#ifndef PEAK
#define PEAK 0
#endif
#if !MATRIX || !ROUNDED
#error "A prompt multiplies BF16 rows in the matrix units"
#endif
#if DECODE != 0 && DECODE != 8 && DECODE != 9
#error "The staged product decodes in the forms 0, 8 and 9"
#endif
#if HEIGHT % 16 || HEIGHT > 64 || SIMDS > 4 || SIMDS == 3
#error "The staged product has 16 to 64 rows and 1, 2 or 4 SIMD groups"
#endif

#if (BATCH != 64 && BATCH != 32) || STEP_INPUTS > BATCH
#error "A decode takes 64 or 32 inputs, and a product no more than that"
#endif

#if SHARES != 1 && ((SHARES != 2 && SHARES != 4) || SIMDS != 1 || !GATHER || BATCH != 32 || MIX == 2)
#error "2 or 4 shares take 32 outputs and gather their sums"
#endif

#if MIX == 2 && !GATHER
#error "The second product of a mix gathers its gates"
#endif

#if RESULT == 0
typedef float Result;
#elif RESULT == 1
typedef half Result;
#else
typedef bfloat Result;
#endif

// ---- weights ----

constant constexpr uint PER_RUN = RUN / BATCH, VECTORS = BATCH / 4;  // batches of a run, and vectors of a batch

#if FLOATS
// The weights of a batch for one output, as they are stored.
#if FORMAT == 0
typedef float4 Four;
#else
typedef ushort4 Four;
#endif
struct Batch {
    Four values[VECTORS];
};

inline void load_batch(thread Batch &to, device const uchar *matrix, constant Shape &shape, uint output, uint batch, bool) {
    device const Four *from = (device const Four *)place(matrix, shape, output, batch / PER_RUN).codes + batch % PER_RUN * VECTORS;
#pragma unroll
    for (uint w = 0; w < VECTORS; ++w) to.values[w] = from[w];
}

inline void decode_batch(thread const Batch &from, uint, threadgroup half4 *to) {
#pragma unroll
    for (uint w = 0; w < VECTORS; ++w) {
#if FORMAT == 0
        to[w] = half4(from.values[w]);
#else
        to[w] = half4(as_type<float4>(uint4(from.values[w]) << 16));
#endif
    }
}
#elif BATCH == 32
// The bytes of 32 inputs for one output. Q5_K and Q6_K keep two batches in the
// same bytes and have a header for eight, so a lane loads those only once.
struct Batch {
    uint4 codes[2];
#if FORMAT == 2
    ushort scale;
#else
    uint4 extra, header;
    float scale;
#endif
};

inline void load_batch(thread Batch &to, device const uchar *matrix, constant Shape &shape, uint output, uint batch, bool first) {
    const Place at = place(matrix, shape, output, batch / 2);
#if FORMAT == 2 && TILES
    to.codes[0] = ((device const uint4 *)at.codes)[batch % 2 * 2];
    to.codes[1] = ((device const uint4 *)at.codes)[batch % 2 * 2 + 1];
    to.scale = ((device const ushort *)at.header)[batch % 8];
#elif FORMAT == 2
    // A block of the file: a scale and 32 codes, at an even address.
    device const ushort *block = (device const ushort *)(at.codes + batch % 2 * 34);
    to.scale = block[0];
#pragma unroll
    for (uint w = 0; w < 8; ++w) to.codes[w / 4][w % 4] = uint(block[1 + 2 * w]) | (uint(block[2 + 2 * w]) << 16);
#else
    if (batch % 2 == 0 || first) {
        to.codes[0] = ((device const uint4 *)at.codes)[0];
        to.codes[1] = ((device const uint4 *)at.codes)[1];
#if FORMAT == 3
        const uint2 extra = *(device const uint2 *)at.extra;
        to.extra.x = extra.x;
        to.extra.y = extra.y;
#else
        to.extra = *(device const uint4 *)at.extra;
#endif
    }
    if (batch % 8 == 0 || first) {
        to.header = *(device const uint4 *)at.header;
#if FORMAT == 4
        to.scale = half_at(at.scale);
#endif
    }
#endif
}

inline void decode_batch(thread const Batch &from, uint batch, threadgroup half4 *to) {
#if FORMAT == 2
    // The product of the two is exact before it rounds once, as in FP32.
    const half scale = as_type<half>(from.scale);
#pragma unroll
    for (uint w = 0; w < VECTORS; ++w) to[w] = half4(as_type<char4>(from.codes[w / 4][w % 4])) * scale;
#else
    const uint half_run = batch % 2;
#if FORMAT == 3
    const uint group = batch % 8, shift = 8 * (group % 4);
    const uint high = from.header.w >> shift, both = from.header.y >> shift, others = from.header.z >> shift;
    const uint code_scale = group < 4 ? both & 63u : (high & 15u) | (((both >> 6) & 3u) << 4);
    const uint code_minimum = group < 4 ? others & 63u : ((high >> 4) & 15u) | (((others >> 6) & 3u) << 4);
    const float scale = float(as_type<half>(ushort(from.header.x & 0xFFFFu))) * float(code_scale);
    // The codes without a sign less 16, as in dense_product.metal.
    const float minimum = float(as_type<half>(ushort(from.header.x >> 16))) * float(code_minimum) - 16.0f * scale;
    const uint extra = half_run ? from.extra.y : from.extra.x;
#else
    const uint pair = from.header[batch % 8 / 2] >> (16 * half_run);
    const float2 scales = from.scale * float2(float(as_type<char>(uchar(pair & 0xFFu))), float(as_type<char>(uchar((pair >> 8) & 0xFFu))));
    const float minimum = 0.0f;
    const uint2 extra = half_run ? uint2(from.extra.z, from.extra.w) : uint2(from.extra.x, from.extra.y);
#endif
#pragma unroll
    for (uint w = 0; w < VECTORS; ++w) {
        const uint low = (from.codes[w / 4][w % 4] >> (4 * half_run)) & 0x0F0F0F0Fu;
#if FORMAT == 3
        const uint raw = low | (((extra >> w) & 0x01010101u) << 4);
#else
        const uint raw = low | (((extra[w / 4] >> (w % 4 * 2)) & 0x03030303u) << 4);
        const float scale = scales[w / 4];
#endif
#if DECODE == 0
        to[w] = half4(float4(centred(raw, FORMAT == 3 ? 16.0h : 32.0h)) * scale - minimum);
#else
        to[w] = weights_of(raw, scale, minimum);
#endif
    }
#endif
}
#else
#if TILES
typedef Stored Batch;

inline void load_batch(thread Batch &to, device const uchar *matrix, constant Shape &shape, uint output, uint run, bool) {
    to = stored_run(place(matrix, shape, output, run), run);
}
#else
// Two blocks of Q8_0 as the file has them: a scale and 32 codes each, at even addresses.
struct Batch {
    uint codes[WORDS];
    ushort scale[GROUPS];
};

inline void load_batch(thread Batch &to, device const uchar *matrix, constant Shape &shape, uint output, uint run, bool) {
    const Place at = place(matrix, shape, output, run);
#pragma unroll
    for (uint g = 0; g < GROUPS; ++g) {
        device const ushort *block = (device const ushort *)(at.codes + g * 34);
        to.scale[g] = block[0];
#pragma unroll
        for (uint w = 0; w < GROUP; ++w) to.codes[g * GROUP + w] = uint(block[1 + 2 * w]) | (uint(block[2 + 2 * w]) << 16);
    }
}

inline Scales scales(thread const Batch &from, uint) {
    Scales result;
#pragma unroll
    for (uint g = 0; g < GROUPS; ++g) {
        result.scale[g] = float(as_type<half>(from.scale[g]));
        result.minimum[g] = 0.0f;
    }
    return result;
}

inline half4 code(thread const Batch &from, uint w) { return half4(as_type<char4>(from.codes[w])); }
#endif

inline void decode_batch(thread const Batch &from, uint run, threadgroup half4 *to) {
    const Scales scaled = scales(from, run);
#pragma unroll
    for (uint w = 0; w < WORDS; ++w) {
        const float scale = scaled.scale[w / GROUP], minimum = scaled.minimum[w / GROUP];
#if DECODE == 0
        to[w] = half4(float4(code(from, w)) * scale - minimum);
#elif FORMAT == 2
        to[w] = weights_of(from.codes[w / 4][w % 4] ^ 0x80808080u, scale, minimum);
#else
        to[w] = weights_of(raw_code(from, w), scale, minimum);
#endif
    }
}
#endif

// ---- the product ----

// A mix computes with its sums before it stores them, and parts have to be added.
#if MIX || SHARES > 1
typedef float Kept;
#else
typedef Result Kept;
#endif

constant constexpr uint COLUMNS = SIMDS * 32;
constant constexpr uint STAGE = 32 * BATCH;  // weights of 32 outputs
// Vectors of threadgroup memory of a SIMD group: two batches of weights, and in the end its outputs.
constant constexpr uint STAGES = 2 * STAGE / 8, GATHERED = GATHER ? HEIGHT * 32 * sizeof(Kept) / 16 : 0;
constant constexpr uint ROOM = STAGES > GATHERED ? STAGES : GATHERED;

constant constexpr auto STAGED =
    matmul2d_descriptor(HEIGHT, 32, STEP_INPUTS, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
typedef tensor<device bfloat, extents<int, STEP_INPUTS, HEIGHT>, tensor_inline> RowsOperand;
typedef tensor<threadgroup half, extents<int, STEP_INPUTS, 32>, tensor_inline> WeightsOperand;

// Which outputs and which rows a threadgroup takes.
inline uint2 walk(uint group, constant Shape &shape, uint outputs) {
    const uint blocks = (outputs + COLUMNS - 1) / COLUMNS, tiles = (shape.rows + HEIGHT - 1) / HEIGHT;
    const uint beside = WALK == 0 ? tiles : min(uint(WALK), tiles);
    const uint band = group / (beside * blocks), within = group % (beside * blocks);
    const uint across = min(beside, tiles - band * beside);
    return uint2(within / across, band * beside + within % across);
}

constant constexpr uint MIX_RANK = 256;
#if MIX == 2
constant constexpr uint MIX_WIDTH = 2048;

struct MixPass {
    Shape shape;
    uint keeps;  // whether the mixed rows are needed in FP32 too
};
#endif

#if MIX != 2
// Stores one output of a row: the sum itself, or what a mix makes of it.
inline void keep(device Result *output, device float *weights, constant Shape &shape, uint row, uint column, float sum) {
#if MIX
    const float mean = sum / STREAMS, gate = 1.0f / (1.0f + exp(-mean));
    if (column < MIX_RANK) {
        output[row * MIX_RANK + column] = Result(mean * gate);
    } else {
        weights[row * STREAMS + column - MIX_RANK] = 2.0f * gate;
    }
#else
    output[row * shape.output_stride + column] = Result(sum);
#endif
}
#endif

kernel void lwie_prompt_product(device const uchar *matrix [[buffer(0)]],
                                device const Value *input [[buffer(1)]],
#if MIX == 2
                                device const bfloat4 *normed [[buffer(2)]],
                                device const float4 *streams [[buffer(3)]],
                                device const float *scales [[buffer(4)]],
                                device const float4 *norm [[buffer(5)]],
                                device bfloat4 *mixed [[buffer(6)]],
                                device float4 *exact [[buffer(7)]],
                                constant MixPass &pass [[buffer(8)]],
#elif MIX
                                device Result *output [[buffer(2)]],
                                device float *weights [[buffer(3)]],
                                constant Shape &shape [[buffer(4)]],
#else
                                device Result *output [[buffer(2)]],
                                constant Shape &shape [[buffer(3)]],
#endif
                                uint group [[threadgroup_position_in_grid]],
                                uint simd [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 room[SIMDS * SHARES * ROOM];
#if MIX == 2
    constant Shape &shape = pass.shape;
    const uint outputs = MIX_WIDTH;
#else
    const uint outputs = INJECTED ? MIX_RANK : shape.outputs;
#endif
    const uint2 at = walk(group, shape, outputs);
    const uint first = at.x * COLUMNS + (SHARES > 1 ? 0 : simd * 32), first_row = at.y * HEIGHT;
    // Outputs that do not exist need no product, and no SIMD group waits for another.
    if (first >= outputs) return;
    // The last product takes rows of the one before it, to end where the memory does.
    const uint whole = (shape.rows + 63) / 64 * 64, from = min(first_row, whole - HEIGHT);
    device bfloat *rows = (device bfloat *)const_cast<device Value *>(input) + from * shape.input_stride;
    threadgroup half *stage = (threadgroup half *)(room + simd * ROOM);
    const uint left_out = first_row - from, live = min(shape.rows - from, uint(HEIGHT));

#if MIX == 2
    // The gates of the same 32 columns for one stream after another.
    float4 mean[HEIGHT / 4];
#pragma unroll
    for (uint i = 0; i < HEIGHT / 4; ++i) mean[i] = 0.0f;
    for (uint stream = 0; stream < STREAMS; ++stream) {
    const uint column = stream * MIX_WIDTH + first + lane;
    simdgroup_barrier(mem_flags::mem_threadgroup);
#else
    // A thread decodes one output. Past the last one it repeats that and stores nothing.
    const uint column = min(first + lane, outputs - 1);
#endif
    matmul2d<STAGED, execution_simdgroup> op;
    auto sums = op.template get_destination_cooperative_tensor<RowsOperand, WeightsOperand, float>();
#pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) sums[e] = 0.0f;

    // Each part has as many whole runs as the others.
    const uint own_batches = shape.inputs / BATCH / SHARES, start = SHARES > 1 ? simd * own_batches : 0, batches = start + own_batches;
    Batch next;
    load_batch(next, matrix, shape, column, start, true);
    for (uint batch = start; batch < batches; ++batch) {
        threadgroup half *staged = stage + (PEAK ? 0 : batch % 2) * STAGE;
#if PEAK
        if (batch == start)
#endif
        {
            decode_batch(next, batch, (threadgroup half4 *)staged + lane * VECTORS);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
#if !PEAK
        if (batch + 1 < batches) load_batch(next, matrix, shape, column, batch + 1, false);
#endif
#pragma unroll
        for (uint s = 0; s < BATCH / STEP_INPUTS; ++s) {
            RowsOperand left(rows + (PEAK == 2 ? 0 : batch * BATCH) + s * STEP_INPUTS, extents<int, STEP_INPUTS, HEIGHT>(),
                             array<int, 2>{1, int(shape.input_stride)});
            WeightsOperand right(staged + s * STEP_INPUTS, extents<int, STEP_INPUTS, 32>(), array<int, 2>{1, int(BATCH)});
            op.run(left, right, sums);
        }
    }

#if !MIX
    device float *weights = nullptr;
#endif
#if MIX != 2
    const uint live_columns = min(outputs - first, 32u);
#endif
#if GATHER
    threadgroup Kept *gathered = (threadgroup Kept *)stage;
    simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
#pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) {
        if (!sums.is_valid_element(e)) continue;
        const auto where = sums.get_multidimensional_index(e);
        const uint c = uint(where[0]), r = uint(where[1]);
#if GATHER
        gathered[r * 32 + c] = Kept(float(sums[e]));
#else
        if (r >= left_out && r < live && c < live_columns) keep(output, weights, shape, from + r, first + c, sums[e]);
#endif
    }
#if GATHER
    simdgroup_barrier(mem_flags::mem_threadgroup);
#if MIX == 2
#pragma unroll
    for (uint i = 0; i < HEIGHT / 4; ++i) {
        const uint v = i * 32 + lane, r = v / 8, row = from + r;
        if (r < left_out || r >= live) continue;
        const uint own = stream * (MIX_WIDTH / 4) + first / 4 + v % 8, value = row * STREAMS * (MIX_WIDTH / 4) + own;
#if EXACT
        const float4 residual = streams[value] * scales[row * STREAMS + stream] * norm[own];
#else
        const float4 residual = float4(normed[value]);
#endif
        mean[i] += residual * (1.0f / (1.0f + exp(-((threadgroup const float4 *)gathered)[v])));
    }
    }
#pragma unroll
    for (uint i = 0; i < HEIGHT / 4; ++i) {
        const uint v = i * 32 + lane, r = v / 8, value = (from + r) * (MIX_WIDTH / 4) + first / 4 + v % 8;
        if (r < left_out || r >= live) continue;
        mixed[value] = bfloat4(mean[i] / STREAMS);
        if (pass.keeps) exact[value] = mean[i] / STREAMS;
    }
#else
#if SHARES > 1
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    // The SIMD groups of all parts share the rows.
#pragma unroll
    for (uint v = (SHARES > 1 ? simd * 32 : 0) + lane; v < HEIGHT * 8; v += SHARES * 32) {
        const uint r = v / 8, c = v % 8 * 4;
        if (r < left_out || r >= live) continue;
#if MIX || SHARES > 1
        float4 sum = ((threadgroup const float4 *)(SHARES > 1 ? room : (threadgroup uint4 *)gathered))[v];
#pragma unroll
        for (uint part = 1; part < SHARES; ++part) sum += ((threadgroup const float4 *)(room + part * ROOM))[v];
#endif
#if MIX
        const float4 mean = sum / STREAMS, gate = 1.0f / (1.0f + exp(-mean));
        const uint column = first + c, row = from + r;
        if (column < MIX_RANK) {
            const float4 low = mean * gate;
#pragma unroll
            for (uint i = 0; i < 4; ++i) output[row * MIX_RANK + column + i] = Result(low[i]);
        } else if (column == MIX_RANK) {
            *(device float4 *)(weights + row * STREAMS) = 2.0f * gate;
        }
#elif SHARES > 1
#pragma unroll
        for (uint i = 0; i < 4; ++i) {
            if (c + i < live_columns) output[(from + r) * shape.output_stride + first + c + i] = Result(sum[i]);
        }
#else
        // The bits of four outputs.
#if RESULT == 0
        typedef uint4 Whole;
        typedef packed_uint4 Packed;
#else
        typedef uint2 Whole;
        typedef packed_uint2 Packed;
#endif
        device Result *to = output + (from + r) * shape.output_stride + first + c;
        if (c + 4 <= live_columns) {
            *(device Packed *)to = Packed(((threadgroup const Whole *)gathered)[v]);
        } else {
            for (uint i = c; i < live_columns; ++i) to[i - c] = gathered[r * 32 + i];
        }
#endif
    }
#endif
#endif
}
