#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct LwiePrefillTileParams { uint rows, blocks, inputStride, outputStride, positionTiles; };
// One owner per element. No later operation consumes the raw gate.
kernel void lwie_prefill_activate(device float *gate [[buffer(0)]],device const float *up [[buffer(1)]],
 uint i [[thread_position_in_grid]]) {
 float g=gate[i], t=exp(-abs(g));
 gate[i]=((g>=0?g:g*t)/(1+t))*up[i];
}


kernel void lwie_prefill_conv(device float *qkv [[buffer(0)]],device float *history [[buffer(1)]],
 device const float4 *weights [[buffer(2)]],constant uint2 &p [[buffer(3)]],
 uint channel [[thread_position_in_grid]]) {
 constexpr uint channels=8192;
 const uint s0=p.y, s1=(s0+1)%3, s2=(s0+2)%3;
 float a=history[s0*channels+channel], b=history[s1*channels+channel], c=history[s2*channels+channel];
 const float4 filter=weights[channel];
 for (uint i=0;i<p.x;++i) {
    const uint index=i*channels+channel;
    const float raw=qkv[index], sum=dot(float4(a,b,c,raw),filter);
    qkv[index]=sum/(1.f+exp(-sum));
    a=b;b=c;c=raw;
 }
 history[((s0+p.x)%3)*channels+channel]=a;
 history[((s1+p.x)%3)*channels+channel]=b;
 history[((s2+p.x)%3)*channels+channel]=c;
}
kernel void lwie_prefill_delta_inputs(
    device float *qkv [[buffer(0)]],
    device const float *alpha [[buffer(1)]],
    device const float *beta_logits [[buffer(2)]],
    device const float *dt_bias [[buffer(3)]],
    device const float *a [[buffer(4)]],
    device float2 *gates [[buffer(5)]],
    constant float &epsilon [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {

 const uint head=group%32, i=group/32;
 qkv+=i*8192; alpha+=i*64; beta_logits+=i*64; gates+=i*32;

    const uint base = head * 128 + lane;
    const float x0 = qkv[base];
    const float x1 = qkv[base + 32];
    const float x2 = qkv[base + 64];
    const float x3 = qkv[base + 96];
    const float squared = simd_sum(fma(x0, x0, fma(x1, x1, fma(x2, x2, x3 * x3))));
    const float scale = rsqrt(squared + epsilon);
    qkv[base] = x0 * scale;
    qkv[base + 32] = x1 * scale;
    qkv[base + 64] = x2 * scale;
    qkv[base + 96] = x3 * scale;

    if (lane == 0) {
        const float x = alpha[head] + dt_bias[head];
        const float e = exp(-abs(x));
        // Preserve the tail when 1 + e rounds to one in FP32.
        const float correction = e < 0.000244140625f
            ? fma(-0.5f * e, e, e)
            : precise::log(1.0f + e);
        const float softplus = max(x, 0.0f) + correction;
        const float b = beta_logits[head];
        const float t = exp(-abs(b));
        const float beta = (b >= 0.0f ? 1.0f : t) / (1.0f + t);
        gates[head] = float2(exp(softplus * a[head]), beta);
    }
}
kernel void lwie_prefill_delta_output(
    device float *output [[buffer(0)]],
    device const float *z [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    constant float &epsilon [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {

 const uint head=group%32, i=group/32;
 output+=i*4096; z+=i*4096;

    const uint base = head * 128 + lane;
    float values[4];
    float sum = 0.0f;
    for (uint part = 0; part < 4; ++part) {
        const float v = output[base + part * 32];
        values[part] = v;
        sum = fma(v, v, sum);
    }
    const float scale = rsqrt(simd_sum(sum) * (1.0f / 128.0f) + epsilon);
    for (uint part = 0; part < 4; ++part) {
        const uint col = lane + part * 32;
        const float gate = z[head * 128 + col];
        const float t = exp(-abs(gate));
        const float silu = (gate >= 0.0f ? gate : gate * t) / (1.0f + t);
        output[head * 128 + col] = ((values[part] * scale) * weights[col]) * silu;
    }
}

kernel void lwie_prefill_delta_step(device const float *qkv [[buffer(0)]],device const float2 *gates [[buffer(1)]],
 device float *state [[buffer(2)]],device float *out [[buffer(3)]],constant uint &width [[buffer(4)]],
 uint group [[threadgroup_position_in_grid]],uint slice [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
 const uint row=group*4+slice, head=row/128, q_base=(head%16)*128, k_base=q_base+2048, s_base=row*128;
 float s[4];
 for(uint part=0;part<4;++part) s[part]=state[s_base+lane+part*32];
 for(uint i=0;i<width;++i) {
   device const float *qkv_i=qkv+i*8192;
   const float2 gate=gates[i*32+head];
   float k[4], prediction=0.f;
   for(uint part=0;part<4;++part) {
     const uint col=lane+part*32;
     s[part]*=gate.x; k[part]=qkv_i[k_base+col];
     prediction=fma(s[part],k[part],prediction);
   }
   const float delta=(qkv_i[4096+row]-simd_sum(prediction))*gate.y;
   float projected=0.f;
   for(uint part=0;part<4;++part) {
     s[part]=fma(k[part],delta,s[part]);
     projected=fma(s[part],qkv_i[q_base+lane+part*32],projected);
   }
   const float result=simd_sum(projected)*rsqrt(128.f);
   if(lane==0) out[i*4096+row]=result;
 }
 for(uint part=0;part<4;++part) state[s_base+lane+part*32]=s[part];
}

kernel void lwie_prefill_attention_inputs(
    device float *query_gate [[buffer(0)]],
    device float *key_slot [[buffer(1)]],
    device const float *query_norm [[buffer(2)]],
    device const float *key_norm [[buffer(3)]],
    constant float2 *rotation [[buffer(4)]],
    constant float &epsilon [[buffer(5)]],
    uint tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint group=tile%20, position=tile/20;
    query_gate+=position*8192; key_slot+=position*1024; rotation+=position*32;
    const bool key = group >= 16;
    device float *head = key ? key_slot + (group - 16) * 256 : query_gate + group * 512;
    device const float *weight = key ? key_norm : query_norm;
    float values[8];
    float sum = 0.0f;
    for (uint part = 0; part < 8; ++part) {
        const float x = head[lane + part * 32];
        values[part] = x;
        sum = fma(x, x, sum);
    }
    const float r = rsqrt(simd_sum(sum) * (1.0f / 256.0f) + epsilon);
    for (uint part = 0; part < 8; ++part) {
        values[part] = (values[part] * r) * weight[lane + part * 32];
    }
    // Rotate channels [0,32) with [32,64); leave the other 192 untouched
    // by RoPE. The query gate never participates in normalization or RoPE.
    const float2 cs = rotation[lane];
    const float a = values[0];
    const float b = values[1];
    values[0] = fma(a, cs.x, -b * cs.y);
    values[1] = fma(a, cs.y, b * cs.x);
    for (uint part = 0; part < 8; ++part) {
        head[lane + part * 32] = values[part];
    }
}

kernel void lwie_prefill_attention(
    device const float *query_gate [[buffer(0)]],
    device const float *keys [[buffer(1)]],
    device const float *values [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant uint &first [[buffer(4)]],
    uint tile [[threadgroup_position_in_grid]],
    uint slice [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint group=tile%4, position=tile/4, tokens=first+position+1;
    query_gate+=position*8192; output+=position*4096;
    const uint head = group * 4 + slice;
    const uint kv_head = head / 4;
    float q[8], weighted[8];
    for (uint part = 0; part < 8; ++part) {
        q[part] = query_gate[head * 512 + lane + 32 * part];
        weighted[part] = 0.0f;
    }

    // Online softmax: keep all accumulators in the SIMD group across the
    // causal prefix, avoiding a separate device-memory logits buffer.
    float maximum = -INFINITY;
    float normalizer = 0.0f;
    for (uint token = 0; token < tokens; ++token) {
        const ulong base = ulong(token) * 1024 + kv_head * 256 + lane;
        float product = 0.0f;
        for (uint part = 0; part < 8; ++part) {
            product = fma(q[part], keys[base + part * 32], product);
        }
        const float score = simd_sum(product) * 0.0625f;
        const float next_max = max(score, maximum);
        const float keep = exp(maximum - next_max);
        const float add = exp(score - next_max);
        normalizer = fma(normalizer, keep, add);
        for (uint part = 0; part < 8; ++part) {
            weighted[part] = fma(values[base + part * 32], add, weighted[part] * keep);
        }
        maximum = next_max;
    }
    for (uint part = 0; part < 8; ++part) {
        const uint col = lane + part * 32;
        const float gate = query_gate[head * 512 + 256 + col];
        output[head * 256 + col] = (weighted[part] / normalizer) / (1.0f + exp(-gate));
    }
}

kernel void lwie_prefill_attention_half(
    device const float *query_gate [[buffer(0)]],
    device const half *keys [[buffer(1)]],
    device const half *values [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant uint &first [[buffer(4)]],
    uint tile [[threadgroup_position_in_grid]],
    uint slice [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint group=tile%4, position=tile/4, tokens=first+position+1;
    query_gate+=position*8192; output+=position*4096;
    const uint head = group * 4 + slice;
    const uint kv_head = head / 4;
    float q[8], weighted[8];
    for (uint part = 0; part < 8; ++part) {
        q[part] = query_gate[head * 512 + lane + 32 * part];
        weighted[part] = 0.0f;
    }

    // Online softmax: keep all accumulators in the SIMD group across the
    // causal prefix, avoiding a separate device-memory logits buffer.
    float maximum = -INFINITY;
    float normalizer = 0.0f;
    for (uint token = 0; token < tokens; ++token) {
        const ulong base = ulong(token) * 1024 + kv_head * 256 + lane;
        float product = 0.0f;
        for (uint part = 0; part < 8; ++part) {
            product = fma(q[part], float(keys[base + part * 32]), product);
        }
        const float score = simd_sum(product) * 0.0625f;
        const float next_max = max(score, maximum);
        const float keep = exp(maximum - next_max);
        const float add = exp(score - next_max);
        normalizer = fma(normalizer, keep, add);
        for (uint part = 0; part < 8; ++part) {
            weighted[part] = fma(float(values[base + part * 32]), add, weighted[part] * keep);
        }
        maximum = next_max;
    }
    for (uint part = 0; part < 8; ++part) {
        const uint col = lane + part * 32;
        const float gate = query_gate[head * 512 + 256 + col];
        output[head * 256 + col] = (weighted[part] / normalizer) / (1.0f + exp(-gate));
    }
}


kernel void lwie_prefill_tile_packed(device const uchar *weights [[buffer(0)]],device const float *x [[buffer(1)]],
 device float *y [[buffer(2)]],constant LwiePrefillTileParams &p [[buffer(3)]],
 uint group [[threadgroup_position_in_grid]],uint t [[thread_index_in_threadgroup]],uint g [[simdgroup_index_in_threadgroup]]) {
 threadgroup float wTile[32*32], xTile[32*32];
 // Each SIMD group owns a 16x16 quadrant. All groups share staged weights and input.
 uint2 tile=p.positionTiles ? uint2(group/p.positionTiles,group%p.positionTiles) : uint2(group%(p.rows/32),group/(p.rows/32));
 const uint row0=tile.x*32, pos0=tile.y*32, r=(g&1)*16, n=(g>>1)*16;
 simdgroup_float8x8 c00=make_filled_simdgroup_matrix<float,8,8>(0.f);
 simdgroup_float8x8 c01=c00,c10=c00,c11=c00;
 for(uint b=0;b<p.blocks;b++){
   const uint i=t%4*8, v=t/4;
   const uint pos=b*p.rows+row0+v;
   const device half *scales=(device const half *)(weights+32*p.rows*p.blocks);
   const float scale=float(scales[pos]);
   device const packed_char4 *block=(device const packed_char4 *)(weights+32*pos+i);
   const float4 a=float4(char4(block[0]))*scale, z=float4(char4(block[1]))*scale;
   for(uint el=0;el<4;el++) {
     wTile[(i+el)*32+v]=a[el];
     wTile[(i+el+4)*32+v]=z[el];
   }
   *(threadgroup float4 *)(xTile+v*32+i)=*(device const float4 *)(x+(pos0+v)*p.inputStride+b*32+i);
   *(threadgroup float4 *)(xTile+v*32+i+4)=*(device const float4 *)(x+(pos0+v)*p.inputStride+b*32+i+4);
   threadgroup_barrier(mem_flags::mem_threadgroup);
   for(uint k=0;k<32;k+=8) {
     simdgroup_float8x8 a0,a1,w0,w1;
     simdgroup_load(a0,xTile+n*32+k,32);
     simdgroup_load(a1,xTile+(n+8)*32+k,32);
     simdgroup_load(w0,wTile+k*32+r,32);
     simdgroup_load(w1,wTile+k*32+r+8,32);
     simdgroup_multiply_accumulate(c00,a0,w0,c00);
     simdgroup_multiply_accumulate(c01,a0,w1,c01);
     simdgroup_multiply_accumulate(c10,a1,w0,c10);
     simdgroup_multiply_accumulate(c11,a1,w1,c11);
   }
   threadgroup_barrier(mem_flags::mem_threadgroup);
 }
 device float *out=y+(pos0+n)*p.outputStride+row0+r;
 simdgroup_store(c00,out,p.outputStride);
 simdgroup_store(c01,out+8,p.outputStride);
 simdgroup_store(c10,out+8*p.outputStride,p.outputStride);
 simdgroup_store(c11,out+8*p.outputStride+8,p.outputStride);
}



kernel void lwie_prefill_pack(device const uchar *src [[buffer(0)]],device uchar *dest [[buffer(1)]],
 constant LwiePrefillTileParams &p [[buffer(2)]],uint ti [[thread_index_in_threadgroup]],uint group [[threadgroup_position_in_grid]]) {
 const uint R=16, B=8;
 threadgroup packed_uchar4 chunks[R*B*8];
 threadgroup ushort scales[R*B];
 const uint bx=group%(p.blocks/B)*B, ry=group/(p.blocks/B)*R;
 const uint r0=ti/B,b0=ti%B;
 // The final pack parameter describes the *source* layout.
 const uint row=ry+r0, col=bx+b0, layout=p.positionTiles&3;
 const uint index=layout==2 ? (row/4*p.blocks+col)*4+row%4 : row*p.blocks+col;
 device const packed_uchar4 *block;
 if(layout==0){
   device const uchar *in=src+index*34;
   scales[ti]=ushort(ushort(in[0])|(ushort(in[1])<<8));
   block=(device const packed_uchar4 *)(in+2);
 } else {
   const device ushort *source_scales=(device const ushort *)(src+p.rows*p.blocks*32);
   scales[ti]=source_scales[index];
   block=(device const packed_uchar4 *)(src+index*32);
 }
 for(uint i=0;i<8;i++) chunks[ti*8+i]=block[i];
 threadgroup_barrier(mem_flags::mem_threadgroup);
 const uint r=ti%R, b=ti/R;
 const uint at=(bx+b)*p.rows+ry+r;
 ((device ushort *)(dest+p.rows*p.blocks*32))[at]=scales[r*B+b];
 device packed_uchar4 *out=(device packed_uchar4 *)(dest+at*32);
 if((p.positionTiles&4)!=0){
    device uchar *fragment_out=dest+((bx+b)*p.rows+ry+(r/8)*8)*32+r%8;
    for(uint i=0;i<8;i++){
        packed_uchar4 word=chunks[(r*B+b)*8+i];
        for(uint j=0;j<4;j++) fragment_out[8*(4*i+j)]=word[j];
    }
 } else {
    for(uint i=0;i<8;i++) out[i]=chunks[(r*B+b)*8+i];
 }
}

kernel void lwie_prefill_keys(
    device float *query_gate [[buffer(0)]],
    device float *key_slot [[buffer(1)]],
    device const float *query_norm [[buffer(2)]],
    device const float *key_norm [[buffer(3)]],
    constant float2 *rotation [[buffer(4)]],
    constant float &epsilon [[buffer(5)]],
    uint tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint group=tile%4, position=tile/4;
    device float *head=key_slot+position*1024+group*256;
    device const float *weight=key_norm;
    rotation+=position*32;
    float values[8];
    float sum = 0.0f;
    for (uint part = 0; part < 8; ++part) {
        const float x = head[lane + part * 32];
        values[part] = x;
        sum = fma(x, x, sum);
    }
    const float r = rsqrt(simd_sum(sum) * (1.0f / 256.0f) + epsilon);
    for (uint part = 0; part < 8; ++part) {
        values[part] = (values[part] * r) * weight[lane + part * 32];
    }
    // Rotate channels [0,32) with [32,64); leave the other 192 untouched
    // by RoPE. The query gate never participates in normalization or RoPE.
    const float2 cs = rotation[lane];
    const float a = values[0];
    const float b = values[1];
    values[0] = fma(a, cs.x, -b * cs.y);
    values[1] = fma(a, cs.y, b * cs.x);
    for (uint part = 0; part < 8; ++part) {
        head[lane + part * 32] = values[part];
    }
}


kernel void lwie_prefill_rms(
    device float *hidden [[buffer(0)]],
    device const float *residual [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device float *normalized [[buffer(3)]],
    constant LwieResidualRmsParams &params [[buffer(4)]],
    uint position [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    hidden+=position*4096; residual+=position*4096; normalized+=position*4096;
    float local[16];
    float sum = 0.0f;
    const bool add = params.add_residual != 0;
    for (uint part = 0; part < 16; ++part) {
        const uint col = tid + part * 256;
        float v = hidden[col];
        if (add) {
            v += residual[col];
            hidden[col] = v;
        }
        local[part] = v;
        sum = fma(v, v, sum);
    }

    threadgroup float partial[8];
    threadgroup float scale;
    const float subtotal = simd_sum(sum);
    if (lane == 0) partial[simd_group] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        const float total = simd_sum(lane < 8 ? partial[lane] : 0.0f);
        if (lane == 0) scale = rsqrt(total * (1.0f / 4096.0f) + params.epsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint part = 0; part < 16; ++part) {
        const uint col = tid + part * 256;
        normalized[col] = (local[part] * scale) * weights[col];
    }
}

kernel void lwie_prefill_tile_wide(device const uchar *weights [[buffer(0)]],device const float *x [[buffer(1)]],
 device float *y [[buffer(2)]],constant LwiePrefillTileParams &p [[buffer(3)]],
 uint group [[threadgroup_position_in_grid]],uint groupCount [[threadgroups_per_grid]],
 uint t [[thread_index_in_threadgroup]],uint g [[simdgroup_index_in_threadgroup]]) {
 constexpr uint M=64,N=32,S=M+4,RW=M/16,CW=N/16;
 const uint rowCount=groupCount/p.positionTiles;
 uint2 tile=uint2(group/p.positionTiles,group%p.positionTiles);
 if(rowCount<p.rows/M){
    // Within a four-row stripe, neighboring groups reuse the same
    // activation tile. The partial final stripe covers only GPU rows.
    constexpr uint stripe=4;
    const uint rowBase=group/(stripe*p.positionTiles)*stripe;
    const uint rowsHere=min(stripe,rowCount-rowBase);
    const uint sub=group-rowBase*p.positionTiles;
    tile=uint2(rowBase+sub%rowsHere,sub/rowsHere);
 }
 const device half *scales=(device const half *)(weights+32*p.rows*p.blocks);
 threadgroup float wTile[32*S],xTile[32*N];
 const uint row0=tile.x*M, pos0=tile.y*N, r=(g&1)*(M/2), n=(g>>1)*(N/2);
 simdgroup_float8x8 accum[CW][RW];
 #pragma unroll
 for(uint i=0;i<CW;i++){
  #pragma unroll
  for(uint j=0;j<RW;j++)accum[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
 }
 for(uint b=0;b<p.blocks;b++){
   for(uint job=t;job<M*4;job+=128){
      const uint v=job/4,i=(job%4)*8;
      const uint pos=b*p.rows+row0+v;
      const float scale=float(scales[pos]);
      auto block=(device const packed_char4 *)(weights+32*pos+i);
      const float4 a=float4(char4(block[0]))*scale,z=float4(char4(block[1]))*scale;
      for(uint k=0;k<4;k++){wTile[(i+k)*S+v]=a[k];wTile[(i+k+4)*S+v]=z[k];}
   }
   for(uint job=t;job<N*4;job+=128){
      const uint v=job/4,i=(job%4)*8;
      const uint xoff=(pos0+v)*p.inputStride+b*32+i;
      *(threadgroup float4 *)(xTile+v*32+i)=*(device const float4 *)(x+xoff);
      *(threadgroup float4 *)(xTile+v*32+i+4)=*(device const float4 *)(x+xoff+4);
   }
   threadgroup_barrier(mem_flags::mem_threadgroup);
   for(uint k=0;k<32;k+=8){
      simdgroup_float8x8 a[CW],w[RW];
      #pragma unroll
      for(uint i=0;i<CW;i++)simdgroup_load(a[i],xTile+(n+8*i)*32+k,32);
      #pragma unroll
      for(uint j=0;j<RW;j++)simdgroup_load(w[j],wTile+k*S+r+8*j,S);
      #pragma unroll
      for(uint i=0;i<CW;i++){
        #pragma unroll
        for(uint j=0;j<RW;j++)simdgroup_multiply_accumulate(accum[i][j],a[i],w[j],accum[i][j]);
      }
   }
   threadgroup_barrier(mem_flags::mem_threadgroup);
 }
 device float *out=y+(pos0+n)*p.outputStride+row0+r;
 #pragma unroll
 for(uint i=0;i<CW;i++){
  #pragma unroll
  for(uint j=0;j<RW;j++)simdgroup_store(accum[i][j],out+8*i*p.outputStride+8*j,p.outputStride);
 }
}

template<typename T>
static inline void prefill_attention_pair(
    device const float *query_gate,
    device const T *keys, device const T *values, device float *output,
    uint first, uint tile, uint slice, uint lane
) {
    constexpr uint S=2;
    const uint group=tile%4, position=tile/4*S, head=group*4+slice;
    query_gate+=position*8192+head*512;
    output+=position*4096+head*256;
    const uint tokens=first+position+1;
    float q[S][8], weighted[S][8];
    float maximum[S], normalizer[S];
    #pragma unroll
    for(uint i=0;i<S;i++){
        maximum[i]=-INFINITY;
        normalizer[i]=0.0f;
        #pragma unroll
        for(uint p=0;p<8;p++){
            q[i][p]=query_gate[i*8192+lane+p*32];
            weighted[i][p]=0.0f;
        }
    }

    // The pair has the same ordered causal prefix except for one token.
    // Reuse each K/V read across both queries; keep softmax states separate.
    for(uint t=0;t<tokens+1;t++){
        const ulong base=ulong(t)*1024+group*256+lane;
        float product[S]={0.0f,0.0f};
        #pragma unroll
        for(uint p=0;p<8;p++){
            const float k=float(keys[base+p*32]);
            #pragma unroll
            for(uint i=0;i<S;i++) product[i]=fma(q[i][p],k,product[i]);
        }
        float keep[S],add[S];
        #pragma unroll
        for(uint i=0;i<S;i++){
            const float score=simd_sum(product[i])*0.0625f;
            const float next=max(score,maximum[i]);
            keep[i]=exp(maximum[i]-next);
            add[i]=exp(score-next);
            if(t<tokens+i) {
                normalizer[i]=fma(normalizer[i],keep[i],add[i]);
                maximum[i]=next;
            }
        }
        #pragma unroll
        for(uint p=0;p<8;p++){
            const float v=float(values[base+p*32]);
            #pragma unroll
            for(uint i=0;i<S;i++){
                if(t<tokens+i) weighted[i][p]=fma(v,add[i],weighted[i][p]*keep[i]);
            }
        }
    }
    #pragma unroll
    for(uint i=0;i<S;i++){
        #pragma unroll
        for(uint p=0;p<8;p++){
            const uint col=lane+p*32;
            const float gate=query_gate[i*8192+256+col];
            output[i*4096+col]=(weighted[i][p]/normalizer[i])/(1.0f+exp(-gate));
        }
    }
}

kernel void lwie_prefill_attention_pair(
    device const float *query_gate [[buffer(0)]],
    device const float *keys [[buffer(1)]], device const float *values [[buffer(2)]],
    device float *output [[buffer(3)]], constant uint &first [[buffer(4)]],
    uint tile [[threadgroup_position_in_grid]], uint slice [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    prefill_attention_pair(query_gate,keys,values,output,first,tile,slice,lane);
}

kernel void lwie_prefill_attention_pair_half(
    device const float *query_gate [[buffer(0)]],
    device const half *keys [[buffer(1)]], device const half *values [[buffer(2)]],
    device float *output [[buffer(3)]], constant uint &first [[buffer(4)]],
    uint tile [[threadgroup_position_in_grid]], uint slice [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    prefill_attention_pair(query_gate,keys,values,output,first,tile,slice,lane);
}

kernel void lwie_prefill_tile_interleaved(device const uchar *weights [[buffer(0)]],device const float *x [[buffer(1)]],
 device float *y [[buffer(2)]],constant LwiePrefillTileParams &p [[buffer(3)]],
 uint group [[threadgroup_position_in_grid]],uint groupCount [[threadgroups_per_grid]],uint t [[thread_index_in_threadgroup]],uint g [[simdgroup_index_in_threadgroup]]) {
 constexpr uint M=64,N=32,S=M,RW=M/16,CW=N/16;
 const device half *scales=(device const half *)(weights+32*p.rows*p.blocks);
 const uint rowCount=groupCount/p.positionTiles;
 constexpr uint stripe=4;
 const uint rowBase=group/(stripe*p.positionTiles)*stripe;
 const uint rowsHere=min(stripe,rowCount-rowBase);
 const uint sub=group-rowBase*p.positionTiles;
 const uint2 tile=uint2(rowBase+sub%rowsHere,sub/rowsHere);
 threadgroup float wTile[32*S],xTile[32*N];
 const uint row0=tile.x*M, pos0=tile.y*N, r=(g&1)*(M/2), n=(g>>1)*(N/2);
 simdgroup_float8x8 accum[CW][RW];
 #pragma unroll
 for(uint i=0;i<CW;i++){
  #pragma unroll
  for(uint j=0;j<RW;j++)accum[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
 }
 for(uint b=0;b<p.blocks;b++){
   const uint wr=(t/2)%8,qx=(t%2)*4, wk=(t/16)*4;
   const uint row=row0+wr*8;
   const uint pos=b*p.rows+row;
   const float4 scale=float4(*(device const half4 *)(scales+pos+qx));
   auto src=(device const packed_char4 *)(weights+32*pos+wk*8+qx);
   const float4 qword0=float4(char4(src[0]))*scale;
   const float4 qword1=float4(char4(src[2]))*scale;
   const float4 qword2=float4(char4(src[4]))*scale;
   const float4 qword3=float4(char4(src[6]))*scale;
   const uint xr=t/4,xk=(t%4)*8;
   const uint xoff=(pos0+xr)*p.inputStride+b*32+xk;
   const float4 x0=*(device const float4 *)(x+xoff);
   const float4 x1=*(device const float4 *)(x+xoff+4);
   if(b!=0) threadgroup_barrier(mem_flags::mem_threadgroup);
   const uint dst=((wk/8)*(M/8)+wr)*64+(wk%8)*8+qx;
   *(threadgroup float4 *)(wTile+dst)=qword0;
   *(threadgroup float4 *)(wTile+dst+8)=qword1;
   *(threadgroup float4 *)(wTile+dst+16)=qword2;
   *(threadgroup float4 *)(wTile+dst+24)=qword3;
   const uint xdst=((xk/8)*(N/8)+xr/8)*64+(xr%8)*8;
   *(threadgroup float4 *)(xTile+xdst)=x0;
   *(threadgroup float4 *)(xTile+xdst+4)=x1;
   threadgroup_barrier(mem_flags::mem_threadgroup);
   for(uint k=0;k<32;k+=8){
      simdgroup_float8x8 a[CW],w[RW];
      simdgroup_barrier(mem_flags::mem_none);
      #pragma unroll
      for(uint i=0;i<CW;i++)simdgroup_load(a[i],xTile+((k/8)*(N/8)+n/8+i)*64,8);
      simdgroup_barrier(mem_flags::mem_none);
      #pragma unroll
      for(uint j=0;j<RW;j++)simdgroup_load(w[j],wTile+((k/8)*(M/8)+r/8+j)*64,8);
      simdgroup_barrier(mem_flags::mem_none);
      #pragma unroll
      for(uint i=0;i<CW;i++){
        #pragma unroll
        for(uint j=0;j<RW;j++)simdgroup_multiply_accumulate(accum[i][j],a[i],w[j],accum[i][j]);
      }
   }
 }
 device float *out=y+(pos0+n)*p.outputStride+row0+r;
 #pragma unroll
 for(uint i=0;i<CW;i++){
  #pragma unroll
  for(uint j=0;j<RW;j++)simdgroup_store(accum[i][j],out+8*i*p.outputStride+8*j,p.outputStride);
 }
}

// Save only real positions from the temporary projections. Padding may
// occupy the projection plane but must never touch a persistent cache slot.
kernel void lwie_prefill_cache_live(
    device const float4 *keys [[buffer(0)]],device const float4 *values [[buffer(1)]],
    device float4 *key_cache [[buffer(2)]],device float4 *value_cache [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    key_cache[i]=keys[i];
    value_cache[i]=values[i];
}

// Speculative recurrence keeps the dense base read-only until agreement.
// Each factor row is 4,096 deltas, 2,048 normalized keys and 32 decay gates.
// The convolution ring uses archived raw projection rows independently.

kernel void lwie_spec_conv_verify(device float *qkv [[buffer(0)]],device const float *history [[buffer(1)]],
 device const float4 *weights [[buffer(2)]],device float *archive [[buffer(3)]],constant uint2 &p [[buffer(4)]],
 uint channel [[thread_position_in_grid]]) {
 constexpr uint channels=8192;
 const uint s0=p.y, s1=(s0+1)%3, s2=(s0+2)%3;
 float a=history[s0*channels+channel], b=history[s1*channels+channel], c=history[s2*channels+channel];
 const float4 filter=weights[channel];
 for (uint i=0;i<p.x;++i) {
    const uint index=i*channels+channel;
    const float raw=qkv[index], sum=dot(float4(a,b,c,raw),filter);
    qkv[index]=sum/(1.f+exp(-sum));
    archive[index] = raw;
    a=b;b=c;c=raw;
 }
}

kernel void lwie_spec_ring_commit(device const float *archive [[buffer(0)]],device float *history [[buffer(1)]],
 constant uint2 &p [[buffer(2)]],uint channel [[thread_position_in_grid]]) {
 constexpr uint channels=8192;
 for (uint i=p.x-min(p.x,3u);i<p.x;++i) {
   history[((p.y+i)%3)*channels+channel]=archive[i*channels+channel];
 }
}

kernel void lwie_spec_delta_commit(device const float *log [[buffer(0)]],device float *state [[buffer(1)]],
 constant uint &keep [[buffer(2)]],uint group [[threadgroup_position_in_grid]],
 uint slice [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
 if(keep==0) return;
 const uint row=group*4+slice, head=row/128, k_base=4096+(head%16)*128, s_base=row*128;
 float s[4];
 for(uint part=0;part<4;++part) s[part]=state[s_base+lane+part*32];
 for(uint i=0;i<keep;++i) {
   device const float *entry=log+i*6176;
   const float delta=entry[row], gate=entry[6144+head];
   for(uint part=0;part<4;++part) {
     s[part]*=gate;
     s[part]=fma(entry[k_base+lane+part*32],delta,s[part]);
   }
 }
 for(uint part=0;part<4;++part) state[s_base+lane+part*32]=s[part];
}

kernel void lwie_spec_delta_verify(device const float *qkv [[buffer(0)]],device const float2 *gates [[buffer(1)]],
 device float *state [[buffer(2)]],device float *out [[buffer(3)]],device float *log [[buffer(4)]],device const float *prior [[buffer(5)]],constant uint2 &width_keep [[buffer(6)]],
 uint group [[threadgroup_position_in_grid]],uint slice [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
 const uint row=group*4+slice, head=row/128, q_base=(head%16)*128, k_base=q_base+2048, s_base=row*128;
 float s[4];
 for(uint part=0;part<4;++part) s[part]=state[s_base+lane+part*32];

 for(uint i=0;i<width_keep.y;++i) {
   device const float *entry=prior+i*6176;
   const float delta=entry[row], gate=entry[6144+head];
   for(uint part=0;part<4;++part) {
     s[part]*=gate;
     s[part]=fma(entry[4096+q_base+lane+part*32],delta,s[part]);
   }
 }
 if(width_keep.y>0) {
   for(uint part=0;part<4;++part) state[s_base+lane+part*32]=s[part];
 }
 for(uint i=0;i<width_keep.x;++i) {
   device const float *qkv_i=qkv+i*8192;
   const float2 gate=gates[i*32+head];
   float k[4], prediction=0.f;
   for(uint part=0;part<4;++part) {
     const uint col=lane+part*32;
     s[part]*=gate.x; k[part]=qkv_i[k_base+col];
     prediction=fma(s[part],k[part],prediction);
   }
   const float delta=(qkv_i[4096+row]-simd_sum(prediction))*gate.y;
   device float *entry=log+i*6176;
   if(lane==0) {
     entry[row]=delta;
     if(row%128==0) entry[6144+head]=gate.x;
   }
   if(head<16&&row%128==0) {
     for(uint part=0;part<4;++part) entry[4096+q_base+lane+part*32]=k[part];
   }
   float projected=0.f;
   for(uint part=0;part<4;++part) {
     s[part]=fma(k[part],delta,s[part]);
     projected=fma(s[part],qkv_i[q_base+lane+part*32],projected);
   }
   const float result=simd_sum(projected)*rsqrt(128.f);
   if(lane==0) out[i*4096+row]=result;
 }
}

// One 34-byte Q8_0 block per SIMD group. The first lane supplies the
// block scale. The table index and row offset were checked on the host.
inline float lwie_prefill_embedding_at(device const uchar *table, uint id, uint block, uint lane){
    const uint offset=(id*128+block)*34;
    float scale=0.0f;
    if(lane==0) scale=float(as_type<half>(*(device const ushort *)(table+offset)));
    scale=simd_broadcast(scale,0);
    return float(as_type<char>(table[offset+2+lane]))*scale;
}

kernel void lwie_prefill_embed(device const uchar *table [[buffer(0)]],device float *hidden [[buffer(1)]],
    constant uint *ids [[buffer(2)]],uint group [[threadgroup_position_in_grid]],
    uint slice [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    const uint block=group*4+slice;
    hidden[block*32+lane]=lwie_prefill_embedding_at(table,ids[group/32],block%128,lane);
}
// Keep the first residual and use the exact lwie_prefill_rms reduction
// order for the normalized input of the first layer.
kernel void lwie_prefill_embed_norm(device const uchar *table [[buffer(0)]],device float *hidden [[buffer(1)]],
    device const float *weights [[buffer(2)]],device float *norm [[buffer(3)]],constant uint *ids [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
    uint slice [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    const uint id=ids[row];
    float sum=0.0f, values[16];
    for(uint i=0;i<16;++i){
        const float v=lwie_prefill_embedding_at(table,id,i*8+slice,lane);
        hidden[row*4096+tid+i*256]=v;
        values[i]=v;
        sum=fma(v,v,sum);
    }
    threadgroup float partial[8],scale;
    const float subtotal=simd_sum(sum);
    if(lane==0)partial[slice]=subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(slice==0){
        const float total=simd_sum(lane<8?partial[lane]:0.0f);
        if(lane==0)scale=rsqrt(total*(1.0f/4096.0f)+1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=0;i<16;++i){
        const uint col=tid+i*256;
        norm[row*4096+col]=(values[i]*scale)*weights[col];
    }
}
