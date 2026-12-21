#include <metal_stdlib>
using namespace metal;
struct LwieBatchParams { uint rows; uint blocks; uint input_stride; uint output_stride; };
template<uint N> inline void shared_mv(device const uchar *w, device const float *x, device float *y,
 constant LwieBatchParams &p, uint tg, uint sg, uint lane) {
 uint row=tg*4+sg;
 if(row>=p.rows)return;
 uint chunk=(lane&3)*8;
 float totals[N]={0};
 for(uint b=lane>>2;b<p.blocks;b+=8){
  uint offset=(row*p.blocks+b)*34;
  device const uchar *wb=w+offset;
  float scale=float(as_type<half>(ushort(ushort(wb[0])|(ushort(wb[1])<<8))));
  float dots[N]={0};
  #pragma unroll
  for(uint i=0;i<8;i++){
   float wv=float(as_type<char>(wb[2+chunk+i]));
   #pragma unroll
   for(uint n=0;n<N;n++) dots[n]=fma(wv,x[n*p.input_stride+b*32+chunk+i],dots[n]);
  }
  #pragma unroll
  for(uint n=0;n<N;n++)totals[n]=fma(dots[n],scale,totals[n]);
 }
 #pragma unroll
 for(uint n=0;n<N;n++){
  float t=simd_sum(totals[n]);
  if(lane==0)y[n*p.output_stride+row]=t;
 }
}
kernel void lwie_q8_two(device const uchar *w [[buffer(0)]],device const float *x [[buffer(1)]],
 device float *y [[buffer(2)]],constant LwieBatchParams &p [[buffer(3)]],
 uint tg [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
 shared_mv<2>(w,x,y,p,tg,sg,lane);
}
kernel void lwie_q8_four(device const uchar *w [[buffer(0)]],device const float *x [[buffer(1)]],
 device float *y [[buffer(2)]],constant LwieBatchParams &p [[buffer(3)]],
 uint tg [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
 shared_mv<4>(w,x,y,p,tg,sg,lane);
}

template<uint N> inline void batch(device const uchar *gate, device const uchar *up,
 device const float *x, device float *y, constant LwieBatchParams &p, uint tg, uint sg, uint lane) {
 uint row=tg*4+sg;
 if(row>=p.rows)return;
 uint chunk=(lane&3)*8;
 float g[N]={0},u[N]={0};
 for(uint b=lane>>2;b<p.blocks;b+=8){
#ifdef LWIE_SPLIT_FFN
  const ulong index=ulong(row)*p.blocks+b, scale_base=ulong(p.rows)*p.blocks*32;
  device const uchar *gv_bytes=gate+index*32,*uv_bytes=up+index*32;
  const float gs=float(((device const half *)(gate+scale_base))[index]);
  const float us=float(((device const half *)(up+scale_base))[index]);
#else
  uint offset=(row*p.blocks+b)*34;
  device const uchar *gb=gate+offset,*ub=up+offset;
  device const uchar *gv_bytes=gb+2,*uv_bytes=ub+2;
  float gs=float(as_type<half>(ushort(ushort(gb[0])|(ushort(gb[1])<<8))));
  float us=float(as_type<half>(ushort(ushort(ub[0])|(ushort(ub[1])<<8))));
#endif
  float dg[N]={0},du[N]={0};
  #pragma unroll
  for(uint i=0;i<8;i++){
   float gv=float(as_type<char>(gv_bytes[chunk+i])),uv=float(as_type<char>(uv_bytes[chunk+i]));
   #pragma unroll
   for(uint n=0;n<N;n++){
    float v=x[n*p.input_stride+b*32+chunk+i];
    dg[n]=fma(gv,v,dg[n]);du[n]=fma(uv,v,du[n]);
   }
  }
  #pragma unroll
  for(uint n=0;n<N;n++){g[n]=fma(dg[n],gs,g[n]);u[n]=fma(du[n],us,u[n]);}
 }
 #pragma unroll
 for(uint n=0;n<N;n++){
  float a=simd_sum(g[n]),b=simd_sum(u[n]);
  if(lane==0){float t=exp(-abs(a));y[n*p.output_stride+row]=((a>=0?a:a*t)/(1+t))*b;}
 }
}
kernel void lwie_ffn_two(device const uchar *g [[buffer(0)]],device const uchar *u [[buffer(1)]],
 device const float *x [[buffer(2)]],device float *y [[buffer(3)]],constant LwieBatchParams &p [[buffer(4)]],
 uint tg [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
 batch<2>(g,u,x,y,p,tg,sg,lane);
}
kernel void lwie_ffn_four(device const uchar *g [[buffer(0)]],device const uchar *u [[buffer(1)]],
 device const float *x [[buffer(2)]],device float *y [[buffer(3)]],constant LwieBatchParams &p [[buffer(4)]],
 uint tg [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
 batch<4>(g,u,x,y,p,tg,sg,lane);
}

// Preserve post-position recurrent state in GPU-visible scratch. All three
// raw history slots are kept because a four-position batch can wrap the ring.
kernel void lwie_batch_state_copy(
    device const uint4 *state_in [[buffer(0)]], device const uint4 *history_in [[buffer(1)]],
    device uint4 *state_out [[buffer(2)]], device uint4 *history_out [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    constexpr uint state_vectors = (32 * 128 * 128) / 4;
    constexpr uint history_vectors = (3 * 8192) / 4;
    if (i < state_vectors) state_out[i] = state_in[i];
    else if (i - state_vectors < history_vectors) history_out[i - state_vectors] = history_in[i - state_vectors];
}

kernel void lwie_q8_eight(device const uchar *w [[buffer(0)]],device const float *x [[buffer(1)]],
 device float *y [[buffer(2)]],constant LwieBatchParams &p [[buffer(3)]],
 uint tg [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
 shared_mv<8>(w,x,y,p,tg,sg,lane);
}

kernel void lwie_ffn_eight(device const uchar *g [[buffer(0)]],device const uchar *u [[buffer(1)]],
 device const float *x [[buffer(2)]],device float *y [[buffer(3)]],constant LwieBatchParams &p [[buffer(4)]],
 uint tg [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
 batch<8>(g,u,x,y,p,tg,sg,lane);
}
