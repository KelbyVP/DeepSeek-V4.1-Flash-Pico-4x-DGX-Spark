// act_quant: bf16 -> e4m3 per 32 elements with a power-of-two (ue8m0) scale, as the reference.
// Wave 13: vectorized uint4 (8x bf16) load, 4 lanes per 32-block, hardware cvt.rn.satfinite.e4m3x2.f32, uint2 store.
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"

namespace dsk {

__global__ void k_act_quant(const __nv_bfloat16* __restrict__ x, int n8, uint8_t* __restrict__ q,
                            uint8_t* __restrict__ s) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n8) return;  // n is a multiple of 32 -> n8 is a multiple of 4 (full 4-lane sub-warps)
  const uint4 u = reinterpret_cast<const uint4*>(x)[i];
  const float v0 = bf16_lo(u.x), v1 = bf16_hi(u.x);
  const float v2 = bf16_lo(u.y), v3 = bf16_hi(u.y);
  const float v4 = bf16_lo(u.z), v5 = bf16_hi(u.z);
  const float v6 = bf16_lo(u.w), v7 = bf16_hi(u.w);
  float m = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                  fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  const uint32_t e = act_scale_byte(m);
  const float inv = __uint_as_float((254u - e) << 23);
  reinterpret_cast<uint2*>(q)[i] = make_uint2(e4m3x4_hw(v0, v1, v2, v3, inv), e4m3x4_hw(v4, v5, v6, v7, inv));
  if ((threadIdx.x & 3) == 0) s[i >> 2] = (uint8_t)e;
}

void act_quant(const __nv_bfloat16* x, int M, int K, uint8_t* q, uint8_t* s, cudaStream_t st) {
  const int n8 = (M * K) >> 3;
  k_act_quant<<<(n8 + 255) / 256, 256, 0, st>>>(x, n8, q, s);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace dsk
