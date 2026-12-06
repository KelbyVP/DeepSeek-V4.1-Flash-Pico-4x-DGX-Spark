// RMSNorm (fp32 math, bf16 out, optionally fused with act_quant of the output) and the router's
// selection step (sqrt(softplus), bias for selection only, top-k, normalise, scale), as model.py.
#include <cstdio>
#include <cstdlib>
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"

namespace dsk {

namespace {

// One CTA per row (K/8 threads, at most 1024).
__global__ void __launch_bounds__(1024) k_rmsnorm(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                                  int D, float eps, __nv_bfloat16* __restrict__ y, uint8_t* __restrict__ q,
                                                  uint8_t* __restrict__ s) {
  __shared__ float red[264];
  const size_t row = blockIdx.x;
  pdl_launch_dependents();
  pdl_wait();
  rmsnorm_rows(x + row * D, D, w, 1, D, eps, red, y + row * D, D, q ? q + row * D : nullptr, D,
               s ? s + row * (D / 32) : nullptr, nullptr, nullptr);
}

// One warp per row.
__global__ void k_router_topk(const float* __restrict__ logits, const float* __restrict__ bias, int E, int M,
                              int* __restrict__ idx, float* __restrict__ wts, float route_scale) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  pdl_launch_dependents();
  pdl_wait();
  if (warp >= M) return;
  int id;
  float wv;
  router_row(logits + (size_t)warp * E, bias, E, route_scale, id, wv);
  if (lane < kTopK) idx[warp * kTopK + lane] = id, wts[warp * kTopK + lane] = wv;
}

// Returns bitmask: bit 0 = in DSML tool call (when dsml_guard), bit 1 = in <think> (when check_think).
__device__ __forceinline__ int oea_row_flags(int r, int M, const int* sess, const int* rows, const int32_t* tok,
                                             const int32_t* pos, const int32_t* slot, const int32_t* state,
                                             int max_units, bool dsml_guard, bool check_think) {
  if (!state || !tok || !pos || !slot || max_units <= 0 || (!dsml_guard && !check_think)) return 0;
  const int live_end = rows ? min(max(*rows, 1), M) : M;
  if (r >= live_end) return 0;
  const int my_sess = sess ? sess[r] : 0;
  int r0 = r;
  if (sess) {
    while (r0 > 0 && sess[r0 - 1] == my_sess) --r0;
  } else {
    r0 = 0;
  }
  const int u = min(max(slot[r0], 0), max_units - 1);
  int flags = 0;
  if (dsml_guard) {
    const int dp = state[u];
    bool ds = (dp >= 0 && dp == pos[r0] && state[max_units + u] == tok[r0]);
    if (!ds) {
      for (int j = r0; j <= r; ++j)
        if (tok[j] == 128825) { ds = true; break; }
    }
    if (ds) flags |= 1;
  }
  if (check_think) {
    const int tp = state[2 * max_units + u];
    bool th = (tp >= 0 && tp == pos[r0] && state[3 * max_units + u] == tok[r0]);
    for (int j = r0; j <= r; ++j) {
      const int tj = tok[j];
      if (tj == 128821) th = true;
      else if (tj == 128822 || tj == 1) th = false;
    }
    if (th) flags |= 2;
  }
  return flags;
}

// wide64: batch-aware re-routing (night T3, common.cuh router_row_oea) for a whole step's rows in one CTA: the
// batch's core (every row's top k0), then each row's picks preferring the core among its top kp.
__global__ void __launch_bounds__(1024) k_router_topk_oea(const float* __restrict__ logits, const float* __restrict__ bias,
                                                          int E, int M, int* __restrict__ idx, float* __restrict__ wts,
                                                          float route_scale, int k0, int kp, int think_k0, int think_kp,
                                                          const int* sess, const int* rows, float prune_tau, int prune_min_k,
                                                          int core_only, const int32_t* tok, const int32_t* pos,
                                                          const int32_t* slot, const int32_t* state, int max_units,
                                                          bool dsml_guard, bool think_guard) {
  __shared__ uint32_t cmask[16];
  const int tid = threadIdx.x, lane = tid & 31;
  pdl_launch_dependents();
  pdl_wait();
  if (tid < 16) cmask[tid] = 0;
  const bool multi = !sess || sess[min(max(*rows, 1), M) - 1] != sess[0];
  const bool check_think = think_guard || think_k0 > 0;
  __syncthreads();
  for (int r = tid >> 5; r < M; r += blockDim.x >> 5) {
    int id;
    float w;
    router_row(logits + (size_t)r * E, bias, E, route_scale, id, w);
    int rk0 = k0;
    if (think_k0 > 0) {
      const int fl = oea_row_flags(r, M, sess, rows, tok, pos, slot, state, max_units, false, true);
      if (fl & 2) rk0 = think_k0;
    }
    if (lane < rk0) atomicOr(&cmask[id >> 5], 1u << (id & 31));
  }
  __syncthreads();
  for (int r = tid >> 5; r < M; r += blockDim.x >> 5) {
    const int fl = oea_row_flags(r, M, sess, rows, tok, pos, slot, state, max_units, dsml_guard, check_think);
    const bool dsml_ex = (fl & 1) != 0;
    const bool in_think = (fl & 2) != 0;
    const bool row_ex = dsml_ex || (in_think && think_guard);
    int id;
    float w;
    if (multi && !row_ex) {
      const int use_k0 = (in_think && think_k0 > 0) ? think_k0 : k0;
      const int use_kp = (in_think && think_k0 > 0) ? think_kp : kp;
      router_row_oea(logits + (size_t)r * E, bias, E, route_scale, cmask, use_k0, use_kp, id, w);
    } else {
      router_row(logits + (size_t)r * E, bias, E, route_scale, id, w);  // exact: one session's or <think>/DSML rows
    }
    const bool do_prune = !row_ex && ((prune_tau > 0.f && prune_min_k < kTopK) || (core_only > 0 && multi));
    if (do_prune) {
      float allw[kTopK];
      int allid[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        allw[k] = __shfl_sync(0xffffffffu, w, k);
        allid[k] = __shfl_sync(0xffffffffu, id, k);
      }
      if (lane < kTopK) {
        float tot = 0.f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) tot += allw[k];
        const float thresh = prune_tau * tot;
        float ksum = 0.f;
        bool keep_me = false;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
          int rkj = 0;
#pragma unroll
          for (int j = 0; j < kTopK; ++j)
            if (allw[j] > allw[k] || (allw[j] == allw[k] && j < k)) ++rkj;
          const int ek = allid[k];
          const bool in_core = (ek >= 0 && ek < E) && ((cmask[ek >> 5] >> (ek & 31)) & 1u);
          bool kp_k = true;
          if (core_only >= 2 && multi) {
            kp_k = in_core && ((rkj < prune_min_k) || (allw[k] >= thresh));
          } else if (core_only == 1 && multi) {
            kp_k = (rkj < prune_min_k) || (in_core && allw[k] >= thresh);
          } else {
            kp_k = (rkj < prune_min_k) || (allw[k] >= thresh);
          }
          if (kp_k) ksum += allw[k];
          if (k == lane) keep_me = kp_k;
        }
        if (keep_me) {
          idx[r * kTopK + lane] = id;
          wts[r * kTopK + lane] = ksum > 0.f ? w * (tot / ksum) : w;
        } else {
          idx[r * kTopK + lane] = -1;
          wts[r * kTopK + lane] = 0.f;
        }
      }
    } else {
      if (lane < kTopK) idx[r * kTopK + lane] = id, wts[r * kTopK + lane] = w;
    }
  }
}

// Multi-CTA OEA router for wide steps (M > 32): 1 warp per row across all SMs, bit-identical to k_router_topk_oea.
__device__ uint32_t g_oea_cmask[16];

__global__ void k_oea_zero() {
  if (threadIdx.x < 16) g_oea_cmask[threadIdx.x] = 0u;
}

__global__ void __launch_bounds__(128) k_oea_pass1(const float* __restrict__ logits, const float* __restrict__ bias,
                                                   int E, int M, float route_scale, int k0, int think_k0,
                                                   const int* sess, const int* rows, const int32_t* tok,
                                                   const int32_t* pos, const int32_t* slot, const int32_t* state,
                                                   int max_units) {
  const bool multi = !sess || sess[min(max(*rows, 1), M) - 1] != sess[0];
  if (!multi) return;
  const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (r >= M) return;
  int id;
  float w;
  router_row(logits + (size_t)r * E, bias, E, route_scale, id, w);
  int rk0 = k0;
  if (think_k0 > 0) {
    const int fl = oea_row_flags(r, M, sess, rows, tok, pos, slot, state, max_units, false, true);
    if (fl & 2) rk0 = think_k0;
  }
  if (lane < rk0) atomicOr(&g_oea_cmask[id >> 5], 1u << (id & 31));
}

__global__ void __launch_bounds__(128) k_oea_pass2(const float* __restrict__ logits, const float* __restrict__ bias,
                                                   int E, int M, int* __restrict__ idx, float* __restrict__ wts,
                                                   float route_scale, int k0, int kp, int think_k0, int think_kp,
                                                   const int* sess, const int* rows, float prune_tau, int prune_min_k,
                                                   int core_only, const int32_t* tok, const int32_t* pos,
                                                   const int32_t* slot, const int32_t* state, int max_units,
                                                   bool dsml_guard, bool think_guard) {
  __shared__ uint32_t cmask[16];
  const int tid = threadIdx.x, lane = tid & 31;
  if (tid < 16) cmask[tid] = g_oea_cmask[tid];
  __syncthreads();
  pdl_launch_dependents();
  const int r = (blockIdx.x * blockDim.x + tid) >> 5;
  if (r >= M) return;
  const bool multi = !sess || sess[min(max(*rows, 1), M) - 1] != sess[0];
  const int fl = oea_row_flags(r, M, sess, rows, tok, pos, slot, state, max_units, dsml_guard, think_guard || think_k0 > 0);
  const bool dsml_ex = (fl & 1) != 0;
  const bool in_think = (fl & 2) != 0;
  const bool row_ex = dsml_ex || (in_think && think_guard);
  int id;
  float w;
  if (multi && !row_ex) {
    const int use_k0 = (in_think && think_k0 > 0) ? think_k0 : k0;
    const int use_kp = (in_think && think_k0 > 0) ? think_kp : kp;
    router_row_oea(logits + (size_t)r * E, bias, E, route_scale, cmask, use_k0, use_kp, id, w);
  } else {
    router_row(logits + (size_t)r * E, bias, E, route_scale, id, w);
  }
  const bool do_prune = !row_ex && ((prune_tau > 0.f && prune_min_k < kTopK) || (core_only > 0 && multi));
  if (do_prune) {
    float allw[kTopK];
    int allid[kTopK];
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      allw[k] = __shfl_sync(0xffffffffu, w, k);
      allid[k] = __shfl_sync(0xffffffffu, id, k);
    }
    if (lane < kTopK) {
      float tot = 0.f;
#pragma unroll
      for (int k = 0; k < kTopK; ++k) tot += allw[k];
      const float thresh = prune_tau * tot;
      float ksum = 0.f;
      bool keep_me = false;
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        int rkj = 0;
#pragma unroll
        for (int j = 0; j < kTopK; ++j)
          if (allw[j] > allw[k] || (allw[j] == allw[k] && j < k)) ++rkj;
        const int ek = allid[k];
        const bool in_core = (ek >= 0 && ek < E) && ((cmask[ek >> 5] >> (ek & 31)) & 1u);
        bool kp_k = true;
        if (core_only >= 2 && multi) {
          kp_k = in_core && ((rkj < prune_min_k) || (allw[k] >= thresh));
        } else if (core_only == 1 && multi) {
          kp_k = (rkj < prune_min_k) || (in_core && allw[k] >= thresh);
        } else {
          kp_k = (rkj < prune_min_k) || (allw[k] >= thresh);
        }
        if (kp_k) ksum += allw[k];
        if (k == lane) keep_me = kp_k;
      }
      if (keep_me) {
        idx[r * kTopK + lane] = id;
        wts[r * kTopK + lane] = ksum > 0.f ? w * (tot / ksum) : w;
      } else {
        idx[r * kTopK + lane] = -1;
        wts[r * kTopK + lane] = 0.f;
      }
    }
  } else {
    if (lane < kTopK) idx[r * kTopK + lane] = id, wts[r * kTopK + lane] = w;
  }
}

}  // namespace

void router_topk_oea(const float* logits, const float* bias, int M, int E, int* idx, float* wts, float route_scale, int k0,
                     int kp, cudaStream_t st, const int* sess, const int* rows, const int32_t* tok, const int32_t* pos,
                     const int32_t* slot, const int32_t* state, int max_units) {
  if (E > 512 || k0 < 1 || k0 >= kTopK || kp < kTopK || kp > 24) die("router_topk_oea: E=%d k0=%d kp=%d", E, k0, kp);
  struct Wp {
    float tau;
    int min_k;
    int core_only;
  };
  static const Wp wp = [] {
    float t = 0.f;
    int mk = kTopK, co = 0;
    if (const char* e = std::getenv("DSGB10_MOE_PRUNE_WIDE")) {
      std::sscanf(e, "%f,%d,%d", &t, &mk, &co);
      if (mk < 1) mk = 1;
      if (mk > kTopK) mk = kTopK;
    }
    return Wp{t, mk, co};
  }();
  static const bool dsml_exact = [] {
    const char* e = std::getenv("DSGB10_DSML_EXACT");
    return !e || std::atoi(e) != 0;
  }();
  static const bool think_exact = [] {
    const char* e = std::getenv("DSGB10_THINK_EXACT");
    int v = e ? std::atoi(e) : 1;
    return (v & 4) != 0;
  }();
  static const int think_wide_maxr = [] {
    const char* e = std::getenv("DSGB10_THINK_EXACT_WIDE_MAXR");
    return e ? std::atoi(e) : 128;
  }();
  struct ThinkOea {
    int k0;
    int kp;
  };
  static const ThinkOea toea = [] {
    ThinkOea t{0, 0};
    if (const char* e = std::getenv("DSGB10_THINK_OEA")) {
      int a = 0, b = 0;
      if (std::sscanf(e, "%d,%d", &a, &b) == 2 && a >= 1 && a < kTopK && b >= kTopK && b <= 24) {
        t = {a, b};
        std::fprintf(stderr, "router: DSGB10_THINK_OEA=%d,%d (per-row gentle OEA inside <think>; DSML stays 6/6 exact)\n", a, b);
      } else {
        die("DSGB10_THINK_OEA=%s: expected K0,KP with 1 <= K0 < 6, 6 <= KP <= 24", e);
      }
    }
    return t;
  }();
  const bool use_think = think_exact && (think_wide_maxr == 0 || M <= think_wide_maxr);
  const int tk0 = use_think ? 0 : toea.k0;
  const int tkp = use_think ? 0 : toea.kp;
  const int32_t* st_ptr = (dsml_exact || use_think || tk0 > 0) ? state : nullptr;
  if (M > 32) {
    const dim3 grid((M + 3) / 4);
    k_oea_zero<<<1, 32, 0, st>>>();
    k_oea_pass1<<<grid, 128, 0, st>>>(logits, bias, E, M, route_scale, k0, tk0, sess, rows, tok, pos, slot, st_ptr, max_units);
    launch_pdl(k_oea_pass2, grid, dim3(128), 0, st, true, logits, bias, E, M, idx, wts, route_scale, k0, kp, tk0, tkp,
               sess, rows, wp.tau, wp.min_k, wp.core_only, tok, pos, slot, st_ptr, max_units, dsml_exact, use_think);
    CUDA_CHECK(cudaGetLastError());
  } else {
    launch_pdl(k_router_topk_oea, dim3(1), dim3(1024), 0, st, true, logits, bias, E, M, idx, wts, route_scale, k0, kp, tk0, tkp,
               sess, rows, wp.tau, wp.min_k, wp.core_only, tok, pos, slot, st_ptr, max_units, dsml_exact, use_think);
  }
}

// Wave 8A: 1-read 320-thread RMSNorm for D=5120 (caches 2x uint4 = 16 bf16/thread in registers, halving x DRAM reads).
__global__ void __launch_bounds__(320) k_rmsnorm_5120(const __nv_bfloat16* __restrict__ x,
                                                      const __nv_bfloat16* __restrict__ w, float eps,
                                                      __nv_bfloat16* __restrict__ yb, uint8_t* __restrict__ q,
                                                      uint8_t* __restrict__ qs) {
  __shared__ float ws[10];
  const size_t row = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  pdl_launch_dependents();
  pdl_wait();
  const __nv_bfloat16* xr = x + row * 5120;
  const uint4 v0 = *reinterpret_cast<const uint4*>(xr + 8 * tid);
  const uint4 v1 = *reinterpret_cast<const uint4*>(xr + 8 * (tid + 320));
  float ss = 0.f;
  auto acc8 = [&](const uint4& v) {
    const uint32_t* vv = &v.x;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a = bf16_lo(vv[j]), b = bf16_hi(vv[j]);
      ss = fmaf(a, a, ss);
      ss = fmaf(b, b, ss);
    }
  };
  acc8(v0);
  acc8(v1);
  ss = warp_sum(ss);
  if (lane == 0) ws[warp] = ss;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < 10; ++i) tot += ws[i];
    ws[0] = rsqrtf(tot * (1.0f / 5120.f) + eps);
  }
  __syncthreads();
  const float r = ws[0];
  auto emit8 = [&](const uint4& v, int c) {
    const uint4 wv = *reinterpret_cast<const uint4*>(w + 8 * c);
    const uint32_t* vv = &v.x;
    const uint32_t* wp = &wv.x;
    float y[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      y[2 * j] = __bfloat162float(__float2bfloat16_rn(bf16_lo(wp[j]) * (bf16_lo(vv[j]) * r)));
      y[2 * j + 1] = __bfloat162float(__float2bfloat16_rn(bf16_hi(wp[j]) * (bf16_hi(vv[j]) * r)));
    }
    if (yb) {
      uint4 o;
      o.x = pack_bf16x2(y[0], y[1]);
      o.y = pack_bf16x2(y[2], y[3]);
      o.z = pack_bf16x2(y[4], y[5]);
      o.w = pack_bf16x2(y[6], y[7]);
      *reinterpret_cast<uint4*>(yb + row * 5120 + 8 * c) = o;
    }
    if (q) {
      float amax = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(y[j]));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      const uint32_t e = act_scale_byte(amax);
      const float inv = __uint_as_float((254u - e) << 23);
      const uint2 qv = make_uint2(e4m3x4_hw(y[0], y[1], y[2], y[3], inv), e4m3x4_hw(y[4], y[5], y[6], y[7], inv));
      *reinterpret_cast<uint2*>(q + row * 5120 + 8 * c) = qv;
      if ((tid & 3) == 0 && qs) qs[row * 160 + (c >> 2)] = (uint8_t)e;
    }
  };
  emit8(v0, tid);
  emit8(v1, tid + 320);
}

// Wave 10B: 1-read 160-thread RMSNorm for D=1280 (caches 1x uint4 = 8 bf16/thread in registers), with optional
// fused BF16, FP8 (q8/s8), and lane-matched MXFP4 (q4/s4) outputs — bit-identical to rmsnorm + quant_mxf4_perm_p.
__global__ void __launch_bounds__(160) k_rmsnorm_1280(const __nv_bfloat16* __restrict__ x,
                                                      const __nv_bfloat16* __restrict__ w, float eps,
                                                      __nv_bfloat16* __restrict__ yb, uint8_t* __restrict__ q8,
                                                      uint8_t* __restrict__ s8, uint8_t* __restrict__ q4,
                                                      uint8_t* __restrict__ s4) {
  __shared__ float ws[5];
  const size_t row = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  pdl_launch_dependents();
  pdl_wait();
  const uint4 v = *reinterpret_cast<const uint4*>(x + row * 1280 + 8 * tid);
  const uint32_t* vv = &v.x;
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float a = bf16_lo(vv[j]), b = bf16_hi(vv[j]);
    ss = fmaf(a, a, ss);
    ss = fmaf(b, b, ss);
  }
  ss = warp_sum(ss);
  if (lane == 0) ws[warp] = ss;
  __syncthreads();
  if (tid == 0) {
    float tot = ws[0] + ws[1] + ws[2] + ws[3] + ws[4];
    ws[0] = rsqrtf(tot * (1.0f / 1280.f) + eps);
  }
  __syncthreads();
  const float r = ws[0];
  const uint4 wv = *reinterpret_cast<const uint4*>(w + 8 * tid);
  const uint32_t* wp = &wv.x;
  float y[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    y[2 * j] = __bfloat162float(__float2bfloat16_rn(bf16_lo(wp[j]) * (bf16_lo(vv[j]) * r)));
    y[2 * j + 1] = __bfloat162float(__float2bfloat16_rn(bf16_hi(wp[j]) * (bf16_hi(vv[j]) * r)));
  }
  if (yb) {
    uint4 o;
    o.x = pack_bf16x2(y[0], y[1]);
    o.y = pack_bf16x2(y[2], y[3]);
    o.z = pack_bf16x2(y[4], y[5]);
    o.w = pack_bf16x2(y[6], y[7]);
    *reinterpret_cast<uint4*>(yb + row * 1280 + 8 * tid) = o;
  }
  if (q8 || q4) {
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(y[j]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const int blk = tid >> 2, t = tid & 3;
    if (q8) {
      const uint32_t e = act_scale_byte(amax);
      const float inv = __uint_as_float((254u - e) << 23);
      const uint2 qv = make_uint2(e4m3x4_hw(y[0], y[1], y[2], y[3], inv), e4m3x4_hw(y[4], y[5], y[6], y[7], inv));
      *reinterpret_cast<uint2*>(q8 + row * 1280 + 8 * tid) = qv;
      if (t == 0 && s8) s8[row * 40 + blk] = (uint8_t)e;
    }
    if (q4) {
      const uint32_t ex = act_scale_byte_fp4(amax);
      const float inv = __uint_as_float((254u - ex) << 23);
      const uint32_t w4 = e2m1x2_pack(y[0] * inv, y[1] * inv) | (e2m1x2_pack(y[2] * inv, y[3] * inv) << 8) |
                          (e2m1x2_pack(y[4] * inv, y[5] * inv) << 16) | (e2m1x2_pack(y[6] * inv, y[7] * inv) << 24);
      reinterpret_cast<uint32_t*>(q4 + row * 640 + blk * 16)[t] = w4;
      if (t == 0 && s4) s4[row * 40 + blk] = (uint8_t)ex;
    }
  }
}

void rmsnorm(const __nv_bfloat16* x, const __nv_bfloat16* w, int M, int D, float eps, __nv_bfloat16* y, uint8_t* q,
             uint8_t* s, cudaStream_t st, int threads) {
  if (D % 256 || D > 8192 || threads < 0 || threads % 32 || threads > 1024) die("rmsnorm: D=%d threads=%d", D, threads);
  if (D == 5120 && threads == 0) {
    launch_pdl(k_rmsnorm_5120, dim3(M), dim3(320), 0, st, true, x, w, eps, y, q, s);
    return;
  }
  if (D == 1280 && threads == 0) {
    launch_pdl(k_rmsnorm_1280, dim3(M), dim3(160), 0, st, true, x, w, eps, y, q, s, (uint8_t*)nullptr, (uint8_t*)nullptr);
    return;
  }
  launch_pdl(k_rmsnorm, dim3(M), dim3(threads ? threads : D / 8), 0, st, true, x, w, D, eps, y, q, s);
}

void rmsnorm_1280_mxf4(const __nv_bfloat16* x, const __nv_bfloat16* w, int M, float eps, uint8_t* q4, uint8_t* s4,
                       uint8_t* q8, uint8_t* s8, cudaStream_t st) {
  launch_pdl(k_rmsnorm_1280, dim3(M), dim3(160), 0, st, true, x, w, eps, (__nv_bfloat16*)nullptr, q8, s8, q4, s4);
}

void router_topk(const float* logits, const float* bias, int M, int E, int* idx, float* wts, float route_scale,
                 cudaStream_t st) {
  if (E > 512) die("router_topk: E=%d", E);
  launch_pdl(k_router_topk, dim3((M + 3) / 4), dim3(128), 0, st, true, logits, bias, E, M, idx, wts, route_scale);
}

}  // namespace dsk
