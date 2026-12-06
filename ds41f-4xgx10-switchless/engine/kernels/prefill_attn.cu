// Sparse attention for prefill chunks (M5): attn::sparse_attn's math for thousands of rows.
//
// Each row is 16 heads (MMA M = 16) against its own 640 keys (2 window blocks of 64, fp8 + ue8m0/32,
// then kmax/64 blocks of selected entries, e2m1 + e4m3/16). With M = 16 the tensor cores starve on
// operand traffic if keys are widened to bf16 in shared memory (the decode kernel's 3 x 64 KB per block),
// so here a block's keys stay packed in shared memory (cp.async, two stages) and every warp widens just
// the operands it needs to f16 in registers (cvt e4m3x2 / e2m1x2 -> f16x2, times the scale in f16: exact
// for these formats; q and P are bf16 values, exact in f16 too). The 8 warps split a 64-key block twice:
//   QK  warp w = (kg = w>>1, dg = w&1): keys 16kg..+15 over dims 256dg..+255, q in registers (64 regs,
//       k-dims permuted so each lane reads 64 contiguous code bits per key); the two dim halves add their
//       partial scores through shared memory (a pair barrier, not the whole CTA).
//   PV  warp w: output dims 64w..+63 for all 64 keys, P (bf16-rounded) from shared memory.
// Online softmax as the reference (fp32 sums, P rounded to bf16, sink in the denominator) with a lazy
// running max: P is taken against the current reference max m and only when a block's max exceeds
// m + 8 does the CTA agree on a new max (one extra barrier), so most blocks need two CTA barriers.
// One CTA (99 KB of shared memory) per SM walks its rows; the next block's keys and the next row's q and
// topk are prefetched while the current block computes.
#include <algorithm>
#include <cmath>

#include "attn/attn_common.cuh"
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/pa_common.cuh"
#include "kernels/prefill_attn.h"

namespace dsk {
namespace {

using attn::kHead;
using attn::kHeads;
using attn::kRope;
using attn::kWindow;

constexpr int kThreads = 256;
constexpr int kBlk = 64;      // keys per block
constexpr int kMaxK = 512;    // compressed entries per row
constexpr float kLazy = 8.0f;  // P may reach e^8 before the reference max moves

constexpr int kCodeB = kBlk * 512;  // a block's packed keys, 512 B (fp8) or 256 B (fp4) per key row
constexpr int kSclB = kBlk * 32;    // scales, 16 B (fp8) or 32 B (fp4) per key
constexpr int kPS = kBlk + 8;       // P row stride (halves)
constexpr int kOffCode = 0;
constexpr int kOffScl = kOffCode + 2 * kCodeB;
constexpr int kOffValid = kOffScl + 2 * kSclB;
constexpr int kOffQ = kOffValid + 2 * kBlk;
constexpr int kOffTk = kOffQ + kHeads * kHead * 2;
constexpr int kOffSx = kOffTk + kMaxK * 4;
constexpr int kOffRed = kOffSx + 8 * 32 * 8 * 4;
constexpr int kOffP = kOffRed + 2 * 4 * kHeads * 4;
constexpr int kOffTab = kOffP + kHeads * kPS * 2;  // RoPE cos/sin of dims 448..511 at a row's pos, 2 slots
constexpr int kSmem = kOffTab + 2 * (kRope / 2) * 8;
static_assert(kSmem <= 101376, "shared memory");

// 16-byte chunk c of key row k: the low three chunk bits XORed with k and with bit 3 of c, so the QK reads
// (2 keys x 4 dim groups per phase) and the PV reads (4 keys x 2 chunks per phase) hit distinct banks.
__device__ __forceinline__ int swz(int k, int c) { return c ^ ((k ^ ((c >> 2) & 2)) & 7); }
// q staging: chunk c (of 64) of head h
__device__ __forceinline__ int qswz(int h, int c) { return c ^ (((c >> 3) ^ (h << 2)) & 7); }

struct PArgs {
  const uint16_t* q;
  const int* pos;
  int rows;
  const float2* table;
  attn::Window win;
  attn::Compressed ckv;
  const int* topk;
  int kmax, nb, win_lo;
  const float* sink;
  float scale;
  uint16_t* out;
  const int* seg_base;  // Wave 7B-1: optional [rows] linear key base per session (when set, key slot = seg_base[r] + kp)
  const int* seg_lo;    // Wave 10C: optional [rows] per-row window lower bound (packed CED replay)
};

// block b of row r into stage st: b < 2 the window (positions pos-127+64b+k from wlo on), else topk
// entries 64(b-2)+k.
// Invalid keys are zero-filled (their scores are masked; zero codes keep P*V finite).
__device__ __forceinline__ void issue_block(const PArgs& a, uint8_t* sm, int p, int b, int st, int sbase = 0,
                                            int cslot = 0, int wlo = 0) {
  const int tid = threadIdx.x;
  uint8_t* cod = sm + kOffCode + st * kCodeB;
  uint8_t* scl = sm + kOffScl + st * kSclB;
  uint8_t* val = sm + kOffValid + st * kBlk;
  if (b < 2) {
    const int c = tid & 31;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int k = (tid >> 5) + 8 * it, kp = p - (kWindow - 1) + kBlk * b + k;
      const bool ok = kp >= wlo;
      const size_t slot = ok ? (a.seg_base ? (size_t)(sbase + kp) : (size_t)((kp - a.win.base) & a.win.mask)) : 0;
      pa::cp16(cod + k * 512 + swz(k, c) * 16, a.win.kv + slot * kHead + c * 16, ok);
      if (c == 0) {
        pa::cp16(scl + k * 32, a.win.sc + slot * 16, ok);
        val[k] = ok;
      }
    }
  } else {
    const int* tk = reinterpret_cast<const int*>(sm + kOffTk) + kBlk * (b - 2);
    const int c = tid & 15;
    int kps[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) kps[it] = tk[(tid >> 4) + 16 * it];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int k = (tid >> 4) + 16 * it, kp = kps[it];
      const bool ok = kp >= 0;
      const size_t e = ok ? (size_t)kp : 0;
      const uint8_t* ckv_kv = a.ckv.kv + (size_t)cslot * a.ckv.kv_stride;
      const uint8_t* ckv_sc = a.ckv.sc + (size_t)cslot * a.ckv.sc_stride;
      pa::cp16(cod + k * 512 + swz(k, c) * 16, ckv_kv + e * (kHead / 2) + c * 16, ok);
      if (c < 2) pa::cp16(scl + k * 32 + c * 16, ckv_sc + e * 32 + c * 16, ok);
      if (c == 0) val[k] = ok;
    }
  }
}
// row r's q (head-group hg of NG), and its RoPE table row (pos p) into table slot `slot`
template <int NG>
__device__ __forceinline__ void issue_q(const PArgs& a, uint8_t* sm, int r, int hg, int p, int slot) {
  const uint8_t* src = reinterpret_cast<const uint8_t*>(a.q + ((size_t)r * NG + hg) * kHeads * kHead);
  for (int i = threadIdx.x; i < kHeads * 64; i += kThreads)
    pa::cp16(sm + kOffQ + (i >> 6) * 1024 + qswz(i >> 6, i & 63) * 16, src + i * 16, true);
  if (threadIdx.x < kRope / 4)
    pa::cp16(sm + kOffTab + slot * kRope * 4 + threadIdx.x * 16,
             reinterpret_cast<const uint8_t*>(a.table + (size_t)p * 32) + threadIdx.x * 16, true);
}
__device__ __forceinline__ void issue_tk(const PArgs& a, uint8_t* sm, int r) {
  const int* src = a.topk + (size_t)r * a.kmax;
  for (int i = threadIdx.x; i < a.kmax / 4; i += kThreads) pa::cp16(sm + kOffTk + i * 16, src + i * 4, true);
}

// q fragments of warp half dg: k-step s holds dims 256dg + 64t + 4s .. +3 (pairs at MMA k 2t / 2t+8) of
// heads g (a0, a2) and g+8 (a1, a3); RoPE at pos on dims 448..511, rounded to bf16, then f16 (exact).
__device__ __forceinline__ void load_q(const uint8_t* sm, const float2* tb, int dg, uint32_t (&qa)[16][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int h = g + 8 * hh;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c = 32 * dg + 8 * t + i, d0 = 8 * c;
      const uint4 v = *reinterpret_cast<const uint4*>(sm + kOffQ + h * 1024 + qswz(h, c) * 16);
      float x[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t wd = pa::word_of(v, j);
        x[2 * j] = __uint_as_float(wd << 16);
        x[2 * j + 1] = __uint_as_float(wd & 0xffff0000u);
      }
      if (d0 >= kHead - kRope) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 cs = tb[(d0 - (kHead - kRope)) / 2 + j];
          attn::rope_pair(x[2 * j], x[2 * j + 1], cs.x, cs.y, false);
          x[2 * j] = attn::bfround(x[2 * j]);
          x[2 * j + 1] = attn::bfround(x[2 * j + 1]);
        }
      }
      qa[2 * i][hh] = pa::pack_h2(x[0], x[1]);
      qa[2 * i][2 + hh] = pa::pack_h2(x[2], x[3]);
      qa[2 * i + 1][hh] = pa::pack_h2(x[4], x[5]);
      qa[2 * i + 1][2 + hh] = pa::pack_h2(x[6], x[7]);
    }
  }
}

// partial scores of keys 16kg..+15 (n-tiles j: keys 16kg + 8j + g) over dims 256dg..+255
template <bool FP8>
__device__ __forceinline__ void qk_block(const uint8_t* cod, const uint8_t* scl, int kg, int dg,
                                         const uint32_t (&qa)[16][4], float (&acc)[2][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    const int k = 16 * kg + 8 * j + g;
    const uint8_t* row = cod + k * 512;
    if constexpr (FP8) {  // 64 bytes: dims 64t..+63 of the half; ue8m0 per 32
      uint4 c[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) c[i] = *reinterpret_cast<const uint4*>(row + swz(k, 16 * dg + 4 * t + i) * 16);
      const uint32_t e2 = *reinterpret_cast<const uint16_t*>(scl + k * 32 + 8 * dg + 2 * t);
      uint32_t h0 = pa::ue8m0_h(e2 & 0xff), h1 = pa::ue8m0_h(e2 >> 8);
      h0 |= h0 << 16;
      h1 |= h1 << 16;
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        const uint32_t wd = pa::word_of(c[s >> 2], s & 3), hs = s < 8 ? h0 : h1;
        pa::mma_f16(acc[j], qa[s], pa::hmul2(pa::e4m3x2_h2(wd), hs), pa::hmul2(pa::e4m3x2_h2(wd >> 16), hs));
      }
    } else {  // 32 bytes: dims 64t..+63 of the half, low nibble first; e4m3 per 16
      uint4 c[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) c[i] = *reinterpret_cast<const uint4*>(row + swz(k, 8 * dg + 2 * t + i) * 16);
      const uint32_t e4 = *reinterpret_cast<const uint32_t*>(scl + k * 32 + 16 * dg + 4 * t);
      uint32_t hs[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t b = (e4 >> (8 * q)) & 0xff;
        hs[q] = pa::e4m3x2_h2(b | (b << 8));
      }
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        const uint32_t wd = pa::word_of(c[s >> 3], (s & 7) >> 1) >> (16 * (s & 1));
        pa::mma_f16(acc[j], qa[s], pa::hmul2(pa::e2m1x2_h2(wd), hs[s >> 2]), pa::hmul2(pa::e2m1x2_h2(wd >> 8), hs[s >> 2]));
      }
    }
  }
}

// O[16 heads][dims 64w..+63] += P[16][64] V[64][...]: n-tile n, column c <-> dim 64w + 8c + n
template <bool FP8>
__device__ __forceinline__ void pv_block(const uint8_t* cod, const uint8_t* scl, const uint16_t* ps, int w,
                                         float (&o)[8][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int s = 0; s < kBlk / 16; ++s) {
    uint32_t af[4];
    pa::ldsm_x4(af, ps + (lane & 15) * kPS + 16 * s + (lane >> 4) * 8);
    const int k0 = 16 * s + 2 * t;
    const int ks[4] = {k0, k0 + 1, k0 + 8, k0 + 9};
    if constexpr (FP8) {  // 8 bytes per key: dims 64w + 8g .. +7
      const int c = 4 * w + (g >> 1), off = (g & 1) * 8;
      uint2 v[4];
      uint32_t sc[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint2*>(cod + ks[i] * 512 + swz(ks[i], c) * 16 + off);
        sc[i] = pa::ue8m0_h(scl[ks[i] * 32 + 2 * w + (g >> 2)]);
      }
      const uint32_t s01 = sc[0] | sc[1] << 16, s23 = sc[2] | sc[3] << 16;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const uint32_t sel = (n & 3) | ((4 + (n & 3)) << 4);
        const uint32_t x01 = __byte_perm(n < 4 ? v[0].x : v[0].y, n < 4 ? v[1].x : v[1].y, sel);
        const uint32_t x23 = __byte_perm(n < 4 ? v[2].x : v[2].y, n < 4 ? v[3].x : v[3].y, sel);
        pa::mma_f16(o[n], af, pa::hmul2(pa::e4m3x2_h2(x01), s01), pa::hmul2(pa::e4m3x2_h2(x23), s23));
      }
    } else {  // 4 bytes per key: dims 64w + 8g .. +7
      const int c = 2 * w + (g >> 2), off = (g & 3) * 4;
      uint32_t v[4], sb[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint32_t*>(cod + ks[i] * 512 + swz(ks[i], c) * 16 + off);
        sb[i] = scl[ks[i] * 32 + 4 * w + (g >> 1)];
      }
      const uint32_t s01 = pa::e4m3x2_h2(sb[0] | sb[1] << 8), s23 = pa::e4m3x2_h2(sb[2] | sb[3] << 8);
      // byte i of e: (nibble 2i of key a, nibble 2i of key b); of od: nibbles 2i+1
      const uint32_t e01 = (v[0] & 0x0F0F0F0Fu) | ((v[1] & 0x0F0F0F0Fu) << 4);
      const uint32_t o01 = ((v[0] >> 4) & 0x0F0F0F0Fu) | (v[1] & 0xF0F0F0F0u);
      const uint32_t e23 = (v[2] & 0x0F0F0F0Fu) | ((v[3] & 0x0F0F0F0Fu) << 4);
      const uint32_t o23 = ((v[2] >> 4) & 0x0F0F0F0Fu) | (v[3] & 0xF0F0F0F0u);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const uint32_t x01 = ((n & 1) ? o01 : e01) >> (8 * (n >> 1)), x23 = ((n & 1) ? o23 : e23) >> (8 * (n >> 1));
        pa::mma_f16(o[n], af, pa::hmul2(pa::e2m1x2_h2(x01), s01), pa::hmul2(pa::e2m1x2_h2(x23), s23));
      }
    }
  }
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  return (uint32_t)attn::f2bf(lo) | (uint32_t)attn::f2bf(hi) << 16;
}
// o (bf16) of dims (d, d+1), the inverse RoPE on dims 448..511 applied to the bf16 values (as decode)
__device__ __forceinline__ uint32_t finish_pair(float x0, float x1, int d, const float2* tb) {
  x0 = attn::bfround(x0);
  x1 = attn::bfround(x1);
  if (d >= kHead - kRope) {
    const float2 cs = tb[(d - (kHead - kRope)) >> 1];
    attn::rope_pair(x0, x1, cs.x, cs.y, true);
  }
  return pack_bf16(x0, x1);
}

template <int NG>
__global__ void __launch_bounds__(kThreads, 1) attn_p_kernel(PArgs a) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, kg = w >> 1, dg = w & 1, g = lane >> 2, t = lane & 3;
  float* sx = reinterpret_cast<float*>(sm + kOffSx);
  float* red_m = reinterpret_cast<float*>(sm + kOffRed);
  float* red_l = red_m + 4 * kHeads;
  uint16_t* ps = reinterpret_cast<uint16_t*>(sm + kOffP);
  const int hg = NG == 1 ? 0 : (gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NG));
  const int bx = NG == 1 ? (int)blockIdx.x : (gridDim.y > 1 ? (int)blockIdx.y : (int)(blockIdx.x / NG));
  const int G  = NG == 1 ? (int)gridDim.x  : (gridDim.y > 1 ? (int)gridDim.y  : (int)(gridDim.x / NG));
  const int nrows = a.rows > bx ? (a.rows - 1 - bx) / G + 1 : 0;
  const int nitems = nrows * a.nb;
  if (nitems == 0) return;
  // positions of this row and the next (read a row ahead: the window loads and the q / table prefetch
  // need them before their row starts)
  int p_cur = __ldg(a.pos + bx), p_nxt = bx + G < a.rows ? __ldg(a.pos + bx + G) : 0;
  int s_cur = a.seg_base ? __ldg(a.seg_base + bx) : 0;
  int s_nxt = (a.seg_base && bx + G < a.rows) ? __ldg(a.seg_base + bx + G) : 0;
  int c_cur = a.ckv.slot ? __ldg(a.ckv.slot + bx) : 0;
  int c_nxt = (a.ckv.slot && bx + G < a.rows) ? __ldg(a.ckv.slot + bx + G) : 0;
  int w_cur = a.seg_lo ? __ldg(a.seg_lo + bx) : a.win_lo;
  int w_nxt = (a.seg_lo && bx + G < a.rows) ? __ldg(a.seg_lo + bx + G) : a.win_lo;
  issue_q<NG>(a, sm, bx, hg, p_cur, 0);
  issue_block(a, sm, p_cur, 0, 0, s_cur, c_cur, w_cur);
  pa::cp_commit();

  uint32_t qa[16][4];
  float o[8][4];
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;  // heads g, g+8 (every warp keeps the same copy)
  for (int it = 0; it < nitems; ++it) {
    const int ri = it / a.nb, b = it - ri * a.nb, r = bx + ri * G, st = it & 1;
    const float2* tb = reinterpret_cast<const float2*>(sm + kOffTab + (ri & 1) * kRope * 4);
    if (b == 0 && ri > 0) {
      p_cur = p_nxt;
      p_nxt = r + G < a.rows ? __ldg(a.pos + r + G) : 0;
      s_cur = s_nxt;
      s_nxt = (a.seg_base && r + G < a.rows) ? __ldg(a.seg_base + r + G) : 0;
      c_cur = c_nxt;
      c_nxt = (a.ckv.slot && r + G < a.rows) ? __ldg(a.ckv.slot + r + G) : 0;
      w_cur = w_nxt;
      w_nxt = (a.seg_lo && r + G < a.rows) ? __ldg(a.seg_lo + r + G) : a.win_lo;
    }
    pa::cp_wait_all();
    __syncthreads();
    if (b == 0) {
      load_q(sm, tb, dg, qa);
#pragma unroll
      for (int n = 0; n < 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
      m0 = m1 = -1e30f;
      l0 = l1 = 0.f;
    }
    // prefetch the next block; with block 0 this row's topk (first read by block 1's prefetch), with
    // block 1 the next row's q (this row's was read at block 0)
    if (it + 1 < nitems)
      issue_block(a, sm, b + 1 < a.nb ? p_cur : p_nxt, b + 1 < a.nb ? b + 1 : 0, st ^ 1,
                  b + 1 < a.nb ? s_cur : s_nxt, b + 1 < a.nb ? c_cur : c_nxt,
                  b + 1 < a.nb ? w_cur : w_nxt);
    if (b == 0 && a.kmax > 0) issue_tk(a, sm, r);
    if (b == 1 && r + G < a.rows) issue_q<NG>(a, sm, r + G, hg, p_nxt, (ri + 1) & 1);
    pa::cp_commit();

    const uint8_t* cod = sm + kOffCode + st * kCodeB;
    const uint8_t* scl = sm + kOffScl + st * kSclB;
    const uint8_t* val = sm + kOffValid + st * kBlk;
    float s[2][4];
    if (b < 2)
      qk_block<true>(cod, scl, kg, dg, qa, s);
    else
      qk_block<false>(cod, scl, kg, dg, qa, s);
    {  // the two dim halves of a key group add their partial scores
      float* mine = sx + (w * 32 + lane) * 8;
      *reinterpret_cast<float4*>(mine) = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
      *reinterpret_cast<float4*>(mine + 4) = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
      pa::bar_sync(1 + kg, 64);
      const float* oth = sx + ((w ^ 1) * 32 + lane) * 8;
      const float4 o0 = *reinterpret_cast<const float4*>(oth), o1 = *reinterpret_cast<const float4*>(oth + 4);
      s[0][0] = __fadd_rn(s[0][0], o0.x);
      s[0][1] = __fadd_rn(s[0][1], o0.y);
      s[0][2] = __fadd_rn(s[0][2], o0.z);
      s[0][3] = __fadd_rn(s[0][3], o0.w);
      s[1][0] = __fadd_rn(s[1][0], o1.x);
      s[1][1] = __fadd_rn(s[1][1], o1.y);
      s[1][2] = __fadd_rn(s[1][2], o1.z);
      s[1][3] = __fadd_rn(s[1][3], o1.w);
    }
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int key = 16 * kg + 8 * j + 2 * t + (e & 1);
        s[j][e] = val[key] ? __fmul_rn(s[j][e], a.scale) : -INFINITY;
        if (e < 2)
          mx0 = fmaxf(mx0, s[j][e]);
        else
          mx1 = fmaxf(mx1, s[j][e]);
      }
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
    }
    if (dg == 0 && t == 0) {
      red_m[kg * kHeads + g] = mx0;
      red_m[kg * kHeads + g + 8] = mx1;
    }
    // P = exp(s - m) rounded to bf16 into ps (dim half 0 writes), block sums of the fp32 p into red_l
    auto make_p = [&](float mm0, float mm1) {
      float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float p0 = attn::bfround(expf(__fsub_rn(s[j][0], mm0))), p1 = attn::bfround(expf(__fsub_rn(s[j][1], mm0)));
        const float p2 = attn::bfround(expf(__fsub_rn(s[j][2], mm1))), p3 = attn::bfround(expf(__fsub_rn(s[j][3], mm1)));
        sum0 = __fadd_rn(__fadd_rn(sum0, p0), p1);
        sum1 = __fadd_rn(__fadd_rn(sum1, p2), p3);
        if (dg == 0) {
          const int col = 16 * kg + 8 * j + 2 * t;
          *reinterpret_cast<uint32_t*>(ps + g * kPS + col) = pa::pack_h2(p0, p1);
          *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS + col) = pa::pack_h2(p2, p3);
        }
      }
#pragma unroll
      for (int x = 1; x < 4; x <<= 1) {
        sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, x));
        sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, x));
      }
      if (dg == 0 && t == 0) {
        red_l[kg * kHeads + g] = sum0;
        red_l[kg * kHeads + g + 8] = sum1;
      }
    };
    if (b > 0) make_p(m0, m1);
    if (__syncthreads_or(b == 0 || mx0 > m0 + kLazy || mx1 > m1 + kLazy)) {  // rare after block 0: move the max
      float bm0 = red_m[g], bm1 = red_m[g + 8];
#pragma unroll
      for (int q = 1; q < 4; ++q) {
        bm0 = fmaxf(bm0, red_m[q * kHeads + g]);
        bm1 = fmaxf(bm1, red_m[q * kHeads + g + 8]);
      }
      const float mn0 = fmaxf(m0, bm0), mn1 = fmaxf(m1, bm1);
      const float al0 = expf(__fsub_rn(m0, mn0)), al1 = expf(__fsub_rn(m1, mn1));
      l0 = __fmul_rn(l0, al0);
      l1 = __fmul_rn(l1, al1);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        o[n][0] = __fmul_rn(o[n][0], al0);
        o[n][1] = __fmul_rn(o[n][1], al0);
        o[n][2] = __fmul_rn(o[n][2], al1);
        o[n][3] = __fmul_rn(o[n][3], al1);
      }
      m0 = mn0;
      m1 = mn1;
      make_p(m0, m1);
      __syncthreads();
    }
    l0 = __fadd_rn(l0, __fadd_rn(__fadd_rn(__fadd_rn(red_l[g], red_l[kHeads + g]), red_l[2 * kHeads + g]),
                                 red_l[3 * kHeads + g]));
    l1 = __fadd_rn(l1, __fadd_rn(__fadd_rn(__fadd_rn(red_l[g + 8], red_l[kHeads + g + 8]), red_l[2 * kHeads + g + 8]),
                                 red_l[3 * kHeads + g + 8]));
    if (b < 2)
      pv_block<true>(cod, scl, ps, w, o);
    else
      pv_block<false>(cod, scl, ps, w, o);

    if (b == a.nb - 1) {  // finish the row: sink, normalise, bf16, inverse RoPE
      const float d0 = __fadd_rn(l0, expf(__fsub_rn(__ldg(a.sink + hg * kHeads + g), m0)));
      const float d1 = __fadd_rn(l1, expf(__fsub_rn(__ldg(a.sink + hg * kHeads + g + 8), m1)));
      const int dbase = 64 * w + 16 * t;
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const float dd = hh ? d1 : d0;
        uint32_t wv[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          wv[i] = finish_pair(__fdiv_rn(o[2 * i][2 * hh], dd), __fdiv_rn(o[2 * i + 1][2 * hh], dd), dbase + 2 * i, tb);
          wv[4 + i] = finish_pair(__fdiv_rn(o[2 * i][2 * hh + 1], dd), __fdiv_rn(o[2 * i + 1][2 * hh + 1], dd),
                                  dbase + 8 + 2 * i, tb);
        }
        uint4* dst = reinterpret_cast<uint4*>(a.out + (((size_t)r * NG + hg) * kHeads + g + 8 * hh) * kHead + dbase);
        dst[0] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
        dst[1] = make_uint4(wv[4], wv[5], wv[6], wv[7]);
      }
    }
  }
}

// ---- 32-head (2 head-group) fused DP kernel -----------------------------------------------------
// Reuses every KV cp.async, SMEM read, and FP4/FP8 -> FP16 dequant across 32 heads (2 x 16).
// FP8 window blocks (b = 0, 1) use single-buffered 32 KB cod; FP4 compressed blocks (b = 2..9,
// 80% of blocks) use double-buffered 2 x 16 KB cod (256 B/key stride). Total SMEM = 85.6 KB.
constexpr int k32CodeB = kBlk * 512;      // 32 KB (holds 1 FP8 block or 2 double-buffered FP4 blocks)
constexpr int k32Fp4B = kBlk * 256;       // 16 KB per FP4 stage
constexpr int k32OffCode = 0;
constexpr int k32OffScl = k32OffCode + k32CodeB;
constexpr int k32OffValid = k32OffScl + 2 * kSclB;
constexpr int k32OffQ = k32OffValid + 2 * kBlk;
constexpr int k32OffTk = k32OffQ + 2 * kHeads * kHead * 2;
constexpr int k32OffSx = k32OffTk + kMaxK * 4;
constexpr int k32OffRed = k32OffSx + 8 * 32 * 8 * 4;
constexpr int k32OffP = k32OffRed + 2 * 2 * 4 * kHeads * 4;
constexpr int k32ScratchEnd = (k32OffP + 2 * kHeads * kPS * 2 > k32OffSx + 17408)
                                  ? (k32OffP + 2 * kHeads * kPS * 2)
                                  : (k32OffSx + 17408);
constexpr int k32OffTab = (k32ScratchEnd + 15) & ~15;
constexpr int k32Smem = k32OffTab + 2 * (kRope / 2) * 8;
static_assert(k32Smem <= 101376, "32-head shared memory");

__device__ __forceinline__ void issue_block32(const PArgs& a, uint8_t* sm, int p, int b, int st, int sbase = 0, int cslot = 0) {
  const int tid = threadIdx.x;
  uint8_t* scl = sm + k32OffScl + st * kSclB;
  uint8_t* val = sm + k32OffValid + st * kBlk;
  if (b < 2) {
    uint8_t* cod = sm + k32OffCode;  // full 32 KB for FP8 window block
    const int c = tid & 31;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int k = (tid >> 5) + 8 * it, kp = p - (kWindow - 1) + kBlk * b + k;
      const bool ok = kp >= a.win_lo;
      const size_t slot = ok ? (a.seg_base ? (size_t)(sbase + kp) : (size_t)((kp - a.win.base) & a.win.mask)) : 0;
      pa::cp16(cod + k * 512 + swz(k, c) * 16, a.win.kv + slot * kHead + c * 16, ok);
      if (c == 0) {
        pa::cp16(scl + k * 32, a.win.sc + slot * 16, ok);
        val[k] = ok;
      }
    }
  } else {
    uint8_t* cod = sm + k32OffCode + st * k32Fp4B;  // 16 KB stage for FP4 compressed block
    const int* tk = reinterpret_cast<const int*>(sm + k32OffTk) + kBlk * (b - 2);
    const int c = tid & 15;
    int kps[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) kps[it] = tk[(tid >> 4) + 16 * it];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int k = (tid >> 4) + 16 * it, kp = kps[it];
      const bool ok = kp >= 0;
      const size_t e = ok ? (size_t)kp : 0;
      const uint8_t* ckv_kv = a.ckv.kv + (size_t)cslot * a.ckv.kv_stride;
      const uint8_t* ckv_sc = a.ckv.sc + (size_t)cslot * a.ckv.sc_stride;
      pa::cp16(cod + k * 256 + swz(k, c) * 16, ckv_kv + e * (kHead / 2) + c * 16, ok);
      if (c < 2) pa::cp16(scl + k * 32 + c * 16, ckv_sc + e * 32 + c * 16, ok);
      if (c == 0) val[k] = ok;
    }
  }
}

__device__ __forceinline__ void issue_q32(const PArgs& a, uint8_t* sm, int r, int hg_pair, int p, int slot) {
#pragma unroll
  for (int qh = 0; qh < 2; ++qh) {
    const int hg = 2 * hg_pair + qh;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(a.q + ((size_t)r * 4 + hg) * kHeads * kHead);
    uint8_t* dst = sm + k32OffQ + qh * (kHeads * kHead * 2);
    for (int i = threadIdx.x; i < kHeads * 64; i += kThreads)
      pa::cp16(dst + (i >> 6) * 1024 + qswz(i >> 6, i & 63) * 16, src + i * 16, true);
  }
  if (threadIdx.x < kRope / 4)
    pa::cp16(sm + k32OffTab + slot * kRope * 4 + threadIdx.x * 16,
             reinterpret_cast<const uint8_t*>(a.table + (size_t)p * 32) + threadIdx.x * 16, true);
}

__device__ __forceinline__ void issue_tk32(const PArgs& a, uint8_t* sm, int r) {
  const int* src = a.topk + (size_t)r * a.kmax;
  for (int i = threadIdx.x; i < a.kmax / 4; i += kThreads) pa::cp16(sm + k32OffTk + i * 16, src + i * 4, true);
}

__device__ __forceinline__ void load_q_from(const uint8_t* qsm, const float2* tb, int dg, uint32_t (&qa)[16][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int h = g + 8 * hh;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c = 32 * dg + 8 * t + i, d0 = 8 * c;
      const uint4 v = *reinterpret_cast<const uint4*>(qsm + h * 1024 + qswz(h, c) * 16);
      float x[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t wd = pa::word_of(v, j);
        x[2 * j] = __uint_as_float(wd << 16);
        x[2 * j + 1] = __uint_as_float(wd & 0xffff0000u);
      }
      if (d0 >= kHead - kRope) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 cs = tb[(d0 - (kHead - kRope)) / 2 + j];
          attn::rope_pair(x[2 * j], x[2 * j + 1], cs.x, cs.y, false);
          x[2 * j] = attn::bfround(x[2 * j]);
          x[2 * j + 1] = attn::bfround(x[2 * j + 1]);
        }
      }
      qa[2 * i][hh] = pa::pack_h2(x[0], x[1]);
      qa[2 * i][2 + hh] = pa::pack_h2(x[2], x[3]);
      qa[2 * i + 1][hh] = pa::pack_h2(x[4], x[5]);
      qa[2 * i + 1][2 + hh] = pa::pack_h2(x[6], x[7]);
    }
  }
}

__device__ __forceinline__ void store_q1_smem(const uint8_t* qsm, const float2* tb, int dg, uint32_t* qa1_sm) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int h = g + 8 * hh;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c = 32 * dg + 8 * t + i, d0 = 8 * c;
      const uint4 v = *reinterpret_cast<const uint4*>(qsm + h * 1024 + qswz(h, c) * 16);
      float x[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t wd = pa::word_of(v, j);
        x[2 * j] = __uint_as_float(wd << 16);
        x[2 * j + 1] = __uint_as_float(wd & 0xffff0000u);
      }
      if (d0 >= kHead - kRope) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 cs = tb[(d0 - (kHead - kRope)) / 2 + j];
          attn::rope_pair(x[2 * j], x[2 * j + 1], cs.x, cs.y, false);
          x[2 * j] = attn::bfround(x[2 * j]);
          x[2 * j + 1] = attn::bfround(x[2 * j + 1]);
        }
      }
      uint32_t* p0 = qa1_sm + ((dg * 16 + 2 * i) * 4) * 32 + lane;
      uint32_t* p1 = p0 + 4 * 32;
      p0[hh * 32] = pa::pack_h2(x[0], x[1]);
      p0[(2 + hh) * 32] = pa::pack_h2(x[2], x[3]);
      p1[hh * 32] = pa::pack_h2(x[4], x[5]);
      p1[(2 + hh) * 32] = pa::pack_h2(x[6], x[7]);
    }
  }
}

template <bool FP8>
__device__ __forceinline__ void qk_block32(const uint8_t* cod, const uint8_t* scl, int kg, int dg,
                                           const uint32_t (&qa0)[16][4], const uint32_t* qa1_sm,
                                           float (&acc0)[2][4], float (&acc1)[2][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const uint32_t* q1_base = qa1_sm + dg * 16 * 4 * 32 + lane;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    acc0[j][0] = acc0[j][1] = acc0[j][2] = acc0[j][3] = 0.f;
    acc1[j][0] = acc1[j][1] = acc1[j][2] = acc1[j][3] = 0.f;
    const int k = 16 * kg + 8 * j + g;
    if constexpr (FP8) {
      const uint8_t* row = cod + k * 512;
      uint4 c[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) c[i] = *reinterpret_cast<const uint4*>(row + swz(k, 16 * dg + 4 * t + i) * 16);
      const uint32_t e2 = *reinterpret_cast<const uint16_t*>(scl + k * 32 + 8 * dg + 2 * t);
      uint32_t h0 = pa::ue8m0_h(e2 & 0xff), h1 = pa::ue8m0_h(e2 >> 8);
      h0 |= h0 << 16;
      h1 |= h1 << 16;
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        const uint32_t wd = pa::word_of(c[s >> 2], s & 3), hs = s < 8 ? h0 : h1;
        const uint32_t b0 = pa::hmul2(pa::e4m3x2_h2(wd), hs);
        const uint32_t b1 = pa::hmul2(pa::e4m3x2_h2(wd >> 16), hs);
        pa::mma_f16(acc0[j], qa0[s], b0, b1);
        const uint32_t* qp = q1_base + s * 4 * 32;
        const uint32_t q1[4] = {qp[0], qp[32], qp[64], qp[96]};
        pa::mma_f16(acc1[j], q1, b0, b1);
      }
    } else {
      const uint8_t* row = cod + k * 256;
      uint4 c[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) c[i] = *reinterpret_cast<const uint4*>(row + swz(k, 8 * dg + 2 * t + i) * 16);
      const uint32_t e4 = *reinterpret_cast<const uint32_t*>(scl + k * 32 + 16 * dg + 4 * t);
      uint32_t hs[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t b = (e4 >> (8 * q)) & 0xff;
        hs[q] = pa::e4m3x2_h2(b | (b << 8));
      }
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        const uint32_t wd = pa::word_of(c[s >> 3], (s & 7) >> 1) >> (16 * (s & 1));
        const uint32_t b0 = pa::hmul2(pa::e2m1x2_h2(wd), hs[s >> 2]);
        const uint32_t b1 = pa::hmul2(pa::e2m1x2_h2(wd >> 8), hs[s >> 2]);
        pa::mma_f16(acc0[j], qa0[s], b0, b1);
        const uint32_t* qp = q1_base + s * 4 * 32;
        const uint32_t q1[4] = {qp[0], qp[32], qp[64], qp[96]};
        pa::mma_f16(acc1[j], q1, b0, b1);
      }
    }
  }
}

template <bool FP8>
__device__ __forceinline__ void pv_block32(const uint8_t* cod, const uint8_t* scl, const uint16_t* ps0,
                                           const uint16_t* ps1, int w, float (&o0)[8][4], float (&o1)[8][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int s = 0; s < kBlk / 16; ++s) {
    uint32_t af0[4], af1[4];
    pa::ldsm_x4(af0, ps0 + (lane & 15) * kPS + 16 * s + (lane >> 4) * 8);
    pa::ldsm_x4(af1, ps1 + (lane & 15) * kPS + 16 * s + (lane >> 4) * 8);
    const int k0 = 16 * s + 2 * t;
    const int ks[4] = {k0, k0 + 1, k0 + 8, k0 + 9};
    if constexpr (FP8) {
      const int c = 4 * w + (g >> 1), off = (g & 1) * 8;
      uint2 v[4];
      uint32_t sc[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint2*>(cod + ks[i] * 512 + swz(ks[i], c) * 16 + off);
        sc[i] = pa::ue8m0_h(scl[ks[i] * 32 + 2 * w + (g >> 2)]);
      }
      const uint32_t s01 = sc[0] | sc[1] << 16, s23 = sc[2] | sc[3] << 16;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const uint32_t sel = (n & 3) | ((4 + (n & 3)) << 4);
        const uint32_t x01 = __byte_perm(n < 4 ? v[0].x : v[0].y, n < 4 ? v[1].x : v[1].y, sel);
        const uint32_t x23 = __byte_perm(n < 4 ? v[2].x : v[2].y, n < 4 ? v[3].x : v[3].y, sel);
        const uint32_t b0 = pa::hmul2(pa::e4m3x2_h2(x01), s01);
        const uint32_t b1 = pa::hmul2(pa::e4m3x2_h2(x23), s23);
        pa::mma_f16(o0[n], af0, b0, b1);
        pa::mma_f16(o1[n], af1, b0, b1);
      }
    } else {
      const int c = 2 * w + (g >> 2), off = (g & 3) * 4;
      uint32_t v[4], sb[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint32_t*>(cod + ks[i] * 256 + swz(ks[i], c) * 16 + off);
        sb[i] = scl[ks[i] * 32 + 4 * w + (g >> 1)];
      }
      const uint32_t s01 = pa::e4m3x2_h2(sb[0] | sb[1] << 8), s23 = pa::e4m3x2_h2(sb[2] | sb[3] << 8);
      const uint32_t e01 = (v[0] & 0x0F0F0F0Fu) | ((v[1] & 0x0F0F0F0Fu) << 4);
      const uint32_t o01 = ((v[0] >> 4) & 0x0F0F0F0Fu) | (v[1] & 0xF0F0F0F0u);
      const uint32_t e23 = (v[2] & 0x0F0F0F0Fu) | ((v[3] & 0x0F0F0F0Fu) << 4);
      const uint32_t o23 = ((v[2] >> 4) & 0x0F0F0F0Fu) | (v[3] & 0xF0F0F0F0u);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const uint32_t x01 = ((n & 1) ? o01 : e01) >> (8 * (n >> 1)), x23 = ((n & 1) ? o23 : e23) >> (8 * (n >> 1));
        const uint32_t b0 = pa::hmul2(pa::e2m1x2_h2(x01), s01);
        const uint32_t b1 = pa::hmul2(pa::e2m1x2_h2(x23), s23);
        pa::mma_f16(o0[n], af0, b0, b1);
        pa::mma_f16(o1[n], af1, b0, b1);
      }
    }
  }
}

__global__ void __launch_bounds__(kThreads, 1) attn_p32_kernel(PArgs a) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, kg = w >> 1, dg = w & 1, g = lane >> 2, t = lane & 3;
  float* sx = reinterpret_cast<float*>(sm + k32OffSx);
  float* red_m = reinterpret_cast<float*>(sm + k32OffRed);
  float* red_l = red_m + 4 * kHeads;
  uint16_t* ps0 = reinterpret_cast<uint16_t*>(sm + k32OffP);
  uint16_t* ps1 = ps0 + kHeads * kPS;
  const int hg_pair = (int)(blockIdx.x & 1);
  const int bx = (int)(blockIdx.x >> 1);
  const int G = (int)(gridDim.x >> 1);
  const int nrows = a.rows > bx ? (a.rows - 1 - bx) / G + 1 : 0;
  if (nrows == 0) return;

  int p_cur = __ldg(a.pos + bx);
  int p_nxt = bx + G < a.rows ? __ldg(a.pos + bx + G) : 0;
  int s_cur = a.seg_base ? __ldg(a.seg_base + bx) : 0;
  int s_nxt = (a.seg_base && bx + G < a.rows) ? __ldg(a.seg_base + bx + G) : 0;
  int c_cur = a.ckv.slot ? __ldg(a.ckv.slot + bx) : 0;
  int c_nxt = (a.ckv.slot && bx + G < a.rows) ? __ldg(a.ckv.slot + bx + G) : 0;
  issue_q32(a, sm, bx, hg_pair, p_cur, 0);
  issue_block32(a, sm, p_cur, 0, 0, s_cur, c_cur);
  if (a.kmax > 0) issue_tk32(a, sm, bx);
  pa::cp_commit();

  uint32_t qa0[16][4];
  uint32_t* qa1_sm = reinterpret_cast<uint32_t*>(sm + k32OffQ);
  float o0[8][4], o1[8][4];
  float m0[2], m1[2], l0[2], l1[2];

  auto softmax_one = [&](float (&s)[2][4], const uint8_t* val, uint16_t* ps, int b, float& rm0, float& rm1,
                         float& rl0, float& rl1, float (&oo)[8][4]) {
    {
      float* mine = sx + (w * 32 + lane) * 8;
      *reinterpret_cast<float4*>(mine) = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
      *reinterpret_cast<float4*>(mine + 4) = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
      pa::bar_sync(1 + kg, 64);
      const float* oth = sx + ((w ^ 1) * 32 + lane) * 8;
      const float4 u0 = *reinterpret_cast<const float4*>(oth), u1 = *reinterpret_cast<const float4*>(oth + 4);
      s[0][0] = __fadd_rn(s[0][0], u0.x), s[0][1] = __fadd_rn(s[0][1], u0.y);
      s[0][2] = __fadd_rn(s[0][2], u0.z), s[0][3] = __fadd_rn(s[0][3], u0.w);
      s[1][0] = __fadd_rn(s[1][0], u1.x), s[1][1] = __fadd_rn(s[1][1], u1.y);
      s[1][2] = __fadd_rn(s[1][2], u1.z), s[1][3] = __fadd_rn(s[1][3], u1.w);
    }
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int key = 16 * kg + 8 * j + 2 * t + (e & 1);
        s[j][e] = val[key] ? __fmul_rn(s[j][e], a.scale) : -INFINITY;
        if (e < 2) mx0 = fmaxf(mx0, s[j][e]);
        else mx1 = fmaxf(mx1, s[j][e]);
      }
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
    }
    if (dg == 0 && t == 0) red_m[kg * kHeads + g] = mx0, red_m[kg * kHeads + g + 8] = mx1;
    auto make_p = [&](float mm0, float mm1) {
      float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float p0 = attn::bfround(expf(__fsub_rn(s[j][0], mm0))), p1 = attn::bfround(expf(__fsub_rn(s[j][1], mm0)));
        const float p2 = attn::bfround(expf(__fsub_rn(s[j][2], mm1))), p3 = attn::bfround(expf(__fsub_rn(s[j][3], mm1)));
        sum0 = __fadd_rn(__fadd_rn(sum0, p0), p1);
        sum1 = __fadd_rn(__fadd_rn(sum1, p2), p3);
        if (dg == 0) {
          const int col = 16 * kg + 8 * j + 2 * t;
          *reinterpret_cast<uint32_t*>(ps + g * kPS + col) = pa::pack_h2(p0, p1);
          *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS + col) = pa::pack_h2(p2, p3);
        }
      }
#pragma unroll
      for (int x = 1; x < 4; x <<= 1) {
        sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, x));
        sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, x));
      }
      if (dg == 0 && t == 0) red_l[kg * kHeads + g] = sum0, red_l[kg * kHeads + g + 8] = sum1;
    };
    if (b > 0) make_p(rm0, rm1);
    if (__syncthreads_or(b == 0 || mx0 > rm0 + kLazy || mx1 > rm1 + kLazy)) {
      float bm0 = red_m[g], bm1 = red_m[g + 8];
#pragma unroll
      for (int q = 1; q < 4; ++q) {
        bm0 = fmaxf(bm0, red_m[q * kHeads + g]);
        bm1 = fmaxf(bm1, red_m[q * kHeads + g + 8]);
      }
      const float mn0 = fmaxf(rm0, bm0), mn1 = fmaxf(rm1, bm1);
      const float al0 = expf(__fsub_rn(rm0, mn0)), al1 = expf(__fsub_rn(rm1, mn1));
      rl0 = __fmul_rn(rl0, al0), rl1 = __fmul_rn(rl1, al1);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        oo[n][0] = __fmul_rn(oo[n][0], al0), oo[n][1] = __fmul_rn(oo[n][1], al0);
        oo[n][2] = __fmul_rn(oo[n][2], al1), oo[n][3] = __fmul_rn(oo[n][3], al1);
      }
      rm0 = mn0, rm1 = mn1;
      make_p(rm0, rm1);
      __syncthreads();
    }
    rl0 = __fadd_rn(rl0, __fadd_rn(__fadd_rn(__fadd_rn(red_l[g], red_l[kHeads + g]), red_l[2 * kHeads + g]),
                                   red_l[3 * kHeads + g]));
    rl1 = __fadd_rn(rl1, __fadd_rn(__fadd_rn(__fadd_rn(red_l[g + 8], red_l[kHeads + g + 8]), red_l[2 * kHeads + g + 8]),
                                   red_l[3 * kHeads + g + 8]));
  };

  for (int ri = 0; ri < nrows; ++ri) {
    const int r = bx + ri * G;
    const float2* tb = reinterpret_cast<const float2*>(sm + k32OffTab + (ri & 1) * kRope * 4);
    if (ri > 0) {
      p_cur = p_nxt;
      p_nxt = r + G < a.rows ? __ldg(a.pos + r + G) : 0;
      s_cur = s_nxt;
      s_nxt = (a.seg_base && r + G < a.rows) ? __ldg(a.seg_base + r + G) : 0;
      c_cur = c_nxt;
      c_nxt = (a.ckv.slot && r + G < a.rows) ? __ldg(a.ckv.slot + r + G) : 0;
    }
    for (int b = 0; b < a.nb; ++b) {
      const int st = b < 2 ? 0 : (b & 1);
      pa::cp_wait_all();
      __syncthreads();
      if (b == 0) {
        load_q_from(sm + k32OffQ, tb, dg, qa0);
        __syncthreads();  // all warps done reading sm + k32OffQ (hg0)
        if (kg == 0) store_q1_smem(sm + k32OffQ + kHeads * kHead * 2, tb, dg, qa1_sm);
        __syncthreads();  // qa1_sm ready in [k32OffQ .. k32OffQ + 16KB)
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          o0[n][0] = o0[n][1] = o0[n][2] = o0[n][3] = 0.f;
          o1[n][0] = o1[n][1] = o1[n][2] = o1[n][3] = 0.f;
        }
        m0[0] = m0[1] = m1[0] = m1[1] = -1e30f;
        l0[0] = l0[1] = l1[0] = l1[1] = 0.f;
      }
      // Double-buffer FP4 blocks (b >= 2 -> prefetch b + 1 into st ^ 1); window blocks (b = 0, 1)
      // reuse full 32 KB cod so their next block is issued right after pv_block finishes.
      if (b >= 2 && b + 1 < a.nb) {
        issue_block32(a, sm, p_cur, b + 1, st ^ 1, s_cur, c_cur);
        pa::cp_commit();
      }
      const uint8_t* cod = b < 2 ? (sm + k32OffCode) : (sm + k32OffCode + st * k32Fp4B);
      const uint8_t* scl = sm + k32OffScl + st * kSclB;
      const uint8_t* val = sm + k32OffValid + st * kBlk;
      float s0[2][4], s1[2][4];
      if (b < 2) qk_block32<true>(cod, scl, kg, dg, qa0, qa1_sm, s0, s1);
      else qk_block32<false>(cod, scl, kg, dg, qa0, qa1_sm, s0, s1);
      if (b + 1 == a.nb && r + G < a.rows) {
        // Done reading qa1_sm for row r; prefetch next row's Q overlapped with softmax + pv + write_hg
        __syncthreads();
        issue_q32(a, sm, r + G, hg_pair, p_nxt, (ri + 1) & 1);
        pa::cp_commit();
      }
      softmax_one(s0, val, ps0, b, m0[0], m1[0], l0[0], l1[0], o0);
      softmax_one(s1, val, ps1, b, m0[1], m1[1], l0[1], l1[1], o1);
      if (b < 2) pv_block32<true>(cod, scl, ps0, ps1, w, o0, o1);
      else pv_block32<false>(cod, scl, ps0, ps1, w, o0, o1);
      if (b < 2 && b + 1 < a.nb) {
        __syncthreads();  // pv_block done reading cod[0..32KB)
        issue_block32(a, sm, p_cur, b + 1, (b + 1) < 2 ? 0 : ((b + 1) & 1), s_cur, c_cur);
        pa::cp_commit();
      }
    }
    // Finish row r: write both head-groups
    const int dbase = 64 * w + 16 * t;
    auto write_hg = [&](int qh, float (&oo)[8][4], float rl0, float rl1, float rm0, float rm1) {
      const int hg = 2 * hg_pair + qh;
      const float d0 = __fadd_rn(rl0, expf(__fsub_rn(__ldg(a.sink + hg * kHeads + g), rm0)));
      const float d1 = __fadd_rn(rl1, expf(__fsub_rn(__ldg(a.sink + hg * kHeads + g + 8), rm1)));
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const float dd = hh ? d1 : d0;
        uint32_t wv[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          wv[i] = finish_pair(__fdiv_rn(oo[2 * i][2 * hh], dd), __fdiv_rn(oo[2 * i + 1][2 * hh], dd), dbase + 2 * i, tb);
          wv[4 + i] = finish_pair(__fdiv_rn(oo[2 * i][2 * hh + 1], dd), __fdiv_rn(oo[2 * i + 1][2 * hh + 1], dd),
                                  dbase + 8 + 2 * i, tb);
        }
        uint4* dst = reinterpret_cast<uint4*>(a.out + (((size_t)r * 4 + hg) * kHeads + g + 8 * hh) * kHead + dbase);
        dst[0] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
        dst[1] = make_uint4(wv[4], wv[5], wv[6], wv[7]);
      }
    };
    write_hg(0, o0, l0[0], l1[0], m0[0], m1[0]);
    write_hg(1, o1, l0[1], l1[1], m0[1], m1[1]);
    if (ri + 1 < nrows) {
      __syncthreads();  // done with cod and tk of row r; issue b=0 + tk of row r+G
      issue_block32(a, sm, p_nxt, 0, 0, s_nxt, c_nxt);
      if (a.kmax > 0) issue_tk32(a, sm, r + G);
      pa::cp_commit();
    }
  }
}


// ---- Blackwell native NVFP4 488-TFLOPS sparse QK + FP8 window QK (DSGB10_PF_ATTN32=3) ----
__device__ __forceinline__ void mma_nvf4(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
  asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

__device__ __forceinline__ uint32_t quant8_e2m1(const float x[8], float inv) {
  uint32_t b0, b1, b2, b3;
  asm("{.reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; cvt.u32.u8 %0, q;}"
      : "=r"(b0) : "f"(x[1] * inv), "f"(x[0] * inv));
  asm("{.reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; cvt.u32.u8 %0, q;}"
      : "=r"(b1) : "f"(x[3] * inv), "f"(x[2] * inv));
  asm("{.reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; cvt.u32.u8 %0, q;}"
      : "=r"(b2) : "f"(x[5] * inv), "f"(x[4] * inv));
  asm("{.reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; cvt.u32.u8 %0, q;}"
      : "=r"(b3) : "f"(x[7] * inv), "f"(x[6] * inv));
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

constexpr float kLog2E = 1.4426950408889634074f;
constexpr float kLazyLog2 = kLazy * kLog2E;

__device__ __forceinline__ float fast_rcpf(float x) {
  // Single Newton-Raphson step on rcp.approx -> IEEE-exact ~24-bit without CALL.REL.NOINC!
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r * (2.0f - x * r);
}
__device__ __forceinline__ float fast_exp2f(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ uint32_t quant_e4m3x2(float a, float b, float inv) {
  uint32_t r;
  asm("{.reg .b16 q; cvt.rn.satfinite.e4m3x2.f32 q, %1, %2; cvt.u32.u16 %0, q;}"
      : "=r"(r) : "f"(b * inv), "f"(a * inv));
  return r;
}
__device__ __forceinline__ uint32_t quant4_e4m3(float a, float b, float c, float d, float inv) {
  return quant_e4m3x2(a, b, inv) | (quant_e4m3x2(c, d, inv) << 16);
}

// Wave 13: 4x collaborative FP8 Q quant across kg=0..3 warps (0 duplicate work, 0 bank conflicts, hardware e4m3x2)
__device__ __forceinline__ void load_q_fp8_collab(uint8_t* sm, const float2* tb, int kg, int dg,
                                                  uint32_t (&qa0)[8][4], uint8_t (&qsc0)[8],
                                                  uint32_t (&qa1)[8][4], uint8_t (&qsc1)[8]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  uint32_t* qa_sm = reinterpret_cast<uint32_t*>(sm + k32OffSx);
  uint8_t* qsc_sm = sm + k32OffSx + 16384;
#pragma unroll
  for (int hg = 0; hg < 2; ++hg) {
    const uint8_t* qsm = sm + k32OffQ + hg * (kHeads * kHead * 2);
#pragma unroll
    for (int ds = 0; ds < 2; ++ds) {
      const int s = 2 * kg + ds;
      uint32_t qv[4];
      uint8_t sc_lane = 0;
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int h = g + 8 * hh;
        const int c_lo = 32 * dg + 4 * s + (t >> 1);
        const int c_hi = c_lo + 2;
        const uint2 vlo = *reinterpret_cast<const uint2*>(qsm + h * 1024 + qswz(h, c_lo) * 16 + (t & 1) * 8);
        const uint2 vhi = *reinterpret_cast<const uint2*>(qsm + h * 1024 + qswz(h, c_hi) * 16 + (t & 1) * 8);
        float x[8] = {__uint_as_float(vlo.x << 16), __uint_as_float(vlo.x & 0xffff0000u),
                      __uint_as_float(vlo.y << 16), __uint_as_float(vlo.y & 0xffff0000u),
                      __uint_as_float(vhi.x << 16), __uint_as_float(vhi.x & 0xffff0000u),
                      __uint_as_float(vhi.y << 16), __uint_as_float(vhi.y & 0xffff0000u)};
        if (dg == 1 && s >= 6) {
          const int d_lo = 256 + 32 * s + 4 * t;
          const int d_hi = d_lo + 16;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float2 cs0 = tb[(d_lo - (kHead - kRope)) / 2 + j];
            attn::rope_pair(x[2 * j], x[2 * j + 1], cs0.x, cs0.y, false);
            const float2 cs1 = tb[(d_hi - (kHead - kRope)) / 2 + j];
            attn::rope_pair(x[4 + 2 * j], x[4 + 2 * j + 1], cs1.x, cs1.y, false);
          }
        }
        float mx = fmaxf(fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))),
                         fmaxf(fmaxf(fabsf(x[4]), fabsf(x[5])), fmaxf(fabsf(x[6]), fabsf(x[7]))));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const uint32_t sb = act_scale_byte(mx);
        const float inv = __uint_as_float((254u - sb) << 23);
        qv[hh] = quant4_e4m3(x[0], x[1], x[2], x[3], inv);
        qv[2 + hh] = quant4_e4m3(x[4], x[5], x[6], x[7], inv);
        if ((t & 1) == hh) sc_lane = (uint8_t)sb;
      }
      const int idx = ((dg * 2 + hg) * 8 + s);
      uint32_t* dst = qa_sm + idx * 128 + lane;
      dst[0] = qv[0]; dst[32] = qv[1]; dst[64] = qv[2]; dst[96] = qv[3];
      qsc_sm[idx * 32 + lane] = sc_lane;
    }
  }
  __syncthreads();
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int i0 = ((dg * 2 + 0) * 8 + s);
    const uint32_t* p0 = qa_sm + i0 * 128 + lane;
    qa0[s][0] = p0[0]; qa0[s][1] = p0[32]; qa0[s][2] = p0[64]; qa0[s][3] = p0[96];
    qsc0[s] = qsc_sm[i0 * 32 + lane];
    const int i1 = ((dg * 2 + 1) * 8 + s);
    const uint32_t* p1 = qa_sm + i1 * 128 + lane;
    qa1[s][0] = p1[0]; qa1[s][1] = p1[32]; qa1[s][2] = p1[64]; qa1[s][3] = p1[96];
    qsc1[s] = qsc_sm[i1 * 32 + lane];
  }
  __syncthreads();  // all warps finished reading qa_sm/qsc_sm (k32OffSx) before softmax_split reuses k32OffSx!
}

// Wave 13: 4x collaborative NVFP4 Q quant across kg=0..3 warps (0 duplicate work, 0 CALL.REL!)
__device__ __forceinline__ void load_q_nvf4_collab(uint8_t* sm, const float2* tb, int kg, int dg,
                                                   uint32_t (&q4_0)[4][4], uint32_t (&q4sc0)[4],
                                                   uint32_t (&q4_1)[4][4], uint32_t (&q4sc1)[4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  uint32_t* q4_sm = reinterpret_cast<uint32_t*>(sm + k32OffSx);
  uint32_t* q4sc_sm = q4_sm + 2048;
  const int s = kg;
#pragma unroll
  for (int hg = 0; hg < 2; ++hg) {
    const uint8_t* qsm = sm + k32OffQ + hg * (kHeads * kHead * 2);
    uint32_t qv[4];
    uint32_t sc_lane = 0;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int h = g + 8 * hh;
      const int c_lo = 32 * dg + 8 * s + t;
      const int c_hi = c_lo + 4;
      const uint4 vlo = *reinterpret_cast<const uint4*>(qsm + h * 1024 + qswz(h, c_lo) * 16);
      const uint4 vhi = *reinterpret_cast<const uint4*>(qsm + h * 1024 + qswz(h, c_hi) * 16);
      float xl[8] = {__uint_as_float(vlo.x << 16), __uint_as_float(vlo.x & 0xffff0000u),
                     __uint_as_float(vlo.y << 16), __uint_as_float(vlo.y & 0xffff0000u),
                     __uint_as_float(vlo.z << 16), __uint_as_float(vlo.z & 0xffff0000u),
                     __uint_as_float(vlo.w << 16), __uint_as_float(vlo.w & 0xffff0000u)};
      float xh[8] = {__uint_as_float(vhi.x << 16), __uint_as_float(vhi.x & 0xffff0000u),
                     __uint_as_float(vhi.y << 16), __uint_as_float(vhi.y & 0xffff0000u),
                     __uint_as_float(vhi.z << 16), __uint_as_float(vhi.z & 0xffff0000u),
                     __uint_as_float(vhi.w << 16), __uint_as_float(vhi.w & 0xffff0000u)};
      if (dg == 1 && s == 3) {
        const int d_lo = 8 * t;
        const int d_hi = 32 + 8 * t;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 cs0 = tb[d_lo / 2 + j];
          attn::rope_pair(xl[2 * j], xl[2 * j + 1], cs0.x, cs0.y, false);
          const float2 cs1 = tb[d_hi / 2 + j];
          attn::rope_pair(xh[2 * j], xh[2 * j + 1], cs1.x, cs1.y, false);
        }
      }
      float mxl = fmaxf(fmaxf(fmaxf(fabsf(xl[0]), fabsf(xl[1])), fmaxf(fabsf(xl[2]), fabsf(xl[3]))),
                        fmaxf(fmaxf(fabsf(xl[4]), fabsf(xl[5])), fmaxf(fabsf(xl[6]), fabsf(xl[7]))));
      float mxh = fmaxf(fmaxf(fmaxf(fabsf(xh[0]), fabsf(xh[1])), fmaxf(fabsf(xh[2]), fabsf(xh[3]))),
                        fmaxf(fmaxf(fabsf(xh[4]), fabsf(xh[5])), fmaxf(fabsf(xh[6]), fabsf(xh[7]))));
      mxl = fmaxf(mxl, __shfl_xor_sync(0xffffffffu, mxl, 1));
      mxh = fmaxf(mxh, __shfl_xor_sync(0xffffffffu, mxh, 1));
      uint32_t sc16 = 0;
      asm("{.reg .b16 q; cvt.rn.satfinite.e4m3x2.f32 q, %1, %2; cvt.u32.u16 %0, q;}"
          : "=r"(sc16) : "f"(mxh * (1.f / 6.f)), "f"(mxl * (1.f / 6.f)));
      const uint32_t h2 = pa::e4m3x2_h2(sc16);
      const float2 sf = __half22float2(*reinterpret_cast<const __half2*>(&h2));
      const float invl = sf.x > 0.f ? fast_rcpf(sf.x) : 0.f;
      const float invh = sf.y > 0.f ? fast_rcpf(sf.y) : 0.f;
      qv[hh] = quant8_e2m1(xl, invl);
      qv[2 + hh] = quant8_e2m1(xh, invh);
      const uint32_t sc_lo = sc16 & 0xffu, sc_hi = (sc16 >> 8) & 0xffu;
      const uint32_t b0 = __shfl_sync(0xffffffffu, sc_lo, g * 4 + 0);
      const uint32_t b1 = __shfl_sync(0xffffffffu, sc_lo, g * 4 + 2);
      const uint32_t b2 = __shfl_sync(0xffffffffu, sc_hi, g * 4 + 0);
      const uint32_t b3 = __shfl_sync(0xffffffffu, sc_hi, g * 4 + 2);
      if ((t & 1) == hh) sc_lane = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    const int idx = ((dg * 2 + hg) * 4 + s);
    uint32_t* dst = q4_sm + idx * 128 + lane;
    dst[0] = qv[0]; dst[32] = qv[1]; dst[64] = qv[2]; dst[96] = qv[3];
    q4sc_sm[idx * 32 + lane] = sc_lane;
  }
  __syncthreads();
#pragma unroll
  for (int si = 0; si < 4; ++si) {
    const int i0 = ((dg * 2 + 0) * 4 + si);
    const uint32_t* p0 = q4_sm + i0 * 128 + lane;
    q4_0[si][0] = p0[0]; q4_0[si][1] = p0[32]; q4_0[si][2] = p0[64]; q4_0[si][3] = p0[96];
    q4sc0[si] = q4sc_sm[i0 * 32 + lane];
    const int i1 = ((dg * 2 + 1) * 4 + si);
    const uint32_t* p1 = q4_sm + i1 * 128 + lane;
    q4_1[si][0] = p1[0]; q4_1[si][1] = p1[32]; q4_1[si][2] = p1[64]; q4_1[si][3] = p1[96];
    q4sc1[si] = q4sc_sm[i1 * 32 + lane];
  }
}

__device__ __forceinline__ void qk_block32_win_fp8(const uint8_t* cod, const uint8_t* scl, int kg, int dg,
                                                   const uint32_t (&qa0)[8][4], const uint8_t (&qsc0)[8],
                                                   const uint32_t (&qa1)[8][4], const uint8_t (&qsc1)[8],
                                                   float (&acc0)[2][4], float (&acc1)[2][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    acc0[j][0] = acc0[j][1] = acc0[j][2] = acc0[j][3] = 0.f;
    acc1[j][0] = acc1[j][1] = acc1[j][2] = acc1[j][3] = 0.f;
    const int k = 16 * kg + 8 * j + g;
    const uint8_t* row = cod + k * 512;
    const uint8_t* srow = scl + k * 32 + 8 * dg;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(row + swz(k, 16 * dg + 2 * s) * 16 + 4 * t);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(row + swz(k, 16 * dg + 2 * s + 1) * 16 + 4 * t);
      const uint32_t sfb = srow[s];
      mma_e4m3_e4m3(acc0[j], qa0[s][0], qa0[s][1], qa0[s][2], qa0[s][3], b0, b1, qsc0[s], sfb);
      mma_e4m3_e4m3(acc1[j], qa1[s][0], qa1[s][1], qa1[s][2], qa1[s][3], b0, b1, qsc1[s], sfb);
    }
  }
}

__device__ __forceinline__ void qk_block32_nvf4(const uint8_t* cod, const uint8_t* scl, int kg, int dg,
                                                const uint32_t (&q4_0)[4][4], const uint32_t (&q4sc0)[4],
                                                const uint32_t (&q4_1)[4][4], const uint32_t (&q4sc1)[4],
                                                float (&acc0)[2][4], float (&acc1)[2][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    acc0[j][0] = acc0[j][1] = acc0[j][2] = acc0[j][3] = 0.f;
    acc1[j][0] = acc1[j][1] = acc1[j][2] = acc1[j][3] = 0.f;
    const int k = 16 * kg + 8 * j + g;
    const uint8_t* row = cod + k * 256;
    const uint32_t* srow = reinterpret_cast<const uint32_t*>(scl + k * 32 + 16 * dg);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(row + swz(k, 8 * dg + 2 * s) * 16 + 4 * t);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(row + swz(k, 8 * dg + 2 * s + 1) * 16 + 4 * t);
      const uint32_t sfb = srow[s];
      mma_nvf4(acc0[j], q4_0[s][0], q4_0[s][1], q4_0[s][2], q4_0[s][3], b0, b1, q4sc0[s], sfb);
      mma_nvf4(acc1[j], q4_1[s][0], q4_1[s][1], q4_1[s][2], q4_1[s][3], b0, b1, q4sc1[s], sfb);
    }
  }
}

__device__ __forceinline__ void finish_pair_f(float& x0, float& x1, int d, const float2* tb) {
  x0 = attn::bfround(x0);
  x1 = attn::bfround(x1);
  if (d >= kHead - kRope) {
    const float2 cs = tb[(d - (kHead - kRope)) >> 1];
    attn::rope_pair(x0, x1, cs.x, cs.y, true);
  }
}

template <int kOutFmt>
__global__ void __launch_bounds__(kThreads, 1) attn_p32_nvf4_kernel(PArgs a) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, kg = w >> 1, dg = w & 1, g = lane >> 2, t = lane & 3;
  float* sx = reinterpret_cast<float*>(sm + k32OffSx);
  float* red_m0 = reinterpret_cast<float*>(sm + k32OffRed);
  float* red_m1 = red_m0 + 4 * kHeads;
  float* red_l0 = red_m1 + 4 * kHeads;
  float* red_l1 = red_l0 + 4 * kHeads;
  uint16_t* ps0 = reinterpret_cast<uint16_t*>(sm + k32OffP);
  uint16_t* ps1 = ps0 + kHeads * kPS;
  const int hg_pair = (int)(blockIdx.x & 1);
  const int bx = (int)(blockIdx.x >> 1);
  const int G = (int)(gridDim.x >> 1);
  const int nrows = a.rows > bx ? (a.rows - 1 - bx) / G + 1 : 0;
  if (nrows == 0) return;
  const float scale2 = a.scale * kLog2E;

  int p_cur = __ldg(a.pos + bx);
  int p_nxt = bx + G < a.rows ? __ldg(a.pos + bx + G) : 0;
  int s_cur = a.seg_base ? __ldg(a.seg_base + bx) : 0;
  int s_nxt = (a.seg_base && bx + G < a.rows) ? __ldg(a.seg_base + bx + G) : 0;
  int c_cur = a.ckv.slot ? __ldg(a.ckv.slot + bx) : 0;
  int c_nxt = (a.ckv.slot && bx + G < a.rows) ? __ldg(a.ckv.slot + bx + G) : 0;
  issue_q32(a, sm, bx, hg_pair, p_cur, 0);
  issue_block32(a, sm, p_cur, 0, 0, s_cur, c_cur);
  if (a.kmax > 0) issue_tk32(a, sm, bx);
  pa::cp_commit();

  float o0[8][4], o1[8][4];
  float m0[2] = {-1e30f, -1e30f}, m1[2] = {-1e30f, -1e30f}, l0[2] = {0.f, 0.f}, l1[2] = {0.f, 0.f};

  // Wave 13: dg-split fused softmax (dg=0 owns s0, dg=1 owns s1; 1 bar_sync, 1 syncthreads_or, hardware MUFU.EX2)
  auto softmax_split = [&](float (&s0)[2][4], float (&s1)[2][4], const uint8_t* val, int b) {
    float s[2][4];
    {
      float* mine = sx + (w * 32 + lane) * 8;
      if (dg == 0) {
        *reinterpret_cast<float4*>(mine) = make_float4(s1[0][0], s1[0][1], s1[0][2], s1[0][3]);
        *reinterpret_cast<float4*>(mine + 4) = make_float4(s1[1][0], s1[1][1], s1[1][2], s1[1][3]);
      } else {
        *reinterpret_cast<float4*>(mine) = make_float4(s0[0][0], s0[0][1], s0[0][2], s0[0][3]);
        *reinterpret_cast<float4*>(mine + 4) = make_float4(s0[1][0], s0[1][1], s0[1][2], s0[1][3]);
      }
      pa::bar_sync(1 + kg, 64);
      const float* oth = sx + ((w ^ 1) * 32 + lane) * 8;
      const float4 u0 = *reinterpret_cast<const float4*>(oth);
      const float4 u1 = *reinterpret_cast<const float4*>(oth + 4);
      if (dg == 0) {
        s[0][0] = __fadd_rn(s0[0][0], u0.x); s[0][1] = __fadd_rn(s0[0][1], u0.y);
        s[0][2] = __fadd_rn(s0[0][2], u0.z); s[0][3] = __fadd_rn(s0[0][3], u0.w);
        s[1][0] = __fadd_rn(s0[1][0], u1.x); s[1][1] = __fadd_rn(s0[1][1], u1.y);
        s[1][2] = __fadd_rn(s0[1][2], u1.z); s[1][3] = __fadd_rn(s0[1][3], u1.w);
      } else {
        s[0][0] = __fadd_rn(s1[0][0], u0.x); s[0][1] = __fadd_rn(s1[0][1], u0.y);
        s[0][2] = __fadd_rn(s1[0][2], u0.z); s[0][3] = __fadd_rn(s1[0][3], u0.w);
        s[1][0] = __fadd_rn(s1[1][0], u1.x); s[1][1] = __fadd_rn(s1[1][1], u1.y);
        s[1][2] = __fadd_rn(s1[1][2], u1.z); s[1][3] = __fadd_rn(s1[1][3], u1.w);
      }
    }
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const bool ok = val[16 * kg + 8 * j + 2 * t + (e & 1)] != 0;
        s[j][e] = ok ? __fmul_rn(s[j][e], scale2) : -INFINITY;
        if (e < 2) mx0 = fmaxf(mx0, s[j][e]);
        else mx1 = fmaxf(mx1, s[j][e]);
      }
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
    }
    float* my_rm = dg ? red_m1 : red_m0;
    float* my_rl = dg ? red_l1 : red_l0;
    uint16_t* my_ps = dg ? ps1 : ps0;
    if (t == 0) { my_rm[kg * kHeads + g] = mx0; my_rm[kg * kHeads + g + 8] = mx1; }

    auto make_p = [&](float mm0, float mm1) {
      float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float p0 = attn::bfround(fast_exp2f(__fsub_rn(s[j][0], mm0)));
        const float p1 = attn::bfround(fast_exp2f(__fsub_rn(s[j][1], mm0)));
        const float p2 = attn::bfround(fast_exp2f(__fsub_rn(s[j][2], mm1)));
        const float p3 = attn::bfround(fast_exp2f(__fsub_rn(s[j][3], mm1)));
        sum0 = __fadd_rn(__fadd_rn(sum0, p0), p1);
        sum1 = __fadd_rn(__fadd_rn(sum1, p2), p3);
        const int col = 16 * kg + 8 * j + 2 * t;
        *reinterpret_cast<uint32_t*>(my_ps + g * kPS + col) = pa::pack_h2(p0, p1);
        *reinterpret_cast<uint32_t*>(my_ps + (g + 8) * kPS + col) = pa::pack_h2(p2, p3);
      }
#pragma unroll
      for (int x = 1; x < 4; x <<= 1) {
        sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, x));
        sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, x));
      }
      if (t == 0) { my_rl[kg * kHeads + g] = sum0; my_rl[kg * kHeads + g + 8] = sum1; }
    };

    const float cur_m0 = dg ? m0[1] : m0[0];
    const float cur_m1 = dg ? m1[1] : m1[0];
    if (b > 0) make_p(cur_m0, cur_m1);
    if (__syncthreads_or(b == 0 || mx0 > cur_m0 + kLazyLog2 || mx1 > cur_m1 + kLazyLog2)) {
      auto rescale_o = [&](const float* rm_sm, float& rm0, float& rm1, float& rl0, float& rl1, float (&oo)[8][4]) {
        float bm0 = rm_sm[g], bm1 = rm_sm[g + 8];
#pragma unroll
        for (int q = 1; q < 4; ++q) {
          bm0 = fmaxf(bm0, rm_sm[q * kHeads + g]);
          bm1 = fmaxf(bm1, rm_sm[q * kHeads + g + 8]);
        }
        const float mn0 = fmaxf(rm0, bm0), mn1 = fmaxf(rm1, bm1);
        const float al0 = fast_exp2f(__fsub_rn(rm0, mn0)), al1 = fast_exp2f(__fsub_rn(rm1, mn1));
        rl0 = __fmul_rn(rl0, al0); rl1 = __fmul_rn(rl1, al1);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          oo[n][0] = __fmul_rn(oo[n][0], al0); oo[n][1] = __fmul_rn(oo[n][1], al0);
          oo[n][2] = __fmul_rn(oo[n][2], al1); oo[n][3] = __fmul_rn(oo[n][3], al1);
        }
        rm0 = mn0; rm1 = mn1;
      };
      rescale_o(red_m0, m0[0], m1[0], l0[0], l1[0], o0);
      rescale_o(red_m1, m0[1], m1[1], l0[1], l1[1], o1);
      make_p(dg ? m0[1] : m0[0], dg ? m1[1] : m1[0]);
      __syncthreads();
    }
    l0[0] = __fadd_rn(l0[0], __fadd_rn(__fadd_rn(__fadd_rn(red_l0[g], red_l0[kHeads + g]), red_l0[2 * kHeads + g]), red_l0[3 * kHeads + g]));
    l1[0] = __fadd_rn(l1[0], __fadd_rn(__fadd_rn(__fadd_rn(red_l0[g + 8], red_l0[kHeads + g + 8]), red_l0[2 * kHeads + g + 8]), red_l0[3 * kHeads + g + 8]));
    l0[1] = __fadd_rn(l0[1], __fadd_rn(__fadd_rn(__fadd_rn(red_l1[g], red_l1[kHeads + g]), red_l1[2 * kHeads + g]), red_l1[3 * kHeads + g]));
    l1[1] = __fadd_rn(l1[1], __fadd_rn(__fadd_rn(__fadd_rn(red_l1[g + 8], red_l1[kHeads + g + 8]), red_l1[2 * kHeads + g + 8]), red_l1[3 * kHeads + g + 8]));
  };

  for (int ri = 0; ri < nrows; ++ri) {
    const int r = bx + ri * G;
    const float2* tb = reinterpret_cast<const float2*>(sm + k32OffTab + (ri & 1) * kRope * 4);
    if (ri > 0) {
      p_cur = p_nxt;
      p_nxt = r + G < a.rows ? __ldg(a.pos + r + G) : 0;
      s_cur = s_nxt;
      s_nxt = (a.seg_base && r + G < a.rows) ? __ldg(a.seg_base + r + G) : 0;
      c_cur = c_nxt;
      c_nxt = (a.ckv.slot && r + G < a.rows) ? __ldg(a.ckv.slot + r + G) : 0;
    }
    // Phase 1: exact FP8 window blocks (b = 0, 1)
    {
      uint32_t qa0[8][4], qa1[8][4];
      uint8_t qsc0[8], qsc1[8];
      const int nwin = a.nb < 2 ? a.nb : 2;
      for (int b = 0; b < nwin; ++b) {
        pa::cp_wait_all();
        __syncthreads();
        if (b == 0) {
          load_q_fp8_collab(sm, tb, kg, dg, qa0, qsc0, qa1, qsc1);
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            o0[n][0] = o0[n][1] = o0[n][2] = o0[n][3] = 0.f;
            o1[n][0] = o1[n][1] = o1[n][2] = o1[n][3] = 0.f;
          }
          m0[0] = m0[1] = m1[0] = m1[1] = -1e30f;
          l0[0] = l0[1] = l1[0] = l1[1] = 0.f;
          if (a.nb <= 2 && r + G < a.rows) {
            issue_q32(a, sm, r + G, hg_pair, p_nxt, (ri + 1) & 1);
            pa::cp_commit();
          }
        }
        const uint8_t* cod = sm + k32OffCode;
        const uint8_t* scl = sm + k32OffScl;
        const uint8_t* val = sm + k32OffValid;
        float s0[2][4], s1[2][4];
        qk_block32_win_fp8(cod, scl, kg, dg, qa0, qsc0, qa1, qsc1, s0, s1);
        softmax_split(s0, s1, val, b);
        pv_block32<true>(cod, scl, ps0, ps1, w, o0, o1);
        if (b + 1 < a.nb) {
          __syncthreads();
          issue_block32(a, sm, p_cur, b + 1, (b + 1) < 2 ? 0 : ((b + 1) & 1), s_cur, c_cur);
          pa::cp_commit();
        }
      }
    }
    // Phase 2: Blackwell native NVFP4 488-TFLOPS QK + exact FP16 PV on sparse blocks (b = 2..a.nb-1)
    if (a.nb > 2) {
      uint32_t q4_0[4][4], q4_1[4][4];
      uint32_t q4sc0[4], q4sc1[4];
      load_q_nvf4_collab(sm, tb, kg, dg, q4_0, q4sc0, q4_1, q4sc1);
      for (int b = 2; b < a.nb; ++b) {
        const int st = b & 1;
        if (b + 1 < a.nb) {
          pa::cp_wait_all();
          __syncthreads();
          issue_block32(a, sm, p_cur, b + 1, st ^ 1, s_cur, c_cur);
          pa::cp_commit();
        } else {
          pa::cp_wait_all();
          __syncthreads();
          if (r + G < a.rows) {
            issue_q32(a, sm, r + G, hg_pair, p_nxt, (ri + 1) & 1);
            pa::cp_commit();
          }
        }
        const uint8_t* cod = sm + k32OffCode + st * k32Fp4B;
        const uint8_t* scl = sm + k32OffScl + st * kSclB;
        const uint8_t* val = sm + k32OffValid + st * kBlk;
        float s0[2][4], s1[2][4];
        qk_block32_nvf4(cod, scl, kg, dg, q4_0, q4sc0, q4_1, q4sc1, s0, s1);
        softmax_split(s0, s1, val, b);
        pv_block32<false>(cod, scl, ps0, ps1, w, o0, o1);
      }
    }
    const int dbase = 64 * w + 16 * t;
    auto write_hg = [&](int qh, float (&oo)[8][4], float rl0, float rl1, float rm0, float rm1) {
      const int hg = 2 * hg_pair + qh;
      const float d0 = __fadd_rn(rl0, fast_exp2f(__fsub_rn(__fmul_rn(__ldg(a.sink + hg * kHeads + g), kLog2E), rm0)));
      const float d1 = __fadd_rn(rl1, fast_exp2f(__fsub_rn(__fmul_rn(__ldg(a.sink + hg * kHeads + g + 8), kLog2E), rm1)));
      const float inv_d0 = fast_rcpf(d0), inv_d1 = fast_rcpf(d1);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const float idd = hh ? inv_d1 : inv_d0;
        if constexpr (kOutFmt > 0) {
          float fx[16];
          float mx = 0.f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            float x0 = __fmul_rn(oo[2 * i][2 * hh], idd), x1 = __fmul_rn(oo[2 * i + 1][2 * hh], idd);
            finish_pair_f(x0, x1, dbase + 2 * i, tb);
            fx[2 * i] = x0; fx[2 * i + 1] = x1;
            mx = fmaxf(mx, fmaxf(fabsf(x0), fabsf(x1)));
            float y0 = __fmul_rn(oo[2 * i][2 * hh + 1], idd), y1 = __fmul_rn(oo[2 * i + 1][2 * hh + 1], idd);
            finish_pair_f(y0, y1, dbase + 8 + 2 * i, tb);
            fx[8 + 2 * i] = y0; fx[8 + 2 * i + 1] = y1;
            mx = fmaxf(mx, fmaxf(fabsf(y0), fabsf(y1)));
          }
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          const size_t hrow = ((size_t)r * 4 + hg) * kHeads + g + 8 * hh;
          if constexpr (kOutFmt == 2) {
            const uint32_t sb = act_scale_byte_fp4(mx);
            const float inv = __uint_as_float((254u - sb) << 23);
            const uint32_t q0 = quant8_e2m1(fx, inv);
            const uint32_t q1 = quant8_e2m1(fx + 8, inv);
            uint8_t* oq4 = reinterpret_cast<uint8_t*>(a.out);
            uint8_t* os4 = oq4 + (size_t)a.rows * (4 * kHeads * (kHead / 2));
            *reinterpret_cast<uint2*>(oq4 + hrow * (kHead / 2) + (dbase >> 1)) = make_uint2(q0, q1);
            if ((t & 1) == 0) os4[hrow * (kHead / 32) + (dbase >> 5)] = (uint8_t)sb;
          } else {
            const uint32_t sb = act_scale_byte(mx);
            const float inv = __uint_as_float((254u - sb) << 23);
            uint32_t q0 = quant4_e4m3(fx[0], fx[1], fx[2], fx[3], inv);
            uint32_t q1 = quant4_e4m3(fx[4], fx[5], fx[6], fx[7], inv);
            uint32_t q2 = quant4_e4m3(fx[8], fx[9], fx[10], fx[11], inv);
            uint32_t q3 = quant4_e4m3(fx[12], fx[13], fx[14], fx[15], inv);
            uint8_t* oq = reinterpret_cast<uint8_t*>(a.out);
            uint8_t* os = oq + (size_t)a.rows * (4 * kHeads * kHead);
            *reinterpret_cast<uint4*>(oq + hrow * kHead + dbase) = make_uint4(q0, q1, q2, q3);
            if ((t & 1) == 0) os[hrow * (kHead / 32) + (dbase >> 5)] = (uint8_t)sb;
          }
        } else {
          uint32_t wv[8];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            wv[i] = finish_pair(__fmul_rn(oo[2 * i][2 * hh], idd), __fmul_rn(oo[2 * i + 1][2 * hh], idd), dbase + 2 * i, tb);
            wv[4 + i] = finish_pair(__fmul_rn(oo[2 * i][2 * hh + 1], idd), __fmul_rn(oo[2 * i + 1][2 * hh + 1], idd),
                                    dbase + 8 + 2 * i, tb);
          }
          uint4* dst = reinterpret_cast<uint4*>(a.out + (((size_t)r * 4 + hg) * kHeads + g + 8 * hh) * kHead + dbase);
          dst[0] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
          dst[1] = make_uint4(wv[4], wv[5], wv[6], wv[7]);
        }
      }
    };
    write_hg(0, o0, l0[0], l1[0], m0[0], m1[0]);
    write_hg(1, o1, l0[1], l1[1], m0[1], m1[1]);
    if (ri + 1 < nrows) {
      __syncthreads();
      issue_block32(a, sm, p_nxt, 0, 0, s_nxt, c_nxt);
      if (a.kmax > 0) issue_tk32(a, sm, r + G);
      pa::cp_commit();
    }
  }
}

}  // namespace

void sparse_attn_p(const uint16_t* q_pre, const int* pos, int rows, const float2* table, attn::Window win,
                   attn::Compressed ckv, const int* topk, int kmax, const float* sink, uint16_t* out, cudaStream_t s,
                   int win_lo, const int* seg_base, const int* seg_lo) {
  static const int nsm = [] {
    int d, n;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    return n;
  }();
  if (kmax % kBlk || kmax > kMaxK || (kmax > 0 && !topk) || win_lo < 0) die("sparse_attn_p: kmax %d", kmax);
  if (rows <= 0) return;
  PArgs a{};
  a.q = q_pre;
  a.pos = pos;
  a.rows = rows;
  a.table = table;
  a.win = win;
  a.ckv = ckv;
  a.topk = topk;
  a.kmax = kmax;
  a.nb = 2 + kmax / kBlk;
  a.win_lo = win_lo;
  a.sink = sink;
  a.scale = (float)std::pow(512.0, -0.5);
  a.out = out;
  a.seg_base = seg_base;
  a.seg_lo = seg_lo;
  attn_p_kernel<1><<<std::min(rows, nsm), kThreads, kSmem, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

void sparse_attn_dp_p(const uint16_t* q_pre, const int* pos, int rows, const float2* table, attn::Window win,
                      attn::Compressed ckv, const int* topk, int kmax, const float* sink, uint16_t* out,
                      cudaStream_t s, int win_lo, const int* seg_base) {
  static const int nsm = [] {
    int d, n;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    return n;
  }();
  static const int sched = [] {
    const char* e = std::getenv("DSGB10_PF_DP_SCHED");
    return e ? std::atoi(e) : 0;
  }();
  if (kmax % kBlk || kmax > kMaxK || (kmax > 0 && !topk) || win_lo < 0) die("sparse_attn_dp_p: kmax %d", kmax);
  if (rows <= 0) return;
  PArgs a{};
  a.q = q_pre;
  a.pos = pos;
  a.rows = rows;
  a.table = table;
  a.win = win;
  a.ckv = ckv;
  a.topk = topk;
  a.kmax = kmax;
  a.nb = 2 + kmax / kBlk;
  a.win_lo = win_lo;
  a.sink = sink;
  a.scale = (float)std::pow(512.0, -0.5);
  a.out = out;
  a.seg_base = seg_base;
  if (sched == 1 && rows > 1) {
    attn_p_kernel<4><<<dim3(4, rows), kThreads, kSmem, s>>>(a);
  } else {
    const int rg = std::min(rows, std::max(1, nsm / 4));
    attn_p_kernel<4><<<rg * 4, kThreads, kSmem, s>>>(a);
  }
  CUDA_CHECK(cudaGetLastError());
}

void sparse_attn_dp32_p(const uint16_t* q_pre, const int* pos, int rows, const float2* table, attn::Window win,
                        attn::Compressed ckv, const int* topk, int kmax, const float* sink, uint16_t* out,
                        cudaStream_t s, int win_lo, int out_fmt, const int* seg_base) {
  static const int nsm = [] {
    int d, n;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p32_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, k32Smem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p32_nvf4_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, k32Smem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p32_nvf4_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, k32Smem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p32_nvf4_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, k32Smem));
    return n;
  }();
  static const int mode = [] {
    const char* e = std::getenv("DSGB10_PF_ATTN32");
    return e ? std::atoi(e) : 1;
  }();
  if (kmax % kBlk || kmax > kMaxK || (kmax > 0 && !topk) || win_lo < 0) die("sparse_attn_dp32_p: kmax %d", kmax);
  if (rows <= 0) return;
  PArgs a{};
  a.q = q_pre;
  a.pos = pos;
  a.rows = rows;
  a.table = table;
  a.win = win;
  a.ckv = ckv;
  a.topk = topk;
  a.kmax = kmax;
  a.nb = 2 + kmax / kBlk;
  a.win_lo = win_lo;
  a.sink = sink;
  a.scale = (float)std::pow(512.0, -0.5);
  a.out = out;
  a.seg_base = seg_base;
  const int rg = std::min(rows, std::max(1, nsm / 2));
  if (out_fmt == 2)
    attn_p32_nvf4_kernel<2><<<rg * 2, kThreads, k32Smem, s>>>(a);
  else if (out_fmt == 1)
    attn_p32_nvf4_kernel<1><<<rg * 2, kThreads, k32Smem, s>>>(a);
  else if (mode >= 3)
    attn_p32_nvf4_kernel<0><<<rg * 2, kThreads, k32Smem, s>>>(a);
  else
    attn_p32_kernel<<<rg * 2, kThreads, k32Smem, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace dsk
