// The step's sampling fused with its collective (ops.h sample). One block per row: the producer half
// reduces this rank's 32320 logits of the row to a RowCand, the consumer half picks the token from the
// four RowCands in rank order, so every rank picks the same one.
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cmath>

#include "attn/launch.h"
#include "comm/ring_dev.cuh"
#include "common/check.h"
#include "model/ops.h"
#include "model/spec_batch.h"

namespace model::ops {
namespace {

constexpr int kThreads = 1024;
constexpr int kVec = kVocabPart / 4;  // float4 per row
static_assert(kVocabPart % 4 == 0, "vocab part");

struct RowCand {   // one rank's view of one row
  float m;         // max logit
  int32_t mi;      // its lowest id
  float z;         // sum of exp((l - m) / T') over the rank's logits (T' = T, or 1 when greedy)
  float gv;        // Gumbel winner: l / T + g
  int32_t gi;
  float gl;        // its logit
  float t;         // every logit left out of the candidates is <= t (-inf: none)
  int32_t n;       // candidates
  float v[kCand];  // their logits, descending (ties: ascending id)
  int32_t id[kCand];
  float dl;        // c1fast: the logit of row b + 1's draft when this rank holds its id (-inf: not here)
  int32_t pad_[3];
};
static_assert(sizeof(RowCand) % 16 == 0, "RowCand");
constexpr int kHdr = 16;  // rank 0's control word, padded
// a rank's contribution: the control word and a RowCand per block (RB = sample's max_rows: kLowRows or kMaxRows)
template <int RB>
constexpr uint32_t kBytes = kHdr + RB * sizeof(RowCand);
constexpr int kChunks = sizeof(RowCand) / 16;

__device__ __forceinline__ void wait_prev() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

using model::ops::mix64;
using model::ops::gumbel_noise;
__device__ __forceinline__ float unit(uint64_t h) { return model::ops::unit_f32(h); }

__device__ __forceinline__ bool better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

// Block reductions (fixed order, the result in every thread).
__device__ void block_argmax(float& v, int& i, float* sv, int* si) {
  for (int o = 16; o; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, i, o);
    if (better(ov, oi, v, i)) v = ov, i = oi;
  }
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sv[w] = v, si[w] = i;
  __syncthreads();
  v = sv[0], i = si[0];
  for (int k = 1; k < nw; ++k)
    if (better(sv[k], si[k], v, i)) v = sv[k], i = si[k];
  __syncthreads();
}
__device__ float block_sum(float v, float* sv) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sv[w] = v;
  __syncthreads();
  float s = sv[0];
  for (int k = 1; k < nw; ++k) s += sv[k];
  __syncthreads();
  return s;
}
__device__ float block_max(float v, float* sv) {
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sv[w] = v;
  __syncthreads();
  float s = sv[0];
  for (int k = 1; k < nw; ++k) s = fmaxf(s, sv[k]);
  __syncthreads();
  return s;
}

// Candidate bins: a logit l falls in bin floor((m - l) * 4) when that is below 256 (within 64 of the max).
__device__ __forceinline__ int bin_of(float m, float l) {
  const float d = (m - l) * 4.f;
  return d < 256.f ? (int)d : 256;
}

// RB rows (the step's at most RB): the instance of kLowRows is the kernel of before B4, launch and bytes alike,
// the one of kDecodeRows serves steps of 9..16 rows; both a block per row (G = RB). wide64: kMaxRows rows in G = 16
// blocks (a kernel that waits must have every block resident), block g taking rows g, g + 16, .. in turn, each row
// by the same arithmetic.
template <int RB>
constexpr int sample_grid() { return RB <= 16 ? RB : (RB % 32 == 0 ? 32 : 16); }
constexpr int kRepRing = 2048;
__device__ int32_t g_rep_tok[kMaxUnits][kRepRing];
__device__ int32_t g_rep_pos[kMaxUnits][kRepRing];
__device__ int32_t g_rep_start[kMaxUnits];
__device__ int32_t g_rep_end[kMaxUnits];
__device__ uint8_t g_rep_init[kMaxUnits];

template <int RB>
__global__ void __launch_bounds__(kThreads) k_sample(comm::DevChannel ch, const float* logits, int vocab0,
                                                     const StepIn* in, const uint64_t* ctl, SampleOut* outs,
                                                     int32_t* fb, uint32_t* counter, SpecState* ss, float relax,
                                                     float lpmin, float relax_maxt, float relax_tgap, int norep,
                                                     float relax_b, float lpmin_b, int32_t* dsml_state,
                                                     bool dsml_guard, bool think_guard, float think_gap,
                                                     float think_lpmin) {
  __shared__ float sv[32];
  __shared__ int si[32];
  __shared__ int hist[257];
  __shared__ int s_n, s_b;
  __shared__ float s_gl;
  __shared__ float cv[kCand];
  __shared__ int ci[kCand];
  constexpr int G = sample_grid<RB>(), PER = RB / G;
  __shared__ __align__(16) RowCand all[PER][kRanks];
  __shared__ float uv[kRanks * kCand];
  __shared__ int ui[kRanks * kCand];
  __shared__ uint64_t s_ctl, s_ctl_hi;

  wait_prev();
  const int t = threadIdx.x;
  const int R = in->rows;
  const uint64_t s = comm::next_seq(ch);
  uint8_t* sb = comm::send_buf(ch, s);
  if (blockIdx.x == 0 && t == 0) {
    const uint64_t c0 = ch.rank == 0 ? *reinterpret_cast<const volatile uint64_t*>(ctl) : 0ull;
    const uint64_t c1 = ch.rank == 0 ? *reinterpret_cast<const volatile uint64_t*>(ctl + 1) : 0ull;
    *reinterpret_cast<uint4*>(sb) = make_uint4((uint32_t)c0, (uint32_t)(c0 >> 32), (uint32_t)c1, (uint32_t)(c1 >> 32));
  }
#define ROW_PARAMS                                                                                          \
  const StepSamp sp = in->samp[min(max(b < R ? in->sess[b] : 0, 0), kMaxSess - 1)]; /* row b's session's */ \
  const float T = sp.temperature;                                                                           \
  const bool greedy = !(T > 0.f);                                                                           \
  const float invT = greedy ? 1.f : 1.f / T;                                                                \
  const int top_k = sp.top_k > 0 ? (sp.top_k & (kSampExact - 1)) : 0; /* couple+exact: flag bits are not top-k */ \
  const bool gum = !greedy && sp.top_k > 0 && (sp.top_k & kSampGumbel) != 0;                                \
  const bool force_exact = sp.top_k > 0 && (sp.top_k & kSampExact) != 0;                                    \
  const bool trunc = !greedy && (top_k > 0 || sp.top_p < 1.f);                                              \
  const int n_top = min(max(sp.n_top, 0), kTopLogprobs);                                                    \
  const bool cand = trunc || n_top > 0;                                                                     \
  const int pos = in->pos[b];                                                                               \
  (void)n_top, (void)cand, (void)pos, (void)trunc, (void)gum, (void)top_k, (void)force_exact;
  for (int j = 0; j < PER; ++j) {
  const int b = blockIdx.x + j * G;
  ROW_PARAMS
  RowCand* mine = reinterpret_cast<RowCand*>(sb + kHdr) + b;
  if (b < R) {
    const float4* l4 = reinterpret_cast<const float4*>(logits + (size_t)b * kVocabPart);
    // the max and its lowest id; ids ascend within a thread (vector i covers ids 4i .. 4i + 3)
    float m = -INFINITY;
    int mi = INT_MAX;
    for (int i = t; i < kVec; i += kThreads) {
      const float4 q = l4[i];
      const float e[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int c = 0; c < 4; ++c)
        if (e[c] > m) m = e[c], mi = vocab0 + 4 * i + c;
    }
    block_argmax(m, mi, sv, si);
    // partition sum, and the Gumbel-max winner (noise hashed from the seed, position and id)
    float z = 0.f, gv = -INFINITY, gl = 0.f;
    int gi = INT_MAX;
    const uint64_t base = mix64(sp.seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
    for (int i = t; i < kVec; i += kThreads) {
      const float4 q = l4[i];
      const float e[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        if (e[c] > -INFINITY) z += expf((e[c] - m) * invT);
        if (!greedy) {
          const int id = vocab0 + 4 * i + c;
          const float g = e[c] > -INFINITY
                              ? (e[c] * invT + gumbel_noise(mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull)))
                              : -INFINITY;
          if (g > gv) gv = g, gi = id, gl = e[c];
        }
      }
    }
    z = block_sum(z, sv);
    if (!greedy) {
      const int my = gi;
      const float myl = gl;
      block_argmax(gv, gi, sv, si);
      if (my == gi) s_gl = myl;
    }
    // candidates: the logits of the best bins that together hold at most kCand
    float tcut = -INFINITY;
    int nc = 0;
    if (cand) {
      for (int k = t; k < 257; k += kThreads) hist[k] = 0;
      if (t == 0) s_n = 0;
      __syncthreads();
      for (int i0 = 0; i0 < kVec; i0 += kThreads) {  // whole warps in step (__match_any_sync)
        const int i = i0 + t;
        const float4 q = i < kVec ? l4[i] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        const float e[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int k = bin_of(m, e[c]);
          // warp-aggregated: one atomic per distinct bin of the warp
          const unsigned peers = __match_any_sync(0xffffffffu, k);
          if (k < 256 && (t & 31) == __ffs(peers) - 1) atomicAdd(&hist[k], __popc(peers));
        }
      }
      __syncthreads();
      if (t == 0) {
        int cum = 0, last = -1;
        for (int k = 0; k < 256 && cum + hist[k] <= kCand; ++k) cum += hist[k], last = k;
        s_b = last;
      }
      __syncthreads();
      const int last = s_b;
      float ex = -INFINITY;
      for (int i = t; i < kVec; i += kThreads) {
        const float4 q = l4[i];
        const float e[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          if (bin_of(m, e[c]) <= last) {
            const int k = atomicAdd(&s_n, 1);
            cv[k] = e[c];
            ci[k] = vocab0 + 4 * i + c;
          } else {
            ex = fmaxf(ex, e[c]);
          }
        }
      }
      tcut = block_max(ex, sv);  // its barriers also publish cv, ci, s_n
      nc = s_n;
      if (t < nc) {  // sort by counting: rank = the candidates that come before
        const float v = cv[t];
        const int id = ci[t];
        int rk = 0;
        for (int k = 0; k < nc; ++k) rk += better(cv[k], ci[k], v, id);
        mine->v[rk] = v;
        mine->id[rk] = id;
      }
    }
    __syncthreads();
    if (t == 0) {
      float dl = -INFINITY;
      const bool is_batch = in->sbatch != 0;
      const float eff_relax = is_batch ? relax_b : relax;
      const bool relax_row = !force_exact && eff_relax > 0.f && (greedy || (relax_maxt > 0.f && T <= relax_maxt));
      const bool has_next_draft = b + 1 < R && (!is_batch || in->sess[b + 1] == in->sess[b]);
      if (relax_row && ss && in->spec == kSpecVerify && has_next_draft) {
        const int d = in->tokens[b + 1];
        if (d >= vocab0 && d < vocab0 + kVocabPart) dl = logits[(size_t)b * kVocabPart + (d - vocab0)];
      }
      mine->dl = dl;
      mine->m = m, mine->mi = mi, mine->z = z;
      mine->gv = gv, mine->gi = gi, mine->gl = greedy ? 0.f : s_gl;
      mine->t = tcut, mine->n = nc;
    }
  } else if (t == 0) {
    mine->m = -INFINITY, mine->mi = INT_MAX, mine->z = 0.f;
    mine->gv = -INFINITY, mine->gi = INT_MAX, mine->gl = 0.f;
    mine->t = -INFINITY, mine->n = 0;
    mine->dl = -INFINITY;
  }
  if (PER > 1) __syncthreads();  // wide64: the block's shared memory serves the next row
  }
  comm::post_grid(ch, s, kBytes<RB>);
  comm::wait_all(ch, s);
  for (int j = 0; j < PER; ++j) {
    const int b = blockIdx.x + j * G;
    if (b < R)
      for (int k = t; k < kRanks * kChunks; k += kThreads) {
        const int r = k / kChunks, c = k % kChunks;
        reinterpret_cast<uint4*>(&all[j][r])[c] =
            comm::ld_cv16(comm::src(ch, s, r) + kHdr + (size_t)b * sizeof(RowCand) + 16 * c);
      }
  }
  if (t == 0) {
    const uint4 hv = comm::ld_cv16(comm::src(ch, s, 0));
    s_ctl = (uint64_t)hv.x | ((uint64_t)hv.y << 32);
    s_ctl_hi = (uint64_t)hv.z | ((uint64_t)hv.w << 32);
  }
  comm::finish_grid(ch, s);  // starts with a barrier: the copies above are done

  SampleOut& o = outs[in->step % kOutSlots];
  for (int j = 0; j < PER; ++j) {
  const int b = blockIdx.x + j * G;
  ROW_PARAMS
  const RowCand* all_ = all[j];
  if (b < R) {
    // the union of the candidates, sorted (thread k: candidate k)
    int nu = 0;
    float tx = -INFINITY;
    if (cand) {
      int off[kRanks + 1];
      off[0] = 0;
      for (int r = 0; r < kRanks; ++r) off[r + 1] = off[r] + all_[r].n, tx = fmaxf(tx, all_[r].t);
      nu = off[kRanks];
      if (t < nu) {
        int r = 0;
        while (t >= off[r + 1]) ++r;
        const float v = all_[r].v[t - off[r]];
        const int id = all_[r].id[t - off[r]];
        int rk = 0;
        for (int q = 0; q < kRanks; ++q)
          for (int j = 0; j < all_[q].n; ++j) rk += better(all_[q].v[j], all_[q].id[j], v, id);
        uv[rk] = v;
        ui[rk] = id;
      }
      __syncthreads();
    }
    if (t == 0) {
      float M = -INFINITY;
      int Mi = INT_MAX;
      for (int r = 0; r < kRanks; ++r)
        if (better(all_[r].m, all_[r].mi, M, Mi)) M = all_[r].m, Mi = all_[r].mi;
      float Z = 0.f;
      for (int r = 0; r < kRanks; ++r)
        if (all_[r].z > 0.f) Z += all_[r].z * expf((all_[r].m - M) * invT);
      const float logZ = M * invT + logf(Z);
      int tok = Mi;
      float val = M, lp = M * invT - logZ;
      uint32_t fl = 0;
      if (!greedy && (!trunc || nu == 0)) {  // Gumbel-max over the whole vocabulary
        float g = -INFINITY, gl = 0.f;
        int gi = INT_MAX;
        for (int r = 0; r < kRanks; ++r)
          if (better(all_[r].gv, all_[r].gi, g, gi)) g = all_[r].gv, gi = all_[r].gi, gl = all_[r].gl;
        tok = gi, val = g, lp = gl * invT - logZ;
        if (trunc) fl |= kSampApprox;
      } else if (trunc) {  // temperature -> top-k -> top-p over the union, one uniform from (seed, position)
        int exact = 0;
        while (exact < nu && uv[exact] > tx) ++exact;
        int K = nu;
        if (top_k > 0 && top_k < K) K = top_k;
        float lz = logZ;
        if (top_k > 0) {  // renormalised over the top k
          float zz = 0.f;
          for (int i = 0; i < K; ++i) zz += expf((uv[i] - uv[0]) * invT);
          lz = uv[0] * invT + logf(zz);
        }
        int keep = K;
        float cum = 0.f;
        for (int i = 0; i < K; ++i) {
          cum += expf(uv[i] * invT - lz);
          if (cum >= sp.top_p) {
            keep = i + 1;
            break;
          }
        }
        if (keep > exact) fl |= kSampApprox;
        int pick = keep - 1;
        if (gum) {
          // couple: the Gumbel-max winner among the kept tokens uv[0 .. keep): token i wins with probability
          // exp(uv[i] / T) / sum over the kept, which is what the walk below draws. The noise is the untruncated
          // sampler's g(seed, position, id), so a draft row and the row that verifies it see the same noise.
          const uint64_t base = mix64(sp.seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
          float bg = -INFINITY;
          int bid = INT_MAX;
          for (int i = 0; i < keep; ++i) {
            const float g = uv[i] * invT + gumbel_noise(mix64(base + (uint64_t)ui[i] * 0xD1B54A32D192ED03ull));
            if (better(g, ui[i], bg, bid)) bg = g, bid = ui[i], pick = i;
          }
        } else {
          float tot = 0.f;
          for (int i = 0; i < keep; ++i) tot += expf(uv[i] * invT - lz);
          const float target = unit(mix64(mix64(sp.seed ^ 0x5851F42D4C957F2Dull) + (uint64_t)(uint32_t)pos)) * tot;
          float acc = 0.f;
          for (int i = 0; i < keep; ++i) {
            acc += expf(uv[i] * invT - lz);
            if (acc > target) {
              pick = i;
              break;
            }
          }
        }
        tok = ui[pick], val = uv[pick], lp = uv[pick] * invT - logZ;
      }
      // c1fast + Wave 7A-2 (DSGB10_RELAX / DSGB10_RELAX_BATCH, lossy): row b + 1's draft becomes row b's
      // token when within the relax floor and passing the per-slot NOREP trigram + bigram-32 guard
      const bool is_batch = in->sbatch != 0;
      const float eff_relax = is_batch ? relax_b : relax;
      const float eff_lpmin = is_batch ? lpmin_b : lpmin;
      const bool relax_row = !force_exact && eff_relax > 0.f && (greedy || (relax_maxt > 0.f && T <= relax_maxt));
      const bool has_next_draft = b + 1 < R && (!is_batch || in->sess[b + 1] == in->sess[b]);
      if (relax_row && has_next_draft && (!greedy || tok == Mi)) {
        float D = -INFINITY;
        for (int r = 0; r < kRanks; ++r) D = fmaxf(D, all_[r].dl);
        const bool pass_floor = (greedy || !(relax_tgap > 0.f)) ? (D * invT - logZ >= eff_lpmin) : (M - D <= relax_tgap);
        if (D > -INFINITY && M - D <= eff_relax && pass_floor) {
          const int d = in->tokens[b + 1];
          // Never relax-accept or override control/special tokens (BOS/EOS, <think>, </think>, ｜DSML｜, etc.),
          // and never relax once a session enters a DSML tool-call block (128825 = ｜DSML｜).
          const bool special_tok = (d <= 1 || d >= 128799 || tok <= 1 || tok >= 128799);
          bool in_dsml = false;
          bool in_think = false;
          if (!special_tok && d != tok && dsml_state && (dsml_guard || think_guard)) {
            const int my_sess = in->sess[b];
            int r0 = is_batch ? b : 0;
            if (is_batch) {
              while (r0 > 0 && in->sess[r0 - 1] == my_sess) --r0;
            }
            const int u0 = min(max(in->slot[r0], 0), kMaxUnits - 1);
            if (dsml_guard) {
              const int dp = dsml_state[u0];
              if (dp >= 0 && dp == in->pos[r0] && dsml_state[kMaxUnits + u0] == in->tokens[r0]) {
                in_dsml = true;
              } else {
                for (int j = r0; j <= b; ++j) {
                  if (in->tokens[j] == 128825) { in_dsml = true; break; }
                }
              }
            }
            if (!in_dsml && think_guard) {
              const int tp = dsml_state[2 * kMaxUnits + u0];
              bool th = (tp >= 0 && tp == in->pos[r0] && dsml_state[3 * kMaxUnits + u0] == in->tokens[r0]);
              for (int j = r0; j <= b; ++j) {
                const int tj = in->tokens[j];
                if (tj == 128821) th = true;
                else if (tj == 128822 || tj == 1) th = false;
              }
              in_think = th;
            }
          }
          const bool think_ok = !in_think || (think_gap > 0.f && (M - D <= think_gap) && (D * invT - logZ >= think_lpmin));
          if (d != tok && !special_tok && !in_dsml && think_ok) {
            bool rep = false;
            if (norep > 0) {
              const int u = min(max(in->slot[b], 0), kMaxUnits - 1);
              const int my_sess = in->sess[b];
              const int prev = in->tokens[b];
              const int p_cur = in->pos[b];
              int r0 = 0;
              if (is_batch) {
                r0 = b;
                while (r0 > 0 && in->sess[r0 - 1] == my_sess) --r0;
              }
              const int p_sess0 = in->pos[r0];
              const int rep_end = g_rep_init[u] ? g_rep_end[u] : -1;
              const int rep_start = g_rep_start[u];
              const bool hist_ok = p_sess0 == rep_end && g_rep_tok[u][p_sess0 & (kRepRing - 1)] == in->tokens[r0];
              int prev2 = -1;
              if (b > r0) {
                prev2 = in->tokens[b - 1];
              } else if (hist_ok && p_cur - 1 >= rep_start) {
                const int i1 = (p_cur - 1) & (kRepRing - 1);
                if (g_rep_pos[u][i1] == p_cur - 1) prev2 = g_rep_tok[u][i1];
              }
              if (d == prev && prev == prev2) rep = true;
              if (!rep && hist_ok) {
                const int win = min(norep, kRepRing - 2);
                const int lo = max(rep_start + 2, p_cur - win);
                const int lo_bi = max(rep_start + 1, p_cur - 32);
                for (int p = lo; p <= rep_end; ++p) {
                  const int i0 = p & (kRepRing - 1);
                  if (g_rep_pos[u][i0] == p && g_rep_tok[u][i0] == d) {
                    const int i1 = (p - 1) & (kRepRing - 1);
                    if (g_rep_pos[u][i1] == p - 1 && g_rep_tok[u][i1] == prev) {
                      if (p >= lo_bi) { rep = true; break; }
                      const int i2 = (p - 2) & (kRepRing - 1);
                      if (prev2 >= 0 && g_rep_pos[u][i2] == p - 2 && g_rep_tok[u][i2] == prev2) { rep = true; break; }
                    }
                  }
                }
              }
              if (!rep) {
                for (int j = r0; j < b; ++j) {
                  if (in->tokens[j] == prev && in->tokens[j + 1] == d) { rep = true; break; }
                }
              }
            }
            if (!rep) tok = d, val = D, lp = D * invT - logZ;
          }
        }
      }
      o.row[b] = SampleRow{tok, lp, val, fl};
      fb[b] = tok;
      for (int i = 0; i < n_top; ++i) {
        o.top_id[b][i] = i < nu ? ui[i] : -1;
        o.top_lp[b][i] = i < nu ? uv[i] * invT - logZ : -INFINITY;
      }
    }
  }
  if (PER > 1) __syncthreads();
  }
#undef ROW_PARAMS
  // the last block to finish publishes the step
  __threadfence_system();
  __syncthreads();
  if (t == 0 && atomicAdd(counter, 1u) == gridDim.x - 1) {
    *counter = 0;
    __threadfence_system();
    o.ctl = s_ctl;
    o.ctl_hi = s_ctl_hi;
    int nt = 0;  // the most of any session's
    for (int i = 0; i < min(in->nsess, kMaxSess); ++i) nt = max(nt, min(max(in->samp[i].n_top, 0), kTopLogprobs));
    o.n_top = nt;
    const int spec = ss ? in->spec : kSpecOff;
    if (spec == kSpecOff) {
      if (dsml_state) {
        const volatile int32_t* vfb0 = fb;
        for (int r = 0; r < R; ++r) {
          const int u = min(max(in->slot[r], 0), kMaxUnits - 1);
          const int p0 = in->pos[r];
          const int t_out = vfb0[r];
          const bool was = (dsml_state[u] >= 0 && dsml_state[u] == p0 && dsml_state[kMaxUnits + u] == in->tokens[r]);
          const bool saw = (in->tokens[r] == 128825 || t_out == 128825);
          if ((was || saw) && t_out != 1) {
            dsml_state[u] = p0 + 1;
            dsml_state[kMaxUnits + u] = t_out;
          } else if (was || t_out == 1) {
            dsml_state[u] = -1;
          }
          bool th = (dsml_state[2 * kMaxUnits + u] >= 0 && dsml_state[2 * kMaxUnits + u] == p0 &&
                     dsml_state[3 * kMaxUnits + u] == in->tokens[r]);
          if (in->tokens[r] == 128821) th = true;
          else if (in->tokens[r] == 128822 || in->tokens[r] == 1) th = false;
          if (t_out == 128821) th = true;
          else if (t_out == 128822 || t_out == 1) th = false;
          if (th) {
            dsml_state[2 * kMaxUnits + u] = p0 + 1;
            dsml_state[3 * kMaxUnits + u] = t_out;
          } else {
            dsml_state[2 * kMaxUnits + u] = -1;
          }
        }
      }
      o.rows = R;
      __threadfence_system();
      st_release_sys_u32(&o.seq, in->step + 1);
      return;
    }
    const volatile int32_t* vfb = fb;
    if (in->sbatch) {
      // A batch spec step (docs/batching.md, B3): the verdict per entry over its own rows, each by exactly the
      // one-session rule below (spec_batch.h; no row reads another entry's). Entry k's rows are consecutive,
      // sess[r] = k; the step is published after the entries' draft passes (spec.cu, k_spec_publish_batch).
      SpecVerdict v[kMaxSess];
      spec_batch_verdicts(*in, vfb, spec == kSpecVerify, v);
      for (int k = 0; k < kMaxSess; ++k) {
        o.sess_row0[k] = v[k].row0, o.sess_step_rows[k] = v[k].step_rows, o.sess_rows[k] = v[k].rows;
        o.sess_pos0[k] = v[k].pos0;
        o.next_srows[k] = 0, o.next_spos0[k] = 0;
        if (!v[k].step_rows) continue;
        ss[k].count = v[k].rows;
        ss[k].pos0 = v[k].pos0;
        ss[k].bonus = in->force >= 0 ? in->force : v[k].bonus;
        if (norep > 0) {
          const int u = min(max(in->sess_slot[k], 0), kMaxUnits - 1);
          const int p0 = v[k].pos0;
          const int r0 = v[k].row0;
          const int nk = v[k].rows - 1;
          if (!g_rep_init[u] || p0 != g_rep_end[u] || g_rep_tok[u][p0 & (kRepRing - 1)] != in->tokens[r0]) {
            g_rep_start[u] = p0;
            g_rep_tok[u][p0 & (kRepRing - 1)] = in->tokens[r0];
            g_rep_pos[u][p0 & (kRepRing - 1)] = p0;
            g_rep_init[u] = 1;
          }
          for (int j = 0; j <= nk; ++j) {
            const int pj = p0 + 1 + j;
            g_rep_tok[u][pj & (kRepRing - 1)] = vfb[r0 + j];
            g_rep_pos[u][pj & (kRepRing - 1)] = pj;
          }
          g_rep_end[u] = p0 + nk + 1;
        }
        if (dsml_state) {
          const int u = min(max(in->sess_slot[k], 0), kMaxUnits - 1);
          const int p0 = v[k].pos0;
          const int r0 = v[k].row0;
          const int nk = v[k].rows - 1;
          const bool was = (dsml_state[u] >= 0 && dsml_state[u] == p0 && dsml_state[kMaxUnits + u] == in->tokens[r0]);
          bool saw_dsml = false, saw_eos = false;
          for (int j = 0; j <= nk; ++j) {
            if (in->tokens[r0 + j] == 128825 || vfb[r0 + j] == 128825) saw_dsml = true;
            if (vfb[r0 + j] == 1) saw_eos = true;
          }
          if ((was || saw_dsml) && !saw_eos) {
            dsml_state[u] = p0 + nk + 1;
            dsml_state[kMaxUnits + u] = vfb[r0 + nk];
          } else if (was || saw_eos) {
            dsml_state[u] = -1;
          }
          bool th = (dsml_state[2 * kMaxUnits + u] >= 0 && dsml_state[2 * kMaxUnits + u] == p0 &&
                     dsml_state[3 * kMaxUnits + u] == in->tokens[r0]);
          for (int j = 0; j <= nk; ++j) {
            const int tin = in->tokens[r0 + j], tout = vfb[r0 + j];
            if (tin == 128821) th = true;
            else if (tin == 128822 || tin == 1) th = false;
            if (tout == 128821) th = true;
            else if (tout == 128822 || tout == 1) th = false;
          }
          if (th) {
            dsml_state[2 * kMaxUnits + u] = p0 + nk + 1;
            dsml_state[3 * kMaxUnits + u] = vfb[r0 + nk];
          } else {
            dsml_state[2 * kMaxUnits + u] = -1;
          }
        }
      }
      o.rows = R;
      o.pos0 = in->pos[0];
      o.step_rows = R;
      return;
    }
    // A spec step's final rows: a verify step's up to the first draft that is not the sample of the row
    // before it (row[] then holds exactly the tokens it emits), and the token after them. Published
    // after the draft pass (spec.cu).
    int n = R - 1;
    if (spec == kSpecVerify) {
      n = 0;
      while (n < R - 1 && vfb[n] == in->tokens[n + 1]) ++n;
    }
    if (norep > 0) {
      const int u = min(max(in->slot[0], 0), kMaxUnits - 1);
      const int p0 = in->pos[0];
      if (!g_rep_init[u] || p0 != g_rep_end[u] || g_rep_tok[u][p0 & (kRepRing - 1)] != in->tokens[0]) {
        g_rep_start[u] = p0;
        g_rep_tok[u][p0 & (kRepRing - 1)] = in->tokens[0];
        g_rep_pos[u][p0 & (kRepRing - 1)] = p0;
        g_rep_init[u] = 1;
      }
      for (int j = 0; j <= n; ++j) {
        const int pj = p0 + 1 + j;
        g_rep_tok[u][pj & (kRepRing - 1)] = vfb[j];
        g_rep_pos[u][pj & (kRepRing - 1)] = pj;
      }
      g_rep_end[u] = p0 + n + 1;
    }
    if (dsml_state) {
      const int u = min(max(in->slot[0], 0), kMaxUnits - 1);
      const int p0 = in->pos[0];
      const bool was = (dsml_state[u] >= 0 && dsml_state[u] == p0 && dsml_state[kMaxUnits + u] == in->tokens[0]);
      bool saw_dsml = false, saw_eos = false;
      for (int j = 0; j <= n; ++j) {
        if (in->tokens[j] == 128825 || vfb[j] == 128825) saw_dsml = true;
        if (vfb[j] == 1) saw_eos = true;
      }
      if ((was || saw_dsml) && !saw_eos) {
        dsml_state[u] = p0 + n + 1;
        dsml_state[kMaxUnits + u] = vfb[n];
      } else if (was || saw_eos) {
        dsml_state[u] = -1;
      }
      bool th = (dsml_state[2 * kMaxUnits + u] >= 0 && dsml_state[2 * kMaxUnits + u] == p0 &&
                 dsml_state[3 * kMaxUnits + u] == in->tokens[0]);
      for (int j = 0; j <= n; ++j) {
        const int tin = in->tokens[j], tout = vfb[j];
        if (tin == 128821) th = true;
        else if (tin == 128822 || tin == 1) th = false;
        if (tout == 128821) th = true;
        else if (tout == 128822 || tout == 1) th = false;
      }
      if (th) {
        dsml_state[2 * kMaxUnits + u] = p0 + n + 1;
        dsml_state[3 * kMaxUnits + u] = vfb[n];
      } else {
        dsml_state[2 * kMaxUnits + u] = -1;
      }
    }
    o.rows = n + 1;
    o.pos0 = in->pos[0];
    o.step_rows = R;
    ss->count = n + 1;
    ss->pos0 = in->pos[0];
    ss->bonus = in->force >= 0 ? in->force : vfb[n];
  }
}

}  // namespace

__global__ void k_stamp_nohead(const StepIn* in, SampleOut* outs) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  SampleOut& o = outs[in->step % kOutSlots];
  o.rows = in->rows;
  o.ctl = 0;
  o.ctl_hi = 0;
  o.n_top = 0;
  __threadfence_system();
  st_release_sys_u32(&o.seq, in->step + 1);
}

void stamp_nohead(const StepIn* in, SampleOut* outs, cudaStream_t s) {
  k_stamp_nohead<<<1, 1, 0, s>>>(in, outs);
  CUDA_CHECK(cudaGetLastError());
}

void sample(const comm::DevChannel& ch, const float* logits, int vocab0, const StepIn* in, const uint64_t* ctl,
            SampleOut* outs, int32_t* fb, uint32_t* counter, cudaStream_t s, SpecState* ss, int max_rows,
            int32_t* dsml_state) {
  static const bool dsml_exact = [] {
    const char* e = getenv("DSGB10_DSML_EXACT");
    return !e || atoi(e) != 0;
  }();
  static const int think_exact_mask = [] {
    const char* e = getenv("DSGB10_THINK_EXACT");
    int v = e ? atoi(e) : 1;
    if (v) fprintf(stderr, "sample: DSGB10_THINK_EXACT=%d (exact/tight sampling inside <think>...</think>)\n", v);
    return v;
  }();
  static const float think_lpmin = [] {
    const char* e = getenv("DSGB10_THINK_RELAX_P");
    return (e && atof(e) > 0.) ? (float)log(atof(e)) : 1.f;
  }();
  static const float think_gap = [] {
    const char* e = getenv("DSGB10_THINK_RELAX_GAP");
    if (e && atof(e) > 0.) return (float)atof(e);
    return think_lpmin <= 0.f ? 0.5f : 0.f;
  }();
  const bool think_guard = (think_exact_mask & 1) != 0;
  int32_t* dstate = (dsml_exact || think_exact_mask != 0) ? dsml_state : nullptr;
  // c1fast: DSGB10_RELAX=G (logit gap) and/or DSGB10_RELAX_P=P (the draft's probability floor); either on turns the
  // relaxed accept on, both must hold when both are set
  static const float lpmin = [] {
    const char* e = getenv("DSGB10_RELAX_P");
    return e && atof(e) > 0. ? (float)log(atof(e)) : -INFINITY;
  }();
  static const float relax_maxt = [] {
    const char* e = getenv("DSGB10_RELAX_MAXT");
    return e && atof(e) > 0. ? (float)atof(e) : 0.f;
  }();
  static const float relax_tgap = [] {
    const char* e = getenv("DSGB10_RELAX_TGAP");
    return e && atof(e) > 0. ? (float)atof(e) : 0.f;
  }();
  static const int norep = [] {
    const char* e = getenv("DSGB10_RELAX_NOREP");
    return e && atoi(e) > 0 ? atoi(e) : 0;
  }();
  static const float relax = [] {
    const char* e = getenv("DSGB10_RELAX");
    float v = e ? (float)atof(e) : 0.f;
    if (!(v > 0.f) && lpmin > -INFINITY) v = INFINITY;
    if (v > 0.f) fprintf(stderr, "sample: DSGB10_RELAX=%g DSGB10_RELAX_P lp>=%g maxT=%g tgap=%g norep=%d: one-session drafts accepted near the max (lossy)\n", v, lpmin, relax_maxt, relax_tgap, norep);
    return v;
  }();
  static const float lpmin_b = [] {
    const char* e = getenv("DSGB10_RELAX_BATCH_P");
    return e && atof(e) > 0. ? (float)log(atof(e)) : lpmin;
  }();
  static const float relax_b = [] {
    const char* e = getenv("DSGB10_RELAX_BATCH");
    if (!e || atoi(e) <= 0) return 0.f;
    const char* eg = getenv("DSGB10_RELAX_BATCH_GAP");
    float v = (eg && atof(eg) > 0.) ? (float)atof(eg) : relax;
    if (!(v > 0.f) && lpmin_b > -INFINITY) v = INFINITY;
    if (v > 0.f) fprintf(stderr, "sample: DSGB10_RELAX_BATCH=1 gap=%g lp>=%g maxT=%g tgap=%g norep=%d: batch drafts accepted near the max (lossy, per-slot norep)\n", v, lpmin_b, relax_maxt, relax_tgap, norep);
    return v;
  }();
  if (kBytes<kMaxRows> > ch.cap) die("sample: %u bytes exceed the channel's %u", kBytes<kMaxRows>, ch.cap);
  if (max_rows == kLowRows)
    attn::launch(k_sample<kLowRows>, dim3(kLowRows), dim3(kThreads), 0, s, true, ch, logits, vocab0, in, ctl, outs, fb,
                 counter, ss, relax, lpmin, relax_maxt, relax_tgap, norep, relax_b, lpmin_b, dstate, dsml_exact,
                 think_guard, think_gap, think_lpmin);
  else if (max_rows == kDecodeRows)
    attn::launch(k_sample<kDecodeRows>, dim3(kDecodeRows), dim3(kThreads), 0, s, true, ch, logits, vocab0, in, ctl, outs,
                 fb, counter, ss, relax, lpmin, relax_maxt, relax_tgap, norep, relax_b, lpmin_b, dstate, dsml_exact,
                 think_guard, think_gap, think_lpmin);
  else if (max_rows == kMaxRows)
    attn::launch(k_sample<kMaxRows>, dim3(sample_grid<kMaxRows>()), dim3(kThreads), 0, s, true, ch, logits, vocab0, in, ctl,
                 outs, fb, counter, ss, relax, lpmin, relax_maxt, relax_tgap, norep, relax_b, lpmin_b, dstate, dsml_exact,
                 think_guard, think_gap, think_lpmin);
  else
    die("sample: max_rows %d (%d, %d or %d)", max_rows, kLowRows, kDecodeRows, kMaxRows);
}

static __global__ void k_reset_unit_state(int u0, int span, int32_t* dsml_state) {
  const int i = threadIdx.x;
  if (i >= span) return;
  const int u = u0 + i;
  if (u < 0 || u >= kMaxUnits) return;
  g_rep_init[u] = 0;
  if (dsml_state) {
    dsml_state[u] = -1;
    dsml_state[kMaxUnits + u] = -1;
    dsml_state[2 * kMaxUnits + u] = -1;
    dsml_state[3 * kMaxUnits + u] = -1;
  }
}

void reset_unit_state(int u, int span, int32_t* dsml_state, cudaStream_t s) {
  if (span <= 0 || u < 0 || u + span > kMaxUnits) return;
  k_reset_unit_state<<<1, span, 0, s>>>(u, span, dsml_state);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace model::ops
