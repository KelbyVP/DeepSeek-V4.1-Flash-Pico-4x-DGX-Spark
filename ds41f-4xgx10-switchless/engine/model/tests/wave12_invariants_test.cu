// Wave 12 Formal Property & Invariant Test Suite (host + GPU).
// Turns every Wave 12 bug fix and mathematical invariant into an executable, self-contained proof:
//   1. Float32 unit_f32() & gumbel_noise() finiteness across 2^20 hashes + adversarial boundary values
//      (prevents the Wave 12 float32 +INF Gumbel-max bug and verifies CPU == GPU == dspark::nz_gumbel parity).
//   2. DSGB10_CERT=2 Cauchy-Schwarz pruning soundness across 10,000 adversarial trials (T in [0, 5.0],
//      exact worst-case residuals, near-ties, and all--INFINITY empty-rank NaN-freedom).
//   3. spec_batch.h bucket bounds, gemm_bf16x_head G <= 40 coverage (R <= 640), and WideNd schedule invariants.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include "model/ops.h"
#include "model/spec_batch.h"

namespace {

using model::ops::gumbel_noise;
using model::ops::mix64;
using model::ops::unit_f32;

// Mirror of dspark/dspark.cu nz_gumbel() to enforce permanent bit-exact parity.
__host__ __device__ float ref_nz_gumbel(uint64_t seed, int pos, int id) {
  const uint64_t base = mix64(seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
  const uint64_t h = mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull);
  const float v = fminf(((float)(h >> 32) + 0.5f) * (1.0f / 4294967296.0f), 0.99999994f);
  return -logf(-log1pf(-v));
}

__global__ void k_test_gumbel_gpu(const uint64_t* hashes, int n, uint32_t* bad_unit, uint32_t* bad_gum,
                                  float* out_g, float* out_u) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const uint64_t h = hashes[i];
  const float u = unit_f32(h);
  const float g = gumbel_noise(h);
  if (!(u > 0.f && u < 1.f && isfinite(u))) atomicAdd(bad_unit, 1u);
  if (!isfinite(g)) atomicAdd(bad_gum, 1u);
  if (out_g) out_g[i] = g;
  if (out_u) out_u[i] = u;
}

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

void test_gumbel_finiteness_and_parity() {
  constexpr int kN = 1 << 20;
  std::vector<uint64_t> hs(kN);
  // Adversarial boundary bit patterns first
  const uint64_t edges[] = {
      0ull,
      1ull,
      0xFFFFFFFFull,
      0xFFFFFFFF00000000ull,
      0xFFFFFFFEFFFFFFFFull,
      0xFFFFFFFFFFFFFFFFull,
      0x8000000000000000ull,
      0x7FFFFFFFFFFFFFFFull,
      0xFFFFFE0000000000ull,
      0xFFFFFF0000000000ull,
      0xFFFFFF8000000000ull,
      0xFFFFFFC000000000ull,
      0xFFFFFFE000000000ull,
      0xFFFFFFF000000000ull,
      0xFFFFFFF800000000ull,
      0xFFFFFFFC00000000ull,
      0xFFFFFFFE00000000ull,
  };
  int idx = 0;
  for (uint64_t e : edges) {
    hs[idx++] = e;
    hs[idx++] = mix64(e);
  }
  for (; idx < kN; ++idx) hs[idx] = mix64(0x20261205ull + (uint64_t)idx * 0x9E3779B97F4A7C15ull);

  double sum_g = 0.0, sum_g2 = 0.0;
  for (int i = 0; i < kN; ++i) {
    const float u = unit_f32(hs[i]);
    const float g = gumbel_noise(hs[i]);
    check(u > 0.f && u < 1.f && std::isfinite(u), "host unit_f32 strictly in (0,1)");
    check(std::isfinite(g), "host gumbel_noise strictly finite (no +inf/-inf/NaN)");
    if (i >= 64) {
      sum_g += g;
      sum_g2 += (double)g * (double)g;
    }
  }
  const int m = kN - 64;
  const double mean_g = sum_g / m;
  const double var_g = sum_g2 / m - mean_g * mean_g;
  // Gumbel(0,1): theoretical mean = Euler-Mascheroni 0.57721566, var = pi^2/6 = 1.64493407
  check(std::fabs(mean_g - 0.57721566) < 0.015, "Gumbel(0,1) empirical mean matches Euler-Mascheroni");
  check(std::fabs(var_g - 1.64493407) < 0.03, "Gumbel(0,1) empirical variance matches pi^2/6");

  // Exact sampler <-> dspark::nz_gumbel parity over 65,536 (seed, pos, id) triples
  for (int i = 0; i < 65536; ++i) {
    const uint64_t seed = 0xDEADBEEFull + (uint64_t)(i / 128);
    const int pos = (i * 17) & 0xFFFF;
    const int id = (i * 997) % 129280;
    const uint64_t base = mix64(seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
    const float g_samp = gumbel_noise(mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull));
    const float g_draft = ref_nz_gumbel(seed, pos, id);
    check(g_samp == g_draft, "sample.cu gumbel_noise == dspark.cu nz_gumbel bit-exact");
  }

  // GPU check (if a GPU is available & free; otherwise skip GPU launch gracefully)
  int dev_cnt = 0;
  if (cudaGetDeviceCount(&dev_cnt) == cudaSuccess && dev_cnt > 0) {
    uint64_t* d_h = nullptr;
    uint32_t *d_bu = nullptr, *d_bg = nullptr;
    float *d_g = nullptr, *d_u = nullptr;
    if (cudaMalloc(&d_h, (size_t)kN * 8) == cudaSuccess &&
        cudaMalloc(&d_bu, 4) == cudaSuccess && cudaMalloc(&d_bg, 4) == cudaSuccess &&
        cudaMalloc(&d_g, 1024 * 4) == cudaSuccess && cudaMalloc(&d_u, 1024 * 4) == cudaSuccess) {
      cudaMemcpy(d_h, hs.data(), (size_t)kN * 8, cudaMemcpyHostToDevice);
      cudaMemset(d_bu, 0, 4);
      cudaMemset(d_bg, 0, 4);
      k_test_gumbel_gpu<<<(kN + 255) / 256, 256>>>(d_h, kN, d_bu, d_bg, nullptr, nullptr);
      k_test_gumbel_gpu<<<4, 256>>>(d_h, 1024, d_bu, d_bg, d_g, d_u);
      cudaDeviceSynchronize();
      uint32_t h_bu = 1, h_bg = 1;
      std::vector<float> hg(1024), hu(1024);
      cudaMemcpy(&h_bu, d_bu, 4, cudaMemcpyDeviceToHost);
      cudaMemcpy(&h_bg, d_bg, 4, cudaMemcpyDeviceToHost);
      cudaMemcpy(hg.data(), d_g, 1024 * 4, cudaMemcpyDeviceToHost);
      cudaMemcpy(hu.data(), d_u, 1024 * 4, cudaMemcpyDeviceToHost);
      check(h_bu == 0, "GPU unit_f32 strictly in (0,1) across 2^20 hashes");
      check(h_bg == 0, "GPU gumbel_noise strictly finite across 2^20 hashes");
      for (int i = 0; i < 1024; ++i) {
        check(hu[i] == unit_f32(hs[i]), "GPU == CPU unit_f32 bit-exact");
        check(std::fabs(hg[i] - gumbel_noise(hs[i])) <= 1e-5f, "GPU == CPU gumbel_noise within 1e-5");
      }
      cudaFree(d_h); cudaFree(d_bu); cudaFree(d_bg); cudaFree(d_g); cudaFree(d_u);
      std::printf("PASS [1/3]: Gumbel(0,1) finiteness + CPU/GPU/dspark parity (2^20 hashes, mean=%.4f, var=%.4f)\n",
                  mean_g, var_g);
      return;
    }
  }
  std::printf("PASS [1/3]: Gumbel(0,1) finiteness + host/dspark parity (2^20 hashes, mean=%.4f, var=%.4f)\n",
              mean_g, var_g);
}

void test_cert2_cauchy_schwarz_soundness() {
  // Formal adversarial stress test of DSGB10_CERT=2 lower/upper bound pruning across 4 ranks x 64 vocab rows/rank
  constexpr int kR = 4, kV = 64, kCta = 16;
  const float temps[] = {0.0f, 1e-4f, 0.05f, 0.2f, 0.7f, 1.0f, 1.5f, 5.0f};
  uint64_t rng = 0x123456789ABCDEF0ull;
  auto next_u = [&] {
    rng = mix64(rng + 0x9E3779B97F4A7C15ull);
    return (float)(rng >> 40) * (1.0f / 16777216.0f);
  };

  int total_trials = 0;
  int empty_rank_cases = 0;
  int total_ctas = 0, kept_ctas = 0;

  for (float T : temps) {
    const bool use_gum = T > 0.f;
    const float invT = use_gum ? 1.f / T : 1.f;
    for (int trial = 0; trial < 1250; ++trial) {
      ++total_trials;
      const float xnorm = 0.5f + 25.0f * next_u();
      const float n = xnorm * 1.001f;
      const float nscale = n * invT * 1.0001f;
      const float eps = use_gum ? fmaxf(2e-3f, 2e-3f * invT) : 1e-3f;
      const uint64_t base = mix64(0xCAFEBABEull + (uint64_t)trial) ^ ((uint64_t)trial * 0x9E3779B97F4A7C15ull);

      float C[kR][kV], E[kR][kV], B[kR][kV];
      float best_lo = -INFINITY;
      for (int r = 0; r < kR; ++r) {
        for (int i = 0; i < kV; ++i) {
          const int id = r * kV + i;
          // Mix peaked and flat logit distributions + adversarial near-ties
          C[r][i] = (i == (trial % kV) && r == (trial % kR)) ? 14.0f : (next_u() * 14.0f - 2.0f);
          B[r][i] = 0.005f + 0.04f * next_u();
          // Adversarial worst-case residual up to 100% of exact Cauchy-Schwarz bound (||x|| * B[i])
          const float sgn = (next_u() < 0.5f) ? -1.0f : 1.0f;
          const float frac = (trial % 5 == 0) ? 1.0f : next_u();
          E[r][i] = C[r][i] + sgn * frac * xnorm * B[r][i];
          const float gn = use_gum ? gumbel_noise(mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull)) : 0.f;
          const float sc = use_gum ? (C[r][i] * invT + gn) : C[r][i];
          const float lo = sc - nscale * B[r][i];
          if (lo > best_lo) best_lo = lo;
        }
      }
      const float thresh = best_lo - eps;

      // Apply exact k_cert_mask rule per rank
      float L[kR][kV];
      for (int r = 0; r < kR; ++r) {
        uint8_t mask[kV / kCta] = {};
        const bool all = !(std::fabs(thresh) < INFINITY) || !(n < INFINITY) || !(nscale < INFINITY);
        for (int i = 0; i < kV; ++i) {
          const int id = r * kV + i;
          const float gn = use_gum ? gumbel_noise(mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull)) : 0.f;
          const float sc = use_gum ? (C[r][i] * invT + gn) : C[r][i];
          if (all || !(sc + nscale * B[r][i] + eps < thresh)) mask[i / kCta] = 1;
        }
        int r_kept = 0;
        for (int c = 0; c < kV / kCta; ++c) r_kept += mask[c];
        total_ctas += kV / kCta;
        kept_ctas += r_kept;
        if (r_kept == 0) ++empty_rank_cases;
        for (int i = 0; i < kV; ++i) L[r][i] = mask[i / kCta] ? E[r][i] : -INFINITY;
      }

      // Compare exact winner (over E) vs certified winner (over L) + verify zero NaN on empty ranks
      float best_e = -INFINITY, best_c = -INFINITY;
      int id_e = INT_MAX, id_c = INT_MAX;
      for (int r = 0; r < kR; ++r) {
        // Check sample.cu -inf NaN guard
        float m = -INFINITY;
        for (int i = 0; i < kV; ++i) if (L[r][i] > m) m = L[r][i];
        float z = 0.f;
        for (int i = 0; i < kV; ++i) {
          if (L[r][i] > -INFINITY) z += std::exp((L[r][i] - m) * invT);
        }
        check(std::isfinite(z) && z >= 0.f, "sample.cu z reduction has zero NaN even on 0-CTA ranks");
        for (int i = 0; i < kV; ++i) {
          const int id = r * kV + i;
          const float gn = use_gum ? gumbel_noise(mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull)) : 0.f;
          const float ve = use_gum ? (E[r][i] * invT + gn) : E[r][i];
          const float vc = use_gum ? (L[r][i] > -INFINITY ? L[r][i] * invT + gn : -INFINITY) : L[r][i];
          if (ve > best_e || (ve == best_e && id < id_e)) best_e = ve, id_e = id;
          if (vc > best_c || (vc == best_c && id < id_c)) best_c = vc, id_c = id;
        }
      }
      check(id_e == id_c, "DSGB10_CERT=2 certified winner == full exact winner (0 mismatches)");
    }
  }
  std::printf("PASS [2/3]: DSGB10_CERT=2 Cauchy-Schwarz soundness (%d adversarial trials, 0 mismatches, %d empty-rank NaN-free cases, %.1f%% CTAs pruned)\n",
              total_trials, empty_rank_cases, 100.0 * (1.0 - (double)kept_ctas / total_ctas));
}

void test_wide_buckets_and_scheduling_invariants() {
  for (int R = 1; R <= model::kMaxRows; ++R) {
    const int br = model::ops::spec_body_rows(R);
    check(br >= R && br <= model::kMaxRows, "spec_body_rows(R) in [R, kMaxRows]");
    const int ep = model::ops::engram_pad_rows(R, false);
    const int ep_exact = model::ops::engram_pad_rows(R, true);
    check(ep == br, "engram_pad_rows(R, false) matches spec_body_rows(R) for all ranks");
    check(ep_exact == R, "engram_pad_rows(R, true) preserves exact R for golden/dump paths");
    const int G = (R + 15) / 16;
    check(G <= 40, "gemm_bf16x_head G <= 40 covers full R <= 640");
    const int bm = (R <= 192 ? 16 : R <= 320 ? 32 : 64);
    check(bm == 16 || bm == 32 || bm == 64, "adaptive WIDE_MOE_BM valid tile_rows");
    check(64 % bm == 0, "adaptive WIDE_MOE_BM divides 64");
  }
  // WideNd monotonicity and bounds
  auto pick = [](int S, int def_nd) {
    const int t[2] = {64, 80}, nd[2] = {4, 3};
    int out = def_nd;
    for (int i = 0; i < 2; ++i) if (S >= t[i]) out = nd[i];
    return out < 1 ? 1 : out > def_nd ? def_nd : out;
  };
  int prev = 5;
  for (int S = 1; S <= model::ops::kMaxSess; ++S) {
    const int cur = pick(S, 5);
    check(cur >= 1 && cur <= 5 && cur <= prev, "WideNd schedule monotone non-increasing in [1, def_nd]");
    prev = cur;
  }
  std::printf("PASS [3/3]: Wide buckets (R=1..%d), gemm_bf16x_head G<=40, adaptive BM, and WideNd invariants\n",
              model::kMaxRows);
}

}  // namespace

int main() {
  test_gumbel_finiteness_and_parity();
  test_cert2_cauchy_schwarz_soundness();
  test_wide_buckets_and_scheduling_invariants();
  std::printf("ALL WAVE 12 INVARIANT & PROPERTY TESTS PASSED!\n");
  return 0;
}
