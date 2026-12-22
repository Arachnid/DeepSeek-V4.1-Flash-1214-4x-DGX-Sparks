// RMSNorm (fp32 math, bf16 out, optionally fused with act_quant of the output) and the router's
// selection step (sqrt(softplus), bias for selection only, top-k, normalise, scale), as model.py.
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
  rmsnorm_rows(x + row * D, D, w, 1, D, eps, red, y ? y + row * D : nullptr, D, q ? q + row * D : nullptr, D,
               s ? s + row * (D / 32) : nullptr, nullptr, nullptr);
}

// Adapted from knapcio/ds41-fast v0.9.0 (MIT), ds41_decode_fused.cuh.
// Only replace the selection of expert IDs. router_row retains this engine's raw
// scores, score broadcast, six-term sum, division and route scale.
struct RouterSort4 {
  static constexpr int kExperts = 384;
  static constexpr int kMissing = 1 << 30;

  // The scan starts at -inf and accepts only a strict improvement. Thus NaN
  // and -inf never win, but *every* finite value (even below -1e30) and +inf
  // can win. Flip the sign bit for positives, reverse negatives, merge +/-0.
  __device__ static __forceinline__ uint32_t order_key(float v) {
    if (!(v > -INFINITY)) return 0;
    if (v == 0.f) return 0x80000000u;
    const uint32_t u = __float_as_uint(v);
    return u & 0x80000000u ? ~u : u ^ 0x80000000u;
  }

  __device__ static __forceinline__ void compare(uint32_t& a, unsigned& ia, uint32_t& b, unsigned& ib) {
    if (b > a || (b == a && ib < ia)) {
      const uint32_t key = a;
      const unsigned id = ia;
      a = b;
      ia = ib;
      b = key;
      ib = id;
    }
  }

  __device__ static __forceinline__ void select(const float (&score)[12], int lane, int (&ids)[kTopK]) {
    // Three groups of four increasing IDs per lane. Keep the sorted positions
    // in two-bit fields, with the winner at the low end.
    uint32_t key[3][4], perm[3];
#pragma unroll
    for (int g = 0; g < 3; ++g) {
      auto& q = key[g];
#pragma unroll
      for (int j = 0; j < 4; ++j) q[j] = order_key(score[4 * g + j]);
      unsigned a = 0, b = 1, c = 2, d = 3;
      compare(q[0], a, q[1], b);
      compare(q[2], c, q[3], d);
      compare(q[0], a, q[2], c);
      compare(q[1], b, q[3], d);
      compare(q[1], b, q[2], c);
      perm[g] = a | (b << 2) | (c << 4) | (d << 6);
    }
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      // Strict comparisons keep the earlier group on ties. Across lanes use
      // the actual expert ID, since lane order alone does not break ties.
      uint32_t best = key[0][0];
      unsigned j = perm[0] & 3u;
#pragma unroll
      for (int g = 1; g < 3; ++g) {
        if (key[g][0] > best) {
          best = key[g][0];
          j = 4 * g + (perm[g] & 3u);
        }
      }
      const int id = lane + 32 * j;
      const uint32_t peak = __reduce_max_sync(0xffffffffu, best);
      const int win = __reduce_min_sync(0xffffffffu, best && best == peak ? id : kMissing);
      ids[k] = win;
#pragma unroll
      for (int g = 0; g < 3; ++g) {
        // Predicated shifts keep the unrolled groups in registers in the union kernel.
        const bool advance = win == id && j / 4 == g;
        key[g][0] = advance ? key[g][1] : key[g][0];
        key[g][1] = advance ? key[g][2] : key[g][1];
        key[g][2] = advance ? key[g][3] : key[g][2];
        key[g][3] = advance ? 0u : key[g][3];
        perm[g] = advance ? perm[g] >> 2 : perm[g];
      }
    }
  }
};

bool router_sort4(int experts) {
  static const bool enabled = [] {
    const char* v = std::getenv("DSGB10_ROUTER_SORT4");
    return !v || !*v || std::atoi(v) != 0;
  }();
  return enabled && experts == RouterSort4::kExperts;
}

// One warp per row. When PDL=false, the kernel is launched without programmatic stream serialization
// so it does not overlap the upstream gate GEMV, while still triggering downstream moe_up's
// independent shared-expert weight prefetch (moe_up waits on pdl_wait() before reading idx/wts).
template <bool PDL, class Sort4 = void>
__global__ void k_router_topk(const float* __restrict__ logits, const float* __restrict__ bias, int E, int M,
                              int* __restrict__ idx, float* __restrict__ wts, float route_scale,
                              const float* __restrict__ bias_bos, const int32_t* __restrict__ pos) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  pdl_launch_dependents();
  if constexpr (PDL) pdl_wait();
  if (warp >= M) return;
  const float* b = (bias_bos && pos && pos[warp] == 0) ? bias_bos : bias;
  int id;
  float wv;
  router_row<Sort4>(logits + (size_t)warp * E, b, E, route_scale, id, wv);
  if (lane < kTopK) idx[warp * kTopK + lane] = id, wts[warp * kTopK + lane] = wv;
}

// wide64: batch-aware re-routing (night T3, common.cuh router_row_oea) for a whole step's rows in one CTA: the
// batch's core (every row's top k0), then each row's picks preferring the core among its top kp.
__global__ void __launch_bounds__(1024) k_router_topk_oea(const float* __restrict__ logits, const float* __restrict__ bias,
                                                          int E, int M, int* __restrict__ idx, float* __restrict__ wts,
                                                          float route_scale, int k0, int kp, const int* sess,
                                                          const int* rows, const float* __restrict__ bias_bos,
                                                          const int32_t* __restrict__ pos, float renorm_alpha) {
  __shared__ uint32_t cmask[16];
  const int tid = threadIdx.x, lane = tid & 31;
  pdl_launch_dependents();
  pdl_wait();
  if (tid < 16) cmask[tid] = 0;
  const bool multi = !sess || sess[min(max(*rows, 1), M) - 1] != sess[0];
  __syncthreads();
  for (int r = tid >> 5; r < M; r += blockDim.x >> 5) {
    const float* b = (bias_bos && pos && pos[r] == 0) ? bias_bos : bias;
    int id;
    float w;
    router_row(logits + (size_t)r * E, b, E, route_scale, id, w);
    if (lane < k0 && unsigned(id) < unsigned(E)) atomicOr(&cmask[id >> 5], 1u << (id & 31));
  }
  __syncthreads();
  for (int r = tid >> 5; r < M; r += blockDim.x >> 5) {
    const float* b = (bias_bos && pos && pos[r] == 0) ? bias_bos : bias;
    int id;
    float w;
    if (multi) router_row_oea(logits + (size_t)r * E, b, E, route_scale, cmask, k0, kp, id, w, renorm_alpha);
    else router_row(logits + (size_t)r * E, b, E, route_scale, id, w);  // exact: one session's rows: router_topk's
    if (lane < kTopK) idx[r * kTopK + lane] = id, wts[r * kTopK + lane] = w;
  }
}

// Single-CTA router selection + precomputed sorted union & per-row ascending-ID ordinals for M <= kMaxRows (16).
// M == 1 runs in 1 warp (32 threads) with zero barriers and zero atomics.
template <bool PDL, class Sort4 = void>
__global__ void __launch_bounds__(512) k_router_topk_union(const float* __restrict__ logits,
                                                           const float* __restrict__ bias, int E, int M,
                                                           int* __restrict__ idx, float* __restrict__ wts,
                                                           RouteUnion* __restrict__ u, float route_scale,
                                                           const float* __restrict__ bias_bos,
                                                           const int32_t* __restrict__ pos) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  pdl_launch_dependents();
  if constexpr (PDL) pdl_wait();
  if (M == 1) {
    const float* b = (bias_bos && pos && pos[0] == 0) ? bias_bos : bias;
    int id;
    float wv;
    router_row<Sort4>(logits, b, E, route_scale, id, wv);
    if (lane < kTopK) idx[lane] = id, wts[lane] = wv;
    int ord = 0;
#pragma unroll
    for (int j = 0; j < kTopK; ++j) {
      const int oid = __shfl_sync(0xffffffffu, id, j);
      ord += (unsigned(oid) < unsigned(id));
    }
    const bool valid = lane < kTopK && unsigned(id) < unsigned(E);
    const int n = __popc(__ballot_sync(0xffffffffu, valid));
    if (lane == 0) u->n = n, u->bad = n != kTopK;
    if (valid) {
      u->id[ord] = id;
      u->rows[ord] = 1u;
      u->ord_pk[ord] = (uint64_t)ord;
      u->rw[ord][0] = wv;
    }
    return;
  }
  __shared__ uint32_t mask[16];
  __shared__ int pre[16];
  __shared__ uint32_t s_rows[kMaxUnion];
  __shared__ uint32_t s_ord_lo[kMaxUnion];
  __shared__ uint32_t s_ord_hi[kMaxUnion];
  __shared__ uint16_t row_ids[kMaxRows][kTopK];
  __shared__ int s_n;
  __shared__ uint32_t bad;
  if (tid == 0) bad = 0;
  const int ne = M * kTopK;
  for (int i = tid; i < 16; i += blockDim.x) mask[i] = 0;
  for (int i = tid; i < ne; i += blockDim.x) s_rows[i] = 0, s_ord_lo[i] = 0, s_ord_hi[i] = 0;
  __syncthreads();
  int id = 0;
  float wv = 0.f;
  if (warp < M) {
    const float* b = (bias_bos && pos && pos[warp] == 0) ? bias_bos : bias;
    router_row<Sort4>(logits + (size_t)warp * E, b, E, route_scale, id, wv);
    if (lane < kTopK) {
      idx[warp * kTopK + lane] = id;
      wts[warp * kTopK + lane] = wv;
      row_ids[warp][lane] = unsigned(id) < unsigned(E) ? id : E;
      if (unsigned(id) < unsigned(E)) atomicOr(&mask[id >> 5], 1u << (id & 31));
      else atomicOr(&bad, 1u << warp);
    }
  }
  __syncthreads();
  if (warp == 0) {
    int c = lane < 16 ? __popc(mask[lane]) : 0, incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    if (lane < 16) pre[lane] = incl - c;
    if (lane == 31) s_n = incl, u->n = incl, u->bad = bad;
  }
  __syncthreads();
  if (warp < M && lane < kTopK && unsigned(id) < unsigned(E)) {
    const int r = pre[id >> 5] + __popc(mask[id >> 5] & ((1u << (id & 31)) - 1));
    int ord = 0;
#pragma unroll
    for (int j = 0; j < kTopK; ++j) ord += ((int)row_ids[warp][j] < id);
    u->rw[r][warp] = wv;
    if (atomicOr(&s_rows[r], 1u << warp) == 0u) u->id[r] = id;
    if (warp < 8) atomicOr(&s_ord_lo[r], (uint32_t)ord << (4 * warp));
    else atomicOr(&s_ord_hi[r], (uint32_t)ord << (4 * (warp - 8)));
  }
  __syncthreads();
  const int un = s_n;
  for (int i = tid; i < un; i += blockDim.x) {
    u->rows[i] = s_rows[i];
    u->ord_pk[i] = ((uint64_t)s_ord_hi[i] << 32) | (uint64_t)s_ord_lo[i];
  }
}

}  // namespace

void router_topk_oea(const float* logits, const float* bias, int M, int E, int* idx, float* wts, float route_scale, int k0,
                     int kp, cudaStream_t st, const int* sess, const int* rows, const float* bias_bos,
                     const int32_t* pos) {
  if (M < 1 || E < 1 || E > 512 || k0 < 1 || k0 >= kTopK || kp < kTopK || kp > 16) die("router_topk_oea: E=%d k0=%d kp=%d", E, k0, kp);
  static const float fq_alpha = getenv("DSGB10_FQ_RENORM") ? (float)atof(getenv("DSGB10_FQ_RENORM")) : 1.f;
  launch_pdl(k_router_topk_oea, dim3(1), dim3(1024), 0, st, true, logits, bias, E, M, idx, wts, route_scale, k0, kp, sess,
             rows, bias_bos, pos, fq_alpha);
}

void rmsnorm(const __nv_bfloat16* x, const __nv_bfloat16* w, int M, int D, float eps, __nv_bfloat16* y, uint8_t* q,
             uint8_t* s, cudaStream_t st, int threads) {
  if (D % 256 || D > 8192 || threads < 0 || threads % 32 || threads > 1024) die("rmsnorm: D=%d threads=%d", D, threads);
  launch_pdl(k_rmsnorm, dim3(M), dim3(threads ? threads : D / 8), 0, st, true, x, w, D, eps, y, q, s);
}

void router_topk(const float* logits, const float* bias, int M, int E, int* idx, float* wts, float route_scale,
                 cudaStream_t st, bool pdl, const float* bias_bos, const int32_t* pos) {
  if (M < 1 || E < 1 || E > 512) die("router_topk: M=%d E=%d", M, E);
  auto kernel = router_sort4(E) ? (pdl ? k_router_topk<true, RouterSort4> : k_router_topk<false, RouterSort4>)
                                : (pdl ? k_router_topk<true> : k_router_topk<false>);
  launch_pdl(kernel, dim3((M + 3) / 4), dim3(128), 0, st, pdl, logits, bias, E, M, idx, wts, route_scale,
             bias_bos, pos);
}

void router_topk_union(const float* logits, const float* bias, int M, int E, int* idx, float* wts, RouteUnion* u,
                       float route_scale, cudaStream_t st, bool pdl, const float* bias_bos, const int32_t* pos) {
  if (E < 1 || E > 512 || M < 1 || M > kMaxRows) die("router_topk_union: M=%d E=%d", M, E);
  const int threads = 32 * M;
  auto kernel = router_sort4(E) ? (pdl ? k_router_topk_union<true, RouterSort4> : k_router_topk_union<false, RouterSort4>)
                                : (pdl ? k_router_topk_union<true> : k_router_topk_union<false>);
  launch_pdl(kernel, dim3(1), dim3(threads), 0, st, pdl, logits, bias, E, M, idx, wts, u, route_scale,
             bias_bos, pos);
}

}  // namespace dsk
