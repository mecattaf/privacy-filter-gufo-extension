// SPDX-License-Identifier: Apache-2.0
// FP32 CPU operators for openai/privacy-filter. The arithmetic follows the
// reference PyTorch implementation (github.com/openai/privacy-filter, opf
// @ f7f00ca7, opf/_model/model.py, Apache-2.0); the line references below
// name the function each operator reproduces. Summation order inside a dot
// product is fixed (ascending k) and never depends on the thread count.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace privacy_filter::kernels {

inline float Bf16ToFloat(std::uint16_t value) {
  const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16U;
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

// opf RMSNorm.forward (model.py:252): t * rsqrt(mean(t^2) + eps) * scale.
void RmsNorm(const float* x, const float* scale, float* y, std::size_t rows,
             std::size_t width, float eps);

// Y[rows, n] = X[rows, k] @ W[k, n] (+ bias[n]); W row-major FP32 or BF16.
// Callers split rows across threads; each call is single-threaded.
void Gemm(const float* x, std::size_t rows, std::size_t k, const float* w,
          std::size_t n, const float* bias, float* y);
void Gemm(const float* x, std::size_t rows, std::size_t k,
          const std::uint16_t* w, std::size_t n, const float* bias, float* y);

// opf RotaryEmbedding (model.py:275-365): YaRN NTK-by-parts inverse
// frequencies and concentration-scaled cos/sin caches, in FP32.
struct RopeTable {
  std::size_t half = 0;
  std::size_t positions = 0;
  std::vector<float> inv_freq;
  std::vector<float> cos;  // [positions, half]
  std::vector<float> sin;  // [positions, half]
};
RopeTable BuildRope(std::size_t head_dim, double theta, double factor,
                    std::size_t initial_context, double ntk_alpha,
                    double ntk_beta, std::size_t positions);

// opf _apply_rotary_emb (model.py:260): interleaved pairs (x[2i], x[2i+1]),
// then the per-tensor q/k scale (model.py:624). `x` is [tokens, heads,
// head_dim] for tokens [first, first + count).
void ApplyRope(float* x, std::size_t first, std::size_t count,
               std::size_t heads, std::size_t head_dim, const RopeTable& rope,
               float scale);

// opf sdpa banded bidirectional branch (model.py:431-473) for query tokens
// [first, first + count): scores q.k over keys [i - left, i + right] within
// the window, one learned sink logit per head appended as an extra softmax
// column and dropped. `sinks` are natural-log logits (HF layout).
// q: [tokens, heads, d]; k, v: [tokens, kv_heads, d]; out: [tokens, heads, d].
void BandedSinkAttention(const float* q, const float* k, const float* v,
                         const float* sinks, std::size_t tokens,
                         std::size_t heads, std::size_t kv_heads,
                         std::size_t head_dim, std::size_t left,
                         std::size_t right, std::size_t first,
                         std::size_t count, float* out);

// BandedSinkAttention with every exp of the softmax computed by ExpFast:
// the same arithmetic otherwise, in the same order (the NPU backend's
// host_kernels = fast; the CPU backend never uses it).
void BandedSinkAttentionFast(const float* q, const float* k, const float* v,
                             const float* sinks, std::size_t tokens,
                             std::size_t heads, std::size_t kv_heads,
                             std::size_t head_dim, std::size_t left,
                             std::size_t right, std::size_t first,
                             std::size_t count, float* out);

// opf MLPBlock.forward routing (model.py:743-751): top-k of the router logits
// (largest first; ties keep the lower expert index) and softmax over them.
void TopKSoftmax(const float* logits, std::size_t experts, std::size_t top_k,
                 std::int32_t* indices, float* weights);

// opf swiglu, unpacked layout (model.py:662-675): gate = h[:n], linear =
// h[n:], clamp, gate * sigmoid(alpha * gate) * (linear + 1).
void ClampedSwiglu(const float* h, std::size_t rows, std::size_t width,
                   float alpha, float limit, float* out);
// ClampedSwiglu with the sigmoid's exp computed by ExpFast.
void ClampedSwigluFast(const float* h, std::size_t rows, std::size_t width,
                       float alpha, float limit, float* out);

// exp(x) for n values (y may equal x), from a fixed polynomial: x = n ln2 + r
// with n = round(x / ln2) (Cody-Waite split of ln2), exp(r) by the degree-7
// minimax polynomial of Cephes expf (S. L. Moshier), times 2^n built from
// the exponent bits. Only IEEE single-precision additions, multiplications
// and bit operations, in a fixed order, compiled without contraction
// (-ffp-contract=off): the same result on every x86-64 clone, scalar or
// vector, and on any thread count. Maximum relative error against exp in
// double precision: 8.1e-8 (under one float ulp) over 2^24 values evenly
// spread on [-87.33, 88.72], measured by privacy_filter.unit, which holds
// it below 2.5e-7. Outside
// that range: 0 below -87.33654 (where exp(x) < 1.2e-38, the smallest
// normal float), +inf above 88.72283; NaN stays NaN.
void ExpFast(const float* x, float* y, std::size_t n);
float ExpFast(float x);

// log_softmax over each row of [rows, width] (runtime.py predict_text).
void LogSoftmax(const float* x, std::size_t rows, std::size_t width,
                float* out);

}  // namespace privacy_filter::kernels
