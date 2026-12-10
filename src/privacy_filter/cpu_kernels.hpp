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

// opf MLPBlock.forward routing (model.py:743-751): top-k of the router logits
// (largest first; ties keep the lower expert index) and softmax over them.
void TopKSoftmax(const float* logits, std::size_t experts, std::size_t top_k,
                 std::int32_t* indices, float* weights);

// opf swiglu, unpacked layout (model.py:662-675): gate = h[:n], linear =
// h[n:], clamp, gate * sigmoid(alpha * gate) * (linear + 1).
void ClampedSwiglu(const float* h, std::size_t rows, std::size_t width,
                   float alpha, float limit, float* out);

// log_softmax over each row of [rows, width] (runtime.py predict_text).
void LogSoftmax(const float* x, std::size_t rows, std::size_t width,
                float* out);

}  // namespace privacy_filter::kernels
