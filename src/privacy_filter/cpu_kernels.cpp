// SPDX-License-Identifier: Apache-2.0
// FP32 CPU operators; see cpu_kernels.hpp for the reference each follows.
// extension.cmake compiles this file with -ffp-contract=off so that no
// fused multiply-add changes results between CPUs or clones.
#include "cpu_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

#if defined(__x86_64__) && defined(__linux__) && \
    (defined(__GNUC__) || defined(__clang__))
// One build serves every x86-64 CPU; the loader picks the widest clone.
#define PF_MULTIVERSION \
  __attribute__((target_clones("avx512f", "avx2", "default")))
#define PF_INLINE inline __attribute__((always_inline))
#else
#define PF_MULTIVERSION
#define PF_INLINE inline
#endif

namespace privacy_filter::kernels {
namespace {

constexpr std::size_t kRowBlock = 8;
constexpr std::size_t kColumnBlock = 256;

PF_INLINE void WidenRow(const std::uint16_t* src, float* dst, std::size_t n) {
  for (std::size_t j = 0; j < n; ++j) {
    const std::uint32_t bits = static_cast<std::uint32_t>(src[j]) << 16U;
    std::memcpy(&dst[j], &bits, sizeof(float));
  }
}

template<typename W>
PF_INLINE void GemmBody(const float* x, std::size_t rows, std::size_t k,
                        const W* w, std::size_t n, const float* bias,
                        float* y) {
  alignas(64) float widened[kColumnBlock];
  alignas(64) float acc[kRowBlock][kColumnBlock];
  for (std::size_t n0 = 0; n0 < n; n0 += kColumnBlock) {
    const std::size_t nb = std::min(kColumnBlock, n - n0);
    for (std::size_t r0 = 0; r0 < rows; r0 += kRowBlock) {
      const std::size_t rb = std::min(kRowBlock, rows - r0);
      for (std::size_t r = 0; r < rb; ++r)
        for (std::size_t j = 0; j < nb; ++j)
          acc[r][j] = 0.0f;
      for (std::size_t kk = 0; kk < k; ++kk) {
        const float* row = nullptr;
        if constexpr (std::is_same_v<W, float>) {
          row = w + kk * n + n0;
        } else {
          WidenRow(w + kk * n + n0, widened, nb);
          row = widened;
        }
        if (rb == kRowBlock) {
          for (std::size_t r = 0; r < kRowBlock; ++r) {
            const float xv = x[(r0 + r) * k + kk];
            float* a = acc[r];
            for (std::size_t j = 0; j < nb; ++j)
              a[j] += xv * row[j];
          }
        } else {
          for (std::size_t r = 0; r < rb; ++r) {
            const float xv = x[(r0 + r) * k + kk];
            float* a = acc[r];
            for (std::size_t j = 0; j < nb; ++j)
              a[j] += xv * row[j];
          }
        }
      }
      // Bias after the product, as torch.nn.functional.linear and
      // `x @ W + b` do.
      for (std::size_t r = 0; r < rb; ++r) {
        float* out = y + (r0 + r) * n + n0;
        if (bias) {
          for (std::size_t j = 0; j < nb; ++j)
            out[j] = acc[r][j] + bias[n0 + j];
        } else {
          for (std::size_t j = 0; j < nb; ++j)
            out[j] = acc[r][j];
        }
      }
    }
  }
}

PF_MULTIVERSION void GemmF32(const float* x, std::size_t rows, std::size_t k,
                             const float* w, std::size_t n, const float* bias,
                             float* y) {
  GemmBody(x, rows, k, w, n, bias, y);
}

PF_MULTIVERSION void GemmBf16(const float* x, std::size_t rows,
                              std::size_t k, const std::uint16_t* w,
                              std::size_t n, const float* bias, float* y) {
  GemmBody(x, rows, k, w, n, bias, y);
}

// Fixed-order dot product: 16 lane partial sums, then a fixed tree.
PF_INLINE float Dot(const float* a, const float* b, std::size_t n) {
  float lanes[16] = {};
  std::size_t i = 0;
  for (; i + 16 <= n; i += 16)
    for (std::size_t l = 0; l < 16; ++l)
      lanes[l] += a[i + l] * b[i + l];
  for (std::size_t l = 0; i < n; ++i, ++l)
    lanes[l] += a[i] * b[i];
  for (std::size_t width = 8; width > 0; width /= 2)
    for (std::size_t l = 0; l < width; ++l)
      lanes[l] += lanes[l + width];
  return lanes[0];
}

PF_MULTIVERSION void AttentionRows(const float* q, const float* k,
                                   const float* v, const float* sinks,
                                   std::size_t tokens, std::size_t heads,
                                   std::size_t kv_heads, std::size_t d,
                                   std::size_t left, std::size_t right,
                                   std::size_t first, std::size_t count,
                                   float* out) {
  const std::size_t group = heads / kv_heads;
  std::vector<float> weights(left + right + 1);
  for (std::size_t i = first; i < first + count; ++i) {
    const std::size_t j0 = i >= left ? i - left : 0;
    const std::size_t j1 = std::min(tokens - 1, i + right);
    const std::size_t span = j1 - j0 + 1;
    for (std::size_t h = 0; h < heads; ++h) {
      const std::size_t g = h / group;
      const float* qi = q + (i * heads + h) * d;
      // The sink column takes part in the max and the normaliser only.
      float m = sinks[h];
      for (std::size_t j = 0; j < span; ++j) {
        const float s = Dot(qi, k + ((j0 + j) * kv_heads + g) * d, d);
        weights[j] = s;
        m = std::max(m, s);
      }
      float sum = 0.0f;
      for (std::size_t j = 0; j < span; ++j) {
        weights[j] = std::exp(weights[j] - m);
        sum += weights[j];
      }
      sum += std::exp(sinks[h] - m);
      float* o = out + (i * heads + h) * d;
      for (std::size_t c = 0; c < d; ++c)
        o[c] = 0.0f;
      for (std::size_t j = 0; j < span; ++j) {
        const float p = weights[j] / sum;
        const float* vj = v + ((j0 + j) * kv_heads + g) * d;
        for (std::size_t c = 0; c < d; ++c)
          o[c] += p * vj[c];
      }
    }
  }
}

}  // namespace

void RmsNorm(const float* x, const float* scale, float* y, std::size_t rows,
             std::size_t width, float eps) {
  for (std::size_t r = 0; r < rows; ++r) {
    const float* in = x + r * width;
    float* out = y + r * width;
    double squares = 0.0;
    for (std::size_t j = 0; j < width; ++j)
      squares += static_cast<double>(in[j]) * static_cast<double>(in[j]);
    const float mean = static_cast<float>(squares / static_cast<double>(width));
    const float inverse = 1.0f / std::sqrt(mean + eps);
    for (std::size_t j = 0; j < width; ++j)
      out[j] = (in[j] * inverse) * scale[j];
  }
}

void Gemm(const float* x, std::size_t rows, std::size_t k, const float* w,
          std::size_t n, const float* bias, float* y) {
  GemmF32(x, rows, k, w, n, bias, y);
}

void Gemm(const float* x, std::size_t rows, std::size_t k,
          const std::uint16_t* w, std::size_t n, const float* bias, float* y) {
  GemmBf16(x, rows, k, w, n, bias, y);
}

RopeTable BuildRope(std::size_t head_dim, double theta, double factor,
                    std::size_t initial_context, double ntk_alpha,
                    double ntk_beta, std::size_t positions) {
  RopeTable rope;
  rope.half = head_dim / 2;
  rope.positions = positions;
  rope.inv_freq.resize(rope.half);
  // freq = base ** (arange(0, d, 2) / d) in FP32 (model.py:317).
  std::vector<float> freq(rope.half);
  for (std::size_t p = 0; p < rope.half; ++p) {
    const float exponent =
        static_cast<float>(2 * p) / static_cast<float>(head_dim);
    freq[p] = static_cast<float>(std::pow(theta, static_cast<double>(exponent)));
  }
  float concentration = 1.0f;
  if (factor > 1.0) {
    concentration = static_cast<float>(0.1 * std::log(factor) + 1.0);
    const double d_half = static_cast<double>(head_dim) / 2.0;
    const double pi = 3.14159265358979323846;
    const double low =
        d_half *
        std::log(static_cast<double>(initial_context) / (ntk_beta * 2 * pi)) /
        std::log(theta);
    const double high =
        d_half *
        std::log(static_cast<double>(initial_context) / (ntk_alpha * 2 * pi)) /
        std::log(theta);
    if (!(0 < low && low < high && high < d_half - 1))
      throw std::invalid_argument("invalid YaRN correction range");
    const float low_f = static_cast<float>(low);
    const float range_f = static_cast<float>(high - low);
    const float factor_f = static_cast<float>(factor);
    for (std::size_t p = 0; p < rope.half; ++p) {
      const float interpolation = 1.0f / (factor_f * freq[p]);
      const float extrapolation = 1.0f / freq[p];
      const float ramp = (static_cast<float>(p) - low_f) / range_f;
      const float mask = 1.0f - std::clamp(ramp, 0.0f, 1.0f);
      rope.inv_freq[p] =
          interpolation * (1.0f - mask) + extrapolation * mask;
    }
  } else {
    for (std::size_t p = 0; p < rope.half; ++p)
      rope.inv_freq[p] = 1.0f / freq[p];
  }
  rope.cos.resize(positions * rope.half);
  rope.sin.resize(positions * rope.half);
  for (std::size_t t = 0; t < positions; ++t) {
    for (std::size_t p = 0; p < rope.half; ++p) {
      const float angle = static_cast<float>(t) * rope.inv_freq[p];
      const float c = static_cast<float>(std::cos(static_cast<double>(angle)));
      const float s = static_cast<float>(std::sin(static_cast<double>(angle)));
      rope.cos[t * rope.half + p] = c * concentration;
      rope.sin[t * rope.half + p] = s * concentration;
    }
  }
  return rope;
}

void ApplyRope(float* x, std::size_t first, std::size_t count,
               std::size_t heads, std::size_t head_dim, const RopeTable& rope,
               float scale) {
  if (first + count > rope.positions)
    throw std::logic_error("RoPE table is shorter than the window");
  const std::size_t half = rope.half;
  for (std::size_t t = first; t < first + count; ++t) {
    const float* c = rope.cos.data() + t * half;
    const float* s = rope.sin.data() + t * half;
    for (std::size_t h = 0; h < heads; ++h) {
      float* row = x + (t * heads + h) * head_dim;
      for (std::size_t p = 0; p < half; ++p) {
        const float x1 = row[2 * p];
        const float x2 = row[2 * p + 1];
        const float o1 = x1 * c[p] - x2 * s[p];
        const float o2 = x2 * c[p] + x1 * s[p];
        row[2 * p] = o1 * scale;
        row[2 * p + 1] = o2 * scale;
      }
    }
  }
}

void BandedSinkAttention(const float* q, const float* k, const float* v,
                         const float* sinks, std::size_t tokens,
                         std::size_t heads, std::size_t kv_heads,
                         std::size_t head_dim, std::size_t left,
                         std::size_t right, std::size_t first,
                         std::size_t count, float* out) {
  if (tokens == 0 || count == 0)
    return;
  if (kv_heads == 0 || heads % kv_heads != 0 || first + count > tokens)
    throw std::logic_error("invalid attention geometry");
  AttentionRows(q, k, v, sinks, tokens, heads, kv_heads, head_dim, left, right,
                first, count, out);
}

void TopKSoftmax(const float* logits, std::size_t experts, std::size_t top_k,
                 std::int32_t* indices, float* weights) {
  if (top_k == 0 || top_k > experts)
    throw std::logic_error("invalid top-k");
  std::vector<std::int32_t> best;
  best.reserve(top_k + 1);
  for (std::size_t e = 0; e < experts; ++e) {
    const float value = logits[e];
    auto position = best.begin();
    while (position != best.end() && logits[*position] >= value)
      ++position;
    if (static_cast<std::size_t>(position - best.begin()) >= top_k)
      continue;
    best.insert(position, static_cast<std::int32_t>(e));
    if (best.size() > top_k)
      best.pop_back();
  }
  const float m = logits[best[0]];
  float sum = 0.0f;
  for (std::size_t i = 0; i < top_k; ++i) {
    indices[i] = best[i];
    weights[i] = std::exp(logits[best[i]] - m);
    sum += weights[i];
  }
  for (std::size_t i = 0; i < top_k; ++i)
    weights[i] = weights[i] / sum;
}

void ClampedSwiglu(const float* h, std::size_t rows, std::size_t width,
                   float alpha, float limit, float* out) {
  for (std::size_t r = 0; r < rows; ++r) {
    const float* gate = h + r * 2 * width;
    const float* linear = gate + width;
    float* o = out + r * width;
    for (std::size_t j = 0; j < width; ++j) {
      const float g = std::min(gate[j], limit);
      const float l = std::min(std::max(linear[j], -limit), limit);
      const float sigmoid = 1.0f / (1.0f + std::exp(-(alpha * g)));
      o[j] = (g * sigmoid) * (l + 1.0f);
    }
  }
}

void LogSoftmax(const float* x, std::size_t rows, std::size_t width,
                float* out) {
  for (std::size_t r = 0; r < rows; ++r) {
    const float* in = x + r * width;
    float* o = out + r * width;
    float m = -std::numeric_limits<float>::infinity();
    for (std::size_t j = 0; j < width; ++j)
      m = std::max(m, in[j]);
    float sum = 0.0f;
    for (std::size_t j = 0; j < width; ++j)
      sum += std::exp(in[j] - m);
    const float log_sum = std::log(sum);
    for (std::size_t j = 0; j < width; ++j)
      o[j] = (in[j] - m) - log_sum;
  }
}

}  // namespace privacy_filter::kernels
