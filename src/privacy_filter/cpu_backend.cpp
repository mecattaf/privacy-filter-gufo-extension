// SPDX-License-Identifier: Apache-2.0
// FP32 CPU forward pass of openai/privacy-filter from the Hugging Face BF16
// checkpoint. Layer structure follows opf Transformer/TransformerBlock
// (github.com/openai/privacy-filter @ f7f00ca7, opf/_model/model.py,
// Apache-2.0) with the HF tensor names of transformers'
// convert_openai_privacy_filter_weights_to_hf.py (q/k/v split from qkv,
// sinks multiplied by ln 2, score.bias added as zeros). The grouped expert
// pass (tokens sorted by expert, one GEMM per expert, fixed-order combine)
// follows the routing structure of mecattaf/hy-memory-gufo-extension's MoE
// path (Apache-2.0), on the CPU.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "backend.hpp"
#include "cpu_kernels.hpp"
#include "model_files.hpp"
#include "thread_pool.hpp"

namespace privacy_filter {
namespace {

using gufo::safetensors::Dtype;

// HF Linear stores [out, in]; the kernels want [in, out].
std::vector<float> Transposed(const std::vector<float>& w, std::size_t out,
                              std::size_t in) {
  std::vector<float> t(w.size());
  for (std::size_t o = 0; o < out; ++o)
    for (std::size_t i = 0; i < in; ++i)
      t[i * out + o] = w[o * in + i];
  return t;
}

struct Layer {
  std::vector<float> input_norm;
  std::vector<float> post_norm;
  // q, k and v concatenated along the output (opf qkv layout): [640, 1152].
  std::vector<float> qkv_t;
  std::vector<float> qkv_bias;
  std::vector<float> o_t;  // [896, 640]
  std::vector<float> o_bias;
  std::vector<float> sinks;     // [14], natural-log logits
  std::vector<float> router_t;  // [640, 128]
  std::vector<float> router_bias;
  const std::uint16_t* gate_up = nullptr;  // [128, 640, 1280] BF16
  const std::uint16_t* down = nullptr;     // [128, 640, 640] BF16
  std::vector<float> gate_up_bias;         // [128, 1280]
  std::vector<float> down_bias;            // [128, 640]
};

class CpuBackend final : public Backend {
public:
  CpuBackend(const ModelFiles& model, const CpuBackendOptions& options)
      : config_(model.config()),
        pool_(options.threads ? options.threads
                              : std::min<std::size_t>(
                                    8, std::max(1U, std::thread::hardware_concurrency()))),
        max_window_(options.max_window) {
    if (max_window_ == 0 || max_window_ > (std::size_t{1} << 20))
      throw std::invalid_argument("privacy-filter window must be 1..1048576");
    const std::size_t H = config_.hidden;
    const std::size_t q = config_.heads * config_.head_dim;
    const std::size_t kv = config_.kv_heads * config_.head_dim;
    const std::size_t E = config_.experts;
    const std::size_t I = config_.intermediate;
    const std::size_t labels = config_.labels.size();
    embedding_ = model.Get("model.embed_tokens.weight", Dtype::kBF16,
                           {config_.vocab, H})
                     .bf16();
    final_norm_ = model.Get("model.norm.weight", Dtype::kBF16, {H}).ToFloat();
    score_t_ = Transposed(
        model.Get("score.weight", Dtype::kBF16, {labels, H}).ToFloat(), labels,
        H);
    if (model.Contains("score.bias"))
      score_bias_ =
          model.Get("score.bias", Dtype::kBF16, {labels}).ToFloat();
    else
      score_bias_.assign(labels, 0.0f);
    layers_.resize(config_.layers);
    for (std::size_t l = 0; l < config_.layers; ++l) {
      const std::string p = "model.layers." + std::to_string(l) + ".";
      Layer& layer = layers_[l];
      layer.input_norm =
          model.Get(p + "input_layernorm.weight", Dtype::kBF16, {H}).ToFloat();
      layer.post_norm =
          model.Get(p + "post_attention_layernorm.weight", Dtype::kBF16, {H})
              .ToFloat();
      const auto wq =
          model.Get(p + "self_attn.q_proj.weight", Dtype::kBF16, {q, H})
              .ToFloat();
      const auto wk =
          model.Get(p + "self_attn.k_proj.weight", Dtype::kBF16, {kv, H})
              .ToFloat();
      const auto wv =
          model.Get(p + "self_attn.v_proj.weight", Dtype::kBF16, {kv, H})
              .ToFloat();
      std::vector<float> qkv;
      qkv.reserve(wq.size() + wk.size() + wv.size());
      qkv.insert(qkv.end(), wq.begin(), wq.end());
      qkv.insert(qkv.end(), wk.begin(), wk.end());
      qkv.insert(qkv.end(), wv.begin(), wv.end());
      layer.qkv_t = Transposed(qkv, q + 2 * kv, H);
      for (const char* name :
           {"self_attn.q_proj.bias", "self_attn.k_proj.bias",
            "self_attn.v_proj.bias"}) {
        const std::size_t n = std::string(name).find("q_proj") !=
                                      std::string::npos
                                  ? q
                                  : kv;
        const auto b = model.Get(p + name, Dtype::kBF16, {n}).ToFloat();
        layer.qkv_bias.insert(layer.qkv_bias.end(), b.begin(), b.end());
      }
      layer.o_t = Transposed(
          model.Get(p + "self_attn.o_proj.weight", Dtype::kBF16, {H, q})
              .ToFloat(),
          H, q);
      layer.o_bias =
          model.Get(p + "self_attn.o_proj.bias", Dtype::kBF16, {H}).ToFloat();
      layer.sinks =
          model.Get(p + "self_attn.sinks", Dtype::kF32, {config_.heads})
              .ToFloat();
      layer.router_t = Transposed(
          model.Get(p + "mlp.router.weight", Dtype::kBF16, {E, H}).ToFloat(),
          E, H);
      layer.router_bias =
          model.Get(p + "mlp.router.bias", Dtype::kBF16, {E}).ToFloat();
      layer.gate_up = model
                          .Get(p + "mlp.experts.gate_up_proj", Dtype::kBF16,
                               {E, H, 2 * I})
                          .bf16();
      layer.down =
          model.Get(p + "mlp.experts.down_proj", Dtype::kBF16, {E, I, H})
              .bf16();
      layer.gate_up_bias =
          model.Get(p + "mlp.experts.gate_up_proj_bias", Dtype::kBF16,
                    {E, 2 * I})
              .ToFloat();
      layer.down_bias =
          model.Get(p + "mlp.experts.down_proj_bias", Dtype::kBF16, {E, H})
              .ToFloat();
    }
    if (options.prefault_experts)
      PrefaultExperts();
    rope_ = kernels::BuildRope(config_.head_dim, config_.rope_theta,
                               config_.rope_factor,
                               config_.rope_initial_context,
                               config_.rope_ntk_alpha, config_.rope_ntk_beta,
                               max_window_);
    // opf AttentionBlock.qk_scale = 1 / sqrt(sqrt(head_dim)) (model.py:570).
    qk_scale_ = static_cast<float>(
        1.0 / std::sqrt(std::sqrt(static_cast<double>(config_.head_dim))));
  }

  std::string_view Name() const override { return "cpu"; }
  std::size_t MaxWindow() const override { return max_window_; }

  void Forward(std::span<const std::int32_t> ids, std::vector<float>* logits,
               ForwardTaps* taps) override {
    const std::size_t T = ids.size();
    if (T == 0) {
      logits->clear();
      return;
    }
    if (T > max_window_)
      throw std::invalid_argument("privacy-filter window longer than " +
                                  std::to_string(max_window_) + " tokens");
    const std::size_t H = config_.hidden;
    for (const auto id : ids)
      if (id < 0 || static_cast<std::size_t>(id) >= config_.vocab)
        throw std::invalid_argument("token id out of range");

    std::vector<float> x(T * H);
    pool_.For(T, 64, [&](std::size_t a, std::size_t b) {
      for (std::size_t t = a; t < b; ++t) {
        const std::uint16_t* row =
            embedding_ + static_cast<std::size_t>(ids[t]) * H;
        for (std::size_t j = 0; j < H; ++j)
          x[t * H + j] = kernels::Bf16ToFloat(row[j]);
      }
    });
    if (taps) {
      *taps = ForwardTaps{};
      taps->embedding = x;
    }
    for (std::size_t l = 0; l < config_.layers; ++l) {
      Attention(layers_[l], &x);
      if (taps)
        taps->after_attention.push_back(x);
      Experts(layers_[l], &x, taps);
      if (taps)
        taps->after_mlp.push_back(x);
    }
    std::vector<float> normed(T * H);
    const std::size_t labels = config_.labels.size();
    logits->assign(T * labels, 0.0f);
    pool_.For(T, 32, [&](std::size_t a, std::size_t b) {
      kernels::RmsNorm(x.data() + a * H, final_norm_.data(),
                       normed.data() + a * H, b - a, H,
                       static_cast<float>(config_.rms_eps));
      kernels::Gemm(normed.data() + a * H, b - a, H, score_t_.data(), labels,
                    score_bias_.data(), logits->data() + a * labels);
    });
    if (taps)
      taps->final_norm = std::move(normed);
  }

private:
  // Touch one byte per 4 KiB of every expert table, in parallel. The tables
  // stay mapped (2.5 GB); this only moves their first-use page faults from
  // the first requests to load time. Measured before this existed: a first
  // 34-token request with the weights on NFS took 19 s, a warm one 0.08 s.
  void PrefaultExperts() {
    const std::size_t E = config_.experts;
    const std::size_t H = config_.hidden;
    const std::size_t I = config_.intermediate;
    const std::size_t gate_up_bytes = E * H * 2 * I * sizeof(std::uint16_t);
    const std::size_t down_bytes = E * I * H * sizeof(std::uint16_t);
    constexpr std::size_t kPiece = std::size_t{1} << 20;
    constexpr std::size_t kPage = 4096;
    std::vector<std::pair<const unsigned char*, std::size_t>> pieces;
    auto add = [&](const std::uint16_t* table, std::size_t bytes) {
      const auto* base = reinterpret_cast<const unsigned char*>(table);
      for (std::size_t offset = 0; offset < bytes; offset += kPiece)
        pieces.emplace_back(base + offset, std::min(kPiece, bytes - offset));
    };
    for (const Layer& layer : layers_) {
      add(layer.gate_up, gate_up_bytes);
      add(layer.down, down_bytes);
    }
    std::atomic<unsigned> sink{0};
    pool_.For(pieces.size(), 8, [&](std::size_t a, std::size_t b) {
      unsigned sum = 0;
      for (std::size_t i = a; i < b; ++i)
        for (std::size_t offset = 0; offset < pieces[i].second; offset += kPage)
          sum += *static_cast<const volatile unsigned char*>(pieces[i].first +
                                                            offset);
      sink.fetch_add(sum, std::memory_order_relaxed);
    });
  }

  // opf AttentionBlock.forward (model.py:583-659).
  void Attention(const Layer& layer, std::vector<float>* x) {
    const std::size_t T = x->size() / config_.hidden;
    const std::size_t H = config_.hidden;
    const std::size_t heads = config_.heads;
    const std::size_t kv_heads = config_.kv_heads;
    const std::size_t d = config_.head_dim;
    const std::size_t qn = heads * d;
    const std::size_t kvn = kv_heads * d;
    const std::size_t width = qn + 2 * kvn;
    std::vector<float> normed(T * H);
    std::vector<float> qkv(T * width);
    std::vector<float> q(T * qn);
    std::vector<float> k(T * kvn);
    std::vector<float> v(T * kvn);
    pool_.For(T, 16, [&](std::size_t a, std::size_t b) {
      kernels::RmsNorm(x->data() + a * H, layer.input_norm.data(),
                       normed.data() + a * H, b - a, H,
                       static_cast<float>(config_.rms_eps));
      kernels::Gemm(normed.data() + a * H, b - a, H, layer.qkv_t.data(),
                    width, layer.qkv_bias.data(), qkv.data() + a * width);
      for (std::size_t t = a; t < b; ++t) {
        const float* row = qkv.data() + t * width;
        std::copy(row, row + qn, q.data() + t * qn);
        std::copy(row + qn, row + qn + kvn, k.data() + t * kvn);
        std::copy(row + qn + kvn, row + width, v.data() + t * kvn);
      }
      kernels::ApplyRope(q.data(), a, b - a, heads, d, rope_, qk_scale_);
      kernels::ApplyRope(k.data(), a, b - a, kv_heads, d, rope_, qk_scale_);
    });
    std::vector<float> attended(T * qn);
    pool_.For(T, 8, [&](std::size_t a, std::size_t b) {
      kernels::BandedSinkAttention(q.data(), k.data(), v.data(),
                                   layer.sinks.data(), T, heads, kv_heads, d,
                                   config_.left_context, config_.right_context,
                                   a, b - a, attended.data());
    });
    std::vector<float> projected(T * H);
    pool_.For(T, 16, [&](std::size_t a, std::size_t b) {
      kernels::Gemm(attended.data() + a * qn, b - a, qn, layer.o_t.data(), H,
                    layer.o_bias.data(), projected.data() + a * H);
      for (std::size_t i = a * H; i < b * H; ++i)
        (*x)[i] = (*x)[i] + projected[i];
    });
  }

  // opf MLPBlock.forward, CPU branch (model.py:737-888): FP32 router, top-k
  // softmax, per-expert gate_up -> clamped SwiGLU -> down, weighted sum in
  // slot order, residual. The opf weights/k then *k scaling is exact in FP32
  // and omitted.
  void Experts(const Layer& layer, std::vector<float>* x, ForwardTaps* taps) {
    const std::size_t T = x->size() / config_.hidden;
    const std::size_t H = config_.hidden;
    const std::size_t E = config_.experts;
    const std::size_t K = config_.experts_per_token;
    const std::size_t I = config_.intermediate;
    std::vector<float> normed(T * H);
    std::vector<float> router(T * E);
    std::vector<std::int32_t> chosen(T * K);
    std::vector<float> weights(T * K);
    pool_.For(T, 16, [&](std::size_t a, std::size_t b) {
      kernels::RmsNorm(x->data() + a * H, layer.post_norm.data(),
                       normed.data() + a * H, b - a, H,
                       static_cast<float>(config_.rms_eps));
      kernels::Gemm(normed.data() + a * H, b - a, H, layer.router_t.data(), E,
                    layer.router_bias.data(), router.data() + a * E);
      for (std::size_t t = a; t < b; ++t)
        kernels::TopKSoftmax(router.data() + t * E, E, K,
                             chosen.data() + t * K, weights.data() + t * K);
    });
    if (taps) {
      taps->router_experts.push_back(chosen);
      taps->router_weights.push_back(weights);
    }
    // Group (token, slot) pairs by expert, in token order within an expert.
    std::vector<std::size_t> offsets(E + 1, 0);
    for (const auto e : chosen)
      ++offsets[static_cast<std::size_t>(e) + 1];
    for (std::size_t e = 0; e < E; ++e)
      offsets[e + 1] += offsets[e];
    std::vector<std::size_t> pairs(T * K);
    {
      std::vector<std::size_t> cursor(offsets.begin(), offsets.end() - 1);
      for (std::size_t i = 0; i < T * K; ++i)
        pairs[cursor[static_cast<std::size_t>(chosen[i])]++] = i;
    }
    // slots[t * K + s] holds expert chosen[t, s]'s output for token t.
    std::vector<float> slots(T * K * H);
    pool_.For(E, 1, [&](std::size_t a, std::size_t b) {
      std::vector<float> rows, hidden, activated, out;
      for (std::size_t e = a; e < b; ++e) {
        const std::size_t n = offsets[e + 1] - offsets[e];
        if (n == 0)
          continue;
        rows.resize(n * H);
        for (std::size_t r = 0; r < n; ++r) {
          const std::size_t token = pairs[offsets[e] + r] / K;
          std::copy(normed.data() + token * H, normed.data() + (token + 1) * H,
                    rows.data() + r * H);
        }
        hidden.resize(n * 2 * I);
        kernels::Gemm(rows.data(), n, H, layer.gate_up + e * H * 2 * I, 2 * I,
                      layer.gate_up_bias.data() + e * 2 * I, hidden.data());
        activated.resize(n * I);
        kernels::ClampedSwiglu(hidden.data(), n, I, config_.swiglu_alpha,
                               config_.swiglu_limit, activated.data());
        out.resize(n * H);
        kernels::Gemm(activated.data(), n, I, layer.down + e * I * H, H,
                      layer.down_bias.data() + e * H, out.data());
        for (std::size_t r = 0; r < n; ++r) {
          const std::size_t pair = pairs[offsets[e] + r];
          std::copy(out.data() + r * H, out.data() + (r + 1) * H,
                    slots.data() + pair * H);
        }
      }
    });
    pool_.For(T, 64, [&](std::size_t a, std::size_t b) {
      for (std::size_t t = a; t < b; ++t) {
        float* row = x->data() + t * H;
        for (std::size_t j = 0; j < H; ++j) {
          float sum = 0.0f;
          for (std::size_t s = 0; s < K; ++s)
            sum += slots[(t * K + s) * H + j] * weights[t * K + s];
          row[j] = row[j] + sum;
        }
      }
    });
  }

  ModelConfig config_;
  ThreadPool pool_;
  std::size_t max_window_;
  const std::uint16_t* embedding_ = nullptr;
  std::vector<float> final_norm_;
  std::vector<float> score_t_;
  std::vector<float> score_bias_;
  std::vector<Layer> layers_;
  kernels::RopeTable rope_;
  float qk_scale_ = 1.0f;
};

}  // namespace

std::unique_ptr<Backend> CreateCpuBackend(const ModelFiles& model,
                                          const CpuBackendOptions& options) {
  return std::make_unique<CpuBackend>(model, options);
}

}  // namespace privacy_filter
