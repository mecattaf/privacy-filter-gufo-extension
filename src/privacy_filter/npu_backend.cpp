// SPDX-License-Identifier: Apache-2.0
// The privacy-filter NPU backend: the CPU backend's host path with its
// matrix products moved onto a Gemm (gemm.hpp). On the Gemm: q/k/v (stacked)
// and o projections, and the experts grouped per layer: the (token, slot)
// rows sorted by expert, one Run with up to 128 gate/up calls and one with up
// to 128 down calls. On the host, with the CPU backend's FP32 kernels
// (cpu_kernels.hpp): token embeddings, RMSNorm, interleaved YaRN RoPE, sink
// and banded attention, the FP32 router and its top-4 softmax, biases,
// clamped SwiGLU, the weighted scatter-add, the final norm and the
// classifier. With the fp32 Gemm the result equals the CPU backend's bit for
// bit (privacy_filter.npu_forward checks it); the opf references are cited
// in cpu_backend.cpp. The batching follows gufo-org/lfm3-gufo-extension
// npu/d1.cpp and Gufo's embedding_gemma2/npu/encoder_npu.cpp (one forward
// per window, every row of a product in one Run; MIT).
#include <algorithm>
#include <cmath>
#include <gufo/ext/experimental/npu.hpp>
#include <gufo/ext/platform/prefault.hpp>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>

#include "backend.hpp"
#include "cpu_kernels.hpp"
#include "gemm.hpp"
#include "model_files.hpp"
#include "thread_pool.hpp"

namespace privacy_filter {
namespace {

using gufo::safetensors::Dtype;

npu::Format ToFormat(NpuNumberFormat f) {
  switch (f) {
    case NpuNumberFormat::kFp32:
      return npu::Format::kFp32;
    case NpuNumberFormat::kQ8:
      return npu::Format::kQ8;
    case NpuNumberFormat::kQ8x2:
      return npu::Format::kQ8x2;
    case NpuNumberFormat::kBfp16:
      return npu::Format::kBfp16;
  }
  return npu::Format::kBfp16;
}

std::vector<float> Transposed(const std::vector<float>& w, std::size_t out,
                              std::size_t in) {
  std::vector<float> t(w.size());
  for (std::size_t o = 0; o < out; ++o)
    for (std::size_t i = 0; i < in; ++i)
      t[i * out + o] = w[o * in + i];
  return t;
}

struct Layer {
  std::vector<float> input_norm, post_norm;
  std::vector<float> qkv_bias, o_bias, sinks;
  std::vector<float> router_t, router_bias;  // host FP32, as the CPU backend
  std::vector<float> gate_up_bias, down_bias;
  int qkv = -1, o = -1;
  std::vector<int> gate_up, down;  // Gemm ids per expert
};

npu::ModelShapes ShapesOf(const ModelConfig& c) {
  npu::ModelShapes s;
  s.layers = static_cast<int>(c.layers);
  s.hidden = static_cast<int>(c.hidden);
  s.experts = static_cast<int>(c.experts);
  s.intermediate = static_cast<int>(c.intermediate);
  s.q_out = static_cast<int>(c.heads * c.head_dim);
  s.kv_out = static_cast<int>(c.kv_heads * c.head_dim);
  s.labels = static_cast<int>(c.labels.size());
  s.vocab = static_cast<int>(c.vocab);
  return s;
}

class NpuBackend final : public Backend {
public:
  NpuBackend(const ModelFiles& model, const NpuBackendOptions& options)
      : config_(model.config()),
        pool_(options.threads ? options.threads
                              : std::min<std::size_t>(
                                    8, std::max(1U, std::thread::hardware_concurrency()))),
        max_window_(options.max_window),
        profile_(options.profile) {
    if (max_window_ == 0 || max_window_ > (std::size_t{1} << 20))
      throw std::invalid_argument("privacy-filter window must be 1..1048576");
    const npu::Format format = ToFormat(options.format);
    if (options.device) {
      DeviceGemmOptions device;
      device.device_index = options.device_index;
      device.arena = npu::PlanArena(ShapesOf(config_), format);
      gemm_ = CreateDeviceGemm(format, device);
      name_ = "npu-" + std::string(npu::FormatName(format));
    } else {
      gemm_ = CreateEmulatedGemm(format, pool_);
      name_ = "npu-emulated-" + std::string(npu::FormatName(format));
    }
    Load(model);
    rope_ = kernels::BuildRope(config_.head_dim, config_.rope_theta,
                               config_.rope_factor, config_.rope_initial_context,
                               config_.rope_ntk_alpha, config_.rope_ntk_beta,
                               max_window_);
    // opf AttentionBlock.qk_scale (model.py:570), as the CPU backend.
    qk_scale_ = static_cast<float>(
        1.0 / std::sqrt(std::sqrt(static_cast<double>(config_.head_dim))));
  }

  std::string_view Name() const override { return name_; }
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
    if (profile_)
      profile_->AddWindow(T);
    std::vector<float> x(T * H);
    {
      const StageProfile::Scope timer(profile_, Stage::embed);
      pool_.For(T, 64, [&](std::size_t a, std::size_t b) {
        for (std::size_t t = a; t < b; ++t) {
          const std::uint16_t* row = embedding_ + static_cast<std::size_t>(ids[t]) * H;
          for (std::size_t j = 0; j < H; ++j)
            x[t * H + j] = kernels::Bf16ToFloat(row[j]);
        }
      });
    }
    const bool full_taps = taps && !taps->router_only;
    if (taps) {
      const bool router_only = taps->router_only;
      *taps = ForwardTaps{};
      taps->router_only = router_only;
      if (full_taps)
        taps->embedding = x;
    }
    for (std::size_t l = 0; l < config_.layers; ++l) {
      Attention(layers_[l], static_cast<int>(l), &x);
      if (full_taps)
        taps->after_attention.push_back(x);
      Experts(layers_[l], static_cast<int>(l), &x, taps);
      if (full_taps)
        taps->after_mlp.push_back(x);
    }
    const StageProfile::Scope head_timer(profile_, Stage::final_head);
    std::vector<float> normed(T * H);
    const std::size_t labels = config_.labels.size();
    logits->assign(T * labels, 0.0f);
    pool_.For(T, 32, [&](std::size_t a, std::size_t b) {
      kernels::RmsNorm(x.data() + a * H, final_norm_.data(), normed.data() + a * H,
                       b - a, H, static_cast<float>(config_.rms_eps));
      kernels::Gemm(normed.data() + a * H, b - a, H, score_t_.data(), labels,
                    score_bias_.data(), logits->data() + a * labels);
    });
    if (full_taps)
      taps->final_norm = std::move(normed);
  }

private:
  void Load(const ModelFiles& model) {
    const std::size_t H = config_.hidden;
    const std::size_t q = config_.heads * config_.head_dim;
    const std::size_t kv = config_.kv_heads * config_.head_dim;
    const std::size_t E = config_.experts;
    const std::size_t I = config_.intermediate;
    const std::size_t labels = config_.labels.size();
    embedding_ = model.Get("model.embed_tokens.weight", Dtype::kBF16, {config_.vocab, H}).bf16();
    gufo::platform::PrefaultMappedRange(embedding_, config_.vocab * H * sizeof(std::uint16_t));
    final_norm_ = model.Get("model.norm.weight", Dtype::kBF16, {H}).ToFloat();
    score_t_ = Transposed(model.Get("score.weight", Dtype::kBF16, {labels, H}).ToFloat(),
                          labels, H);
    if (model.Contains("score.bias"))
      score_bias_ = model.Get("score.bias", Dtype::kBF16, {labels}).ToFloat();
    else
      score_bias_.assign(labels, 0.0f);
    layers_.resize(config_.layers);
    for (std::size_t l = 0; l < config_.layers; ++l) {
      const std::string p = "model.layers." + std::to_string(l) + ".";
      Layer& layer = layers_[l];
      layer.input_norm = model.Get(p + "input_layernorm.weight", Dtype::kBF16, {H}).ToFloat();
      layer.post_norm =
          model.Get(p + "post_attention_layernorm.weight", Dtype::kBF16, {H}).ToFloat();
      for (const auto& [name, n] :
           {std::pair<const char*, std::size_t>{"self_attn.q_proj.bias", q},
            {"self_attn.k_proj.bias", kv},
            {"self_attn.v_proj.bias", kv}}) {
        const auto b = model.Get(p + name, Dtype::kBF16, {n}).ToFloat();
        layer.qkv_bias.insert(layer.qkv_bias.end(), b.begin(), b.end());
      }
      layer.o_bias = model.Get(p + "self_attn.o_proj.bias", Dtype::kBF16, {H}).ToFloat();
      layer.sinks = model.Get(p + "self_attn.sinks", Dtype::kF32, {config_.heads}).ToFloat();
      layer.router_t = Transposed(
          model.Get(p + "mlp.router.weight", Dtype::kBF16, {E, H}).ToFloat(), E, H);
      layer.router_bias = model.Get(p + "mlp.router.bias", Dtype::kBF16, {E}).ToFloat();
      layer.gate_up_bias =
          model.Get(p + "mlp.experts.gate_up_proj_bias", Dtype::kBF16, {E, 2 * I}).ToFloat();
      layer.down_bias =
          model.Get(p + "mlp.experts.down_proj_bias", Dtype::kBF16, {E, H}).ToFloat();

      // q, k and v stacked into one [q + 2 kv, H] matrix (HF [out, in]).
      std::vector<std::uint16_t> qkv;
      qkv.reserve((q + 2 * kv) * H);
      for (const auto& [name, n] :
           {std::pair<const char*, std::size_t>{"self_attn.q_proj.weight", q},
            {"self_attn.k_proj.weight", kv},
            {"self_attn.v_proj.weight", kv}}) {
        const std::uint16_t* w = model.Get(p + name, Dtype::kBF16, {n, H}).bf16();
        qkv.insert(qkv.end(), w, w + n * H);
      }
      const std::uint16_t* o = model.Get(p + "self_attn.o_proj.weight", Dtype::kBF16, {H, q}).bf16();
      // Experts are stored [E, in, out]: element (o, i) at i * out + o.
      const std::uint16_t* gate_up =
          model.Get(p + "mlp.experts.gate_up_proj", Dtype::kBF16, {E, H, 2 * I}).bf16();
      const std::uint16_t* down =
          model.Get(p + "mlp.experts.down_proj", Dtype::kBF16, {E, I, H}).bf16();
      std::vector<MatrixView> views;
      views.push_back({static_cast<int>(q + 2 * kv), static_cast<int>(H), qkv.data(), H, 1});
      views.push_back({static_cast<int>(H), static_cast<int>(q), o, q, 1});
      for (std::size_t e = 0; e < E; ++e)
        views.push_back({static_cast<int>(2 * I), static_cast<int>(H),
                         gate_up + e * H * 2 * I, 1, 2 * I});
      for (std::size_t e = 0; e < E; ++e)
        views.push_back({static_cast<int>(H), static_cast<int>(I), down + e * I * H, 1, H});
      const auto ids = gemm_->Upload(views, static_cast<int>(l));
      layer.qkv = ids[0];
      layer.o = ids[1];
      layer.gate_up.assign(ids.begin() + 2, ids.begin() + 2 + static_cast<std::ptrdiff_t>(E));
      layer.down.assign(ids.begin() + 2 + static_cast<std::ptrdiff_t>(E), ids.end());
    }
  }

  // opf AttentionBlock.forward with the projections on the Gemm; the
  // arithmetic order of every host step is the CPU backend's.
  void Attention(const Layer& layer, int li, std::vector<float>* x) {
    const std::size_t T = x->size() / config_.hidden;
    const std::size_t H = config_.hidden;
    const std::size_t heads = config_.heads, kv_heads = config_.kv_heads;
    const std::size_t d = config_.head_dim;
    const std::size_t qn = heads * d, kvn = kv_heads * d, width = qn + 2 * kvn;
    std::vector<float> normed(T * H), qkv(T * width);
    {
      const StageProfile::Scope timer(profile_, Stage::attn_norm, li);
      pool_.For(T, 16, [&](std::size_t a, std::size_t b) {
        kernels::RmsNorm(x->data() + a * H, layer.input_norm.data(), normed.data() + a * H,
                         b - a, H, static_cast<float>(config_.rms_eps));
      });
    }
    const GemmCall qkv_call{layer.qkv, normed.data(), T, qkv.data()};
    RunGemm(Stage::qkv_gemm, li, {&qkv_call, 1});
    std::vector<float> q(T * qn), k(T * kvn), v(T * kvn);
    std::optional<StageProfile::Scope> timer;
    timer.emplace(profile_, Stage::qkv_bias_rope, li);
    pool_.For(T, 16, [&](std::size_t a, std::size_t b) {
      for (std::size_t t = a; t < b; ++t) {
        float* row = qkv.data() + t * width;
        for (std::size_t j = 0; j < width; ++j)
          row[j] = row[j] + layer.qkv_bias[j];
        std::copy(row, row + qn, q.data() + t * qn);
        std::copy(row + qn, row + qn + kvn, k.data() + t * kvn);
        std::copy(row + qn + kvn, row + width, v.data() + t * kvn);
      }
      kernels::ApplyRope(q.data(), a, b - a, heads, d, rope_, qk_scale_);
      kernels::ApplyRope(k.data(), a, b - a, kv_heads, d, rope_, qk_scale_);
    });
    std::vector<float> attended(T * qn);
    timer.emplace(profile_, Stage::attention, li);
    pool_.For(T, 8, [&](std::size_t a, std::size_t b) {
      kernels::BandedSinkAttention(q.data(), k.data(), v.data(), layer.sinks.data(), T,
                                   heads, kv_heads, d, config_.left_context,
                                   config_.right_context, a, b - a, attended.data());
    });
    std::vector<float> projected(T * H);
    timer.reset();
    const GemmCall o_call{layer.o, attended.data(), T, projected.data()};
    RunGemm(Stage::o_gemm, li, {&o_call, 1});
    timer.emplace(profile_, Stage::o_residual, li);
    pool_.For(T, 16, [&](std::size_t a, std::size_t b) {
      for (std::size_t t = a; t < b; ++t)
        for (std::size_t j = 0; j < H; ++j) {
          const std::size_t i = t * H + j;
          projected[i] = projected[i] + layer.o_bias[j];
          (*x)[i] = (*x)[i] + projected[i];
        }
    });
  }

  // opf MLPBlock.forward with the expert products grouped on the Gemm.
  void Experts(const Layer& layer, int li, std::vector<float>* x, ForwardTaps* taps) {
    const std::size_t T = x->size() / config_.hidden;
    const std::size_t H = config_.hidden;
    const std::size_t E = config_.experts;
    const std::size_t K = config_.experts_per_token;
    const std::size_t I = config_.intermediate;
    std::vector<float> normed(T * H), router(T * E), weights(T * K);
    std::vector<std::int32_t> chosen(T * K);
    std::optional<StageProfile::Scope> timer;
    // Two loops (norm; router and top-k) so each stage has its own timer;
    // every row is computed independently of the chunking.
    if (profile_) {
      timer.emplace(profile_, Stage::mlp_norm, li);
      pool_.For(T, 16, [&](std::size_t a, std::size_t b) {
        kernels::RmsNorm(x->data() + a * H, layer.post_norm.data(), normed.data() + a * H,
                         b - a, H, static_cast<float>(config_.rms_eps));
      });
      timer.emplace(profile_, Stage::router_topk, li);
      pool_.For(T, 16, [&](std::size_t a, std::size_t b) {
        kernels::Gemm(normed.data() + a * H, b - a, H, layer.router_t.data(), E,
                      layer.router_bias.data(), router.data() + a * E);
        for (std::size_t t = a; t < b; ++t)
          kernels::TopKSoftmax(router.data() + t * E, E, K, chosen.data() + t * K,
                               weights.data() + t * K);
      });
      timer.reset();
    } else {
      pool_.For(T, 16, [&](std::size_t a, std::size_t b) {
        kernels::RmsNorm(x->data() + a * H, layer.post_norm.data(), normed.data() + a * H,
                         b - a, H, static_cast<float>(config_.rms_eps));
        kernels::Gemm(normed.data() + a * H, b - a, H, layer.router_t.data(), E,
                      layer.router_bias.data(), router.data() + a * E);
        for (std::size_t t = a; t < b; ++t)
          kernels::TopKSoftmax(router.data() + t * E, E, K, chosen.data() + t * K,
                               weights.data() + t * K);
      });
    }
    if (taps) {
      taps->router_experts.push_back(chosen);
      taps->router_weights.push_back(weights);
    }
    // (token, slot) pairs grouped by expert, token order within an expert.
    timer.emplace(profile_, Stage::expert_gather, li);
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
    const std::size_t P = T * K;
    std::vector<float> rows(P * H), hidden(P * 2 * I);
    pool_.For(P, 64, [&](std::size_t a, std::size_t b) {
      for (std::size_t r = a; r < b; ++r) {
        const std::size_t token = pairs[r] / K;
        std::copy(normed.data() + token * H, normed.data() + (token + 1) * H,
                  rows.data() + r * H);
      }
    });
    std::vector<GemmCall> calls;
    for (std::size_t e = 0; e < E; ++e) {
      const std::size_t n = offsets[e + 1] - offsets[e];
      if (n)
        calls.push_back({layer.gate_up[e], rows.data() + offsets[e] * H, n,
                         hidden.data() + offsets[e] * 2 * I});
    }
    if (profile_) {
      profile_->AddPairs(P);
      profile_->AddActiveExperts(static_cast<std::size_t>(li), calls.size());
    }
    timer.reset();
    RunGemm(Stage::gate_up_gemm, li, calls);
    std::vector<float> activated(P * I), out(P * H);
    timer.emplace(profile_, Stage::bias_swiglu, li);
    pool_.For(E, 1, [&](std::size_t a, std::size_t b) {
      for (std::size_t e = a; e < b; ++e) {
        const std::size_t n = offsets[e + 1] - offsets[e];
        float* h = hidden.data() + offsets[e] * 2 * I;
        const float* bias = layer.gate_up_bias.data() + e * 2 * I;
        for (std::size_t r = 0; r < n; ++r)
          for (std::size_t j = 0; j < 2 * I; ++j)
            h[r * 2 * I + j] = h[r * 2 * I + j] + bias[j];
        kernels::ClampedSwiglu(h, n, I, config_.swiglu_alpha, config_.swiglu_limit,
                               activated.data() + offsets[e] * I);
      }
    });
    timer.reset();
    calls.clear();
    for (std::size_t e = 0; e < E; ++e) {
      const std::size_t n = offsets[e + 1] - offsets[e];
      if (n)
        calls.push_back({layer.down[e], activated.data() + offsets[e] * I, n,
                         out.data() + offsets[e] * H});
    }
    RunGemm(Stage::down_gemm, li, calls);
    // Down biases, then each pair's output into its (token, slot) place.
    std::vector<float> slots(P * H);
    timer.emplace(profile_, Stage::down_scatter, li);
    pool_.For(E, 1, [&](std::size_t a, std::size_t b) {
      for (std::size_t e = a; e < b; ++e) {
        const float* bias = layer.down_bias.data() + e * H;
        for (std::size_t r = offsets[e]; r < offsets[e + 1]; ++r) {
          float* dst = slots.data() + pairs[r] * H;
          const float* src = out.data() + r * H;
          for (std::size_t j = 0; j < H; ++j)
            dst[j] = src[j] + bias[j];
        }
      }
    });
    // Weighted sum in slot order and the residual, as the CPU backend.
    timer.emplace(profile_, Stage::weighted_sum, li);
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

  // Gemm::Run, timed as `stage`; with a profile also the Run, call and row
  // counts of the Gemm over this one Run.
  void RunGemm(Stage stage, int layer, std::span<const GemmCall> calls) {
    if (!profile_) {
      gemm_->Run(calls);
      return;
    }
    const GemmCounters before = gemm_->counters();
    {
      const StageProfile::Scope timer(profile_, stage, layer);
      gemm_->Run(calls);
    }
    const GemmCounters after = gemm_->counters();
    profile_->AddGemm(stage, after.runs - before.runs, after.calls - before.calls,
                      after.rows - before.rows);
  }

  ModelConfig config_;
  ThreadPool pool_;
  std::size_t max_window_;
  StageProfile* profile_ = nullptr;
  std::unique_ptr<Gemm> gemm_;
  std::string name_;
  const std::uint16_t* embedding_ = nullptr;
  std::vector<float> final_norm_, score_t_, score_bias_;
  std::vector<Layer> layers_;
  kernels::RopeTable rope_;
  float qk_scale_ = 1.0f;
};

}  // namespace

std::unique_ptr<Backend> CreateNpuBackend(const ModelFiles& model,
                                          const NpuBackendOptions& options) {
  return std::make_unique<NpuBackend>(model, options);
}

std::optional<NpuNumberFormat> ParseNpuNumberFormat(std::string_view name) {
  if (name == "fp32")
    return NpuNumberFormat::kFp32;
  if (name == "q8")
    return NpuNumberFormat::kQ8;
  if (name == "q8x2")
    return NpuNumberFormat::kQ8x2;
  if (name == "bfp16")
    return NpuNumberFormat::kBfp16;
  return std::nullopt;
}

bool NpuDevicePresent() { return !gufo::npu::ProbeDevices().empty(); }

}  // namespace privacy_filter
