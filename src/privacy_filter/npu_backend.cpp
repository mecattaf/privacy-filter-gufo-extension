// SPDX-License-Identifier: Apache-2.0
// The privacy-filter NPU backend: the CPU backend's host path with its
// matrix products moved onto a Gemm (gemm.hpp). On the Gemm: q/k/v (stacked)
// and o projections, and the experts grouped per layer: the (token, slot)
// rows sorted by expert, one Run with every active gate/up matrix and one
// with every active down matrix. A matrix is one expert (pack geometry
// 1x1x1, the 0.1.0 layout) or a pack of experts (npu_plan.hpp,
// PackGeometry; default 3x4x8: 11 gate/up and 6 down packs per layer, one
// call per active pack). Packs hold consecutive experts, so rows sorted by
// expert are sorted by pack for both the gate/up and the down packs. On the host, with the CPU backend's FP32 kernels
// (cpu_kernels.hpp): token embeddings, RMSNorm, interleaved YaRN RoPE, sink
// and banded attention, the FP32 router and its top-4 softmax, biases,
// clamped SwiGLU, the weighted scatter-add, the final norm and the
// classifier. With the fp32 Gemm the result equals the CPU backend's bit for
// bit (privacy_filter.npu_forward checks it); the opf references are cited
// in cpu_backend.cpp. The batching follows gufo-org/lfm3-gufo-extension
// npu/d1.cpp and Gufo's embedding_gemma2/npu/encoder_npu.cpp (one forward
// per window, every row of a product in one Run; MIT). ForwardBatch runs
// several windows as segments of one pass: embedding, norms, router,
// experts and head over all rows; RoPE and attention per segment. Every
// per-window and per-layer buffer is a grow-only workspace member.
#include <algorithm>
#include <chrono>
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
  // Gemm ids per expert (geometry 1x1x1) or per pack.
  std::vector<int> gate_up, down;
};

// A grow-only buffer: at least n elements, contents kept.
template<typename T>
T* Grow(std::vector<T>& v, std::size_t n) {
  if (v.size() < n)
    v.resize(n);
  return v.data();
}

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
        profile_(options.profile),
        pack_(options.pack),
        fast_(options.host_kernels == NpuHostKernels::kFast),
        small_band_(options.small_band_max_tokens) {
    if (max_window_ == 0 || max_window_ > (std::size_t{1} << 20))
      throw std::invalid_argument("privacy-filter window must be 1..1048576");
    npu::CheckPackGeometry(pack_);
    const npu::Format format = ToFormat(options.format);
    if ((format == npu::Format::kQ8 || format == npu::Format::kQ8x2) && !pack_.plain())
      throw std::invalid_argument(
          "privacy-filter NPU: number format " + std::string(npu::FormatName(format)) +
          " supports only pack geometry 1x1x1 (packed expert matrices need bfp16); got " +
          npu::PackGeometryName(pack_));
    if (options.device) {
      DeviceGemmOptions device;
      device.device_index = options.device_index;
      device.arena = npu::PlanArena(ShapesOf(config_), format, pack_);
      device.epilogue = options.epilogue;
      gemm_ = CreateDeviceGemm(format, device);
      name_ = "npu-" + std::string(npu::FormatName(format));
    } else {
      gemm_ = CreateEmulatedGemm(format, pool_);
      name_ = "npu-emulated-" + std::string(npu::FormatName(format));
    }
    gemm_->SetTiming(profile_ != nullptr);
    // The fp32 emulation multiplies by the mapped expert tensors in place.
    Load(model, options.release_tables && format != npu::Format::kFp32);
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
    if (ids.empty()) {
      logits->clear();
      return;
    }
    if (ids.size() > max_window_)
      throw std::invalid_argument("privacy-filter window longer than " +
                                  std::to_string(max_window_) + " tokens");
    segments_.assign(1, Segment{0, ids.size()});
    Pass(ids, logits, taps);
  }

  void ForwardBatch(std::span<const std::span<const std::int32_t>> windows,
                    std::vector<std::vector<float>>* logits) override {
    logits->resize(windows.size());
    segments_.clear();
    batch_ids_.clear();
    for (const auto& w : windows) {
      if (w.size() > max_window_)
        throw std::invalid_argument("privacy-filter window longer than " +
                                    std::to_string(max_window_) + " tokens");
      if (!w.empty())
        segments_.push_back(Segment{batch_ids_.size(), w.size()});
      batch_ids_.insert(batch_ids_.end(), w.begin(), w.end());
    }
    if (batch_ids_.empty()) {
      for (auto& l : *logits)
        l.clear();
      return;
    }
    Pass(batch_ids_, &batch_logits_, nullptr);
    const std::size_t labels = config_.labels.size();
    std::size_t at = 0;
    for (std::size_t i = 0; i < windows.size(); ++i) {
      const std::size_t n = windows[i].size() * labels;
      (*logits)[i].assign(batch_logits_.begin() + static_cast<std::ptrdiff_t>(at),
                          batch_logits_.begin() + static_cast<std::ptrdiff_t>(at + n));
      at += n;
    }
  }

private:
  // A window of the pass: rows [begin, begin + length), positions from 0.
  struct Segment {
    std::size_t begin = 0, length = 0;
  };

  // Every per-window and per-layer buffer, grown to the largest pass seen.
  struct Workspace {
    std::vector<float> x, normed, qkv, q, k, v, attended, projected;
    std::vector<float> router, weights, rows, hidden, activated, out, slots;
    std::vector<std::int32_t> chosen;
    std::vector<std::size_t> offsets, pairs, cursor;
    std::vector<std::uint8_t> member_gate_up, member_down;
    std::vector<GemmCall> calls, pieces;
  };

  // One pass over the rows of segments_ (ids: all of them, concatenated).
  void Pass(std::span<const std::int32_t> ids, std::vector<float>* logits,
            ForwardTaps* taps) {
    const std::size_t T = ids.size();
    const std::size_t H = config_.hidden;
    for (const auto id : ids)
      if (id < 0 || static_cast<std::size_t>(id) >= config_.vocab)
        throw std::invalid_argument("token id out of range");
    tokens_ = T;
    if (profile_)
      for (const auto& seg : segments_)
        profile_->AddWindow(seg.length);
    float* x = Grow(ws_.x, T * H);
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
        taps->embedding.assign(x, x + T * H);
    }
    for (std::size_t l = 0; l < config_.layers; ++l) {
      Attention(layers_[l], static_cast<int>(l), T);
      if (full_taps)
        taps->after_attention.emplace_back(x, x + T * H);
      Experts(layers_[l], static_cast<int>(l), T, taps);
      if (full_taps)
        taps->after_mlp.emplace_back(x, x + T * H);
    }
    const StageProfile::Scope head_timer(profile_, Stage::final_head);
    float* normed = Grow(ws_.normed, T * H);
    const std::size_t labels = config_.labels.size();
    logits->assign(T * labels, 0.0f);
    pool_.For(T, 32, [&](std::size_t a, std::size_t b) {
      kernels::RmsNorm(x + a * H, final_norm_.data(), normed + a * H, b - a, H,
                       static_cast<float>(config_.rms_eps));
      kernels::Gemm(normed + a * H, b - a, H, score_t_.data(), labels,
                    score_bias_.data(), logits->data() + a * labels);
    });
    if (full_taps)
      taps->final_norm.assign(normed, normed + T * H);
  }

  void Load(const ModelFiles& model, bool release_tables) {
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
    const npu::LayerPacks packs = npu::PacksOf(ShapesOf(config_), pack_);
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
      const TensorView gate_up_tensor =
          model.Get(p + "mlp.experts.gate_up_proj", Dtype::kBF16, {E, H, 2 * I});
      const TensorView down_tensor =
          model.Get(p + "mlp.experts.down_proj", Dtype::kBF16, {E, I, H});
      const std::uint16_t* gate_up = gate_up_tensor.bf16();
      const std::uint16_t* down = down_tensor.bf16();
      // The layer's expert tables leave the resident set as soon as the layer
      // is uploaded, so loading never holds more than one layer of them (the
      // mapping stays valid; a later read faults the pages back in).
      auto release_layer = [&] {
        if (!release_tables)
          return;
        gufo::platform::ReleaseMappedPages(gate_up, static_cast<std::size_t>(gate_up_tensor.bytes));
        gufo::platform::ReleaseMappedPages(down, static_cast<std::size_t>(down_tensor.bytes));
      };
      std::vector<MatrixView> views;
      views.push_back({static_cast<int>(q + 2 * kv), static_cast<int>(H), qkv.data(), H, 1});
      views.push_back({static_cast<int>(H), static_cast<int>(q), o, q, 1});
      std::vector<MatrixView> gate_up_views, down_views;
      for (std::size_t e = 0; e < E; ++e)
        gate_up_views.push_back({static_cast<int>(2 * I), static_cast<int>(H),
                                 gate_up + e * H * 2 * I, 1, 2 * I});
      for (std::size_t e = 0; e < E; ++e)
        down_views.push_back({static_cast<int>(H), static_cast<int>(I), down + e * I * H, 1, H});
      if (pack_.plain()) {
        // The 0.1.0 layout: one Upload of q/k/v, o and every expert matrix.
        views.insert(views.end(), gate_up_views.begin(), gate_up_views.end());
        views.insert(views.end(), down_views.begin(), down_views.end());
        const auto ids = gemm_->Upload(views, static_cast<int>(l));
        layer.qkv = ids[0];
        layer.o = ids[1];
        layer.gate_up.assign(ids.begin() + 2, ids.begin() + 2 + static_cast<std::ptrdiff_t>(E));
        layer.down.assign(ids.begin() + 2 + static_cast<std::ptrdiff_t>(E), ids.end());
        release_layer();
        continue;
      }
      const auto ids = gemm_->Upload(views, static_cast<int>(l));
      layer.qkv = ids[0];
      layer.o = ids[1];
      // Packs of consecutive experts, gate/up packs then down packs.
      std::vector<PackView> pack_views;
      auto add = [&](const std::vector<MatrixView>& experts, std::size_t members, int o_slots) {
        for (std::size_t e0 = 0; e0 < E; e0 += members)
          pack_views.push_back(PackView{
              pack_.k_slots, o_slots,
              std::span<const MatrixView>(experts).subspan(e0, std::min(members, E - e0))});
      };
      add(gate_up_views, static_cast<std::size_t>(packs.gate_up_members), pack_.o_slots_gate_up);
      add(down_views, static_cast<std::size_t>(packs.down_members), pack_.o_slots_down);
      const auto pack_ids = gemm_->UploadPack(pack_views, static_cast<int>(l));
      const auto split = static_cast<std::ptrdiff_t>(packs.gate_up_packs);
      layer.gate_up.assign(pack_ids.begin(), pack_ids.begin() + split);
      layer.down.assign(pack_ids.begin() + split, pack_ids.end());
      release_layer();
    }
    gate_up_members_ = static_cast<std::size_t>(packs.gate_up_members);
    down_members_ = static_cast<std::size_t>(packs.down_members);
  }

  // opf AttentionBlock.forward with the projections on the Gemm; the
  // arithmetic order of every host step is the CPU backend's. RoPE positions
  // and the attention band restart in every segment.
  void Attention(const Layer& layer, int li, std::size_t T) {
    const std::size_t H = config_.hidden;
    const std::size_t heads = config_.heads, kv_heads = config_.kv_heads;
    const std::size_t d = config_.head_dim;
    const std::size_t qn = heads * d, kvn = kv_heads * d, width = qn + 2 * kvn;
    float* x = ws_.x.data();
    float* normed = Grow(ws_.normed, T * H);
    float* qkv = Grow(ws_.qkv, T * width);
    {
      const StageProfile::Scope timer(profile_, Stage::attn_norm, li);
      pool_.For(T, 16, [&](std::size_t a, std::size_t b) {
        kernels::RmsNorm(x + a * H, layer.input_norm.data(), normed + a * H, b - a, H,
                         static_cast<float>(config_.rms_eps));
      });
    }
    const GemmCall qkv_call{layer.qkv, normed, T, qkv};
    RunGemm(Stage::qkv_gemm, li, {&qkv_call, 1}, H, width);
    float* q = Grow(ws_.q, T * qn);
    float* k = Grow(ws_.k, T * kvn);
    float* v = Grow(ws_.v, T * kvn);
    std::optional<StageProfile::Scope> timer;
    timer.emplace(profile_, Stage::qkv_bias_rope, li);
    for (const Segment& seg : segments_) {
      const std::size_t s0 = seg.begin;
      pool_.For(seg.length, 16, [&](std::size_t a, std::size_t b) {
        for (std::size_t t = s0 + a; t < s0 + b; ++t) {
          float* row = qkv + t * width;
          for (std::size_t j = 0; j < width; ++j)
            row[j] = row[j] + layer.qkv_bias[j];
          std::copy(row, row + qn, q + t * qn);
          std::copy(row + qn, row + qn + kvn, k + t * kvn);
          std::copy(row + qn + kvn, row + width, v + t * kvn);
        }
        kernels::ApplyRope(q + s0 * qn, a, b - a, heads, d, rope_, qk_scale_);
        kernels::ApplyRope(k + s0 * kvn, a, b - a, kv_heads, d, rope_, qk_scale_);
      });
    }
    float* attended = Grow(ws_.attended, T * qn);
    timer.emplace(profile_, Stage::attention, li);
    for (const Segment& seg : segments_) {
      const std::size_t s0 = seg.begin;
      pool_.For(seg.length, 8, [&](std::size_t a, std::size_t b) {
        (fast_ ? kernels::BandedSinkAttentionFast : kernels::BandedSinkAttention)(
            q + s0 * qn, k + s0 * kvn, v + s0 * kvn, layer.sinks.data(), seg.length,
            heads, kv_heads, d, config_.left_context, config_.right_context, a, b - a,
            attended + s0 * qn);
      });
    }
    float* projected = Grow(ws_.projected, T * H);
    timer.reset();
    const GemmCall o_call{layer.o, attended, T, projected};
    RunGemm(Stage::o_gemm, li, {&o_call, 1}, qn, H);
    timer.emplace(profile_, Stage::o_residual, li);
    pool_.For(T, 16, [&](std::size_t a, std::size_t b) {
      for (std::size_t t = a; t < b; ++t)
        for (std::size_t j = 0; j < H; ++j) {
          const std::size_t i = t * H + j;
          projected[i] = projected[i] + layer.o_bias[j];
          x[i] = x[i] + projected[i];
        }
    });
  }

  // opf MLPBlock.forward with the expert products grouped on the Gemm.
  void Experts(const Layer& layer, int li, std::size_t T, ForwardTaps* taps) {
    const std::size_t H = config_.hidden;
    const std::size_t E = config_.experts;
    const std::size_t K = config_.experts_per_token;
    const std::size_t I = config_.intermediate;
    float* x = ws_.x.data();
    float* normed = Grow(ws_.normed, T * H);
    float* router = Grow(ws_.router, T * E);
    float* weights = Grow(ws_.weights, T * K);
    std::int32_t* chosen = Grow(ws_.chosen, T * K);
    std::optional<StageProfile::Scope> timer;
    // Two loops (norm; router and top-k) so each stage has its own timer;
    // every row is computed independently of the chunking.
    if (profile_) {
      timer.emplace(profile_, Stage::mlp_norm, li);
      pool_.For(T, 16, [&](std::size_t a, std::size_t b) {
        kernels::RmsNorm(x + a * H, layer.post_norm.data(), normed + a * H, b - a, H,
                         static_cast<float>(config_.rms_eps));
      });
      timer.emplace(profile_, Stage::router_topk, li);
      pool_.For(T, 16, [&](std::size_t a, std::size_t b) {
        kernels::Gemm(normed + a * H, b - a, H, layer.router_t.data(), E,
                      layer.router_bias.data(), router + a * E);
        for (std::size_t t = a; t < b; ++t)
          kernels::TopKSoftmax(router + t * E, E, K, chosen + t * K, weights + t * K);
      });
      timer.reset();
    } else {
      pool_.For(T, 16, [&](std::size_t a, std::size_t b) {
        kernels::RmsNorm(x + a * H, layer.post_norm.data(), normed + a * H, b - a, H,
                         static_cast<float>(config_.rms_eps));
        kernels::Gemm(normed + a * H, b - a, H, layer.router_t.data(), E,
                      layer.router_bias.data(), router + a * E);
        for (std::size_t t = a; t < b; ++t)
          kernels::TopKSoftmax(router + t * E, E, K, chosen + t * K, weights + t * K);
      });
    }
    if (taps) {
      taps->router_experts.emplace_back(chosen, chosen + T * K);
      taps->router_weights.emplace_back(weights, weights + T * K);
    }
    // (token, slot) pairs grouped by expert, token order within an expert.
    timer.emplace(profile_, Stage::expert_gather, li);
    std::size_t* offsets = Grow(ws_.offsets, E + 1);
    std::fill_n(offsets, E + 1, std::size_t{0});
    for (std::size_t i = 0; i < T * K; ++i)
      ++offsets[static_cast<std::size_t>(chosen[i]) + 1];
    for (std::size_t e = 0; e < E; ++e)
      offsets[e + 1] += offsets[e];
    const std::size_t P = T * K;
    std::size_t* pairs = Grow(ws_.pairs, P);
    {
      std::size_t* cursor = Grow(ws_.cursor, E);
      std::copy_n(offsets, E, cursor);
      for (std::size_t i = 0; i < P; ++i)
        pairs[cursor[static_cast<std::size_t>(chosen[i])]++] = i;
    }
    float* rows = Grow(ws_.rows, P * H);
    float* hidden = Grow(ws_.hidden, P * 2 * I);
    pool_.For(P, 64, [&](std::size_t a, std::size_t b) {
      for (std::size_t r = a; r < b; ++r) {
        const std::size_t token = pairs[r] / K;
        std::copy(normed + token * H, normed + (token + 1) * H, rows + r * H);
      }
    });
    const bool packed = !pack_.plain();
    std::uint8_t* member_gate_up = nullptr;
    std::uint8_t* member_down = nullptr;
    if (packed) {
      // Each row's member in its gate/up pack and in its down pack.
      member_gate_up = Grow(ws_.member_gate_up, P);
      member_down = Grow(ws_.member_down, P);
      for (std::size_t e = 0; e < E; ++e) {
        const std::size_t n = offsets[e + 1] - offsets[e];
        std::fill_n(member_gate_up + offsets[e], n,
                    static_cast<std::uint8_t>(e % gate_up_members_));
        std::fill_n(member_down + offsets[e], n, static_cast<std::uint8_t>(e % down_members_));
      }
    }
    // One call per active expert or pack (a pack's rows are contiguous).
    auto expert_calls = [&](const std::vector<int>& ids, std::size_t members,
                            const float* in, std::size_t in_width, float* out,
                            std::size_t out_width, const std::uint8_t* member) {
      ws_.calls.clear();
      for (std::size_t m = 0; m < ids.size(); ++m) {
        const std::size_t e0 = m * members, e1 = std::min(E, e0 + members);
        const std::size_t r0 = offsets[e0], n = offsets[e1] - r0;
        if (n)
          ws_.calls.push_back({ids[m], in + r0 * in_width, n, out + r0 * out_width,
                               member ? member + r0 : nullptr});
      }
    };
    expert_calls(layer.gate_up, packed ? gate_up_members_ : 1, rows, H, hidden, 2 * I,
                 member_gate_up);
    if (profile_) {
      std::size_t active = 0;
      for (std::size_t e = 0; e < E; ++e)
        active += offsets[e + 1] != offsets[e];
      profile_->AddPairs(P);
      profile_->AddActiveExperts(static_cast<std::size_t>(li), active);
    }
    timer.reset();
    RunGemm(Stage::gate_up_gemm, li, ws_.calls, H, 2 * I);
    float* activated = Grow(ws_.activated, P * I);
    float* out = Grow(ws_.out, P * H);
    timer.emplace(profile_, Stage::bias_swiglu, li);
    pool_.For(E, 1, [&](std::size_t a, std::size_t b) {
      for (std::size_t e = a; e < b; ++e) {
        const std::size_t n = offsets[e + 1] - offsets[e];
        float* h = hidden + offsets[e] * 2 * I;
        const float* bias = layer.gate_up_bias.data() + e * 2 * I;
        for (std::size_t r = 0; r < n; ++r)
          for (std::size_t j = 0; j < 2 * I; ++j)
            h[r * 2 * I + j] = h[r * 2 * I + j] + bias[j];
        (fast_ ? kernels::ClampedSwigluFast : kernels::ClampedSwiglu)(
            h, n, I, config_.swiglu_alpha, config_.swiglu_limit, activated + offsets[e] * I);
      }
    });
    timer.reset();
    expert_calls(layer.down, packed ? down_members_ : 1, activated, I, out, H, member_down);
    RunGemm(Stage::down_gemm, li, ws_.calls, I, H);
    // Down biases, then each pair's output into its (token, slot) place.
    float* slots = Grow(ws_.slots, P * H);
    timer.emplace(profile_, Stage::down_scatter, li);
    pool_.For(E, 1, [&](std::size_t a, std::size_t b) {
      for (std::size_t e = a; e < b; ++e) {
        const float* bias = layer.down_bias.data() + e * H;
        for (std::size_t r = offsets[e]; r < offsets[e + 1]; ++r) {
          float* dst = slots + pairs[r] * H;
          const float* src = out + r * H;
          for (std::size_t j = 0; j < H; ++j)
            dst[j] = src[j] + bias[j];
        }
      }
    });
    // Weighted sum in slot order and the residual, as the CPU backend.
    timer.emplace(profile_, Stage::weighted_sum, li);
    pool_.For(T, 64, [&](std::size_t a, std::size_t b) {
      for (std::size_t t = a; t < b; ++t) {
        float* row = x + t * H;
        for (std::size_t j = 0; j < H; ++j) {
          float sum = 0.0f;
          for (std::size_t s = 0; s < K; ++s)
            sum += slots[(t * K + s) * H + j] * weights[t * K + s];
          row[j] = row[j] + sum;
        }
      }
    });
  }

  // Gemm::Run, timed as `stage` (minus the Gemm's own pack_rows and unpack
  // time, which go to those stages); with a profile also the Run, call and
  // row counts. in_width and out_width: the calls' x and y row widths.
  // With small_band_max_tokens set and a pass of at most that many tokens,
  // every call is cut into pieces of at most 128 rows.
  void RunGemm(Stage stage, int layer, std::span<const GemmCall> calls,
               std::size_t in_width, std::size_t out_width) {
    if (small_band_ && tokens_ <= small_band_) {
      constexpr std::size_t kPiece = 128;
      ws_.pieces.clear();
      for (const auto& c : calls)
        for (std::size_t r0 = 0; r0 < c.rows; r0 += kPiece)
          ws_.pieces.push_back({c.id, c.x + r0 * in_width, std::min(kPiece, c.rows - r0),
                                c.y + r0 * out_width, c.member ? c.member + r0 : nullptr});
      calls = ws_.pieces;
    }
    if (!profile_) {
      gemm_->Run(calls);
      return;
    }
    const GemmCounters before = gemm_->counters();
    const auto t0 = std::chrono::steady_clock::now();
    gemm_->Run(calls);
    const auto ns = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t0)
            .count());
    const GemmCounters after = gemm_->counters();
    const std::uint64_t pack = after.pack_rows_ns - before.pack_rows_ns;
    const std::uint64_t unpack = after.unpack_ns - before.unpack_ns;
    profile_->Add(stage, layer, ns - std::min(ns, pack + unpack));
    if (pack)
      profile_->Add(Stage::pack_rows, layer, pack);
    if (unpack)
      profile_->Add(Stage::unpack, layer, unpack);
    profile_->AddGemm(stage, after.runs - before.runs, after.calls - before.calls,
                      after.rows - before.rows);
  }

  ModelConfig config_;
  ThreadPool pool_;
  std::size_t max_window_;
  StageProfile* profile_ = nullptr;
  npu::PackGeometry pack_;
  bool fast_ = false;
  std::size_t small_band_ = 0;
  std::size_t gate_up_members_ = 1, down_members_ = 1;
  std::unique_ptr<Gemm> gemm_;
  std::string name_;
  const std::uint16_t* embedding_ = nullptr;
  std::vector<float> final_norm_, score_t_, score_bias_;
  std::vector<Layer> layers_;
  kernels::RopeTable rope_;
  float qk_scale_ = 1.0f;
  std::vector<Segment> segments_;
  std::size_t tokens_ = 0;  // rows of the current pass
  std::vector<std::int32_t> batch_ids_;
  std::vector<float> batch_logits_;
  Workspace ws_;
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

std::optional<NpuHostKernels> ParseNpuHostKernels(std::string_view name) {
  if (name == "reference")
    return NpuHostKernels::kReference;
  if (name == "fast")
    return NpuHostKernels::kFast;
  return std::nullopt;
}

bool NpuDevicePresent() { return !gufo::npu::ProbeDevices().empty(); }

}  // namespace privacy_filter
