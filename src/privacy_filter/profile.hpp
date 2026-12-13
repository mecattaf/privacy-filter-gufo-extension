// SPDX-License-Identifier: Apache-2.0
// Stage timers for the privacy-filter pipeline. A StageProfile is handed to
// the NPU backend (NpuBackendOptions::profile) and to the Redactor; with a
// null pointer nothing is timed and no clock is read, so results are the
// same as without this header. Header-only. Not thread-safe: timers are
// placed on the calling thread around whole stages, never inside pool tasks.
//
// Stages (the host work between two matrix products is a stage of its own):
//   tokenize        text to token ids                         (redactor)
//   embed           embedding lookup and BF16 -> float        (per window)
//   attn_norm       input RMSNorm                             (per layer)
//   qkv_gemm        stacked q/k/v product on the Gemm
//   qkv_bias_rope   bias, split, RoPE
//   attention       sink and banded attention
//   o_gemm          output projection on the Gemm
//   o_residual      output bias and residual add
//   mlp_norm        post-attention RMSNorm
//   router_topk     FP32 router product and top-4 softmax
//   expert_gather   sort pairs by expert, copy rows
//   gate_up_gemm    gate/up Run on the Gemm
//   bias_swiglu     gate/up bias and clamped SwiGLU
//   down_gemm       down Run on the Gemm
//   down_scatter    down bias and scatter into (token, slot) places
//   weighted_sum    weighted sum over slots and residual
//   final_head      final norm and classifier (and log-softmax, redactor)
//   viterbi         label decoding                            (redactor)
//   spans_json      token spans to character spans, JSON      (redactor)
//   pack_rows       packed calls: narrow rows into wide rows   (in a Gemm Run)
//   unpack          packed calls: wide outputs sliced back     (in a Gemm Run)
// pack_rows and unpack are measured inside a Gemm Run (device Gemm only)
// and taken out of that Run's Gemm stage, so stages never overlap. With
// the epilogue output path the conversion happens inside BfpGemm and stays
// in the Gemm stage; unpack is then 0.
#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/json.hpp>
#include <vector>

namespace privacy_filter {

enum class Stage : int {
  tokenize,
  embed,
  attn_norm,
  qkv_gemm,
  qkv_bias_rope,
  attention,
  o_gemm,
  o_residual,
  mlp_norm,
  router_topk,
  expert_gather,
  gate_up_gemm,
  bias_swiglu,
  down_gemm,
  down_scatter,
  weighted_sum,
  final_head,
  viterbi,
  spans_json,
  pack_rows,
  unpack,
};
inline constexpr std::size_t kStageCount = 21;

inline constexpr const char* StageName(Stage s) {
  constexpr const char* names[kStageCount] = {
      "tokenize",     "embed",         "attn_norm",    "qkv_gemm",
      "qkv_bias_rope", "attention",    "o_gemm",       "o_residual",
      "mlp_norm",     "router_topk",   "expert_gather", "gate_up_gemm",
      "bias_swiglu",  "down_gemm",     "down_scatter", "weighted_sum",
      "final_head",   "viterbi",       "spans_json",   "pack_rows",
      "unpack"};
  return names[static_cast<std::size_t>(s)];
}

inline constexpr bool IsGemmStage(Stage s) {
  return s == Stage::qkv_gemm || s == Stage::o_gemm ||
         s == Stage::gate_up_gemm || s == Stage::down_gemm;
}

class StageProfile {
public:
  struct Cell {
    std::uint64_t ns = 0;
    std::uint64_t calls = 0;
  };
  struct GemmStats {
    std::uint64_t runs = 0;   // Gemm::Run invocations (dispatch groups)
    std::uint64_t calls = 0;  // GemmCall entries over those runs
    std::uint64_t rows = 0;   // rows over those calls
  };

  // layer < 0: a stage outside the layer loop (tokenize, embed, ...).
  void Add(Stage s, int layer, std::uint64_t ns, std::uint64_t calls = 1) {
    Cell& c = CellOf(s, layer);
    c.ns += ns;
    c.calls += calls;
  }
  void AddGemm(Stage s, std::uint64_t runs, std::uint64_t calls,
               std::uint64_t rows) {
    GemmStats& g = gemm_[static_cast<std::size_t>(s)];
    g.runs += runs;
    g.calls += calls;
    g.rows += rows;
  }
  // One forward window of `tokens` tokens.
  void AddWindow(std::uint64_t tokens) {
    ++windows_;
    tokens_ += tokens;
  }
  void AddPairs(std::uint64_t pairs) { pairs_ += pairs; }
  void AddActiveExperts(std::size_t layer, std::uint64_t active) {
    if (active_experts_.size() <= layer)
      active_experts_.resize(layer + 1, 0);
    active_experts_[layer] += active;
  }

  void Reset() { *this = StageProfile{}; }

  std::uint64_t windows() const { return windows_; }
  std::uint64_t tokens() const { return tokens_; }
  std::uint64_t pairs() const { return pairs_; }
  Cell Total(Stage s) const {
    Cell t = global_[static_cast<std::size_t>(s)];
    for (const auto& layer : layers_) {
      t.ns += layer[static_cast<std::size_t>(s)].ns;
      t.calls += layer[static_cast<std::size_t>(s)].calls;
    }
    return t;
  }
  const GemmStats& gemm(Stage s) const { return gemm_[static_cast<std::size_t>(s)]; }

  // {"windows", "tokens", "pairs", "active_experts_per_layer" (summed over
  // windows), "stages": {name: {"ns", "calls", "per_layer_ns": [...],
  // "per_layer_calls": [...], "gemm": {"runs", "calls", "rows"}}}}.
  gufo::json::Value ToJson() const {
    using gufo::json::Value;
    Value out = Value::object();
    out["windows"] = static_cast<std::size_t>(windows_);
    out["tokens"] = static_cast<std::size_t>(tokens_);
    out["pairs"] = static_cast<std::size_t>(pairs_);
    out["layers"] = layers_.size();
    Value active = Value::array();
    for (const auto a : active_experts_)
      active.push_back(static_cast<std::size_t>(a));
    out["active_experts_per_layer"] = std::move(active);
    Value stages = Value::object();
    for (std::size_t i = 0; i < kStageCount; ++i) {
      const Stage s = static_cast<Stage>(i);
      const Cell total = Total(s);
      Value item = Value::object();
      item["ns"] = static_cast<std::size_t>(total.ns);
      item["calls"] = static_cast<std::size_t>(total.calls);
      Value ns = Value::array(), calls = Value::array();
      for (const auto& layer : layers_) {
        ns.push_back(static_cast<std::size_t>(layer[i].ns));
        calls.push_back(static_cast<std::size_t>(layer[i].calls));
      }
      item["per_layer_ns"] = std::move(ns);
      item["per_layer_calls"] = std::move(calls);
      if (IsGemmStage(s)) {
        Value g = Value::object();
        g["runs"] = static_cast<std::size_t>(gemm_[i].runs);
        g["calls"] = static_cast<std::size_t>(gemm_[i].calls);
        g["rows"] = static_cast<std::size_t>(gemm_[i].rows);
        item["gemm"] = std::move(g);
      }
      stages[StageName(s)] = std::move(item);
    }
    out["stages"] = std::move(stages);
    return out;
  }

  // RAII timer; a null profile makes it a no-op that reads no clock.
  class Scope {
  public:
    Scope(StageProfile* profile, Stage stage, int layer = -1)
        : profile_(profile), stage_(stage), layer_(layer) {
      if (profile_)
        start_ = std::chrono::steady_clock::now();
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() {
      if (profile_)
        profile_->Add(stage_, layer_,
                      static_cast<std::uint64_t>(
                          std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::steady_clock::now() - start_)
                              .count()));
    }

  private:
    StageProfile* profile_;
    Stage stage_;
    int layer_;
    std::chrono::steady_clock::time_point start_{};
  };

private:
  using Row = std::array<Cell, kStageCount>;
  Cell& CellOf(Stage s, int layer) {
    if (layer < 0)
      return global_[static_cast<std::size_t>(s)];
    if (layers_.size() <= static_cast<std::size_t>(layer))
      layers_.resize(static_cast<std::size_t>(layer) + 1);
    return layers_[static_cast<std::size_t>(layer)][static_cast<std::size_t>(s)];
  }

  Row global_{};
  std::vector<Row> layers_;
  std::array<GemmStats, kStageCount> gemm_{};
  std::vector<std::uint64_t> active_experts_;
  std::uint64_t windows_ = 0, tokens_ = 0, pairs_ = 0;
};

}  // namespace privacy_filter
