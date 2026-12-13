// SPDX-License-Identifier: Apache-2.0
// Frozen-evaluation runner (docs/EVALUATION.md): runs the redaction pipeline
// over a JSONL set with a named backend and number format and writes what
// tools/eval/frozen_eval.py compares with the opf reference.
//
//   privacy_filter_eval --model DIR --cases FILE.jsonl --out OUT.jsonl
//       [--log-probs OUT.f32] [--router-stats OUT.json]
//       [--router-choices OUT.jsonl] [--plan-stats OUT.json] [--tokenize-only]
//       [--backend cpu|npu-emulated|npu] [--number-format fp32|q8|q8x2|bfp16]
//       [--threads N] [--window N] [--pack KxGxD] [--no-epilogue]
//       [--host-kernels reference|fast] [--small-band-max-tokens N]
//
// Every input line is {"id": ..., "text": ...}. Each output line has id,
// tokens, ids, labels (Viterbi), result (the Redact JSON), lp_offset (float
// index into --log-probs, [tokens, 33] float32 little-endian) and seconds.
// --tokenize-only writes ids, byte_starts, byte_ends and round_trips instead.
// --router-stats records how many token rows each expert received, per layer
// and per window, through a recording wrapper around the backend (no second
// forward). --router-choices writes, per row, the chosen experts of every
// token in every layer and window ({"id", "windows": [[layer][T*k]]}), for
// locating router flips against another implementation.
//
// --plan-stats replays every window's measured expert row counts through the
// NPU plan arithmetic (npu_plan.hpp): Runs, dispatches and padded rows per
// window for BfpGemm and Q8Gemm, grouped and one Run per expert product,
// aggregated by window length.
//
// --pack, --no-epilogue, --host-kernels and --small-band-max-tokens set the
// NPU backend's options (NpuBackendOptions; tools and tests only, never the
// manifest); --pack defaults to 3x4x8, and to 1x1x1 for q8 and q8x2. The
// plan statistics also replay the windows through the packed geometries
// of docs/NPU-PLAN.md (bfp16 only).
//
// Backends and number formats: cpu/fp32 (the CPU backend) and npu-emulated
// with fp32, q8, q8x2 or bfp16 (the NPU backend's host path over the CPU
// emulation of that format; no device is opened), and npu with q8, q8x2 or
// bfp16 (the NPU itself; refused without one; docs/HARDWARE.md).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "privacy_filter/backend.hpp"
#include "privacy_filter/decoding.hpp"
#include "privacy_filter/model_files.hpp"
#include "privacy_filter/npu_plan.hpp"
#include "privacy_filter/redactor.hpp"
#include "privacy_filter/tokenizer.hpp"

namespace pf = privacy_filter;
using gufo::json::Value;

namespace {

// NPU backend options from the command line.
struct NpuFlags {
  std::string pack;
  bool epilogue = true;
  std::string host_kernels = "reference";
  std::size_t small_band = 0;
};

std::unique_ptr<pf::Backend> MakeBackend(const std::string& backend,
                                         const std::string& format,
                                         const pf::ModelFiles& files,
                                         std::size_t threads,
                                         std::size_t window, const NpuFlags& flags) {
  if (backend == "cpu" && format == "fp32")
    return pf::CreateCpuBackend(files, {.threads = threads, .max_window = window});
  if (backend == "npu-emulated" || backend == "npu") {
    const auto parsed = pf::ParseNpuNumberFormat(format);
    if (!parsed)
      throw std::invalid_argument("unknown number format '" + format + "'");
    pf::NpuBackendOptions options;
    options.threads = threads;
    options.max_window = window;
    options.format = *parsed;
    options.device = backend == "npu";
    if (!flags.pack.empty()) {
      const auto g = pf::npu::ParsePackGeometry(flags.pack);
      if (!g)
        throw std::invalid_argument("--pack: expected KxGxD (e.g. 3x4x8), got " + flags.pack);
      options.pack = *g;
    } else if (*parsed == pf::NpuNumberFormat::kQ8 || *parsed == pf::NpuNumberFormat::kQ8x2) {
      options.pack = pf::npu::PackGeometry{};
    }
    options.epilogue = flags.epilogue;
    const auto hk = pf::ParseNpuHostKernels(flags.host_kernels);
    if (!hk)
      throw std::invalid_argument("--host-kernels must be reference or fast");
    options.host_kernels = *hk;
    options.small_band_max_tokens = flags.small_band;
    if (options.device && !pf::NpuDevicePresent())
      throw std::invalid_argument("--backend npu: no AMD XDNA NPU on this machine");
    return pf::CreateNpuBackend(files, options);
  }
  throw std::invalid_argument("backend '" + backend + "' with number format '" +
                              format +
                              "' is not in this build (cpu/fp32, npu-emulated/"
                              "{fp32,q8,q8x2,bfp16}, npu/{q8,q8x2,bfp16})");
}

// Counts rows (token, slot pairs) per expert per layer for every window.
class RecordingBackend final : public pf::Backend {
public:
  explicit RecordingBackend(pf::Backend& inner) : inner_(inner) {}
  std::string_view Name() const override { return inner_.Name(); }
  std::size_t MaxWindow() const override { return inner_.MaxWindow(); }
  void Forward(std::span<const std::int32_t> ids, std::vector<float>* logits,
               pf::ForwardTaps* taps) override {
    pf::ForwardTaps local;
    local.router_only = true;
    pf::ForwardTaps* used = taps ? taps : &local;
    inner_.Forward(ids, logits, used);
    Record(*used, ids.size());
  }

  void KeepChoices(bool keep) { keep_choices_ = keep; }
  // Chosen experts per window since the last call: [window][layer][T*k].
  std::vector<std::vector<std::vector<std::int32_t>>> TakeChoices() {
    return std::exchange(choices_, {});
  }

  Value Stats(std::size_t experts, std::size_t k) const {
    Value out = Value::object();
    out["experts"] = experts;
    out["experts_per_token"] = k;
    out["windows"] = windows_.size();
    std::size_t tokens = 0;
    for (const auto& w : windows_)
      tokens += w.tokens;
    out["tokens"] = tokens;
    Value layers = Value::array();
    for (std::size_t l = 0; l < totals_.size(); ++l) {
      Value layer = Value::object();
      Value rows = Value::array();
      for (const auto v : totals_[l])
        rows.push_back(v);
      layer["rows_per_expert"] = std::move(rows);
      // Over windows: experts with at least one row, and the largest and
      // smallest non-zero row counts (the grouped GEMM M dimension).
      std::size_t active_min = SIZE_MAX, active_max = 0, rows_max = 0;
      double active_sum = 0;
      Value hist = Value::object();  // rows per active expert, log2 buckets
      std::vector<std::size_t> buckets(16, 0);
      for (const auto& w : windows_) {
        const auto& counts = w.counts[l];
        std::size_t active = 0;
        for (const auto c : counts) {
          if (!c)
            continue;
          ++active;
          rows_max = std::max<std::size_t>(rows_max, c);
          std::size_t b = 0;
          while ((std::size_t{2} << b) <= c && b + 1 < buckets.size())
            ++b;
          ++buckets[b];
        }
        active_min = std::min(active_min, active);
        active_max = std::max(active_max, active);
        active_sum += static_cast<double>(active);
      }
      for (std::size_t b = 0; b < buckets.size(); ++b)
        if (buckets[b])
          hist[std::to_string(std::size_t{1} << b) + "-" +
               std::to_string((std::size_t{2} << b) - 1)] = buckets[b];
      layer["active_experts_per_window"] = Value::object();
      layer["active_experts_per_window"]["min"] = windows_.empty() ? 0 : active_min;
      layer["active_experts_per_window"]["mean"] =
          windows_.empty() ? 0.0 : active_sum / static_cast<double>(windows_.size());
      layer["active_experts_per_window"]["max"] = active_max;
      layer["max_rows_per_expert_in_a_window"] = rows_max;
      layer["rows_per_active_expert_histogram"] = std::move(hist);
      layers.push_back(std::move(layer));
    }
    out["layers"] = std::move(layers);
    // Per window: tokens and, per layer, active experts and the largest row
    // count, for dispatch planning by window size.
    Value per_window = Value::array();
    for (const auto& w : windows_) {
      Value item = Value::object();
      item["tokens"] = w.tokens;
      Value active = Value::array(), largest = Value::array();
      for (const auto& counts : w.counts) {
        std::size_t a = 0, m = 0;
        for (const auto c : counts) {
          a += c != 0;
          m = std::max<std::size_t>(m, c);
        }
        active.push_back(a);
        largest.push_back(m);
      }
      item["active_experts"] = std::move(active);
      item["max_rows"] = std::move(largest);
      per_window.push_back(std::move(item));
    }
    out["per_window"] = std::move(per_window);
    return out;
  }

  // Every window's row counts through the NPU plan arithmetic, summed by
  // window length. The BfpGemm mode tracker persists across windows, as the
  // program's does across Runs.
  Value PlanStats(const pf::npu::ModelShapes& shapes) const {
    struct Variant {
      std::string name;
      pf::npu::Format format;
      pf::npu::Program program;
      bool grouped;
      pf::npu::BfpModeTracker tracker;
      pf::npu::ForwardPlanOptions options;
    };
    std::vector<Variant> variants{
        {"bfp16_grouped", pf::npu::Format::kBfp16, pf::npu::Program::kBfp, true, {}, {}},
        {"bfp16_per_expert", pf::npu::Format::kBfp16, pf::npu::Program::kBfp, false, {}, {}},
        {"q8_grouped", pf::npu::Format::kQ8, pf::npu::Program::kQ8, true, {}, {}},
        {"q8_per_expert", pf::npu::Format::kQ8, pf::npu::Program::kQ8, false, {}, {}},
        {"q8x2_grouped", pf::npu::Format::kQ8x2, pf::npu::Program::kQ8, true, {}, {}},
        {"q8x2_per_expert", pf::npu::Format::kQ8x2, pf::npu::Program::kQ8, false, {}, {}}};
    // The packed geometries of docs/NPU-PLAN.md, one Run per expert stage.
    for (const pf::npu::PackGeometry g :
         {pf::npu::PackGeometry{3, 1, 1}, pf::npu::PackGeometry{3, 2, 4},
          pf::npu::PackGeometry{3, 4, 8}, pf::npu::PackGeometry{6, 4, 8},
          pf::npu::PackGeometry{1, 4, 8}}) {
      variants.push_back({"bfp16_pack_" + pf::npu::PackGeometryName(g), pf::npu::Format::kBfp16,
                          pf::npu::Program::kBfp, true, {}, {g, 0}});
      variants.push_back({"bfp16_pack_" + pf::npu::PackGeometryName(g) + "_small_band",
                          pf::npu::Format::kBfp16, pf::npu::Program::kBfp, true, {}, {g, 128}});
    }
    struct Sum {
      std::size_t windows = 0, tokens = 0;
      std::vector<pf::npu::ForwardPlan> plans;
    };
    std::map<std::size_t, Sum> by_length;
    for (const auto& w : windows_) {
      Sum& sum = by_length[w.tokens];
      if (sum.plans.empty())
        sum.plans.resize(variants.size());
      ++sum.windows;
      sum.tokens += w.tokens;
      for (std::size_t v = 0; v < variants.size(); ++v) {
        // The small-band variants cut calls only where the backend would
        // (small_band_max_tokens 512: windows of at most 512 tokens).
        pf::npu::ForwardPlanOptions options = variants[v].options;
        if (options.max_call_rows && w.tokens > 512)
          options.max_call_rows = 0;
        const auto p = pf::npu::PlanForward(shapes, variants[v].format,
                                            variants[v].program, w.tokens, w.counts,
                                            variants[v].grouped, &variants[v].tracker,
                                            options);
        auto& t = sum.plans[v];
        t.runs += p.runs;
        t.dispatches += p.dispatches;
        t.jobs += p.jobs;
        t.tiles += p.tiles;
        t.bands += p.bands;
        t.computed_rows += p.computed_rows;
        t.useful_rows += p.useful_rows;
        t.calls += p.calls;
        t.max_calls_per_dispatch = std::max(t.max_calls_per_dispatch, p.max_calls_per_dispatch);
        t.expert_runs += p.expert_runs;
        t.expert_dispatches += p.expert_dispatches;
        t.program_switches += p.program_switches;
      }
    }
    Value out = Value::array();
    for (const auto& [length, sum] : by_length) {
      Value item = Value::object();
      item["window_tokens"] = length;
      item["windows"] = sum.windows;
      Value plans = Value::object();
      for (std::size_t v = 0; v < variants.size(); ++v) {
        Value p = pf::npu::ToJson(sum.plans[v]);
        const double n = static_cast<double>(sum.windows);
        p["runs_per_window"] = sum.plans[v].runs / n;
        p["dispatches_per_window"] = sum.plans[v].dispatches / n;
        p["expert_dispatches_per_window"] = sum.plans[v].expert_dispatches / n;
        p["row_efficiency"] =
            sum.plans[v].computed_rows
                ? static_cast<double>(sum.plans[v].useful_rows) /
                      static_cast<double>(sum.plans[v].computed_rows)
                : 0.0;
        plans[variants[v].name] = std::move(p);
      }
      item["plans"] = std::move(plans);
      out.push_back(std::move(item));
    }
    return out;
  }

private:
  struct Window {
    std::size_t tokens = 0;
    std::vector<std::vector<std::uint32_t>> counts;  // [layer][expert]
  };

  void Record(const pf::ForwardTaps& taps, std::size_t tokens) {
    if (taps.router_experts.empty())
      return;
    if (keep_choices_)
      choices_.push_back(taps.router_experts);
    Window w;
    w.tokens = tokens;
    for (std::size_t l = 0; l < taps.router_experts.size(); ++l) {
      std::vector<std::uint32_t> counts(128, 0);
      for (const auto e : taps.router_experts[l]) {
        if (e < 0)
          continue;
        if (static_cast<std::size_t>(e) >= counts.size())
          counts.resize(static_cast<std::size_t>(e) + 1, 0);
        ++counts[static_cast<std::size_t>(e)];
      }
      if (totals_.size() <= l)
        totals_.emplace_back(counts.size(), 0);
      if (totals_[l].size() < counts.size())
        totals_[l].resize(counts.size(), 0);
      for (std::size_t e = 0; e < counts.size(); ++e)
        totals_[l][e] += counts[e];
      w.counts.push_back(std::move(counts));
    }
    windows_.push_back(std::move(w));
  }

  pf::Backend& inner_;
  bool keep_choices_ = false;
  std::vector<std::vector<std::vector<std::int32_t>>> choices_;
  std::vector<Window> windows_;
  std::vector<std::vector<std::uint64_t>> totals_;
};

Value IntArray(const std::vector<std::int32_t>& v) {
  Value out = Value::array();
  for (const auto x : v)
    out.push_back(static_cast<std::int64_t>(x));
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, cases, out_path, lp_path, router_path, choices_path, plan_path;
  std::string backend_name = "cpu", format = "fp32";
  std::size_t threads = 0, window = 4096;
  bool tokenize_only = false;
  NpuFlags flags;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "%s needs a value\n", arg.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--model") model = next();
    else if (arg == "--cases") cases = next();
    else if (arg == "--out") out_path = next();
    else if (arg == "--log-probs") lp_path = next();
    else if (arg == "--router-stats") router_path = next();
    else if (arg == "--router-choices") choices_path = next();
    else if (arg == "--plan-stats") plan_path = next();
    else if (arg == "--backend") backend_name = next();
    else if (arg == "--number-format") format = next();
    else if (arg == "--threads") threads = std::stoul(next());
    else if (arg == "--window") window = std::stoul(next());
    else if (arg == "--tokenize-only") tokenize_only = true;
    else if (arg == "--pack") flags.pack = next();
    else if (arg == "--no-epilogue") flags.epilogue = false;
    else if (arg == "--host-kernels") flags.host_kernels = next();
    else if (arg == "--small-band-max-tokens") flags.small_band = std::stoul(next());
    else {
      std::fprintf(stderr, "unknown argument %s\n", arg.c_str());
      return 2;
    }
  }
  if (model.empty() || cases.empty() || out_path.empty()) {
    std::fprintf(stderr, "--model, --cases and --out are required\n");
    return 2;
  }
  try {
    const pf::ModelFiles files(model);
    const pf::Tokenizer tokenizer(files.directory());
    std::ifstream input(cases);
    if (!input)
      throw std::runtime_error("cannot read " + cases);
    std::ofstream out(out_path, std::ios::binary);
    std::string line;
    if (tokenize_only) {
      while (std::getline(input, line)) {
        if (line.empty())
          continue;
        const Value row = gufo::json::parse(line);
        const auto enc = tokenizer.Encode(row.find("text")->str());
        Value o = Value::object();
        o["id"] = *row.find("id");
        o["ids"] = IntArray(enc.ids);
        Value bs = Value::array(), be = Value::array();
        for (std::size_t t = 0; t < enc.ids.size(); ++t) {
          bs.push_back(enc.byte_starts[t]);
          be.push_back(enc.byte_ends[t]);
        }
        o["byte_starts"] = std::move(bs);
        o["byte_ends"] = std::move(be);
        o["round_trips"] = enc.round_trips;
        out << o.dump() << "\n";
      }
      return 0;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const auto labels = pf::BuildLabelSpace(files.config().labels);
    auto inner = MakeBackend(backend_name, format, files, threads, window, flags);
    RecordingBackend backend(*inner);
    pf::Redactor redactor(
        labels,
        pf::ReadViterbiCalibration(files.directory() / "viterbi_calibration.json"),
        tokenizer, backend, window, 0);
    std::fprintf(stderr, "loaded %s/%s in %.2f s\n", backend_name.c_str(),
                 format.c_str(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::ofstream lp;
    if (!lp_path.empty())
      lp.open(lp_path, std::ios::binary);
    std::ofstream choices;
    if (!choices_path.empty()) {
      choices.open(choices_path, std::ios::binary);
      backend.KeepChoices(true);
    }
    std::size_t offset = 0, rows = 0, tokens = 0;
    double seconds_total = 0;
    while (std::getline(input, line)) {
      if (line.empty())
        continue;
      const Value row = gufo::json::parse(line);
      const std::string text = row.find("text")->str();
      const auto begin = std::chrono::steady_clock::now();
      const pf::Prediction prediction = redactor.Predict(text, {});
      const Value result = pf::Redactor::Result(prediction, {});
      const double seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
      Value o = Value::object();
      o["id"] = *row.find("id");
      o["tokens"] = prediction.ids.size();
      o["ids"] = IntArray(prediction.ids);
      Value lab = Value::array();
      for (const auto v : prediction.labels)
        lab.push_back(static_cast<std::int64_t>(v));
      o["labels"] = std::move(lab);
      o["result"] = result;
      o["seconds"] = seconds;
      if (!prediction.ids.empty()) {
        o["lp_offset"] = offset;
        if (lp)
          lp.write(reinterpret_cast<const char*>(prediction.log_probs.data()),
                   static_cast<std::streamsize>(prediction.log_probs.size() * sizeof(float)));
        offset += prediction.log_probs.size();
      }
      out << o.dump() << "\n";
      if (choices) {
        Value c = Value::object();
        c["id"] = *row.find("id");
        Value windows = Value::array();
        for (const auto& w : backend.TakeChoices()) {
          Value layers = Value::array();
          for (const auto& l : w)
            layers.push_back(IntArray(l));
          windows.push_back(std::move(layers));
        }
        c["windows"] = std::move(windows);
        choices << c.dump() << "\n";
      }
      ++rows;
      tokens += prediction.ids.size();
      seconds_total += seconds;
    }
    std::fprintf(stderr, "%zu rows, %zu tokens, %.2f s in Predict (%.0f tokens/s)\n",
                 rows, tokens, seconds_total,
                 seconds_total > 0 ? static_cast<double>(tokens) / seconds_total : 0.0);
    if (!router_path.empty()) {
      Value stats = backend.Stats(files.config().experts, files.config().experts_per_token);
      stats["backend"] = backend_name;
      stats["number_format"] = format;
      stats["window"] = window;
      std::ofstream(router_path) << stats.dump() << "\n";
    }
    if (!plan_path.empty()) {
      const auto shapes = pf::npu::ShapesFromHeader(gufo::json::parse(
          pf::npu::ReadSafetensorsHeader(files.directory() / "model.safetensors")));
      Value plan = Value::object();
      plan["backend"] = backend_name;
      plan["number_format"] = format;
      plan["window"] = window;
      plan["by_window_length"] = backend.PlanStats(shapes);
      std::ofstream(plan_path) << plan.dump() << "\n";
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
