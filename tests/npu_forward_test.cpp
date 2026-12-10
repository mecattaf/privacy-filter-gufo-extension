// SPDX-License-Identifier: Apache-2.0
// The NPU backend's host path against the CPU backend on the 23 committed
// reference cases (tests/fixtures/reference, the five opf fixtures among
// them), with the products emulated on the CPU (no device is opened):
//   fp32   the NPU host path over the CPU backend's FP32 kernels: log-probs
//          and every router choice must equal the CPU backend's bit for bit
//          (the host path adds nothing of its own).
//   q8, q8x2, bfp16   the NPU number formats (npu_formats.hpp): reported
//          per format as the largest log-softmax difference, argmax
//          agreement, Viterbi labels and spans against the CPU backend.
// Gates for the formats (docs/QUALITY.md section 6): spans of the five opf
// fixtures unchanged for the default format (bfp16); argmax agreement at
// least 99% for every format. Needs GUFO_PRIVACY_FILTER_MODEL; argv[1] is
// the reference directory. GUFO_PRIVACY_FILTER_REPORT writes the JSON.
//
// With argv[2] "--device" (ctest privacy_filter.npu_device, label npu; it
// opens the NPU, so it is for a machine with one, docs/HARDWARE.md items N1
// to N3) it instead runs the NPU backend on the device in each format
// (GUFO_PRIVACY_FILTER_NPU_FORMATS, default "bfp16") against its CPU
// emulation (per-layer taps of every case up to 4,096 tokens; equal under
// the assumptions of docs/NPU-PLAN.md section 4) and against the CPU
// backend (the same gates as above). Skips (77) without a device.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "privacy_filter/backend.hpp"
#include "privacy_filter/decoding.hpp"
#include "privacy_filter/model_files.hpp"
#include "privacy_filter/redactor.hpp"
#include "privacy_filter/tokenizer.hpp"
#include "test_support.hpp"

namespace pf = privacy_filter;
using gufo::json::Value;
using pf::testing::Check;

namespace {

struct Case {
  std::string id;
  std::string text;
  pf::Prediction cpu;
  std::vector<std::vector<std::int32_t>> cpu_router;  // [layer][T*k], one window
};

std::vector<std::string> SpanKeys(const pf::Prediction& p) {
  std::vector<std::string> out;
  for (const auto& s : p.spans)
    out.push_back(s.label + ":" + std::to_string(s.start) + "-" + std::to_string(s.end));
  return out;
}

bool IsFixture(const std::string& id) { return id.rfind("opf-sample-", 0) == 0; }

double MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size())
    return INFINITY;
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i)
    worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - b[i]));
  return worst;
}

// The device run of one format against its emulation and the CPU backend.
Value DeviceFormat(const pf::ModelFiles& files, const pf::Tokenizer& tokenizer,
                   const pf::LabelSpace& labels, const pf::ViterbiBiases& biases,
                   const std::vector<Case>& cases, pf::NpuNumberFormat format,
                   const std::string& name, std::size_t threads) {
  const std::size_t classes = labels.token_labels.size();
  auto emulated = pf::CreateNpuBackend(
      files, {.threads = threads, .max_window = 4096, .format = format, .device = false});
  const auto t0 = std::chrono::steady_clock::now();
  auto device = pf::CreateNpuBackend(
      files, {.threads = threads, .max_window = 4096, .format = format, .device = true});
  const double load =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  pf::Redactor redactor(labels, biases, tokenizer, *device, 4096, 0);
  Value out = Value::object();
  out["load_seconds"] = load;
  Value layers = Value::array();  // per layer: largest |device - emulated|
  std::vector<double> attn(8, 0.0), mlp(8, 0.0);
  double logits_vs_emulated = 0.0, worst_vs_cpu = 0.0, seconds = 0.0;
  std::size_t tokens = 0, argmax_diff = 0, fixture_spans = 0, span_cases = 0;
  for (const auto& c : cases) {
    if (!c.cpu.ids.empty() && c.cpu.ids.size() <= 4096) {
      pf::ForwardTaps dt, et;
      std::vector<float> dl, el;
      device->Forward(c.cpu.ids, &dl, &dt);
      emulated->Forward(c.cpu.ids, &el, &et);
      for (std::size_t l = 0; l < dt.after_mlp.size() && l < attn.size(); ++l) {
        attn[l] = std::max(attn[l], MaxAbsDiff(dt.after_attention[l], et.after_attention[l]));
        mlp[l] = std::max(mlp[l], MaxAbsDiff(dt.after_mlp[l], et.after_mlp[l]));
      }
      logits_vs_emulated = std::max(logits_vs_emulated, MaxAbsDiff(dl, el));
    }
    const auto b = std::chrono::steady_clock::now();
    const pf::Prediction got = redactor.Predict(c.text, {});
    seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - b).count();
    tokens += got.ids.size();
    worst_vs_cpu = std::max(worst_vs_cpu, MaxAbsDiff(got.log_probs, c.cpu.log_probs));
    if (!got.ids.empty() && got.log_probs.size() == c.cpu.log_probs.size()) {
      const auto ours = pf::ArgmaxLabels(got.log_probs.data(), got.ids.size(), classes);
      const auto theirs = pf::ArgmaxLabels(c.cpu.log_probs.data(), c.cpu.ids.size(), classes);
      for (std::size_t t = 0; t < ours.size(); ++t)
        argmax_diff += ours[t] != theirs[t];
    }
    const bool same = SpanKeys(got) == SpanKeys(c.cpu);
    span_cases += same;
    if (IsFixture(c.id))
      fixture_spans += same;
  }
  for (std::size_t l = 0; l < attn.size(); ++l) {
    Value layer = Value::object();
    layer["after_attention_max_abs_vs_emulated"] = attn[l];
    layer["after_mlp_max_abs_vs_emulated"] = mlp[l];
    layers.push_back(std::move(layer));
  }
  out["layers"] = std::move(layers);
  out["logits_max_abs_vs_emulated"] = logits_vs_emulated;
  out["max_abs_log_prob_vs_cpu_fp32"] = worst_vs_cpu;
  out["argmax_differences"] = argmax_diff;
  out["tokens"] = tokens;
  out["spans_equal_cases"] = span_cases;
  out["fixture_spans_equal"] = fixture_spans;
  out["predict_seconds"] = seconds;
  Check(fixture_spans == 5, name + " on the NPU: spans of the five opf fixtures unchanged");
  Check(tokens == 0 || static_cast<double>(argmax_diff) <= 0.01 * static_cast<double>(tokens),
        name + " on the NPU: argmax agreement >= 99% against the CPU backend");
  std::fprintf(stderr,
               "device %s: layer 0 after_mlp vs emulated %.3g, logits vs emulated %.3g, "
               "max|dlogp| vs cpu %.3g, argmax diff %zu/%zu, fixtures %zu/5\n",
               name.c_str(), mlp[0], logits_vs_emulated, worst_vs_cpu, argmax_diff, tokens,
               fixture_spans);
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  const char* model = std::getenv("GUFO_PRIVACY_FILTER_MODEL");
  const char* reference = std::getenv("GUFO_PRIVACY_FILTER_REFERENCE");
  if ((!reference || !*reference) && argc > 1)
    reference = argv[1];
  if (!model || !*model || !reference || !*reference) {
    std::printf("set GUFO_PRIVACY_FILTER_MODEL to the model directory\n");
    return 77;
  }
  std::size_t threads = 8;
  if (const char* t = std::getenv("GUFO_PRIVACY_FILTER_THREADS"))
    threads = static_cast<std::size_t>(std::max(1, std::atoi(t)));
  const bool device_mode = argc > 2 && std::string(argv[2]) == "--device";
  if (device_mode && !pf::NpuDevicePresent()) {
    std::printf("no AMD XDNA NPU on this machine\n");
    return 77;
  }
  Value report = Value::object();
  try {
    const auto ref = pf::testing::ReadJsonFile(
        (std::filesystem::path(reference) / "reference.json").string());
    const pf::ModelFiles files(model);
    const pf::Tokenizer tokenizer(files.directory());
    const auto labels = pf::BuildLabelSpace(files.config().labels);
    const auto biases =
        pf::ReadViterbiCalibration(files.directory() / "viterbi_calibration.json");
    const std::size_t classes = labels.token_labels.size();

    std::vector<Case> cases;
    {
      auto cpu = pf::CreateCpuBackend(files, {.threads = threads, .max_window = 4096});
      pf::Redactor redactor(labels, biases, tokenizer, *cpu, 4096, 0);
      for (const auto& record : ref.find("cases")->items()) {
        Case c;
        c.id = record.find("id")->str();
        c.text = record.find("text")->str();
        c.cpu = redactor.Predict(c.text, {});
        if (!c.cpu.ids.empty() && c.cpu.ids.size() <= 4096) {
          pf::ForwardTaps taps;
          taps.router_only = true;
          std::vector<float> logits;
          cpu->Forward(c.cpu.ids, &logits, &taps);
          c.cpu_router = taps.router_experts;
        }
        cases.push_back(std::move(c));
      }
    }

    if (device_mode) {
      std::string list = "bfp16";
      if (const char* f = std::getenv("GUFO_PRIVACY_FILTER_NPU_FORMATS"))
        list = f;
      Value device = Value::object();
      std::size_t at = 0;
      while (at <= list.size()) {
        const std::size_t comma = std::min(list.find(',', at), list.size());
        const std::string name = list.substr(at, comma - at);
        at = comma + 1;
        if (name.empty())
          continue;
        const auto format = pf::ParseNpuNumberFormat(name);
        if (!format || *format == pf::NpuNumberFormat::kFp32)
          throw std::invalid_argument("GUFO_PRIVACY_FILTER_NPU_FORMATS: " + name);
        device[name] =
            DeviceFormat(files, tokenizer, labels, biases, cases, *format, name, threads);
      }
      report["device"] = std::move(device);
      report["threads"] = threads;
      const std::string dumped = report.dump();
      std::printf("%s\n", dumped.c_str());
      if (const char* path = std::getenv("GUFO_PRIVACY_FILTER_REPORT"))
        std::ofstream(path) << dumped << "\n";
      return pf::testing::Finish("privacy_filter.npu_device");
    }

    Value formats = Value::object();
    for (const auto& [name, format] :
         {std::pair{"fp32", pf::NpuNumberFormat::kFp32},
          std::pair{"q8", pf::NpuNumberFormat::kQ8},
          std::pair{"q8x2", pf::NpuNumberFormat::kQ8x2},
          std::pair{"bfp16", pf::NpuNumberFormat::kBfp16}}) {
      const auto t0 = std::chrono::steady_clock::now();
      auto backend = pf::CreateNpuBackend(
          files, {.threads = threads, .max_window = 4096, .format = format, .device = false});
      const double load =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      pf::Redactor redactor(labels, biases, tokenizer, *backend, 4096, 0);
      double worst = 0.0, seconds = 0.0;
      std::size_t tokens = 0, argmax_diff = 0, label_cases = 0, span_cases = 0,
                  fixture_span_cases = 0, router_diff = 0, router_total = 0;
      bool bit_identical = true;
      Value per_case = Value::array();
      for (const auto& c : cases) {
        const auto b = std::chrono::steady_clock::now();
        const pf::Prediction got = redactor.Predict(c.text, {});
        seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - b).count();
        Value row = Value::object();
        row["id"] = c.id;
        Check(got.ids == c.cpu.ids, std::string(name) + " " + c.id + ": same tokens");
        tokens += got.ids.size();
        double diff = 0.0;
        if (got.log_probs.size() == c.cpu.log_probs.size()) {
          for (std::size_t i = 0; i < got.log_probs.size(); ++i) {
            diff = std::max(diff, std::fabs(static_cast<double>(got.log_probs[i]) -
                                            c.cpu.log_probs[i]));
            bit_identical = bit_identical && got.log_probs[i] == c.cpu.log_probs[i];
          }
        } else {
          bit_identical = false;
          diff = INFINITY;
        }
        worst = std::max(worst, diff);
        std::size_t am = 0;
        if (!got.ids.empty()) {
          const auto ours = pf::ArgmaxLabels(got.log_probs.data(), got.ids.size(), classes);
          const auto theirs =
              pf::ArgmaxLabels(c.cpu.log_probs.data(), c.cpu.ids.size(), classes);
          for (std::size_t t = 0; t < ours.size(); ++t)
            am += ours[t] != theirs[t];
        }
        argmax_diff += am;
        const bool labels_equal = got.labels == c.cpu.labels;
        const bool spans_equal = SpanKeys(got) == SpanKeys(c.cpu);
        label_cases += labels_equal;
        span_cases += spans_equal;
        if (IsFixture(c.id))
          fixture_span_cases += spans_equal;
        if (!c.cpu_router.empty()) {
          pf::ForwardTaps taps;
          taps.router_only = true;
          std::vector<float> logits;
          backend->Forward(got.ids, &logits, &taps);
          for (std::size_t l = 0; l < taps.router_experts.size(); ++l)
            for (std::size_t i = 0; i < taps.router_experts[l].size(); ++i) {
              ++router_total;
              router_diff += taps.router_experts[l][i] != c.cpu_router[l][i];
            }
        }
        row["max_abs_log_prob"] = diff;
        row["argmax_differences"] = am;
        row["viterbi_labels_equal"] = labels_equal;
        row["spans_equal"] = spans_equal;
        per_case.push_back(std::move(row));
      }
      Value f = Value::object();
      f["load_seconds"] = load;
      f["predict_seconds"] = seconds;
      f["tokens"] = tokens;
      f["max_abs_log_prob_vs_cpu_fp32"] = worst;
      f["argmax_differences"] = argmax_diff;
      f["argmax_agreement"] =
          tokens ? 1.0 - static_cast<double>(argmax_diff) / static_cast<double>(tokens) : 1.0;
      f["viterbi_labels_equal_cases"] = label_cases;
      f["spans_equal_cases"] = span_cases;
      f["cases"] = cases.size();
      f["fixture_spans_equal"] = fixture_span_cases;
      f["router_choice_differences"] = router_diff;
      f["router_choices"] = router_total;
      f["bit_identical_to_cpu"] = bit_identical;
      f["per_case"] = std::move(per_case);
      formats[name] = std::move(f);
      const std::string n = name;
      if (n == "fp32") {
        Check(bit_identical, "fp32 NPU host path: log-probs bit-identical to the CPU backend");
        Check(router_diff == 0, "fp32 NPU host path: router choices equal the CPU backend's");
        Check(span_cases == cases.size(), "fp32 NPU host path: spans equal");
      } else {
        Check(tokens == 0 ||
                  static_cast<double>(argmax_diff) <= 0.01 * static_cast<double>(tokens),
              n + ": argmax agreement >= 99% against the CPU backend");
        if (n == "bfp16")
          Check(fixture_span_cases == 5, "bfp16 (default): spans of the five opf fixtures unchanged");
      }
      std::fprintf(stderr,
                   "%s: max|dlogp| %.3g, argmax diff %zu/%zu, spans equal %zu/%zu, "
                   "fixtures %zu/5, router diff %zu/%zu, %.1f s\n",
                   name, worst, argmax_diff, tokens, span_cases, cases.size(),
                   fixture_span_cases, router_diff, router_total, seconds);
    }
    report["formats"] = std::move(formats);
    report["threads"] = threads;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "unexpected exception: %s\n", e.what());
    return 1;
  }
  const std::string dumped = report.dump();
  std::printf("%s\n", dumped.c_str());
  if (const char* path = std::getenv("GUFO_PRIVACY_FILTER_REPORT"))
    std::ofstream(path) << dumped << "\n";
  return pf::testing::Finish("privacy_filter.npu_forward");
}
