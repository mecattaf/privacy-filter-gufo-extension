// SPDX-License-Identifier: Apache-2.0
// The CPU backend and the whole redaction pipeline against the official
// runtime: opf @ f7f00ca7 in FP32 (gates) and in its default BF16 (reported),
// plus transformers' FP32 port of the HF layout (reported). Needs
// GUFO_PRIVACY_FILTER_MODEL (the model directory). The reference is the
// directory capture_reference.py wrote: argv[1] (ctest passes the committed
// tests/fixtures/reference), or GUFO_PRIVACY_FILTER_REFERENCE to use another
// capture. Optional: GUFO_PRIVACY_FILTER_THREADS, GUFO_PRIVACY_FILTER_REPORT
// (path of a JSON report to write). Besides the end-to-end gates it checks
// each layer tap and the router weights against opf, and the two biases
// (score.bias zero, router.bias present and non-zero) in the checkpoint.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/safetensors.hpp>
#include <map>
#include <span>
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

constexpr double kLogProbGate = 1e-3;  // designs/privacy.md section 7, gate 2
// Layer taps (embedding, after attention, after the experts, final norm):
// max abs difference over the opf tap's largest magnitude. The residual
// stream grows from about 1e2 in layer 0 to 2.5e4 in layer 7, so one
// absolute bound would either trip on float32 rounding late or be loose
// early. Worst in docs/evidence/forward-report.json: 7.0e-6 (final norm),
// 4.4e-6 (layer 7); 1e-4 leaves at least 14 times that and locates a
// regression at its layer.
constexpr double kTapRelativeGate = 1e-4;
// Router softmax weights of the four chosen experts, absolute (values in
// [0, 1]). Worst measured 9e-7. router.bias (up to 1.10 per layer) enters
// these logits, so a router that dropped it would fail here.
constexpr double kRouterWeightGate = 1e-4;

class Tensors {
public:
  explicit Tensors(const std::filesystem::path& path) {
    std::string error;
    file_ = gufo::platform::ReadOnlyMappedFile::Open(path, &error);
    if (!file_.valid())
      throw std::runtime_error("cannot map " + path.string() + ": " + error);
    header_ = gufo::safetensors::Parse(
        std::as_bytes(std::span(file_.data(), file_.size())));
    for (std::size_t i = 0; i < header_.tensors.size(); ++i)
      index_[header_.tensors[i].name] = i;
  }
  bool Has(const std::string& name) const { return index_.count(name) != 0; }
  template<typename T>
  std::vector<T> Get(const std::string& name) const {
    const auto& t = header_.tensors.at(index_.at(name));
    std::vector<T> out((t.end - t.begin) / sizeof(T));
    std::memcpy(out.data(), file_.data() + header_.payload_offset + t.begin,
                out.size() * sizeof(T));
    return out;
  }

private:
  gufo::platform::ReadOnlyMappedFile file_;
  gufo::safetensors::Header header_;
  std::map<std::string, std::size_t> index_;
};

double MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size())
    return INFINITY;
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i)
    worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - b[i]));
  return worst;
}

double MaxAbs(const std::vector<float>& a) {
  double m = 0.0;
  for (const auto v : a)
    m = std::max(m, std::fabs(static_cast<double>(v)));
  return m;
}

// Max abs difference over the reference's largest magnitude (at least 1).
double RelativeDiff(const std::vector<float>& got, const std::vector<float>& want) {
  return MaxAbsDiff(got, want) / std::max(1.0, MaxAbs(want));
}

std::vector<float> Bf16ToFloat(const std::vector<std::uint16_t>& bits) {
  std::vector<float> out(bits.size());
  for (std::size_t i = 0; i < bits.size(); ++i) {
    const std::uint32_t word = static_cast<std::uint32_t>(bits[i]) << 16;
    std::memcpy(&out[i], &word, sizeof(word));
  }
  return out;
}

std::vector<int> Ints(const Value& array) {
  std::vector<int> out;
  for (const auto& v : array.items())
    out.push_back(static_cast<int>(v.as_double()));
  return out;
}

// The opf result fields that must agree (span offsets, text, placeholders,
// redacted text, summary); our extra byte offsets are not in opf's schema.
std::string Canonical(const Value& result) {
  Value out = Value::object();
  for (const char* key : {"schema_version", "text", "redacted_text"})
    if (const auto* v = result.find(key))
      out[key] = *v;
  Value spans = Value::array();
  for (const auto& span : result.find("detected_spans")->items()) {
    Value s = Value::object();
    for (const char* key : {"label", "start", "end", "text", "placeholder"})
      s[key] = *span.find(key);
    spans.push_back(std::move(s));
  }
  out["detected_spans"] = std::move(spans);
  out["summary"] = *result.find("summary");
  return out.dump();
}

std::vector<std::string> SpanKeys(const Value& result) {
  std::vector<std::string> out;
  for (const auto& span : result.find("detected_spans")->items())
    out.push_back(span.find("label")->str() + ":" +
                  std::to_string(span.find("start")->as_size()) + "-" +
                  std::to_string(span.find("end")->as_size()));
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  const char* model = std::getenv("GUFO_PRIVACY_FILTER_MODEL");
  const char* reference = std::getenv("GUFO_PRIVACY_FILTER_REFERENCE");
  if ((!reference || !*reference) && argc > 1)
    reference = argv[1];
  if (!model || !*model || !reference || !*reference) {
    std::printf(
        "set GUFO_PRIVACY_FILTER_MODEL to the model directory (and pass or "
        "set GUFO_PRIVACY_FILTER_REFERENCE)\n");
    return 77;
  }
  std::size_t threads = 8;
  if (const char* t = std::getenv("GUFO_PRIVACY_FILTER_THREADS"))
    threads = static_cast<std::size_t>(std::max(1, std::atoi(t)));
  Value report = Value::object();
  try {
    const std::filesystem::path ref_dir(reference);
    const auto ref = pf::testing::ReadJsonFile((ref_dir / "reference.json").string());
    const Tensors tensors(ref_dir / "reference.safetensors");
    const auto load_start = std::chrono::steady_clock::now();
    const pf::ModelFiles files(model);
    const pf::Tokenizer tokenizer(files.directory());
    const auto labels = pf::BuildLabelSpace(files.config().labels);
    auto backend =
        pf::CreateCpuBackend(files, {.threads = threads, .max_window = 4096});
    pf::Redactor redactor(
        labels,
        pf::ReadViterbiCalibration(files.directory() / "viterbi_calibration.json"),
        tokenizer, *backend, 4096, 0);
    report["load_seconds"] = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - load_start)
                                 .count();
    report["threads"] = threads;

    // The two biases opf and the HF layout treat differently. opf's
    // unembedding has no bias and the HF conversion adds score.bias as zeros
    // (docs/MODEL-CONTRACT.md): it must be zero, or the backends, which add
    // it, would leave opf. router.bias is opf's gate.bias: it must be present
    // and non-zero, so the router-weight check below exercises it.
    {
      const Tensors weights(files.directory() / "model.safetensors");
      Check(weights.Has("score.bias"), "model has score.bias");
      if (weights.Has("score.bias")) {
        const double score_bias =
            MaxAbs(Bf16ToFloat(weights.Get<std::uint16_t>("score.bias")));
        report["score_bias_max_abs"] = score_bias;
        Check(score_bias == 0.0, "score.bias is zero (opf has no unembedding bias)");
      }
      Value router_bias = Value::array();
      double router_bias_max = 0.0;
      for (std::size_t l = 0; l < files.config().layers; ++l) {
        const std::string name =
            "model.layers." + std::to_string(l) + ".mlp.router.bias";
        if (!weights.Has(name)) {
          Check(false, "model has " + name);
          continue;
        }
        const double m = MaxAbs(Bf16ToFloat(weights.Get<std::uint16_t>(name)));
        router_bias.push_back(m);
        router_bias_max = std::max(router_bias_max, m);
      }
      report["router_bias_max_abs"] = std::move(router_bias);
      Check(router_bias_max > 0.0,
            "router.bias is non-zero (the router-weight check tests it)");
    }

    double worst_lp = 0.0;
    std::size_t tokens_total = 0, argmax_diff = 0, label_diff_cases = 0,
                result_diff_cases = 0, bf16_span_agree = 0, bf16_cases = 0;
    Value cases = Value::array();
    for (const auto& record : ref.find("cases")->items()) {
      const std::string id = record.find("id")->str();
      const std::string text = record.find("text")->str();
      Value row = Value::object();
      row["id"] = id;
      const auto begin = std::chrono::steady_clock::now();
      const pf::Prediction prediction = redactor.Predict(text, {});
      const double seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - begin)
              .count();
      const auto want_ids = Ints(*record.find("ids"));
      const std::vector<int> got_ids(prediction.ids.begin(), prediction.ids.end());
      Check(got_ids == want_ids, id + ": token ids equal tiktoken");
      row["tokens"] = want_ids.size();
      row["seconds"] = seconds;
      if (!want_ids.empty()) {
        tokens_total += want_ids.size();
        const auto want_lp = tensors.Get<float>(id + ".fp32.log_probs");
        const double diff = MaxAbsDiff(prediction.log_probs, want_lp);
        worst_lp = std::max(worst_lp, diff);
        row["max_abs_log_prob_vs_opf_fp32"] = diff;
        std::size_t argmax = 0;
        const std::size_t classes = labels.token_labels.size();
        const auto ours = pf::ArgmaxLabels(prediction.log_probs.data(),
                                           want_ids.size(), classes);
        const auto theirs =
            pf::ArgmaxLabels(want_lp.data(), want_ids.size(), classes);
        for (std::size_t t = 0; t < ours.size(); ++t)
          argmax += ours[t] != theirs[t];
        argmax_diff += argmax;
        row["argmax_differences"] = argmax;
        const auto want_labels = Ints(*record.find("labels")->find("fp32"));
        const bool labels_equal = prediction.labels == want_labels;
        label_diff_cases += !labels_equal;
        row["viterbi_labels_equal"] = labels_equal;
        if (tensors.Has(id + ".transformers_fp32.log_probs"))
          row["max_abs_log_prob_vs_transformers_fp32"] = MaxAbsDiff(
              prediction.log_probs,
              tensors.Get<float>(id + ".transformers_fp32.log_probs"));
        if (tensors.Has(id + ".bf16.log_probs"))
          row["max_abs_log_prob_vs_opf_bf16"] = MaxAbsDiff(
              prediction.log_probs, tensors.Get<float>(id + ".bf16.log_probs"));
      }
      const Value ours = redactor.Redact(text, {});
      const auto* opf = record.find("opf");
      const bool result_equal =
          Canonical(ours) == Canonical(*opf->find("fp32"));
      result_diff_cases += !result_equal;
      row["result_equal_opf_fp32"] = result_equal;
      if (!result_equal)
        std::fprintf(stderr, "%s\n  ours: %s\n  opf:  %s\n", id.c_str(),
                     Canonical(ours).c_str(),
                     Canonical(*opf->find("fp32")).c_str());
      if (const auto* bf16 = opf->find("bf16")) {
        ++bf16_cases;
        const bool same = SpanKeys(ours) == SpanKeys(*bf16);
        bf16_span_agree += same;
        row["spans_equal_opf_bf16"] = same;
      }
      cases.push_back(std::move(row));
    }

    // Layer taps on the cases the capture recorded them for.
    Value taps_report = Value::object();
    for (const auto& record : ref.find("cases")->items()) {
      const std::string id = record.find("id")->str();
      const std::string prefix = id + ".fp32.";
      if (!tensors.Has(prefix + "embedding"))
        continue;
      const auto ids_int = Ints(*record.find("ids"));
      const std::vector<std::int32_t> ids(ids_int.begin(), ids_int.end());
      pf::ForwardTaps taps;
      std::vector<float> logits;
      backend->Forward(ids, &logits, &taps);
      Value t = Value::object();
      const auto check_tap = [&](const std::string& what, double relative) {
        Check(relative <= kTapRelativeGate,
              id + ": " + what + " within 1e-4 of opf FP32 (relative to the "
              "tap's largest magnitude)");
      };
      const auto embedding = tensors.Get<float>(prefix + "embedding");
      t["embedding"] = MaxAbsDiff(taps.embedding, embedding);
      check_tap("embedding", RelativeDiff(taps.embedding, embedding));
      Value layers = Value::array();
      for (std::size_t l = 0; l < taps.after_attention.size(); ++l) {
        const std::string p = prefix + "layer" + std::to_string(l) + ".";
        const auto attn = tensors.Get<float>(p + "after_attention");
        const auto mlp = tensors.Get<float>(p + "after_mlp");
        const auto experts = tensors.Get<std::int32_t>(p + "router_experts");
        const auto weights = tensors.Get<float>(p + "router_weights");
        const std::string where = "layer " + std::to_string(l);
        Value layer = Value::object();
        layer["after_attention_max_abs"] = MaxAbsDiff(taps.after_attention[l], attn);
        layer["after_attention_ref_max"] = MaxAbs(attn);
        layer["after_mlp_max_abs"] = MaxAbsDiff(taps.after_mlp[l], mlp);
        layer["after_mlp_ref_max"] = MaxAbs(mlp);
        const double attn_rel = RelativeDiff(taps.after_attention[l], attn);
        const double mlp_rel = RelativeDiff(taps.after_mlp[l], mlp);
        layer["after_attention_relative"] = attn_rel;
        layer["after_mlp_relative"] = mlp_rel;
        check_tap(where + " after attention", attn_rel);
        check_tap(where + " after the experts", mlp_rel);
        std::size_t expert_diff = 0;
        for (std::size_t i = 0; i < experts.size(); ++i)
          expert_diff += experts[i] != taps.router_experts[l][i];
        layer["router_expert_differences"] = expert_diff;
        const double weight_diff = MaxAbsDiff(taps.router_weights[l], weights);
        layer["router_weight_max_abs"] = weight_diff;
        Check(expert_diff == 0, id + ": router choices equal opf in " + where);
        Check(weight_diff <= kRouterWeightGate,
              id + ": router weights within 1e-4 of opf in " + where);
        layers.push_back(std::move(layer));
      }
      t["layers"] = std::move(layers);
      const auto final_norm = tensors.Get<float>(prefix + "final_norm");
      t["final_norm"] = MaxAbsDiff(taps.final_norm, final_norm);
      t["final_norm_relative"] = RelativeDiff(taps.final_norm, final_norm);
      check_tap("final norm", RelativeDiff(taps.final_norm, final_norm));
      taps_report[id] = std::move(t);
    }

    report["cases"] = std::move(cases);
    report["taps"] = std::move(taps_report);
    report["tokens"] = tokens_total;
    report["max_abs_log_prob_vs_opf_fp32"] = worst_lp;
    report["argmax_differences"] = argmax_diff;
    report["viterbi_label_mismatch_cases"] = label_diff_cases;
    report["result_mismatch_cases_vs_opf_fp32"] = result_diff_cases;
    report["bf16_span_agreement"] =
        std::to_string(bf16_span_agree) + "/" + std::to_string(bf16_cases);
    Check(worst_lp <= kLogProbGate, "log-prob max abs diff <= 1e-3 vs opf FP32");
    Check(argmax_diff == 0, "argmax identical to opf FP32");
    Check(label_diff_cases == 0, "Viterbi labels identical to opf FP32");
    Check(result_diff_cases == 0, "redaction results identical to opf FP32");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "unexpected exception: %s\n", e.what());
    return 1;
  }
  const std::string dumped = report.dump();
  std::printf("%s\n", dumped.c_str());
  if (const char* path = std::getenv("GUFO_PRIVACY_FILTER_REPORT"))
    std::ofstream(path) << dumped << "\n";
  return pf::testing::Finish("privacy_filter.forward");
}
