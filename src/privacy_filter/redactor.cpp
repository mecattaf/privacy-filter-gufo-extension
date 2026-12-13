// SPDX-License-Identifier: Apache-2.0
// Ported from opf/_core/runtime.py predict_text and opf/_api.py
// (github.com/openai/privacy-filter @ f7f00ca7, Apache-2.0).
#include "redactor.hpp"

#include <algorithm>
#include <map>
#include <optional>
#include <stdexcept>
#include <tuple>

#include "cpu_kernels.hpp"

namespace privacy_filter {
namespace {

using gufo::json::Value;

std::vector<DetectedSpan> SelectNonOverlapping(
    std::vector<DetectedSpan> spans) {
  std::stable_sort(spans.begin(), spans.end(),
                   [](const DetectedSpan& a, const DetectedSpan& b) {
                     const long la = static_cast<long>(a.end - a.start);
                     const long lb = static_cast<long>(b.end - b.start);
                     return std::tuple(a.start, -la, std::string_view(a.label)) <
                            std::tuple(b.start, -lb, std::string_view(b.label));
                   });
  std::vector<DetectedSpan> kept;
  std::size_t cursor = 0;
  for (auto& span : spans) {
    if (span.start < cursor || span.end <= span.start)
      continue;
    cursor = span.end;
    kept.push_back(std::move(span));
  }
  return kept;
}

}  // namespace

Redactor::Redactor(const LabelSpace& labels, const ViterbiBiases& biases,
                   const Tokenizer& tokenizer, Backend& backend,
                   std::size_t window, std::size_t max_tokens,
                   StageProfile* profile)
    : labels_(labels),
      decoder_(labels, biases),
      tokenizer_(tokenizer),
      backend_(backend),
      window_(window),
      max_tokens_(max_tokens),
      profile_(profile) {
  if (window_ == 0 || window_ > backend_.MaxWindow())
    throw std::invalid_argument("privacy-filter window must be 1.." +
                                std::to_string(backend_.MaxWindow()));
}

std::vector<float> Redactor::LogProbs(const std::vector<std::int32_t>& ids) {
  const std::size_t classes = labels_.token_labels.size();
  std::vector<float> out(ids.size() * classes);
  std::vector<float> logits;
  // example_to_windows: consecutive, non-overlapping windows; every token is
  // seen once, so the logaddexp aggregation reduces to the window's own
  // log-probabilities (minus log 1).
  for (std::size_t first = 0; first < ids.size(); first += window_) {
    const std::size_t count = std::min(window_, ids.size() - first);
    backend_.Forward(std::span(ids).subspan(first, count), &logits);
    if (logits.size() != count * classes)
      throw std::runtime_error("backend returned the wrong logit count");
    {
      // The log-softmax is the last per-window host step; counted with the head.
      const StageProfile::Scope timer(profile_, Stage::final_head);
      kernels::LogSoftmax(logits.data(), count, classes,
                          out.data() + first * classes);
    }
  }
  return out;
}

Prediction Redactor::Predict(std::string_view text,
                             const RedactOptions& options) {
  Prediction prediction;
  std::optional<StageProfile::Scope> timer;
  timer.emplace(profile_, Stage::tokenize);
  const Encoding encoding = tokenizer_.Encode(text);
  timer.reset();
  prediction.text = std::string(text);
  if (encoding.ids.empty())
    return prediction;
  if (max_tokens_ && encoding.ids.size() > max_tokens_)
    throw std::invalid_argument(
        "text has " + std::to_string(encoding.ids.size()) +
        " tokens; this server accepts at most " +
        std::to_string(max_tokens_) + " (raise --context)");
  prediction.ids = encoding.ids;
  prediction.log_probs = LogProbs(encoding.ids);
  const std::size_t tokens = encoding.ids.size();
  const std::size_t classes = labels_.token_labels.size();
  timer.emplace(profile_, Stage::viterbi);
  if (options.decode_mode == "viterbi")
    prediction.labels = decoder_.Decode(prediction.log_probs.data(), tokens);
  else
    prediction.labels =
        ArgmaxLabels(prediction.log_probs.data(), tokens, classes);
  timer.emplace(profile_, Stage::spans_json);
  const auto token_spans = LabelsToSpans(prediction.labels, labels_);

  prediction.decoded_mismatch = !encoding.round_trips;
  const std::string& source = encoding.decoded;
  prediction.text = source;
  const CodePoints points = DecodeCodePoints(source);
  std::vector<std::size_t> char_starts, char_ends;
  TokenCharRanges(points, encoding.byte_starts, encoding.byte_ends,
                  &char_starts, &char_ends);
  auto char_spans = TokenSpansToCharSpans(token_spans, char_starts, char_ends);
  if (options.trim_whitespace)
    char_spans = TrimWhitespace(char_spans, points);
  if (options.discard_overlapping_predicted_spans)
    char_spans = DiscardOverlappingByLabel(char_spans);

  std::vector<DetectedSpan> detected;
  for (const auto& span : char_spans) {
    if (!(span.start < span.end && span.end <= points.values.size()))
      continue;
    DetectedSpan out;
    out.label = span.label >= 0 &&
                        static_cast<std::size_t>(span.label) <
                            labels_.span_names.size()
                    ? labels_.span_names[static_cast<std::size_t>(span.label)]
                    : "label_" + std::to_string(span.label);
    out.start = span.start;
    out.end = span.end;
    out.byte_start = points.byte_starts[span.start];
    out.byte_end = points.byte_ends[span.end - 1];
    out.text = source.substr(out.byte_start, out.byte_end - out.byte_start);
    out.placeholder = LabelPlaceholder(out.label);
    detected.push_back(std::move(out));
  }
  prediction.spans = SelectNonOverlapping(std::move(detected));
  if (options.output_mode == "redacted") {
    for (auto& span : prediction.spans) {
      span.label = "redacted";
      span.placeholder = "<REDACTED>";
    }
  }
  return prediction;
}

Value Redactor::Redact(std::string_view text, const RedactOptions& options) {
  if (options.output_mode != "typed" && options.output_mode != "redacted")
    throw std::invalid_argument("output_mode must be typed or redacted");
  if (options.decode_mode != "viterbi" && options.decode_mode != "argmax")
    throw std::invalid_argument("decode_mode must be viterbi or argmax");
  const Prediction prediction = Predict(text, options);
  const StageProfile::Scope timer(profile_, Stage::spans_json);
  return Result(prediction, options);
}

Value Redactor::Result(const Prediction& prediction,
                       const RedactOptions& options) {
  // _redact_text: placeholders in span order (sorted by start).
  std::string redacted;
  std::size_t cursor = 0;
  for (const auto& span : prediction.spans) {
    redacted.append(prediction.text, cursor, span.byte_start - cursor);
    redacted += span.placeholder;
    cursor = span.byte_end;
  }
  redacted.append(prediction.text, cursor, std::string::npos);

  std::map<std::string, std::size_t> by_label;
  for (const auto& span : prediction.spans)
    ++by_label[span.label];
  Value summary = Value::object();
  summary["output_mode"] = options.output_mode;
  summary["span_count"] = prediction.spans.size();
  Value labels = Value::object();
  for (const auto& [label, count] : by_label)
    labels[label] = count;
  summary["by_label"] = std::move(labels);
  summary["decoded_mismatch"] = prediction.decoded_mismatch;

  Value spans = Value::array();
  for (const auto& span : prediction.spans) {
    Value item = Value::object();
    item["label"] = span.label;
    item["start"] = span.start;
    item["end"] = span.end;
    item["text"] = span.text;
    item["placeholder"] = span.placeholder;
    item["byte_start"] = span.byte_start;
    item["byte_end"] = span.byte_end;
    spans.push_back(std::move(item));
  }
  Value result = Value::object();
  result["schema_version"] = 1;
  result["summary"] = std::move(summary);
  result["text"] = prediction.text;
  result["detected_spans"] = std::move(spans);
  result["redacted_text"] = redacted;
  if (prediction.decoded_mismatch)
    result["warning"] =
        "Input text did not exactly match tokenizer round-trip decode; spans "
        "are based on decoded token text.";
  return result;
}

Value Redactor::Decide(const Value& request) {
  if (!request.is_object())
    throw std::invalid_argument("request must be a JSON object");
  RedactOptions options;
  const Value* text = nullptr;
  for (const auto& [key, value] : request.members()) {
    if (key == "model") {
      continue;  // checked by the host
    } else if (key == "text") {
      if (!value.is_string())
        throw std::invalid_argument("text must be a string");
      text = &value;
    } else if (key == "output_mode") {
      if (!value.is_string())
        throw std::invalid_argument("output_mode must be a string");
      options.output_mode = value.str();
    } else if (key == "decode_mode") {
      if (!value.is_string())
        throw std::invalid_argument("decode_mode must be a string");
      options.decode_mode = value.str();
    } else if (key == "trim_whitespace") {
      if (!value.is_bool())
        throw std::invalid_argument("trim_whitespace must be a boolean");
      options.trim_whitespace = value.as_bool();
    } else if (key == "discard_overlapping_predicted_spans") {
      if (!value.is_bool())
        throw std::invalid_argument(
            "discard_overlapping_predicted_spans must be a boolean");
      options.discard_overlapping_predicted_spans = value.as_bool();
    } else {
      throw std::invalid_argument("unknown request field " + key);
    }
  }
  if (!text)
    throw std::invalid_argument("request needs a text string");
  return Redact(text->str(), options);
}

}  // namespace privacy_filter
