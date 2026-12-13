// SPDX-License-Identifier: Apache-2.0
// Text in, detected spans and redacted text out: the opf predict_text and
// OPF.redact pipeline (github.com/openai/privacy-filter @ f7f00ca7,
// opf/_core/runtime.py and opf/_api.py, Apache-2.0) over a Backend.
#pragma once

#include <cstddef>
#include <cstdint>
#include <gufo/ext/json.hpp>
#include <string>
#include <string_view>
#include <vector>

#include "backend.hpp"
#include "decoding.hpp"
#include "profile.hpp"
#include "tokenizer.hpp"

namespace privacy_filter {

struct RedactOptions {
  std::string output_mode = "typed";    // typed | redacted
  std::string decode_mode = "viterbi";  // viterbi | argmax
  bool trim_whitespace = true;
  bool discard_overlapping_predicted_spans = false;
};

struct DetectedSpan {
  std::string label;
  std::size_t start = 0;  // Unicode code points, as Python str indices
  std::size_t end = 0;
  std::size_t byte_start = 0;  // UTF-8 bytes of `text`
  std::size_t byte_end = 0;
  std::string text;
  std::string placeholder;
};

struct Prediction {
  std::string text;
  std::vector<DetectedSpan> spans;
  bool decoded_mismatch = false;
  // Diagnostics for parity tests.
  std::vector<std::int32_t> ids;
  std::vector<float> log_probs;  // [tokens, classes]
  std::vector<int> labels;       // decoded label id per token
};

class Redactor {
public:
  // `window` is the opf n_ctx: texts are split into consecutive windows of
  // that many tokens, each run from position 0. `max_tokens` bounds one
  // request (0: unbounded).
  Redactor(const LabelSpace& labels, const ViterbiBiases& biases,
           const Tokenizer& tokenizer, Backend& backend, std::size_t window,
           std::size_t max_tokens, StageProfile* profile = nullptr);

  Prediction Predict(std::string_view text, const RedactOptions& options);
  // The opf schema_version 1 result (OUTPUT_SCHEMAS.md), plus byte offsets
  // on each span.
  gufo::json::Value Redact(std::string_view text,
                           const RedactOptions& options);
  // The Redact result of a finished prediction (no second forward).
  static gufo::json::Value Result(const Prediction& prediction,
                                  const RedactOptions& options);
  // Parses a /v1/systemone body (see docs/MODEL-CONTRACT.md); throws
  // std::invalid_argument for a malformed request.
  gufo::json::Value Decide(const gufo::json::Value& request);

  // Per-token log-probabilities of `ids`, windowed as Predict does.
  std::vector<float> LogProbs(const std::vector<std::int32_t>& ids);

  const LabelSpace& labels() const { return labels_; }
  std::size_t window() const { return window_; }

private:
  LabelSpace labels_;
  ViterbiDecoder decoder_;
  const Tokenizer& tokenizer_;
  Backend& backend_;
  std::size_t window_;
  std::size_t max_tokens_;
  StageProfile* profile_ = nullptr;  // stage timers; null: off
};

}  // namespace privacy_filter
