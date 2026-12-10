// SPDX-License-Identifier: Apache-2.0
// Label space, constrained Viterbi decoding and span reconstruction, ported
// from the reference runtime (github.com/openai/privacy-filter @ f7f00ca7,
// Apache-2.0): opf/_core/sequence_labeling.py build_label_info,
// opf/_core/decoding.py ViterbiCRFDecoder, opf/_core/spans.py and
// opf/_core/runtime.py predict_text.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace privacy_filter {

struct LabelSpace {
  std::vector<std::string> token_labels;  // id2label, e.g. "B-secret"
  std::vector<std::string> span_names;    // "O", then base labels in order
  std::vector<int> token_to_span;         // per token label
  std::vector<char> boundary;             // 'B', 'I', 'E', 'S', or 0 for O
  int background_token = -1;
  int background_span = 0;
};

// opf build_label_info: "O" plus B/I/E/S for every base label.
LabelSpace BuildLabelSpace(const std::vector<std::string>& class_names);

// The six transition biases of one Viterbi operating point, in the order of
// opf VITERBI_BIAS_KEYS.
struct ViterbiBiases {
  float background_stay = 0.0f;
  float background_to_start = 0.0f;
  float inside_to_continue = 0.0f;
  float inside_to_end = 0.0f;
  float end_to_background = 0.0f;
  float end_to_start = 0.0f;
};

// Reads viterbi_calibration.json with the reference's exact-keys rules
// (resolve_viterbi_biases_from_calibration_path). Throws
// std::invalid_argument.
ViterbiBiases ReadViterbiCalibration(const std::filesystem::path& path);

class ViterbiDecoder {
public:
  ViterbiDecoder(const LabelSpace& labels, const ViterbiBiases& biases);
  // log_probs: [tokens, classes] FP32. Returns one label id per token.
  std::vector<int> Decode(const float* log_probs, std::size_t tokens) const;
  std::size_t classes() const { return classes_; }
  const std::vector<float>& transitions() const { return transitions_; }

private:
  std::size_t classes_ = 0;
  std::vector<float> start_;
  std::vector<float> end_;
  std::vector<float> transitions_;  // [prev, next]
};

std::vector<int> ArgmaxLabels(const float* log_probs, std::size_t tokens,
                              std::size_t classes);

// (span label index, start, end) with end exclusive; tokens or characters.
struct LabeledRange {
  int label = 0;
  std::size_t start = 0;
  std::size_t end = 0;
  bool operator==(const LabeledRange&) const = default;
};

// opf labels_to_spans over consecutive token indices 0..n-1.
std::vector<LabeledRange> LabelsToSpans(const std::vector<int>& labels,
                                        const LabelSpace& space);

// Unicode code point view of UTF-8 text: the byte range of each code point.
struct CodePoints {
  std::vector<char32_t> values;
  std::vector<std::size_t> byte_starts;
  std::vector<std::size_t> byte_ends;
};
// `text` must be valid UTF-8.
CodePoints DecodeCodePoints(std::string_view text);

// opf _decode_text_and_token_char_ranges: character ranges of tokens given
// their byte ranges in the decoded text.
void TokenCharRanges(const CodePoints& text,
                     const std::vector<std::size_t>& token_byte_starts,
                     const std::vector<std::size_t>& token_byte_ends,
                     std::vector<std::size_t>* char_starts,
                     std::vector<std::size_t>* char_ends);

std::vector<LabeledRange> TokenSpansToCharSpans(
    const std::vector<LabeledRange>& spans,
    const std::vector<std::size_t>& char_starts,
    const std::vector<std::size_t>& char_ends);

// Python str.isspace() for one code point.
bool IsPythonSpace(char32_t c);
std::vector<LabeledRange> TrimWhitespace(const std::vector<LabeledRange>& spans,
                                         const CodePoints& text);
std::vector<LabeledRange> DiscardOverlappingByLabel(
    const std::vector<LabeledRange>& spans);

// opf _label_placeholder: "<" + upper(label) with non-alphanumerics -> "_" +
// ">".
std::string LabelPlaceholder(std::string_view label);

}  // namespace privacy_filter
