// SPDX-License-Identifier: Apache-2.0
// Ported from github.com/openai/privacy-filter @ f7f00ca7 (Apache-2.0); see
// decoding.hpp for the function each part reproduces.
#include "decoding.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

#include "model_files.hpp"

namespace privacy_filter {
namespace {

// opf decoding.py _NEG_INF: a large finite negative score.
constexpr float kNegInf = -1e9f;

bool StartsSpan(char tag) { return tag == 'B' || tag == 'S'; }

}  // namespace

LabelSpace BuildLabelSpace(const std::vector<std::string>& class_names) {
  LabelSpace space;
  space.token_labels = class_names;
  space.span_names.push_back("O");
  space.token_to_span.assign(class_names.size(), -1);
  space.boundary.assign(class_names.size(), 0);
  std::map<std::string, int, std::less<>> span_lookup{{"O", 0}};
  std::map<std::string, std::set<char>, std::less<>> boundaries;
  for (std::size_t idx = 0; idx < class_names.size(); ++idx) {
    const std::string& name = class_names[idx];
    if (name == "O") {
      space.background_token = static_cast<int>(idx);
      space.token_to_span[idx] = 0;
      continue;
    }
    const auto dash = name.find('-');
    if (dash != 1 || dash + 1 >= name.size() ||
        std::string_view("BIES").find(name[0]) == std::string_view::npos)
      throw std::invalid_argument("unsupported privacy-filter label " + name);
    const std::string base = name.substr(dash + 1);
    auto found = span_lookup.find(base);
    if (found == span_lookup.end()) {
      found = span_lookup
                  .emplace(base, static_cast<int>(space.span_names.size()))
                  .first;
      space.span_names.push_back(base);
    }
    space.token_to_span[idx] = found->second;
    space.boundary[idx] = name[0];
    if (!boundaries[base].insert(name[0]).second)
      throw std::invalid_argument("duplicate privacy-filter label " + name);
  }
  if (space.background_token < 0)
    throw std::invalid_argument("class names must include background label O");
  for (const auto& [base, tags] : boundaries)
    if (tags.size() != 4)
      throw std::invalid_argument("missing boundary classes for label " +
                                  base);
  return space;
}

ViterbiBiases ReadViterbiCalibration(const std::filesystem::path& path) {
  const auto artifact = ReadJson(path);
  auto exact = [](const gufo::json::Value& value,
                  std::initializer_list<const char*> keys,
                  const char* field) {
    if (!value.is_object() || value.size() != keys.size())
      throw std::invalid_argument(std::string(field) +
                                  " must contain exactly the expected keys");
    for (const char* key : keys)
      if (!value.find(key))
        throw std::invalid_argument(std::string(field) + " lacks " + key);
  };
  exact(artifact, {"operating_points"}, "calibration artifact");
  const auto& points = *artifact.find("operating_points");
  exact(points, {"default"}, "operating_points");
  const auto& point = *points.find("default");
  exact(point, {"biases"}, "operating_points.default");
  const auto& biases = *point.find("biases");
  static constexpr const char* kKeys[] = {
      "transition_bias_background_stay",
      "transition_bias_background_to_start",
      "transition_bias_inside_to_continue",
      "transition_bias_inside_to_end",
      "transition_bias_end_to_background",
      "transition_bias_end_to_start"};
  exact(biases,
        {kKeys[0], kKeys[1], kKeys[2], kKeys[3], kKeys[4], kKeys[5]},
        "operating_points.default.biases");
  float values[6];
  for (int i = 0; i < 6; ++i) {
    const auto* v = biases.find(kKeys[i]);
    if (!v->is_number())
      throw std::invalid_argument(std::string(kKeys[i]) + " must be numeric");
    values[i] = static_cast<float>(v->as_double());
  }
  return {values[0], values[1], values[2], values[3], values[4], values[5]};
}

ViterbiDecoder::ViterbiDecoder(const LabelSpace& labels,
                               const ViterbiBiases& biases)
    : classes_(labels.token_labels.size()) {
  const std::size_t n = classes_;
  start_.assign(n, kNegInf);
  end_.assign(n, kNegInf);
  transitions_.assign(n * n, kNegInf);
  const int bg_token = labels.background_token;
  const int bg_span = labels.background_span;
  for (std::size_t i = 0; i < n; ++i) {
    const char tag = labels.boundary[i];
    const int span = labels.token_to_span[i];
    const bool i_bg = span == bg_span || static_cast<int>(i) == bg_token;
    if (StartsSpan(tag) || static_cast<int>(i) == bg_token)
      start_[i] = 0.0f;
    if (tag == 'E' || tag == 'S' || static_cast<int>(i) == bg_token)
      end_[i] = 0.0f;
    for (std::size_t j = 0; j < n; ++j) {
      const char next_tag = labels.boundary[j];
      const int next_span = labels.token_to_span[j];
      const bool j_bg =
          next_span == bg_span || static_cast<int>(j) == bg_token;
      // _is_valid_transition
      bool valid = false;
      if (i_bg || tag == 'E' || tag == 'S')
        valid = j_bg || StartsSpan(next_tag);
      else if (tag == 'B' || tag == 'I')
        valid = span == next_span && (next_tag == 'I' || next_tag == 'E');
      if (!valid)
        continue;
      // _transition_bias
      float bias = 0.0f;
      if (i_bg) {
        if (j_bg)
          bias = biases.background_stay;
        else if (StartsSpan(next_tag))
          bias = biases.background_to_start;
      } else if (tag == 'B' || tag == 'I') {
        if (next_tag == 'I' && span == next_span)
          bias = biases.inside_to_continue;
        else if (next_tag == 'E' && span == next_span)
          bias = biases.inside_to_end;
      } else if (tag == 'E' || tag == 'S') {
        if (j_bg)
          bias = biases.end_to_background;
        else if (StartsSpan(next_tag))
          bias = biases.end_to_start;
      }
      transitions_[i * n + j] = bias;
    }
  }
}

std::vector<int> ViterbiDecoder::Decode(const float* log_probs,
                                        std::size_t tokens) const {
  const std::size_t n = classes_;
  if (tokens == 0)
    return {};
  std::vector<float> scores(n), next(n);
  for (std::size_t j = 0; j < n; ++j)
    scores[j] = log_probs[j] + start_[j];
  std::vector<int> back((tokens - 1) * n);
  for (std::size_t t = 1; t < tokens; ++t) {
    const float* emit = log_probs + t * n;
    for (std::size_t j = 0; j < n; ++j) {
      // torch max(dim=0): the first index of the maximum.
      float best = scores[0] + transitions_[j];
      int arg = 0;
      for (std::size_t i = 1; i < n; ++i) {
        const float candidate = scores[i] + transitions_[i * n + j];
        if (candidate > best) {
          best = candidate;
          arg = static_cast<int>(i);
        }
      }
      next[j] = best + emit[j];
      back[(t - 1) * n + j] = arg;
    }
    scores.swap(next);
  }
  // Scores stay finite (kNegInf is finite), so the reference's all-infinite
  // fallback cannot trigger.
  for (std::size_t j = 0; j < n; ++j)
    scores[j] = scores[j] + end_[j];
  int last = 0;
  for (std::size_t j = 1; j < n; ++j)
    if (scores[j] > scores[static_cast<std::size_t>(last)])
      last = static_cast<int>(j);
  std::vector<int> path(tokens);
  path[tokens - 1] = last;
  for (std::size_t t = tokens - 1; t-- > 0;) {
    last = back[t * n + static_cast<std::size_t>(last)];
    path[t] = last;
  }
  return path;
}

std::vector<int> ArgmaxLabels(const float* log_probs, std::size_t tokens,
                              std::size_t classes) {
  std::vector<int> out(tokens);
  for (std::size_t t = 0; t < tokens; ++t) {
    const float* row = log_probs + t * classes;
    int best = 0;
    for (std::size_t j = 1; j < classes; ++j)
      if (row[j] > row[static_cast<std::size_t>(best)])
        best = static_cast<int>(j);
    out[t] = best;
  }
  return out;
}

std::vector<LabeledRange> LabelsToSpans(const std::vector<int>& labels,
                                        const LabelSpace& space) {
  std::vector<LabeledRange> spans;
  int current = -1;
  long start = -1;
  long previous = -1;
  auto flush_previous = [&] {
    if (current >= 0 && start >= 0 && previous >= 0)
      spans.push_back({current, static_cast<std::size_t>(start),
                       static_cast<std::size_t>(previous + 1)});
  };
  for (std::size_t idx = 0; idx < labels.size(); ++idx) {
    const int label = labels[idx];
    const long token = static_cast<long>(idx);
    if (label < 0 || static_cast<std::size_t>(label) >= space.token_to_span.size()) {
      previous = token;
      continue;
    }
    const int span = space.token_to_span[static_cast<std::size_t>(label)];
    const char tag = space.boundary[static_cast<std::size_t>(label)];
    if (span == space.background_span) {
      if (current >= 0 && start >= 0)
        spans.push_back({current, static_cast<std::size_t>(start), idx});
      current = -1;
      start = -1;
      previous = token;
      continue;
    }
    if (tag == 'S') {
      flush_previous();
      spans.push_back({span, idx, idx + 1});
      current = -1;
      start = -1;
    } else if (tag == 'B') {
      flush_previous();
      current = span;
      start = token;
    } else if (tag == 'I') {
      if (current < 0 || current != span) {
        flush_previous();
        current = span;
        start = token;
      }
    } else if (tag == 'E') {
      if (current < 0 || current != span || start < 0) {
        flush_previous();
        spans.push_back({span, idx, idx + 1});
      } else {
        spans.push_back({current, static_cast<std::size_t>(start), idx + 1});
      }
      current = -1;
      start = -1;
    } else {
      flush_previous();
      current = -1;
      start = -1;
    }
    previous = token;
  }
  flush_previous();
  return spans;
}

CodePoints DecodeCodePoints(std::string_view text) {
  CodePoints out;
  const auto* s = reinterpret_cast<const unsigned char*>(text.data());
  std::size_t i = 0;
  while (i < text.size()) {
    const unsigned char c = s[i];
    std::size_t length = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
    if (i + length > text.size())
      throw std::invalid_argument("truncated UTF-8");
    char32_t value = length == 1   ? c
                     : length == 2 ? (c & 0x1FU)
                     : length == 3 ? (c & 0x0FU)
                                   : (c & 0x07U);
    for (std::size_t k = 1; k < length; ++k)
      value = (value << 6U) | (s[i + k] & 0x3FU);
    out.values.push_back(value);
    out.byte_starts.push_back(i);
    out.byte_ends.push_back(i + length);
    i += length;
  }
  return out;
}

void TokenCharRanges(const CodePoints& text,
                     const std::vector<std::size_t>& token_byte_starts,
                     const std::vector<std::size_t>& token_byte_ends,
                     std::vector<std::size_t>* char_starts,
                     std::vector<std::size_t>* char_ends) {
  char_starts->clear();
  char_ends->clear();
  for (std::size_t t = 0; t < token_byte_starts.size(); ++t) {
    // bisect_right(char_byte_ends, token_start)
    const std::size_t start = static_cast<std::size_t>(
        std::upper_bound(text.byte_ends.begin(), text.byte_ends.end(),
                         token_byte_starts[t]) -
        text.byte_ends.begin());
    // bisect_left(char_byte_starts, token_end)
    std::size_t end = static_cast<std::size_t>(
        std::lower_bound(text.byte_starts.begin(), text.byte_starts.end(),
                         token_byte_ends[t]) -
        text.byte_starts.begin());
    if (end < start)
      end = start;
    char_starts->push_back(start);
    char_ends->push_back(end);
  }
  if (!char_ends->empty() && char_ends->back() != text.values.size())
    throw std::runtime_error(
        "character length mismatch for decoded text");
}

std::vector<LabeledRange> TokenSpansToCharSpans(
    const std::vector<LabeledRange>& spans,
    const std::vector<std::size_t>& char_starts,
    const std::vector<std::size_t>& char_ends) {
  std::vector<LabeledRange> out;
  for (const auto& span : spans) {
    if (!(span.start < span.end && span.end <= char_starts.size()))
      continue;
    const std::size_t start = char_starts[span.start];
    const std::size_t end = char_ends[span.end - 1];
    if (end <= start)
      continue;
    out.push_back({span.label, start, end});
  }
  return out;
}

bool IsPythonSpace(char32_t c) {
  return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 ||
         c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
         c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F ||
         c == 0x3000;
}

std::vector<LabeledRange> TrimWhitespace(const std::vector<LabeledRange>& spans,
                                         const CodePoints& text) {
  std::vector<LabeledRange> out;
  for (auto span : spans) {
    if (!(span.start < span.end && span.end <= text.values.size()))
      continue;
    while (span.start < span.end && IsPythonSpace(text.values[span.start]))
      ++span.start;
    while (span.end > span.start && IsPythonSpace(text.values[span.end - 1]))
      --span.end;
    if (span.end > span.start)
      out.push_back(span);
  }
  return out;
}

std::vector<LabeledRange> DiscardOverlappingByLabel(
    const std::vector<LabeledRange>& spans) {
  // Labels in first-appearance order, as Python's defaultdict iterates.
  std::vector<int> order;
  std::map<int, std::vector<LabeledRange>> by_label;
  for (const auto& span : spans) {
    if (!by_label.count(span.label))
      order.push_back(span.label);
    by_label[span.label].push_back(span);
  }
  std::vector<LabeledRange> kept;
  for (const int label : order) {
    auto group = by_label[label];
    std::stable_sort(group.begin(), group.end(),
                     [](const LabeledRange& a, const LabeledRange& b) {
                       const long la = static_cast<long>(a.end - a.start);
                       const long lb = static_cast<long>(b.end - b.start);
                       return std::tuple(a.start, -la) <
                              std::tuple(b.start, -lb);
                     });
    std::vector<LabeledRange> kept_group;
    for (const auto& span : group) {
      bool overlap = false;
      for (const auto& k : kept_group)
        if (!(span.end <= k.start || span.start >= k.end))
          overlap = true;
      if (!overlap)
        kept_group.push_back(span);
    }
    kept.insert(kept.end(), kept_group.begin(), kept_group.end());
  }
  std::stable_sort(kept.begin(), kept.end(),
                   [](const LabeledRange& a, const LabeledRange& b) {
                     return std::tuple(a.start, a.end, a.label) <
                            std::tuple(b.start, b.end, b.label);
                   });
  return kept;
}

std::string LabelPlaceholder(std::string_view label) {
  std::string normalized;
  bool pending_separator = false;
  for (const char raw : label) {
    const unsigned char c = static_cast<unsigned char>(raw);
    const bool alnum = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') ||
                       (c >= 'A' && c <= 'Z');
    if (alnum) {
      if (pending_separator)
        normalized.push_back('_');
      pending_separator = false;
      normalized.push_back(static_cast<char>(c >= 'a' && c <= 'z' ? c - 32 : c));
    } else {
      // A run of other characters becomes one "_"; strip("_") drops it at
      // either end.
      pending_separator = !normalized.empty();
    }
  }
  if (normalized.empty())
    normalized = "REDACTED";
  return "<" + normalized + ">";
}

}  // namespace privacy_filter
