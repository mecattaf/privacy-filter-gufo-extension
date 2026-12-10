// SPDX-License-Identifier: Apache-2.0
// o200k_base tokenization with per-token byte ranges, through the model's
// tokenizer.json (Rust tokenizers bridge).
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

struct PfTokenizer;

namespace privacy_filter {

struct Encoding {
  std::vector<std::int32_t> ids;
  // Byte range of each token in the concatenated token bytes, which equal
  // the input whenever round_trips is true.
  std::vector<std::size_t> byte_starts;
  std::vector<std::size_t> byte_ends;
  bool round_trips = true;
  // The UTF-8 text the token bytes spell (equal to the input when
  // round_trips; otherwise decoded with U+FFFD replacement like Python's
  // errors="replace").
  std::string decoded;
};

class Tokenizer {
public:
  explicit Tokenizer(const std::filesystem::path& model_directory);
  ~Tokenizer();
  Tokenizer(const Tokenizer&) = delete;
  Tokenizer& operator=(const Tokenizer&) = delete;

  // Throws std::invalid_argument for text that is not valid UTF-8.
  Encoding Encode(std::string_view text) const;
  std::vector<std::int32_t> EncodeIds(std::string_view text) const;
  const std::string& Piece(std::int32_t id) const;
  std::size_t vocab_size() const { return pieces_.size(); }

private:
  PfTokenizer* handle_ = nullptr;
  std::vector<std::string> pieces_;
};

}  // namespace privacy_filter
