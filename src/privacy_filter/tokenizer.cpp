// SPDX-License-Identifier: Apache-2.0
// Wrapper adapted from mecattaf/hy-memory-gufo-extension
// src/hymemory/tokenizer.cpp (Apache-2.0); see UPSTREAM.md.
#include "tokenizer.hpp"

#include <gufo/ext/utf8.hpp>
#include <stdexcept>
#include <string>

#include "tokenizer_bridge.h"

namespace privacy_filter {
namespace {

std::string TakeError(PfBytes error, const char* fallback) {
  std::string message = error.data
                            ? std::string(reinterpret_cast<char*>(error.data),
                                          error.len)
                            : std::string(fallback);
  pf_bytes_free(error);
  return message;
}

// Python bytes.decode("utf-8", errors="replace"): each maximal invalid
// subpart becomes one U+FFFD (Gufo's decoder has the same rule).
std::string DecodeReplacing(std::string_view bytes) {
  gufo::core::Utf8Decoder decoder;
  return decoder.Push(bytes, true);
}

}  // namespace

Tokenizer::Tokenizer(const std::filesystem::path& model_directory) {
  const std::string root = model_directory.string();
  PfBytes error{};
  handle_ = pf_tokenizer_open(reinterpret_cast<const uint8_t*>(root.data()),
                              root.size(), &error);
  if (!handle_)
    throw std::runtime_error("privacy-filter tokenizer: " +
                             TakeError(error, "cannot open tokenizer.json"));
  const std::uint32_t vocab = pf_tokenizer_vocab_size(handle_);
  pieces_.resize(vocab);
  for (std::uint32_t id = 0; id < vocab; ++id) {
    PfBytes piece{};
    PfBytes piece_error{};
    if (pf_tokenizer_piece(handle_, id, &piece, &piece_error) != 0) {
      pf_tokenizer_close(handle_);
      handle_ = nullptr;
      throw std::runtime_error("privacy-filter tokenizer: " +
                               TakeError(piece_error, "bad token piece"));
    }
    if (piece.data)
      pieces_[id].assign(reinterpret_cast<char*>(piece.data), piece.len);
    pf_bytes_free(piece);
  }
}

Tokenizer::~Tokenizer() { pf_tokenizer_close(handle_); }

std::vector<std::int32_t> Tokenizer::EncodeIds(std::string_view text) const {
  if (DecodeReplacing(text) != text)
    throw std::invalid_argument("text is not valid UTF-8");
  PfIds ids{};
  PfBytes error{};
  if (pf_tokenizer_encode(handle_, reinterpret_cast<const uint8_t*>(text.data()),
                          text.size(), &ids, &error) != 0)
    throw std::invalid_argument("privacy-filter tokenizer: " +
                                TakeError(error, "encode failed"));
  std::vector<std::int32_t> out(ids.data, ids.data + ids.len);
  pf_ids_free(ids);
  return out;
}

const std::string& Tokenizer::Piece(std::int32_t id) const {
  if (id < 0 || static_cast<std::size_t>(id) >= pieces_.size())
    throw std::out_of_range("token id out of range");
  return pieces_[static_cast<std::size_t>(id)];
}

Encoding Tokenizer::Encode(std::string_view text) const {
  Encoding encoding;
  encoding.ids = EncodeIds(text);
  encoding.byte_starts.reserve(encoding.ids.size());
  encoding.byte_ends.reserve(encoding.ids.size());
  std::string joined;
  joined.reserve(text.size());
  for (const auto id : encoding.ids) {
    encoding.byte_starts.push_back(joined.size());
    joined += Piece(id);
    encoding.byte_ends.push_back(joined.size());
  }
  encoding.round_trips = joined == text;
  encoding.decoded =
      encoding.round_trips ? std::string(text) : DecodeReplacing(joined);
  return encoding;
}

}  // namespace privacy_filter
