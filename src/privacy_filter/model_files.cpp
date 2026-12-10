// SPDX-License-Identifier: Apache-2.0
// Adapted from mecattaf/hy-memory-gufo-extension src/hymemory/model_files.cpp
// (Apache-2.0) for openai/privacy-filter; see UPSTREAM.md.
#include "model_files.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstring>
#include <fstream>
#include <span>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace privacy_filter {
namespace {

using gufo::json::Value;

void Number(const Value& config, const char* name, std::size_t value) {
  const auto* found = config.find(name);
  if (!found || !found->is_number() || found->as_size(~std::size_t{0}) != value)
    throw std::invalid_argument(std::string("unsupported privacy-filter ") +
                                name);
}

void Real(const Value& config, const char* name, double value) {
  const auto* found = config.find(name);
  if (!found || !found->is_number() || found->as_double() != value)
    throw std::invalid_argument(std::string("unsupported privacy-filter ") +
                                name);
}

void Text(const Value& config, const char* name, std::string_view value) {
  const auto* found = config.find(name);
  if (!found || !found->is_string() || found->str() != value)
    throw std::invalid_argument(std::string("unsupported privacy-filter ") +
                                name);
}

void Flag(const Value& config, const char* name, bool value) {
  const auto* found = config.find(name);
  if (!found || !found->is_bool() || found->as_bool() != value)
    throw std::invalid_argument(std::string("unsupported privacy-filter ") +
                                name);
}

bool HasArchitecture(const Value& config) {
  const auto* archs = config.find("architectures");
  if (!archs || !archs->is_array())
    return false;
  for (const auto& item : archs->items())
    if (item.is_string() &&
        item.str() == "OpenAIPrivacyFilterForTokenClassification")
      return true;
  return false;
}

std::size_t ElementBits(gufo::safetensors::Dtype dtype) {
  return gufo::safetensors::Bits(dtype);
}

}  // namespace

Value ReadJson(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open " + path.string());
  constexpr std::size_t kLimit = 32U << 20U;
  std::string text;
  std::array<char, 8192> block{};
  while (input.read(block.data(), block.size()) || input.gcount()) {
    if (text.size() + static_cast<std::size_t>(input.gcount()) > kLimit)
      throw std::invalid_argument("oversized model metadata " + path.string());
    text.append(block.data(), static_cast<std::size_t>(input.gcount()));
  }
  if (input.bad())
    throw std::runtime_error("cannot read " + path.string());
  return gufo::json::parse(text);
}

ModelConfig ParseConfig(const Value& config) {
  if (!config.is_object())
    throw std::invalid_argument("privacy-filter config is not an object");
  Text(config, "model_type", "openai_privacy_filter");
  if (!HasArchitecture(config))
    throw std::invalid_argument(
        "privacy-filter config does not name "
        "OpenAIPrivacyFilterForTokenClassification");
  Flag(config, "attention_bias", true);
  Flag(config, "tie_word_embeddings", false);
  Number(config, "hidden_size", 640);
  Number(config, "num_hidden_layers", 8);
  Number(config, "vocab_size", 200064);
  Number(config, "intermediate_size", 640);
  Number(config, "num_local_experts", 128);
  Number(config, "num_experts_per_tok", 4);
  Number(config, "num_attention_heads", 14);
  Number(config, "num_key_value_heads", 2);
  Number(config, "head_dim", 64);
  Number(config, "sliding_window", 128);
  Number(config, "pad_token_id", 199999);
  Real(config, "rms_norm_eps", 1e-5);
  if (config.find("quantization_config"))
    throw std::invalid_argument(
        "privacy-filter provider requires the original unquantized weights");
  const auto* rope = config.find("rope_parameters");
  if (!rope || !rope->is_object())
    throw std::invalid_argument("missing privacy-filter rope_parameters");
  Text(*rope, "rope_type", "yarn");
  Real(*rope, "rope_theta", 150000.0);
  Real(*rope, "factor", 32.0);
  Real(*rope, "beta_fast", 32.0);
  Real(*rope, "beta_slow", 1.0);
  Number(*rope, "original_max_position_embeddings", 4096);
  Flag(*rope, "truncate", false);

  ModelConfig out;
  if (const auto* n_ctx = config.find("default_n_ctx"); n_ctx && n_ctx->is_number())
    out.default_n_ctx = n_ctx->as_size(out.default_n_ctx);

  const auto* id2label = config.find("id2label");
  if (!id2label || !id2label->is_object() || id2label->empty())
    throw std::invalid_argument("privacy-filter config has no id2label");
  const std::size_t count = id2label->size();
  if (count > 4096)
    throw std::invalid_argument("privacy-filter id2label is too large");
  out.labels.assign(count, {});
  std::vector<bool> seen(count, false);
  for (const auto& [key, value] : id2label->members()) {
    std::size_t id = 0;
    const auto* end = key.data() + key.size();
    const auto parsed = std::from_chars(key.data(), end, id);
    if (parsed.ec != std::errc() || parsed.ptr != end || id >= count ||
        seen[id] || !value.is_string() || value.str().empty())
      throw std::invalid_argument("invalid privacy-filter id2label entry " +
                                  key);
    seen[id] = true;
    out.labels[id] = value.str();
  }
  return out;
}

bool ProbeModel(std::string_view directory) {
  try {
    const std::filesystem::path root(directory);
    if (!std::filesystem::is_regular_file(root / "model.safetensors"))
      return false;
    (void)ParseConfig(ReadJson(root / "config.json"));
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

bool ResolveModel(std::string_view directory, std::string* error) {
  try {
    const std::filesystem::path root(directory);
    (void)ParseConfig(ReadJson(root / "config.json"));
    for (const char* name :
         {"model.safetensors", "tokenizer.json", "viterbi_calibration.json"}) {
      if (!std::filesystem::is_regular_file(root / name))
        throw std::invalid_argument(std::string("missing ") + name + " in " +
                                    root.string());
    }
    return true;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return false;
  }
}

std::uint64_t TensorView::elements() const {
  std::uint64_t n = 1;
  for (auto d : shape)
    n *= d;
  return n;
}

const std::uint16_t* TensorView::bf16() const {
  if (dtype != gufo::safetensors::Dtype::kBF16)
    throw std::logic_error("tensor is not BF16");
  // Bulk BF16 tensors are read in place; the mapping is page aligned, so
  // this holds whenever the tensor offset is even.
  if (reinterpret_cast<std::uintptr_t>(data) % alignof(std::uint16_t) != 0)
    throw std::invalid_argument("BF16 tensor is not 2-byte aligned");
  return reinterpret_cast<const std::uint16_t*>(data);
}

std::vector<float> TensorView::ToFloat() const {
  std::vector<float> out(static_cast<std::size_t>(elements()));
  if (dtype == gufo::safetensors::Dtype::kF32) {
    std::memcpy(out.data(), data, out.size() * sizeof(float));
  } else if (dtype == gufo::safetensors::Dtype::kBF16) {
    for (std::size_t i = 0; i < out.size(); ++i) {
      std::uint16_t half = 0;
      std::memcpy(&half, data + 2 * i, sizeof(half));
      const std::uint32_t bits = static_cast<std::uint32_t>(half) << 16U;
      std::memcpy(&out[i], &bits, sizeof(float));
    }
  } else {
    throw std::logic_error("tensor is neither BF16 nor F32");
  }
  return out;
}

ModelFiles::ModelFiles(std::filesystem::path directory)
    : directory_(std::move(directory)),
      config_(ParseConfig(ReadJson(directory_ / "config.json"))) {
  const auto path = directory_ / "model.safetensors";
  std::string error;
  mapping_ = gufo::platform::ReadOnlyMappedFile::Open(path, &error);
  if (!mapping_.valid())
    throw std::runtime_error("cannot map " + path.string() + ": " + error);
  header_ = gufo::safetensors::Parse(
      std::as_bytes(std::span(mapping_.data(), mapping_.size())));
  for (std::size_t i = 0; i < header_.tensors.size(); ++i)
    index_.emplace(header_.tensors[i].name, i);
}

bool ModelFiles::Contains(std::string_view name) const {
  return index_.find(name) != index_.end();
}

TensorView ModelFiles::Get(std::string_view name,
                           gufo::safetensors::Dtype dtype,
                           std::initializer_list<std::uint64_t> shape) const {
  const auto found = index_.find(name);
  if (found == index_.end())
    throw std::invalid_argument("privacy-filter weights lack " +
                                std::string(name));
  const auto& tensor = header_.tensors[found->second];
  if (tensor.dtype != dtype)
    throw std::invalid_argument(
        "privacy-filter tensor " + std::string(name) + " is " +
        std::string(gufo::safetensors::Name(tensor.dtype)) + ", expected " +
        std::string(gufo::safetensors::Name(dtype)));
  if (!std::equal(tensor.shape.begin(), tensor.shape.end(), shape.begin(),
                  shape.end()))
    throw std::invalid_argument("privacy-filter tensor " + std::string(name) +
                                " has an unexpected shape");
  TensorView view;
  view.dtype = tensor.dtype;
  view.shape = tensor.shape;
  view.bytes = tensor.end - tensor.begin;
  const std::uint64_t expected = view.elements() * ElementBits(dtype) / 8;
  if (view.bytes != expected)
    throw std::invalid_argument("privacy-filter tensor " + std::string(name) +
                                " has an inconsistent extent");
  view.data = mapping_.data() + header_.payload_offset + tensor.begin;
  return view;
}

}  // namespace privacy_filter
