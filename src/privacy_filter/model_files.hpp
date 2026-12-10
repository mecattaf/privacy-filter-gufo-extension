// SPDX-License-Identifier: Apache-2.0
// Model directory reading for openai/privacy-filter (Hugging Face layout).
// The structure (strict config check, mapped safetensors, named tensor
// lookup) is adapted from mecattaf/hy-memory-gufo-extension
// src/hymemory/model_files.* (Apache-2.0); see UPSTREAM.md.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <gufo/ext/json.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/safetensors.hpp>
#include <initializer_list>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace privacy_filter {

// The numbers the kernels are written for, read from config.json and checked
// against the published checkpoint. Only the label space may differ (for
// fine-tunes that keep the architecture).
struct ModelConfig {
  std::size_t hidden = 640;
  std::size_t layers = 8;
  std::size_t vocab = 200064;
  std::size_t intermediate = 640;
  std::size_t experts = 128;
  std::size_t experts_per_token = 4;
  std::size_t heads = 14;
  std::size_t kv_heads = 2;
  std::size_t head_dim = 64;
  // Banded bidirectional attention: each token sees `left_context` tokens
  // before it and `right_context` after it (HF sliding_window = 128).
  std::size_t left_context = 128;
  std::size_t right_context = 128;
  double rms_eps = 1e-5;
  // YaRN RoPE (opf RotaryEmbedding): theta, factor, initial context,
  // ntk_alpha (HF beta_slow) and ntk_beta (HF beta_fast).
  double rope_theta = 150000.0;
  double rope_factor = 32.0;
  std::size_t rope_initial_context = 4096;
  double rope_ntk_alpha = 1.0;
  double rope_ntk_beta = 32.0;
  float swiglu_limit = 7.0f;
  float swiglu_alpha = 1.702f;
  std::int32_t pad_token_id = 199999;
  std::size_t default_n_ctx = 128000;
  // id2label in id order, e.g. "O", "B-account_number", ...
  std::vector<std::string> labels;
};

gufo::json::Value ReadJson(const std::filesystem::path& path);
// Throws std::invalid_argument naming the first unsupported field.
ModelConfig ParseConfig(const gufo::json::Value& config);
// Cheap metadata probe: config.json identity and model.safetensors present.
// Never maps or reads tensor payloads.
bool ProbeModel(std::string_view directory);
// Full artifact check without loading weights: config and safetensors header.
bool ResolveModel(std::string_view directory, std::string* error);

struct TensorView {
  const std::uint8_t* data = nullptr;
  gufo::safetensors::Dtype dtype = gufo::safetensors::Dtype::kU8;
  std::vector<std::uint64_t> shape;
  std::uint64_t bytes = 0;
  std::uint64_t elements() const;
  // In-place BF16 elements (checked dtype and alignment).
  const std::uint16_t* bf16() const;
  // A copy widened to FP32 (BF16 or F32 tensors).
  std::vector<float> ToFloat() const;
};

class ModelFiles {
public:
  explicit ModelFiles(std::filesystem::path directory);
  ModelFiles(const ModelFiles&) = delete;
  ModelFiles& operator=(const ModelFiles&) = delete;

  bool Contains(std::string_view name) const;
  // Throws std::invalid_argument if the tensor is missing or its dtype or
  // shape differs.
  TensorView Get(std::string_view name, gufo::safetensors::Dtype dtype,
                 std::initializer_list<std::uint64_t> shape) const;
  const ModelConfig& config() const { return config_; }
  const std::filesystem::path& directory() const { return directory_; }

private:
  std::filesystem::path directory_;
  ModelConfig config_;
  gufo::platform::ReadOnlyMappedFile mapping_;
  gufo::safetensors::Header header_;
  std::map<std::string, std::size_t, std::less<>> index_;
};

}  // namespace privacy_filter
