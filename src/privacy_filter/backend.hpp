// SPDX-License-Identifier: Apache-2.0
// The compute boundary of the privacy filter. A backend turns one window of
// token ids into per-token label logits; everything around it (tokenizer,
// windowing, Viterbi decoding, spans, JSON) is shared host code. The CPU
// backend is the FP32 oracle; an NPU backend (AMD XDNA, wave 2) implements
// the same interface and is qualified against the CPU one.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "npu_plan.hpp"
#include "profile.hpp"

namespace privacy_filter {

class ModelFiles;

// Optional intermediate values for parity tests, all FP32, row-major,
// [tokens, hidden] unless noted. Backends fill what they can; an NPU backend
// may leave per-layer taps empty. With router_only set, only the router
// choices and weights are filled (the evaluation's per-expert row counts).
struct ForwardTaps {
  bool router_only = false;
  std::vector<float> embedding;
  std::vector<std::vector<float>> after_attention;  // per layer
  std::vector<std::vector<float>> after_mlp;        // per layer
  std::vector<std::vector<std::int32_t>> router_experts;  // per layer [T, k]
  std::vector<std::vector<float>> router_weights;         // per layer [T, k]
  std::vector<float> final_norm;
};

class Backend {
public:
  virtual ~Backend() = default;
  [[nodiscard]] virtual std::string_view Name() const = 0;
  // Longest window one Forward call accepts.
  [[nodiscard]] virtual std::size_t MaxWindow() const = 0;
  // logits receives [ids.size(), num_labels] FP32 label logits (before
  // log-softmax). Positions restart at 0 for every call (one window).
  // Throws std::invalid_argument for ids out of range or a window that is too
  // long.
  virtual void Forward(std::span<const std::int32_t> ids,
                       std::vector<float>* logits,
                       ForwardTaps* taps = nullptr) = 0;
  // Several windows in one pass: (*logits)[i] receives what Forward gives
  // for windows[i], bit for bit. The default is one Forward per window; the
  // NPU backend runs attention and RoPE per window and the rows of all
  // windows in the same Gemm Runs.
  virtual void ForwardBatch(std::span<const std::span<const std::int32_t>> windows,
                            std::vector<std::vector<float>>* logits) {
    logits->resize(windows.size());
    for (std::size_t i = 0; i < windows.size(); ++i)
      Forward(windows[i], &(*logits)[i]);
  }
};

struct CpuBackendOptions {
  std::size_t threads = 0;  // 0: min(8, hardware threads)
  std::size_t max_window = 4096;
  // Populate the memory-mapped expert and token embedding tables at load
  // (Gufo's PrefaultMappedRange), so that requests do not pay first-use page
  // faults (slow with network storage).
  bool prefault_experts = true;
};

// Reads the weights it needs from `model`, which must outlive the backend
// (expert and embedding tables stay memory-mapped BF16).
std::unique_ptr<Backend> CreateCpuBackend(const ModelFiles& model,
                                          const CpuBackendOptions& options);

// The NPU backend (npu_backend.cpp): q/k/v, o and the grouped expert
// products on a Gemm (gemm.hpp), everything else on the host with the CPU
// backend's FP32 kernels. `device` false emulates the NPU number format on
// the CPU (no device is opened); true opens the NPU through Gufo's
// installed programs and throws when there is none.
enum class NpuNumberFormat { kFp32, kQ8, kQ8x2, kBfp16 };
// Host kernels of the NPU backend: reference (std::exp, the CPU backend's
// arithmetic) or fast (the attention softmax and the SwiGLU sigmoid with
// kernels::ExpFast; everything else unchanged).
enum class NpuHostKernels { kReference, kFast };
struct NpuBackendOptions {
  std::size_t threads = 0;  // host threads; 0: min(8, hardware threads)
  std::size_t max_window = 4096;
  NpuNumberFormat format = NpuNumberFormat::kBfp16;
  bool device = false;
  unsigned device_index = 0;
  // Stage timers (profile.hpp); null: nothing is timed. Not owned.
  StageProfile* profile = nullptr;
  // Expert layout (npu_plan.hpp, PackGeometry). q8 and q8x2 need {1, 1, 1}.
  npu::PackGeometry pack = npu::kDefaultPackGeometry;
  // Packed calls on the device: outputs through BfpGemm's epilogue (true)
  // or the whole wide y, sliced afterwards (false).
  bool epilogue = true;
  NpuHostKernels host_kernels = NpuHostKernels::kReference;
  // When a pass has at most this many tokens (0: never), every Gemm call is
  // cut into pieces of at most 128 rows, so that BfpGemm stays on its
  // 128-row program (bfpgemm_s).
  std::size_t small_band_max_tokens = 0;
  // As soon as a layer is uploaded, drop this process's pages of its
  // memory-mapped expert tensors (gufo::platform::ReleaseMappedPages; the
  // mapping stays valid), so loading holds at most one layer of them. Not for
  // the fp32 emulation, which reads them in place.
  bool release_tables = true;
};
std::unique_ptr<Backend> CreateNpuBackend(const ModelFiles& model,
                                          const NpuBackendOptions& options);
// "fp32", "q8", "q8x2" or "bfp16"; nullopt otherwise.
std::optional<NpuNumberFormat> ParseNpuNumberFormat(std::string_view name);
// "reference" or "fast"; nullopt otherwise.
std::optional<NpuHostKernels> ParseNpuHostKernels(std::string_view name);
// Whether the kernel exposes an AMD XDNA NPU (gufo::npu::ProbeDevices: sysfs
// only, nothing is opened).
bool NpuDevicePresent();

}  // namespace privacy_filter
