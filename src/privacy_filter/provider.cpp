// SPDX-License-Identifier: Apache-2.0
// Decision provider registration (`gufo decide`, `gufo serve decision`,
// POST /v1/systemone). Registration shape follows
// ConjunctionCreature/pplx-decider-gufo-extension src/provider.cpp at
// ec304ff6 (0.1.1; unchanged in 0.1.2), MIT, Copyright (c) 2026 Conjunction
// Creature; its notice is in NOTICE.
#include <algorithm>
#include <gufo/ext/decision.hpp>
#include <gufo/ext/generated/privacy_filter_constants.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/registry.hpp>
#include <memory>
#include <stdexcept>
#include <string>

#include "backend.hpp"
#include "decoding.hpp"
#include "model_files.hpp"
#include "redactor.hpp"
#include "tokenizer.hpp"

namespace privacy_filter {
namespace {

constexpr std::size_t kDefaultWindow = 4096;
// The provider serves the NPU backend in bfp16 (Gufo's BfpGemm), the format
// measured on a Strix Halo NPU against the CPU emulation and the FP32
// reference (docs/QUALITY.md section 8). The Q8 formats stay in the library
// for the tools and tests but are not served: Gufo 0.41.0's Q8Gemm keeps one
// NPU instruction buffer per distinct call list, and on the device the
// frozen evaluation ran out of NPU buffer space (DRM_IOCTL_AMDXDNA_CREATE_BO,
// ENOSPC) after 6 to 31 requests (docs/STATUS.md, "NPU on the device").
constexpr NpuNumberFormat kServedNpuFormat = NpuNumberFormat::kBfp16;

class Runner final : public gufo::ext::DecisionRunner {
public:
  Runner(const gufo::ext::DecisionRunnerOptions& options)
      : files_(options.model_root),
        tokenizer_(files_.directory()),
        labels_(BuildLabelSpace(files_.config().labels)) {
    using gufo::ext::FindOption;
    const auto& parsed = options.provider_options;
    std::size_t window = kDefaultWindow;
    if (const auto* value =
            FindOption<std::int64_t>(parsed, "--privacy-filter-window")) {
      if (*value <= 0 || *value > (1 << 20))
        throw std::invalid_argument(
            "--privacy-filter-window must be 1..1048576");
      window = static_cast<std::size_t>(*value);
    }
    // The shipped provider serves on the NPU only. The CPU backend stays in
    // the library as the reference the tests and tools compare against.
    std::size_t host_threads = 0;
    if (const auto* value =
            FindOption<std::int64_t>(parsed, "--privacy-filter-threads")) {
      if (*value <= 0 || *value > 256)
        throw std::invalid_argument("--privacy-filter-threads must be 1..256");
      host_threads = static_cast<std::size_t>(*value);
    }
    if (tokenizer_.vocab_size() > files_.config().vocab)
      throw std::invalid_argument(
          "privacy-filter tokenizer is larger than the embedding table");
    NpuBackendOptions npu;
    if (host_threads != 0) npu.threads = host_threads;
    npu.max_window = window;
    npu.format = kServedNpuFormat;
    npu.device = true;
    // The NPU path exists only where the kernel driver exposes an XDNA
    // node (sysfs only: nothing is opened to find out).
    if (!NpuDevicePresent())
      throw std::invalid_argument(
          "privacy-filter serves on the AMD XDNA NPU only: no AMD XDNA NPU on "
          "this machine (no amdxdna node under /sys/class/accel)");
    backend_ = CreateNpuBackend(files_, npu);
    redactor_ = std::make_unique<Redactor>(
        labels_,
        ReadViterbiCalibration(files_.directory() / "viterbi_calibration.json"),
        tokenizer_, *backend_, window, options.maximum_context_tokens);
  }

  gufo::json::Value Decide(const gufo::json::Value& request) override {
    return redactor_->Decide(request);
  }
  std::string ModelId() const override { return "privacy-filter"; }

private:
  ModelFiles files_;
  Tokenizer tokenizer_;
  LabelSpace labels_;
  std::unique_ptr<Backend> backend_;
  std::unique_ptr<Redactor> redactor_;
};

bool Probe(std::string_view model_root) { return ProbeModel(model_root); }

bool Resolve(std::string_view model_root, std::string* error) {
  return ResolveModel(model_root, error);
}

std::unique_ptr<gufo::ext::DecisionRunner> Create(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error) {
  try {
    return std::make_unique<Runner>(options);
  } catch (const std::exception& e) {
    if (error)
      *error = std::string("privacy-filter: ") + e.what();
    return nullptr;
  }
}

}  // namespace
}  // namespace privacy_filter

void privacy_filter_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_privacy_filter::
                           kProvider_privacy_filter);
  registry.AddDecisionProvider({
      .id = "privacy-filter",
      .probe = &privacy_filter::Probe,
      .resolve = &privacy_filter::Resolve,
      .create = &privacy_filter::Create,
  });
}

void privacy_filter_register(gufo::ext::Registry& registry) {
  (void)registry;
}
