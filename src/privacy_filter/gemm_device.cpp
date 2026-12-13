// SPDX-License-Identifier: Apache-2.0
// The NPU backend's matrix products on the AMD XDNA NPU through Gufo's
// installed programs (<gufo/ext/experimental/npu.hpp>): BfpGemm for bfp16
// weights, Q8Gemm for one or two Q8_0 planes. The device handling (one
// process-wide device, programs found with FindDesign, BF16 matrices
// uploaded as their programs expect, two-plane Q8 with x repeated) follows
// gufo-org/lfm3-gufo-extension npu/dense.cpp at cd7b8514 (MIT).
//
// Run on a Strix Halo XDNA NPU (docs/STATUS.md, "NPU on the device").
#include <algorithm>
#include <gufo/ext/experimental/npu.hpp>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "gemm.hpp"

namespace privacy_filter {
namespace {

namespace gnpu = gufo::npu;

class DeviceGemm final : public Gemm {
public:
  DeviceGemm(npu::Format format, const DeviceGemmOptions& options)
      : format_(format), device_(gnpu::Device::Open(options.device_index)) {
    const auto& arena = options.arena;
    if (arena.arena_bytes.empty() || arena.arena_layers.size() != arena.arena_bytes.size())
      throw std::invalid_argument("privacy-filter NPU: empty arena plan");
    switch (format) {
      case npu::Format::kBfp16: {
        // One BfpGemm per arena: the experts of all layers exceed one
        // BfpGemm arena (2 GiB) in its padded layout (docs/NPU-PLAN.md).
        const auto dir = gnpu::FindDesign("bfpgemm");
        int layer = 0;
        for (std::size_t a = 0; a < arena.arena_bytes.size(); ++a) {
          bfp_.push_back(gnpu::BfpGemm::Open(device_, dir, arena.arena_bytes[a]));
          for (int l = 0; l < arena.arena_layers[a]; ++l)
            instance_of_layer_[layer++] = a;
        }
        break;
      }
      case npu::Format::kQ8:
      case npu::Format::kQ8x2:
        if (arena.arena_bytes.size() != 1)
          throw std::invalid_argument("privacy-filter NPU: Q8 weights need one arena");
        q8_ = gnpu::Q8Gemm::Open(device_, gnpu::FindDesign("q8gemm"),
                                 arena.arena_bytes[0]);
        break;
      case npu::Format::kFp32:
        throw std::invalid_argument("privacy-filter NPU: fp32 has no NPU program");
    }
  }

  std::string_view Name() const override { return "npu"; }
  npu::Format format() const override { return format_; }

  std::vector<int> Upload(std::span<const MatrixView> views, int arena) override {
    std::vector<int> ids;
    std::vector<std::uint16_t> rows;
    for (const auto& v : views) {
      Matrix m;
      m.n = v.n;
      m.k = v.k;
      if (format_ == npu::Format::kBfp16) {
        const auto found = instance_of_layer_.find(arena);
        if (found == instance_of_layer_.end())
          throw std::invalid_argument("privacy-filter NPU: arena group without an instance");
        m.instance = found->second;
        // UploadBf16 takes row-major [n][k] bf16 (bfp_gemm.hpp:70).
        const std::uint16_t* data = v.w;
        if (v.row_stride != static_cast<std::size_t>(v.k) || v.col_stride != 1) {
          rows.resize(static_cast<std::size_t>(v.n) * static_cast<std::size_t>(v.k));
          gnpu::host::ParallelFor(static_cast<std::size_t>(v.n), 16,
                                  [&](std::size_t lo, std::size_t hi) {
            for (std::size_t o = lo; o < hi; ++o)
              for (std::size_t i = 0; i < static_cast<std::size_t>(v.k); ++i)
                rows[o * static_cast<std::size_t>(v.k) + i] =
                    v.w[o * v.row_stride + i * v.col_stride];
          });
          data = rows.data();
        }
        m.id = bfp_[m.instance].UploadBf16(
            v.n, v.k,
            std::span<const std::uint16_t>(
                data, static_cast<std::size_t>(v.n) * static_cast<std::size_t>(v.k)));
        if (arena_words_.size() < bfp_.size())
          arena_words_.resize(bfp_.size(), 0);
        // Where BfpGemm placed it: matrices go back to back
        // (bfp_gemm.cpp Impl::Upload), each BfpArenaBytes long.
        m.arena_offset = arena_words_[m.instance];
        arena_words_[m.instance] += npu::BfpArenaBytes(v.n, v.k) / 4;
      } else {
        m.planes = format_ == npu::Format::kQ8x2 ? 2 : 1;
        const npu::Q8Weights w =
            npu::QuantizeQ8(v.n, v.k, m.planes, v.w, v.row_stride, v.col_stride);
        m.codes = w.k;
        m.id = q8_.Upload(v.n, w.k, w.codes, w.scales);
      }
      ids.push_back(static_cast<int>(matrices_.size()));
      matrices_.push_back(m);
    }
    return ids;
  }

  void Run(std::span<const GemmCall> calls) override {
    if (format_ == npu::Format::kBfp16)
      RunBfp(calls);
    else
      RunQ8(calls);
    ++counters_.runs;
    counters_.calls += calls.size();
    for (const auto& c : calls)
      counters_.rows += c.rows;
  }

  GemmCounters counters() const override { return counters_; }

private:
  struct Matrix {
    int id = -1;
    int n = 0, k = 0;
    std::size_t instance = 0;
    std::uint64_t arena_offset = 0;  // bfp16: words into its instance's arena
    int planes = 1;
    int codes = 0;  // Q8: k as uploaded (planes x padded inputs)
  };

  const Matrix& Find(int id) const {
    if (id < 0 || static_cast<std::size_t>(id) >= matrices_.size())
      throw std::invalid_argument("unknown matrix id");
    return matrices_[static_cast<std::size_t>(id)];
  }

  // One BfpGemm::Run per program instance. Each call writes only its own y,
  // so the order is free: npu::BfpBatchSafeOrder keeps BfpGemm from
  // batching matrices further apart than its dispatch generator accepts
  // (npu_plan.hpp, kBfpMaxBatchStrideWords).
  void RunBfp(std::span<const GemmCall> calls) {
    std::vector<std::vector<gnpu::BfpGemm::Call>> per(bfp_.size());
    std::vector<std::vector<std::uint64_t>> offsets(bfp_.size());
    for (const auto& c : calls) {
      const Matrix& m = Find(c.id);
      per[m.instance].push_back(
          gnpu::BfpGemm::Call{m.id, c.x, static_cast<int>(c.rows), c.y});
      offsets[m.instance].push_back(m.arena_offset);
    }
    std::vector<gnpu::BfpGemm::Call> ordered;
    for (std::size_t i = 0; i < per.size(); ++i) {
      if (per[i].empty())
        continue;
      ordered.clear();
      for (const std::size_t j : npu::BfpBatchSafeOrder(offsets[i]))
        ordered.push_back(per[i][j]);
      bfp_[i].Run(ordered);
    }
  }

  // lfm3 npu/dense.cpp Dense::Run: x padded to 32 columns and repeated per
  // plane when the matrix was uploaded in two planes.
  void RunQ8(std::span<const GemmCall> calls) {
    std::vector<std::vector<float>> staged(calls.size());
    std::vector<gnpu::Q8Gemm::Call> q;
    for (std::size_t i = 0; i < calls.size(); ++i) {
      const GemmCall& c = calls[i];
      const Matrix& m = Find(c.id);
      const float* x = c.x;
      if (m.codes != m.k) {
        const std::size_t kp = static_cast<std::size_t>(m.codes / m.planes);
        staged[i].assign(c.rows * static_cast<std::size_t>(m.codes), 0.0f);
        for (std::size_t r = 0; r < c.rows; ++r)
          for (int p = 0; p < m.planes; ++p)
            std::copy_n(c.x + r * static_cast<std::size_t>(m.k), m.k,
                        staged[i].data() + r * static_cast<std::size_t>(m.codes) +
                            static_cast<std::size_t>(p) * kp);
        x = staged[i].data();
      }
      q.push_back(gnpu::Q8Gemm::Call{m.id, x, static_cast<int>(c.rows), c.y});
    }
    q8_.Run(q);
  }

  npu::Format format_;
  gnpu::Device device_;
  std::vector<gnpu::BfpGemm> bfp_;
  gnpu::Q8Gemm q8_;
  std::map<int, std::size_t> instance_of_layer_;
  std::vector<std::uint64_t> arena_words_;  // bfp16: words uploaded per instance
  std::vector<Matrix> matrices_;
  GemmCounters counters_;
};

}  // namespace

std::unique_ptr<Gemm> CreateDeviceGemm(npu::Format format,
                                       const DeviceGemmOptions& options) {
  return std::make_unique<DeviceGemm>(format, options);
}

}  // namespace privacy_filter
