// SPDX-License-Identifier: Apache-2.0
// CPU emulation of the NPU programs' matrix products (npu_formats.hpp), and
// an fp32 variant that runs the CPU backend's own kernels. Each output row
// is computed by exactly one task, so results do not depend on the thread
// count.
#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <string>

#include "cpu_kernels.hpp"
#include "gemm.hpp"
#include "thread_pool.hpp"

namespace privacy_filter {
namespace {

class EmulatedGemm final : public Gemm {
public:
  EmulatedGemm(npu::Format format, ThreadPool& pool)
      : format_(format), pool_(pool),
        name_("emulated-" + std::string(npu::FormatName(format))) {}

  std::string_view Name() const override { return name_; }
  npu::Format format() const override { return format_; }

  std::vector<int> Upload(std::span<const MatrixView> views, int) override {
    std::vector<Matrix> made(views.size());
    pool_.For(views.size(), 1, [&](std::size_t a, std::size_t b) {
      for (std::size_t i = a; i < b; ++i)
        made[i] = Make(views[i]);
    });
    std::vector<int> ids;
    const std::lock_guard lock(mutex_);
    for (auto& m : made) {
      ids.push_back(static_cast<int>(matrices_.size()));
      matrices_.push_back(std::move(m));
    }
    return ids;
  }

  void Run(std::span<const GemmCall> calls) override {
    struct Item {
      const GemmCall* call;
      std::size_t r0, r1;
    };
    std::vector<Item> items;
    for (const auto& c : calls) {
      if (c.id < 0 || static_cast<std::size_t>(c.id) >= matrices_.size())
        throw std::invalid_argument("unknown matrix id");
      for (std::size_t r0 = 0; r0 < c.rows; r0 += kRowsPerTask)
        items.push_back({&c, r0, std::min(c.rows, r0 + kRowsPerTask)});
    }
    pool_.For(items.size(), 1, [&](std::size_t a, std::size_t b) {
      for (std::size_t i = a; i < b; ++i)
        Product(matrices_[static_cast<std::size_t>(items[i].call->id)],
                *items[i].call, items[i].r0, items[i].r1);
    });
    ++counters_.runs;
    counters_.calls += calls.size();
    for (const auto& c : calls)
      counters_.rows += c.rows;
  }

  GemmCounters counters() const override { return counters_; }

private:
  static constexpr std::size_t kRowsPerTask = 16;

  struct Matrix {
    int n = 0, k = 0;
    // fp32: W^T as row-major [k][n] BF16, in place when the view already is
    // (the experts' [in][out] tensors), else a transposed copy.
    const std::uint16_t* in_major = nullptr;
    std::vector<std::uint16_t> copy;
    npu::Q8Weights q8;  // shape only after PrepareQ8 (codes moved there)
    npu::Q8Device q8_device;
    npu::BfpWeights bfp;
  };

  Matrix Make(const MatrixView& v) const {
    if (v.n <= 0 || v.k <= 0 || !v.w)
      throw std::invalid_argument("empty matrix view");
    Matrix m;
    m.n = v.n;
    m.k = v.k;
    switch (format_) {
      case npu::Format::kFp32:
        if (v.row_stride == 1 && v.col_stride == static_cast<std::size_t>(v.n)) {
          m.in_major = v.w;
        } else {
          m.copy.resize(static_cast<std::size_t>(v.n) * static_cast<std::size_t>(v.k));
          for (int i = 0; i < v.k; ++i)
            for (int o = 0; o < v.n; ++o)
              m.copy[static_cast<std::size_t>(i) * v.n + o] =
                  v.w[static_cast<std::size_t>(o) * v.row_stride +
                      static_cast<std::size_t>(i) * v.col_stride];
          m.in_major = m.copy.data();
        }
        break;
      case npu::Format::kQ8:
      case npu::Format::kQ8x2:
        m.q8 = npu::QuantizeQ8(v.n, v.k, format_ == npu::Format::kQ8x2 ? 2 : 1,
                               v.w, v.row_stride, v.col_stride);
        m.q8_device = npu::PrepareQ8(m.q8);
        std::vector<std::int8_t>().swap(m.q8.codes);
        std::vector<float>().swap(m.q8.scales);
        break;
      case npu::Format::kBfp16:
        m.bfp = npu::EncodeBfp(v.n, v.k, v.w, v.row_stride, v.col_stride);
        break;
    }
    return m;
  }

  void Product(const Matrix& m, const GemmCall& c, std::size_t r0,
               std::size_t r1) const {
    switch (format_) {
      case npu::Format::kFp32:
        kernels::Gemm(c.x + r0 * static_cast<std::size_t>(m.k), r1 - r0,
                      static_cast<std::size_t>(m.k), m.in_major,
                      static_cast<std::size_t>(m.n), nullptr,
                      c.y + r0 * static_cast<std::size_t>(m.n));
        break;
      case npu::Format::kQ8:
      case npu::Format::kQ8x2:
        npu::Q8Product(m.q8, m.q8_device, c.x, r0, r1, c.y);
        break;
      case npu::Format::kBfp16:
        npu::BfpProduct(m.bfp, c.x, r0, r1, c.y);
        break;
    }
  }

  npu::Format format_;
  ThreadPool& pool_;
  std::string name_;
  std::mutex mutex_;
  std::vector<Matrix> matrices_;
  GemmCounters counters_;
};

}  // namespace

std::unique_ptr<Gemm> CreateEmulatedGemm(npu::Format format, ThreadPool& pool) {
  return std::make_unique<EmulatedGemm>(format, pool);
}

}  // namespace privacy_filter
