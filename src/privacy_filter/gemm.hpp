// SPDX-License-Identifier: Apache-2.0
// The matrix products of the NPU backend behind one interface, so that the
// host path (npu_backend.cpp) is the same whether the products run on the
// XDNA NPU (gemm_device.cpp, Gufo's BfpGemm / Q8Gemm programs) or are
// emulated on the CPU in the same number format (gemm_emulated.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "npu_formats.hpp"
#include "npu_plan.hpp"

namespace privacy_filter {

class ThreadPool;

// One product: y [rows][n] = x [rows][k] W^T for matrix `id` (no bias).
// For a pack (Gemm::UploadPack) `member` names each row's member, one byte
// per row, and x and y stay narrow: x [rows][member k], y [rows][member n];
// row r is multiplied by member member[r] alone (on the device: placed in
// the member's K slot of a zero row, read from its output slot). Null for
// plain matrices.
struct GemmCall {
  int id = 0;
  const float* x = nullptr;
  std::size_t rows = 0;
  float* y = nullptr;
  const std::uint8_t* member = nullptr;
};

// A BF16 weight matrix view: element (o, i), o < n outputs, i < k inputs,
// at w[o * row_stride + i * col_stride]. The view must stay valid until
// Upload returns, and for the fp32 emulation as long as the Gemm lives.
struct MatrixView {
  int n = 0;
  int k = 0;
  const std::uint16_t* w = nullptr;
  std::size_t row_stride = 0;
  std::size_t col_stride = 1;
};

// k_slots x o_slots matrices of one n x k shape as one matrix
// (npu_plan.hpp, PackGeometry): member m = o_slot * k_slots + k_slot at
// inputs [k_slot * k, +k) and outputs [o_slot * n, +n). Fewer members than
// slots: the rest are zero. Every member view is n x k.
struct PackView {
  int k_slots = 1;
  int o_slots = 1;
  std::span<const MatrixView> members;
};

struct GemmCounters {
  std::uint64_t runs = 0;
  std::uint64_t calls = 0;
  std::uint64_t rows = 0;
  // With SetTiming(true): host time spent staging packed rows into wide
  // rows (pack_rows) and slicing wide outputs back (unpack), inside Run.
  std::uint64_t pack_rows_ns = 0;
  std::uint64_t unpack_ns = 0;
};

class Gemm {
public:
  virtual ~Gemm() = default;
  [[nodiscard]] virtual std::string_view Name() const = 0;
  [[nodiscard]] virtual npu::Format format() const = 0;
  // Makes the matrices resident and returns their ids, in order. `arena`
  // names the group of matrices that share one weight arena (the layer); the
  // device Gemm puts each group into the program instance the arena plan
  // assigns it.
  virtual std::vector<int> Upload(std::span<const MatrixView> views,
                                  int arena) = 0;
  // As Upload, one id per pack; calls on a pack carry GemmCall::member.
  // Q8 formats take only 1 x 1 packs (std::invalid_argument otherwise).
  virtual std::vector<int> UploadPack(std::span<const PackView> packs,
                                      int arena) = 0;
  // Independent products, in one Run of the program (the device Gemm passes
  // the whole span to BfpGemm::Run / Q8Gemm::Run).
  virtual void Run(std::span<const GemmCall> calls) = 0;
  [[nodiscard]] virtual GemmCounters counters() const = 0;
  // Whether Run times its own host stages (GemmCounters pack_rows_ns and
  // unpack_ns); off: no clock is read.
  virtual void SetTiming(bool on) { static_cast<void>(on); }
};

// CPU emulation of `format` (fp32: the CPU backend's own FP32 kernels, so a
// backend over it reproduces the CPU backend bit for bit). A pack keeps its
// members as separate matrices and every row of a packed call is multiplied
// by its own member, so results and cost do not depend on the geometry (the
// kernel arithmetic makes the packed product equal the member's product bit
// for bit; privacy_filter.npu_unit checks it on the wide matrix).
std::unique_ptr<Gemm> CreateEmulatedGemm(npu::Format format, ThreadPool& pool);

struct DeviceGemmOptions {
  unsigned device_index = 0;
  // Arena bytes per program instance and the arena group (layer) each
  // instance holds, from npu::PlanArena (rounded up to whole pages).
  npu::ArenaPlan arena;
  // Packed calls: read each row's own output slot through
  // BfpGemm::Call::epilogue (true), or let BfpGemm write the whole wide row
  // and slice it afterwards (false; the A/B check).
  bool epilogue = true;
};
// Opens the NPU (gufo::npu::Device::Open) and the program the format needs.
// Throws gufo::npu::Error (a std::runtime_error) without a usable device or
// without Gufo's installed NPU programs.
std::unique_ptr<Gemm> CreateDeviceGemm(npu::Format format,
                                       const DeviceGemmOptions& options);

}  // namespace privacy_filter
