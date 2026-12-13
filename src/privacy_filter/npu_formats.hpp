// SPDX-License-Identifier: Apache-2.0
// The number formats of Gufo's NPU matrix programs, packed exactly as the
// host code packs them, and a CPU emulation of the products the programs
// compute. Host-only: nothing here opens a device.
//
// Formats (docs/NPU-PLAN.md, docs/QUALITY.md section 6):
//   q8     one Q8_0 plane: 32-value blocks, int8 codes and an f16-rounded
//          scale, quantized from the BF16 weights at load (the quantizer of
//          gufo-org/lfm3-gufo-extension npu/dense.cpp, Quantize32, MIT).
//   q8x2   two Q8_0 planes, codes then the residual's codes along K, with x
//          repeated (lfm3 npu/dense.cpp Dense::Upload/Run, MIT).
//   bfp16  bfp16ebs8: 8 values share an exponent byte, int8 mantissas
//          (Gufo src/platform/npu/host_ops.cpp EncodeBfp16Block, MIT).
//
// The product arithmetic follows the host side of Gufo v0.41.0
// (src/platform/npu/q8_gemm.cpp, bfp_gemm.cpp) and the core kernels
// (src/platform/npu/kernels/q8gemm/q8gemm.cc, bfpgemm/bfpgemm.cc), read, not
// run. What the emulation assumes about the device is listed in
// docs/NPU-PLAN.md section 4.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace privacy_filter::npu {

enum class Format { kFp32, kQ8, kQ8x2, kBfp16 };

std::optional<Format> ParseFormat(std::string_view name);
std::string_view FormatName(Format format);

// ---------------------------------------------------------------- Q8_0

// lfm3 npu/dense.cpp Quantize32: the codes of 32 values; returns the scale
// d = f16(max |v| / 127), codes = clamp(lround(v / d), -127, 127).
float QuantizeQ8Block(const float* values, std::int8_t* codes);

// A matrix of n outputs x k inputs as Q8Gemm::Upload receives it: codes
// [n][k] and block scales [n][k / 32]. `planes` 2 stores the residual's
// codes after the codes (k = 2 * padded inputs) and expects x repeated.
struct Q8Weights {
  int n = 0;
  int inputs = 0;  // logical k of the product (before padding and planes)
  int planes = 1;
  int k = 0;       // planes * inputs padded to a multiple of 32
  std::vector<std::int8_t> codes;
  std::vector<float> scales;
};

// Element (o, i) of the BF16 matrix at w[o * row_stride + i * col_stride].
Q8Weights QuantizeQ8(int n, int inputs, int planes, const std::uint16_t* w,
                     std::size_t row_stride, std::size_t col_stride);

// What Q8Gemm::Upload derives from codes and scales for one matrix
// (q8_gemm.cpp:89-168): per K slice of the matrix and per output, the
// largest block scale over 32767 (`top`) and every block scale as an int16
// fraction of it (`u`).
struct Q8Device {
  int n = 0;
  int k = 0;
  int slice = 0;    // codes per K slice (kc * 512, the last one shorter)
  int slices = 0;   // kp
  std::vector<std::int8_t> codes;  // [n][k]
  std::vector<std::int16_t> u;     // [n][k / 32]
  std::vector<float> top;          // [slices][n]
};
Q8Device PrepareQ8(const Q8Weights& weights);

// y [rows][n] = x [rows][weights.inputs] W^T as Q8Gemm computes it: x
// repeated per plane, quantized per row and K slice to int16 (q8_gemm.cpp
// Pack, :262-305), integer block dots scaled by u into a 64-bit
// accumulator (q8gemm.cc gemm_mac, :46-72), joined and scaled on the host
// (q8_gemm.cpp Unpack, :310-364). Rows [r0, r1) only.
void Q8Product(const Q8Weights& weights, const Q8Device& device,
               const float* x, std::size_t r0, std::size_t r1, float* y);

// ---------------------------------------------------------------- bfp16

// A matrix of n outputs x k inputs encoded as BfpGemm::UploadBf16 encodes it:
// per output, blocks of 8 consecutive inputs (zero padded), 9 bytes each
// (bfp_gemm.cpp EncodeTile, :219-256, with host::EncodeBfp16Blocks).
struct BfpWeights {
  int n = 0;
  int k = 0;
  int blocks = 0;  // ceil(k / 8)
  std::vector<std::uint8_t> data;  // [n][blocks][9]
};
BfpWeights EncodeBfp(int n, int k, const std::uint16_t* w,
                     std::size_t row_stride, std::size_t col_stride);

// y [rows][n] = x W^T as bfpgemm computes it: x encoded per row in blocks of
// 8 (bfp_gemm.cpp Pack, :531-608); per output, C starts at zero (the design's
// zero kernel, bfpgemm.py:127), and for every 64-input block C (bf16) goes
// into an fp32 accumulator, the eight 8-input block products add in k order,
// and the sum is stored back as bf16 with round-to-nearest-even
// (bfpgemm.cc:59, 84-140); y is that bf16 value. Rows [r0, r1) only.
void BfpProduct(const BfpWeights& weights, const float* x, std::size_t r0,
                std::size_t r1, float* y);

// Round to nearest even, as host::FloatToBf16 and the core's conv_even.
float RoundBf16(float value);

// ---------------------------------------------------------------- packs

// One member of a pack (npu_plan.hpp, PackGeometry): BF16 element (o, i) of
// its n x k matrix at w[o * row_stride + i * col_stride]; a null w is a
// missing member (zero).
struct Bf16Matrix {
  const std::uint16_t* w = nullptr;
  std::size_t row_stride = 0;
  std::size_t col_stride = 1;
};

// The pack as BfpGemm::UploadBf16 takes it, row-major
// [o_slots * n][k_slots * k] BF16 in *out (resized, reused): member m
// (m = o_slot * k_slots + k_slot, at most k_slots * o_slots members) at
// outputs [o_slot * n, +n) and inputs [k_slot * k, +k). The members tile the
// pack; missing members are zero. Bit patterns are copied, nothing is
// rounded. Runs on Gufo's host thread pool.
void BuildPackBf16(int n, int k, int k_slots, int o_slots,
                   std::span<const Bf16Matrix> members,
                   std::vector<std::uint16_t>* out);

}  // namespace privacy_filter::npu
