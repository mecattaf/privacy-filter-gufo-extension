// SPDX-License-Identifier: Apache-2.0
// NPU number formats and their CPU emulation; see npu_formats.hpp. The
// expressions that decide rounding are copied from their sources and cited
// by file and line (Gufo v0.41.0 06aea4c2 and gufo-org/lfm3-gufo-extension
// cd7b8514, both MIT); extension.cmake compiles this file with
// -ffp-contract=off, as those files are compiled without FMA (no -march in
// the Gufo build; checked in compile_commands.json, docs/NPU-PLAN.md).
#include "npu_formats.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <gufo/ext/experimental/npu.hpp>
#include <stdexcept>
#include <string>

#if defined(__x86_64__) && defined(__linux__) && \
    (defined(__GNUC__) || defined(__clang__))
#define PF_NPU_MULTIVERSION \
  __attribute__((target_clones("arch=x86-64-v4", "avx2", "default")))
#else
#define PF_NPU_MULTIVERSION
#endif

namespace privacy_filter::npu {
namespace {

float Bf16(std::uint16_t h) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16U);
}

// Q8Gemm constants (q8_gemm.cpp:27-28): 16 shim streams, records of 4096
// codes, at most 4 chunks of 512 codes per K slice.
constexpr int kStreams = 16;
constexpr int kMaxChunks = 4;
constexpr int kGroupCodes = kStreams * kMaxChunks * 512;  // :97

// 2^(e - 266) for the sum e of two bfp16ebs8 exponent bytes: the value of
// mantissa product 1 (each value is m * 2^(e - 127) / 64, host_ops.hpp:119).
const std::array<float, 511>& Pow2Table() {
  static const std::array<float, 511> table = [] {
    std::array<float, 511> t{};
    for (int e = 0; e < 511; ++e)
      t[static_cast<std::size_t>(e)] = std::ldexp(1.0f, e - 266);
    return t;
  }();
  return table;
}

PF_NPU_MULTIVERSION void Q8Rows(const std::int16_t* q, const std::int8_t* codes,
                                const std::int16_t* u, int n, int k,
                                int first_block, int blocks, float rs,
                                const float* top, float* y) {
  for (int j = 0; j < n; ++j) {
    const std::int8_t* row = codes + static_cast<std::size_t>(j) * k;
    const std::int16_t* uj = u + static_cast<std::size_t>(j) * (k / 32);
    std::int64_t acc = 0;
    for (int b = first_block; b < first_block + blocks; ++b) {
      // q8gemm.cc:57-66: an int32 dot of 32 int16 x int8 products, times
      // the int16 block fraction u, into an acc64.
      std::int32_t dot = 0;
      const std::int16_t* qb = q + b * 32;
      const std::int8_t* cb = row + b * 32;
      for (int i = 0; i < 32; ++i)
        dot += static_cast<std::int32_t>(qb[i]) * static_cast<std::int32_t>(cb[i]);
      acc += static_cast<std::int64_t>(dot) * uj[b];
    }
    // q8gemm.cc:77-94: floor(acc / 2^24) and acc mod 2^32 (floor rounding,
    // no saturation); q8_gemm.cpp:354-359 joins them in float.
    const std::int32_t hi = static_cast<std::int32_t>(acc >> 24);
    const std::int32_t lo =
        static_cast<std::int32_t>(static_cast<std::uint32_t>(
            static_cast<std::uint64_t>(acc)));
    y[j] += (float(hi) * 16777216.0f + float(lo & 0xFFFFFF)) * (rs * top[j]);
  }
}

PF_NPU_MULTIVERSION void BfpRow(const std::uint8_t* x, const std::uint8_t* w,
                                int n, int blocks, float* y) {
  const float* pow2 = Pow2Table().data();
  for (int o = 0; o < n; ++o) {
    const std::uint8_t* wb = w + static_cast<std::size_t>(o) * blocks * 9;
    float c = 0.0f;  // bfpgemm.py:127 zero(c)
    for (int b0 = 0; b0 < blocks; b0 += 8) {
      // One call of matmul_vectorized_different_datatypes: C (bf16) into an
      // accfloat, 8 k-steps of 8, stored back as bf16 (bfpgemm.cc:84-140).
      float acc = c;
      const int b1 = std::min(blocks, b0 + 8);
      for (int b = b0; b < b1; ++b) {
        const std::uint8_t* xb = x + b * 9;
        const std::uint8_t* wk = wb + b * 9;
        std::int32_t dot = 0;
        for (int i = 1; i < 9; ++i)
          dot += static_cast<std::int32_t>(static_cast<std::int8_t>(xb[i])) *
                 static_cast<std::int32_t>(static_cast<std::int8_t>(wk[i]));
        acc = acc + static_cast<float>(dot) * pow2[xb[0] + wk[0]];
      }
      c = RoundBf16(acc);
    }
    y[o] = c;
  }
}

}  // namespace

std::optional<Format> ParseFormat(std::string_view name) {
  if (name == "fp32")
    return Format::kFp32;
  if (name == "q8")
    return Format::kQ8;
  if (name == "q8x2")
    return Format::kQ8x2;
  if (name == "bfp16")
    return Format::kBfp16;
  return std::nullopt;
}

std::string_view FormatName(Format format) {
  switch (format) {
    case Format::kFp32:
      return "fp32";
    case Format::kQ8:
      return "q8";
    case Format::kQ8x2:
      return "q8x2";
    case Format::kBfp16:
      return "bfp16";
  }
  return "?";
}

float RoundBf16(float value) {
  // host_ops.cpp:265-271 FloatToBf16 (round to nearest even).
  std::uint32_t u = std::bit_cast<std::uint32_t>(value);
  if ((u & 0x7f800000u) == 0x7f800000u)
    return Bf16(static_cast<std::uint16_t>((u >> 16) | ((u & 0xffff) ? 0x40 : 0)));
  u += 0x7fffu + ((u >> 16) & 1u);
  return Bf16(static_cast<std::uint16_t>(u >> 16));
}

float QuantizeQ8Block(const float* v, std::int8_t* codes) {
  // lfm3 npu/dense.cpp:54-63 (Quantize32).
  float top = 0;
  for (int i = 0; i < 32; ++i)
    top = std::max(top, std::fabs(v[i]));
  const float d = float(static_cast<_Float16>(top / 127.0f));
  for (int i = 0; i < 32; ++i)
    codes[i] = d > 0 ? static_cast<std::int8_t>(
                           std::clamp(std::lround(v[i] / d), -127l, 127l))
                     : 0;
  return d;
}

Q8Weights QuantizeQ8(int n, int inputs, int planes, const std::uint16_t* w,
                     std::size_t row_stride, std::size_t col_stride) {
  if (n <= 0 || inputs <= 0 || (planes != 1 && planes != 2))
    throw std::invalid_argument("QuantizeQ8: bad shape");
  // lfm3 npu/dense.cpp:66-90 (Dense::Upload): K padded to 32 per plane; the
  // second plane holds the codes of the residual v - d * code.
  const int kp = (inputs + 31) / 32 * 32;
  Q8Weights out;
  out.n = n;
  out.inputs = inputs;
  out.planes = planes;
  out.k = kp * planes;
  out.codes.assign(static_cast<std::size_t>(n) * out.k, 0);
  out.scales.assign(static_cast<std::size_t>(n) * (out.k / 32), 0.0f);
  std::vector<float> buf(static_cast<std::size_t>(kp));
  float rest[32];
  for (int r = 0; r < n; ++r) {
    std::fill(buf.begin(), buf.end(), 0.0f);
    for (int i = 0; i < inputs; ++i)
      buf[static_cast<std::size_t>(i)] =
          Bf16(w[static_cast<std::size_t>(r) * row_stride +
                 static_cast<std::size_t>(i) * col_stride]);
    std::int8_t* c = out.codes.data() + static_cast<std::size_t>(r) * out.k;
    float* sc = out.scales.data() + static_cast<std::size_t>(r) * (out.k / 32);
    for (int b = 0; b < kp / 32; ++b) {
      const float d = sc[b] = QuantizeQ8Block(&buf[static_cast<std::size_t>(b) * 32], c + b * 32);
      if (planes == 2) {
        for (int i = 0; i < 32; ++i)
          rest[i] = buf[static_cast<std::size_t>(b) * 32 + i] - d * float(c[b * 32 + i]);
        sc[kp / 32 + b] = QuantizeQ8Block(rest, c + kp + b * 32);
      }
    }
  }
  return out;
}

Q8Device PrepareQ8(const Q8Weights& weights) {
  // q8_gemm.cpp:89-168 (Upload): groups of at most 32768 codes, each split
  // into kp slices of kc chunks of 512 codes; per slice and output the
  // largest block scale, and each block scale as an int16 fraction of it.
  const int n = weights.n, k = weights.k;
  if (k % 32)
    throw std::invalid_argument("PrepareQ8: k must be a multiple of 32");
  if (k > kGroupCodes)
    throw std::invalid_argument(
        "PrepareQ8: this emulation covers one K group (k <= 32768)");
  Q8Device d;
  d.n = n;
  d.k = k;
  d.codes = weights.codes;
  d.u.assign(static_cast<std::size_t>(n) * (k / 32), 0);
  const int chunks = (k + 511) / 512;
  int kp = 1;
  while ((chunks + kp - 1) / kp > kMaxChunks)
    kp *= 2;
  const int kc = (chunks + kp - 1) / kp;
  d.slices = kp;
  d.slice = kc * 512;
  d.top.assign(static_cast<std::size_t>(kp) * n, 0.0f);
  for (int slice = 0; slice < kp; ++slice) {
    const int s0 = slice * kc * 512;
    const int blocks = std::max(0, std::min(kc * 512, k - s0)) / 32;
    for (int j = 0; j < n; ++j) {
      const float* s =
          weights.scales.data() + static_cast<std::size_t>(j) * (k / 32) + s0 / 32;
      float top = 0;
      for (int b = 0; b < blocks; ++b)
        top = std::max(top, s[b]);
      if (!(top > 0))
        top = 1;
      d.top[static_cast<std::size_t>(slice) * n + j] = top / 32767.0f;
      std::int16_t* u = d.u.data() + static_cast<std::size_t>(j) * (k / 32) + s0 / 32;
      for (int b = 0; b < blocks; ++b)
        u[b] = static_cast<std::int16_t>(std::lround(s[b] / top * 32767.0f));
    }
  }
  return d;
}

void Q8Product(const Q8Weights& weights, const Q8Device& device,
               const float* x, std::size_t r0, std::size_t r1, float* y) {
  const int n = weights.n, k = weights.k;
  const int kp = k / weights.planes;
  std::vector<float> row(static_cast<std::size_t>(k));
  std::vector<std::int16_t> q(static_cast<std::size_t>(k));
  for (std::size_t r = r0; r < r1; ++r) {
    // lfm3 npu/dense.cpp:129-145 (Dense::Run): the row repeated per plane,
    // columns padded to 32.
    std::fill(row.begin(), row.end(), 0.0f);
    for (int p = 0; p < weights.planes; ++p)
      std::copy_n(x + r * static_cast<std::size_t>(weights.inputs),
                  weights.inputs, row.data() + static_cast<std::size_t>(p) * kp);
    float* yr = y + r * static_cast<std::size_t>(n);
    std::fill_n(yr, n, 0.0f);  // q8_gemm.cpp:369-372
    for (int slice = 0; slice < device.slices; ++slice) {
      // q8_gemm.cpp:262-284 (Pack): int16 codes of the slice, scale
      // top / 32767, rounded half away from zero.
      const int s0 = slice * device.slice;
      const int kn = std::max(0, std::min(device.slice, k - s0));
      const float* xi = row.data() + s0;
      float top = 0;
      for (int c0 = 0; c0 < kn; ++c0)
        top = std::max(top, std::fabs(xi[c0]));
      const float inv = top > 0 ? 32767.0f / top : 0.0f;
      const float rs = top > 0 ? top / 32767.0f : 1.0f;
      std::int16_t* qi = q.data() + s0;
      for (int c0 = 0; c0 < kn; ++c0) {
        const float t = xi[c0] * inv;
        qi[c0] = std::int16_t(t + (t >= 0 ? 0.5f : -0.5f));
      }
      Q8Rows(q.data(), device.codes.data(), device.u.data(), n, k, s0 / 32,
             kn / 32, rs, device.top.data() + static_cast<std::size_t>(slice) * n,
             yr);
    }
  }
}

BfpWeights EncodeBfp(int n, int k, const std::uint16_t* w,
                     std::size_t row_stride, std::size_t col_stride) {
  if (n <= 0 || k <= 0)
    throw std::invalid_argument("EncodeBfp: bad shape");
  BfpWeights out;
  out.n = n;
  out.k = k;
  out.blocks = (k + 7) / 8;
  out.data.assign(static_cast<std::size_t>(n) * out.blocks * 9, 0);
  std::vector<float> row(static_cast<std::size_t>(out.blocks) * 8, 0.0f);
  for (int o = 0; o < n; ++o) {
    for (int i = 0; i < k; ++i)
      row[static_cast<std::size_t>(i)] =
          Bf16(w[static_cast<std::size_t>(o) * row_stride +
                 static_cast<std::size_t>(i) * col_stride]);
    gufo::npu::host::EncodeBfp16Blocks(
        row.data(), static_cast<std::size_t>(out.blocks),
        out.data.data() + static_cast<std::size_t>(o) * out.blocks * 9, 9, 8);
  }
  return out;
}

void BfpProduct(const BfpWeights& weights, const float* x, std::size_t r0,
                std::size_t r1, float* y) {
  const int blocks = weights.blocks;
  std::vector<float> row(static_cast<std::size_t>(blocks) * 8, 0.0f);
  std::vector<std::uint8_t> encoded(static_cast<std::size_t>(blocks) * 9);
  for (std::size_t r = r0; r < r1; ++r) {
    std::copy_n(x + r * static_cast<std::size_t>(weights.k), weights.k,
                row.data());
    gufo::npu::host::EncodeBfp16Blocks(row.data(),
                                       static_cast<std::size_t>(blocks),
                                       encoded.data(), 9, 8);
    BfpRow(encoded.data(), weights.data.data(), weights.n, blocks,
           y + r * static_cast<std::size_t>(weights.n));
  }
}

void BuildPackBf16(int n, int k, int k_slots, int o_slots,
                   std::span<const Bf16Matrix> members,
                   std::vector<std::uint16_t>* out) {
  if (n <= 0 || k <= 0 || k_slots <= 0 || o_slots <= 0 ||
      members.size() > static_cast<std::size_t>(k_slots) * static_cast<std::size_t>(o_slots))
    throw std::invalid_argument("BuildPackBf16: bad pack shape");
  const std::size_t un = static_cast<std::size_t>(n), uk = static_cast<std::size_t>(k);
  const std::size_t kw = uk * static_cast<std::size_t>(k_slots);
  const std::size_t slots = static_cast<std::size_t>(k_slots) * static_cast<std::size_t>(o_slots);
  out->resize(un * static_cast<std::size_t>(o_slots) * kw);
  std::uint16_t* dst = out->data();
  // Work items: one block of 64 outputs of one member slot.
  constexpr std::size_t kBlock = 64;
  const std::size_t blocks = (un + kBlock - 1) / kBlock;
  gufo::npu::host::ParallelFor(slots * blocks, 1, [&](std::size_t lo, std::size_t hi) {
    for (std::size_t t = lo; t < hi; ++t) {
      const std::size_t m = t / blocks;
      const std::size_t o0 = (t % blocks) * kBlock, o1 = std::min(un, o0 + kBlock);
      const std::size_t o_slot = m / static_cast<std::size_t>(k_slots);
      const std::size_t k_slot = m % static_cast<std::size_t>(k_slots);
      std::uint16_t* block = dst + (o_slot * un) * kw + k_slot * uk;
      const Bf16Matrix* v = m < members.size() ? &members[m] : nullptr;
      if (!v || !v->w) {
        for (std::size_t o = o0; o < o1; ++o)
          std::fill_n(block + o * kw, uk, std::uint16_t{0});
        continue;
      }
      if (v->col_stride == 1) {
        for (std::size_t o = o0; o < o1; ++o)
          std::copy_n(v->w + o * v->row_stride, uk, block + o * kw);
        continue;
      }
      // A transposed view (the experts' [in][out] tensors): 64 x 64 tiles.
      for (std::size_t i0 = 0; i0 < uk; i0 += kBlock) {
        const std::size_t i1 = std::min(uk, i0 + kBlock);
        for (std::size_t o = o0; o < o1; ++o) {
          std::uint16_t* row = block + o * kw;
          const std::uint16_t* src = v->w + o * v->row_stride;
          for (std::size_t i = i0; i < i1; ++i)
            row[i] = src[i * v->col_stride];
        }
      }
    }
  });
}

}  // namespace privacy_filter::npu
