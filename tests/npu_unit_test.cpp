// SPDX-License-Identifier: Apache-2.0
// The NPU backend's host-only parts, without the model: the number-format
// emulation (npu_formats.hpp) against double-precision references and the
// Gufo host encoder, and the plan arithmetic (npu_plan.hpp) on the committed
// safetensors header of openai/privacy-filter @7ffa9a04
// (tests/fixtures/model-header.json, the 15,536 header bytes of
// model.safetensors, sha256 03a00788...). Prints the plan as JSON; the
// numbers in docs/NPU-PLAN.md are this output. With GUFO_PRIVACY_FILTER_MODEL
// set it also checks that the model's header equals the fixture.
//
// Packed expert matrices (npu_plan.hpp, PackGeometry): the bfp16 kernel
// emulation run on the WIDE packed matrix (5,120 x 1,920, built as the
// device Gemm builds it) with zero-padded rows equals each member's own
// product bit for bit, for every member position of a 12-member gate/up
// pack and a 24-member down pack; and the arena, pack and tile figures of
// the geometries of docs/NPU-PLAN.md.
//
// argv[1]: the tests/fixtures directory.
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/experimental/npu.hpp>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "privacy_filter/npu_formats.hpp"
#include "privacy_filter/npu_plan.hpp"
#include "test_support.hpp"

namespace npu = privacy_filter::npu;
using gufo::json::Value;
using privacy_filter::testing::Check;

namespace {

std::uint16_t ToBf16(float v) {
  // Round to nearest even, as the model's BF16 weights were stored.
  std::uint32_t u = std::bit_cast<std::uint32_t>(v);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>(u >> 16);
}
float FromBf16(std::uint16_t h) {
  return std::bit_cast<float>(static_cast<std::uint32_t>(h) << 16);
}

struct Problem {
  int n, k;
  std::size_t rows;
  std::vector<std::uint16_t> w;  // [k][n] (the experts' [in][out] layout)
  std::vector<float> x;          // [rows][k]
  std::vector<double> ref;       // [rows][n], from the BF16 weights in double
};

Problem MakeProblem(int n, int k, std::size_t rows, unsigned seed) {
  Problem p{n, k, rows, {}, {}, {}};
  std::mt19937 rng(seed);
  std::normal_distribution<float> wd(0.0f, 0.02f), xd(0.0f, 1.0f);
  p.w.resize(static_cast<std::size_t>(n) * k);
  for (auto& v : p.w)
    v = ToBf16(wd(rng));
  p.x.resize(rows * static_cast<std::size_t>(k));
  for (auto& v : p.x)
    v = xd(rng);
  // A few large activations, as RMSNorm outputs have.
  for (std::size_t r = 0; r < rows; ++r)
    p.x[r * k + (r * 37) % k] *= 20.0f;
  p.ref.assign(rows * static_cast<std::size_t>(n), 0.0);
  for (std::size_t r = 0; r < rows; ++r)
    for (int o = 0; o < n; ++o) {
      double s = 0;
      for (int i = 0; i < k; ++i)
        s += static_cast<double>(p.x[r * k + i]) *
             FromBf16(p.w[static_cast<std::size_t>(i) * n + o]);
      p.ref[r * n + o] = s;
    }
  return p;
}

// Largest |y - ref| over (|x_r| |w_o|): the error relative to the scale of
// the dot product.
double RelativeError(const Problem& p, const std::vector<float>& y) {
  double worst = 0;
  for (std::size_t r = 0; r < p.rows; ++r) {
    double xn = 0;
    for (int i = 0; i < p.k; ++i)
      xn += double(p.x[r * p.k + i]) * p.x[r * p.k + i];
    for (int o = 0; o < p.n; ++o) {
      double wn = 0;
      for (int i = 0; i < p.k; ++i) {
        const double w = FromBf16(p.w[static_cast<std::size_t>(i) * p.n + o]);
        wn += w * w;
      }
      const double e = std::fabs(y[r * p.n + o] - p.ref[r * p.n + o]) /
                       std::sqrt(xn * wn);
      worst = std::max(worst, e);
    }
  }
  return worst;
}

void TestRounding() {
  Check(npu::RoundBf16(1.0f) == 1.0f, "bf16 of 1");
  Check(npu::RoundBf16(1.0f + 0x1p-8f) == 1.0f, "bf16 tie rounds to even (down)");
  Check(npu::RoundBf16(1.0f + 3 * 0x1p-8f) == 1.0f + 0x1p-6f,
        "bf16 tie rounds to even (up)");
  Check(npu::RoundBf16(1.0f + 0x1p-8f + 0x1p-20f) == 1.0f + 0x1p-7f,
        "bf16 above the tie rounds up");
}

void TestQ8Block() {
  float v[32];
  for (int i = 0; i < 32; ++i)
    v[i] = static_cast<float>(i - 16) * 0.25f;
  std::int8_t codes[32];
  const float d = npu::QuantizeQ8Block(v, codes);
  // max |v| = 4; d = f16(4 / 127).
  Check(d == float(static_cast<_Float16>(4.0f / 127.0f)), "Q8 block scale is f16(max/127)");
  Check(codes[0] == -127, "Q8 block: the largest value takes code -127");
  Check(codes[16] == 0, "Q8 block: zero stays zero");
  float zeros[32] = {};
  Check(npu::QuantizeQ8Block(zeros, codes) == 0.0f && codes[5] == 0, "Q8 zero block");
}

void TestBfpEncoder() {
  // EncodeBfp uses Gufo's encoder; check its layout against EncodeBfp16Block.
  const Problem p = MakeProblem(16, 40, 1, 7);
  const auto enc = npu::EncodeBfp(p.n, p.k, p.w.data(), 1, static_cast<std::size_t>(p.n));
  Check(enc.blocks == 5 && enc.data.size() == 16u * 5 * 9, "bfp16 blocks of 8, 9 bytes");
  bool same = true;
  for (int o = 0; o < p.n; ++o)
    for (int b = 0; b < enc.blocks; ++b) {
      float v[8] = {};
      for (int i = 0; i < 8 && b * 8 + i < p.k; ++i)
        v[i] = FromBf16(p.w[static_cast<std::size_t>(b * 8 + i) * p.n + o]);
      std::uint8_t want[9];
      gufo::npu::host::EncodeBfp16Block(v, want);
      for (int i = 0; i < 9; ++i)
        same = same && enc.data[(static_cast<std::size_t>(o) * enc.blocks + b) * 9 + i] == want[i];
    }
  Check(same, "bfp16 encoding equals gufo::npu::host::EncodeBfp16Block");
}

void TestProducts(Value* report) {
  // An expert down projection (640 -> 640) and a gate/up (640 -> 1280).
  Value out = Value::object();
  for (const auto& [n, k] : {std::pair{640, 640}, std::pair{1280, 640}, std::pair{160, 896}}) {
    const Problem p = MakeProblem(n, k, 5, static_cast<unsigned>(n * 31 + k));
    Value shape = Value::object();
    for (const auto format : {npu::Format::kQ8, npu::Format::kQ8x2, npu::Format::kBfp16}) {
      std::vector<float> y(p.rows * static_cast<std::size_t>(n), -1.0f);
      if (format == npu::Format::kBfp16) {
        const auto w = npu::EncodeBfp(n, k, p.w.data(), 1, static_cast<std::size_t>(n));
        npu::BfpProduct(w, p.x.data(), 0, p.rows, y.data());
        bool bf16 = true;
        for (const float v : y)
          bf16 = bf16 && npu::RoundBf16(v) == v;
        Check(bf16, "bfp16 outputs are bf16 values");
      } else {
        const int planes = format == npu::Format::kQ8x2 ? 2 : 1;
        const auto w = npu::QuantizeQ8(n, k, planes, p.w.data(), 1, static_cast<std::size_t>(n));
        Check(w.k == (k + 31) / 32 * 32 * planes, "Q8 code count");
        const auto d = npu::PrepareQ8(w);
        npu::Q8Product(w, d, p.x.data(), 0, p.rows, y.data());
      }
      const double e = RelativeError(p, y);
      shape[std::string(npu::FormatName(format))] = e;
      // Bounds from the formats: 8-bit block codes (q8, bfp16) leave errors
      // of order 1e-3 of |x||w|; the residual plane removes most of q8's.
      const double bound = format == npu::Format::kQ8x2 ? 2e-4 : 1e-2;
      Check(e < bound, std::string(npu::FormatName(format)) + " " + std::to_string(n) +
                           "x" + std::to_string(k) + ": relative error " +
                           std::to_string(e) + " under " + std::to_string(bound));
    }
    out[std::to_string(n) + "x" + std::to_string(k)] = std::move(shape);
  }
  // Rows are independent: a row range gives the rows of the whole product.
  const Problem p = MakeProblem(64, 64, 6, 11);
  const auto w = npu::EncodeBfp(64, 64, p.w.data(), 1, 64);
  std::vector<float> all(6 * 64), part(6 * 64, 0.0f);
  npu::BfpProduct(w, p.x.data(), 0, 6, all.data());
  npu::BfpProduct(w, p.x.data(), 2, 5, part.data());
  bool same = true;
  for (std::size_t i = 2 * 64; i < 5 * 64; ++i)
    same = same && part[i] == all[i];
  Check(same, "bfp16 row ranges are independent");
  (*report)["relative_error_vs_double"] = std::move(out);
}

void TestPlan(const std::filesystem::path& fixtures, Value* report) {
  const std::string text = privacy_filter::testing::ReadFile(
      (fixtures / "model-header.json").string());
  Check(text.size() == 15536, "header fixture is 15,536 bytes");
  const auto shapes = npu::ShapesFromHeader(gufo::json::parse(text));
  Check(shapes.layers == 8 && shapes.hidden == 640 && shapes.experts == 128 &&
            shapes.intermediate == 640 && shapes.q_out == 896 && shapes.kv_out == 128 &&
            shapes.labels == 33 && shapes.vocab == 200064,
        "shapes from the header");
  Check(shapes.expert_parameters == 1258291200ULL,
        "expert parameters 8 x 128 x (1280x640 + 640x640) = 1,258,291,200");
  Check(shapes.total_parameters == 1399486865ULL, "all parameters 1,399,486,865");
  Check(shapes.dense_parameters == 8ULL * (896 * 640 + 2 * 128 * 640 + 640 * 896),
        "attention projection parameters");
  Value s = Value::object();
  s["layers"] = shapes.layers;
  s["experts"] = shapes.experts;
  s["expert_parameters"] = shapes.expert_parameters;
  s["dense_parameters"] = shapes.dense_parameters;
  s["total_parameters"] = shapes.total_parameters;
  (*report)["shapes"] = std::move(s);

  // Layout of single matrices (bfp_gemm.cpp:116-122, q8_gemm.cpp:89-168).
  Check(npu::BfpArenaBytes(1280, 640) == 2359296, "bfp gate/up 1280x640: 2,359,296 B");
  Check(npu::BfpArenaBytes(640, 640) == 1179648, "bfp down 640x640: 1,179,648 B");
  Check(npu::BfpArenaBytes(1152, 640) == 2359296, "bfp qkv 1152x640");
  Check(npu::BfpArenaBytes(640, 896) == 1179648, "bfp o 640x896");
  Check(npu::Q8ArenaBytes(1280, 640) == 1392640, "q8 gate/up: 1,392,640 B");
  Check(npu::Q8ArenaBytes(640, 640) == 835584, "q8 down: 835,584 B");
  Check(npu::Q8ArenaBytes(1280, 1280) == 2088960, "q8x2 gate/up: 2,088,960 B");
  Check(npu::Q8ArenaBytes(640, 1280) == 1253376, "q8x2 down: 1,253,376 B");
  Check(npu::Q8ArenaBytes(640, 1792) == 1671168, "q8x2 o: 1,671,168 B");

  Value arenas = Value::object();
  const npu::ArenaPlan bfp = npu::PlanArena(shapes, npu::Format::kBfp16);
  const npu::ArenaPlan q8 = npu::PlanArena(shapes, npu::Format::kQ8);
  const npu::ArenaPlan q8x2 = npu::PlanArena(shapes, npu::Format::kQ8x2);
  Check(bfp.limit == (std::uint64_t{2} << 30), "BfpGemm design has a 2 GiB arena");
  Check(q8.limit == (std::uint64_t{4} << 30) && q8x2.limit == q8.limit,
        "Q8Gemm design has a 4 GiB arena for both encodings");
  Check(bfp.ideal_expert_bytes == 1415577600ULL, "bfp16 experts at 9/8 bytes: 1,415,577,600");
  Check(bfp.expert_bytes == 3623878656ULL, "bfp16 experts as BfpGemm lays them out: 3,623,878,656");
  Check(bfp.expert_bytes > npu::ProgramLimits::kBfpMaxArena,
        "bfp16 experts exceed one BfpGemm arena (finding)");
  Check(bfp.arena_layers == std::vector<int>{4, 4},
        "bfp16 split: two BfpGemm instances of four layers");
  Check(bfp.arena_bytes == std::vector<std::uint64_t>{1826095104ULL, 1826095104ULL},
        "bfp16 arenas 1,826,095,104 B each");
  Check(q8.expert_bytes == 2281701376ULL && q8.fits_one_arena(), "q8 experts 2,281,701,376 B, one arena");
  Check(q8x2.expert_bytes == 3422552064ULL && q8x2.fits_one_arena(),
        "q8x2 experts 3,422,552,064 B, one arena");
  Check(q8x2.total_bytes() <= npu::ProgramLimits::kQ8MaxArena, "q8x2 fits the 4 GiB Q8Gemm arena");
  arenas["bfp16"] = npu::ToJson(bfp);
  arenas["q8"] = npu::ToJson(q8);
  arenas["q8x2"] = npu::ToJson(q8x2);
  (*report)["arenas"] = std::move(arenas);

  // Dispatches of single Runs.
  {
    // q/k/v of a 4096-token window: 8 bands of 512 rows, two output groups.
    const auto r = npu::PlanBfpRun({{{1152, 640}, 4096, 0}}, 512);
    Check(r.dispatches == 1 && r.jobs == 2, "bfp qkv 4096 rows: 1 dispatch, 2 jobs");
    // 128 down calls at consecutive arena positions: batches of 64.
    std::vector<npu::PlannedCall> down;
    for (int e = 0; e < 128; ++e)
      down.push_back({{640, 640}, 100, std::uint64_t(e) * 1179648 / 4});
    const auto d = npu::PlanBfpRun(down, 512);
    Check(d.jobs == 2 && d.dispatches == 2 && d.max_calls_per_dispatch == 64,
          "bfp 128 down calls: 2 batches of 64, one per dispatch");
    const auto ds = npu::PlanBfpRun(down, 128);
    Check(ds.jobs == 2 && ds.dispatches == 1 && ds.max_calls_per_dispatch == 128,
          "bfpgemm_s 128 down calls: 2 batches in one dispatch");
    // 128 gate/up calls: two output groups, so no batching; 32 per dispatch.
    std::vector<npu::PlannedCall> gu;
    for (int e = 0; e < 128; ++e)
      gu.push_back({{1280, 640}, 100, std::uint64_t(e) * 2359296 / 4});
    const auto g = npu::PlanBfpRun(gu, 512);
    Check(g.jobs == 128 && g.dispatches == 4 && g.max_calls_per_dispatch == 32,
          "bfp 128 gate/up calls: 4 dispatches of 32");
    // Q8: one 16-row job per call part (G = 2), whole Run in one dispatch
    // while the staging buffers hold it.
    const auto q = npu::PlanQ8Run({{{1280, 640}, 16, 0}, {{640, 640}, 128, 0}});
    Check(q.jobs == 1 + 8 && q.dispatches == 1, "q8: 16-row jobs");
  }
  {
    npu::BfpModeTracker t;
    int band = 0;
    for (int i = 0; i < 3; ++i)
      band = t.Choose(100);
    Check(band == 512 && t.switches() == 0, "bfpgemm stays for three short Runs");
    band = t.Choose(100);
    Check(band == 128 && t.switches() == 1, "bfpgemm_s from the fourth short Run");
    band = t.Choose(129);
    Check(band == 512 && t.switches() == 2, "back to bfpgemm at the first long Run");
  }
  // Runs and dispatches per window, evenly spread routing (the measured
  // distributions come from privacy_filter_eval --plan-stats).
  Value windows = Value::object();
  for (const std::size_t tokens : {std::size_t{128}, std::size_t{512}, std::size_t{4096}}) {
    const auto rows = npu::EvenRouting(shapes, tokens, 4);
    Value w = Value::object();
    for (const auto& [name, format, program] :
         {std::tuple{"bfp16", npu::Format::kBfp16, npu::Program::kBfp},
          std::tuple{"q8", npu::Format::kQ8, npu::Program::kQ8},
          std::tuple{"q8x2", npu::Format::kQ8x2, npu::Program::kQ8}}) {
      for (const bool grouped : {true, false}) {
        npu::BfpModeTracker tracker;
        const auto plan =
            npu::PlanForward(shapes, format, program, tokens, rows, grouped, &tracker);
        w[std::string(name) + (grouped ? "_grouped" : "_per_expert")] = npu::ToJson(plan);
        if (grouped)
          Check(plan.expert_runs == 2 * shapes.layers,
                std::string(name) + ": two expert Runs per layer when grouped");
      }
    }
    windows[std::to_string(tokens)] = std::move(w);
  }
  (*report)["even_routing_windows"] = std::move(windows);

  if (const char* model = std::getenv("GUFO_PRIVACY_FILTER_MODEL"); model && *model) {
    const auto header =
        npu::ReadSafetensorsHeader(std::filesystem::path(model) / "model.safetensors");
    Check(header == text, "the model's safetensors header equals the fixture");
    (*report)["model_header_checked"] = true;
  }
}

// BuildPackBf16 places member m = o_slot * k_slots + k_slot at outputs
// [o_slot n, +n), inputs [k_slot k, +k); missing members are zero.
void TestPackLayout() {
  const int n = 3, k = 2, ks = 2, os = 2;
  std::vector<std::vector<std::uint16_t>> w(3);
  std::vector<npu::Bf16Matrix> members;
  for (int m = 0; m < 3; ++m) {
    // [in][out] storage, as the experts: element (o, i) at i * n + o.
    w[m].resize(static_cast<std::size_t>(n * k));
    for (int i = 0; i < k; ++i)
      for (int o = 0; o < n; ++o)
        w[m][static_cast<std::size_t>(i * n + o)] =
            static_cast<std::uint16_t>(1000 * (m + 1) + 10 * o + i);
    members.push_back({w[m].data(), 1, static_cast<std::size_t>(n)});
  }
  std::vector<std::uint16_t> pack;
  npu::BuildPackBf16(n, k, ks, os, members, &pack);
  Check(pack.size() == static_cast<std::size_t>(n * os * k * ks), "pack size");
  bool placed = true;
  for (int o = 0; o < n * os; ++o)
    for (int i = 0; i < k * ks; ++i) {
      const int m = (o / n) * ks + i / k;
      const std::uint16_t want =
          m < 3 ? static_cast<std::uint16_t>(1000 * (m + 1) + 10 * (o % n) + i % k) : 0;
      placed = placed && pack[static_cast<std::size_t>(o * k * ks + i)] == want;
    }
  Check(placed, "BuildPackBf16: members in their slots, the missing member zero");
  Check(npu::ParsePackGeometry("3x4x8") == npu::PackGeometry{3, 4, 8}, "parse 3x4x8");
  Check(npu::ParsePackGeometry("1x1x1") == npu::PackGeometry{}, "parse 1x1x1");
  Check(!npu::ParsePackGeometry("3x4") && !npu::ParsePackGeometry("0x4x8") &&
            !npu::ParsePackGeometry("3x4x8x") && !npu::ParsePackGeometry("16x16x8") &&
            !npu::ParsePackGeometry(""),
        "malformed or oversized geometries are refused");
  Check(npu::PackGeometryName({3, 4, 8}) == "3x4x8", "geometry name");
}

std::uint32_t Bits(float v) { return std::bit_cast<std::uint32_t>(v); }

// The bfp16 kernel emulation (npu::BfpProduct over npu::EncodeBfp, which
// follow bfpgemm.cc and Gufo's encoder) on the wide packed matrix, rows zero
// except the member's K slot, against the member's own product. Why they
// agree: rows are encoded in blocks of 8 and 640 is a multiple of 8; C is
// accumulated per 64 inputs in K order and stored as bf16 after each 64, and
// 640 is a multiple of 64; zero chunks before a member's leave C at +0 and
// zero chunks after re-store the same bf16 value (the one exception, a -0
// result turning +0, needs a product below the bf16 range and cannot occur
// with these values; on the device every member, packed or not, is followed
// by zero K padding, so both layouts treat it alike).
void TestPackedProduct(Value* report) {
  Value out = Value::object();
  for (const auto& [name, n, k, ks, os] :
       {std::tuple{"gate_up_12", 1280, 640, 3, 4}, std::tuple{"down_24", 640, 640, 3, 8}}) {
    const int members = ks * os;
    const int nw = n * os, kw = k * ks;
    std::mt19937 rng(static_cast<unsigned>(nw + kw + members));
    std::normal_distribution<float> wd(0.0f, 0.02f), xd(0.0f, 1.0f);
    std::vector<std::vector<std::uint16_t>> w(static_cast<std::size_t>(members));
    std::vector<npu::Bf16Matrix> views;
    for (auto& m : w) {
      m.resize(static_cast<std::size_t>(n) * k);  // [in][out], as the experts
      for (auto& v : m)
        v = ToBf16(wd(rng));
      views.push_back({m.data(), 1, static_cast<std::size_t>(n)});
    }
    std::vector<std::uint16_t> wide;
    npu::BuildPackBf16(n, k, ks, os, views, &wide);
    const auto wide_enc = npu::EncodeBfp(nw, kw, wide.data(), static_cast<std::size_t>(kw), 1);
    // Two rows per member: random activations with a few large values.
    constexpr int kRows = 2;
    const std::size_t rows = static_cast<std::size_t>(members) * kRows;
    std::vector<float> narrow(rows * static_cast<std::size_t>(k));
    for (auto& v : narrow)
      v = xd(rng);
    for (std::size_t r = 0; r < rows; ++r)
      narrow[r * k + (r * 37) % k] *= 20.0f;
    std::vector<float> xw(rows * static_cast<std::size_t>(kw), 0.0f);
    for (std::size_t r = 0; r < rows; ++r) {
      const int m = static_cast<int>(r / kRows);
      std::copy_n(narrow.data() + r * k, k, xw.data() + r * kw + (m % ks) * k);
    }
    std::vector<float> yw(rows * static_cast<std::size_t>(nw));
    npu::BfpProduct(wide_enc, xw.data(), 0, rows, yw.data());
    std::size_t compared = 0, differ = 0;
    for (int m = 0; m < members; ++m) {
      const auto enc = npu::EncodeBfp(n, k, w[static_cast<std::size_t>(m)].data(), 1,
                                      static_cast<std::size_t>(n));
      std::vector<float> y(static_cast<std::size_t>(kRows) * n);
      npu::BfpProduct(enc, narrow.data() + static_cast<std::size_t>(m) * kRows * k, 0, kRows,
                      y.data());
      for (int r = 0; r < kRows; ++r)
        for (int o = 0; o < n; ++o) {
          const float a = y[static_cast<std::size_t>(r * n + o)];
          const float b = yw[(static_cast<std::size_t>(m) * kRows + r) * nw +
                             static_cast<std::size_t>((m / ks) * n + o)];
          ++compared;
          differ += Bits(a) != Bits(b);
        }
    }
    Check(differ == 0, std::string(name) + ": wide packed product equals every member's "
                       "product bit for bit (" + std::to_string(differ) + " of " +
                       std::to_string(compared) + " outputs differ)");
    Value item = Value::object();
    item["pack"] = std::to_string(nw) + "x" + std::to_string(kw);
    item["members"] = members;
    item["outputs_compared"] = compared;
    item["outputs_differing"] = differ;
    out[name] = std::move(item);
  }
  (*report)["packed_product"] = std::move(out);
}

// The geometries of docs/NPU-PLAN.md section 1.1: exact arena bytes (all
// layers, with q/k/v and o), BfpGemm instances (2 GiB each), matrices per
// layer, and tiles per layer of a 300-token window with evenly spread
// routing (every pack active, one band each).
void TestPackPlan(const std::filesystem::path& fixtures, Value* report) {
  const auto shapes = npu::ShapesFromHeader(gufo::json::parse(
      privacy_filter::testing::ReadFile((fixtures / "model-header.json").string())));
  struct Row {
    npu::PackGeometry g;
    std::uint64_t arena;
    std::size_t instances;
    int gate_up, down;
    std::uint64_t tiles;
  };
  const Row rows[] = {
      {{1, 1, 1}, 3652190208ULL, 2, 128, 128, 387},
      {{3, 1, 1}, 2463105024ULL, 2, 43, 43, 132},
      {{3, 2, 4}, 1896873984ULL, 1, 22, 11, 102},
      {{3, 4, 8}, 1632632832ULL, 1, 11, 6, 88},
      {{6, 4, 8}, 1727004672ULL, 1, 6, 3, 48},
      {{1, 4, 8}, 2293235712ULL, 2, 32, 16, 243},
  };
  Value out = Value::object();
  const auto even = npu::EvenRouting(shapes, 300, 4);
  for (const Row& r : rows) {
    const std::string name = npu::PackGeometryName(r.g);
    const auto plan = npu::PlanArena(shapes, npu::Format::kBfp16, r.g);
    std::uint64_t arena = 0;
    for (const auto b : plan.arena_bytes)
      arena += b;
    Check(plan.total_bytes() == r.arena && arena == r.arena,
          name + ": arena " + std::to_string(r.arena) + " bytes (got " +
              std::to_string(plan.total_bytes()) + ")");
    Check(plan.arena_bytes.size() == r.instances,
          name + ": " + std::to_string(r.instances) + " BfpGemm instance(s)");
    Check(plan.gate_up_packs == r.gate_up && plan.down_packs == r.down,
          name + ": matrices per layer");
    for (const auto b : plan.arena_bytes)
      Check(b % 4096 == 0 && b <= npu::ProgramLimits::kBfpMaxArena,
            name + ": arenas are whole pages within 2 GiB");
    npu::BfpModeTracker tracker;
    const auto f = npu::PlanForward(shapes, npu::Format::kBfp16, npu::Program::kBfp, 300, even,
                                    true, &tracker, {r.g, 0});
    Check(f.tiles == r.tiles * static_cast<std::uint64_t>(shapes.layers),
          name + ": " + std::to_string(r.tiles) + " tiles per layer at 300 tokens (got " +
              std::to_string(f.tiles / static_cast<std::uint64_t>(shapes.layers)) + ")");
    Value item = npu::ToJson(plan);
    item["fill"] = static_cast<double>(plan.ideal_expert_bytes) /
                   static_cast<double>(plan.expert_bytes);
    Value fw = npu::ToJson(f);
    fw["tiles_per_layer"] = f.tiles / static_cast<std::uint64_t>(shapes.layers);
    item["window_300_even"] = std::move(fw);
    // Calls cut to 128 rows (small_band_max_tokens) on the same window.
    npu::BfpModeTracker small;
    item["window_300_even_small_band"] = npu::ToJson(npu::PlanForward(
        shapes, npu::Format::kBfp16, npu::Program::kBfp, 300, even, true, &small, {r.g, 128}));
    out[name] = std::move(item);
  }
  // {1, 1, 1} through the geometry overloads is the 0.1.0 plan.
  const auto plain = npu::PlanArena(shapes, npu::Format::kBfp16);
  const auto plain_g = npu::PlanArena(shapes, npu::Format::kBfp16, npu::PackGeometry{});
  Check(plain.arena_bytes == plain_g.arena_bytes && plain.pinned_bytes == plain_g.pinned_bytes &&
            npu::LayerMatrices(shapes).size() ==
                npu::LayerMatrices(shapes, npu::PackGeometry{}).size(),
        "geometry 1x1x1 reproduces the 0.1.0 arena plan");
  const auto def = npu::PlanArena(shapes, npu::Format::kBfp16, npu::kDefaultPackGeometry);
  Check(def.pinned_bytes == 1632632832ULL + 6ULL * ((128ULL << 20) + (2ULL << 20)),
        "default geometry pins one arena and one instance's staging");
  bool refused = false;
  try {
    npu::PlanArena(shapes, npu::Format::kQ8, npu::kDefaultPackGeometry);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  Check(refused, "q8 refuses packed geometries");
  Check(npu::PackArenaBytes({1280, 640}, 3, 4) == 11796480 &&
            npu::PackArenaBytes({640, 640}, 3, 8) == 11796480,
        "default packs: 5,120 x 1,920, 11,796,480 B each");
  (*report)["pack_geometries"] = std::move(out);
}

}  // namespace

// BfpBatchSafeOrder: a permutation in which no ascending neighbour is
// further above the one before than BfpGemm's batch stride limit. The case
// that failed on the device: down matrices of experts e, e + 5, e + 10.
void TestBfpBatchOrder() {
  const std::uint64_t down = npu::BfpArenaBytes(640, 640) / 4;
  Check(down == 294912, "one 640 x 640 bfp16 matrix is 294,912 arena words");
  auto check = [&](const std::vector<int>& experts, const std::string& name) {
    std::vector<std::uint64_t> offsets;
    for (const int e : experts)
      offsets.push_back(1000 + std::uint64_t(e) * down);
    const auto order = npu::BfpBatchSafeOrder(offsets);
    std::vector<bool> seen(offsets.size(), false);
    bool permutation = order.size() == offsets.size();
    for (const std::size_t i : order) {
      permutation = permutation && i < offsets.size() && !seen[i];
      if (i < offsets.size())
        seen[i] = true;
    }
    Check(permutation, name + ": a permutation");
    for (std::size_t j = 1; j < order.size(); ++j) {
      const std::uint64_t a = offsets[order[j - 1]], b = offsets[order[j]];
      Check(b <= a || b - a <= npu::kBfpMaxBatchStrideWords,
            name + ": ascending neighbours within the stride limit");
    }
    return order;
  };
  check({0, 5, 10}, "experts 0, 5, 10");
  check({3, 8, 13, 14, 15, 40, 41, 127}, "mixed gaps");
  check({}, "no calls");
  const auto close = check({0, 1, 2, 3, 6, 9}, "gaps of at most 3");
  bool unchanged = true;
  for (std::size_t j = 0; j < close.size(); ++j)
    unchanged = unchanged && close[j] == j;
  Check(unchanged, "gaps of at most 3 experts keep their ascending order (batchable)");
  const auto order = check({0, 1, 2, 7, 8, 20}, "three pieces");
  const std::vector<std::size_t> expected{5, 3, 4, 0, 1, 2};
  Check(order == expected, "pieces run last first, each ascending");
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: privacy_filter_npu_unit_test FIXTURES_DIR\n");
    return 2;
  }
  Value report = Value::object();
  try {
    TestRounding();
    TestQ8Block();
    TestBfpEncoder();
    TestBfpBatchOrder();
    TestProducts(&report);
    TestPlan(argv[1], &report);
    TestPackLayout();
    TestPackedProduct(&report);
    TestPackPlan(argv[1], &report);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "unexpected exception: %s\n", e.what());
    return 1;
  }
  const std::string dumped = report.dump();
  std::printf("%s\n", dumped.c_str());
  if (const char* path = std::getenv("GUFO_PRIVACY_FILTER_REPORT"))
    std::ofstream(path) << dumped << "\n";
  return privacy_filter::testing::Finish("privacy_filter.npu_unit");
}
