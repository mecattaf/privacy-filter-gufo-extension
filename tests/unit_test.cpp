// SPDX-License-Identifier: Apache-2.0
// Model-free checks: config contract, Viterbi and span reconstruction against
// goldens captured from opf, and the FP32 operators against naive double
// precision implementations of the same formulas.
#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <limits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "privacy_filter/cpu_kernels.hpp"
#include "privacy_filter/decoding.hpp"
#include "privacy_filter/model_files.hpp"
#include "privacy_filter/thread_pool.hpp"
#include "test_support.hpp"

namespace pf = privacy_filter;
namespace k = privacy_filter::kernels;
using pf::testing::Check;

namespace {

std::uint16_t ToBf16(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  // Round to nearest even, as torch does.
  bits += 0x7FFFU + ((bits >> 16U) & 1U);
  return static_cast<std::uint16_t>(bits >> 16U);
}

void TestConfig(const std::filesystem::path& fixtures) {
  const auto json = pf::ReadJson(fixtures / "config.json");
  const auto config = pf::ParseConfig(json);
  Check(config.labels.size() == 33, "33 labels");
  Check(config.labels[0] == "O" && config.labels[1] == "B-account_number" &&
            config.labels[32] == "S-secret",
        "label order");
  Check(config.default_n_ctx == 128000, "default_n_ctx");
  const auto space = pf::BuildLabelSpace(config.labels);
  Check(space.span_names.size() == 9 && space.span_names[5] == "private_person",
        "span names");
  Check(space.background_token == 0, "background token");
  // A changed architecture number must be rejected.
  std::string text = pf::testing::ReadFile((fixtures / "config.json").string());
  const auto pos = text.find("\"hidden_size\": 640");
  Check(pos != std::string::npos, "fixture has hidden_size");
  text.replace(pos, 18, "\"hidden_size\": 641");
  bool threw = false;
  try {
    (void)pf::ParseConfig(gufo::json::parse(text));
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Check(threw, "hidden_size 641 rejected");

  const auto biases =
      pf::ReadViterbiCalibration(fixtures / "viterbi_calibration.json");
  Check(biases.background_stay == 0.0f && biases.end_to_start == 0.0f,
        "default operating point biases are zero");
  const auto bad = std::filesystem::temp_directory_path() /
                   "privacy_filter_bad_calibration.json";
  {
    std::ofstream out(bad);
    out << R"({"operating_points":{"default":{"biases":{}},"x":{}}})";
  }
  threw = false;
  try {
    (void)pf::ReadViterbiCalibration(bad);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  std::filesystem::remove(bad);
  Check(threw, "malformed calibration rejected");
}

void TestDecodingGoldens(const std::filesystem::path& fixtures) {
  const auto path = fixtures / "decoding-golden.json";
  if (!std::filesystem::exists(path)) {
    Check(false, "decoding-golden.json present");
    return;
  }
  const auto golden = pf::testing::ReadJsonFile(path.string());
  std::vector<std::string> names;
  for (const auto& v : golden.find("labels")->items())
    names.push_back(v.str());
  const auto space = pf::BuildLabelSpace(names);
  std::size_t viterbi_cases = 0;
  for (const auto& item : golden.find("viterbi")->items()) {
    const auto& b = *item.find("biases");
    pf::ViterbiBiases biases{
        static_cast<float>(b.member_double("transition_bias_background_stay")),
        static_cast<float>(
            b.member_double("transition_bias_background_to_start")),
        static_cast<float>(
            b.member_double("transition_bias_inside_to_continue")),
        static_cast<float>(b.member_double("transition_bias_inside_to_end")),
        static_cast<float>(
            b.member_double("transition_bias_end_to_background")),
        static_cast<float>(b.member_double("transition_bias_end_to_start"))};
    const pf::ViterbiDecoder decoder(space, biases);
    std::vector<float> lp;
    for (const auto& v : item.find("log_probs")->items())
      lp.push_back(static_cast<float>(v.as_double()));
    const std::size_t tokens = item.member_size("tokens");
    const auto path_out = decoder.Decode(lp.data(), tokens);
    std::vector<int> expected;
    for (const auto& v : item.find("path")->items())
      expected.push_back(static_cast<int>(v.as_double()));
    Check(path_out == expected,
          "viterbi golden " + std::to_string(viterbi_cases));
    ++viterbi_cases;
  }
  std::size_t span_cases = 0;
  for (const auto& item : golden.find("labels_to_spans")->items()) {
    std::vector<int> labels;
    for (const auto& v : item.find("labels")->items())
      labels.push_back(static_cast<int>(v.as_double()));
    std::vector<pf::LabeledRange> expected;
    for (const auto& s : item.find("spans")->items())
      expected.push_back({static_cast<int>(s.items()[0].as_double()),
                          s.items()[1].as_size(), s.items()[2].as_size()});
    Check(pf::LabelsToSpans(labels, space) == expected,
          "labels_to_spans golden " + std::to_string(span_cases));
    ++span_cases;
  }
  Check(viterbi_cases >= 10 && span_cases >= 50, "decoding goldens present");
  std::printf("decoding goldens: %zu viterbi, %zu labels_to_spans\n",
              viterbi_cases, span_cases);
}

void TestGemm() {
  std::mt19937 rng(1);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  double worst = 0.0;
  for (const auto [rows, kk, n] :
       {std::tuple<std::size_t, std::size_t, std::size_t>{1, 3, 1},
        {5, 17, 33},
        {8, 64, 256},
        {9, 70, 300},
        {19, 640, 1280}}) {
    std::vector<float> x(rows * kk), w(kk * n), bias(n), y(rows * n),
        yb(rows * n);
    std::vector<std::uint16_t> wb(kk * n);
    for (auto& v : x) v = normal(rng);
    for (std::size_t i = 0; i < w.size(); ++i) {
      wb[i] = ToBf16(normal(rng));
      w[i] = k::Bf16ToFloat(wb[i]);
    }
    for (auto& v : bias) v = normal(rng);
    k::Gemm(x.data(), rows, kk, w.data(), n, bias.data(), y.data());
    k::Gemm(x.data(), rows, kk, wb.data(), n, bias.data(), yb.data());
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t j = 0; j < n; ++j) {
        double ref = 0.0, mag = 0.0;
        for (std::size_t q = 0; q < kk; ++q) {
          ref += static_cast<double>(x[r * kk + q]) * w[q * n + j];
          mag += std::fabs(static_cast<double>(x[r * kk + q]) * w[q * n + j]);
        }
        ref += bias[j];
        const double err = std::fabs(ref - y[r * n + j]) / (mag + 1.0);
        worst = std::max(worst, err);
        Check(y[r * n + j] == yb[r * n + j], "bf16 and f32 gemm agree");
      }
  }
  std::printf("gemm worst relative error %.3g\n", worst);
  Check(worst < 1e-5, "gemm accuracy");
}

void TestRope() {
  const auto rope = k::BuildRope(64, 150000.0, 32.0, 4096, 1.0, 32.0, 4096);
  // Reference in double: opf _compute_concentration_and_inv_freq.
  const double pi = 3.14159265358979323846;
  const double low = 32.0 * std::log(4096.0 / (32.0 * 2 * pi)) / std::log(150000.0);
  const double high = 32.0 * std::log(4096.0 / (1.0 * 2 * pi)) / std::log(150000.0);
  double worst_freq = 0.0, worst_cs = 0.0;
  const double concentration = 0.1 * std::log(32.0) + 1.0;
  for (std::size_t p = 0; p < 32; ++p) {
    const double freq = std::pow(150000.0, (2.0 * p) / 64.0);
    const double ramp = std::clamp((p - low) / (high - low), 0.0, 1.0);
    const double mask = 1.0 - ramp;
    const double inv = (1.0 / (32.0 * freq)) * (1.0 - mask) + (1.0 / freq) * mask;
    worst_freq = std::max(worst_freq, std::fabs(inv - rope.inv_freq[p]) / inv);
    for (std::size_t t : {0, 1, 17, 1000, 4095}) {
      const double angle = static_cast<double>(static_cast<float>(t) * rope.inv_freq[p]);
      worst_cs = std::max(worst_cs, std::fabs(std::cos(angle) * concentration -
                                              rope.cos[t * 32 + p]));
      worst_cs = std::max(worst_cs, std::fabs(std::sin(angle) * concentration -
                                              rope.sin[t * 32 + p]));
    }
  }
  std::printf("rope inv_freq rel err %.3g, cos/sin abs err %.3g\n", worst_freq,
              worst_cs);
  Check(worst_freq < 1e-6, "rope inverse frequencies");
  Check(worst_cs < 1e-6, "rope cos/sin");
  Check(rope.cos[0] == static_cast<float>(concentration), "position 0 cos");
  // Interleaved rotation of one head.
  std::vector<float> x(64);
  for (std::size_t i = 0; i < 64; ++i) x[i] = 0.1f * static_cast<float>(i) - 3.0f;
  const auto copy = x;
  std::vector<float> y(6 * 64, 0.0f);
  std::copy(copy.begin(), copy.end(), y.begin() + 5 * 64);
  k::ApplyRope(y.data(), 5, 1, 1, 64, rope, 0.5f);
  for (std::size_t p = 0; p < 32; ++p) {
    const float c = rope.cos[5 * 32 + p], s = rope.sin[5 * 32 + p];
    const float o1 = copy[2 * p] * c - copy[2 * p + 1] * s;
    const float o2 = copy[2 * p + 1] * c + copy[2 * p] * s;
    Check(y[5 * 64 + 2 * p] == o1 * 0.5f && y[5 * 64 + 2 * p + 1] == o2 * 0.5f,
          "interleaved rope pair " + std::to_string(p));
  }
}

void TestAttention() {
  const std::size_t T = 300, heads = 6, kv = 2, d = 16, left = 128, right = 128;
  std::mt19937 rng(2);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> q(T * heads * d), kk(T * kv * d), v(T * kv * d),
      sinks(heads), out(T * heads * d);
  for (auto& x : q) x = normal(rng);
  for (auto& x : kk) x = normal(rng);
  for (auto& x : v) x = normal(rng);
  for (auto& x : sinks) x = normal(rng) * 2.0f;
  pf::ThreadPool pool(4);
  pool.For(T, 7, [&](std::size_t a, std::size_t b) {
    k::BandedSinkAttention(q.data(), kk.data(), v.data(), sinks.data(), T,
                           heads, kv, d, left, right, a, b - a, out.data());
  });
  double worst = 0.0;
  for (std::size_t i = 0; i < T; ++i)
    for (std::size_t h = 0; h < heads; ++h) {
      const std::size_t g = h / (heads / kv);
      // Dense masked softmax with the sink column, in double.
      std::vector<double> s(T, -INFINITY);
      double m = sinks[h];
      for (std::size_t j = 0; j < T; ++j) {
        if (j + left < i || j > i + right) continue;
        double dot = 0.0;
        for (std::size_t c = 0; c < d; ++c)
          dot += static_cast<double>(q[(i * heads + h) * d + c]) * kk[(j * kv + g) * d + c];
        s[j] = dot;
        m = std::max(m, dot);
      }
      double sum = std::exp(sinks[h] - m);
      for (std::size_t j = 0; j < T; ++j) sum += std::exp(s[j] - m);
      for (std::size_t c = 0; c < d; ++c) {
        double o = 0.0;
        for (std::size_t j = 0; j < T; ++j)
          o += std::exp(s[j] - m) / sum * v[(j * kv + g) * d + c];
        worst = std::max(worst, std::fabs(o - out[(i * heads + h) * d + c]));
      }
    }
  std::printf("banded sink attention max abs error %.3g\n", worst);
  Check(worst < 1e-5, "banded sink attention");
}

void TestSmallOps() {
  const float logits[8] = {0.5f, 2.0f, -1.0f, 2.0f, 1.5f, 3.0f, -4.0f, 1.5f};
  std::int32_t idx[4];
  float w[4];
  k::TopKSoftmax(logits, 8, 4, idx, w);
  Check(idx[0] == 5 && idx[1] == 1 && idx[2] == 3 && idx[3] == 4,
        "top-4 order with ties keeps the lower index first");
  const double denom = std::exp(0.0) + 2 * std::exp(-1.0) + std::exp(-1.5);
  Check(std::fabs(w[0] - 1.0 / denom) < 1e-6 && std::fabs(w[3] - std::exp(-1.5) / denom) < 1e-6,
        "top-4 softmax");
  const float h[4] = {9.0f, -2.0f, 8.0f, -9.0f};  // width 2: gate {9,-2}, linear {8,-9}
  float o[2];
  k::ClampedSwiglu(h, 1, 2, 1.702f, 7.0f, o);
  const double g0 = 7.0, l0 = 7.0, g1 = -2.0, l1 = -7.0;
  Check(std::fabs(o[0] - g0 / (1 + std::exp(-1.702 * g0)) * (l0 + 1)) < 1e-5,
        "swiglu clamps gate max and linear max");
  Check(std::fabs(o[1] - g1 / (1 + std::exp(-1.702 * g1)) * (l1 + 1)) < 1e-5,
        "swiglu clamps linear min, gate unbounded below");
  const float row[3] = {1.0f, 2.0f, 3.0f};
  float lp[3];
  k::LogSoftmax(row, 1, 3, lp);
  Check(std::fabs(std::exp(lp[0]) + std::exp(lp[1]) + std::exp(lp[2]) - 1.0) < 1e-6,
        "log softmax normalises");
  std::vector<float> x(640), scale(640, 1.0f), y(640);
  for (std::size_t i = 0; i < 640; ++i) x[i] = static_cast<float>(i % 7) - 3.0f;
  k::RmsNorm(x.data(), scale.data(), y.data(), 1, 640, 1e-5f);
  double ss = 0.0;
  for (const auto v : y) ss += static_cast<double>(v) * v;
  Check(std::fabs(ss / 640.0 - 1.0) < 1e-4, "rms norm");
}

void TestThreadPool() {
  pf::ThreadPool pool(5);
  for (std::size_t count : {0, 1, 3, 64, 1000}) {
    for (std::size_t grain : {1, 7, 64}) {
      std::vector<std::atomic<int>> hits(count);
      pool.For(count, grain, [&](std::size_t a, std::size_t b) {
        for (std::size_t i = a; i < b; ++i) ++hits[i];
      });
      bool once = true;
      for (auto& h : hits) once = once && h.load() == 1;
      Check(once, "thread pool covers each index once");
    }
  }
  bool threw = false;
  try {
    pool.For(100, 1, [](std::size_t a, std::size_t) {
      if (a == 37) throw std::runtime_error("x");
    });
  } catch (const std::runtime_error&) {
    threw = true;
  }
  Check(threw, "thread pool rethrows");
}

void TestSpans() {
  // "aé🙂" = bytes a | c3 a9 | f0 9f 99 82. Tokens split the emoji.
  const std::string text = "a\xC3\xA9\xF0\x9F\x99\x82 x";
  const auto points = pf::DecodeCodePoints(text);
  Check(points.values.size() == 5, "code points");
  std::vector<std::size_t> bs{0, 1, 3, 5, 7, 8}, be{1, 3, 5, 7, 8, 9};
  std::vector<std::size_t> cs, ce;
  pf::TokenCharRanges(points, bs, be, &cs, &ce);
  const std::vector<std::size_t> want_s{0, 1, 2, 2, 3, 4},
      want_e{1, 2, 3, 3, 4, 5};
  Check(cs == want_s && ce == want_e, "token char ranges split a code point");
  const auto trimmed =
      pf::TrimWhitespace({{1, 0, 5}, {2, 3, 4}}, pf::DecodeCodePoints(" ab 　"));
  Check(trimmed.size() == 1 && trimmed[0].start == 1 && trimmed[0].end == 3,
        "whitespace trim uses Python isspace");
  Check(pf::IsPythonSpace(0x85) && pf::IsPythonSpace(0x3000) &&
            !pf::IsPythonSpace(0x200B) && pf::IsPythonSpace(0x1F),
        "Python isspace set");
  Check(pf::LabelPlaceholder("private_person") == "<PRIVATE_PERSON>" &&
            pf::LabelPlaceholder("__a--b__") == "<A_B>" &&
            pf::LabelPlaceholder("--") == "<REDACTED>",
        "placeholders");
  const auto kept = pf::DiscardOverlappingByLabel(
      {{2, 5, 9}, {1, 0, 4}, {2, 4, 6}, {2, 4, 10}, {1, 3, 8}});
  const std::vector<pf::LabeledRange> want{{1, 0, 4}, {2, 4, 10}};
  Check(kept == want, "discard overlapping spans per label");
}

// ExpFast: relative error against exp in double over 2^24 points spread
// evenly over [-87.33, 88.72]; the edges; one call per value equal to the
// vector call (the same bits whatever the position in the vector); and the
// fast attention and SwiGLU kernels against the reference ones, with equal
// results for any thread count.
void TestExpFast() {
  constexpr double kLow = -87.33654, kHigh = 88.72283;
  constexpr std::size_t kPoints = std::size_t{1} << 24;
  std::vector<float> x(kPoints), y(kPoints);
  for (std::size_t i = 0; i < kPoints; ++i)
    x[i] = static_cast<float>(kLow + (kHigh - kLow) * (static_cast<double>(i) + 0.5) /
                                        static_cast<double>(kPoints));
  k::ExpFast(x.data(), y.data(), kPoints);
  double worst = 0.0, worst_at = 0.0;
  for (std::size_t i = 0; i < kPoints; ++i) {
    const double want = std::exp(static_cast<double>(x[i]));
    const double e = std::fabs(static_cast<double>(y[i]) - want) / want;
    if (e > worst) {
      worst = e;
      worst_at = x[i];
    }
  }
  std::printf("ExpFast max relative error %.3g (at x = %.6g) over %zu points\n", worst,
              worst_at, kPoints);
  Check(worst < 2.5e-7, "ExpFast: relative error below 2.5e-7 on [-87.33, 88.72]");
  bool same = true;
  for (std::size_t i = 0; i < kPoints; i += 4099)
    same = same && std::bit_cast<std::uint32_t>(k::ExpFast(x[i])) ==
                       std::bit_cast<std::uint32_t>(y[i]);
  // An odd length at an odd offset (vector body and scalar tail).
  std::vector<float> part(1001);
  k::ExpFast(x.data() + 3, part.data(), part.size());
  for (std::size_t i = 0; i < part.size(); ++i)
    same = same && std::bit_cast<std::uint32_t>(part[i]) == std::bit_cast<std::uint32_t>(y[i + 3]);
  Check(same, "ExpFast: one value at a time equals the vector call bit for bit");
  Check(k::ExpFast(0.0f) == 1.0f, "ExpFast(0) = 1");
  Check(k::ExpFast(-100.0f) == 0.0f && k::ExpFast(-std::numeric_limits<float>::infinity()) == 0.0f,
        "ExpFast below the normal range is 0");
  Check(std::isinf(k::ExpFast(89.0f)) && std::isinf(k::ExpFast(1e30f)),
        "ExpFast above the float range is +inf");
  Check(std::isnan(k::ExpFast(std::numeric_limits<float>::quiet_NaN())), "ExpFast keeps NaN");
  Check(std::isfinite(k::ExpFast(static_cast<float>(kHigh))) &&
            k::ExpFast(static_cast<float>(kLow)) > 0.0f,
        "ExpFast at the range edges");

  // Attention: fast against reference, and fast on 1 and 4 threads.
  const std::size_t T = 300, heads = 6, kv = 2, d = 16, left = 128, right = 128;
  std::mt19937 rng(5);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> q(T * heads * d), kk(T * kv * d), v(T * kv * d), sinks(heads);
  for (auto& a : q) a = normal(rng) * 2.0f;
  for (auto& a : kk) a = normal(rng) * 2.0f;
  for (auto& a : v) a = normal(rng);
  for (auto& a : sinks) a = normal(rng) * 2.0f;
  std::vector<float> ref(q.size()), fast1(q.size()), fast4(q.size());
  k::BandedSinkAttention(q.data(), kk.data(), v.data(), sinks.data(), T, heads, kv, d, left,
                         right, 0, T, ref.data());
  k::BandedSinkAttentionFast(q.data(), kk.data(), v.data(), sinks.data(), T, heads, kv, d,
                             left, right, 0, T, fast1.data());
  pf::ThreadPool pool(4);
  pool.For(T, 7, [&](std::size_t a, std::size_t b) {
    k::BandedSinkAttentionFast(q.data(), kk.data(), v.data(), sinks.data(), T, heads, kv, d,
                               left, right, a, b - a, fast4.data());
  });
  double att = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i)
    att = std::max(att, static_cast<double>(std::fabs(ref[i] - fast1[i])));
  std::printf("fast attention max abs difference to reference %.3g\n", att);
  Check(att < 1e-5, "fast attention within 1e-5 of the reference");
  Check(std::memcmp(fast1.data(), fast4.data(), fast1.size() * sizeof(float)) == 0,
        "fast attention: same bits on 1 and 4 threads");

  // SwiGLU: fast against reference over gates from -60 to 10.
  const std::size_t width = 640, rows = 4;
  std::vector<float> h(rows * 2 * width), sr(rows * width), sf(rows * width);
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t j = 0; j < width; ++j) {
      h[r * 2 * width + j] = -60.0f + 70.0f * static_cast<float>(j + r * 7) /
                                          static_cast<float>(width + 28);
      h[r * 2 * width + width + j] = normal(rng) * 4.0f;
    }
  k::ClampedSwiglu(h.data(), rows, width, 1.702f, 7.0f, sr.data());
  k::ClampedSwigluFast(h.data(), rows, width, 1.702f, 7.0f, sf.data());
  double sw = 0.0;
  for (std::size_t i = 0; i < sr.size(); ++i)
    sw = std::max(sw, std::fabs(static_cast<double>(sr[i]) - sf[i]) /
                          std::max(1e-30, std::fabs(static_cast<double>(sr[i]))));
  std::printf("fast swiglu max relative difference to reference %.3g\n", sw);
  Check(sw < 1e-6, "fast swiglu within 1e-6 relative of the reference");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s FIXTURES_DIR\n", argv[0]);
    return 2;
  }
  try {
    TestConfig(argv[1]);
    TestDecodingGoldens(argv[1]);
    TestGemm();
    TestRope();
    TestAttention();
    TestSmallOps();
    TestThreadPool();
    TestSpans();
    TestExpFast();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "unexpected exception: %s\n", e.what());
    return 1;
  }
  return pf::testing::Finish("privacy_filter.unit");
}
