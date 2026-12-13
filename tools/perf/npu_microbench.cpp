// SPDX-License-Identifier: Apache-2.0
// Unit costs of Gufo's NPU matrix programs, without a model: BfpGemm and
// Q8Gemm through <gufo/ext/experimental/npu.hpp> on random BF16 matrices.
// Writes one JSON file. Development tool, not part of the module.
//
//   privacy_filter_npu_microbench --out FILE [--only bfp|q8|all] [--runs 20]
//       [--warmup 5] [--device 0] [--arena-mib 512] [--plan-only]
//
// --plan-only computes tiles and jobs for every case and opens no device.
// BfpGemm cases: (n, k) x rows x calls per Run, three layouts of the calls
// where they apply: "distinct" (one matrix per call, uploaded back to back),
// "same" (every call on one matrix) and "stride" (distinct matrices at a
// constant arena stride, which BfpGemm batches into one job when n is 1024).
// Q8Gemm cases: (n, codes) x rows x calls, one fixed call list per case, so
// one instruction buffer is created per case; ENOSPC from the driver ends the
// run cleanly with the results so far and exit status 3.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <gufo/ext/experimental/npu.hpp>
#include <memory>
#include <string>
#include <vector>

#include "privacy_filter/npu_plan.hpp"

namespace {

namespace gnpu = gufo::npu;
namespace pf = privacy_filter::npu;
using Clock = std::chrono::steady_clock;

struct Options {
  std::string out;
  std::string only = "all";
  int runs = 20;
  int warmup = 5;
  unsigned device = 0;
  std::uint64_t arena_mib = 512;
  bool plan_only = false;
};

std::uint64_t g_state = 0x9e3779b97f4a7c15ull;
std::uint32_t Next() {
  g_state ^= g_state << 13;
  g_state ^= g_state >> 7;
  g_state ^= g_state << 17;
  return static_cast<std::uint32_t>(g_state >> 16);
}
float Uniform() { return static_cast<float>(Next() & 0xffffff) / 8388608.0f - 1.0f; }

std::vector<std::uint16_t> RandomBf16(std::size_t count) {
  std::vector<std::uint16_t> v(count);
  for (auto& e : v) {
    const float f = Uniform() * 0.5f;
    std::uint32_t bits;
    std::memcpy(&bits, &f, 4);
    e = static_cast<std::uint16_t>(bits >> 16);
  }
  return v;
}

double Median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size() / 2];
}

std::string Num(double v) {
  char buf[64];
  std::snprintf(buf, sizeof buf, "%.4f", v);
  return buf;
}
std::string Esc(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\')
      o += '\\';
    o += (c == '\n') ? ' ' : c;
  }
  return o;
}

// All results so far; rewritten after every case so a hang or a driver error
// keeps what was measured.
struct Report {
  std::string path;
  std::vector<std::string> bfp, q8;
  std::string error;
  bool plan_only = false;
  void Write() const {
    if (path.empty())
      return;
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) {
      std::fprintf(stderr, "cannot write %s\n", path.c_str());
      return;
    }
    std::fprintf(f, "{\n \"tool\": \"privacy_filter_npu_microbench\",\n \"plan_only\": %s,\n",
                 plan_only ? "true" : "false");
    std::fprintf(f, " \"error\": \"%s\",\n \"bfpgemm\": [", Esc(error).c_str());
    for (std::size_t i = 0; i < bfp.size(); ++i)
      std::fprintf(f, "%s\n  %s", i ? "," : "", bfp[i].c_str());
    std::fprintf(f, "\n ],\n \"q8gemm\": [");
    for (std::size_t i = 0; i < q8.size(); ++i)
      std::fprintf(f, "%s\n  %s", i ? "," : "", q8[i].c_str());
    std::fprintf(f, "\n ]\n}\n");
    std::fclose(f);
  }
};

bool IsEnospc(const std::string& what) {
  return what.find("ENOSPC") != std::string::npos ||
         what.find("No space left") != std::string::npos ||
         what.find("os error 28") != std::string::npos || what.find("errno 28") != std::string::npos ||
         what.find("code 28") != std::string::npos;
}

// ------------------------------------------------------------ BfpGemm

struct BfpShape {
  int n, k;
};
constexpr BfpShape kBfpShapes[] = {{1024, 1024}, {2048, 1024}, {1024, 2048}, {5120, 2048}, {5120, 4096}};
constexpr int kBfpRows[] = {8, 128, 512, 1536};
constexpr int kBfpCalls[] = {1, 8, 32};

void BfpCases(const Options& opt, Report& report, gnpu::Device* device) {
  const std::uint64_t arena_cap = opt.arena_mib << 20;
  for (const BfpShape sh : kBfpShapes) {
    const std::uint64_t mat_bytes = pf::BfpArenaBytes(sh.n, sh.k);
    const std::uint64_t mat_words = mat_bytes / 4;
    const int matrices =
        static_cast<int>(std::min<std::uint64_t>(32, std::max<std::uint64_t>(1, arena_cap / mat_bytes)));
    const bool one_group = sh.n == 1024;
    std::fprintf(stderr, "bfpgemm n=%d k=%d: %d matrices of %.2f MiB\n", sh.n, sh.k, matrices,
                 mat_bytes / 1048576.0);
    gnpu::BfpGemm gemm;
    std::vector<int> ids;
    if (!opt.plan_only) {
      gemm = gnpu::BfpGemm::Open(*device, gnpu::FindDesign("bfpgemm"),
                                 static_cast<std::size_t>(mat_bytes) * matrices);
      const auto w = RandomBf16(static_cast<std::size_t>(sh.n) * sh.k);
      for (int m = 0; m < matrices; ++m)
        ids.push_back(gemm.UploadBf16(sh.n, sh.k, w));
    }
    pf::BfpModeTracker tracker;  // the program state of this instance
    struct Layout {
      const char* name;
      bool same;
    };
    std::vector<Layout> layouts;
    if (one_group) {
      layouts.push_back({"same", true});
      layouts.push_back({"stride", false});
    } else {
      layouts.push_back({"distinct", false});
    }
    for (const int rows : kBfpRows) {
      for (const int ncalls : kBfpCalls) {
        for (const Layout lay : layouts) {
          std::vector<pf::PlannedCall> planned;
          std::vector<int> call_matrix;
          for (int c = 0; c < ncalls; ++c) {
            const int m = lay.same ? 0 : c % matrices;
            call_matrix.push_back(m);
            planned.push_back({{sh.n, sh.k}, rows, mat_words * static_cast<std::uint64_t>(m)});
          }
          // The stride of "stride" is one matrix: at most 2^20 words for every
          // 1,024-output shape listed here (294,912 and 589,824 words).
          const bool stride_ok = mat_words <= pf::kBfpMaxBatchStrideWords;
          std::vector<double> warm_ms, ms;
          int band = 0;
          pf::RunPlan plan;
          std::string err;
          if (!opt.plan_only) {
            std::vector<float> x(static_cast<std::size_t>(ncalls) * rows * sh.k),
                y(static_cast<std::size_t>(ncalls) * rows * sh.n);
            for (std::size_t i = 0; i < x.size(); ++i)
              x[i] = (i % 97) * 0.01f - 0.4f;
            std::vector<gnpu::BfpGemm::Call> calls;
            for (int c = 0; c < ncalls; ++c)
              calls.push_back({ids[static_cast<std::size_t>(call_matrix[static_cast<std::size_t>(c)])],
                               x.data() + static_cast<std::size_t>(c) * rows * sh.k, rows,
                               y.data() + static_cast<std::size_t>(c) * rows * sh.n});
            try {
              for (int r = 0; r < opt.warmup + opt.runs; ++r) {
                band = tracker.Choose(rows);
                const auto t0 = Clock::now();
                gemm.Run(calls);
                const double t =
                    std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                (r < opt.warmup ? warm_ms : ms).push_back(t);
              }
            } catch (const std::exception& e) {
              err = e.what();
            }
          } else {
            for (int r = 0; r < opt.warmup; ++r)
              band = tracker.Choose(rows);
          }
          plan = pf::PlanBfpRun(planned, band);
          const double med = Median(ms);
          std::string j = "{\"n\": " + std::to_string(sh.n) + ", \"k\": " + std::to_string(sh.k) +
                          ", \"rows\": " + std::to_string(rows) + ", \"calls\": " + std::to_string(ncalls) +
                          ", \"layout\": \"" + lay.name + "\", \"matrices\": " +
                          std::to_string(lay.same ? 1 : std::min(ncalls, matrices)) +
                          ", \"stride_words\": " +
                          std::to_string(lay.same ? 0 : mat_words) + ", \"stride_batchable\": " +
                          (stride_ok ? "true" : "false") + ", \"band\": " + std::to_string(band) +
                          ", \"program\": \"" + (band == 128 ? "bfpgemm_s" : "bfpgemm") +
                          "\", \"tiles\": " + std::to_string(plan.tiles) + ", \"jobs\": " +
                          std::to_string(plan.jobs) + ", \"dispatches\": " +
                          std::to_string(plan.dispatches) + ", \"median_ms\": " + Num(med) +
                          ", \"us_per_tile\": " +
                          Num(plan.tiles ? med * 1000.0 / static_cast<double>(plan.tiles) : 0.0) +
                          ", \"runs\": " + std::to_string(ms.size()) + ", \"warmup_ms\": [";
          for (std::size_t i = 0; i < warm_ms.size(); ++i)
            j += (i ? ", " : "") + Num(warm_ms[i]);
          j += "], \"min_ms\": " + Num(ms.empty() ? 0.0 : *std::min_element(ms.begin(), ms.end())) +
               ", \"max_ms\": " + Num(ms.empty() ? 0.0 : *std::max_element(ms.begin(), ms.end())) +
               ", \"error\": \"" + Esc(err) + "\"}";
          report.bfp.push_back(j);
          report.Write();
          std::fprintf(stderr, "  rows=%d calls=%d %s: band %d tiles %llu median %.3f ms%s\n", rows,
                       ncalls, lay.name, band, static_cast<unsigned long long>(plan.tiles), med,
                       err.empty() ? "" : " ERROR");
          if (!err.empty()) {
            report.error = "bfpgemm n=" + std::to_string(sh.n) + " k=" + std::to_string(sh.k) + ": " + err;
            report.Write();
            throw std::runtime_error(report.error);
          }
        }
      }
    }
  }
}

// ------------------------------------------------------------- Q8Gemm

struct Q8Shape {
  int n, codes;
};
constexpr Q8Shape kQ8Shapes[] = {{1280, 640}, {1280, 1280}, {640, 640}, {640, 1280}};
constexpr int kQ8Rows[] = {8, 16, 64};
constexpr int kQ8Calls[] = {1, 32, 128};

struct Enospc : std::runtime_error {
  using std::runtime_error::runtime_error;
};

void Q8Cases(const Options& opt, Report& report, gnpu::Device* device) {
  const std::uint64_t arena_cap = opt.arena_mib << 20;
  for (const Q8Shape sh : kQ8Shapes) {
    const std::uint64_t mat_bytes = pf::Q8ArenaBytes(sh.n, sh.codes);
    const int matrices =
        static_cast<int>(std::min<std::uint64_t>(128, std::max<std::uint64_t>(1, arena_cap / mat_bytes)));
    std::fprintf(stderr, "q8gemm n=%d codes=%d: %d matrices of %.2f MiB\n", sh.n, sh.codes, matrices,
                 mat_bytes / 1048576.0);
    gnpu::Q8Gemm gemm;
    std::vector<int> ids;
    if (!opt.plan_only) {
      std::vector<std::int8_t> codes(static_cast<std::size_t>(sh.n) * sh.codes);
      std::vector<float> scales(static_cast<std::size_t>(sh.n) * sh.codes / 32);
      for (auto& c : codes)
        c = static_cast<std::int8_t>(static_cast<int>(Next() % 255) - 127);
      for (auto& s : scales)
        s = 0.002f + 0.001f * (Uniform() + 1.0f);
      try {
        gemm = gnpu::Q8Gemm::Open(*device, gnpu::FindDesign("q8gemm"),
                                  static_cast<std::size_t>(mat_bytes) * matrices + 4096);
        for (int m = 0; m < matrices; ++m)
          ids.push_back(gemm.Upload(sh.n, sh.codes, codes, scales));
      } catch (const std::exception& e) {
        report.error = std::string("q8gemm setup: ") + e.what();
        report.Write();
        throw;
      }
    }
    for (const int rows : kQ8Rows) {
      for (const int ncalls : kQ8Calls) {
        std::vector<pf::PlannedCall> planned;
        for (int c = 0; c < ncalls; ++c)
          planned.push_back({{sh.n, sh.codes}, rows, 0});
        const pf::RunPlan plan = pf::PlanQ8Run(planned);
        std::vector<double> warm_ms, ms;
        std::string err;
        bool enospc = false;
        if (!opt.plan_only) {
          std::vector<float> x(static_cast<std::size_t>(ncalls) * rows * sh.codes),
              y(static_cast<std::size_t>(ncalls) * rows * sh.n);
          for (std::size_t i = 0; i < x.size(); ++i)
            x[i] = (i % 89) * 0.01f - 0.4f;
          // ONE fixed call list for the whole case: one instruction buffer.
          std::vector<gnpu::Q8Gemm::Call> calls;
          for (int c = 0; c < ncalls; ++c)
            calls.push_back({ids[static_cast<std::size_t>(c % matrices)],
                             x.data() + static_cast<std::size_t>(c) * rows * sh.codes, rows,
                             y.data() + static_cast<std::size_t>(c) * rows * sh.n});
          try {
            for (int r = 0; r < opt.warmup + opt.runs; ++r) {
              const auto t0 = Clock::now();
              gemm.Run(calls);
              const double t = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
              (r < opt.warmup ? warm_ms : ms).push_back(t);
            }
          } catch (const std::exception& e) {
            err = e.what();
            enospc = IsEnospc(err);
          }
        }
        const double med = Median(ms);
        std::string j = "{\"n\": " + std::to_string(sh.n) + ", \"codes\": " + std::to_string(sh.codes) +
                        ", \"rows\": " + std::to_string(rows) + ", \"calls\": " + std::to_string(ncalls) +
                        ", \"jobs\": " + std::to_string(plan.jobs) + ", \"dispatches\": " +
                        std::to_string(plan.dispatches) + ", \"median_ms\": " + Num(med) +
                        ", \"us_per_job\": " + Num(plan.jobs ? med * 1000.0 / plan.jobs : 0.0) +
                        ", \"first_run_ms\": " + Num(warm_ms.empty() ? 0.0 : warm_ms.front()) +
                        ", \"runs\": " + std::to_string(ms.size()) + ", \"enospc\": " +
                        (enospc ? "true" : "false") + ", \"error\": \"" + Esc(err) + "\"}";
        report.q8.push_back(j);
        report.Write();
        std::fprintf(stderr, "  rows=%d calls=%d: jobs %d median %.3f ms%s\n", rows, ncalls, plan.jobs, med,
                     err.empty() ? "" : " ERROR");
        if (!err.empty()) {
          report.error = "q8gemm n=" + std::to_string(sh.n) + " codes=" + std::to_string(sh.codes) +
                         " rows=" + std::to_string(rows) + " calls=" + std::to_string(ncalls) + ": " + err;
          report.Write();
          if (enospc)
            throw Enospc("instruction-buffer allocation refused (ENOSPC): " + err);
          throw std::runtime_error(report.error);
        }
      }
    }
  }
}

void Usage() {
  std::fputs(
      "usage: privacy_filter_npu_microbench --out FILE [--only bfp|q8|all] [--runs 20]\n"
      "         [--warmup 5] [--device 0] [--arena-mib 512] [--plan-only]\n"
      "Unit costs of BfpGemm and Q8Gemm on random matrices; needs no model.\n"
      "--plan-only computes tiles and jobs and opens no device.\n",
      stderr);
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&]() -> const char* {
      if (i + 1 >= argc) {
        Usage();
        std::exit(64);
      }
      return argv[++i];
    };
    if (a == "--out")
      opt.out = value();
    else if (a == "--only")
      opt.only = value();
    else if (a == "--runs")
      opt.runs = std::atoi(value());
    else if (a == "--warmup")
      opt.warmup = std::atoi(value());
    else if (a == "--device")
      opt.device = static_cast<unsigned>(std::atoi(value()));
    else if (a == "--arena-mib")
      opt.arena_mib = std::min<std::uint64_t>(512, std::strtoull(value(), nullptr, 10));
    else if (a == "--plan-only")
      opt.plan_only = true;
    else {
      Usage();
      return a == "--help" || a == "-h" ? 0 : 64;
    }
  }
  if (opt.out.empty() || (opt.only != "all" && opt.only != "bfp" && opt.only != "q8") || opt.runs < 1 ||
      opt.warmup < 0 || opt.arena_mib < 8) {
    Usage();
    return 64;
  }
  Report report;
  report.path = opt.out;
  report.plan_only = opt.plan_only;
  report.Write();
  try {
    gnpu::Device device;
    if (!opt.plan_only)
      device = gnpu::Device::Open(opt.device);
    if (opt.only != "q8")
      BfpCases(opt, report, &device);
    if (opt.only != "bfp")
      Q8Cases(opt, report, &device);
  } catch (const Enospc& e) {
    std::fprintf(stderr,
                 "\nQ8Gemm stopped: %s\nThe instruction-buffer cache of Q8Gemm has no bound (draft issue A); "
                 "results so far are in %s.\n",
                 e.what(), opt.out.c_str());
    return 3;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "\nstopped: %s\nresults so far are in %s\n", e.what(), opt.out.c_str());
    if (report.error.empty()) {
      report.error = e.what();
      report.Write();
    }
    return 2;
  }
  report.Write();
  return 0;
}
