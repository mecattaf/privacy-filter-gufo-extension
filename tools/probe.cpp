// SPDX-License-Identifier: Apache-2.0
// Development probe: run the redaction pipeline outside the Gufo host, or
// time a backend.
//
//   privacy_filter_probe --model DIR [--threads N] [--window N]
//       [--backend cpu|npu-emulated|npu] [--number-format FORMAT]
//       [--text STRING | --jsonl FILE (one {"text": ...} per line)]
//       [--bench TOKENS [--repeat N] [--bench-batch N]]
//       [--bench-text FILE [--repeat N]] [--profile OUT.json]
//       [--pack KxGxD] [--no-epilogue] [--host-kernels reference|fast]
//       [--small-band-max-tokens N]
//
// --bench runs Redactor::LogProbs on TOKENS tokens (forward and log-softmax).
// --bench-text runs the whole Redactor (tokenize to spans and JSON) on the
// text in FILE. --profile writes per-run stage timers (profile.hpp), wall
// and process CPU seconds, and VmRSS/VmHWM/VmLck as JSON; run 0 is reported
// as warm-up. A checksum (FNV-1a over the log-probability bits, or over the
// result JSON) is printed with and without --profile; timers never change it.
//
// --bench-batch N runs N windows of TOKENS tokens (different offsets into
// the same text) through one Backend::ForwardBatch per run (raw logits, no
// log-softmax), checks once before timing that every window's logits equal
// its own Forward bit for bit, and reports N x TOKENS tokens per run.
//
// --backend npu opens the XDNA NPU (docs/HARDWARE.md) and is refused
// without one; npu-emulated runs the NPU host path with the format emulated
// on the CPU (FORMAT: fp32, q8, q8x2, bfp16; default bfp16). NPU backend
// options (NpuBackendOptions; tools and tests only, never the manifest):
// --pack the expert pack geometry (default 3x4x8; 1x1x1 is the 0.1.0
// layout, and the default for q8 and q8x2), --no-epilogue (packed outputs
// through the whole wide y), --host-kernels (default reference),
// --small-band-max-tokens (default 0, off).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/resource.h>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "privacy_filter/backend.hpp"
#include "privacy_filter/decoding.hpp"
#include "privacy_filter/profile.hpp"
#include "privacy_filter/model_files.hpp"
#include "privacy_filter/npu_plan.hpp"
#include "privacy_filter/redactor.hpp"
#include "privacy_filter/tokenizer.hpp"

namespace pf = privacy_filter;

namespace {

std::uint64_t Fnv(std::uint64_t h, const void* data, std::size_t n) {
  const auto* p = static_cast<const unsigned char*>(data);
  for (std::size_t i = 0; i < n; ++i)
    h = (h ^ p[i]) * 1099511628211ULL;
  return h;
}

std::string Hex(std::uint64_t v) {
  char buf[17];
  std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(v));
  return buf;
}

double CpuSeconds() {
  rusage u{};
  getrusage(RUSAGE_SELF, &u);
  return static_cast<double>(u.ru_utime.tv_sec + u.ru_stime.tv_sec) +
         1e-6 * static_cast<double>(u.ru_utime.tv_usec + u.ru_stime.tv_usec);
}

// VmRSS, VmHWM, VmLck of this process in kB.
gufo::json::Value VmStatus() {
  gufo::json::Value out = gufo::json::Value::object();
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line))
    for (const char* key : {"VmRSS", "VmHWM", "VmLck"})
      if (line.rfind(std::string(key) + ":", 0) == 0)
        out[std::string(key) + "_kb"] = static_cast<std::size_t>(
            std::strtoull(line.c_str() + std::strlen(key) + 1, nullptr, 10));
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, text, jsonl, backend_name = "cpu", format = "bfp16";
  std::string bench_text, profile_out, pack, host_kernels = "reference";
  std::size_t threads = 0, window = 4096, bench = 0, repeat = 3, bench_batch = 0;
  std::size_t small_band = 0;
  bool have_text = false, epilogue = true;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "%s needs a value\n", arg.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--model") model = next();
    else if (arg == "--threads") threads = std::stoul(next());
    else if (arg == "--window") window = std::stoul(next());
    else if (arg == "--text") { text = next(); have_text = true; }
    else if (arg == "--jsonl") jsonl = next();
    else if (arg == "--bench") bench = std::stoul(next());
    else if (arg == "--bench-text") bench_text = next();
    else if (arg == "--profile") profile_out = next();
    else if (arg == "--repeat") repeat = std::stoul(next());
    else if (arg == "--backend") backend_name = next();
    else if (arg == "--number-format") format = next();
    else if (arg == "--pack") pack = next();
    else if (arg == "--no-epilogue") epilogue = false;
    else if (arg == "--host-kernels") host_kernels = next();
    else if (arg == "--small-band-max-tokens") small_band = std::stoul(next());
    else if (arg == "--bench-batch") bench_batch = std::stoul(next());
    else {
      std::fprintf(stderr, "unknown argument %s\n", arg.c_str());
      return 2;
    }
  }
  if (model.empty()) {
    std::fprintf(stderr, "--model is required\n");
    return 2;
  }
  try {
    const auto t0 = std::chrono::steady_clock::now();
    const pf::ModelFiles files(model);
    const pf::Tokenizer tokenizer(files.directory());
    const auto labels = pf::BuildLabelSpace(files.config().labels);
    pf::StageProfile profile;
    pf::StageProfile* const profiling = profile_out.empty() ? nullptr : &profile;
    std::unique_ptr<pf::Backend> backend;
    if (backend_name == "cpu") {
      backend = pf::CreateCpuBackend(files, {.threads = threads, .max_window = window});
    } else if (backend_name == "npu" || backend_name == "npu-emulated") {
      const auto parsed = pf::ParseNpuNumberFormat(format);
      if (!parsed)
        throw std::invalid_argument("unknown number format " + format);
      if (backend_name == "npu" && !pf::NpuDevicePresent())
        throw std::invalid_argument("--backend npu: no AMD XDNA NPU on this machine");
      pf::NpuBackendOptions options;
      options.threads = threads;
      options.max_window = window;
      options.format = *parsed;
      options.device = backend_name == "npu";
      options.profile = profiling;
      if (!pack.empty()) {
        const auto g = pf::npu::ParsePackGeometry(pack);
        if (!g)
          throw std::invalid_argument("--pack: expected KxGxD (e.g. 3x4x8), got " + pack);
        options.pack = *g;
      } else if (*parsed == pf::NpuNumberFormat::kQ8 || *parsed == pf::NpuNumberFormat::kQ8x2) {
        options.pack = pf::npu::PackGeometry{};
      }
      options.epilogue = epilogue;
      const auto hk = pf::ParseNpuHostKernels(host_kernels);
      if (!hk)
        throw std::invalid_argument("--host-kernels must be reference or fast");
      options.host_kernels = *hk;
      options.small_band_max_tokens = small_band;
      backend = pf::CreateNpuBackend(files, options);
    } else {
      throw std::invalid_argument("--backend must be cpu, npu-emulated or npu");
    }
    pf::Redactor redactor(
        labels,
        pf::ReadViterbiCalibration(files.directory() / "viterbi_calibration.json"),
        tokenizer, *backend, window, 0, profiling);
    const double load = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "loaded in %.2f s\n", load);
    if (bench_batch && !bench)
      throw std::invalid_argument("--bench-batch needs --bench TOKENS");
    if (bench || !bench_text.empty()) {
      std::vector<std::int32_t> ids;
      std::string text_in;
      // --bench-batch: window i starts 7 i tokens into the repeated text.
      std::vector<std::vector<std::int32_t>> batch;
      if (bench) {
        // Token ids of a fixed English paragraph, repeated to `bench` tokens.
        const auto unit = tokenizer.EncodeIds(
            "Please send the signed lease to Daniel Okafor at 88 Harbour Road, "
            "Portsmouth PO1 3AB, or email d.okafor@example.net before 2027-02-01. ");
        const std::size_t need = bench + 7 * bench_batch;
        while (ids.size() < need)
          ids.insert(ids.end(), unit.begin(), unit.end());
        for (std::size_t i = 0; i < bench_batch; ++i)
          batch.emplace_back(ids.begin() + static_cast<std::ptrdiff_t>(7 * i),
                             ids.begin() + static_cast<std::ptrdiff_t>(7 * i + bench));
        ids.resize(bench);
      } else {
        std::ifstream in(bench_text, std::ios::binary);
        if (!in)
          throw std::invalid_argument("cannot read " + bench_text);
        text_in.assign(std::istreambuf_iterator<char>(in), {});
        ids = tokenizer.EncodeIds(text_in);
      }
      gufo::json::Value runs = gufo::json::Value::array();
      gufo::json::Value records = gufo::json::Value::array();
      std::uint64_t checksum = 1469598103934665603ULL;
      std::size_t tokens = ids.size();
      std::vector<std::span<const std::int32_t>> windows;
      std::vector<std::vector<float>> batch_logits;
      bool batch_equal = true;
      if (!batch.empty()) {
        for (const auto& w : batch)
          windows.emplace_back(w);
        tokens = bench * batch.size();
        // Once, untimed: the batch against one Forward per window.
        backend->ForwardBatch(windows, &batch_logits);
        for (std::size_t i = 0; i < batch.size(); ++i) {
          std::vector<float> one;
          backend->Forward(batch[i], &one);
          batch_equal = batch_equal && one.size() == batch_logits[i].size() &&
                        std::memcmp(one.data(), batch_logits[i].data(),
                                    one.size() * sizeof(float)) == 0;
        }
        std::fprintf(stderr, "batch of %zu windows equals %zu Forward calls: %s\n",
                     batch.size(), batch.size(), batch_equal ? "yes" : "NO");
        if (!batch_equal)
          throw std::runtime_error("ForwardBatch differs from Forward");
        profile.Reset();
      }
      for (std::size_t r = 0; r < repeat; ++r) {
        profile.Reset();
        const double cpu0 = CpuSeconds();
        const auto b = std::chrono::steady_clock::now();
        std::uint64_t sum = 1469598103934665603ULL;
        if (!batch.empty()) {
          backend->ForwardBatch(windows, &batch_logits);
          for (const auto& l : batch_logits)
            sum = Fnv(sum, l.data(), l.size() * sizeof(float));
        } else if (bench) {
          const auto lp = redactor.LogProbs(ids);
          sum = Fnv(sum, lp.data(), lp.size() * sizeof(float));
        } else {
          const std::string json = redactor.Redact(text_in, {}).dump();
          sum = Fnv(sum, json.data(), json.size());
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - b).count();
        const double cpu = CpuSeconds() - cpu0;
        if (r > 0 && sum != checksum)
          throw std::runtime_error("result changed between runs");
        checksum = sum;
        runs.push_back(s);
        std::fprintf(stderr, "run %zu: %zu tokens in %.3f s (%.0f tokens/s)\n", r,
                     tokens, s, tokens / s);
        if (profiling) {
          gufo::json::Value rec = gufo::json::Value::object();
          rec["run"] = r;
          rec["warmup"] = r == 0;
          rec["wall_seconds"] = s;
          rec["cpu_seconds"] = cpu;
          rec["vm"] = VmStatus();
          rec["profile"] = profile.ToJson();
          records.push_back(std::move(rec));
        }
      }
      gufo::json::Value out = gufo::json::Value::object();
      out["tokens"] = tokens;
      out["backend"] = std::string(backend->Name());
      out["window"] = window;
      out["threads"] = threads ? threads : std::min<std::size_t>(8, std::thread::hardware_concurrency());
      out["load_seconds"] = load;
      out["seconds"] = runs;
      out["checksum"] = Hex(checksum);
      if (!bench_text.empty())
        out["text_bytes"] = text_in.size();
      if (!batch.empty()) {
        out["batch"] = batch.size();
        out["batch_equals_forward"] = batch_equal;
      }
      if (backend_name != "cpu") {
        out["pack"] = pack.empty() ? std::string("default") : pack;
        out["epilogue"] = epilogue;
        out["host_kernels"] = host_kernels;
        out["small_band_max_tokens"] = small_band;
      }
      std::printf("%s\n", out.dump().c_str());
      if (profiling) {
        out["mode"] = bench ? "tokens" : "text";
        out["format"] = format;
        out["repeat"] = repeat;
        out["runs"] = std::move(records);
        std::ofstream file(profile_out);
        file << out.dump() << "\n";
        if (!file)
          throw std::runtime_error("cannot write " + profile_out);
      }
      return 0;
    }
    auto run = [&](const std::string& t) {
      std::printf("%s\n", redactor.Redact(t, {}).dump().c_str());
      std::fflush(stdout);
    };
    if (have_text) run(text);
    if (!jsonl.empty()) {
      std::ifstream input(jsonl);
      if (!input)
        throw std::invalid_argument("cannot read " + jsonl);
      std::string line;
      std::size_t number = 0;
      while (std::getline(input, line)) {
        ++number;
        if (line.empty())
          continue;
        // {"text": T}, or {"repeat": {"text": T, "count": N}} for T repeated
        // N times (the long-window case of the reference set).
        const auto item = gufo::json::parse(line);
        const auto* t = item.find("text");
        const auto* repeat = item.find("repeat");
        if (t && t->is_string()) {
          run(t->str());
        } else if (repeat && repeat->find("text") && repeat->find("text")->is_string() &&
                   repeat->member_size("count") > 0) {
          std::string expanded;
          for (std::size_t i = 0; i < repeat->member_size("count"); ++i)
            expanded += repeat->member_str("text");
          run(expanded);
        } else {
          throw std::invalid_argument(jsonl + " line " + std::to_string(number) +
                                      ": no \"text\" string and no \"repeat\" object");
        }
      }
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
