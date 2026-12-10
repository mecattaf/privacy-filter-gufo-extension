// SPDX-License-Identifier: Apache-2.0
// Development probe: run the redaction pipeline outside the Gufo host, or
// time a backend.
//
//   privacy_filter_probe --model DIR [--threads N] [--window N]
//       [--backend cpu|npu-emulated|npu] [--number-format FORMAT]
//       [--text STRING | --jsonl FILE (one {"text": ...} per line)]
//       [--bench TOKENS [--repeat N]]
//
// --backend npu opens the XDNA NPU (docs/HARDWARE.md) and is refused
// without one; npu-emulated runs the NPU host path with the format emulated
// on the CPU (FORMAT: fp32, q8, q8x2, bfp16; default bfp16).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "privacy_filter/backend.hpp"
#include "privacy_filter/decoding.hpp"
#include "privacy_filter/model_files.hpp"
#include "privacy_filter/redactor.hpp"
#include "privacy_filter/tokenizer.hpp"

namespace pf = privacy_filter;

int main(int argc, char** argv) {
  std::string model, text, jsonl, backend_name = "cpu", format = "bfp16";
  std::size_t threads = 0, window = 4096, bench = 0, repeat = 3;
  bool have_text = false;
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
    else if (arg == "--repeat") repeat = std::stoul(next());
    else if (arg == "--backend") backend_name = next();
    else if (arg == "--number-format") format = next();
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
    std::unique_ptr<pf::Backend> backend;
    if (backend_name == "cpu") {
      backend = pf::CreateCpuBackend(files, {.threads = threads, .max_window = window});
    } else if (backend_name == "npu" || backend_name == "npu-emulated") {
      const auto parsed = pf::ParseNpuNumberFormat(format);
      if (!parsed)
        throw std::invalid_argument("unknown number format " + format);
      if (backend_name == "npu" && !pf::NpuDevicePresent())
        throw std::invalid_argument("--backend npu: no AMD XDNA NPU on this machine");
      backend = pf::CreateNpuBackend(
          files, {.threads = threads, .max_window = window, .format = *parsed,
                  .device = backend_name == "npu"});
    } else {
      throw std::invalid_argument("--backend must be cpu, npu-emulated or npu");
    }
    pf::Redactor redactor(
        labels,
        pf::ReadViterbiCalibration(files.directory() / "viterbi_calibration.json"),
        tokenizer, *backend, window, 0);
    const double load = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "loaded in %.2f s\n", load);
    if (bench) {
      // Token ids of a fixed English paragraph, repeated to `bench` tokens.
      const auto unit = tokenizer.EncodeIds(
          "Please send the signed lease to Daniel Okafor at 88 Harbour Road, "
          "Portsmouth PO1 3AB, or email d.okafor@example.net before 2027-02-01. ");
      std::vector<std::int32_t> ids;
      while (ids.size() < bench)
        ids.insert(ids.end(), unit.begin(), unit.end());
      ids.resize(bench);
      gufo::json::Value runs = gufo::json::Value::array();
      for (std::size_t r = 0; r < repeat; ++r) {
        const auto b = std::chrono::steady_clock::now();
        const auto lp = redactor.LogProbs(ids);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - b).count();
        runs.push_back(s);
        std::fprintf(stderr, "run %zu: %zu tokens in %.3f s (%.0f tokens/s)\n", r,
                     ids.size(), s, ids.size() / s);
      }
      gufo::json::Value out = gufo::json::Value::object();
      out["tokens"] = ids.size();
      out["backend"] = std::string(backend->Name());
      out["window"] = window;
      out["threads"] = threads ? threads : std::min<std::size_t>(8, std::thread::hardware_concurrency());
      out["load_seconds"] = load;
      out["seconds"] = std::move(runs);
      std::printf("%s\n", out.dump().c_str());
      return 0;
    }
    auto run = [&](const std::string& t) {
      std::printf("%s\n", redactor.Redact(t, {}).dump().c_str());
    };
    if (have_text) run(text);
    if (!jsonl.empty()) {
      std::ifstream input(jsonl);
      std::string line;
      while (std::getline(input, line))
        if (!line.empty())
          run(gufo::json::parse(line).find("text")->str());
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
