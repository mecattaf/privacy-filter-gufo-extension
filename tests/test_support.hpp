// SPDX-License-Identifier: Apache-2.0
// Minimal check helpers shared by the privacy_filter test programs.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <stdexcept>
#include <string>

namespace privacy_filter::testing {

inline int& Failures() {
  static int failures = 0;
  return failures;
}

inline void Check(bool condition, const std::string& what) {
  if (!condition) {
    ++Failures();
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
  }
}

inline std::string ReadFile(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open " + path);
  return {std::istreambuf_iterator<char>(input), {}};
}

inline gufo::json::Value ReadJsonFile(const std::string& path) {
  return gufo::json::parse(ReadFile(path));
}

inline int Finish(const char* name) {
  if (Failures()) {
    std::fprintf(stderr, "%s: %d check(s) failed\n", name, Failures());
    return 1;
  }
  std::printf("%s: all checks passed\n", name);
  return 0;
}

}  // namespace privacy_filter::testing
