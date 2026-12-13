// SPDX-License-Identifier: Apache-2.0
// The model's tokenizer.json through the Rust bridge against tiktoken
// o200k_base (ids) and opf's character offsets, on the corpus captured by
// tools/reference/capture_reference.py. Needs GUFO_PRIVACY_FILTER_MODEL.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "privacy_filter/decoding.hpp"
#include "privacy_filter/tokenizer.hpp"
#include "test_support.hpp"

namespace pf = privacy_filter;
using pf::testing::Check;

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s tokenizer-golden.json\n", argv[0]);
    return 2;
  }
  const char* model = std::getenv("GUFO_PRIVACY_FILTER_MODEL");
  if (!model || !*model) {
    std::printf("set GUFO_PRIVACY_FILTER_MODEL to the model directory\n");
    return 77;
  }
  try {
    const pf::Tokenizer tokenizer(model);
    const auto golden = pf::testing::ReadJsonFile(argv[1]);
    std::size_t strings = 0, tokens = 0, id_mismatch = 0, offset_mismatch = 0;
    for (const auto& item : golden.find("strings")->items()) {
      const std::string text = item.find("text")->str();
      std::vector<std::int32_t> want;
      for (const auto& v : item.find("ids")->items())
        want.push_back(static_cast<std::int32_t>(v.as_double()));
      const auto encoding = tokenizer.Encode(text);
      ++strings;
      tokens += want.size();
      if (encoding.ids != want) {
        ++id_mismatch;
        if (id_mismatch <= 3)
          std::fprintf(stderr, "ids differ for string %zu\n", strings - 1);
        continue;
      }
      Check(encoding.round_trips, "token bytes spell the input");
      std::vector<std::size_t> starts, ends;
      if (!encoding.ids.empty())
        pf::TokenCharRanges(pf::DecodeCodePoints(encoding.decoded),
                            encoding.byte_starts, encoding.byte_ends, &starts,
                            &ends);
      std::vector<std::size_t> want_s, want_e;
      for (const auto& v : item.find("char_starts")->items())
        want_s.push_back(v.as_size());
      for (const auto& v : item.find("char_ends")->items())
        want_e.push_back(v.as_size());
      if (starts != want_s || ends != want_e)
        ++offset_mismatch;
    }
    std::printf(
        "{\"strings\": %zu, \"tokens\": %zu, \"id_mismatches\": %zu, "
        "\"offset_mismatches\": %zu}\n",
        strings, tokens, id_mismatch, offset_mismatch);
    Check(strings >= 500, "corpus size");
    Check(id_mismatch == 0, "ids equal tiktoken o200k_base");
    Check(offset_mismatch == 0, "character offsets equal opf");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "unexpected exception: %s\n", e.what());
    return 1;
  }
  return pf::testing::Finish("privacy_filter.tokenizer");
}
