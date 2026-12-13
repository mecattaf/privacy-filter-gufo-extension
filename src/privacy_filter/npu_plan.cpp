// SPDX-License-Identifier: Apache-2.0
// Plan arithmetic; see npu_plan.hpp. Line numbers refer to Gufo v0.41.0
// (06aea4c2) src/platform/npu/bfp_gemm.cpp and q8_gemm.cpp.
#include "npu_plan.hpp"

#include <algorithm>
#include <charconv>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>

namespace privacy_filter::npu {
namespace {

using gufo::json::Value;

// bfp_gemm.cpp:37-48.
constexpr int kBfpGroup = 1024, kBfpKc = 512, kBfpKb = 64;
constexpr int kBfpMaxRepeat = 64, kBfpMaxWrap = 1023;
constexpr std::uint64_t kBfpTileWords = 2304;
constexpr std::uint64_t kBfpABytes = ProgramLimits::kBfpStagingA;
constexpr std::uint64_t kBfpCBytes = ProgramLimits::kBfpStagingC;

// q8_gemm.cpp:27-34.
constexpr int kQ8Streams = 16, kQ8Rec = 4352;
constexpr int kQ8MaxA = 8, kQ8MaxTiles = 32, kQ8MaxParts = 64, kQ8MaxChunks = 4;
constexpr int kQ8MaxPartTiles = kQ8MaxTiles / 2;
constexpr std::uint64_t kQ8RecWords = kQ8Rec / 4, kQ8OutWords = 128;
constexpr std::uint64_t kQ8ABytes = ProgramLimits::kQ8StagingA;
constexpr std::uint64_t kQ8CBytes = ProgramLimits::kQ8StagingC;

std::uint64_t Product(const Value& shape) {
  std::uint64_t n = 1;
  for (const auto& d : shape.items())
    n *= static_cast<std::uint64_t>(d.as_size());
  return n;
}

std::vector<std::uint64_t> Shape(const Value& header, const std::string& name) {
  const Value* tensor = header.find(name);
  if (!tensor)
    throw std::invalid_argument("safetensors header lacks " + name);
  std::vector<std::uint64_t> out;
  for (const auto& d : tensor->find("shape")->items())
    out.push_back(static_cast<std::uint64_t>(d.as_size()));
  return out;
}

// bfp_gemm.cpp:116-122 (Shape, Words).
struct BfpMatrix {
  int n, k, kp, groups;
  std::uint64_t b_words;
};
BfpMatrix BfpShapeOf(const MatrixShape& m, std::uint64_t offset) {
  return BfpMatrix{m.n, m.k, (m.k + kBfpKc - 1) / kBfpKc * kBfpKc,
                   (m.n + kBfpGroup - 1) / kBfpGroup, offset};
}
std::uint64_t BfpWords(const BfpMatrix& m) {
  return std::uint64_t(m.groups) * 8 * std::uint64_t(m.kp / kBfpKb) * kBfpTileWords;
}

// q8_gemm.cpp:36-47 (Part) and :97-117 (its parameters in Upload).
struct Q8Part {
  int k0, k, kp, kc, nt, count;
  [[nodiscard]] int Sets() const { return kQ8Streams / kp; }
  [[nodiscard]] int Records() const { return 2 * kc * nt; }
  [[nodiscard]] std::uint64_t Bytes() const {
    return std::uint64_t(kQ8Streams) * count * Records() * kQ8Rec;
  }
};
std::vector<Q8Part> Q8Parts(int n, int k) {
  if (n <= 0 || k <= 0 || k % 32)
    throw std::invalid_argument("Q8 matrix: k must be a positive multiple of 32");
  std::vector<Q8Part> parts;
  const int group_codes = kQ8Streams * kQ8MaxChunks * 512;
  for (int k0 = 0; k0 < k; k0 += group_codes) {
    Q8Part p{};
    p.k0 = k0;
    p.k = std::min(group_codes, k - k0);
    const int chunks = (p.k + 511) / 512;
    p.kp = 1;
    while ((chunks + p.kp - 1) / p.kp > kQ8MaxChunks)
      p.kp *= 2;
    p.kc = (chunks + p.kp - 1) / p.kp;
    const int per_tile = 2 * p.Sets() * 8;
    const int tiles = (n + per_tile - 1) / per_tile;
    p.count = (tiles + kQ8MaxPartTiles - 1) / kQ8MaxPartTiles;
    p.nt = (tiles + p.count - 1) / p.count;
    for (int cnt = p.count + 1; cnt <= std::min(kQ8MaxParts, tiles); ++cnt) {
      const int t = (tiles + cnt - 1) / cnt;
      if (cnt * t < p.count * p.nt)
        p.count = cnt, p.nt = t;
    }
    if (p.count > kQ8MaxParts)
      throw std::invalid_argument("Q8 matrix: too many outputs");
    parts.push_back(p);
  }
  return parts;
}

int Planes(Format format) { return format == Format::kQ8x2 ? 2 : 1; }

Program ProgramOf(Format format) {
  switch (format) {
    case Format::kBfp16:
      return Program::kBfp;
    case Format::kQ8:
    case Format::kQ8x2:
      return Program::kQ8;
    case Format::kFp32:
      break;
  }
  throw std::invalid_argument("fp32 has no NPU program");
}

// The matrix as the program sees it: Q8 doubles the code count per plane.
MatrixShape ProgramShape(const MatrixShape& m, Format format) {
  if (format == Format::kQ8 || format == Format::kQ8x2)
    return MatrixShape{m.n, Q8Codes(m.k, Planes(format))};
  return m;
}

std::uint64_t ArenaBytesOf(const MatrixShape& m, Format format) {
  const MatrixShape p = ProgramShape(m, format);
  return ProgramOf(format) == Program::kBfp ? BfpArenaBytes(p.n, p.k)
                                            : Q8ArenaBytes(p.n, p.k);
}

void Merge(RunPlan& run, ForwardPlan* out, bool expert) {
  out->runs += 1;
  out->dispatches += run.dispatches;
  out->jobs += run.jobs;
  out->tiles += run.tiles;
  out->bands += run.bands;
  out->computed_rows += run.computed_rows;
  out->useful_rows += run.useful_rows;
  out->calls += run.calls;
  out->max_calls_per_dispatch =
      std::max(out->max_calls_per_dispatch, run.max_calls_per_dispatch);
  if (expert) {
    out->expert_runs += 1;
    out->expert_dispatches += run.dispatches;
  }
}

}  // namespace

std::string ReadSafetensorsHeader(const std::filesystem::path& file) {
  std::ifstream in(file, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot open " + file.string());
  unsigned char size[8];
  in.read(reinterpret_cast<char*>(size), 8);
  std::uint64_t n = 0;
  for (int i = 7; i >= 0; --i)
    n = (n << 8) | size[i];
  if (!in || n == 0 || n > (std::uint64_t(100) << 20))
    throw std::runtime_error("bad safetensors header length in " + file.string());
  std::string header(static_cast<std::size_t>(n), '\0');
  in.read(header.data(), static_cast<std::streamsize>(n));
  if (!in)
    throw std::runtime_error("short safetensors header in " + file.string());
  return header;
}

ModelShapes ShapesFromHeader(const Value& header) {
  ModelShapes s;
  for (const auto& [name, tensor] : header.members()) {
    if (name == "__metadata__")
      continue;
    s.total_parameters += Product(*tensor.find("shape"));
  }
  while (header.find("model.layers." + std::to_string(s.layers) +
                     ".mlp.experts.gate_up_proj"))
    ++s.layers;
  if (s.layers == 0)
    throw std::invalid_argument("safetensors header has no expert layers");
  const auto embed = Shape(header, "model.embed_tokens.weight");
  const auto score = Shape(header, "score.weight");
  s.vocab = static_cast<int>(embed.at(0));
  s.hidden = static_cast<int>(embed.at(1));
  s.labels = static_cast<int>(score.at(0));
  for (int l = 0; l < s.layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    const auto gu = Shape(header, p + "mlp.experts.gate_up_proj");
    const auto down = Shape(header, p + "mlp.experts.down_proj");
    const auto q = Shape(header, p + "self_attn.q_proj.weight");
    const auto k = Shape(header, p + "self_attn.k_proj.weight");
    const auto v = Shape(header, p + "self_attn.v_proj.weight");
    const auto o = Shape(header, p + "self_attn.o_proj.weight");
    if (gu.size() != 3 || down.size() != 3 || gu[1] != std::uint64_t(s.hidden) ||
        gu[2] % 2 || down[0] != gu[0] || down[1] != gu[2] / 2 ||
        down[2] != std::uint64_t(s.hidden) || q[1] != std::uint64_t(s.hidden) ||
        k != v || o[0] != std::uint64_t(s.hidden) || o[1] != q[0])
      throw std::invalid_argument("inconsistent shapes in layer " + std::to_string(l));
    if (l == 0) {
      s.experts = static_cast<int>(gu[0]);
      s.intermediate = static_cast<int>(gu[2] / 2);
      s.q_out = static_cast<int>(q[0]);
      s.kv_out = static_cast<int>(k[0]);
    } else if (gu[0] != std::uint64_t(s.experts) ||
               gu[2] != std::uint64_t(2 * s.intermediate) ||
               q[0] != std::uint64_t(s.q_out) || k[0] != std::uint64_t(s.kv_out)) {
      throw std::invalid_argument("layers differ in shape");
    }
    s.expert_parameters += gu[0] * gu[1] * gu[2] + down[0] * down[1] * down[2];
    s.dense_parameters += q[0] * q[1] + 2 * k[0] * k[1] + o[0] * o[1];
  }
  return s;
}

std::vector<MatrixShape> LayerMatrices(const ModelShapes& s) {
  std::vector<MatrixShape> out;
  out.push_back({s.q_out + 2 * s.kv_out, s.hidden});
  out.push_back({s.hidden, s.q_out});
  for (int e = 0; e < s.experts; ++e)
    out.push_back({2 * s.intermediate, s.hidden});
  for (int e = 0; e < s.experts; ++e)
    out.push_back({s.hidden, s.intermediate});
  return out;
}

void CheckPackGeometry(const PackGeometry& g) {
  if (g.k_slots < 1 || g.o_slots_gate_up < 1 || g.o_slots_down < 1 ||
      g.k_slots > kMaxPackMembers || g.o_slots_gate_up > kMaxPackMembers ||
      g.o_slots_down > kMaxPackMembers || g.gate_up_members() > kMaxPackMembers ||
      g.down_members() > kMaxPackMembers)
    throw std::invalid_argument(
        "privacy-filter pack geometry " + PackGeometryName(g) +
        ": every slot count must be at least 1 and a pack at most " +
        std::to_string(kMaxPackMembers) + " experts");
}

std::optional<PackGeometry> ParsePackGeometry(std::string_view text) {
  int values[3] = {0, 0, 0};
  const char* p = text.data();
  const char* end = text.data() + text.size();
  for (int i = 0; i < 3; ++i) {
    if (i > 0) {
      if (p == end || (*p != 'x' && *p != 'X'))
        return std::nullopt;
      ++p;
    }
    const auto [next, ec] = std::from_chars(p, end, values[i]);
    if (ec != std::errc() || next == p)
      return std::nullopt;
    p = next;
  }
  if (p != end)
    return std::nullopt;
  const PackGeometry g{values[0], values[1], values[2]};
  try {
    CheckPackGeometry(g);
  } catch (const std::invalid_argument&) {
    return std::nullopt;
  }
  return g;
}

std::string PackGeometryName(const PackGeometry& g) {
  return std::to_string(g.k_slots) + "x" + std::to_string(g.o_slots_gate_up) + "x" +
         std::to_string(g.o_slots_down);
}

std::uint64_t PackArenaBytes(const MatrixShape& member, int k_slots, int o_slots) {
  return BfpArenaBytes(o_slots * member.n, k_slots * member.k);
}

LayerPacks PacksOf(const ModelShapes& s, const PackGeometry& g) {
  CheckPackGeometry(g);
  LayerPacks p;
  p.gate_up_member = {2 * s.intermediate, s.hidden};
  p.down_member = {s.hidden, s.intermediate};
  p.gate_up_members = g.gate_up_members();
  p.down_members = g.down_members();
  p.gate_up = {g.o_slots_gate_up * p.gate_up_member.n, g.k_slots * p.gate_up_member.k};
  p.down = {g.o_slots_down * p.down_member.n, g.k_slots * p.down_member.k};
  p.gate_up_packs = (s.experts + p.gate_up_members - 1) / p.gate_up_members;
  p.down_packs = (s.experts + p.down_members - 1) / p.down_members;
  return p;
}

std::vector<MatrixShape> LayerMatrices(const ModelShapes& s, const PackGeometry& g) {
  if (g.plain())
    return LayerMatrices(s);
  const LayerPacks p = PacksOf(s, g);
  std::vector<MatrixShape> out;
  out.push_back({s.q_out + 2 * s.kv_out, s.hidden});
  out.push_back({s.hidden, s.q_out});
  for (int i = 0; i < p.gate_up_packs; ++i)
    out.push_back(p.gate_up);
  for (int i = 0; i < p.down_packs; ++i)
    out.push_back(p.down);
  return out;
}

std::uint64_t BfpArenaBytes(int n, int k) {
  return BfpWords(BfpShapeOf({n, k}, 0)) * 4;
}

std::uint64_t Q8ArenaBytes(int n, int k) {
  std::uint64_t bytes = 0;
  for (const Q8Part& p : Q8Parts(n, k))
    bytes += (p.Bytes() + 4095) / 4096 * 4096;  // q8_gemm.cpp:163
  return bytes;
}

int Q8Codes(int inputs, int planes) {
  return (inputs + 31) / 32 * 32 * planes;  // lfm3 npu/dense.cpp Dense::Upload
}

std::uint64_t IdealBytes(Format format, int n, int k) {
  const std::uint64_t values = std::uint64_t(n) * std::uint64_t(k);
  switch (format) {
    case Format::kBfp16:
      return values * 9 / 8;
    case Format::kQ8:
      return values * 34 / 32;
    case Format::kQ8x2:
      return values * 2 * 34 / 32;
    case Format::kFp32:
      return values * 4;
  }
  return 0;
}

ArenaPlan PlanArena(const ModelShapes& s, Format format, const PackGeometry& geometry) {
  ArenaPlan plan;
  plan.format = format;
  plan.program = ProgramOf(format);
  plan.pack = geometry;
  if (!geometry.plain() && plan.program != Program::kBfp)
    throw std::invalid_argument(
        "privacy-filter NPU: number format " + std::string(FormatName(format)) +
        " supports only pack geometry 1x1x1 (packed expert matrices need BfpGemm, "
        "bfp16); got " + PackGeometryName(geometry));
  const LayerPacks packs = PacksOf(s, geometry);
  plan.gate_up_packs = packs.gate_up_packs;
  plan.down_packs = packs.down_packs;
  plan.limit = plan.program == Program::kBfp ? ProgramLimits::kBfpMaxArena
                                             : ProgramLimits::kQ8MaxArena;
  const auto matrices = LayerMatrices(s, geometry);
  std::uint64_t layer_expert = 0, layer_dense = 0, layer_ideal = 0;
  for (std::size_t i = 0; i < matrices.size(); ++i) {
    const std::uint64_t bytes = ArenaBytesOf(matrices[i], format);
    if (i < 2)
      layer_dense += bytes;
    else
      layer_expert += bytes;
  }
  // The experts' own values, whatever the layout.
  layer_ideal = std::uint64_t(s.experts) *
                (IdealBytes(format, packs.gate_up_member.n, packs.gate_up_member.k) +
                 IdealBytes(format, packs.down_member.n, packs.down_member.k));
  plan.per_layer_bytes = layer_expert + layer_dense;
  plan.expert_bytes = layer_expert * s.layers;
  plan.dense_bytes = layer_dense * s.layers;
  plan.ideal_expert_bytes = layer_ideal * s.layers;
  // Whole layers per arena, as few arenas as the limit allows, balanced.
  if (plan.per_layer_bytes > plan.limit)
    throw std::invalid_argument("one layer exceeds the program's arena");
  const int per_arena = static_cast<int>(plan.limit / plan.per_layer_bytes);
  const int arenas = (s.layers + per_arena - 1) / per_arena;
  for (int a = 0; a < arenas; ++a) {
    const int layers = s.layers / arenas + (a < s.layers % arenas ? 1 : 0);
    plan.arena_layers.push_back(layers);
    plan.arena_bytes.push_back(plan.per_layer_bytes * static_cast<std::uint64_t>(layers));
  }
  for (const auto bytes : plan.arena_bytes) {
    plan.pinned_bytes += bytes;
    if (plan.program == Program::kBfp)
      // bfp_gemm.cpp:800-806: per instance, kLanes lanes of A and C staging
      // and one instruction buffer per loaded program (bfpgemm, bfpgemm_s).
      plan.pinned_bytes += ProgramLimits::kBfpLanes *
                           (ProgramLimits::kBfpStagingA + ProgramLimits::kBfpStagingC +
                            2 * ProgramLimits::kBfpLaneInstructionBytes);
  }
  if (plan.program == Program::kQ8)
    plan.pinned_bytes += ProgramLimits::kQ8StagingA + ProgramLimits::kQ8StagingC;
  return plan;
}

Value ToJson(const ArenaPlan& p) {
  Value out = Value::object();
  out["format"] = std::string(FormatName(p.format));
  out["program"] = p.program == Program::kBfp ? "BfpGemm" : "Q8Gemm";
  out["pack"] = PackGeometryName(p.pack);
  out["gate_up_matrices_per_layer"] = p.gate_up_packs;
  out["down_matrices_per_layer"] = p.down_packs;
  out["expert_bytes"] = p.expert_bytes;
  out["ideal_expert_bytes"] = p.ideal_expert_bytes;
  out["dense_bytes"] = p.dense_bytes;
  out["total_bytes"] = p.total_bytes();
  out["per_layer_bytes"] = p.per_layer_bytes;
  out["limit_bytes"] = p.limit;
  out["fits_one_arena"] = p.fits_one_arena();
  Value layers = Value::array(), bytes = Value::array();
  for (std::size_t i = 0; i < p.arena_layers.size(); ++i) {
    layers.push_back(p.arena_layers[i]);
    bytes.push_back(p.arena_bytes[i]);
  }
  out["arena_layers"] = std::move(layers);
  out["arena_bytes"] = std::move(bytes);
  out["pinned_bytes"] = p.pinned_bytes;
  return out;
}

RunPlan PlanBfpRun(const std::vector<PlannedCall>& calls, int band) {
  // bfp_gemm.cpp:797: words of one core row's 512-wide K chunk of A.
  const std::uint64_t strip = std::uint64_t(band / 4) * kBfpKc / 8 * 9 / 4;
  struct Dispatch {
    std::uint64_t a_end = 0, c_end = 0;
    int jobs = 0, calls = 0;
  };
  struct Job {
    int ng, nb;
  };
  RunPlan run;
  run.band = band;
  run.calls = static_cast<int>(calls.size());
  std::vector<Dispatch> plan(1);
  std::vector<BfpMatrix> resolved;
  for (const auto& c : calls)
    resolved.push_back(BfpShapeOf(c.shape, c.offset));
  // Add (:346-380): a job that no longer fits the C buffer, or a block the A
  // buffer, starts a new dispatch, which stages the block again.
  auto add = [&](int bands, int kc, const std::vector<Job>& jobs, int ncalls) {
    const std::uint64_t a_words = std::uint64_t(bands) * 4 * std::uint64_t(kc) * strip;
    if (a_words * 4 > kBfpABytes)
      throw std::logic_error("BfpGemm: one block exceeds the staging buffers");
    bool staged = false;
    for (const Job& j : jobs) {
      const std::uint64_t words = std::uint64_t(j.ng * j.nb) * 8 * std::uint64_t(band) * 64;
      if (words * 4 > kBfpCBytes)
        throw std::logic_error("BfpGemm: one job exceeds the staging buffers");
      Dispatch* d = &plan.back();
      const bool fits = (staged ? d->a_end : d->a_end + a_words) * 4 <= kBfpABytes &&
                        (d->c_end + words) * 4 <= kBfpCBytes;
      if (!fits) {
        if (d->jobs) {
          plan.emplace_back();
          d = &plan.back();
        }
        staged = false;
      }
      if (!staged) {
        d->a_end += a_words;
        d->calls += ncalls;
        staged = true;
      }
      d->c_end += words;
      d->jobs += 1;
      run.jobs += 1;
      run.tiles += std::uint64_t(j.ng) * std::uint64_t(j.nb);
    }
    run.computed_rows += std::uint64_t(bands) * std::uint64_t(band);
    run.bands += std::uint64_t(bands);
  };
  // Plan (:382-453).
  for (std::size_t i = 0; i < calls.size();) {
    const BfpMatrix& m = resolved[i];
    const int kc = m.kp / kBfpKc, kb = m.kp / kBfpKb;
    run.useful_rows += std::uint64_t(std::max(0, calls[i].rows));
    std::size_t end = i + 1;
    if (calls[i].rows <= band && m.groups == 1) {
      const std::size_t batch_max = std::min<std::uint64_t>(
          kBfpMaxRepeat, kBfpABytes / (std::uint64_t(4) * std::uint64_t(kc) * strip * 4));
      while (end < calls.size() && end - i < batch_max &&
             std::size_t(kc) * (end - i + 1) <= std::size_t(kBfpMaxWrap)) {
        const BfpMatrix& e = resolved[end];
        if (calls[end].rows > band || calls[end].rows <= 0 || e.kp != m.kp ||
            e.groups != 1)
          break;
        const std::uint64_t stride = resolved[i + 1].b_words - m.b_words;
        if (resolved[i + 1].b_words <= m.b_words ||
            e.b_words != m.b_words + stride * (end - i))
          break;
        ++end;
      }
    }
    if (end - i > 1) {
      for (std::size_t c = i + 1; c < end; ++c)
        run.useful_rows += std::uint64_t(std::max(0, calls[c].rows));
      add(static_cast<int>(end - i), kc, {Job{1, static_cast<int>(end - i)}},
          static_cast<int>(end - i));
      i = end;
      continue;
    }
    const int bands_total = (calls[i].rows + band - 1) / band;
    const int bands_max = std::max(
        1, static_cast<int>(std::min<std::uint64_t>(
               kBfpMaxRepeat, kBfpABytes / (std::uint64_t(4) * std::uint64_t(kc) * strip * 4))));
    for (int bb = 0; bb < bands_total; bb += bands_max) {
      const int bands = std::min(bands_max, bands_total - bb);
      std::vector<Job> jobs;
      if (bands == 1 || bands <= m.groups) {
        const int ng_max = std::max(1, std::min(kBfpMaxRepeat, kBfpMaxWrap / kb));
        for (int b = 0; b < bands; ++b)
          for (int g0 = 0; g0 < m.groups; g0 += ng_max)
            jobs.push_back(Job{std::min(ng_max, m.groups - g0), 1});
      } else {
        for (int g = 0; g < m.groups; ++g)
          jobs.push_back(Job{1, bands});
      }
      add(bands, kc, jobs, bb == 0 ? 1 : 0);
    }
    ++i;
  }
  for (const Dispatch& d : plan)
    if (d.jobs) {
      ++run.dispatches;
      run.max_calls_per_dispatch = std::max(run.max_calls_per_dispatch, d.calls);
    }
  return run;
}

RunPlan PlanQ8Run(const std::vector<PlannedCall>& calls) {
  RunPlan run;
  run.calls = static_cast<int>(calls.size());
  struct Group {
    int jobs = 0;
    std::map<std::size_t, bool> calls;
  };
  std::vector<Group> groups(1);
  std::uint64_t a_words = 0, c_words = 0;
  for (std::size_t i = 0; i < calls.size(); ++i) {
    run.useful_rows += std::uint64_t(std::max(0, calls[i].rows));
    for (const Q8Part& p : Q8Parts(calls[i].shape.n, calls[i].shape.k)) {
      const int G = std::max(1, std::min(kQ8MaxA / (2 * p.kc), kQ8MaxTiles / p.nt));
      for (int r0 = 0; r0 < calls[i].rows; r0 += 8 * G) {
        const int nr = std::min(8 * G, calls[i].rows - r0), g = (nr + 7) / 8;
        run.computed_rows += std::uint64_t(g) * 8;
        const int copies = p.kp == 1 ? 1 : kQ8Streams;
        const std::uint64_t aw = std::uint64_t(copies) * 2 * g * p.kc * kQ8RecWords;
        const int gt = nr == 1 ? (p.nt + 7) / 8 : g * p.nt;
        auto cwords = [&](int parts) {
          return std::uint64_t(8) * gt * 4 * kQ8OutWords * std::uint64_t(parts);
        };
        if (aw * 4 > kQ8ABytes || cwords(1) * 4 > kQ8CBytes)
          throw std::logic_error("Q8Gemm: one job exceeds the staging buffers");
        const int per = static_cast<int>(
            std::min<std::uint64_t>(p.count, kQ8CBytes / 4 / cwords(1)));
        for (int p0 = 0; p0 < p.count; p0 += per) {
          const int parts = std::min(per, p.count - p0);
          if ((a_words + aw) * 4 > kQ8ABytes || (c_words + cwords(parts)) * 4 > kQ8CBytes) {
            groups.emplace_back();
            a_words = c_words = 0;
          }
          a_words += aw;
          c_words += cwords(parts);
          groups.back().jobs += 1;
          groups.back().calls[i] = true;
          run.jobs += 1;
        }
      }
    }
  }
  for (const Group& g : groups)
    if (g.jobs) {
      ++run.dispatches;
      run.max_calls_per_dispatch =
          std::max(run.max_calls_per_dispatch, static_cast<int>(g.calls.size()));
    }
  return run;
}

int BfpModeTracker::Choose(int max_rows) {
  const int before = current_;
  if (max_rows > 128) {
    streak_ = 0;
    current_ = 0;
  } else if (current_ == 1 || ++streak_ >= 4) {
    current_ = 1;
  }
  switches_ += current_ != before;
  return current_ == 0 ? 512 : 128;
}

ForwardPlan PlanForward(const ModelShapes& s, Format format, Program program,
                        std::size_t tokens,
                        const std::vector<std::vector<std::uint32_t>>& rows_per_expert,
                        bool grouped, BfpModeTracker* tracker,
                        const ForwardPlanOptions& options) {
  if (ProgramOf(format) != program)
    throw std::invalid_argument("format and program differ");
  if (rows_per_expert.size() != std::size_t(s.layers))
    throw std::invalid_argument("rows_per_expert needs one entry per layer");
  if (!options.pack.plain() && program != Program::kBfp)
    throw std::invalid_argument("packed expert matrices need BfpGemm (bfp16)");
  BfpModeTracker local;
  if (!tracker)
    tracker = &local;
  const int switches_before = tracker->switches();
  const auto matrices = LayerMatrices(s, options.pack);
  const LayerPacks packs = PacksOf(s, options.pack);
  std::vector<std::uint64_t> offsets(matrices.size());
  {
    std::uint64_t at = 0;
    for (std::size_t i = 0; i < matrices.size(); ++i) {
      offsets[i] = at / 4;  // words
      at += ArenaBytesOf(matrices[i], format);
    }
  }
  // One call, cut into pieces of at most max_call_rows rows (same matrix).
  auto add = [&](std::vector<PlannedCall>& calls, std::size_t matrix, int rows) {
    const int piece = options.max_call_rows > 0 ? options.max_call_rows : rows;
    for (int r0 = 0; r0 < rows; r0 += piece)
      calls.push_back(PlannedCall{ProgramShape(matrices[matrix], format),
                                  std::min(piece, rows - r0), offsets[matrix]});
  };
  ForwardPlan out;
  auto run = [&](const std::vector<PlannedCall>& calls, bool expert) {
    if (calls.empty())
      return;
    RunPlan r;
    if (program == Program::kBfp) {
      int max_rows = 0;
      for (const auto& c : calls)
        max_rows = std::max(max_rows, c.rows);
      r = PlanBfpRun(calls, tracker->Choose(max_rows));
    } else {
      r = PlanQ8Run(calls);
    }
    Merge(r, &out, expert);
  };
  const int T = static_cast<int>(tokens);
  const std::size_t gate_up0 = 2;
  const std::size_t down0 = gate_up0 + std::size_t(packs.gate_up_packs);
  for (int l = 0; l < s.layers; ++l) {
    const auto& rows = rows_per_expert[static_cast<std::size_t>(l)];
    for (const std::size_t dense : {std::size_t{0}, std::size_t{1}}) {
      std::vector<PlannedCall> calls;
      add(calls, dense, T);
      run(calls, false);
    }
    // Rows per gate/up and per down matrix (an expert, or a pack of them).
    std::vector<int> gate_up(std::size_t(packs.gate_up_packs), 0),
        down(std::size_t(packs.down_packs), 0);
    for (int e = 0; e < s.experts && std::size_t(e) < rows.size(); ++e) {
      const int n = static_cast<int>(rows[static_cast<std::size_t>(e)]);
      gate_up[std::size_t(e / packs.gate_up_members)] += n;
      down[std::size_t(e / packs.down_members)] += n;
    }
    std::vector<PlannedCall> gate_up_calls, down_calls;
    if (options.pack.plain() && !grouped) {
      // One Run per expert product, gate/up then down (0.1.0 naive).
      for (std::size_t e = 0; e < gate_up.size(); ++e) {
        if (!gate_up[e])
          continue;
        std::vector<PlannedCall> one;
        add(one, gate_up0 + e, gate_up[e]);
        run(one, true);
        one.clear();
        add(one, down0 + e, down[e]);
        run(one, true);
      }
      continue;
    }
    for (std::size_t p = 0; p < gate_up.size(); ++p)
      if (gate_up[p]) {
        if (grouped) {
          add(gate_up_calls, gate_up0 + p, gate_up[p]);
        } else {
          std::vector<PlannedCall> one;
          add(one, gate_up0 + p, gate_up[p]);
          run(one, true);
        }
      }
    for (std::size_t p = 0; p < down.size(); ++p)
      if (down[p]) {
        if (grouped) {
          add(down_calls, down0 + p, down[p]);
        } else {
          std::vector<PlannedCall> one;
          add(one, down0 + p, down[p]);
          run(one, true);
        }
      }
    run(gate_up_calls, true);
    run(down_calls, true);
  }
  out.program_switches = tracker->switches() - switches_before;
  return out;
}

Value ToJson(const ForwardPlan& p) {
  Value out = Value::object();
  out["runs"] = p.runs;
  out["dispatches"] = p.dispatches;
  out["jobs"] = p.jobs;
  out["tiles"] = p.tiles;
  out["bands"] = p.bands;
  out["calls"] = p.calls;
  out["max_calls_per_dispatch"] = p.max_calls_per_dispatch;
  out["expert_runs"] = p.expert_runs;
  out["expert_dispatches"] = p.expert_dispatches;
  out["useful_rows"] = p.useful_rows;
  out["computed_rows"] = p.computed_rows;
  out["program_switches"] = p.program_switches;
  return out;
}

std::vector<std::vector<std::uint32_t>> EvenRouting(const ModelShapes& s,
                                                    std::size_t tokens, int k) {
  const std::uint64_t pairs = std::uint64_t(tokens) * std::uint64_t(k);
  const std::uint64_t active = std::min<std::uint64_t>(std::uint64_t(s.experts), pairs);
  std::vector<std::uint32_t> layer(static_cast<std::size_t>(s.experts), 0);
  for (std::uint64_t e = 0; e < active; ++e)
    layer[static_cast<std::size_t>(e)] =
        static_cast<std::uint32_t>(pairs / active + (e < pairs % active ? 1 : 0));
  return std::vector<std::vector<std::uint32_t>>(static_cast<std::size_t>(s.layers), layer);
}

std::vector<std::size_t> BfpBatchSafeOrder(const std::vector<std::uint64_t>& offsets,
                                           std::uint64_t max_stride) {
  std::vector<std::size_t> sorted(offsets.size());
  for (std::size_t i = 0; i < sorted.size(); ++i)
    sorted[i] = i;
  std::stable_sort(sorted.begin(), sorted.end(), [&](std::size_t a, std::size_t b) {
    return offsets[a] < offsets[b];
  });
  std::vector<std::size_t> starts;
  for (std::size_t j = 0; j < sorted.size(); ++j)
    if (j == 0 || offsets[sorted[j]] - offsets[sorted[j - 1]] > max_stride)
      starts.push_back(j);
  std::vector<std::size_t> order;
  order.reserve(sorted.size());
  for (std::size_t s = starts.size(); s-- > 0;) {
    const std::size_t end = s + 1 < starts.size() ? starts[s + 1] : sorted.size();
    for (std::size_t j = starts[s]; j < end; ++j)
      order.push_back(sorted[j]);
  }
  return order;
}

}  // namespace privacy_filter::npu
