// SPDX-License-Identifier: Apache-2.0
// Plan arithmetic for the privacy-filter NPU backend, host-only: the shapes
// of the products (read from the safetensors header), the weight-arena bytes
// each Gufo NPU program needs for them, the pinned memory, and how the
// programs split one Run into dispatches. The layout and planning rules
// replicate Gufo v0.41.0 (06aea4c2, MIT) src/platform/npu/bfp_gemm.cpp and
// q8_gemm.cpp; each function cites the lines it follows. Nothing here
// touches a device. Results: docs/NPU-PLAN.md.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <gufo/ext/experimental/npu.hpp>
#include <gufo/ext/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "npu_formats.hpp"

namespace privacy_filter::npu {

// ------------------------------------------------------------ shapes

// The products of one forward pass, from the safetensors header. Linear
// weights are [out, in]; the experts are stored [E, in, out].
struct ModelShapes {
  int layers = 0;
  int hidden = 0;
  int experts = 0;
  int intermediate = 0;
  int q_out = 0;   // heads * head_dim
  int kv_out = 0;  // kv_heads * head_dim
  int labels = 0;
  int vocab = 0;
  std::uint64_t expert_parameters = 0;  // sum of gate_up and down elements
  std::uint64_t dense_parameters = 0;   // q, k, v, o weights of all layers
  std::uint64_t total_parameters = 0;   // every tensor in the header
};

// The JSON header of a .safetensors file (the bytes after its 8-byte length).
std::string ReadSafetensorsHeader(const std::filesystem::path& file);
// Throws std::invalid_argument when a tensor the backend uses is missing or
// shaped inconsistently.
ModelShapes ShapesFromHeader(const gufo::json::Value& header);

// One weight matrix of the NPU path: y [rows][n] = x [rows][k] W^T.
struct MatrixShape {
  int n = 0;
  int k = 0;
};
// The matrices one layer uploads, in upload order: q/k/v stacked, o, then
// the 128 experts' gate/up (stacked, 2I x H) and the 128 experts' down.
std::vector<MatrixShape> LayerMatrices(const ModelShapes& shapes);

// ------------------------------------------------------------- packs

// Packed expert matrices (docs/NPU-PLAN.md, "packed layout"). A BfpGemm tile
// costs the same whether it holds a few useful rows or a full band, and
// whether its inputs and outputs are weights or padding, so several experts
// share one matrix: a pack holds k_slots x o_slots experts of one shape.
// Member m = o_slot * k_slots + k_slot occupies inputs [k_slot * k, +k) and
// outputs [o_slot * n, +n) (n x k: the expert's own shape); BF16 bit
// patterns are copied, members past the last expert are zero. Experts go to
// packs in order: pack p holds experts [p * members, (p + 1) * members). A
// (token, expert) pair is one row of its pack's call, zero except for its k
// inputs in the expert's K slot; only the expert's output slot is read.
// k_slots is shared by the gate/up packs and the down packs. {1, 1, 1} is
// the layout of 0.1.0: one matrix per expert.
struct PackGeometry {
  int k_slots = 1;
  int o_slots_gate_up = 1;
  int o_slots_down = 1;
  bool operator==(const PackGeometry&) const = default;
  [[nodiscard]] bool plain() const { return *this == PackGeometry{}; }
  [[nodiscard]] int gate_up_members() const { return k_slots * o_slots_gate_up; }
  [[nodiscard]] int down_members() const { return k_slots * o_slots_down; }
};
// The compiled default: gate/up packs of 12 experts (5,120 x 1,920), down
// packs of 24 (5,120 x 1,920), 11 + 6 packs per layer, one BfpGemm arena of
// 1,632,632,832 bytes for all 8 layers with q/k/v and o.
inline constexpr PackGeometry kDefaultPackGeometry{3, 4, 8};
// GemmCall::member is one byte per row.
inline constexpr int kMaxPackMembers = 255;
// Throws std::invalid_argument unless every slot count is at least 1 and a
// pack has at most kMaxPackMembers members.
void CheckPackGeometry(const PackGeometry& geometry);
// "KxGxD", e.g. "3x4x8" (K slots, gate/up output slots, down output slots);
// nullopt when malformed or out of range.
std::optional<PackGeometry> ParsePackGeometry(std::string_view text);
std::string PackGeometryName(const PackGeometry& geometry);

// Arena bytes of one BfpGemm pack of k_slots x o_slots members of `member`'s
// shape: BfpArenaBytes(o_slots * n, k_slots * k).
std::uint64_t PackArenaBytes(const MatrixShape& member, int k_slots, int o_slots);

// The expert packs of one layer.
struct LayerPacks {
  MatrixShape gate_up_member, down_member;  // one expert's matrices
  MatrixShape gate_up, down;                // one pack matrix
  int gate_up_members = 1, down_members = 1;
  int gate_up_packs = 0, down_packs = 0;    // per layer
};
LayerPacks PacksOf(const ModelShapes& shapes, const PackGeometry& geometry);
// LayerMatrices with the experts packed: q/k/v, o, the gate/up packs, then
// the down packs (upload order). {1, 1, 1} gives LayerMatrices(shapes).
std::vector<MatrixShape> LayerMatrices(const ModelShapes& shapes,
                                       const PackGeometry& geometry);

// --------------------------------------------------------- arenas

// Programs: BfpGemm (bfpgemm / bfpgemm_s) and Q8Gemm (q8gemm).
enum class Program { kBfp, kQ8 };

// The constants the programs fix (bfp_gemm.cpp:37-50, q8_gemm.cpp:27-34,
// q8_gemm.hpp:34).
struct ProgramLimits {
  static constexpr std::uint64_t kBfpMaxArena = std::uint64_t(512) << 22;  // 2 GiB
  static constexpr std::uint64_t kQ8MaxArena = gufo::npu::Q8Gemm::kMaxArenaBytes;
  static constexpr std::uint64_t kBfpStagingA = std::uint64_t(64) << 20;
  static constexpr std::uint64_t kBfpStagingC = std::uint64_t(64) << 20;
  static constexpr int kBfpLanes = 6;
  static constexpr std::uint64_t kBfpLaneInstructionBytes = (std::uint64_t(1) << 18) * 4;
  static constexpr std::uint64_t kQ8StagingA = std::uint64_t(16) << 20;
  static constexpr std::uint64_t kQ8StagingC = std::uint64_t(16) << 20;
};

// Arena bytes of one matrix as the program lays it out (padding included).
// BfpGemm: K to a multiple of 512, outputs to groups of 1024, 2304 words per
// 64 x 128 tile (bfp_gemm.cpp:116-122). Q8Gemm: k is the code count (two
// planes: twice the inputs); records of 4352 bytes per 4096 codes, K chunks
// of 512, output tiles of 256 per part, each part rounded to 4 KiB
// (q8_gemm.cpp:89-168).
std::uint64_t BfpArenaBytes(int n, int k);
std::uint64_t Q8ArenaBytes(int n, int k);
// Code count of a Q8 matrix with `inputs` inputs in `planes` planes.
int Q8Codes(int inputs, int planes);
// The same matrix without layout padding: 9 bytes per 8 values (bfp16ebs8)
// or 34 bytes per 32 codes (Q8_0: int8 codes and a 16-bit scale).
std::uint64_t IdealBytes(Format format, int n, int k);

struct ArenaPlan {
  Format format = Format::kBfp16;
  Program program = Program::kBfp;
  PackGeometry pack;               // the expert layout
  int gate_up_packs = 0, down_packs = 0;  // matrices per layer
  std::uint64_t expert_bytes = 0;  // all layers, as laid out
  std::uint64_t dense_bytes = 0;   // q/k/v and o, all layers
  std::uint64_t ideal_expert_bytes = 0;
  std::uint64_t per_layer_bytes = 0;
  std::uint64_t limit = 0;  // the program's arena limit
  // Layers per arena when one arena cannot hold them all (each arena then
  // needs its own program instance); one entry when everything fits.
  std::vector<int> arena_layers;
  std::vector<std::uint64_t> arena_bytes;
  // Pinned (host_only / cacheable) buffers: arenas, staging, instruction
  // buffers. Q8Gemm also keeps one instruction buffer per distinct call
  // list, not counted (see docs/NPU-PLAN.md section 3).
  std::uint64_t pinned_bytes = 0;
  [[nodiscard]] std::uint64_t total_bytes() const { return expert_bytes + dense_bytes; }
  [[nodiscard]] bool fits_one_arena() const { return arena_layers.size() == 1; }
};
// Whole layers per instance, as few instances as the program's arena limit
// allows (BfpGemm: 2 GiB), balanced. Packed geometries need BfpGemm (bfp16):
// Q8 formats throw std::invalid_argument for any geometry but {1, 1, 1}.
ArenaPlan PlanArena(const ModelShapes& shapes, Format format,
                    const PackGeometry& geometry = {});
gufo::json::Value ToJson(const ArenaPlan& plan);

// ------------------------------------------------------- dispatches

// One product of a Run: rows and the matrix it multiplies; `offset` is the
// matrix's arena position (BfpGemm batches calls whose matrices lie at a
// constant stride).
struct PlannedCall {
  MatrixShape shape;
  int rows = 0;
  std::uint64_t offset = 0;
};

struct RunPlan {
  int calls = 0;
  int dispatches = 0;
  int jobs = 0;
  std::uint64_t tiles = 0;         // BfpGemm: band x 1024-output tiles
  std::uint64_t computed_rows = 0; // rows the program computes (band or 8-row padding)
  std::uint64_t useful_rows = 0;   // rows asked for
  std::uint64_t bands = 0;         // BfpGemm: row bands staged
  int max_calls_per_dispatch = 0;
  int band = 0;                    // BfpGemm: 512 (bfpgemm) or 128 (bfpgemm_s)
};

// BfpGemm::Impl::Plan and Add (bfp_gemm.cpp:346-453) for rows bands of
// `band` (512: bfpgemm, 128: bfpgemm_s).
RunPlan PlanBfpRun(const std::vector<PlannedCall>& calls, int band);
// Q8Gemm::Impl::Plan (q8_gemm.cpp:172-206).
RunPlan PlanQ8Run(const std::vector<PlannedCall>& calls);

// BfpGemm::Impl::Choose (bfp_gemm.cpp:153-168): bfpgemm_s takes over after
// four consecutive Runs of at most 128 rows and hands back at the first
// longer one. State persists across Runs, as in the program.
class BfpModeTracker {
public:
  int Choose(int max_rows);  // returns the band (512 or 128)
  [[nodiscard]] int switches() const { return switches_; }

private:
  int current_ = 0;
  int streak_ = 0;
  int switches_ = 0;
};

// Runs and dispatches of one forward window: per layer q/k/v, o, then the
// experts. Grouped: one Run with every active expert's gate/up call, one
// with every down call (rows sorted by expert). Naive: one Run per expert
// product. rows_per_expert is [layer][expert]. With a packed geometry the
// expert calls are one per active pack (its experts' rows together), and
// naive is one Run per pack product. max_call_rows > 0 cuts every call
// into pieces of at most that many rows (the backend's
// small_band_max_tokens: calls of at most 128 rows keep BfpGemm on its
// 128-row program).
struct ForwardPlanOptions {
  PackGeometry pack;
  int max_call_rows = 0;
};
struct ForwardPlan {
  int runs = 0;
  int dispatches = 0;
  int jobs = 0;
  std::uint64_t tiles = 0;
  std::uint64_t bands = 0;
  std::uint64_t computed_rows = 0;
  std::uint64_t useful_rows = 0;
  int calls = 0;
  int max_calls_per_dispatch = 0;
  int expert_runs = 0;
  int expert_dispatches = 0;
  int program_switches = 0;  // BfpGemm bfpgemm <-> bfpgemm_s
};
ForwardPlan PlanForward(const ModelShapes& shapes, Format format,
                        Program program, std::size_t tokens,
                        const std::vector<std::vector<std::uint32_t>>& rows_per_expert,
                        bool grouped, BfpModeTracker* tracker,
                        const ForwardPlanOptions& options = {});
gufo::json::Value ToJson(const ForwardPlan& plan);

// BfpGemm (bfp_gemm.cpp Plan, v0.41.0) batches consecutive calls whose
// matrices lie at a constant positive arena stride, but its dispatch
// generator accepts a batch stride of at most 2^20 words (the shim DMA step
// field; measured on bfpgemm_dispatch.so and bfpgemm_s_dispatch.so: 1,048,576
// generates, 1,048,577 fails), which Plan does not check. One 640 x 640
// matrix is 294,912 words, so two experts' down matrices 4 or more uploads
// apart cannot be batched.
inline constexpr std::uint64_t kBfpMaxBatchStrideWords = std::uint64_t(1) << 20;

// An order of calls with the given arena offsets (words) in which every
// ascending neighbour is at most `max_stride` words above the one before:
// offsets sorted, cut where neighbours are further apart, the pieces taken
// last first (so from one piece to the next the offset descends, which
// BfpGemm never batches). Returns indices into `offsets`.
std::vector<std::size_t> BfpBatchSafeOrder(const std::vector<std::uint64_t>& offsets,
                                           std::uint64_t max_stride = kBfpMaxBatchStrideWords);

// Expert row counts of `tokens` tokens spread as evenly as possible over
// min(experts, tokens * k) experts in every layer: a deterministic stand-in
// when no routing was measured.
std::vector<std::vector<std::uint32_t>> EvenRouting(const ModelShapes& shapes,
                                                    std::size_t tokens, int k);

}  // namespace privacy_filter::npu
