// SPDX-License-Identifier: Apache-2.0
// The NPU backend's matrix products on the AMD XDNA NPU through Gufo's
// installed programs (<gufo/ext/experimental/npu.hpp>): BfpGemm for bfp16
// weights, Q8Gemm for one or two Q8_0 planes. The device handling (one
// process-wide device, programs found with FindDesign, BF16 matrices
// uploaded as their programs expect, two-plane Q8 with x repeated) follows
// gufo-org/lfm3-gufo-extension npu/dense.cpp at cd7b8514 (MIT).
//
// Packs (npu_plan.hpp, PackGeometry): the pack matrix is built in BF16
// (npu::BuildPackBf16) and uploaded with UploadBf16. A packed call's narrow
// rows are staged into wide rows (zero except the member's K slot) in a
// workspace that is reused across Runs: a row is zeroed only where the
// previous use of that workspace row wrote another slot. Outputs come back
// through BfpGemm::Call::epilogue, which converts only the outputs in the
// row's own slot into the narrow y; with DeviceGemmOptions::epilogue false
// BfpGemm writes the whole wide row into a workspace and the row's slot is
// copied out (the A/B check).
//
// Run on a Strix Halo XDNA NPU (docs/STATUS.md, "NPU on the device").
#include <algorithm>
#include <chrono>
#include <cstring>
#include <deque>
#include <functional>
#include <gufo/ext/experimental/npu.hpp>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "gemm.hpp"

namespace privacy_filter {
namespace {

namespace gnpu = gufo::npu;

class DeviceGemm final : public Gemm {
public:
  DeviceGemm(npu::Format format, const DeviceGemmOptions& options)
      : format_(format), epilogue_(options.epilogue),
        device_(gnpu::Device::Open(options.device_index)) {
    const auto& arena = options.arena;
    if (arena.arena_bytes.empty() || arena.arena_layers.size() != arena.arena_bytes.size())
      throw std::invalid_argument("privacy-filter NPU: empty arena plan");
    switch (format) {
      case npu::Format::kBfp16: {
        // One BfpGemm per arena: one for packed geometries that fit 2 GiB
        // (the default), two for the 0.1.0 layout (docs/NPU-PLAN.md).
        const auto dir = gnpu::FindDesign("bfpgemm");
        int layer = 0;
        for (std::size_t a = 0; a < arena.arena_bytes.size(); ++a) {
          bfp_.push_back(gnpu::BfpGemm::Open(device_, dir, PageRound(arena.arena_bytes[a])));
          for (int l = 0; l < arena.arena_layers[a]; ++l)
            instance_of_layer_[layer++] = a;
        }
        break;
      }
      case npu::Format::kQ8:
      case npu::Format::kQ8x2:
        if (arena.arena_bytes.size() != 1)
          throw std::invalid_argument("privacy-filter NPU: Q8 weights need one arena");
        q8_ = gnpu::Q8Gemm::Open(device_, gnpu::FindDesign("q8gemm"),
                                 PageRound(arena.arena_bytes[0]));
        break;
      case npu::Format::kFp32:
        throw std::invalid_argument("privacy-filter NPU: fp32 has no NPU program");
    }
  }

  std::string_view Name() const override { return "npu"; }
  npu::Format format() const override { return format_; }

  std::vector<int> Upload(std::span<const MatrixView> views, int arena) override {
    std::vector<int> ids;
    std::vector<std::uint16_t> rows;
    for (const auto& v : views) {
      Matrix m;
      m.n = v.n;
      m.k = v.k;
      if (format_ == npu::Format::kBfp16) {
        const auto found = instance_of_layer_.find(arena);
        if (found == instance_of_layer_.end())
          throw std::invalid_argument("privacy-filter NPU: arena group without an instance");
        m.instance = found->second;
        // UploadBf16 takes row-major [n][k] bf16 (bfp_gemm.hpp:70).
        const std::uint16_t* data = v.w;
        if (v.row_stride != static_cast<std::size_t>(v.k) || v.col_stride != 1) {
          rows.resize(static_cast<std::size_t>(v.n) * static_cast<std::size_t>(v.k));
          gnpu::host::ParallelFor(static_cast<std::size_t>(v.n), 16,
                                  [&](std::size_t lo, std::size_t hi) {
            for (std::size_t o = lo; o < hi; ++o)
              for (std::size_t i = 0; i < static_cast<std::size_t>(v.k); ++i)
                rows[o * static_cast<std::size_t>(v.k) + i] =
                    v.w[o * v.row_stride + i * v.col_stride];
          });
          data = rows.data();
        }
        m.id = bfp_[m.instance].UploadBf16(
            v.n, v.k,
            std::span<const std::uint16_t>(
                data, static_cast<std::size_t>(v.n) * static_cast<std::size_t>(v.k)));
        if (arena_words_.size() < bfp_.size())
          arena_words_.resize(bfp_.size(), 0);
        // Where BfpGemm placed it: matrices go back to back
        // (bfp_gemm.cpp Impl::Upload), each BfpArenaBytes long.
        m.arena_offset = arena_words_[m.instance];
        arena_words_[m.instance] += npu::BfpArenaBytes(v.n, v.k) / 4;
      } else {
        m.planes = format_ == npu::Format::kQ8x2 ? 2 : 1;
        const npu::Q8Weights w =
            npu::QuantizeQ8(v.n, v.k, m.planes, v.w, v.row_stride, v.col_stride);
        m.codes = w.k;
        m.id = q8_.Upload(v.n, w.k, w.codes, w.scales);
      }
      ids.push_back(static_cast<int>(matrices_.size()));
      matrices_.push_back(m);
    }
    return ids;
  }

  std::vector<int> UploadPack(std::span<const PackView> packs, int arena) override {
    std::vector<int> ids;
    for (const auto& p : packs) {
      if (p.members.empty() || p.k_slots < 1 || p.o_slots < 1 ||
          p.members.size() > static_cast<std::size_t>(p.k_slots * p.o_slots) ||
          p.k_slots * p.o_slots > npu::kMaxPackMembers)
        throw std::invalid_argument("privacy-filter NPU: bad pack");
      const int n = p.members[0].n, k = p.members[0].k;
      for (const auto& v : p.members)
        if (v.w && (v.n != n || v.k != k))
          throw std::invalid_argument("privacy-filter NPU: pack members differ in shape");
      if (p.k_slots * p.o_slots == 1) {
        // A 1 x 1 pack is the plain matrix (also for Q8).
        const auto one = Upload(p.members.subspan(0, 1), arena);
        matrices_[static_cast<std::size_t>(one[0])].packed = true;
        ids.push_back(one[0]);
        continue;
      }
      if (format_ != npu::Format::kBfp16)
        throw std::invalid_argument(
            "privacy-filter NPU: number format " + std::string(npu::FormatName(format_)) +
            " supports only pack geometry 1x1x1 (packed expert matrices need bfp16)");
      const auto found = instance_of_layer_.find(arena);
      if (found == instance_of_layer_.end())
        throw std::invalid_argument("privacy-filter NPU: arena group without an instance");
      std::vector<npu::Bf16Matrix> members;
      for (const auto& v : p.members)
        members.push_back({v.w, v.row_stride, v.col_stride});
      // Temporary BF16 pack (5,120 x 1,920 x 2 bytes = 19.7 MB for the
      // default geometry), released after the last upload (Shrink).
      npu::BuildPackBf16(n, k, p.k_slots, p.o_slots, members, &pack_bf16_);
      Matrix m;
      m.n = n;
      m.k = k;
      m.k_slots = p.k_slots;
      m.o_slots = p.o_slots;
      m.packed = true;
      m.instance = found->second;
      const int nw = n * p.o_slots, kw = k * p.k_slots;
      m.id = bfp_[m.instance].UploadBf16(
          nw, kw,
          std::span<const std::uint16_t>(
              pack_bf16_.data(), static_cast<std::size_t>(nw) * static_cast<std::size_t>(kw)));
      if (arena_words_.size() < bfp_.size())
        arena_words_.resize(bfp_.size(), 0);
      m.arena_offset = arena_words_[m.instance];
      arena_words_[m.instance] += npu::BfpArenaBytes(nw, kw) / 4;
      ids.push_back(static_cast<int>(matrices_.size()));
      matrices_.push_back(m);
    }
    return ids;
  }

  void Run(std::span<const GemmCall> calls) override {
    if (!pack_bf16_.empty())
      std::vector<std::uint16_t>().swap(pack_bf16_);  // uploads are done
    if (format_ == npu::Format::kBfp16)
      RunBfp(calls);
    else
      RunQ8(calls);
    ++counters_.runs;
    counters_.calls += calls.size();
    for (const auto& c : calls)
      counters_.rows += c.rows;
  }

  GemmCounters counters() const override { return counters_; }
  void SetTiming(bool on) override { timing_ = on; }

private:
  using Clock = std::chrono::steady_clock;

  struct Matrix {
    int id = -1;
    int n = 0, k = 0;  // a pack: one member's shape
    int k_slots = 1, o_slots = 1;
    bool packed = false;  // uploaded with UploadPack (calls carry member)
    std::size_t instance = 0;
    std::uint64_t arena_offset = 0;  // bfp16: words into its instance's arena
    int planes = 1;
    int codes = 0;  // Q8: k as uploaded (planes x padded inputs)
  };

  // One packed call of a Run: its wide rows in the workspaces.
  struct Staged {
    std::size_t call = 0;
    const Matrix* m = nullptr;
    std::size_t row0 = 0;  // first workspace row
  };

  static std::size_t PageRound(std::uint64_t bytes) {
    return static_cast<std::size_t>((bytes + 4095) / 4096 * 4096);
  }

  const Matrix& Find(int id) const {
    if (id < 0 || static_cast<std::size_t>(id) >= matrices_.size())
      throw std::invalid_argument("unknown matrix id");
    return matrices_[static_cast<std::size_t>(id)];
  }

  // One BfpGemm::Run per program instance. Each call writes only its own y,
  // so the order is free: npu::BfpBatchSafeOrder keeps BfpGemm from
  // batching matrices further apart than its dispatch generator accepts
  // (npu_plan.hpp, kBfpMaxBatchStrideWords).
  void RunBfp(std::span<const GemmCall> calls) {
    if (per_.size() < bfp_.size()) {
      per_.resize(bfp_.size());
      offsets_.resize(bfp_.size());
    }
    for (std::size_t i = 0; i < bfp_.size(); ++i) {
      per_[i].clear();
      offsets_[i].clear();
    }
    // Packed calls: wide rows in the workspace, outputs through an epilogue
    // (or a wide y workspace). Epilogue objects must stay put while BfpGemm
    // holds pointers to them: a deque, cleared per Run.
    staged_.clear();
    epilogues_.clear();
    std::size_t wide_rows = 0;
    std::size_t kw_max = 0, nw_max = 0, k_member = 0;
    for (std::size_t i = 0; i < calls.size(); ++i) {
      const GemmCall& c = calls[i];
      const Matrix& m = Find(c.id);
      if (m.packed != (c.member != nullptr))
        throw std::invalid_argument(m.packed ? "a call on a pack needs member"
                                             : "member on a plain matrix");
      if (c.member && (m.k_slots > 1 || m.o_slots > 1)) {
        const std::size_t kw = static_cast<std::size_t>(m.k * m.k_slots);
        if (kw_max && (kw != kw_max || static_cast<std::size_t>(m.k) != k_member))
          throw std::invalid_argument(
              "privacy-filter NPU: the packs of one Run must share their K slots");
        staged_.push_back({i, &m, wide_rows});
        wide_rows += c.rows;
        kw_max = kw;
        k_member = static_cast<std::size_t>(m.k);
        nw_max = std::max(nw_max, static_cast<std::size_t>(m.n * m.o_slots));
      }
    }
    y_stride_ = nw_max;
    if (!staged_.empty()) {
      const auto t0 = timing_ ? Clock::now() : Clock::time_point{};
      StageRows(calls, wide_rows, kw_max, k_member);
      if (!epilogue_ && wide_y_.size() < wide_rows * nw_max)
        wide_y_.resize(wide_rows * nw_max);
      if (timing_)
        counters_.pack_rows_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count());
    }
    std::size_t next = 0;
    for (std::size_t i = 0; i < calls.size(); ++i) {
      const GemmCall& c = calls[i];
      const Matrix& m = Find(c.id);
      gnpu::BfpGemm::Call call{m.id, c.x, static_cast<int>(c.rows), c.y};
      if (next < staged_.size() && staged_[next].call == i) {
        const Staged& st = staged_[next++];
        call.x = wide_x_.data() + st.row0 * kw_stride_;
        if (epilogue_) {
          call.y = nullptr;
          call.epilogue = &epilogues_.emplace_back(SlotEpilogue(c, m));
        } else {
          // BfpGemm writes [rows][nw] from here; calls are y_stride_ apart.
          call.y = wide_y_.data() + st.row0 * y_stride_;
        }
      }
      per_[m.instance].push_back(call);
      offsets_[m.instance].push_back(m.arena_offset);
    }
    for (std::size_t i = 0; i < per_.size() && i < bfp_.size(); ++i) {
      if (per_[i].empty())
        continue;
      ordered_.clear();
      for (const std::size_t j : npu::BfpBatchSafeOrder(offsets_[i]))
        ordered_.push_back(per_[i][j]);
      bfp_[i].Run(ordered_);
    }
    if (!epilogue_ && !staged_.empty()) {
      const auto t0 = timing_ ? Clock::now() : Clock::time_point{};
      Slice(calls);
      if (timing_)
        counters_.unpack_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count());
    }
  }

  // Wide rows of the staged calls: row r of a call goes to workspace row
  // row0 + r, zero except the member's K slot. The staged calls share one
  // slot layout (kw_stride_ floats a row, k_slot_ floats a slot), so a
  // workspace row keeps its layout across Runs; wide_slot_ remembers which
  // slot each workspace row holds, so only a slot that an earlier use wrote
  // and this one does not is zeroed.
  void StageRows(std::span<const GemmCall> calls, std::size_t rows, std::size_t kw,
                 std::size_t k_member) {
    if (kw != kw_stride_ || k_member != k_slot_) {
      // Another slot layout: start the workspace afresh.
      kw_stride_ = kw;
      k_slot_ = k_member;
      wide_x_.assign(rows * kw, 0.0f);
      wide_slot_.assign(rows, kClean);
    } else if (wide_slot_.size() < rows) {
      wide_x_.resize(rows * kw, 0.0f);
      wide_slot_.resize(rows, kClean);
    }
    for (const Staged& st : staged_) {
      const GemmCall& c = calls[st.call];
      const std::size_t k = static_cast<std::size_t>(st.m->k);
      const std::size_t ks = static_cast<std::size_t>(st.m->k_slots);
      gnpu::host::ParallelFor(c.rows, 64, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t r = lo; r < hi; ++r) {
          const std::size_t member = c.member[r];
          if (member >= ks * static_cast<std::size_t>(st.m->o_slots))
            continue;  // checked below
          const std::uint8_t slot = static_cast<std::uint8_t>(member % ks);
          float* row = wide_x_.data() + (st.row0 + r) * kw_stride_;
          std::uint8_t& held = wide_slot_[st.row0 + r];
          if (held != slot) {
            if (held != kClean)
              std::fill_n(row + static_cast<std::size_t>(held) * k, k, 0.0f);
            held = slot;
          }
          std::memcpy(row + static_cast<std::size_t>(slot) * k, c.x + r * k, k * sizeof(float));
        }
      });
      for (std::size_t r = 0; r < c.rows; ++r)
        if (c.member[r] >= ks * static_cast<std::size_t>(st.m->o_slots))
          throw std::invalid_argument("call row names a member outside its pack");
    }
  }

  // The epilogue of one packed call: of each output tile, only the outputs
  // in the row's own slot are converted into the narrow y.
  static gnpu::BfpGemm::Epilogue SlotEpilogue(const GemmCall& c, const Matrix& m) {
    const std::uint8_t* member = c.member;
    float* y = c.y;
    const int n = m.n, ks = m.k_slots;
    return [member, y, n, ks](int r0, int rows, int n0, int w, const std::uint16_t* tile) {
      for (int i = 0; i < rows; ++i) {
        const int row = r0 + i;
        const int lo = member[row] / ks * n;  // the row's output slot
        const int a = std::max(n0, lo), b = std::min(n0 + w, lo + n);
        if (a >= b)
          continue;
        gnpu::host::Bf16ToFloat(tile + static_cast<std::size_t>(i) * 128 + (a - n0),
                                y + static_cast<std::size_t>(row) * n + (a - lo),
                                static_cast<std::size_t>(b - a));
      }
    };
  }

  // y path: each row's slot out of the wide outputs.
  void Slice(std::span<const GemmCall> calls) {
    for (const Staged& st : staged_) {
      const GemmCall& c = calls[st.call];
      const std::size_t n = static_cast<std::size_t>(st.m->n);
      const std::size_t nw = n * static_cast<std::size_t>(st.m->o_slots);
      const std::size_t ks = static_cast<std::size_t>(st.m->k_slots);
      const float* wide = wide_y_.data() + st.row0 * y_stride_;
      gnpu::host::ParallelFor(c.rows, 64, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t r = lo; r < hi; ++r)
          std::memcpy(c.y + r * n, wide + r * nw + c.member[r] / ks * n,
                      n * sizeof(float));
      });
    }
  }

  // lfm3 npu/dense.cpp Dense::Run: x padded to 32 columns and repeated per
  // plane when the matrix was uploaded in two planes.
  void RunQ8(std::span<const GemmCall> calls) {
    for (const auto& c : calls)
      if (c.member && (Find(c.id).k_slots > 1 || Find(c.id).o_slots > 1))
        throw std::invalid_argument("privacy-filter NPU: Q8 has no packed matrices");
    std::vector<std::vector<float>> staged(calls.size());
    std::vector<gnpu::Q8Gemm::Call> q;
    for (std::size_t i = 0; i < calls.size(); ++i) {
      const GemmCall& c = calls[i];
      const Matrix& m = Find(c.id);
      const float* x = c.x;
      if (m.codes != m.k) {
        const std::size_t kp = static_cast<std::size_t>(m.codes / m.planes);
        staged[i].assign(c.rows * static_cast<std::size_t>(m.codes), 0.0f);
        for (std::size_t r = 0; r < c.rows; ++r)
          for (int p = 0; p < m.planes; ++p)
            std::copy_n(c.x + r * static_cast<std::size_t>(m.k), m.k,
                        staged[i].data() + r * static_cast<std::size_t>(m.codes) +
                            static_cast<std::size_t>(p) * kp);
        x = staged[i].data();
      }
      q.push_back(gnpu::Q8Gemm::Call{m.id, x, static_cast<int>(c.rows), c.y});
    }
    q8_.Run(q);
  }

  static constexpr std::uint8_t kClean = 0xff;  // workspace row all zero

  npu::Format format_;
  bool epilogue_ = true;
  bool timing_ = false;
  gnpu::Device device_;
  std::vector<gnpu::BfpGemm> bfp_;
  gnpu::Q8Gemm q8_;
  std::map<int, std::size_t> instance_of_layer_;
  std::vector<std::uint64_t> arena_words_;  // bfp16: words uploaded per instance
  std::vector<Matrix> matrices_;
  GemmCounters counters_;
  std::vector<std::uint16_t> pack_bf16_;  // UploadPack's temporary
  // Run workspaces, grow-only.
  std::vector<std::vector<gnpu::BfpGemm::Call>> per_;
  std::vector<std::vector<std::uint64_t>> offsets_;
  std::vector<gnpu::BfpGemm::Call> ordered_;
  std::vector<Staged> staged_;
  std::deque<gnpu::BfpGemm::Epilogue> epilogues_;
  std::vector<float> wide_x_, wide_y_;
  std::vector<std::uint8_t> wide_slot_;  // per workspace row: slot held
  std::size_t kw_stride_ = 0;  // floats per wide x row
  std::size_t k_slot_ = 0;     // floats per K slot of a wide x row
  std::size_t y_stride_ = 0;   // floats per wide y row (epilogue off)
};

}  // namespace

std::unique_ptr<Gemm> CreateDeviceGemm(npu::Format format,
                                       const DeviceGemmOptions& options) {
  return std::make_unique<DeviceGemm>(format, options);
}

}  // namespace privacy_filter
