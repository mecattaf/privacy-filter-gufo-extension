# NPU backend: placement, plan arithmetic, emulation

Updated 2026-12-11; device results of 2026-12-13 are in STATUS.md "NPU on
the device" and QUALITY.md section 8. Section 7 (0.2.0, packed experts, one
BfpGemm instance) was added afterwards; sections 3 and 5 describe the 0.1.0
layout (pack geometry 1x1x1, which the code still supports) and are kept as
the baseline. Section 7 was measured on the device on 2026-12-13 (PERF.md, STATUS.md "0.2.0 on the device"). Evidence labels as in [STATUS.md](STATUS.md). **Nothing in
this plan ran on an NPU when it was written.** The machine it was built on
then had no XDNA device node (`/sys/class/accel` was empty, there was no
`/dev/accel`), and no step of that work opened an NPU or GPU. Everything
below is either read from Gufo's source, computed by the plan library
(`src/privacy_filter/npu_plan.*`, checked by `privacy_filter.npu_unit`),
or measured on the CPU with the NPU number formats emulated.

Sources read: Gufo v0.41.0 (`06aea4c2`, MIT) `src/platform/npu/{bfp_gemm,
q8_gemm, host_ops, npu}.{hpp,cpp}`, the core kernels
`src/platform/npu/kernels/{bfpgemm,q8gemm}`, `docs/internal/npu.md`,
`docs/extension-api.md` "NPU programs"; `gufo-org/lfm3-gufo-extension`
`npu/{dense,runtime,d1}.cpp` at `cd7b8514` (identical to `53d92491` for these
files); Gufo `src/models/embedding_gemma2/npu/encoder_npu.cpp`. Line numbers
below are Gufo v0.41.0 unless a file says otherwise.

## 1. What runs where

| Step | Where | Code |
| --- | --- | --- |
| Token embeddings, RMSNorm, interleaved YaRN RoPE, banded attention with sinks | host, the CPU backend's FP32 kernels | `npu_backend.cpp` over `cpu_kernels.cpp` |
| q/k/v (stacked, 1152 x 640) and o (640 x 896) projections | Gemm: one Run each per layer | `npu_backend.cpp` `Attention` |
| Router (FP32, 128 x 640), top-4 softmax | host; routing is the CPU backend's (checked: identical choices in the fp32 host path, section 6) | `Experts` |
| Expert gate/up (stacked, 1280 x 640) and down (640 x 640) | Gemm, grouped: rows sorted by expert, **one Run with up to 128 gate/up calls and one with up to 128 down calls per layer** | `Experts` |
| Biases, clamped SwiGLU, weighted scatter-add, residual | host | `Experts` |
| Final norm, classifier (33 x 640), Viterbi, spans | host | as the CPU backend |

The Gemm (`gemm.hpp`) has two implementations behind one host path:
`gemm_device.cpp` (Gufo's `BfpGemm` or `Q8Gemm` through
`<gufo/ext/experimental/npu.hpp>`; **compiled, never run**) and
`gemm_emulated.cpp` (the same number format computed on the CPU,
`npu_formats.cpp`; an `fp32` variant runs the CPU backend's kernels and
reproduces the CPU backend bit for bit).

The provider serves the NPU backend only, in bfp16 (`--npu` is accepted
and changes nothing), and only after `gufo::npu::ProbeDevices()` (a sysfs
scan of `/sys/class/accel/*/device/driver` for `amdxdna`; nothing is
opened) finds a device; otherwise it refuses to start with "privacy-filter
serves on the AMD XDNA NPU only: no AMD XDNA NPU on this machine". The CPU
backend remains in the library as the tests' and tools' reference. (This
paragraph described a CPU default and `--privacy-filter-backend` before
the 2026-12-13 release decisions; STATUS.md has the history.)

## 2. Shapes (from the real safetensors header)

`tests/fixtures/model-header.json` is the 15,536-byte JSON header of
`model.safetensors` at `7ffa9a04` (SHA-256 `03a00788...`; the test checks it
against the model directory when the model is present). From it
(`privacy_filter.npu_unit`, **cpu-tested**):

| Quantity | Value |
| --- | --- |
| layers, hidden, experts, intermediate | 8, 640, 128, 640 |
| q / k / v outputs | 896 / 128 / 128 |
| expert parameters (8 x 128 x (1280 x 640 + 640 x 640)) | 1,258,291,200 |
| attention projection parameters (8 x (1152 x 640 + 640 x 896)) | 10,485,760 |
| all parameters in the file | 1,399,486,865 |

## 3. Weight arenas and pinned memory

Each program keeps its matrices in one weight arena, laid out its own way
(padding included). Per matrix (**cpu-tested**, `privacy_filter.npu_unit`):

| Matrix | BfpGemm bytes | Q8Gemm one plane | Q8Gemm two planes |
| --- | ---: | ---: | ---: |
| expert gate/up, 1280 x 640 | 2,359,296 | 1,392,640 | 2,088,960 |
| expert down, 640 x 640 | 1,179,648 | 835,584 | 1,253,376 |
| q/k/v, 1152 x 640 | 2,359,296 | 1,392,640 | 2,088,960 |
| o, 640 x 896 | 1,179,648 | 835,584 | 1,671,168 |

Rules replicated (`npu_plan.cpp`): BfpGemm pads K to a multiple of 512 and
the outputs to groups of 1,024, at 2,304 words per 64 x 128 tile
(`bfp_gemm.cpp:116-122`); 640 inputs become 1,024 and 1,280 (or 640) outputs
become 2,048 (or 1,024), so the arena holds 2.56 times the 9-bytes-per-8
ideal. Q8Gemm stores 4,352-byte records per 4,096 codes, K in chunks of 512,
outputs in tiles of 256 split into parts, each part rounded to 4 KiB
(`q8_gemm.cpp:89-168`); two planes double the codes (lfm3 `npu/dense.cpp:66-90`).

All layers (**cpu-tested**):

| Format | Program | Experts as laid out | Ideal | Dense | Limit | Fits one arena | Arenas | Pinned total |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| bfp16 (bfp16ebs8) | BfpGemm | 3,623,878,656 (3.375 GiB) | 1,415,577,600 (1.32 GiB) | 28,311,552 | 2 GiB | **no** | 2 x 1,826,095,104 (4 layers each) | 5,287,968,768 (4.92 GiB) |
| q8 | Q8Gemm | 2,281,701,376 (2.125 GiB) | 1,336,934,400 | 17,825,792 | 4 GiB | yes | 1 x 2,299,527,168 | 2,333,081,600 (2.17 GiB) |
| q8x2 | Q8Gemm | 3,422,552,064 (3.19 GiB) | 2,673,868,800 | 30,081,024 | 4 GiB | yes | 1 x 3,452,633,088 | 3,486,187,520 (3.25 GiB) |

Pinned memory counts the arenas plus each program instance's staging: per
BfpGemm instance 6 lanes of 64 MiB A + 64 MiB C staging and two 1 MiB
instruction buffers (`bfp_gemm.cpp:800-806`), 780 MiB; per Q8Gemm 16 + 16 MiB
(`q8_gemm.cpp:32-33`). Not counted: Q8Gemm's cached instruction streams
(below) and XRT's own buffers.

**Finding: the bfp16 experts do not fit one BfpGemm arena.** The brief's
estimate (9 bytes per 8 values, about 1.32 GiB) ignores BfpGemm's padding;
as laid out they need 3.375 GiB against the 2 GiB limit
(`bfp_gemm.cpp:49`, checked in `Open` at `:807`). Proposed split, and what
`gemm_device.cpp` implements from `npu::PlanArena`: **two BfpGemm instances
of four layers each (1.70 GiB arenas)**, each with its own staging. Costs,
not measured: 780 MiB more pinned memory, up to four hardware contexts,
and a switch between the instances twice per forward (layers 3 to 4, and 7
to 0 of the next window); `docs/internal/npu.md` gives 2 to 3 ms per context
switch (assumed to apply here). Up to four because each `BfpGemm::Open`
loads `bfpgemm` and, when it is installed, `bfpgemm_s`
(`bfp_gemm.cpp:788-799`; Gufo 0.41.0 installs both,
`cmake/GufoNpuDesignList.cmake:12`), and each `Program::Load` creates its
own `xrt::hw_context` (`xrt_backend.cpp:101`): two instances hold up to
four contexts at once. Whether the driver accepts four at once, alone or
beside another NPU user, is not known here; `docs/HARDWARE.md` N1 records
it. Alternatives not taken: Q8Gemm fits one
arena in either Q8 format but suits the expert calls less (section 5); a
bfp16 layout without the 1,024-output padding would need a new design.

## 4. The emulation and what it assumes

`npu_formats.cpp` packs weights exactly as the host code does and computes
the products the way the core kernels are written; extension.cmake builds
it with `-ffp-contract=off` (Gufo's build passes no `-march`, so its host
code has no FMA contraction either).

- **bfp16** (BfpGemm): weights and each activation row are encoded with
  Gufo's own `host::EncodeBfp16Blocks` (8 values share the largest biased
  exponent; int8 mantissas `nearbyint(v * 2^(133 - e))` clamped to
  [-128, 127]; blocks with exponent below 6 encode as zero;
  `host_ops.cpp:440-479`). C starts at zero (`bfpgemm.py:127`); per 64
  inputs the kernel loads C (bf16) into an fp32 accumulator, adds the eight
  8-value block products in k order and stores C back as bf16 with
  round-to-nearest-even (`bfpgemm.cc:59, 84-140`); the output is that bf16
  value.
- **q8 / q8x2** (Q8Gemm): weights quantized from BF16 in blocks of 32 with an
  f16-rounded scale `max|v|/127` and codes `lround(v/d)` (lfm3
  `npu/dense.cpp:54-63`); q8x2 adds a second plane holding the residual's
  codes and repeats x (`:66-90`, `:129-145`). Per K slice and output the
  block scales become int16 fractions `u` of the slice's largest scale
  (`q8_gemm.cpp:89-168`); each activation row is quantized per slice to
  int16 with scale `max|x|/32767`, half away from zero (`:262-284`); the core
  computes int32 dots of 32 int16 x int8 products, multiplies by `u` into a
  64-bit accumulator and emits `floor(acc / 2^24)` and `acc mod 2^32`
  (`q8gemm.cc:46-94`); the host joins them in float and scales
  (`q8_gemm.cpp:310-364`).

Assumed, not verified on hardware: that the AIE vector units compute these
exactly as the kernel source reads (block dots exact, one fp32 rounding per
accumulated block product in k order for bfp16, no saturation of the int64
accumulator for q8); denormal handling on the core (the emulation follows
IEEE fp32 with denormals); that BfpGemm's 8 output columns and Q8Gemm's
tiles do not change accumulation order across outputs (each output is
independent in the source). `docs/HARDWARE.md` item N2 checks this layer by
layer.

Format-level error on random BF16 matrices with Gaussian activations
(maximum |y - y_double| over |x||w|, `privacy_filter.npu_unit`,
**cpu-tested**): q8 6.0e-4 to 8.5e-4, q8x2 1.2e-5 to 2.2e-5, bfp16 1.2e-3 to
1.6e-3.

## 5. Runs, dispatches and the choice of program

How one Run becomes dispatches (read, replicated in `npu_plan.cpp`):

(Device finding, 2026-12-13: BfpGemm's dispatch generator accepts a batch
stride of at most 2^20 words, which `Plan` does not check; the extension
now orders each Run's calls so that matrices further apart are never
neighbours (`npu::BfpBatchSafeOrder`, STATUS.md "NPU on the device").
`PlanBfpRun` below does not model that order, so its job counts for the
expert Runs are lower bounds. The timings in this section stay assumed;
measured tokens/s are in QUALITY.md section 8.)

- **BfpGemm** (`Plan`, `bfp_gemm.cpp:382-453`; `Add`, `:346-380`): calls
  whose rows fit one band (512 rows for `bfpgemm`, 128 for `bfpgemm_s`),
  whose matrix has one output group (at most 1,024 outputs) and whose
  matrices lie at a constant arena stride are batched, **up to 64 calls per
  job** (`kMaxRepeat`, `:42`, and the 64 MiB A staging, `:393-395`). Other
  calls become one job per band block and output group. Jobs share a
  dispatch until the 64 MiB A or C staging is full (`:359-366`); one Run
  issues its dispatches back to back on one lane (`:672-778`). Templates are
  cached per job shape and patched, so the cache stays bounded. For these
  matrices: the 640-output down projections of consecutive experts batch 64
  at a time; gate/up (1,280 outputs, two groups) cannot batch, one job each,
  32 per dispatch at 512-row bands (2 MiB of C each) and 128 at 128-row
  bands. The program switches to `bfpgemm_s` only after four consecutive
  Runs of at most 128 rows (`:153-168`; about 2.3 ms per switch).
- **Q8Gemm** (`Plan`, `q8_gemm.cpp:172-206`): every call is cut into jobs of
  8G rows, G = max(1, min(8 / (2 kc), 32 / nt)): 16 rows for one plane, 8
  rows for two-plane gate/up (kc = 3); each job streams its whole matrix
  part. Jobs share a dispatch until the 16 MiB staging is full. Each
  dispatch's instruction stream is cached under the key (dispatch index,
  every call's id and rows) (`:84`, `:208-258`, `:375-377`): with
  data-dependent expert row counts nearly every grouped Run is a new key,
  so the cache, and the instruction buffers it holds, grows without bound
  (**finding**, read; it would need an eviction or a shape-keyed template
  in Gufo).

Per forward window with evenly spread routing (**cpu-tested**, plan
arithmetic; `privacy_filter.npu_unit` prints the full table):

| Window | Variant | Runs | Dispatches | Expert dispatches | Jobs | Rows computed / asked |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 128 | bfp16, grouped | 32 | 35 | 19 | 1,056 | 30.7 |
| 128 | bfp16, one Run per expert product | 2,064 | 2,064 | 2,048 | 2,064 | 25.9 |
| 128 | q8, grouped | 32 | 32 | 16 | 2,176 | 1.80 |
| 128 | q8x2, grouped | 32 | 32 | 16 | 2,304 | 1.80 |
| 512 | bfp16, grouped | 32 | 64 | 48 | 1,056 | 25.8 |
| 512 | bfp16, one Run per expert product | 2,064 | 2,064 | 2,048 | 2,064 | 6.83 |
| 512 | q8, grouped | 32 | 40 | 24 | 2,560 | 1.00 |
| 512 | q8x2, grouped | 32 | 40 | 24 | 5,120 | 1.00 |
| 4,096 | bfp16, grouped | 32 | 64 | 48 | 1,064 | 3.40 |
| 4,096 | bfp16, one Run per expert product | 2,064 | 2,064 | 2,048 | 2,072 | 1.03 |
| 4,096 | q8, grouped | 32 | 184 | 144 | 20,480 | 1.00 |
| 4,096 | q8x2, grouped | 32 | 184 | 144 | 40,960 | 1.00 |

"Rows computed / asked": rows the program computes (BfpGemm pads every call
to whole 512- or 128-row bands; Q8Gemm to 8-row groups) over rows asked
for. One Run per expert product is the naive dispatch the grouping
replaces: 2 Runs per active expert per layer.

With the measured routing of the frozen evaluation's natural text
(`privacy_filter_eval --plan-stats` over the CPU backend's router choices;
**measured** routing, plan arithmetic on top):

Routing measured on the CPU backend (identical to opf's on the gated
sets), CPU FP32 runs of `privacy_filter_eval --plan-stats` at windows of
128, 512 and 4,096 tokens over `spy-packed` (the 200 SPY rows joined into 26
texts of at least 4,096 tokens; full windows only), and at the default
4,096-token window over the natural requests of the fixtures, PII-Masking-300k
and SPY sets (505 windows, 291 tokens each on average). Per window:

| Windows | Variant | Runs | Dispatches | Expert dispatches | Jobs | Most calls in one dispatch | Rows computed / asked | Program switches |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 870 x 128 tokens | bfp16, grouped | 32 | 32.0 | 16.0 | 1,016 | 125 | 22.0 | 0.00 |
| | bfp16, per expert | 1,759 | 1,759 | 1,743 | 1,759 | 1 | 22.0 | 0.00 |
| | q8, grouped | 32 | 32.0 | 16.0 | 1,906 | 125 | 1.78 | - |
| | q8x2, grouped | 32 | 32.0 | 16.0 | 2,275 | 125 | 1.78 | - |
| 211 x 512 tokens | bfp16, grouped | 32 | 67.8 | 51.8 | 1,054 | 64 | 25.5 | 0.06 |
| | bfp16, per expert | 2,037 | 2,037 | 2,021 | 2,037 | 1 | 6.75 | 16.2 |
| | q8, grouped | 32 | 40.0 | 24.0 | 3,586 | 128 | 1.18 | - |
| | q8x2, grouped | 32 | 40.0 | 24.0 | 6,032 | 128 | 1.18 | - |
| 26 x 4,096 tokens | bfp16, grouped | 32 | 75.2 | 59.2 | 1,085 | 64 | 3.42 | 0.35 |
| | bfp16, per expert | 2,064 | 2,064 | 2,048 | 2,079 | 1 | 2.69 | 283 |
| | q8, grouped | 32 | 184 | 144 | 21,444 | 29 | 1.02 | - |
| | q8x2, grouped | 32 | 184 | 144 | 41,861 | 30 | 1.02 | - |
| 505 natural requests | bfp16, grouped | 32 | 49.9 | 33.9 | 964 | 121 | 26.1 | 0.22 |
| | bfp16, per expert | 1,654 | 1,654 | 1,638 | 1,656 | 1 | 9.58 | 9.18 |
| | q8, grouped | 32 | 36.7 | 20.7 | 2,490 | 128 | 1.30 | - |
| | q8x2, grouped | 32 | 36.6 | 20.6 | 3,789 | 128 | 1.30 | - |

Program switches: BfpGemm's `bfpgemm` / `bfpgemm_s` changes, each about
2.3 ms by Gufo's comment. The plan JSON per set is in
`docs/evidence/privacy-npu/plan/`.

**Program for the expert calls: BfpGemm (bfp16).** Grouping turns about 1,650 to 2,060 Runs
per window into 32 and the dispatches into 32 to 75, whatever the window.
For the expert calls BfpGemm needs about 1,000 to 1,100 jobs per window at
every window size, each a 512- or 128-row band against a 1,024-output tile;
Q8Gemm needs 2,500 to 42,000 jobs of 8 or 16 rows, each streaming a whole
expert matrix part, and its instruction-stream cache grows with every new
combination of expert row counts. At Gufo's figures (assumed, not measured
here: 43 us per 512 x 1,024 tile at K = 512 and 92 us at K = 2,048, so about
60 us at this model's padded K = 1,024 by interpolation; about 80 us per
Q8Gemm job) a 4,096-token window's products cost on the order of 0.2 s on
BfpGemm (3,285 tiles) and 1.7 s (q8) to 3.4 s (q8x2) on Q8Gemm, against
about 1.6 s for the whole forward on 8 CPU threads; only BfpGemm could beat
the CPU.

Products only, from the measured-routing plans above and Gufo's figures
(**assumed**: 60 us per BfpGemm tile at any band, which overstates 128-row
tiles; 80 us per Q8Gemm job; 90 us per dispatch; host work, transfers and
context switches not counted), against the CPU backend's whole forward at
2,280 to 2,640 tokens/s on 8 threads (**measured**, QUALITY.md section 4):

| Windows | bfp16: tiles, s per window, tokens/s | q8: s per window, tokens/s | q8x2: s per window, tokens/s |
| --- | --- | --- | --- |
| 128 tokens | 2,639, 0.16, 790 | 0.16, 820 | 0.18, 690 |
| 512 tokens | 3,056, 0.19, 2,700 | 0.29, 1,760 | 0.49, 1,050 |
| 4,096 tokens | 3,285, 0.20, 20,100 | 1.73, 2,370 | 3.37, 1,220 |
| natural requests (291 tokens on average) | 2,488, 0.15, 1,890 | 0.20, 1,440 | 0.31, 950 |

So only BfpGemm could beat the CPU, and on these assumptions only at
windows of about 512 tokens or more; on short requests every format's
products alone are slower than the whole CPU forward. This backend does
not join requests from different callers into one window, so short
requests stay short windows. Its cost is padding:
grouped Runs pad expert calls to whole bands, 3.4 times the rows at 4,096
tokens (the q/k/v and o Runs between them keep BfpGemm on its 512-row
program) and about 22 to 26 times at short windows (a few rows per expert in
128-row bands). Two refinements left for the hardware phase: put the
experts in their own BfpGemm instance so that their short Runs can use the
128-row program, and measure whether tiles at 128-row bands are cheaper in
proportion. The emulated quality of each format is in QUALITY.md section 6;
the default format is chosen there.

No timing in this document is measured: Gufo's notes give about 90 us per
BfpGemm dispatch and 43 to 92 us per 512 x 1,024 tile (`docs/internal/npu.md`),
and about 80 us per Q8Gemm job (q8gemm README); tokens per second on the
NPU are open until `docs/HARDWARE.md` item N4 runs.

## 6. Emulated quality

See [QUALITY.md](QUALITY.md) section 6 for the per-format results on the
frozen evaluation and the choice of the default format.

## 7. 0.2.0: packed experts and one instance (computed, cpu-tested, then measured on the device)

Why: a BfpGemm tile costs the same whether it holds 9 useful rows or 512,
and the 0.1.0 layout padded K 640 to 1,024 and the outputs 640 / 1,280 to
1,024 / 2,048, so a 300-token window computed 22 to 26 times the rows it
needed and streamed 2.56 times the weight bytes the format needs. The device
profile of 0.1.0 (about 91 us per tile at padded K 1,024, a 4,096-token
window with three quarters of its time in host code) is in PERF.md.

**Pack.** One BfpGemm matrix holds `k_slots x o_slots` experts. Member
`m = o_slot * k_slots + k_slot` occupies inputs `[k_slot*640, k_slot*640+640)`
and outputs `[o_slot*n, o_slot*n+n)` (n = 1,280 gate/up, 640 down); other
cells of its rows and columns belong to other members; missing members of the
last pack are zero. BF16 bit patterns are copied (`BuildPackBf16`), nothing is
re-rounded. A token routed to an expert goes into its pack's call as one
row that is zero except for its 640 inputs at the expert's K slot; only the
expert's output slot is read back (`Call::epilogue`, or the full `y` and a
slice with `--no-epilogue`). All pairs of all experts of a pack share the
band, one call per active pack.

**Why results do not move** (read from the kernel, confirmed on the CPU, to
be confirmed on the device): rows are encoded in blocks of 8 values and 640 is
a multiple of 8; the kernel accumulates per 64 inputs in K order and stores C
as bf16 after each 64, and 640 is a multiple of 64; zero chunks before leave C
at zero and zero chunks after re-store an unchanged bf16 value; outputs are
independent. The emulation computes each row against its own member matrix
exactly as 0.1.0 does, so it is independent of the geometry and its cost does
not grow. `privacy_filter.npu_unit` checks the wide product against every
member's own product bit for bit.

**Geometries** (`PackGeometry{k_slots, o_slots_gate_up, o_slots_down}`, load
time parameter, default 3x4x8; arena bytes exact, `PackArenaBytes`; one
BfpGemm instance holds at most 2 GiB):

| Geometry | gate/up pack n x k (groups, kp) | Packs per layer, gate/up + down | Arena, 8 layers | Instances | Tiles per layer, short window | Fill |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1x1x1 (0.1.0) | 1,280 x 640 (2, 1,024) | 128 + 128 | 2 x 1,826,095,104 | 2 | up to 387 | 39% |
| 3x1x1 | 1,280 x 1,920 (2, 2,048) | 43 + 43 | 2,463,105,024 | 2 | 132 | 59% |
| 3x2x4 | 2,560 x 1,920 (3, 2,048) | 22 + 11 | 1,896,873,984 | 1 | 102 | 75% |
| **3x4x8 (default)** | 5,120 x 1,920 (5, 2,048) | 11 + 6 | **1,632,632,832 (1.52 GiB)** | 1 | 88 | 88% |
| 6x4x8 | 5,120 x 3,840 (5, 4,096) | 6 + 3 | 1,727,004,672 | 1 | 48 | 83% |
| 1x4x8 | 5,120 x 640 (5, 1,024) | 32 + 16 | 2,293,235,712 | 2 | 243 | 62% |

Pinned memory with the default: the arena plus one instance's staging
(780 MiB, section 3) = about 2.3 GiB, against 4.92 GiB. Tiles per window at 300
tokens fall from about 2,500 to 3,000 to about 700. A tile at kp 2,048 costs
more than one at kp 1,024 (Gufo's notes: 43 us at K 512, 92 us at K 2,048;
about 91 us at kp 1,024 measured on 0.1.0), so the expected gain at short
windows is 2 to 3 times. Measured (PERF.md section 4.1, one interleaved job):
1.72 times at 300 tokens, 1.52 at 512, none at 128 (every pack is active and
each kp 2,048 tile is dearer). At 4,096 tokens the packed layout needs about
as many tiles as 0.1.0 (348 against 410 per layer, each dearer): measured, the
packed expert Gemms there cost 497 ms against 263 ms at 1x1x1 (sweep job,
under CPU-lane load), and the window
still gains 1.58 times from the host changes below, not from packing. On the
device the packed product equals the unpacked one bit for bit (21 of 21 cases,
layer 0 and logits). Q8 formats
do not support packs (geometry must be 1x1x1; a clear error otherwise).

**One instance** instead of two: no instance switch inside a window (the two
switches per window of section 3 disappear), 780 MiB less staging, two
hardware contexts (`bfpgemm` and `bfpgemm_s`) instead of up to four. Whether
the driver accepts two beside another NPU user is a device check
(RECIPES.md, `pfperf-two-npu`).

**Host changes** (no change of arithmetic unless `host_kernels = fast`):
every per-window and per-layer vector is a grow-only member buffer; the
mapped expert tables are released after the last upload
(`ReleaseMappedPages`; not for the fp32 emulation, which multiplies by them
in place); `Backend::ForwardBatch` runs several windows in one pass (used by
`--bench-batch`, not by the provider); `small_band_max_tokens` cuts every call
into pieces of at most 128 rows for short windows so BfpGemm stays on its
128-row program (it enters it on the 4th consecutive short Run); the device
Gemm calls `npu::BfpBatchSafeOrder` before every Run, as in 0.1.0. Pairs are
sorted by (pack, expert), and the device Gemm requires the packed calls of one
Run to share their K slot layout.

**Fast exp** (`host_kernels = fast`): a fixed-polynomial vector `exp`
(measured max relative error 8.1e-8) for the attention softmax and the SwiGLU
sigmoid. Off in 0.2.0: QUALITY.md section 9.
