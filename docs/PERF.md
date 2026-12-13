# Performance of the privacy_filter NPU path (0.1.0 and 0.2.0)

Status: **skeleton, plus the CPU-side facts of 0.2.0** (host-stage changes, the fast-kernel decision, the pack arithmetic). Every table cell below is empty or marked "not run yet"
until a device step fills it in; a figure appears only with its label and the
kit output directory that measured it. Labels: measured / computed / read /
assumed / not run.

## 1. Method

- Device: AMD XDNA NPU (Strix Halo) through Gufo 0.41.0 `BfpGemm` and `Q8Gemm`
  (`<gufo/ext/experimental/npu.hpp>`). No CPU provider is shipped; the CPU
  backend and the emulated number formats are references for tests only.
- Windows: the probe's fixed paragraph repeated to 128, 300, 512 and 4,096
  tokens (`privacy_filter_probe --bench N`), 5 timed runs after the process's
  warm-up run, median reported. 300 tokens is the "short message" size.
  Requests through the served path: `tools/perf/load_client.py` (about 128, 300
  and 512 tokens), p50 and p95 per request.
- Stage times: `privacy_filter_probe --profile` (steady clock per stage and per
  layer); Gufo's own pack / NPU / unpack split with `GUFO_NPU_PROFILE=1` (run
  separately, because it can disturb timings).
- Unit costs without a model: `privacy_filter_npu_microbench` (BfpGemm tiles and
  Q8Gemm jobs at fixed shapes; tiles and jobs are computed by the plan code, the
  times are measured).
- Memory: VmRSS, VmHWM and VmLck of the served process every 0.2 s; CPU time of
  the process from `/proc` (utime + stime) per 1,000 tokens.
- Every device step is one kit job (`tools/perf/payloads/`), at most one at a time
  on the device lane. A job that overlapped a CPU-lane job is marked, and its
  speed figures are not clean.
- Not in any figure: the GPU. No payload of this work opens it.

## 2. Baseline profile (0.1.0 path with stage timers)

Measured on the device, kit job `pfperf-profile-base-20261213T080129Z` (build
`pfperf-base`, the 0.1.0 code at bc4c74a with stage timers only; bfp16, two
BfpGemm instances, 8 host threads). Milliseconds per window, median of runs 1-4
(run 0 is the process's warm-up). Gemm rows are the NPU dispatch including the
host's pack and unpack; the other rows are host CPU time. The job overlapped
CPU-lane jobs (`overlap` marker; CPU-lane jobs held up to 73 GiB and the load
average was about 30): read the ratios, not the last digit. A quiet-host rerun
was not obtained (the CPU lane stayed busy).

| Stage | 128 tokens | 300 tokens | 512 tokens | 4,096 tokens |
|---|---:|---:|---:|---:|
| embed | 0.02 | 0.01 | 0.03 | 0.10 |
| attn_norm | 0.37 | 0.33 | 0.47 | 3.89 |
| qkv_gemm | 6.43 | 7.26 | 7.38 | 20.05 |
| qkv_bias_rope | 0.87 | 1.14 | 1.64 | 11.85 |
| attention | 13.34 | 34.03 | 57.64 | 561.52 |
| o_gemm | 1.50 | 2.08 | 2.35 | 10.28 |
| o_residual | 0.23 | 0.32 | 0.48 | 2.88 |
| mlp_norm | 0.17 | 0.25 | 0.38 | 2.85 |
| router_topk | 0.72 | 1.19 | 1.88 | 14.50 |
| expert_gather | 0.70 | 1.72 | 4.98 | 214.33 |
| gate_up_gemm | 42.98 | 87.61 | 87.37 | 122.40 |
| bias_swiglu | 3.23 | 5.34 | 7.33 | 57.38 |
| down_gemm | 22.78 | 47.32 | 46.90 | 70.89 |
| down_scatter | 0.48 | 0.60 | 1.07 | 11.92 |
| weighted_sum | 1.21 | 1.04 | 1.60 | 119.90 |
| final_head | 0.18 | 0.16 | 0.27 | 2.36 |
| Gemm stages (NPU incl. pack/unpack) | 73.7 | 144.3 | 144.0 | 223.6 |
| host stages | 21.5 | 46.2 | 77.8 | 1,003.5 |
| untimed rest (allocation, page faults) | 2.9 | 5.1 | 7.3 | 228.0 |
| **window wall, median** | **98.1** | **195.5** | **229.1** | **1,455.1** |
| tokens/s | 1,304 | 1,535 | 2,235 | 2,815 |
| process CPU ms per 1,000 tokens | 1,610 | 1,793 | 1,546 | 1,630 |
| expert Gemm Runs / calls per window | 8 / 1,036 | 8 / 1,108 | 8 / 1,074 | 8 / 1,088 |
| Gufo dispatches per window (`GUFO_NPU_PROFILE`) | 32.6 | 54.0 | 54.0 | 56.0 |
| pack / NPU / unpack ms per window (`GUFO_NPU_PROFILE`) | 10.6 / 95.3 / 12.0 | 25.0 / 160.2 / 28.1 | 28.3 / 158.1 / 32.3 | 129.2 / 215.4 / 143.9 |
| VmRSS / VmHWM / VmLck, GiB (probe process) | 7.91 / 7.91 / 0 | 7.91 / 7.91 / 0 | 7.91 / 7.91 / 0 | 7.91 / 8.14 / 0 |

Tokenize, Viterbi and span building (`--bench-text`, one 321-token text through
the whole redactor): 0.42, 0.15 and 0.09 ms. The Gufo profile columns come from
separate runs with `GUFO_NPU_PROFILE=1`, which slows the window (300 tokens:
about 290 ms instead of 195; 4,096 tokens: 3-5 s): use them for the split, not
for the total. VmLck is 0: the BfpGemm arenas are driver buffer objects, not
mlocked pages, so the pinned figure of 0.1.0 (4.92 GiB) is computed, not seen
in VmLck.

What the profile says (measured):
- **Short windows are NPU-bound.** At 128-512 tokens the expert Gemms are 66-74%
  of the window and the NPU itself is busy 95-160 ms per window (Gufo profile).
  Per tile of the real model at 300 tokens: 87.6 ms / 1,108 gate/up tiles (554
  expert calls, 2 tiles each at kp 1,024) = 79 us, 47.3 ms / 554 down tiles (kp
  2,048) = 85 us, pack and unpack included.
- **Long windows are host-bound.** At 4,096 tokens the host stages and the untimed
  rest are 1,231 ms of 1,455 (85%): attention 562, expert_gather 214, weighted_sum
  120, allocation and page faults 228. The NPU is busy 215 ms.
- Host CPU: about 1.6 s of process CPU per 1,000 tokens at every size (8 threads).

Unit costs without a model (same job, `microbench.json`; median of 20 Runs after
5 warm-up Runs; a tile is one 1,024-output group at the padded K of the matrix):

| Matrix (n x k), layout | 8 rows | 128 rows | 512 rows | 1,536 rows |
|---|---:|---:|---:|---:|
| 1,024 x 1,024, same matrix | 58 | 68 | 210 | 134 |
| 1,024 x 1,024, constant stride (batchable) | 36 | 50 | 220 | 136 |
| 2,048 x 1,024, distinct | 43 | 49 | 129 | 120 |
| 1,024 x 2,048, same matrix | 101 | 157 | 379 | 386 |
| 1,024 x 2,048, constant stride | 78 | 140 | 438 | 414 |
| 5,120 x 2,048 (pack 3x4x8 shape), distinct | 89 | 76 | 148 | 149 |
| 5,120 x 4,096 (pack 6x4x8 shape), distinct | 107 | 121 | 230 | 231 |

(us per tile, 32 calls per Run; 8 and 128 rows run on BfpGemm's 128-row program,
512 and 1,536 rows on the 512-row program.)

| Q8Gemm (n x codes) | us per job, 8 / 16 / 64 rows (32 calls) |
|---|---:|
| 1,280 x 640 | 93 / 143 / 133 |
| 1,280 x 1,280 | 133 / 139 / 182 |
| 640 x 640 | 89 / 170 / 135 |
| 640 x 1,280 | 129 / 128 / 120 |

No ENOSPC in the microbench: each of its 36 Q8 cases repeats one fixed call list.
A Run of one 1,024 x 1,024 call costs 0.13-0.29 ms (fixed dispatch cost); 32
calls in one Run bring the 128-row tile to 36-68 us. A 5,120 x 2,048 pack tile
costs 76-89 us on the 128-row program (148 us on the 512-row one) and holds the
outputs of 4 or 8 experts at once.

## 3. Targets, restated from the baseline (before the optimised runs)

Floor of the packed layout (computed from the measurements above): geometry
3x4x8 needs about 700 tiles per 300-token window (88 per layer). At 76-89 us per
tile (128-row program) that is 53-62 ms; at 148 us (512-row program, which
BfpGemm uses once any call of a Run has more than 128 rows) 104 ms. Add the qkv/o
Gemms (9 ms) and the host stages (46 ms on the 0.1.0 path, less with the host
fixes): **the floor at 300 tokens is about 100 ms with the small-band switch and
about 150 ms without it**. The plan's 80 ms target is below that floor and is
withdrawn.

| Window | 0.1.0 path (measured, this host, `pfperf-profile-base`) | Target 0.2.0 (restated) | Stretch |
|---|---:|---:|---:|
| 128 tokens | 98 ms | 85 ms | 70 ms |
| 300 tokens ("short message") | 196 ms | **120 ms** | 100 ms |
| 512 tokens | 229 ms | 160 ms | 140 ms |
| 4,096 tokens | 1,455 ms | 1,000 ms | 800 ms |
| Resident (probe process) | 7.91 GiB | 3.5 GiB | 3.0 GiB |
| Process CPU per 1,000 tokens | 1,546-1,793 ms | 850 ms (half) | - |

The plan's provisional targets (from the busy-host 0.1.0 figures: 60 / 80 / 130 /
1,000 ms) are kept in the plan for the record; the restated ones above are the
ones the results are judged against.

## 4. Results, 0.1.0 next to 0.2.0

| Measure | 0.1.0 | 0.2.0 | Label, kit directory |
|---|---:|---:|---|
| 128 tokens, ms | 135-174 | not run yet | |
| 300 tokens, ms | about 230-260 (interpolated) | not run yet | |
| 512 tokens, ms | 346-387 | not run yet | |
| 4,096 tokens, ms | 1,900-2,030 | not run yet | |
| tokens/s at 4,096 | | not run yet | |
| served request p50 / p95, 300 tokens, ms | not measured | not run yet | |
| requests/s and tokens/s, concurrency 1 and 4 | not measured | not run yet | |
| resident serving (VmRSS), GiB | 8.30 | not run yet | |
| locked memory (VmLck), GiB | 4.92 pinned (two arenas) | not run yet | |
| BfpGemm instances / arena bytes | 2 / 3.65 GB | 1 / 1,632,632,832 B (computed, geometry 3x4x8) | |
| host CPU ms per 1,000 tokens | not measured | not run yet | |
| recall drop against FP32 (gate 0.5 point) | -0.20 / -0.22 (emulated bfp16) | not run yet | |

What moved: rows whose spans differ between 0.2.0 and 0.1.0 on the device are
listed in QUALITY.md (not run yet). The geometry, thread count and switches
chosen by the sweep, with the measured medians that decided them: not run yet.

### 4.1 CPU-side facts of 0.2.0 (cpu-tested; emulated Gemm, shared host, read the ratios)

| Host stage, ms at 300 / 4,096 tokens | 0.1.0 path | 0.2.0 |
|---|---:|---:|
| attention | 56.7 / 842 | 48.6 / 570 |
| expert_gather | 3.6 / 356 | 0.6 / 8.6 |
| weighted_sum | 1.6 / 193 | 1.6 / 14.4 |
| qkv_bias_rope | 1.1 / 41.7 | 0.9 / 8.7 |
| bias_swiglu | 5.6 / 97.6 | 5.8 / 59.0 |

Fast host kernels (`--host-kernels fast`), emulated, 3 rounds, median of 12
steady runs: host stages 689.1 ms (reference) against 711.4 ms (fast) at 4,096
tokens (-3.2%, rule needs +15%) and 58.1 against 51.7 ms at 300 tokens (+11%).
They stay off (QUALITY.md section 9). Packed layout, computed: arena
1,632,632,832 B, one instance, about 2.3 GiB pinned with staging, about 700
tiles per 300-token window (88 per layer) against 2,500 to 3,000.
Device figures for all of these: not run yet.

## 5. Number format: bfp16 against q8 and q8x2

Served format stays bfp16 unless step `pfperf-q8` shows otherwise.

| Format | Emulated quality against FP32 (CPU) | Device ms at 128 / 300 / 512 tokens (steady state) | Note |
|---|---|---|---|
| bfp16 (chosen configuration) | -0.20 / -0.22 point (measured on CPU) | not run yet | |
| q8 | -0.07 point (measured on CPU) | not run yet | one plane |
| q8x2 | 0 (measured on CPU) | 281-777 tokens/s on 0.1.0, then ENOSPC (measured) | two planes |

Method: geometry 1x1x1 (packs are not supported for Q8), one fresh process per
format and size, the same window repeated 6 times so the Q8Gemm instruction
buffers are created once and the later runs are the cached steady state. Q8Gemm
keeps one instruction buffer per distinct call list and never frees one (draft
issue A): a served model with varying request lengths runs into ENOSPC. Rule: if
one-plane q8 beats the chosen bfp16 configuration by more than 20% at 300 tokens,
a fixed-call-list Q8 design is the next release; otherwise bfp16 is confirmed.
The Q8 unit cost per job comes from the microbench. Not run yet.

## 6. Running beside other models

Measured with the served process and the load client (kit steps `pfperf-serve`
and `pfperf-two-npu`).

- Memory: resident, peak resident and locked memory of the serving process, idle
  and under load (section 4); the second NPU user's own figures. Not run yet.
- CPU per 1,000 tokens: server process CPU seconds over a load run divided by
  the tokens served. Not run yet.
- Second NPU user: Qwen3Guard-Stream-0.6B serving on the NPU
  (`gufo serve decision --npu`) beside privacy_filter.

| Phase | Guard-Stream | privacy_filter |
|---|---|---|
| A guard alone, 60 s | pushes/s, p50, p95: not run yet | - |
| B privacy alone, 60 s of 300-token requests | - | requests/s, tokens/s, p50, p95: not run yet |
| C both loaded, 60 s | not run yet | not run yet |
| D both up, only privacy loaded (idle neighbour) | idle | not run yet |

  Whether both servers reached ready (the driver accepted both hardware
  contexts) and any driver error text: not run yet.
- GPU and NPU at once: **prepared, not run.** The payload exists outside the
  repository and the kit's payload directory and refuses to start without the
  owner's explicit approval. Running GPU and NPU work together can hang the
  machine (ROCm/TheRock issue 8709) and the fabric-clock hold is not deployed on
  this host. No figure about it exists.

## 7. Not run

Everything above marked "not run yet" until its step ran. Standing list for the
release: the GPU+NPU concurrent run (prepared, not run, owner's decision); a long
soak; a quiet-host repeat if the host was busy; attention on the NPU and request
batching in the provider (measured by `--bench-batch` only; not built); the
upstream asks A, B and C (drafted, not posted).
