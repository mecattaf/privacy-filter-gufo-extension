# Performance of the privacy_filter NPU path (0.1.0 and 0.2.0)

Status: **measured on the device, 2026-12-13** (Strix Halo NPU, Linux
7.4.0-rc6, `amdxdna`, firmware 1.1.2.65, Gufo 0.41.0). Every figure carries its
label and the kit job that measured it; the job outputs are in
`evidence/npu-perf/<job>/`. Labels: measured / computed / read /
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

### 4.1 Speed: 0.1.0 path against 0.2.0 in one job (the claim)

Kit job `pfperf-ab-20261213T081222Z`: the baseline build (0.1.0 path) and the
0.2.0 build with the sweep's choice (pack 3x4x8, 8 threads, epilogue,
reference host kernels, no small band), one fresh process each, alternating,
3 rounds x 5 timed runs (run 0 of each process left out): 12 runs per cell. The
CPU lane was idle for the whole job (no `overlap` marker; 0 GiB of CPU-lane jobs
at admission), so these are the quiet-host figures. Measured.

| Window | 0.1.0 path, ms | 0.2.0, ms | Speedup | Restated target (section 3) |
|---|---:|---:|---:|---|
| 128 tokens | 93.5 | 97.5 | 0.96 | 85 ms: **missed** |
| 300 tokens | 203.5 | **118.5** | **1.72** | 120 ms: met |
| 512 tokens | 240.5 | 158.0 | 1.52 | 160 ms: met |
| 4,096 tokens | 1,447.5 | 917.5 | 1.58 | 1,000 ms: met (stretch 800 missed) |
| tokens/s at 300 / 4,096 | 1,474 / 2,830 | 2,532 / 4,464 | | |
| probe process VmRSS steady, GiB | 7.91 | 2.93 (3.29 after a 4,096-token window) | | 3.5: met |
| probe process VmHWM (peak, during load), GiB | 7.91-8.14 | 5.31 | | |
| process CPU ms per 1,000 tokens (128 / 300 / 512 / 4,096) | 1,419 / 1,820 / 1,632 / 1,534 | 1,270 / 1,340 / 1,419 / 1,458 | | half (about 850): **missed** |
| load seconds (model already in the page cache) | 1.7-2.2 | 2.4-2.6 | | |
| BfpGemm instances / expert arena | 2 / 2 x 1,826,095,104 B | 1 / 1,632,632,832 B | | |

The 128-token window does not gain: with about 65 active experts per layer
every pack is active, so 3x4x8 computes about as many tiles as 1x1x1 at kp 2,048
instead of 1,024 (section 2 unit costs). The process CPU time falls 5-26%, not
by half: attention stays on the host and BfpGemm's worker threads spin while the
NPU runs.

### 4.2 Served through the installed module (evidence b and c)

Kit job `pfperf-serve-20261213T085032Z`: the release build (1ea3566, tables
released per layer) installed into an empty store, `gufo serve decision` with
no provider option, `tools/perf/load_client.py` against it. CPU lane idle (no
`overlap`). Request sizes are the client's fixed texts of about 128, 300 and
512 tokens (token counts estimated by the client from the text length).
Server CPU: utime + stime of the server process over each load run.

| Measure | 0.1.0 (`priv-npu-dt-20261213T012203Z`) | 0.2.0 |
|---|---:|---:|
| load to ready (weights in the page cache) | 2.0 s | 2.5 s |
| `gufo decide`, example request | 3 spans | 3 spans (decision 60 ms) |
| 128-token requests, 20 sequential: p50 / p95 | not measured | 101 / 107 ms (9.8 requests/s) |
| 300-token requests, 50 sequential: p50 / p95 | not measured | **125 / 129 ms** (8.0 requests/s, 2,400 tokens/s) |
| 512-token requests, 20 sequential: p50 / p95 | not measured | 162 / 168 ms (6.1 requests/s, 3,138 tokens/s) |
| 300-token requests, concurrency 4 for 60 s | not measured | 485 requests, 8.0 requests/s, p50 / p95 497 / 511 ms (one request at a time; the rest wait) |
| server CPU per 1,000 tokens (128 / 300 / 512 / 300 at concurrency 4) | not measured | 1.23 / 1.46 / 1.46 / 1.46 s |
| resident while serving, VmRSS / VmHWM | about 8 GiB / 8.0 GiB | **3.08 / 3.27 GiB** |
| service check (gate 6): peak resident, limit 4 GiB | 8.30 GiB: **fails** | **3.48 GiB: passes** |
| 24 concurrent requests equal to sequential | 24/24 | 24/24 |
| one 131,072-character request | 200 in 18.9 s | 200 in 12.7 s (3,551 spans, as 0.1.0) |
| VmLck | not sampled | 0 (BfpGemm arenas are driver buffers, not mlocked pages) |

The first serve run of the night (`pfperf-serve-20261213T083224Z`, build
f8b2938, tables released only after the last layer) gave the same latencies
(p50 122 ms at 300 tokens) and the same 3.07 GiB while serving, but a 5.32 GiB
peak during load, so gate 6 failed there. Releasing each layer's expert tables
right after its upload (1ea3566) removed that peak; the gate was rerun on that
build (`pfperf-gate-20261213T084441Z`, identical results).

### 4.3 The sweep (choice of geometry, threads and switches)

Kit job `pfperf-sweep-20261213T080543Z`, new build, one process per geometry
and size, 5 timed runs, median of runs 1-4, 8 threads. **Measured under
CPU-lane load** (`overlap`; a niced reference job used about 15 cores): host
stages that the code change does not touch ran about 1.5 times slower than in
the A/B job. The ratios between geometries decide; the absolute figures are not
the claim (section 4.1 is).

| Geometry | 128 | 300 | 512 | 4,096 | Expert arena | One instance | VmRSS / VmHWM GiB | Eligible |
|---|---:|---:|---:|---:|---:|---|---|---|
| 1x1x1 | 130 | 280 | 333 | 1,186 | 3.65 GB | no (2) | 5.56 / 7.90 | no |
| 3x1x1 | 129 | 254 | 312 | 1,353 | 2.46 GB | no (2) | 4.46 / 6.80 | no |
| 3x2x4 | 107 | 207 | 261 | 1,369 | 1,896,873,984 B | yes | 3.18 / 5.52 | yes |
| **3x4x8** | 135 | **185** | 240 | 1,522 | 1,632,632,832 B | yes | 2.93 / 5.31 | yes, **chosen** |
| 6x4x8 | 129 | 179 | 260 | 1,921 | 1,727,004,672 B | yes | 3.02 / 5.47 | no (4,096 more than 10% above the baseline 1,455) |

(ms per window.) Rule (plan section 4): the lowest 300-token median among
one-instance geometries whose 4,096-token median is at most 10% above the
baseline (1,455 ms, `pfperf-profile-base`), within 3% the smaller arena. 6x4x8
fails the 4,096 bound; 3x4x8 beats 3x2x4 at 300 tokens. All five geometries
give the same logits checksum at 300 tokens (`796e28107406b13c`), which is also
the 0.1.0 path's checksum on the device: the packed product reproduces the
unpacked one on the NPU.

Switches at 300 tokens with 3x4x8 (same job, median of runs 1-4):

| Variant | ms | Decision rule | Result |
|---|---:|---|---|
| 8 threads (default) | 185 | smallest thread count within 10% of the best | 8 kept (2: 336, 4: 261) |
| `--no-epilogue` (plain y path, slice on the host) | 396 | default unless the other is 10% faster | epilogue kept |
| `--small-band-max-tokens 512` (calls cut to 128 rows) | 182 | same | 1.6% faster: off kept |
| `--host-kernels fast` against `reference` | 182 / 181 | same, and only if the CPU rule allowed it | reference kept |
| `--bench-batch 4` (four 300-token windows in one pass) | 464 per batch = 116 per window | measured only | 1.6x throughput; the provider does not batch in 0.2.0 |

`--bench-batch 4` also checks on the device that one pass over four windows
gives the same logits as four passes (yes). Every choice equals the compiled
default, so no rebuild was needed: the measured build is the staged one.

Why packed loses at 4,096 tokens: every routed row is computed against the
whole pack (4 gate/up or 8 down experts' outputs), so the expert Gemms take
259 + 238 ms against 170 + 93 ms at 1x1x1 in the same job; at short windows the
saving of nearly empty tiles is larger than that cost.

### 4.4 CPU-side facts of 0.2.0 (cpu-tested; emulated Gemm, shared host, read the ratios)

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
Device figures: sections 4.1 and 4.2.

## 5. Number format: bfp16 against q8 and q8x2

Kit job `pfperf-q8-20261213T083612Z` (CPU lane idle): `privacy_filter_probe` on
the device, geometry 1x1x1 (packs need bfp16), one fresh process per format and
size, the same window 6 times so the Q8Gemm instruction buffers are created on
the first run and the later runs are the cached steady state; median of runs
1-5. bfp16 rows from the A/B job (section 4.1). Measured.

| Format | Emulated quality against FP32 (CPU) | Device ms at 128 / 300 / 512 tokens, steady state | Resident | Load |
|---|---|---:|---:|---:|
| **bfp16, 0.2.0 (3x4x8)** | -0.20 / -0.22 point; on the device -0.20 / -0.29 | **97.5 / 118.5 / 158.0** | 2.93 GiB | 2.5 s |
| bfp16, 0.1.0 layout (1x1x1) | same spans as 3x4x8 (section 4.3) | 93.5 / 203.5 / 240.5 | 7.91 GiB | 1.9 s |
| q8 (one plane) | -0.07 / 0 point | 124 / 237 / 359 | 2.83 GiB | 6.2 s |
| q8x2 (two planes) | 0 / 0 point | 181 / 367 / 590 | 3.91 GiB | 11.4 s |

Q8Gemm unit cost (microbench, section 2): 89-182 us per job, against 36-89 us
per BfpGemm tile on the 128-row program. No ENOSPC here: every process repeats
one window, so it creates one set of instruction buffers. A served model sees
varying request lengths and creates a new set per new shape, which is what ran
out of buffer space in 0.1.0 (draft issue A).

**Answer: bfp16 is the right format for this model on this NPU.** One-plane q8
is 2.0 times slower than the 0.2.0 bfp16 configuration at 300 tokens (237
against 118.5 ms; the rule asked for q8 to be more than 20% faster), and it is
slower than the 0.1.0 bfp16 layout at every size too (124 / 237 / 359 against
94 / 204 / 241 ms). q8 cannot use the packed layout, and its per-job cost is
above a bfp16 tile.
The fixed-call-list Q8 design is therefore not proposed as the next release;
q8 would only matter for quality, and bfp16's recall loss (0.2-0.3 point) is
inside the gate.

## 6. Running beside other models

This is what matters for running the filter in tandem with other models:
what it holds while it waits, what it takes while it works, and what happens
when a second model uses the NPU.

- **Memory** (section 4.2, measured): 3.08 GiB resident while serving, 3.48
  GiB peak at load (0.1.0: 8.30 GiB). VmLck stays 0; the NPU buffers are
  driver buffer objects. Host `MemAvailable` falls by about 3 GiB at load.
- **Host CPU** (section 4.2, measured): 1.2-1.5 CPU-seconds per 1,000 tokens.
  An idle server uses no CPU. A server kept busy with 300-token requests (8
  per second, 2,400 tokens/s) keeps about 3.5 cores busy: attention, routing
  and SwiGLU run on 8 host threads, and BfpGemm's worker threads wait for the
  NPU on the CPU. At a few requests per second the cost is about 0.4
  CPU-seconds per 300-token request.
- **Second NPU user** (kit job `pfperf-two-npu-20261213T085657Z`, CPU lane
  idle, measured): Qwen3Guard-Stream-0.6B serving on the NPU (`gufo serve
  decision --npu`, the installed module of the guard extension, 1 stream)
  beside privacy_filter (`gufo serve decision`, 300-token requests, one at a
  time), each phase 60 s:

| Phase | Guard-Stream | privacy_filter |
|---|---|---|
| A guard alone | 15.6 pushes/s, p50 41 ms, p95 48 ms, 0 errors | - |
| B privacy alone | - | 8.0 requests/s (2,403 tokens/s), p50 124 ms, p95 131 ms, 0 errors |
| C both loaded at once | 4.6 pushes/s, p50 44 ms, p95 407 ms, 0 errors | 4.4 requests/s (1,315 tokens/s), p50 227 ms, p95 233 ms, 0 errors |
| D both servers up, only privacy loaded (idle neighbour) | idle | 8.1 requests/s (2,426 tokens/s), p50 123 ms, p95 128 ms |

  Both servers reached ready with the other one running (the driver accepted
  both hardware contexts: one BfpGemm instance here, the guard's own); no
  `amdxdna` or amdgpu line in the kernel log; resident 3.05 GiB (privacy) and
  1.58 GiB (guard). Reading: **the NPU is time-shared, not partitioned.** With
  both saturating it, privacy keeps 55% of its throughput and the guard 29%,
  and the guard's p95 latency grows from 48 to 407 ms while a privacy window
  holds the device. **A resident but idle neighbour costs nothing** (phase D equals B).
  Two NPU models can therefore stay loaded side by side; they slow each other
  only while both are busy.
- **GPU and NPU at once: prepared, not run.** The payload exists outside the
  repository and the kit's payload directory and refuses to start without the
  owner's explicit approval. Running GPU and NPU work together can hang the
  machine (ROCm/TheRock issue 8709) and the fabric-clock hold is not deployed on
  this host. No figure about it exists. This is the case of the filter running
  beside a GPU-served language model; it is the owner's decision, not measured.

## 7. Not run

- GPU and NPU work at once (prepared, not run: the owner's decision; section 6).
- A long soak of the server (the longest served run was 60 s at concurrency 4)
  and windows above 4,096 tokens other than the adversarial set's long rows.
- Attention on the NPU (the largest host stage: 562 ms of the 0.1.0 path's
  1,455 ms at 4,096 tokens) and request batching in the provider (measured by
  `--bench-batch 4` only: 1.6 times the throughput at 300 tokens; not built).
- A geometry chosen per window size (packed for short windows, 1x1x1 for long
  ones) would need both layouts uploaded; not built.
- The upstream asks A, B and C (drafted, not posted).
- A quiet-host rerun of the baseline profile (section 2): the CPU lane stayed
  busy then; the A/B job of section 4.1 is the quiet-host comparison.
