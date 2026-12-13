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

Milliseconds per window, median of 5 runs. Gemm rows are NPU time including
pack and unpack on the host; host rows are CPU time. Cells empty: not run yet
(kit step `pfperf-profile-base`).

| Stage | 128 tokens | 300 tokens | 512 tokens | 4,096 tokens |
|---|---:|---:|---:|---:|
| tokenize | | | | |
| embed | | | | |
| attn_norm | | | | |
| qkv_gemm | | | | |
| qkv_bias_rope | | | | |
| attention | | | | |
| o_gemm | | | | |
| o_residual | | | | |
| mlp_norm | | | | |
| router_topk | | | | |
| expert_gather | | | | |
| gate_up_gemm | | | | |
| bias_swiglu | | | | |
| down_gemm | | | | |
| down_scatter | | | | |
| weighted_sum | | | | |
| final_head | | | | |
| viterbi | | | | |
| spans_json | | | | |
| **window total (wall)** | | | | |
| NPU dispatches per layer (expert Runs) | | | | |
| jobs / tiles per window | | | | |
| pack / NPU / unpack ms (Gufo profile) | | | | |
| process CPU ms per 1,000 tokens | | | | |
| resident (VmRSS / VmHWM / VmLck) | | | | |

Host-stage share of the 4,096-token window (read from the 0.1.0 profile line:
about three quarters of the time outside BfpGemm): to be confirmed here.

Unit costs (kit step `pfperf-profile-base`, `microbench.json`): tile time at
padded K 1,024 / 2,048 / 4,096, at 128- and 512-row bands, batched against
unbatched 1,024-output matrices, Q8 job time. Not run yet.

## 3. Targets (provisional, from the 0.1.0 figures; restated from section 2 before the optimised runs)

| Window | 0.1.0 (measured, busy host) | Target 0.2.0 | Stretch |
|---|---:|---:|---:|
| 128 tokens | 135-174 ms | 60 ms | 40 ms |
| 300 tokens ("short message") | about 230-260 ms (interpolated) | **80 ms** | 50 ms |
| 512 tokens | 346-387 ms | 130 ms | 90 ms |
| 4,096 tokens | 1.90-2.03 s | 1.0 s | 0.7 s |
| Resident, serving | 8.30 GiB | 3.5 GiB | 3.0 GiB |
| Host CPU time per 1,000 tokens | not measured | half of the baseline profile's figure | - |

If the 300-token target is missed, the result states the measured floor (packed
tiles per window x measured tile time, the time to stream the expert weights
once) and the Gufo change that would lift it (draft issue C).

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
