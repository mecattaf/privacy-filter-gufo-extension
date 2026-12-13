# Hardware checks

Updated 2026-12-13. The four checks N1 to N4 below ran on a Strix Halo XDNA NPU
(Linux 7.4.0-rc6, in-tree `amdxdna`, firmware 1.1.2.65, Gufo 0.41.0); each
section ends with its result. Details, builds and evidence directories:
STATUS.md "NPU on the device"; quality: QUALITY.md section 8. They need a
machine with an AMD XDNA NPU (`/sys/class/accel/accel0/device/driver` links
to `amdxdna`, `/dev/accel/accel0` exists), Gufo 0.41.0 with its installed
NPU programs (`share/gufo/npu/{bfpgemm,q8gemm}`) and an unlimited (or
large) locked-memory limit for the process: XRT pins the weight arenas.

N5 to N9 (0.2.0, packed experts) were added afterwards and ran on the device
on 2026-12-13 (results below, kit output in `evidence/npu-perf/`); the
commands for each device step are in [RECIPES.md](RECIPES.md).
N1 to N4 describe 0.1.0's layout (two BfpGemm instances, up to four
contexts); 0.2.0 opens one instance (up to two contexts) by default and
`--pack 1x1x1` reproduces the 0.1.0 layout.

Common setup (adjust paths):

```sh
MODEL=/path/to/openai-privacy-filter@7ffa9a04   # models.lock.json hashes
B=/path/to/in-tree-build                          # built as in README "Build and test"
BIN=$B/extensions/build/privacy_filter/build
DATA=/path/to/frozen-eval-data                    # docs/EVALUATION.md
```

## N1. Probe and weight upload

```sh
printf '%s\n' '{"text": "Hi, I am Maria Garcia. Call me at +1 415 555 0134."}' > request.json
gufo decide --model "$MODEL" --request request.json
GUFO_PRIVACY_FILTER_MODEL=$MODEL ctest --test-dir "$B" -R '^privacy_filter\.npu_device$' -V
```

What happens: the provider finds the device (`gufo::npu::ProbeDevices`),
opens it, opens two BfpGemm instances with 1,826,095,104-byte arenas (four
layers each, `docs/NPU-PLAN.md` section 3) and uploads 8 x (2 + 256)
matrices.

Gate: both commands start without an error; `decide` returns the same four
spans as the CPU run in `tools/serve_smoke.sh`. Record the load time, the
process's pinned memory (planned 5.29 GB for bfp16, 3.49 GB for q8x2) and
how many hardware contexts XRT accepted. The bfp16 split asks for up to
four: two BfpGemm instances, each loading `bfpgemm` and, where installed,
`bfpgemm_s`, one `xrt::hw_context` per program (`docs/NPU-PLAN.md`
section 3). Run N1 twice: once as the only NPU user, and once with another
NPU user loaded (for example a second `gufo` process serving an NPU model),
and record in both runs whether all four contexts opened. If a context or
the second instance fails to open, that is a finding for the split: try
q8x2 (one Q8Gemm arena, one program) with `privacy_filter_probe --backend npu
--number-format q8x2` (q8x2 is not served; see N3).

Result (2026-12-13, measured): XRT opened the device; both BfpGemm
instances loaded with all their programs, as the only NPU user. The first
bfp16 forward stopped in layer 1 with "BfpGemm: instruction generation
failed": Gufo 0.41.0's BfpGemm batches calls at any constant arena stride,
its dispatch generator takes at most 2^20 words (STATUS.md). Fixed in
`66ecda0` by ordering the calls (`npu::BfpBatchSafeOrder`); since then the
probe, `gufo decide` and `gufo serve decision` return the CPU backend's
spans. q8x2 loaded in 13 s and answered as well. Load with the weights in
page cache: 2.0 s in the served module, 3.6 to 5.2 s in the test build;
resident memory of the served process 8.0 to 8.3 GiB. Not run: N1 beside a
second NPU user.

## N2. One-layer numerics against the CPU and the emulation

`privacy_filter.npu_device` (label `npu`; skips with exit 77 without a
device) runs the device backend and its CPU emulation on the 23 reference
cases and compares the per-layer taps (after attention, after the experts)
and the logits; formats from `GUFO_PRIVACY_FILTER_NPU_FORMATS`
(default `bfp16`; try `bfp16,q8x2,q8`).

```sh
GUFO_PRIVACY_FILTER_MODEL=$MODEL GUFO_PRIVACY_FILTER_NPU_FORMATS=bfp16,q8x2 \
GUFO_PRIVACY_FILTER_REPORT=npu-device.json \
  ctest --test-dir "$B" -R '^privacy_filter\.npu_device$' -V
```

Gate: layer 0 after the experts equals the emulation (expected exactly, if
the assumptions in `docs/NPU-PLAN.md` section 4 hold; any difference is a
finding about the device arithmetic and must be explained before N3); the
five opf fixtures keep their spans; argmax agreement with the CPU backend at
least 99% (the test's own gates).

Result (2026-12-13, measured): bfp16 layer 0 after the experts equals the
emulation exactly, logits within 9.5e-6 over the 23 cases; argmax 2 of
7,529 tokens differ from the CPU backend; the fixtures keep their spans.
`privacy_filter.npu_device` passes with bfp16 (the default of
`GUFO_PRIVACY_FILTER_NPU_FORMATS`). With q8x2, alone or after bfp16, it
fails: NPU buffer allocation returns ENOSPC within the 23 cases (Q8Gemm's
per-call-list instruction buffers, see N3).

## N3. Full parity and the recall gate

The frozen evaluation with the device backend, compared with the FP32 run
and the emulated run of the same format:

```sh
for s in tokenizer fixtures adversarial pii300k spy; do
  python3 -I tools/eval/frozen_eval.py extension --data "$DATA" --binary "$BIN/privacy_filter_eval" \
    --model "$MODEL" --set $s --backend npu --number-format bfp16 --threads 8 --out runs/npu-bfp16
done
python3 -I tools/eval/frozen_eval.py formats --data "$DATA" --tiktoken-cache ... --opf-source ... \
  --checkpoint ... --base runs/cpu-fp32 --run npu-bfp16=runs/npu-bfp16 --run emulated-bfp16=runs/emu-bfp16 \
  --out reports/formats-npu.json
```

Gate (as for the emulation, `docs/QUALITY.md` section 6): span recall on
PII-Masking-300k and on SPY at most 0.5 point below the FP32 run (typed,
gold spans as given), no span change on the five fixtures; and the device
run equal to the emulated run (if N2 found differences, report the span
changes they cause instead).

Result (2026-12-13, measured): bfp16 passes: recall -0.20 point on
PII-Masking-300k and -0.29 on SPY, no fixture span change; the device run
equals the emulated run in 542 of 545 rows (QUALITY.md section 8). q8x2
could not finish: from the second set on, NPU buffer allocation failed
(ENOSPC) after 6 to 31 rows, because Q8Gemm keeps an instruction buffer per
distinct call list; it is not served.

## N4. Tokens per second against the CPU baseline

```sh
$BIN/privacy_filter_probe --model "$MODEL" --backend npu --number-format bfp16 --bench 4096 --repeat 5
$BIN/privacy_filter_probe --model "$MODEL" --backend cpu --threads 8 --bench 4096 --repeat 5
```

Also at `--bench 128`, `--bench 512` and `--bench 32768`, and on a quiet
host. The plan (`docs/NPU-PLAN.md` section 5, assumed costs) expects the
NPU's products alone to be slower than the CPU's whole forward below about
512 tokens and much faster at 4,096; the 128- and 512-token runs test that. The
baseline to beat: 2,280 to 2,640 tokens/s with 8 threads and 3,060 to 3,710
with 16 on build-host (shared host, `docs/QUALITY.md` section 4).
Gate: the NPU backend is worth enabling by default only if it is faster than
the 8-thread CPU at 512 and 4,096 tokens or frees the CPU at equal speed;
otherwise it stays behind `--npu`. Run once more with `GUFO_NPU_PROFILE=1`
(Gufo's switch: BfpGemm and Q8Gemm print jobs and pack / NPU / unpack time
per dispatch) and compare the dispatch counts with the plan in
`docs/NPU-PLAN.md` section 5.

Result (2026-12-13, measured on a busy host): bfp16 at 4,096 tokens 2,018
to 2,151 tokens/s against 1,477 to 1,688 for the 8-thread CPU in the same
job; at 512 tokens 1,323 to 1,478 against 1,403 to 1,597; at 128 tokens 738
to 948. q8x2: 281 to 777. The profile run is in the evidence. Not run: the
32,768-token bench and a quiet host. The NPU is the only served backend
(ruling of the release), so this gate no longer decides the default; the
numbers are reported.

## N5. Packed product on the device (0.2.0; measured)

`privacy_filter.npu_device` (`GUFO_PRIVACY_FILTER_PACK=KxGxD` selects another
geometry): device against emulation for the default pack (3x4x8), device
packed against device 1x1x1 on layer 0 after the experts (expected bit-equal:
the packed product equals the unpacked one, NPU-PLAN.md section 7), and the
epilogue path against the plain `y` path (logits and layer 0 bit-equal). Run
one backend at a time per process (Q8 aside, the formats of one process share
the instance). Gate: all three pass; if packed differs from 1x1x1, fall back
to 1x1x1 with the host changes only (RECIPES.md, fallback). Record whether the
single instance opens (contexts accepted) and the load time.

Result (`pfperf-gate-20261213T082159Z` and `-084441Z`): passed. Device
against emulation: layer 0 equal, logits within 9.5e-6, argmax 2 of 7,529,
fixtures 5/5 (as 0.1.0). Device 3x4x8 against device 1x1x1 and the epilogue
against `y`: layer 0 and logits bit-equal in 21 of 21 cases. The single
instance opens; load 2.0 s with the weights in the page cache. No fallback
was needed.

## N6. Baseline and packed timing (0.2.0; measured)

`pfperf-profile-base` (0.1.0 path with stage timers: per-stage ms, dispatches
and jobs per layer, pack/npu/unpack, BfpGemm and Q8Gemm unit costs without a
model) and `pfperf-sweep` (geometry, threads, epilogue, small band, batch,
host kernels at 128, 300, 512 and 4,096 tokens). The selection rules and the
targets are in RECIPES.md and PERF.md.

Result: pack 3x4x8, 8 threads, epilogue, reference kernels (the compiled
defaults). Against the 0.1.0 path in one interleaved job
(`pfperf-ab-20261213T081222Z`): 97.5 / 118.5 / 158.0 / 917.5 ms against
93.5 / 203.5 / 240.5 / 1,447.5 ms at 128 / 300 / 512 / 4,096 tokens.

## N7. Frozen evaluation of the chosen configuration (0.2.0; measured)

`pfperf-gate`: the four sets on the device, `frozen_eval.py formats` against
the FP32 run and the emulation baseline, and a row-by-row comparison with the
0.1.0 device run; every row whose spans moved against 0.1.0 is listed in
QUALITY.md.

Result: number-format gate passes (-0.20 / -0.29 point, fixtures unchanged);
spans equal to the 0.1.0 device run in 545 of 545 rows (none moved); equal to
the emulation in 542 of 545 (the same three rows as 0.1.0).

## N8. Service and memory (0.2.0; measured)

`pfperf-serve`: the installed module, `serve_smoke.sh`, `service_check.sh`,
50 sequential and 60 s concurrent 300-token requests, peak VmRSS and VmLck,
server CPU seconds per 1,000 tokens. Gate 6 (4 GiB) is reported against the
new figure (target 3.5 GiB).

Result (`pfperf-serve-20261213T085032Z`): serve smoke and service check pass;
3.08 GiB resident while serving, 3.48 GiB peak (gate 6 passes; 0.1.0: 8.30
GiB); 300-token requests p50 / p95 125 / 129 ms; server CPU 1.23-1.46 s per
1,000 tokens; VmLck 0.

## N9. Number format and a second NPU user (0.2.0; measured)

`pfperf-q8` (q8 and q8x2 steady state against bfp16, geometry 1x1x1) and
`pfperf-two-npu` (the Qwen3Guard-Stream provider and this one serving at the
same time: both throughputs alone and together, whether both servers start,
the kernel log). GPU and NPU work at once is not planned or run.

Result: q8 and q8x2 are slower than bfp16 at every size (PERF.md section 5).
Second NPU user (`pfperf-two-npu-20261213T085657Z`): both servers start beside
each other, no driver error; alone, privacy 8.0 requests/s and the guard 15.6
pushes/s; both busy at once, 4.4 requests/s and 4.6 pushes/s (time-shared);
with the guard loaded but idle, privacy runs at full speed (PERF.md section 6).
