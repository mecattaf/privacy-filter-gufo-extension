# Running the device steps (recipes)

Status: run on the device on 2026-12-13 (results: PERF.md, STATUS.md "0.2.0 on
the device"; job output: `evidence/npu-perf/`). Commands use placeholders: `$W` is the work
directory on the build host, `$K` the GPU kit directory (`$W/gpu-kit`), `$SRC`
the staged source tree (`$W/pfperf`), `$BUILD` its build (`$SRC.build`),
`$MODS` the installed module store (`$SRC.modules`, with `home/` and `store/`),
`$MODEL` the Library copy of `openai/privacy-filter@7ffa9a04`, `<host>` the
build host. The staging used for 0.2.0 follows these names; adapt them.

## 1. Staging

```sh
# source tree (no .git needed): from a clone of the branch under test
git archive HEAD | ssh <host> "mkdir -p $SRC && tar -x -C $SRC"
```

Check first: no `$K/STOP` file, and `df -h /nix` on the build host shows at
least 40 GB free. Builds run one at a time under the build lock, `-j24`, with a
32 GiB memory cap; CPU tests run under the reference lock with a 16 GiB cap.

## 2. Build (all targets, including the microbench and the device test)

```sh
mkdir -p $BUILD
cp -a <earlier-build>/pf-cargo-home $BUILD/pf-cargo-home   # or prepare it, see below
cd $W && flock -w 3600 $W/locks/build.lock \
  systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0 -- nice -n 10 \
  nix develop $W/sdk/checked-profile --command \
  sh -c "bash $W/sdk/bin/intree.sh configure $SRC $BUILD -DPRIVACY_FILTER_CARGO_HOME=$BUILD/pf-cargo-home \
         && env JOBS=24 bash $W/sdk/bin/intree.sh build $SRC $BUILD"
```

Binaries are in `$BUILD/extensions/build/privacy_filter/build/`:
`privacy_filter_probe`, `privacy_filter_eval`, `privacy_filter_npu_microbench`
and the test programs (the device test is `privacy_filter_npu_forward_test`
under the CTest name `privacy_filter.npu_device`).

The Rust tokenizer bridge builds offline. Prepare its 88 locked crates once:
`CARGO_HOME=<dir> cargo fetch --locked` in `src/privacy_filter/tokenizer-rs`
(a Rust toolchain on `PATH`), then pass that directory as
`PRIVACY_FILTER_CARGO_HOME`, or use it as the `.cargo` of the empty `HOME`
below.

## 3. CPU tests

```sh
cd $W && flock -w 21600 $W/locks/ref.lock \
  systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 -- nice -n 10 \
  nix develop $W/sdk/checked-profile --command \
  runtime-test -- env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  GUFO_PRIVACY_FILTER_MODEL=$MODEL \
  ctest --test-dir $BUILD -L cpu -LE 'gpu|hip|npu' -R '^privacy_filter\.' --output-on-failure
```

Tests that source script fragments, clean runtime directories or start test
compositors always go through the runtime-isolation wrapper (`runtime-test`),
never against the live runtime.

## 4. Install the module (no device needed)

```sh
M=$SRC.modules; mkdir -p $M/home $M/store $M/tmp
# in src/privacy_filter/tokenizer-rs, with a Rust toolchain on PATH:
CARGO_HOME=$M/home/.cargo cargo fetch --locked
cd $W && flock -w 3600 $W/locks/build.lock \
  systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0 -- nice -n 10 \
  runtime-test -- env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CMAKE_BUILD_PARALLEL_LEVEL=24 \
  HOME=$M/home TMPDIR=$M/tmp GUFO_SDK_DIR=$W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk GUFO_EXTENSIONS_DIR=$M/store \
  $W/sdk/gufo-0.41.0/bin/gufo extension install $SRC --yes
env HOME=$M/home GUFO_SDK_DIR=$W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk GUFO_EXTENSIONS_DIR=$M/store \
  $W/sdk/gufo-0.41.0/bin/gufo diagnose --section extensions
```

`diagnose` must list `privacy_filter 0.2.0` and the provider `privacy-filter`.
Requests served or decided through the module use the same `HOME`,
`GUFO_SDK_DIR` and `GUFO_EXTENSIONS_DIR` (the payloads set them from `$MODS`).

## 5. Payloads

```sh
cp tools/perf/payloads/pfperf-env.sh $K/
cp tools/perf/payloads/pfperf-{profile-base,sweep,ab,gate,serve,q8,two-npu,url-smoke}.sh $K/payloads/
# pfperf-url-install.sh is an off-lane helper: run it under the build lock, not as a kit job
```

Step ids equal the payload file names without `.sh`. Each payload takes the
kit output directory as `$1`, runs device work only, writes `steps.txt` (rc and
seconds per step), samples VmRSS/VmHWM/VmLck of served processes every 0.2 s
and keeps the kernel's amdxdna/amdgpu lines of its own time span. The helpers
(`load_client.py`, `pfperf_select.py`, `compare_runs.py`, `profile_report.py`)
are called from `$SRC/tools/perf`. `pfperf-env.sh` names `$SRC`, `$BUILD`,
`$MODS` and the baseline build; set `PFPERF_WORK` (default `/work`) and
`PFPERF_MODEL` (default `/models/openai-privacy-filter`) for the staged copy,
or edit those two lines there. Every payload that loads a model first pins
its weights in the page cache for the job (`pf_pin`: a helper maps the files
read-only and calls `mlockall`; it dies with the job). Without it, the first
run of `pfperf-profile-base` stalled on network page-ins past each probe's
time limit while another job churned the page cache.

`pfperf-ab` (added during the run) is the speed claim: the baseline build and
the new build with the sweep's choice, alternating in one job, 3 rounds at
300, 4,096, 128 and 512 tokens, with a `summary.txt` of medians and speedups.
Speeds of two builds measured in different jobs mix code and host load; on a
shared host only this job compares them.

## 6. Launching a device step

Warm the weights once, outside the lane, then launch in the background (a
foreground call is cut after 10 minutes and takes the job with it). The NPU
launch form wraps the kit's `npu-test`, which binds the NPU device node and
raises the locked-memory limit; it runs on the build host, in `$W`:

```sh
cat $MODEL/model.safetensors > /dev/null
$K/npu-test -- env WAIT=3600 bash --noprofile --norc $K/gpu_job.sh <step-id> $K/payloads/<step-id>.sh <max_s> <GiB>
```

Exit 75 or 76 means the lane was busy or production loaded a model: wait and
retry. Do not use `runtime-test` or a `systemd-run` memlock scope for NPU jobs.
CPU-only jobs over 16 GiB use the CPU lane instead:
`runtime-test -- env LANE=cpu WAIT=3600 bash --noprofile --norc $K/gpu_job.sh <id> <payload> <max_s> <GiB>`
(a payload with `# lane: cpu` in its first 12 lines is routed there anyway).
If `<out>/overlap` exists, the other lane was busy: parity is unaffected, but
speed numbers of that job are not clean.

Lane budget: **75 minutes** of device time (typical: 8 + 12 + 15 + 8 + 6 + 10 +
6 = about 65). No job of this work opens the GPU.

## 7. The steps (selection rules and pass conditions, verbatim)

Before each job: no STOP file; warm `model.safetensors` once (`cat ... > /dev/null`
outside the lane). Step ids carry the prefix `pfperf-`. Step 7 of the plan is
documentation only (no job) and is left out of the table.

| # | Step id | max s | GiB | What it does | Decision or pass rule |
|---|---|---:|---:|---|---|
| 1 | `pfperf-profile-base` | 600 | 10 | Baseline build (`pfperf-base`, 0.1.0 code with timers): probe bench at 128, 300, 512, 4,096 tokens, repeat 5 with `--profile`; once more each with `GUFO_NPU_PROFILE=1`; `--bench-text` on one 300-token text; then `privacy_filter_npu_microbench` (BfpGemm and Q8Gemm unit costs). | If `<out>/overlap` exists the CPU lane was busy: rerun once when the CPU lane is idle; if it is busy again keep the run and say so. Then write the baseline table (ms per stage, dispatches and jobs per layer, pack/npu/unpack) into `docs/PERF.md` and restate the targets of 1.3 from it (floor = packed tiles x measured tile time at kp 2,048 + measured host stages). |
| 2 | `pfperf-sweep` | 900 | 8 | New build: one process per geometry {1,1,1}, {3,1,1}, {3,2,4}, {3,4,8}, {6,4,8}; each at 128, 300, 512, 4,096 tokens, repeat 5 with `--profile`. For the chosen geometry: threads 2, 4, 8; `--no-epilogue`; `--small-band-max-tokens 512`; `--bench-batch 4` at 300 tokens; `--host-kernels` both values. | **Geometry**: lowest median ms at 300 tokens among geometries that fit one instance and whose 4,096-token time is not more than 10% above the baseline; tie: less pinned memory. **Threads**: the smallest of 2, 4, 8 whose 300-token median is within 10% of the best. **Epilogue, small band**: keep the default unless the alternative is at least 10% faster at 300 tokens. If a choice differs from the compiled default, change the constant, rebuild under build.lock, reinstall the module, and note the commit. |
| 3 | `pfperf-gate` | 2400 | 8 | `privacy_filter.npu_device` (device against emulation, packed against {1,1,1} on layer 0, epilogue against `y`); frozen evaluation of the four sets on the device with the chosen configuration; `frozen_eval.py formats` against FP32 and against the emulation baseline; row-by-row comparison with the 0.1.0 device run (`docs/evidence/npu-device/priv-npu-rest-20261213T003844Z/eval-bfp16`). | Gates of section 1. If packed differs from {1,1,1} on the device, or the number-format gate fails: fall back to geometry {1,1,1} with the host fixes only (still one release), rerun this step once, and report the measured difference. Every row whose spans moved against 0.1.0 is listed. |
| 4 | `pfperf-serve` | 900 | 8 | Installed module: `gufo decide` (example request), `serve_smoke.sh`, `service_check.sh` (24 concurrent equal sequential; 131,072-character request), then `load_client.py`: 300-token requests, 50 sequential and 60 s at concurrency 4. | Evidence b and c: p50/p95 per request, tokens/s, peak RSS and locked memory, CPU seconds of the server per 1,000 tokens. Gate 6 (4 GiB) is reported against the new figure. |
| 5 | `pfperf-q8` | 600 | 10 | Number format: `privacy_filter_probe` on the device with q8 and with q8x2 (geometry {1,1,1}; one fresh process per format and size; the same window repeated 6 times so the instruction buffers are created once and the later runs are the cached steady state) at 128, 300, 512 tokens. | State plainly in PERF.md: steady-state ms of q8 and q8x2 against bfp16 at each size, the Q8 unit cost per job from step 1, and the answer. If one-plane q8 beats the chosen bfp16 configuration by more than 20% at 300 tokens, say so and describe the fixed-call-list design as the next release (not built tonight); otherwise bfp16 is confirmed as the right format with the numbers. ENOSPC in this step is recorded, not retried. |
| 6 | `pfperf-two-npu` | 900 | 12 | Guard-stream (PR 84, installed module, `--npu`) and privacy_filter both serving on the NPU: guard alone, privacy alone, both, per the payload. | Report both throughputs alone and together, whether both servers start (contexts), and the kernel log. An amdxdna error: one line in INCIDENTS.md, one retry after 5 minutes, then report as measured. |
| 8 | `pfperf-url-smoke` | 900 | 8 | After the release commit is public (below): install by URL at the tagged commit into an empty store, `gufo decide`, `serve_smoke.sh`. | Evidence d. |

The `pfperf-sweep` step writes its choice to `$K/pfperf-choice.env`;
`pfperf-gate` and `pfperf-q8` read it. `PFPERF_FAST_OK=yes` lets the sweep pick
the fast host kernels (off: the CPU-lane rule of docs/QUALITY.md section 9 did
not hold); `BASE_4096_S` overrides the baseline 4,096-token time. The rules are
implemented in `tools/perf/pfperf_select.py`, which has a selftest.

## 8. Fallback and cut line

Fallback (step 3): if packed differs from {1,1,1} on the device, or the number
format gate fails, use geometry {1,1,1} with the host fixes only (still one
release), rerun the gate step once and report the measured difference.

Cut line, dropped first to last (the release is filed as long as steps 1 to 4
ran):

1. `pfperf-two-npu` (reported as not run).
2. `pfperf-q8` real-model runs (keep the microbench unit costs of step 1 and
   say the format answer rests on them and on the 0.1.0 q8x2 figures).
3. Sweep extras: `--bench-batch`, small band, thread sweep (keep the default
   8 threads).
4. Fast kernels (ship `reference`).
5. Geometry sweep reduced to {1,1,1} against {3,4,8}.
6. If packing fails on the device: release 0.2.0 with the host fixes, the
   one-instance decision dropped and the profile table; if nothing is faster,
   no release.

## 9. Not run

GPU and NPU work at once (a payload exists outside this repository and is not
launched without its owner's explicit approval), a long soak, a quiet host.
