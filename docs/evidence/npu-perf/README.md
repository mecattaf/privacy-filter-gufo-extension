# NPU performance evidence for 0.2.0 (2026-12-13)

Output directories of the device jobs of the 0.2.0 performance work, on the
build host (Strix Halo, Linux 7.4.0-rc6, `amdxdna`, NPU firmware 1.1.2.65,
Gufo 0.41.0). Each directory is one job of the host's device lock, named by
the step and its UTC start. The kit wrote `job.log`, `status.json` (start,
end, rc, lowest `MemAvailable`), `kernel.txt` (amdgpu, reset, OOM and timeout
lines of the kernel log during the job) and `mem.tsv`. The payload
(`tools/perf/payloads/<step>.sh`) wrote `steps.txt` (rc and seconds per
step), `kernel-span.txt` (amdxdna and amdgpu lines of its own span) and
`pin.log` (the weights held in the page cache for the job). `overlap.txt`
marks a job that shared the host with a CPU-lane job: its speed figures are
not clean.

Host paths are rewritten: `/work` for the work directory, `/models/...` for
the weights, `build-host` for the host. Per-row outputs of the frozen
evaluation (`*.jsonl` in `run-perf*/`), log-probabilities (`*.f32`) and the
request and response bodies of the service check are not here (they contain
dataset text); receipts, router statistics, the comparison reports and the
service report are. No job opened the GPU. No job's kernel log has an
amdgpu or amdxdna line.

| Directory | Build | What ran | Result |
| --- | --- | --- | --- |
| `pfperf-profile-base-20261213T075559Z/` | baseline (0.1.0 path + stage timers, bc4c74a) | first try of the baseline profile | stopped: each probe waited on network page-ins past its 90 s limit while another job churned the page cache; led to `pf_pin` (011f66f) |
| `pfperf-profile-base-20261213T080129Z/` | baseline | probe benches at 128, 300, 512, 4,096 tokens with `--profile` (`profile-*.json`), one text through the whole redactor, `privacy_filter_npu_microbench` (`microbench.json`), the same benches with `GUFO_NPU_PROFILE=1` (`gufoprofile-*.log`) | PERF.md sections 2 and 3; overlapped a CPU-lane job |
| `pfperf-sweep-20261213T080543Z/` | f8b2938 | five pack geometries at four sizes; threads, `--no-epilogue`, small band, `--bench-batch 4`, host kernels at 300 tokens; `choice-geometry.json`, `choice.env` | 3x4x8 and the other compiled defaults chosen (PERF.md section 4.3); overlapped a CPU-lane job |
| `pfperf-ab-20261213T081222Z/` | baseline and f8b2938 | both builds alternating, 3 rounds x 5 runs per size; `summary.txt` | the speed claim (PERF.md section 4.1); CPU lane idle |
| `pfperf-gate-20261213T082159Z/` | f8b2938 | `privacy_filter.npu_device`, frozen evaluation of the four sets, `formats-perf.json`, `moved-vs-0.1.0.json`, `moved-vs-emulation.json` | passed; 545 of 545 rows equal to the 0.1.0 device run |
| `pfperf-serve-20261213T083224Z/` | f8b2938 installed | `gufo decide`, serve smoke, service check, load client | passed; peak resident 5.32 GiB at load (gate 6 fails), which led to the per-layer release (1ea3566) |
| `pfperf-q8-20261213T083612Z/` | f8b2938 | q8 and q8x2 at 128, 300, 512 tokens, geometry 1x1x1, 6 runs of one window per process | slower than bfp16 at every size (PERF.md section 5) |
| `pfperf-gate-20261213T084441Z/` | 1ea3566 (release) | as the first gate job | identical results |
| `pfperf-serve-20261213T085032Z/` | 1ea3566 installed | as the first serve job | passed; 3.08 GiB serving, 3.48 GiB peak (gate 6 passes) |
| `pfperf-two-npu-20261213T085657Z/` | 1ea3566 installed, beside the Qwen3Guard-Stream extension | phases A to D (guard alone, privacy alone, both busy, idle neighbour); `summary.txt` | both servers run; time-shared while both are busy (PERF.md section 6) |

| `pfperf-url-smoke-20261213T090737Z/` | `v0.2.0` (1ea2437) installed by URL from the public repository into an empty store (`install.log`, `store.txt`) | `gufo decide` 3 spans, serve smoke passed (this job ran after the release commit was published, so the public `v0.2.0` tree does not contain it) |
