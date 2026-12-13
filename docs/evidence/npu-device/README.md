# NPU device evidence (2026-12-13)

Output directories of the device jobs on build-host (Strix Halo, Linux
7.4.0-rc6, `amdxdna`, NPU firmware 1.1.2.65, Gufo 0.41.0). Each directory is
one job of the host's device lock, named by the job and its UTC start; the
kit wrote `job.log`, `status.json` (start, end, peak GTT, lowest
`MemAvailable`) and `kernel.txt` (amdgpu/reset/OOM/timeout lines of the
kernel log during the job), and `mem-summary.txt` summarises its 1 Hz memory
samples. Host paths are rewritten (`/work` for the work directory,
`/models/openai-privacy-filter` for the weights). Per-row outputs,
log-probabilities and dataset text are not here (PII-Masking-300k may not be
redistributed); receipts and router statistics are. Summary and gates:
`docs/STATUS.md` "NPU on the device" and `docs/QUALITY.md` section 8.

| Directory | Build | What ran | Label |
| --- | --- | --- | --- |
| `priv-npu-probe-20261213T000440Z/` | `20735b9` | `privacy_filter_probe --backend npu` in bfp16 (stopped in layer 1: BfpGemm batch stride) and q8x2 (3 spans); device nodes, locked-memory limit, `amdxdna` kernel lines (none). `bfp_dispatch_sweep.{py,out}`: the host-only check of BfpGemm's dispatch generator that located the stride limit | measured |
| `priv-npu-rest-20261213T003844Z/` | `66ecda0` | `eval-bfp16/device_vs_emulated.{py,out}` (row-by-row comparison of the device run with the bfp16 emulation; SPY row ids withheld), `pin.log` (the weights held in page cache for the job), `probe/` (bfp16, 3 spans), `serve/` (`gufo decide` and `tools/serve_smoke.sh` with the installed module, with the since-removed `--privacy-filter-npu-format bfp16`), `device-test/` (`privacy_filter.npu_device` with bfp16 then q8x2 in one process: bfp16 line printed, then ENOSPC), `eval-bfp16/` (frozen evaluation on the device and `formats-npu.json`), `speed-bfp16/` (benches and the dispatch profile), `eval-q8x2/` (stopped by NPU buffer exhaustion; its `formats-npu.json` compares incomplete runs and is not a result), `speed-q8x2/` | measured |
| `priv-npu-dt-20261213T012203Z/` | `90274e6` | `device-test-bfp16/` (passed, `npu-device.json`), `device-test-q8x2/` (ENOSPC), `serve-default/` (`gufo decide` and `tools/serve_smoke.sh` with no provider option, 0.2 s memory sampler), `service/` (`tools/eval/service_check.sh`: report, status and server log; the request files are rebuilt by the script from `tests/quality/adversarial.jsonl`), `ctest-cpu.log` (CPU suite with the model, 5/5). `kernel.txt` is empty (one line from an unrelated process, logged while this job waited for the device lock, was removed) | measured |
