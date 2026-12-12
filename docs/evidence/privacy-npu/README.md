# Evidence: privacy-npu package (2026-12-10)

All CPU-only, on build-host. `npu-run.sh` ran once (log
`npu-run.out`) through `a remote-exec helper`, holding the shared `ref.lock`, in a
`systemd-run --user --scope` with `MemoryMax=12G` and no swap, at nice 10,
under `the sandbox wrapper` with `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES` and
`CUDA_VISIBLE_DEVICES` empty. The host has no XDNA device
(`/sys/class/accel` empty, no `/dev/accel`); no NPU or GPU was opened.
Binaries: the in-tree build of commit `5f9ada1` (the staged tree, with
`--privacy-filter-npu-format` and the NPU sources).

| File | What |
| --- | --- |
| `ctest-no-model.log` | `ctest -L cpu -LE 'gpu|hip|npu' -R '^privacy_filter\.'` without the model: `unit`, `npu_unit` pass, the three model tests skip (77) |
| `ctest-model.log` | the same with `GUFO_PRIVACY_FILTER_MODEL`: 5/5 pass, verbose (`npu_forward` prints the per-format line) |
| `npu-unit-report.json` | `privacy_filter.npu_unit`'s report: per-matrix and per-format arena bytes, arena plans, format error bounds, even-routing dispatch plans for 128, 512 and 4,096 tokens |
| `plan/*.plan.json` | `privacy_filter_eval --plan-stats` over the CPU backend's routing: per window length, Runs, dispatches, jobs, tiles, rows for bfp16, q8 and q8x2, grouped and per expert (`docs/NPU-PLAN.md` section 5). `spy-packed` at windows of 128, 512 and 4,096; fixtures, pii300k and spy at 4,096 |
| `emulated/*.receipt.json` | the emulated-format runs (`--backend npu-emulated --number-format F`), argv and seconds |
| `formats.json` | `frozen_eval.py formats` against the CPU FP32 run: per format and set, log-probability and argmax differences, Viterbi mismatches, span exact match, changed rows, span F1 / recall / precision and their change, gate (`docs/QUALITY.md` section 6). Counts and scores only, no dataset text |
| `serve-smoke/` | `tools/serve_smoke.sh` with `SMOKE_NPU_ABSENT=1` on the SDK-installed module: `gufo decide --npu` and `gufo serve decision --npu` exit 1 with "no AMD XDNA NPU on this machine ..." (`decide-npu.err`, `serve-npu.log`, `npu.status`); without `--npu` the CPU backend serves (`decide.json`, `serve-*.json`: 200 for valid requests, 400 for an unknown field, a bad mode and a missing text) |
| `sdk-install-staged.log` | `gufo extension install` of the staged tree with the deployed 0.41.0 SDK into a fresh store (`Installed privacy_filter 0.1.0 (..., sha256 20562d86f3ae)`); the store `serve-smoke/` used |
| `offline-install.sh`, `sdk-install-offline-*.log` | the same from a clean clone of `d5cd37b` inside `unshare -rn` (no network), under `build.lock`, the 12 GiB scope and `the sandbox wrapper`: with an empty Cargo home configure stops with the `cargo fetch --locked` command (`unprepared`); with the prepared one it installs with 0 warnings and records digest `2a6cee09...` (`prepared`) |

Per-row outputs and log-probabilities (they hold dataset text that may not
be redistributed) stayed under `/work/data/privacy-filter/npu-eval`.
