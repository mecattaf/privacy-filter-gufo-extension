# Evidence: fix round after the verifier's review (2026-12-11)

All CPU-only, on build-host, from the staged working tree that
became the fix commit. Builds under `build.lock`, model runs under
`ref.lock`, each in a `systemd-run --user --scope` with `MemoryMax=12G`, no
swap, nice 10; tests under `the sandbox wrapper` with `HIP_VISIBLE_DEVICES`,
`ROCR_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` empty. The host has no
XDNA device (`/sys/class/accel` empty, no `/dev/accel`); no NPU or GPU was
opened, and `privacy_filter.npu_device` was listed, never run.

| File | What |
| --- | --- |
| `build.log` | incremental in-tree build of all 8 manifest targets (`intree.sh build`, `-j16`): status 0 in 7 s, 0 warnings, peak 1.2 GB; CMake re-ran for the edited `extension.cmake` |
| `ctest-selection.log` | `ctest -N` (lists, runs nothing): `-LE gpu` selects 6 tests including `privacy_filter.npu_device`; `-L cpu`, `-L cpu -LE 'gpu|hip|npu'` and `-LE 'gpu|hip|npu'` select the 5 CPU tests |
| `ctest-no-model.log` | `ctest -L cpu -LE 'gpu|hip|npu' -R '^privacy_filter\.'` without the model: `unit`, `npu_unit` pass, the three model tests skip (77) |
| `ctest-model.log` | the same with `GUFO_PRIVACY_FILTER_MODEL` (Library copy of `openai/privacy-filter@7ffa9a04`), 16 threads, verbose: 5/5 pass |
| `forward-report.json` | `privacy_filter.forward`'s report from that run: log-prob max abs 9.7e-5 over 7,529 tokens, 0 argmax differences; `score_bias_max_abs` 0; `router_bias_max_abs` 0.58 to 1.10 per layer; per tap the new `*_relative` fields (worst 7.0e-6 final norm, 4.4e-6 layer 7) and router weights (worst 8.9e-7) |
| `doctor_reference.py`, `negative-control.log` | negative control: a copy of `tests/fixtures/reference` with `opf-sample-1` layer 3 after-attention element 100 moved by 0.5 (3.5e-4 relative) and `unicode-names` layer 5 router weight 7 moved by 2e-4. The forward test exits 1 with exactly two failures, naming those layers; every end-to-end gate still passes (the perturbation touches only taps) |
| `offline-install.sh`, `offline-install-a8ab7de.out`, `sdk-install-offline-a8ab7de.log` | the release-candidate check for the re-pinned registry draft: a clean GitHub clone of `a8ab7de` installed with the deployed 0.41.0 SDK and the prepared Cargo home inside `unshare -rn` (only `lo`, down; `curl https://github.com` failed), under `build.lock`, the 12 GiB scope and `the sandbox wrapper`: status 0 in 19 s, 0 compiler warnings, digest `9a8cd434e72b...`, equal to `registry.py digest` of the clone |
