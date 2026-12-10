# Frozen evaluation evidence (privacy-eval package, 2026-12-10)

Summaries retained from the CPU runs on compute-host. Per-row outputs,
log-probabilities and the dataset rows are not here: PII-Masking-300k may
not be redistributed and the SPY rows are kept with them. Nothing in this
directory ran on a GPU or an NPU.

| File | What it is | Label |
| --- | --- | --- |
| `report.json` | `frozen_eval.py compare` output: gates, per-set numbers, span F1 (ids of the worst rows only for sets a and d, which are in the repository) | cpu-tested |
| `reference/*.receipt.json` | one per `opf` FP32 run: rows, seconds, memo hits and the recomputed first hit, library versions, GPU variables empty | reference-captured |
| `extension/*.receipt.json` | one per `privacy_filter_eval` run: argv, backend, number format, threads, seconds | cpu-tested |
| `extension/*.router.json` | rows per expert per layer and per window, from the CPU backend's router choices | measured |
| `router-summary.json` | `router_summary.py` over the extension runs, natural text and adversarial set apart | measured |
| `bench-cpu.log` | `privacy_filter_probe --bench` at 512, 4,096 and 32,768 tokens with 8 and 16 threads, load average before each run | measured |
| `ctest-cpu.log` | ctest with the model at this package's code (3/3) | cpu-tested |
| `forward-report.json` | the forward test's per-case log-probability, argmax and router comparison against the committed reference | cpu-tested |
| `checks.txt` | timeline of the combined check job | measured |
| `service-report.json`, `service-status.txt`, `service-serve.log` | `service_check.sh`: sequential and concurrent responses, long request, VmHWM; the server log without per-request receive lines | measured |
| `sdk-install.log` | the deployed-SDK install (`gufo extension install`) of the module the service check loaded (sha256 `43c7ca90cf81`) | compiled |

`checks.txt` records `service exit=1`: the run itself finished (server
alive, all responses recorded), then the report step failed on a shadowed
`round()` in `service_check.sh`. That was fixed in `898f103` and the report
was recomputed from the same run's files with `REPORT_ONLY=1`; no request
was re-sent.

The extension binary was built from `dd8f485`; later commits changed only
the Python tools and the documentation.
