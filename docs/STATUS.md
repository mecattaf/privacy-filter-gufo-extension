# Status

Updated 2026-12-13 (0.2.0 measured on the device: section "0.2.0 on the device"). Evidence labels: **written** (code exists, not
compiled), **compiled**, **cpu-tested** (run on CPU, result observed),
**reference-captured** (output of the official runtime recorded),
**measured**, **emulated (format-level), not device** (NPU number formats
computed on the CPU), **assumed**. Nothing here has run on a GPU. The NPU
backend ran on a Strix Halo XDNA NPU on 2026-12-13 (section "NPU on the
device"); every run in the sections before it was CPU-only under `the sandbox wrapper` with `HIP_VISIBLE_DEVICES`,
`ROCR_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` empty and a 12 GiB memory
cap. Logs are in `docs/evidence/`.

Environment: build-host (32 hardware threads, shared with other
jobs: load average 7 to 18 during these runs), Gufo v0.41.0 (`06aea4c2`,
API 0.3.76), in-tree `checked` configuration and the deployed SDK
(build id `34d29fdc...`), GCC 16.2.0, CMake 4.4.4. Reference: CPU-only
Python 3.13.16, torch 2.14.1, transformers 5.17.0, tiktoken 0.12.0,
opf @ `f7f00ca7` (each imported file SHA-256-checked). Weights: Library copy
of `openai/privacy-filter@7ffa9a04` (`models.lock.json` hashes).

## Plan items priv-p0 to priv-p10 (privacy-cpu package)

| Item | State | Evidence |
| --- | --- | --- |
| p0 pins | done | written: `extension.json` models[] pin, `models.lock.json` (sizes and SHA-256 from the acquisition manifest), `UPSTREAM.md`, `NOTICE`, `docs/MODEL-CONTRACT.md` tensor list |
| p1 opf reference env | done | measured: opf runs on CPU from a hash-checked checkout in the shared venv; FP32 via a copy of `original/config.json` with `param_dtype: fp32` (`tools/reference/capture_reference.py`) |
| p2 reference capture | done | reference-captured (`tests/fixtures/reference/`, 713 s): opf FP32 and opf BF16 full pipeline on 23 cases (5 opf samples, 17 adversarial strings, a 6,581-token two-window text), per-window log-probabilities, layer taps (embedding, after attention and after MLP for 8 layers, router top-4, final norm) for 3 cases; transformers FP32 on the HF layout agrees with opf FP32 within 3.6e-5 log-prob with the same argmax on the 21 non-empty cases of at most 4,096 tokens, `score.bias` all zero |
| p3 skeleton | done | compiled in tree and through the deployed SDK (`gufo extension install`: `Installed privacy_filter 0.1.0`) |
| p4 tokenizer bridge | done | cpu-tested: `privacy_filter.tokenizer`, 500 strings / 15,410 tokens, 0 id mismatches against tiktoken o200k_base, 0 character-offset mismatches against opf |
| p5 loader | done | cpu-tested: every tensor checked for name, dtype and shape at load; config contract checked by `privacy_filter.unit` |
| p6 CPU forward | done | cpu-tested: `privacy_filter.forward`, max abs log-prob difference 9.7e-5 against opf FP32 over 7,529 tokens (gate 1e-3), 0 argmax differences, router top-4 choices identical in all 8 layers of the 3 tapped cases |
| p7 Viterbi and spans | done | cpu-tested: 10 Viterbi and 60 labels_to_spans goldens from opf equal; Viterbi labels and the complete redaction output (spans, offsets, placeholders, redacted text, summary) identical to opf FP32 in 23/23 cases |
| p8 provider glue | done | cpu-tested: `gufo decide` and `gufo serve decision` (below) |
| p9 ctest | done | cpu-tested: 3/3 pass with the model; the 2 model tests skip (77) without it |
| p10 build and serve smoke | done | cpu-tested: the CPU-only decision provider loads and serves; resolves the plan's one upstream-risk item without a Gufo change |

## Serve smoke (`tools/serve_smoke.sh`, deployed gufo 0.41.0, SDK-installed module)

Three runs, one per commit; logs in `docs/evidence/serve-smoke-<commit>/`.
Every run: `gufo decide` exit 0 with 4 spans (`private_person`,
`private_phone`, `private_email`, `account_number`); `gufo serve decision`
on 127.0.0.1 answered the typed, redacted and empty-text requests with 200
and an unknown field, a bad `output_mode` and a missing `text` with 400
(`invalid_request_error` carrying the provider's message).

| Commit | Expert prefault | `decide` total / decision | serve load, RSS | typed / redacted request |
| --- | --- | --- | --- | --- |
| `2508a36` | none | 21.0 s / 19.0 s | 956 ms, 374 MiB | 83 ms / 1,120 ms |
| `bf23336` | page-touch loop | 1.4 s / 74 ms | 1,039 ms, 2,773 MiB | 67 ms / 31 ms |
| `e11e08f` | Gufo `PrefaultMappedRange` | 109.7 s / 3.55 s | 1,110 ms, 2,780 MiB | 80 ms / 939 ms |

The timings are not comparable run to run: the host was shared and the page
cache state was not controlled. Without a prefault the first requests paid
first-use page faults on the NFS-backed weights (19 s). The `e11e08f` run
started with a cold cache while another job was hashing a 26B checkpoint on
the same NFS share (load average about 16): its `decide` spent about 106 s
populating 2.5 GB at load, and its decision and second serve request were
still slow for reasons not established here (CPU contention at nice 10 is
the likely one; not checked). First-request latency on a quiet host is
open.

## CPU throughput, first measurement (measured, `privacy_filter_probe --bench`, warm cache, nice 10, shared host)

| Threads | Tokens per call | Seconds (5 runs) | Tokens/s |
| --- | --- | --- | --- |
| 8 | 512 | 0.43 to 0.50 | 1,020 to 1,200 |
| 8 | 4,096 | 3.05 to 3.26 | 1,260 to 1,340 |
| 16 | 512 | 0.28 to 0.30 | 1,710 to 1,860 |
| 16 | 4,096 | 2.06 to 2.16 | 1,900 to 1,990 |

FP32 throughout with no fused multiply-add (`-ffp-contract=off`); this is the
oracle, not a tuned kernel. About 108 MFLOP per token, so 8 threads reach
about 140 GFLOP/s. The second measurement (below, priv-p11) was taken at a
lower host load and is about twice as fast; neither is a quiet-host number.

## Frozen evaluation, priv-p11 (privacy-eval package)

Protocol: [EVALUATION.md](EVALUATION.md). Numbers and discussion:
[QUALITY.md](QUALITY.md). Retained summaries: `docs/evidence/frozen-eval/`.
Per-row outputs and the dataset rows stayed on build-host under
`/work/data/privacy-filter` (not redistributable).

| Item | State | Evidence |
| --- | --- | --- |
| Frozen sets | done | written: `tests/quality/manifest.json` (per-row SHA-256, set hashes, token counts, licences), `tests/quality/adversarial.jsonl` (40 strings), `tools/eval/fetch_datasets.py`; measured: both checkers (`fetch_datasets.py`, `frozen_eval.py expand`) reproduce every frozen hash. PII-Masking-300k licence read: academic / non-commercial only, no redistribution; rows kept outside the repository |
| Harness | done | cpu-tested: `tools/eval/frozen_eval.py` (expand, reference, extension, compare), `privacy_filter_eval` (compiled in tree, backend / number-format switch, router statistics), `tools/eval/service_check.sh` |
| opf FP32 reference | done | reference-captured: opf @ `f7f00ca7` FP32 on the four model sets (a to d: 545 rows, 300,425 tokens) in 15 ref.lock-held runs, 16 threads, 7,339 s of compute (receipts in `evidence/frozen-eval/reference/`); identical windows memoized (31 hits on the 134,400-token input, first hit recomputed: max abs difference 0.0) |
| Gate 1 tokenizer | pass | cpu-tested: 500 strings / 15,410 tokens, 0 id mismatches against tiktoken o200k_base, 0 byte-offset round-trip failures |
| Gate 2 log-probabilities (a + d) | pass | cpu-tested: max abs log-softmax difference 7.5e-5 over 153,771 tokens (gate 1e-3), 0 argmax differences, 0 token-id differences; includes the 134,400-token input (33 windows) and a name straddling the window boundary |
| Gate 3 spans (b + c) | pass | cpu-tested: 4,462 of 4,462 spans exact (gate 99.9%), 0 extension-only spans, Viterbi labels identical in 500/500 rows, argmax identical at all 146,654 tokens, complete output identical in 500/500 rows. Log-probabilities (not gated on b + c) differ by more than 1e-3 in 10 rows, only in labels whose log-probability is below -21; QUALITY.md section 1 traces them to router near-ties |
| Gate 3 spans and redacted text (a) | pass | cpu-tested: 16/16 spans exact, redacted text byte-identical in 5/5, full results identical in 5/5 |
| Gate 4 span F1 (b, sanity) | reported | cpu-tested: 0.920 typed / 0.924 untyped with the gold spans as given, 0.925 / 0.930 with adjacent same-label gold spans merged, next to the card's 0.926 (a different set: all languages, unpublished label corrections); identical for opf FP32 (QUALITY.md section 2) |
| Gate 6 service | pass | measured: 24/24 concurrent responses equal to sequential ones; a 131,072-character (56,263-token, 14-window) request answered with HTTP 200 in 22.1 s, peak RSS 3.28 GiB (gate 4 GiB) |
| CPU tokens/s | done | measured (host shared with other sessions' jobs, load average 10 to 15): 8 threads 2,520 to 2,640 tokens/s at 512 and 4,096 tokens, 2,280 to 2,610 at 32,768; 16 threads 3,060 to 3,710 (QUALITY.md section 4) |
| Router rows per expert | done | measured: per layer and window size over 259,755 tokens of natural text; full 4,096-token windows activate 127 to 128 experts per layer, busiest expert 376 to 637 rows on average (QUALITY.md section 5, `router-summary.json`) |
| Router flips (rows over 1e-3) | done | cpu-tested: in all 10 rows the CPU backend's top-4 first differs from opf's at a token whose opf 4th-versus-5th gate-logit margin is at most 6e-7 (once exactly 0); `router-flips.json`, QUALITY.md section 1 |
| No third-party dataset text in git | done | measured: 32-character probes from 3 positions of every PII-Masking-300k and SPY row (1,500 probes) against `git log --all -p` and the uncommitted files: 0 hits |
| ctest | pass | cpu-tested: 3/3 (`unit`, `tokenizer`, `forward`) with the model at this package's code |
| SDK route | done | compiled: `gufo extension install` with the deployed 0.41.0 SDK into an empty store, `Installed privacy_filter 0.1.0` |

Changes to the module in this package (numerics unchanged; the forward
test and the frozen evaluation ran with them):

- The CPU backend also prefaults the 256 MB token embedding table at load.
  With only the experts prefaulted, each new token id faulted its embedding
  row in from the NFS-backed weights (QUALITY.md section 3).
- `ForwardTaps::router_only` (router choices without activation copies) and
  `Redactor::Result` (the response from a finished prediction) for the
  evaluation runner.

Tool-only change after the evaluation runs (`f98b5ab`, compiled in tree):
`privacy_filter_eval --router-choices` dumps every token's chosen experts
for the router flip diagnostic. The module's sources are unchanged since
`dd8f485`, the commit the evaluation binary was built from.

Incident: the Nix store path the earlier build used as its vendored Cargo
source (`/nix/store/76p3v5pf...-cargo-vendor-dir`, hy-memory's, not
GC-rooted) was garbage-collected on build-host during this package.
The locked crates were fetched instead with
`cargo fetch --locked` (the documented route in `THIRD_PARTY_NOTICES.md`;
88 crates, checksums from `Cargo.lock`) into a Cargo home outside the
checkout, and both builds were repeated with it.

## NPU backend, privacy-npu package

Placement: [NPU-PLAN.md](NPU-PLAN.md). Emulated quality and the default
format: [QUALITY.md](QUALITY.md) section 6. Device checks still to run:
[HARDWARE.md](HARDWARE.md). Review checklist: [REVIEW.md](REVIEW.md).
Logs: `docs/evidence/privacy-npu/`. **No step opened an NPU or GPU**; the
build host has no XDNA device. One more label here: **emulated
(format-level), not device**.

| Item | State | Evidence |
| --- | --- | --- |
| Gemm interface, host path | done | compiled: `gemm.hpp` with an emulated (`gemm_emulated.cpp`) and a device (`gemm_device.cpp`, Gufo `BfpGemm` / `Q8Gemm` through `<gufo/ext/experimental/npu.hpp>`) implementation under one host path (`npu_backend.cpp`); per layer one Run for q/k/v, one for o, one with up to 128 expert gate/up calls and one with up to 128 down calls |
| Device implementation | measured on 2026-12-13 | compiled in tree and through the deployed SDK; every `gufo::` symbol the module imports (18 in `gufo::npu`) is exported by the deployed `gufo` 0.41.0 binary (`nm`, measured). Not executed in this package (no device); run on a Strix Halo NPU on 2026-12-13, section "NPU on the device" |
| Provider switch | done (superseded at `90274e6`: the provider serves the NPU only, `--privacy-filter-backend` is removed and the CPU backend is never served; the text below describes `5fc7a3c`) | cpu-tested: `--npu` / `--privacy-filter-backend npu` start the NPU backend only after `gufo::npu::ProbeDevices()` (sysfs only) finds a device; here `gufo decide --npu` and `gufo serve decision --npu` exit 1 with "no AMD XDNA NPU on this machine (no amdxdna node under /sys/class/accel); run without --npu to use the CPU backend", and without `--npu` the CPU backend serves (decide, serve 200/400 paths) under `the sandbox wrapper` with the GPU variables empty |
| Plan arithmetic | done | cpu-tested: `privacy_filter.npu_unit` from the committed safetensors header: 1,258,291,200 expert parameters; arenas bfp16 3.375 GiB of experts (over the 2 GiB BfpGemm limit: split into 2 x 4 layers, 4.92 GiB pinned), q8 2.17 GiB pinned, q8x2 3.25 GiB pinned (limit 4 GiB); even-routing Runs and dispatches at 128, 512 and 4,096 tokens (NPU-PLAN.md sections 3 and 5) |
| Measured-routing plans | done | measured routing, plan arithmetic: `privacy_filter_eval --plan-stats` at windows of 128, 512 and 4,096 tokens: grouping turns 1,650 to 2,060 Runs per window into 32; BfpGemm 1,000 to 1,100 jobs per window, Q8Gemm 1,900 to 42,000 (NPU-PLAN.md section 5) |
| Program for the experts | chosen | BfpGemm; products-only cost from Gufo's figures (assumed) beats the CPU only on windows of about 512 tokens or more |
| Format emulation | done | cpu-tested: `privacy_filter.npu_unit` (format error against double: q8 6.0e-4 to 8.5e-4, q8x2 1.2e-5 to 2.2e-5, bfp16 1.2e-3 to 1.6e-3; the bfp encoder equals Gufo's `EncodeBfp16Block`), `privacy_filter.npu_forward` (fp32 variant bit-identical to the CPU backend with identical routing; each format at least 99% argmax agreement on 23 cases, fixture spans kept) |
| Frozen eval, three formats | done | emulated (format-level), not device: all pass the proposed gate. bfp16 99.0% of spans equal to FP32 on (b)+(c), recall -0.20 / -0.22 point; q8x2 100%, 0 / 0; q8 99.2%, -0.07 / 0; no fixture span changes (QUALITY.md section 6) |
| Default format | bfp16 | from the table and the plan: all pass the gate, only BfpGemm suits the expert calls; q8x2 was selectable at that time; superseded at `90274e6`: bfp16 only (section "NPU on the device") |
| ctest | pass | cpu-tested: 5/5 (`unit`, `tokenizer`, `forward`, `npu_unit`, `npu_forward`) with the model; without it `unit` and `npu_unit` pass and the three model tests skip. `privacy_filter.npu_device` (label `npu`) is not run. Select CPU tests with `ctest -L cpu -LE 'gpu\|hip\|npu' -R '^privacy_filter\.'` (or `-L cpu`): `-LE gpu` alone selects 6 tests, the sixth being `privacy_filter.npu_device` (labels `npu`, `hardware`), so no CPU-only checklist may use it (measured with `ctest -N`, `evidence/fix-review/ctest-selection.log`). Re-run at the fix round: 5/5 again (below) |
| HARDWARE.md | written | four device checks with commands and gates: probe and upload, one-layer numerics, full parity and recall gate, tokens/s |
| Registry readiness | done, not submitted | measured: REVIEW.md checklist; clean clone of `d5cd37b` installed with networking off (0 warnings, 23 s), digest `sha256:2a6cee09...` equal to `registry.py digest`; with an empty Cargo home the install stops at configure with the `cargo fetch --locked` command; `registry/privacy_filter.json` re-pinned to `d5cd37b`, `api_version >= 0.3.76`, passes the registry's entry validation. Superseded by the fix round: the draft now pins `a8ab7de` (below) |

Findings for the maintainer, not acted on beyond what is said:

- The bfp16 expert weights need 3.375 GiB as BfpGemm lays them out, against
  its 2 GiB arena limit (the brief's 1.32 GiB estimate ignores padding).
  Implemented split: two BfpGemm instances of four layers each, costing
  780 MiB more pinned memory, up to four hardware contexts (each instance
  loads `bfpgemm` and `bfpgemm_s`, one context per program; whether the
  driver accepts four is open, `HARDWARE.md` N1) and two context switches
  per forward (assumed 2 to 3 ms each).
- Q8Gemm caches one instruction stream per distinct call list without
  eviction (`q8_gemm.cpp:84`, `:375`); grouped expert Runs have
  data-dependent row counts, so a long-running server's cache would grow
  without bound. A Gufo-side fix (eviction or shape-keyed templates) would
  be needed before Q8 experts are served.
- On Gufo's published per-tile and per-dispatch figures (assumed), the
  NPU's products alone run slower than the CPU backend's whole forward on
  short requests (about 1,900 tokens/s on the evaluation's average
  291-token request against 2,280 to 2,640 on 8 CPU threads); the NPU wins
  only on windows of about 512 tokens or more. This sharpens the earlier
  finding that the CPU baseline is above the design's 2k tokens/s deferral
  threshold. Placement stays NPU, as decided.
- `api_version` raised from `>= 0.3.67` to `>= 0.3.76`: the module now
  includes `<gufo/ext/experimental/npu.hpp>`, which has no API promise.

## Fix round after the verifier's review (2026-12-11)

The single-pass verifier (`exec/results/verify-privacy_filter.json`)
found one major and seven minor items. All eight are fixed. Logs:
`docs/evidence/fix-review/`. Nothing here ran on a GPU or an NPU.

| # | Finding | Change | Evidence |
| --- | --- | --- | --- |
| 1 (major) | The provider-glue credit named `mecattaf/pplx-decider-gufo-extension` (no such repository), Apache-2.0, at `e03b0ad1` | `NOTICE`, `UPSTREAM.md`, `THIRD_PARTY_NOTICES.md`, the `provider.cpp` header and `REVIEW.md` now name `ConjunctionCreature/pplx-decider-gufo-extension` (the registry's `pplx_decider`), MIT, at `ec304ff66d` (0.1.1, the registry-listed release), and say that `src/provider.cpp` (and `src/runner.cpp`) are unchanged in `e03b0ad1` (0.1.2). `NOTICE` reproduces its MIT licence with "Copyright (c) 2026 Conjunction Creature (conjunctioncreature.com)". `REVIEW.md` lists it among the MIT sources. No code changed | read: the donor clone's `origin`, `LICENSE`, `git log` (`ec304ff` 0.1.1, `e03b0ad` 0.1.2) and `git diff --stat ec304ff e03b0ad` (no change to `src/provider.cpp` or `src/runner.cpp`; `src/provider.cpp` compared byte for byte at both); the registry's `extensions/pplx_decider.json` pins `ec304ff66d123e4a65353a1046555012a98ecbcf`, licence MIT |
| 2 | `ctest -LE gpu` selects 6 tests, the sixth being `privacy_filter.npu_device` | The ctest row above and the `extension.cmake` comment state the selection: `-L cpu` or `-LE 'gpu\|hip\|npu'`, never `-LE gpu` alone. The labels are unchanged (the device test is correctly `npu`, `hardware`) | measured: `ctest -N` per filter (`ctest-selection.log`) |
| 3 | `score.bias` and `router.bias` were settled only end to end; the layer taps had no tolerance | `privacy_filter.forward` now checks: every tap (embedding, after attention, after the experts, final norm) within 1e-4 of the opf tap's largest magnitude, per layer; router weights within 1e-4 absolute, per layer; `score.bias` present and zero; every layer's `router.bias` present and the largest non-zero. The taps are relative because the residual stream grows from about 1e2 to 2.5e4 over the 8 layers: an absolute 1e-3 (the verifier's example) would fail on float32 rounding in layer 7 (0.068 measured) | cpu-tested: passes, worst relative tap 7.0e-6 (final norm), 4.4e-6 (layer 7), router weights 8.9e-7, `score.bias` 0, `router.bias` 0.58 to 1.10 per layer (`forward-report.json`). Negative control: two perturbed taps in a copy of the reference fail exactly `opf-sample-1` layer 3 after attention and `unicode-names` layer 5 router weights (`negative-control.log`) |
| 4 | `NPU-PLAN.md` counted two hardware contexts for the bfp16 split | Up to four: each `BfpGemm::Open` loads `bfpgemm` and, where installed, `bfpgemm_s` (Gufo 0.41.0 installs both), each `Program::Load` creates an `xrt::hw_context`. `HARDWARE.md` N1 now records how many contexts XRT accepted, alone and beside another NPU user | read: `bfp_gemm.cpp:788-799`, `xrt_backend.cpp:101`, `cmake/GufoNpuDesignList.cmake:12` at v0.41.0. Whether the driver accepts four is not known (no device) |
| 5 | `QUALITY.md` / `EVALUATION.md` said gate 5 had no Q8 path; section 6 gave the largest log-prob differences as 4.6 to 21 | Gate 5 reads "emulated only, section 6" in both (q8 -0.07 point, q8x2 0, no fixture change). The range is 0.008 (q8x2 on the fixtures) to 21 | read: `evidence/privacy-npu/formats.json` (per set and format: bfp16 6.3 to 21.1, q8 4.6 to 20.2, q8x2 0.0084 to 14.8) |
| 6 | `REVIEW.md` said the extension reads six model files | It pins six and opens four (`config.json`, `model.safetensors`, `tokenizer.json`, `viterbi_calibration.json`); `README.md` and `tokenizer_config.json` are pinned but never opened. Kept pinned: the model card carries the licence | read: every file name the code opens (`model_files.cpp`, `provider.cpp`, `tokenizer-rs/src/lib.rs`) |
| 7 | `tokenizer-rs/CMakeLists.txt` said "logic unchanged"; `npu_plan.hpp` cited `q8_gemm.hpp:39` | The header names what was added against hy-memory `8f420cae` (the `PRIVACY_FILTER_CARGO_HOME` cache variable, used by the crate check and passed to cargo as `CARGO_HOME`); `UPSTREAM.md` says so too. The cite is `q8_gemm.hpp:34` | read: a name-normalised diff against the donor file; `kMaxArenaBytes` at `q8_gemm.hpp:34` |
| 8 | README's `Use` started with an install by URL, which fails while the repository is private | One line before it: the repository is private for now, install from a local clone | written |

Registry draft (**measured**): `d5cd37b` carries the wrong credit, so the
draft is re-pinned to the fix commit `a8ab7de`. A clean clone of it from
GitHub (0 changed files before and after) installed with the deployed
0.41.0 SDK and the prepared Cargo home inside `unshare -rn` (only `lo`,
down; GitHub unreachable) in 19 s with 0 compiler warnings
(`sdk-install-offline-a8ab7de.log`); the digest `gufo extension install`
recorded, `sha256:9a8cd434e72b...`, equals `registry.py digest` of the
clone; the updated entry passes `registry.py`'s entry validation with no
errors or warnings, and its name, version, `api_version` and platforms equal
the clone's `extension.json`. The empty-Cargo-home stop was not repeated:
the crate check did not change.

Build and tests at the fix round (the staged working tree; its code equals
`a8ab7de`, only `STATUS.md` and the evidence were added after the runs):
**compiled**: all 8 manifest targets in tree, status 0, 0 warnings
(`build.log`). **cpu-tested**: `ctest -L cpu -LE 'gpu|hip|npu'` 5/5 with
the model (`forward` 5.6 s at 16 threads: log-prob max abs 9.7e-5 over
7,529 tokens, 0 argmax differences, Viterbi labels and complete output
equal in 23/23, router choices equal in all 8 layers of the 3 tapped
cases); without the model 2 pass and 3 skip. The frozen evaluation and the
serve smoke were not re-run: the module's numerics and request handling did
not change (the module's source edits are comments only: the `provider.cpp`
header and the `npu_plan.hpp` cite).

## NPU on the device (2026-12-13)

First runs of the NPU backend on an XDNA NPU: build-host (AMD Ryzen AI Max+
395, Strix Halo), Linux 7.4.0-rc6 with `iommu=pt`, in-tree `amdxdna`
driver, NPU firmware 1.1.2.65, `/dev/accel/accel0`; XRT as bundled with
Gufo 0.41.0 (`gufo diagnose --section npu`: "XDNA NPU accel0 opens through
XRT", "NPU Strix Halo"). Each run was one job of the host's device lock
(one GPU or NPU job at a time), with unlimited locked memory, inside the
sandbox wrapper; output directories are under `evidence/npu-device/`, named
by the job and its UTC start. Weights: the Library copy of
`openai/privacy-filter@7ffa9a04` over NFS. The host was shared with other
jobs all night (I/O pressure about 90%, load from other sessions), so the
timings below are **measured** on a busy host, not a quiet one.

| Step | Build | Result | Label | Evidence |
| --- | --- | --- | --- | --- |
| N1 probe, bfp16 | `20735b9` | The device opened and both BfpGemm instances loaded (load 572 s with a cold page cache over a busy NFS share). Layer 0 ran (4 dispatches), then layer 1 stopped: `BfpGemm: instruction generation failed for 1 3 16 3 6 16 1474560 ...` | measured | `priv-npu-probe-20261213T000440Z/probe-bfp16.log` |
| N1 probe, q8x2 | `20735b9` | Loaded in 13.2 s; the probe request returned the expected 3 spans (`private_person`, `private_phone`, `private_email`) | measured | `priv-npu-probe-20261213T000440Z/probe-q8x2.log` |
| Cause of the bfp16 stop | - | The failing scalar list batches three down matrices 5 experts apart: stride `b_rep` 1,474,560 words. Gufo's BfpGemm `Plan` batches consecutive calls at any constant positive stride, but its dispatch generator accepts at most 2^20 words: calling `dispatch_generate` of `bfpgemm_dispatch.so` and `bfpgemm_s_dispatch.so` on the host (no device) generates for 1,048,576 and fails for 1,048,577, for batches of 2, 3 and 4. One 640 x 640 matrix is 294,912 words, so experts 4 or more apart cannot share a batch | measured (host-only, `tools`: the sweep is in the evidence directory) | `priv-npu-probe-20261213T000440Z/bfp_dispatch_sweep.{py,out}` |
| Fix | `66ecda0` | `npu::BfpBatchSafeOrder`: each BfpGemm Run's calls ordered so that ascending neighbours stay within 2^20 words (pieces of close matrices, last piece first; BfpGemm never batches a descending pair). `privacy_filter.npu_unit` tests it, including the failing case | cpu-tested | `src/privacy_filter/npu_plan.cpp`, `tests/npu_unit_test.cpp` |
| N1 probe, bfp16 | `66ecda0` | Loaded in 23.2 s (first NPU use of the job, weights in page cache); same 3 spans as q8x2; 34 BfpGemm dispatches for 8 layers; no `amdxdna` kernel message | measured | `priv-npu-rest-20261213T003844Z/probe/` |
| Serve (evidence b), bfp16 | `66ecda0` module | `gufo decide` with the installed module: exit 0, 3 spans, 2.3 s including load, decision 74 ms. `tools/serve_smoke.sh`: `gufo serve decision` loaded in 1,963 ms and answered typed (83 ms) and redacted (31 ms) requests 200, empty text 200, unknown field, bad `output_mode` and missing `text` 400. RSS 8,181 MiB after load, peak 7.9 GiB (VmHWM) | measured | `priv-npu-rest-20261213T003844Z/serve/` |
| N2 device test, bfp16 | `66ecda0` | Device against its CPU emulation on the 23 reference cases: layer 0 after the experts equal (max abs 0), logits within 9.5e-6; against the CPU FP32 backend max log-prob difference 6.28, argmax 2 of 7,529 tokens differ, spans of the five fixtures unchanged. The test then opened q8x2 in the same process and failed with `DRM_IOCTL_AMDXDNA_CREATE_BO` ENOSPC (ctest status 8); see the per-format runs below | measured | `priv-npu-rest-20261213T003844Z/device-test/` |
| N3 frozen evaluation, bfp16 | `66ecda0` | All four sets ran on the device (545 rows, 300,425 tokens). Gate passes: no fixture span changed; recall -0.20 point on PII-Masking-300k and -0.29 on SPY against the FP32 run (gate: at most 0.5 lower); 98.97% of spans equal to FP32 on (b)+(c). Device and emulation give identical spans in 542 of 545 rows: all fixtures and PII-Masking-300k rows; on SPY the emulation finds 3 `private_url` spans in 2 rows that the device does not (2,897 against 2,899 spans equal to FP32); on the adversarial set one row's account-number spans split differently. QUALITY.md section 8 | measured | `priv-npu-rest-20261213T003844Z/eval-bfp16/formats-npu.json` |
| N4 tokens/s, bfp16 | `66ecda0` | 512 tokens: NPU 1,323 to 1,478 tokens/s, CPU (8 threads, same job) 1,403 to 1,597. 4,096 tokens: NPU 2,018 to 2,151, CPU 1,477 to 1,688. 128 tokens: NPU 738 to 948. Load 3.6 to 5.2 s. The NPU backend still runs attention, router and SwiGLU on 8 host threads | measured (busy host) | `priv-npu-rest-20261213T003844Z/speed-bfp16/speed-inner.log` |
| N3 frozen evaluation, q8x2 | `66ecda0` | The fixtures ran (5 rows); SPY, PII-Masking-300k and the adversarial set each failed with `DRM_IOCTL_AMDXDNA_CREATE_BO` ENOSPC after 6, 23 and 31 rows. Q8Gemm caches one instruction buffer (an NPU buffer object) per distinct call list without eviction (`q8_gemm.cpp` `Stream`); grouped expert calls differ in nearly every window, so the device runs out of buffer space. Its `formats-npu.json` compares incomplete runs (`complete: false`) and is not a result | measured | `priv-npu-rest-20261213T003844Z/eval-q8x2/` |
| N4 tokens/s, q8x2 | `66ecda0` | 512 tokens: 281 to 447 tokens/s; 4,096: 502 to 777; load 15.8 to 19.2 s | measured (busy host) | `priv-npu-rest-20261213T003844Z/speed-q8x2/speed-inner.log` |
| Served format | `90274e6` | The provider serves bfp16 only; `--privacy-filter-npu-format` is removed. q8x2 and q8 stay in the library for the probe, the eval runner and the tests (`--number-format`) | written | `src/privacy_filter/provider.cpp`, `extension.json` |
| N2 device test, one format per process | `90274e6` | bfp16: passed (same numbers as above, 14.6 s). q8x2 alone: failed with `DRM_IOCTL_AMDXDNA_CREATE_BO` ENOSPC within the 23 cases (Q8Gemm's instruction buffers, as in N3) | measured | `priv-npu-dt-20261213T012203Z/device-test-{bfp16,q8x2}/` |
| Serve (evidence b), shipped default | `90274e6` module (digest `0351ce56a202`) | No provider option at all: `gufo decide` exit 0, 3 spans, 2.7 s including load; `tools/serve_smoke.sh`: `gufo serve decision` loaded in 2,003 ms, typed and redacted 200, empty 200, unknown field, bad `output_mode`, missing `text` 400; peak resident 8.0 GiB (VmHWM, 0.2 s sampler) | measured | `priv-npu-dt-20261213T012203Z/serve-default/` |
| Gate 6 on the NPU (`tools/eval/service_check.sh`) | `90274e6` module | 8 different requests at once, three rounds: 24/24 answers equal to the sequential ones, all 200. One 131,072-character request: 200 in 18.9 s, 3,551 spans (CPU backend: 3,545), server alive. Peak resident memory 8.30 GiB: the script's 4 GiB limit (set for the CPU backend) fails, so its report says `pass: false`; everything else passes | measured | `priv-npu-dt-20261213T012203Z/service/service-report.json` |
| CPU suite at this build | `90274e6` | `ctest -L cpu -LE 'gpu\|hip\|npu' -R '^privacy_filter\.'` with the model: 5/5 (`forward` 5.3 s, `npu_forward` 22.2 s at 16 threads) | cpu-tested | `priv-npu-dt-20261213T012203Z/ctest-cpu.log` |

Memory (evidence c): the served process holds about 8 GiB resident: the
memory-mapped BF16 weights (2.8 GB, prefaulted at load and still mapped)
and the two BfpGemm arenas with their staging buffers (planned 5.29 GB
pinned, NPU-PLAN.md section 3). Host `MemAvailable` fell by 4.9 GiB at load
(serve log). The GPU's GTT counter stayed below 26 MB in every job: the NPU
buffers do not count there. Not done in 0.1.0: releasing the mapped expert tables
after the upload, which would lower resident memory by about 2.5 GB (0.2.0
does it per layer: 3.08 GiB while serving, 3.48 GiB peak; section "0.2.0 on
the device").

Device time: 586 s for the first probe job (most of it the cold bfp16
load), 513 s for the probe, serve, device test, both evaluations and both
benches at `66ecda0`, 140 s for the per-format device tests, the default
serve, the service check and the CPU suite at `90274e6`. No amdgpu reset,
timeout, page fault or `amdxdna` message in any job's kernel log (the one
line in `priv-npu-dt-.../kernel.txt` is another session's CPU test crashing
while this job waited for the device lock).

## 0.2.0: packed experts, one instance, host workspace (privacy-npu-perf)

Work after the 0.1.0 device runs: the CPU part below, then the device runs
of the next section. Evidence directory of the CPU parts:
`evidence/perf-profile/` and `evidence/perf-integrate/`; the device steps are
in [RECIPES.md](RECIPES.md), their output in `evidence/npu-perf/`.
Environment: the same build host and toolchain as above (shared host, so read
ratios, not last digits); builds under the build lock, tests under the
reference lock through the runtime-isolation wrapper.

| Item | 0.1.0 | 0.2.0 | Label |
| --- | --- | --- | --- |
| Stage timers (`profile.hpp`, 21 stages incl. `pack_rows` and `unpack`; `--profile`, `--bench-text`, `profile_report.py`) | none | present; null pointer = original path, identical logits checksum `45c8eff4f67cdf76` and identical spans with and without it | cpu-tested |
| Expert layout | one matrix per expert (1x1x1): 128 + 128 matrices per layer, two BfpGemm instances, arenas 2 x 1,826,095,104 B | packs of 3 x 4 x 8 members: 11 gate/up (5,120 x 1,920) + 6 down matrices per layer, one instance, arena 1,632,632,832 B (1.52 GiB) | computed (`privacy_filter.npu_unit`, exact for six geometries) |
| Pinned memory | 4.92 GiB (planned 5.29 GB incl. staging) | about 2.3 GiB: arena + 780 MiB staging (one instance) | computed (VmLck is 0 on the device: the arenas are driver buffers) |
| Resident when serving | 8.30 GiB peak (measured) | 3.08 GiB serving, 3.48 GiB peak; expert tables released per layer at load | measured |
| Hardware contexts | up to 4 (two instances) | up to 2 | read |
| Tiles per window at 300 tokens, evenly spread routing | 2,500 to 3,000 | about 700 (88 per layer, fill 88%) | computed |
| Packed product against member product | - | 0 of 30,720 outputs differ, all 12 gate/up and 24 down member positions (wide 5,120 x 1,920 emulation) | cpu-tested |
| Pack geometries 6x4x8, 3x2x4, 1x1x1 against 3x4x8 | - | logits, log-probabilities and spans of the 23 reference cases bit-identical, bfp16 and fp32; fp32 with reference kernels bit-identical to the CPU backend | cpu-tested |
| Against the 0.1.0 probe | - | bfp16 300-token checksum unchanged; spans and results of all 23 cases byte-identical for the default pack, 1x1x1 and 6x4x8; CPU backend and q8 checksums unchanged | cpu-tested |
| `ForwardBatch` of 4 windows against 4 `Forward` calls | - | bit-identical (fp32 and bfp16); not used by the provider | cpu-tested |
| Host workspace, emulated host stages at 300 / 4,096 tokens (ms, medians, 8 threads) | expert_gather 3.6 / 356, weighted_sum 1.6 / 193, qkv_bias_rope 1.1 / 41.7, attention 56.7 / 842 | 0.6 / 8.6, 1.6 / 14.4, 0.9 / 8.7, 48.6 / 570 | cpu-tested (shared host) |
| Fast host kernels (`host_kernels = fast`) | - | max abs logit difference 2.45, argmax equal on 7,529 of 7,529 tokens, 22 of 23 cases keep their spans, the 5 fixtures keep theirs; no measurable host gain, so **off** (QUALITY.md section 9) | cpu-tested |
| Plain `y` path (`--no-epilogue`), small band, `--bench-batch`, thread sweep | - | implemented as switches; device timings in the next section | measured |
| Device test (`privacy_filter.npu_device`): device against emulation for the default pack, packed against 1x1x1 on layer 0, epilogue against `y` | 0.1.0 device test passed (above) | passed on the device (next section) | measured |
| CPU suite (`-L cpu`, with the model) | 5 of 5 | 5 of 5 (`npu_forward` now takes about 160 s at 8 threads: it builds eight more emulated backends) | cpu-tested |
| Install of the tree into an empty store | - | `gufo extension install` succeeds without a device; `gufo diagnose --section extensions` lists `privacy_filter 0.2.0` and the provider `privacy-filter` | measured (no device) |
| Q8 formats | not served; ENOSPC on the device | not served; accepted only with packs 1x1x1 (the tools default to it) | cpu-tested |

Findings that change a plan (from the CPU work): BfpGemm's small program is
entered on the 4th consecutive Run of at most 128 rows, not the 5th
(`BfpModeTracker`, read); the device Gemm requires the packed calls of one
Run to share their K slot layout (true for both expert members, K 640); the
emulation has no zero K padding chunks, so where the device stores bf16 -0.0
it turns +0.0 on a later zero chunk (sign of zero only, the same for every
layout); the old probe's `--jsonl` crashed on a `{"repeat": ...}` line and
is fixed.

## 0.2.0 on the device (privacy-npu-perf, 2026-12-13)

Strix Halo XDNA NPU, Linux 7.4.0-rc6, `amdxdna`, firmware 1.1.2.65, Gufo
0.41.0, bfp16, through the build host's device lock; no job opened the GPU.
Each row names its kit job; the output is in `evidence/npu-perf/<job>/`.
Release configuration chosen by the sweep: pack 3x4x8, 8 threads, epilogue,
reference host kernels, no small band (all compiled defaults, so the measured
build is the shipped one). Release build: 1ea3566 (per-layer table release);
the earlier jobs ran f8b2938, which differs only in when the expert tables are
released at load.

| Step (kit job) | Result | Label |
| --- | --- | --- |
| Baseline profile, 0.1.0 path with stage timers (`pfperf-profile-base-20261213T080129Z`) | 98 / 196 / 229 / 1,455 ms at 128 / 300 / 512 / 4,096 tokens; short windows NPU-bound (expert Gemms 66-74%), the 4,096 window 85% host (attention 562 ms, expert_gather 214, allocation 228); microbench unit costs of BfpGemm and Q8Gemm (PERF.md section 2). Overlapped CPU-lane jobs | measured |
| First try of that step (`pfperf-profile-base-20261213T075559Z`) | stopped: each probe waited on NFS page-ins past its 90 s limit while another job churned the page cache. Fixed in the payloads (011f66f): the job pins the weights in the page cache (mlockall on a read-only mapping), as the 0.1.0 runs did | measured |
| Geometry and switch sweep (`pfperf-sweep-20261213T080543Z`) | 3x4x8 chosen by the written rule (PERF.md section 4.3); 8 threads; epilogue kept (plain `y` path 2.1 times slower); small band and fast kernels within 2%: off; `--bench-batch 4` 116 ms per 300-token window (1.6x throughput, not used by the provider). Same logits checksum for all five geometries. Overlapped CPU-lane jobs: ratios only | measured |
| 0.1.0 path against 0.2.0, interleaved in one job (`pfperf-ab-20261213T081222Z`, CPU lane idle) | 128 tokens 93.5 / 97.5 ms (0.96x), **300 tokens 203.5 / 118.5 ms (1.72x)**, 512 tokens 240.5 / 158.0 ms (1.52x), 4,096 tokens 1,447.5 / 917.5 ms (1.58x); probe resident 7.91 / 2.93 GiB | measured |
| Gates (`pfperf-gate-20261213T082159Z` at f8b2938, `pfperf-gate-20261213T084441Z` at 1ea3566) | `privacy_filter.npu_device` passed: device against emulation as 0.1.0 (logits 9.5e-6, argmax 2/7,529, fixtures 5/5), 3x4x8 against 1x1x1 and epilogue against `y` bit-equal in 21/21 cases; number-format gate passes (-0.20 / -0.29 point, fixtures unchanged); spans equal to the 0.1.0 device run in 545 of 545 rows | measured |
| Served (`pfperf-serve-20261213T085032Z`, 1ea3566 installed into an empty store) | `gufo decide` 3 spans; serve smoke passed; 24/24 concurrent equal sequential; 131,072 characters 200 in 12.7 s; 300-token requests p50 / p95 125 / 129 ms; 3.08 GiB serving, 3.48 GiB peak (gate 6 passes); server CPU 1.23-1.46 s per 1,000 tokens | measured |
| Number formats (`pfperf-q8-20261213T083612Z`) | q8 124 / 237 / 359 ms and q8x2 181 / 367 / 590 ms at 128 / 300 / 512 tokens (steady state, 1x1x1): bfp16 stays the format | measured |
| Second NPU user (`pfperf-two-npu-20261213T085657Z`): Qwen3Guard-Stream-0.6B serving on the NPU beside privacy_filter | both servers reach ready, both hardware contexts accepted; alone 8.0 requests/s (privacy, 300 tokens) and 15.6 pushes/s (guard); both busy 4.4 and 4.6 (p95 233 and 407 ms); guard idle: privacy 8.1 requests/s; no errors (PERF.md section 6) | measured |
| Install by URL from the public tag (`pfperf-url-smoke-20261213T090737Z`) | `v0.2.0` (1ea2437) installed into an empty store in 20 s (crates fetched beforehand), recorded digest `sha256:773ccd7c...`; `gufo decide` 3 spans in 58 ms and serve smoke passed through that module | measured |
| CPU suite at 1ea3566 (`-L cpu`, with the model) | 5 of 5 | cpu-tested |

Device time of this work: 1,582 s (26 minutes) over 11 jobs, against a
75-minute budget. No amdgpu or `amdxdna` line in any job's kernel log.

## Observations

- opf's own default (BF16 weights) differs from opf FP32 on 2 of 23 cases:
  `cjk` (an address span one character longer) and `numbers` (`55120`
  labelled `private_person` instead of `private_address`). This extension
  matches opf FP32 on all 23; its log-probabilities differ from opf BF16 by
  up to 5.4.
- The CPU window is opf's CPU default, 4,096 tokens; text is split into
  non-overlapping windows exactly as opf does (the 6,581-token case uses two
  windows and matches).

## Not done here

- On the NPU: a second process using the NPU at the same time (N1's second
  run), the 32,768-token bench, a long soak of the server (bfp16 has no
  per-request cache, but its memory over hours is not measured), GPU and NPU
  work at once, and a quiet host for 0.1.0 (0.2.0's A/B and serve jobs ran
  with the CPU lane idle).
- Gufo upstream: BfpGemm's `Plan` could refuse batch strides above 2^20
  words itself, and Q8Gemm's instruction cache needs a bound before Q8
  experts can be served; this extension works around the first and does not
  serve Q8.
- CredData and non-English evaluation sets; the card's numbers are not
  re-measured.
- Throughput on a quiet host, a tuned CPU kernel, and cold-cache
  first-request latency after the embedding prefault.
- Registry: `registry/privacy_filter.json` is a draft (not submitted); the
  repository is private, which the registry cannot fetch.
- `flake.nix` is written, not evaluated (it fetches the Gufo flake).
