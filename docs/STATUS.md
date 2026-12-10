# Status

Updated 2026-12-10. Evidence labels: **written** (code exists, not
compiled), **compiled**, **cpu-tested** (run on CPU, result observed),
**reference-captured** (output of the official runtime recorded),
**measured**, **assumed**. Nothing here has run on a GPU or NPU; every run
below was CPU-only under `runtime-test` with `HIP_VISIBLE_DEVICES`,
`ROCR_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` empty and a 12 GiB memory
cap. Logs are in `docs/evidence/`.

Environment: compute-host (32 hardware threads, shared with other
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
Per-row outputs and the dataset rows stayed on compute-host under
`/var/tmp/extension-tests/data/privacy-filter` (not redistributable).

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
GC-rooted) was garbage-collected on compute-host during this package.
The locked crates were fetched instead with
`cargo fetch --locked` (the documented route in `THIRD_PARTY_NOTICES.md`;
88 crates, checksums from `Cargo.lock`) into a Cargo home outside the
checkout, and both builds were repeated with it.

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

- NPU backend: interface only (`backend.hpp`); `--privacy-filter-backend npu`
  is refused with an explanatory error. Not written yet; the evaluation
  harness takes `--backend` / `--number-format` for it.
- CredData and non-English evaluation sets; the card's numbers are not
  re-measured.
- Throughput on a quiet host, a tuned CPU kernel, and cold-cache
  first-request latency after the embedding prefault.
- Registry: `registry/privacy_filter.json` is a draft (not submitted); the
  repository is private and the release commit is not chosen (priv-p15).
- `flake.nix` is written, not evaluated (it fetches the Gufo flake).
