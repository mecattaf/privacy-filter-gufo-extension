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

## Plan items priv-p0 to priv-p10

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

- `gufo decide`: exit 0, 4 spans (`private_person`, `private_phone`,
  `private_email`, `account_number`), decision 74 ms, 1.4 s including load.
- `gufo serve decision` on 127.0.0.1: model loaded in 1,039 ms, RSS
  2,773 MiB; typed request 200 (67 ms), redacted request 200 (31 ms), empty
  text 200, unknown field 400, bad `output_mode` 400, missing `text` 400
  (`invalid_request_error` with the provider's message).
- Before the expert prefault (first smoke): load 956 ms at RSS 374 MiB, but
  the first `decide` took 19.0 s and a second short request 1.1 s, from
  first-use page faults on the NFS-backed weights. The backend now reads the
  2.5 GB of expert tables once at load with Gufo's
  `gufo::platform::PrefaultMappedRange` (`CpuBackendOptions::prefault_experts`).
  The page-cache state of the two runs was not controlled.

## CPU throughput (measured, `privacy_filter_probe --bench`, warm cache, nice 10, shared host)

| Threads | Tokens per call | Seconds (5 runs) | Tokens/s |
| --- | --- | --- | --- |
| 8 | 512 | 0.43 to 0.50 | 1,020 to 1,200 |
| 8 | 4,096 | 3.05 to 3.26 | 1,260 to 1,340 |
| 16 | 512 | 0.28 to 0.30 | 1,710 to 1,860 |
| 16 | 4,096 | 2.06 to 2.16 | 1,900 to 1,990 |

FP32 throughout with no fused multiply-add (`-ffp-contract=off`); this is the
oracle, not a tuned kernel. About 108 MFLOP per token, so 8 threads reach
about 140 GFLOP/s.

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

- priv-p11 frozen evaluation (PII-Masking-300k, SPY, adversarial) and
  priv-p12 onward: not started.
- NPU backend: interface only (`backend.hpp`); `--privacy-filter-backend npu`
  is refused with an explanatory error.
- `flake.nix` is written, not evaluated (it fetches the Gufo flake).
- Throughput was measured on a shared host; a quiet-host number and a
  tuned CPU kernel are open.
