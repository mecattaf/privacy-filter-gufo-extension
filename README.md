# privacy_filter: OpenAI Privacy Filter for Gufo

A Gufo decision provider for
[openai/privacy-filter](https://huggingface.co/openai/privacy-filter): a
bidirectional token classifier that finds personally identifiable
information (PII) and secrets in text and returns character spans and a
redacted copy. The output follows the reference runtime's (`opf`) result
schema.

- Model: 8 layers, hidden size 640, 128-expert top-4 mixture of experts
  (about 50M active of 1.4B parameters), banded attention (128 tokens each
  side) with per-head sinks, o200k_base tokenizer, 33 BIES labels over 8
  categories: `account_number`, `private_address`, `private_date`,
  `private_email`, `private_person`, `private_phone`, `private_url`, `secret`.
- Weights: original BF16 `model.safetensors` at revision
  `7ffa9a043d54d1be65afb281eddf0ffbe629385b` (2.8 GB), pinned in
  `extension.json` and `models.lock.json`.
- Memory: the BF16 expert tables stay memory-mapped and are read in at load
  (about 2.8 GB resident).
- Backends:

  | Backend | State |
  | --- | --- |
  | `cpu` | This release. FP32 from the BF16 checkpoint; the oracle and baseline for the NPU backend. Needs no GPU, so the provider is available in every Gufo build. |
  | `npu` (AMD XDNA) | Not written yet. `--privacy-filter-backend npu` is refused with an explanatory error. |

## Limits (read before relying on it)

Privacy Filter is a redaction and data-minimisation aid, not an
anonymisation, compliance or safety guarantee (model card). It misses
spans: OpenAI's own evaluation reports span F1 0.926 on PII-Masking-300k but
only 0.617 for secrets on CredData, and recall for clue-free addresses
(0.214) and dates (0.220) is low. It is primarily English and degrades on
non-Latin scripts. The label policy is fixed; changing it needs finetuning.
Use it as one layer of a privacy design, with review where mistakes matter.

The output is the reference runtime's span schema (below), not OpenAI's
moderation (`/v1/moderations`) shape: it has no flagged/category-score
fields, and a client that expects moderation results needs an adapter.

This extension reproduces the reference runtime; it does not improve the
model. [docs/QUALITY.md](docs/QUALITY.md) has the frozen evaluation against
`opf` (what was measured, the numbers, what was not checked) and
[docs/EVALUATION.md](docs/EVALUATION.md) the protocol. In short, on the CPU
backend (FP32), against `opf` FP32:

| Check | Result | Evidence |
| --- | --- | --- |
| Tokenizer, 500 strings | ids equal tiktoken `o200k_base`, byte offsets round-trip | cpu-tested |
| Log-probabilities, fixtures and 40 adversarial strings (153,771 tokens, up to 134,400 per input) | max abs difference 7.5e-5 (gate 1e-3), argmax identical | cpu-tested |
| Spans, 300 PII-Masking-300k and 200 SPY rows | 4,462 of 4,462 identical (gate 99.9%), complete output identical in every row | cpu-tested |
| Span F1, 300 English PII-Masking-300k rows | 0.920 to 0.930 by scoring variant (card: 0.926 on its own set) | cpu-tested |
| 8 concurrent requests; one 131,072-character request | answers equal to sequential ones; 200 in 22 s, peak RSS 3.3 GiB | measured |
| CPU throughput, shared host | 2,280 to 2,640 tokens/s with 8 threads, 3,060 to 3,710 with 16 | measured |
| NPU backend | not written yet | - |

Nothing was run on a GPU or an NPU.

## Use

```sh
gufo extension install https://github.com/mecattaf/privacy-filter-gufo-extension
gufo decide --model /path/to/privacy-filter --request request.json
gufo serve decision --model /path/to/privacy-filter      # POST /v1/systemone
```

Request (JSON object; unknown fields are rejected with 400):

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `text` | string (UTF-8) | required | Text to scan. |
| `output_mode` | `"typed"` or `"redacted"` | `"typed"` | `typed` keeps the category in each span and placeholder (`<PRIVATE_PERSON>`); `redacted` uses label `redacted` and `<REDACTED>`. |
| `decode_mode` | `"viterbi"` or `"argmax"` | `"viterbi"` | Constrained BIES Viterbi with the model's calibration biases, or per-token argmax. |
| `trim_whitespace` | boolean | `true` | Trim Unicode whitespace (Python `str.isspace`) from span edges. |
| `discard_overlapping_predicted_spans` | boolean | `false` | Keep only non-overlapping spans per label. |

Response: `schema_version` 1, `summary` (`output_mode`, `span_count`,
`by_label`, `decoded_mismatch`), `text`, `detected_spans` (`label`, `start`,
`end` in Unicode code points as in opf, `text`, `placeholder`, plus
`byte_start`/`byte_end` UTF-8 offsets), `redacted_text`, and `warning` when
the tokenizer could not reproduce the input exactly.

Options for `gufo decide` and `gufo serve decision`:

| Option | Default | Meaning |
| --- | --- | --- |
| `--context N` (Gufo) | 8192 | Largest request in tokens; longer requests get 400. |
| `--privacy-filter-window N` | 4096 | Tokens per forward window (opf's CPU default). Text is split into non-overlapping windows exactly as opf does. |
| `--privacy-filter-threads N` | min(8, hardware threads) | CPU threads. |
| `--privacy-filter-backend` | `cpu` | Only `cpu` exists in this release. |

## Build and test

The extension builds with Gufo's extension SDK (`gufo extension install`) or
in tree (`-DGUFO_EXTENSION_DIRS=...`). The Rust tokenizer bridge builds
offline with `cargo --frozen`; see `THIRD_PARTY_NOTICES.md` for preparing
the locked crates.

```sh
ctest -R '^privacy_filter\.' -L cpu
```

- `privacy_filter.unit`: operators against double-precision references,
  Viterbi and span reconstruction against goldens captured from opf, config
  contract. Needs nothing.
- `privacy_filter.tokenizer`: the model's `tokenizer.json` through the Rust
  bridge against tiktoken o200k_base ids and opf's character offsets.
  Needs `GUFO_PRIVACY_FILTER_MODEL`.
- `privacy_filter.forward`: the CPU backend and whole pipeline against opf
  FP32 (log-probabilities within 1e-3, identical labels, spans and output),
  layer taps and router choices. Needs `GUFO_PRIVACY_FILTER_MODEL`; the
  opf capture it compares with is committed in `tests/fixtures/reference`
  (written by `tools/reference/capture_reference.py`;
  `GUFO_PRIVACY_FILTER_REFERENCE` selects another capture).

Model-dependent tests skip (exit 77) without their variables.
`docs/STATUS.md` records what has been run, with evidence labels.
`privacy_filter_eval` and `tools/eval/` run the frozen evaluation
(`docs/EVALUATION.md`); `tools/eval/fetch_datasets.py` rebuilds the
third-party rows, which are not in this repository.
`docs/MODEL-CONTRACT.md` describes the checkpoint contract the loader
enforces.

## Licence

Apache-2.0. See `NOTICE`, `UPSTREAM.md` and `THIRD_PARTY_NOTICES.md`.
