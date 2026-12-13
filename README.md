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
- Memory (0.2.0, computed, not run yet on the device): one BfpGemm arena of
  1,632,632,832 B (1.52 GiB) plus BfpGemm's 780 MiB staging, about 2.3 GiB
  pinned, and the expert tables of the memory-mapped BF16 weights are
  released after the upload (about 256 MB of embeddings stay mapped). Target
  while serving: at most 3.5 GiB resident, **not run yet**. 0.1.0 (measured):
  two arenas, 4.92 GiB pinned, about 8 GiB resident (docs/QUALITY.md
  section 8).
- Backends:

  | Backend | State |
  | --- | --- |
  | `cpu` (tests only, not served) | FP32 from the BF16 checkpoint; the oracle the tests and the evaluation tools compare the NPU backend with. The provider never constructs it. |
  | `npu` (AMD XDNA), served | **Measured on a Strix Halo NPU (Linux 7.4.0-rc6, `amdxdna`).** Projections and grouped expert products in bfp16 on Gufo's BfpGemm program, attention, router and SwiGLU on 8 host threads ([docs/NPU-PLAN.md](docs/NPU-PLAN.md)). Starts only where the kernel exposes an XDNA device and refuses otherwise. On the device it passes the number-format gate on the frozen evaluation (below; [docs/QUALITY.md](docs/QUALITY.md) section 8) and runs at about 2,100 tokens/s on 4,096-token windows, about the 8-thread CPU's speed at 512 tokens (busy host). 0.1.0 resident memory about 8 GiB; 0.2.0 figures: not run yet. |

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
| NPU number formats on the frozen evaluation, against the FP32 run | all three pass the proposed gate (recall at most 0.5 point lower, fixtures unchanged): bfp16 (default) 99.0% of spans equal, recall -0.20 / -0.22 point; q8x2 100% equal; q8 99.2% equal, -0.07 / 0 point | emulated (format-level), not device |
| NPU backend (bfp16) on a Strix Halo NPU, frozen evaluation against the FP32 run | gate passes: no fixture span changed, recall -0.20 point (PII-Masking-300k) and -0.29 (SPY); 98.97% of spans equal to FP32 (gate 3's 99.9% is the FP32 port's gate and is not met by bfp16); device spans equal its CPU emulation's in 542 of 545 rows | measured |
| NPU service, 8 concurrent requests; one 131,072-character request | 24/24 answers equal to sequential ones; 200 in 18.9 s; load 2.0 s; peak resident memory 8.3 GiB (gate 6's 4 GiB was set for the CPU backend: not met) | measured |
| NPU tokens/s, busy host | 4,096 tokens: 2,018 to 2,151 (CPU 8 threads in the same job: 1,477 to 1,688); 512: 1,323 to 1,478 (CPU 1,403 to 1,597) | measured |

Nothing was run on a GPU. The NPU rows ran on one Strix Halo NPU; a second
concurrent NPU user, a long soak and GPU and NPU work at once were not run.

## What 0.2.0 changes (written / cpu-tested; every device figure: not run yet)

0.1.0 profiling (docs/PERF.md) showed that a BfpGemm tile costs the same
whether it holds 9 useful rows or 512, and that at 4,096 tokens about three
quarters of the window is host code. 0.2.0 changes both, without changing
the number format (bfp16 weights, bf16 accumulation):

- **Packed experts.** Several experts share one BfpGemm matrix: a pack of
  `k_slots x o_slots` experts, expert `m = o_slot * k_slots + k_slot`
  occupying inputs `[k_slot*640, +640)` and outputs `[o_slot*n, +n)`. The
  default geometry is 3 x 4 x 8 (K slots x gate/up output slots x down output
  slots): gate/up packs of 5,120 x 1,920, 11 per layer, down packs 6 per
  layer, one call per active pack. A token's row is zero except for its
  expert's K slot, so the product equals the unpacked one bit for bit
  (cpu-tested: 0 of 30,720 outputs differ for every member position;
  logits, log-probabilities and spans of the 23 reference cases are
  bit-identical to the 0.1.0 layout, 1x1x1, in bfp16 and fp32).
  Whether the device reproduces that is a hardware check: **not run yet**.
- **One BfpGemm instance** instead of two: arena 1,632,632,832 B, no
  instance switch inside a window, 780 MiB less staging, two hardware
  contexts instead of up to four (computed).
- **Epilogue reads.** Outputs come through `BfpGemm::Call::epilogue`, so only
  the row's own output slot is converted.
- **Host workspace.** Every per-window and per-layer buffer is a grow-only
  member; the expert tables are released after the upload
  (`ReleaseMappedPages`). Emulated host stages at 4,096 tokens (cpu-tested,
  shared host, ratios only): expert_gather 356 to 8.6 ms, weighted_sum 193 to
  14 ms, attention 842 to 570 ms.
- **Fast host kernels exist and are off.** `host_kernels = fast` (a fixed
  polynomial exp for the softmax and the SwiGLU sigmoid) gave no measurable
  host gain on this CPU, so the provider keeps the reference kernels
  (docs/QUALITY.md section 9).
- The provider still has no new manifest option and does not batch requests.

Host options of the NPU backend (`NpuBackendOptions`, set by the tools, not
by the manifest; the provider uses the defaults):

| Option (tool flag) | Default | Meaning |
| --- | --- | --- |
| `pack` (`--pack KxGxD`) | 3x4x8 | Pack geometry; `1x1x1` is the 0.1.0 layout (two instances); Q8 formats accept only `1x1x1`. |
| `epilogue` (`--no-epilogue` turns it off) | on | Read only the row's output slot; off uses the full `y` path and slices. |
| `host_kernels` (`--host-kernels reference\|fast`) | reference | `fast` replaces `std::exp` in attention and SwiGLU; moves low-order bits. |
| `small_band_max_tokens` (`--small-band-max-tokens N`) | 0 (off) | For windows of at most N tokens, cut every call into pieces of at most 128 rows so BfpGemm stays on its 128-row program. |
| `release_tables` | on | Release the mapped expert tables after the last upload. |

Measuring and running the device steps: [docs/RECIPES.md](docs/RECIPES.md);
profile, targets and results tables: [docs/PERF.md](docs/PERF.md).

| Figure | 0.1.0 (measured, busy host) | 0.2.0 |
| --- | --- | --- |
| 128 tokens | 135 to 174 ms | not run yet (target 60 ms) |
| 300 tokens | about 230 to 260 ms (interpolated) | not run yet (target 80 ms) |
| 512 tokens | 346 to 387 ms | not run yet (target 130 ms) |
| 4,096 tokens | 1.90 to 2.03 s | not run yet (target 1.0 s) |
| Resident memory, serving | 8.30 GiB | not run yet (target 3.5 GiB) |
| Pinned memory | 4.92 GiB (planned) | about 2.3 GiB (computed) |
| Frozen evaluation on the device | gate passes (above) | not run yet |

## Use

The repository is private for now, so installing by URL fails: install from
a local clone instead (`gufo extension install /path/to/privacy-filter-gufo-extension`).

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
| `--privacy-filter-threads N` | min(8, hardware threads) | Host threads for the parts that stay off the NPU. |
| `--npu` | on | Serve on the AMD XDNA NPU. This is the only served backend, so the flag changes nothing; the provider fails at start, with a message, on a machine without an NPU. |

The NPU weights are bfp16 (Gufo's BfpGemm). The Q8 formats (`q8x2`, `q8`) remain in the library for `privacy_filter_probe` and `privacy_filter_eval` (`--number-format`) but are not served: with Gufo 0.41.0 they run out of NPU buffer space after a few dozen requests (docs/STATUS.md, "NPU on the device").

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
  FP32 (log-probabilities within 1e-3, identical labels, spans and output);
  per layer, the taps within 1e-4 of the tap's largest magnitude, identical
  router choices and router weights within 1e-4; `score.bias` zero and
  `router.bias` non-zero in the checkpoint. Needs
  `GUFO_PRIVACY_FILTER_MODEL`; the opf capture it compares with is committed in `tests/fixtures/reference`
  (written by `tools/reference/capture_reference.py`;
  `GUFO_PRIVACY_FILTER_REFERENCE` selects another capture).
- `privacy_filter.npu_unit`: the NPU number formats against
  double-precision references and Gufo's encoder, and the plan arithmetic
  (arena bytes, dispatches) on the committed safetensors header. Needs
  nothing.
- `privacy_filter.npu_forward`: the NPU host path with each format emulated
  on the CPU against the CPU backend (fp32 must match bit for bit). Needs
  `GUFO_PRIVACY_FILTER_MODEL`. Opens no device.
- `privacy_filter.npu_device` (label `npu`, not selected by `-L cpu`): the
  same on an NPU against the emulation; skips without a device
  (docs/HARDWARE.md).

Model-dependent tests skip (exit 77) without their variables.
`docs/STATUS.md` records what has been run, with evidence labels.
`privacy_filter_eval` and `tools/eval/` run the frozen evaluation
(`docs/EVALUATION.md`); `tools/eval/fetch_datasets.py` rebuilds the
third-party rows, which are not in this repository.
`docs/MODEL-CONTRACT.md` describes the checkpoint contract the loader
enforces.

## Licence

Apache-2.0. See `NOTICE`, `UPSTREAM.md` and `THIRD_PARTY_NOTICES.md`.
