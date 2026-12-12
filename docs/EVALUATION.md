# Frozen evaluation

How privacy_filter is compared with OpenAI's reference runtime (`opf`), on
which inputs, with which gates, and how to re-run it for another backend or
number format. The numbers of the current run are in
[QUALITY.md](QUALITY.md); what was run when is in [STATUS.md](STATUS.md).

This is a parity test of the port against the official runtime, not a new
measurement of the model's accuracy. The one accuracy number here (span F1
on PII-Masking-300k) is a sanity check of the label mapping, not a gate.

## Reference

- Runtime: [openai/privacy-filter](https://github.com/openai/privacy-filter)
  (`opf`) at `f7f00ca7fb869683eb732c010299d901457f19c3`, imported from a
  checkout whose files are SHA-256-checked before import
  (`tools/eval/frozen_eval.py`, `OPF_FILES`).
- Numbers: FP32. `opf` widens the BF16 checkpoint to FP32 when the
  checkpoint's `config.json` says `param_dtype: fp32`; the reference uses a
  copy of `original/config.json` with that one change and symlinks to the
  original `model.safetensors` and `viterbi_calibration.json`. All
  arithmetic is FP32 on the CPU. (`opf`'s default is BF16; the earlier
  capture in `tests/fixtures/reference` showed BF16 and FP32 `opf` disagree
  on 2 of 23 cases, so FP32 is the oracle.)
- Windows: `opf`'s CPU default, 4,096 tokens, non-overlapping, each from
  position 0. The extension uses the same windows.
- Environment: CPU-only Python 3.13.16, torch 2.14.1, tiktoken 0.12.0 with
  a hash-checked `o200k_base` file; 16 threads; one job at a time under a
  12 GiB memory cap.
- Memoization: the harness caches the model output of identical windows
  (same ids, same length). Each window starts at position 0, so equal ids
  give equal logits; only the >128k-token adversarial input repeats windows.
  The first cache hit of a run is recomputed and compared; the receipt
  records the difference. In the CPU FP32 run it was 0.0 (31 hits, 2
  misses on the 134,400-token input; receipt
  `evidence/frozen-eval/reference/adversarial.00037.receipt.json`).

## Frozen sets

`tests/quality/manifest.json` freezes every set: source, revision, licence,
selection rule, per-row SHA-256 of the UTF-8 text, a set hash over the
canonical rows (id, text, gold spans) and token counts.

| Set | Rows | Tokens | Source | In git |
| --- | ---: | ---: | --- | --- |
| (a) fixtures | 5 | 145 | `opf` `examples/data/sample_eval_five_examples.jsonl` (Apache-2.0, synthetic) | no (read from the pinned `opf` checkout) |
| (b) pii300k | 300 | 33,705 | ai4privacy/pii-masking-300k @ `c8c77895`, English validation file, 300 rows sampled with seed 20261210 | **no** (licence) |
| (c) spy | 200 | 112,949 | mks-logic/SPY @ `093be5a0`, 100 legal and 100 medical rows, seeded samples | no (fetch script) |
| (d) adversarial | 40 | 153,626 | `tests/quality/adversarial.jsonl`, hand-written | yes |
| (e) tokenizer | 500 | 15,410 | strings of `tests/fixtures/tokenizer-golden.json` | yes |

Licences and handling:

- **PII-Masking-300k** is under the AI4Privacy Dataset and Derivative
  Products License (`LICENSE.md` at the pinned revision): academic research
  and non-commercial use with acknowledgement; redistribution, sharing and
  derivative works need a written licence. This evaluation uses it locally
  for a non-commercial parity check. No row is in this repository; only
  hashes and `tools/eval/fetch_datasets.py`, which downloads the pinned file
  and rebuilds the rows. Only aggregate numbers are reported. Acknowledgement:
  PII-Masking-300k by Ai4Privacy. If that use does not fit your situation,
  skip set (b).
- **SPY** is CC BY 4.0: M. Savkin, T. Ionov and V. Konovalov, "SPY:
  Enhancing Privacy with Synthetic PII Detection Dataset", NAACL 2025 SRW,
  <https://aclanthology.org/2025.naacl-srw.23/>. SPY ships placeholders
  (`<NAME>`, `<EMAIL>`, ...) and fills them with Faker in its loading
  script; `fetch_datasets.py` fills them with deterministic stand-in values
  instead (no Faker dependency). The rows are adapted that way and sampled.
- Gold spans: (b) uses the model card's section 7.2.1 label map (the file
  spells date of birth `BOD`; mapped to `private_date`), drops unmapped
  labels (331 spans) and the 2 annotations whose offsets do not spell their
  value; (c) uses the card's Table 3 map. The card's own baseline also
  applied rule-based label corrections that are not published, so (b) here
  is not the card's evaluation set.
- (d) covers: empty and whitespace-only input; two-, three- and four-byte
  UTF-8 (accents, CJK, Hangul, Devanagari, Arabic with directional marks,
  emoji and ZWJ sequences, combining marks, zero-width and no-break spaces,
  U+2028/U+2029/NEL); CRLF, tabs, JSON, HTML, markdown; o200k special-token
  strings; placeholder-like and real-looking secrets (API keys, JWT, PEM,
  credentials in URLs, connection strings); long single-token runs (6,000
  `=`, 4,000 digits, a 6,000-letter word, 2,000 emoji, 6,000 spaces, 3,000
  repeats of one word); a name straddling the 4,096-token window boundary
  (tokens 4,095 and 4,096); about 6,600 tokens of varied PII prose (two
  windows); and 134,400 tokens (33 windows; the 64-token unit divides the
  window, so the 32 full windows are identical: 2 distinct windows).

## Gates

| # | Gate | Sets | Threshold |
| --- | --- | --- | --- |
| 1 | Tokenizer: token ids equal tiktoken `o200k_base` (all special tokens allowed); byte offsets round-trip: contiguous from 0, cover the text, and each token's slice equals the token's bytes | e | 100% |
| 2 | Per-token log-softmax max abs difference against `opf` FP32; argmax identical; token ids identical | a + d | <= 1e-3; 0 differences |
| 3 | Viterbi spans (label, start, end) exact match | b + c | >= 99.9% |
| 3 | Viterbi spans exact match | a | 100% |
| 3 | Redacted text byte-identical | a | 100% |
| 4 | Span F1 on (b), next to the card's 0.926 (sanity, not a gate) | b | none |
| 6 | Service: 8 concurrent requests answered exactly as sequentially; a 131,072-character request windowed with no crash and the server's peak RSS under 4 GiB | fixtures and adversarial texts | all equal; < 4 GiB |

Span exact match counts every reference span found with the same label,
start and end, over the union of reference spans and spans only the
extension produced. Gate 5 of the design (Q8 experts: span-recall drop at
most 0.5 point on (b), no change on (a)) is emulated only: the q8 and q8x2
formats were run in a CPU emulation against the FP32 run (`QUALITY.md`
section 6); no Q8 product has run on a device.

Span F1 follows `opf eval`'s span metric (`opf/_eval/metrics.py`): gold
character spans are projected onto tokens with `opf`'s own
`labels_from_entities`, both sides go through `labels_to_spans`, character
offsets and whitespace trimming, a predicted span counts for precision when
it lies inside a gold span and a gold span counts for recall when it lies
inside a predicted span (same label when typed). It is reported typed and
untyped, with the gold spans as given and with adjacent same-label gold
spans merged (the dataset labels first and last names separately; the
model marks the whole name).

## Running it

All runs are CPU-only on build-host under `the sandbox wrapper` with
`HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES`
empty, a 12 GiB memory cap and the shared `ref.lock`. `D` is a data
directory outside the checkout.

```sh
# 1. Rows of (b) and (c), checked against the manifest (standard library only).
python3 -I tools/eval/fetch_datasets.py --out $D
# 2. Case files for all five sets, checked against the manifest.
python3 -I tools/eval/frozen_eval.py expand --data $D \
  --tiktoken-cache $D/tiktoken --opf-source $D/opf-src
# 3. Reference (opf FP32), in short runs: --start/--count select rows.
python3 -I tools/eval/frozen_eval.py reference --data $D --tiktoken-cache $D/tiktoken \
  --opf-source $D/opf-src --checkpoint $D/ckpt-fp32 --set spy --start 0 --count 25 \
  --threads 16 --out $D/ref-opf-fp32
# 4. Extension, one backend and number format (privacy_filter_eval target).
python3 -I tools/eval/frozen_eval.py extension --data $D --binary $BUILD/privacy_filter_eval \
  --model $MODEL --set spy --backend cpu --number-format fp32 --out $D/ext-cpu-fp32
# 5. Gates.
python3 -I tools/eval/frozen_eval.py compare --data $D --tiktoken-cache $D/tiktoken \
  --opf-source $D/opf-src --checkpoint $D/ckpt-fp32 \
  --ref $D/ref-opf-fp32 --ext $D/ext-cpu-fp32 --out $D/report-cpu-fp32.json
# 6. Service gate, with the module installed into $STORE.
GUFO_EXTENSIONS_DIR=$STORE tools/eval/service_check.sh gufo $MODEL \
  $D/cases/adversarial.jsonl $D/service
# 7. Router rows per expert (the extension run writes *.router.json).
python3 -I tools/eval/router_summary.py $D/ext-cpu-fp32 --out router-summary.json
# 8. Diagnostic for rows whose log-probabilities differ by more than 1e-3:
#    where the backend's top-4 experts first differ from opf's, and opf's
#    router margin there (CASES holds those rows; single-window rows only).
$BUILD/privacy_filter_eval --model $MODEL --cases $CASES --out $D/flips/ext.jsonl \
  --router-choices $D/flips/ext-choices.jsonl
python3 -I tools/eval/router_margins.py --choices $D spy ID... > $D/flips/opf-choices.jsonl
python3 -I tools/eval/router_flips.py $D/flips/opf-choices.jsonl $D/flips/ext-choices.jsonl \
  --out router-flips.json
```

`frozen_eval.py expand` also writes `spy-packed.jsonl`: the SPY rows joined
in order into texts of at least 4,096 tokens. It feeds only the router
statistics (no frozen row reaches a full window); it has no gate and no
reference run.

The opf reference ran at 17 to 27 tokens/s on the natural-text sets on
this CPU (measured, 16 threads, shared host; its CPU MoE path gathers each
token's expert weights). The full reference took 7,339 s of compute in 15
locked runs of at most 15 minutes each. The extension side takes about two
minutes, and `compare` a few seconds.

## Re-running for another backend or number format

`privacy_filter_eval --backend NAME --number-format NAME` selects the
backend in one place (`MakeBackend` in `tools/eval_runner.cpp`): `cpu`
(`fp32`), `npu-emulated` (`fp32`, `bfp16`, `q8x2`, `q8`: the NPU backend's
host path with the products computed on the CPU in that format) and `npu`
(`bfp16`, `q8x2`, `q8`; needs an XDNA device and refuses to start without
one). Every backend writes the same files, so
`frozen_eval.py compare --ref $D/ref-opf-fp32 --ext $D/ext-<backend>-<format>`
applies the same gates with no new reference run. The runner also writes
`<set>.00000.router.json`: rows per expert per layer, active experts and the
largest expert row count per window, from the backend's router choices
(`ForwardTaps::router_only`), for dispatch planning; `--plan-stats` adds
`<set>.00000.plan.json`, the BfpGemm and Q8Gemm Runs, dispatches, jobs and
padded rows those choices would cost per window (`docs/NPU-PLAN.md`).

The NPU number formats are judged against the CPU FP32 run rather than
opf (`docs/QUALITY.md` section 6):

```sh
for f in bfp16 q8x2 q8; do for s in fixtures pii300k spy adversarial; do
  python3 -I tools/eval/frozen_eval.py extension --data $D --binary $BUILD/privacy_filter_eval \
    --model $MODEL --set $s --backend npu-emulated --number-format $f --out $D/npu-eval/emu-$f
done; done
python3 -I tools/eval/frozen_eval.py formats --data $D --tiktoken-cache $D/tiktoken \
  --opf-source $D/opf-src --checkpoint $D/ckpt-fp32 --base $D/ext-cpu-fp32 \
  --run bfp16=$D/npu-eval/emu-bfp16 --run q8x2=$D/npu-eval/emu-q8x2 --run q8=$D/npu-eval/emu-q8 \
  --out $D/npu-eval/formats.json
```

`formats` reports per format and set: log-probability and argmax
differences, Viterbi label mismatches, spans exactly equal to the base run
(over the base's spans plus the format's extra ones), rows whose spans or
redacted text changed, and on PII-Masking-300k and SPY the span F1, recall
and precision with their change in points. Gate: recall (typed, gold spans
as given) at most 0.5 point below the base on both public sets and no span
change on the five fixtures. The emulated runs took 2 to 4 minutes per
format with 16 threads.

## Not covered

- CredData (the card's secret benchmark) is not here: its licence and pin
  were not checked.
- Languages other than English are only in (d) and only as single strings.
- Accuracy is measured against the dataset labels only for (b), as a sanity
  check; nothing here re-measures the card's numbers.
