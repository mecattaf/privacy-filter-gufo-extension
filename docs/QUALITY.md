# Quality

What was measured for privacy_filter 0.1.0 (CPU backend, the NPU backend's
number formats emulated on the CPU, and the NPU backend on the device), and
what 0.2.0 changed and how it measured on the device (section 9),
against what, and what was not. The protocol is [EVALUATION.md](EVALUATION.md); the run log
with evidence labels is [STATUS.md](STATUS.md). Retained summaries are in
[evidence/frozen-eval/](evidence/frozen-eval/); per-row outputs and
log-probabilities stayed on the evaluation machine (they contain dataset
text that may not be redistributed).

Labels: **measured** (run and observed), **reference-captured** (output of
`opf`, the official runtime), **cpu-tested** (a check that ran on the CPU
and passed or failed), **emulated (format-level), not device** (the NPU
number formats computed on the CPU), **assumed** (not checked). Sections
1 to 7 ran on the CPU only; section 8 is the NPU backend on a Strix Halo
XDNA NPU (2026-12-13). Nothing ran on a GPU.

In short: every gate passes. Against `opf` FP32 on 1,045 frozen rows
(300,425 tokens of model input plus the 500-string tokenizer corpus), the
CPU backend gives the same token ids, the same argmax label at every token,
the same Viterbi labels in every row and the same 21,910 spans, and opf's
complete output (spans, placeholders, redacted text, summary) is identical
in all 545 rows. Log-probabilities agree within
7.5e-5 on the gated sets; on 10 natural-text rows they differ more, only in
labels the model rules out (log-probabilities of -21 to -41), which section
1 traces to router near-ties. Span F1 on 300 English PII-Masking-300k rows
is 0.920 to 0.930 depending on scoring, next to the card's 0.926. CPU
throughput on a shared host is 2,280 to 2,640 tokens/s with 8 threads and
3,060 to 3,710 with 16 (**measured**, section 4). The NPU backend's three
number formats, emulated on the CPU, all pass the proposed gate (recall at
most 0.5 point below FP32, fixtures unchanged): bfp16, the default, loses
0.20 and 0.22 point of recall; q8x2 changes no span (section 6,
**emulated (format-level), not device**).

On the NPU itself (section 8, **measured**), the served bfp16 backend
passes the same gate on all four frozen sets: no fixture span changes,
recall 0.20 point lower on PII-Masking-300k and 0.29 lower on SPY, and its
spans equal the CPU emulation's in 542 of 545 rows (3 URL spans in 2 SPY rows,
one adversarial row split differently). q8x2 could not finish
the evaluation on the device (the NPU ran out of buffer space) and is not
served.

## 1. Gates

Extension built from commit `dd8f485` (CPU backend, FP32, 16 threads, 4,096-token
windows) against `opf` @ `f7f00ca7` in FP32 on the CPU.

| # | Gate | Result | Threshold | Verdict |
| --- | --- | --- | --- | --- |
| 1 | Tokenizer ids equal tiktoken `o200k_base`; byte offsets round-trip (e) | 500 strings, 15,410 tokens: 0 id mismatches, 0 round-trip failures | 100% | **pass** (cpu-tested) |
| 2 | Log-softmax max abs difference; argmax and token ids identical (a + d) | 7.5e-5 over 153,771 tokens; 0 argmax and 0 token-id differences | <= 1e-3; 0 | **pass** (cpu-tested) |
| 3 | Viterbi spans (label, start, end) exact (b + c) | 4,462 of 4,462 (100%); 0 extension-only spans; Viterbi labels identical in 500/500 rows | >= 99.9% | **pass** (cpu-tested) |
| 3 | Viterbi spans exact (a) | 16 of 16 | 100% | **pass** (cpu-tested) |
| 3 | Redacted text byte-identical (a) | 5 of 5 (complete output identical in 5 of 5) | 100% | **pass** (cpu-tested) |
| 4 | Span F1 on (b), sanity | 0.920 typed, 0.924 untyped (gold as given); 0.925 / 0.930 with adjacent gold spans merged; card 0.926 | none (design proposal: within 0.01) | reported; within 0.01 (cpu-tested) |
| 6 | Service: 8 concurrent = sequential; 131,072 characters windowed, no crash, RSS < 4 GiB | 24/24 equal; HTTP 200 in 22.1 s, 56,263 tokens in 14 windows; peak RSS 3.28 GiB | all equal; < 4 GiB | **pass** (measured) |
| 5 | Q8 experts: span-recall drop on (b), changes on (a) | emulated only, section 6: q8 -0.07 point, q8x2 0; no fixture span changes in either. On the device q8x2 stopped with NPU buffer exhaustion after 6 to 31 rows (section 8) | <= 0.5 point; 0 | **pass, emulated only**; not served |
| 3 (NPU) | Viterbi spans exact (b + c), bfp16 on the NPU device | 98.97% (section 8) | >= 99.9% | **not met**: gate 3 is the FP32 port's parity gate; bfp16 weights change near-tied spans by design, and the NPU is judged by the number-format gate in the next row (proposed in the brief, applied in section 6) |
| format (NPU) | bfp16 on the NPU device: recall drop on (b) and (c), fixture spans | -0.20 / -0.29 point; 0 fixture span changes (section 8) | <= 0.5 point; 0 | **pass** (measured) |
| 6 (NPU) | Service on the NPU: 8 concurrent = sequential; 131,072 characters; RSS | 24/24 equal; 200 in 18.9 s; peak RSS 8.30 GiB (section 8) | all equal; < 4 GiB (set for the CPU backend) | concurrency and long request **pass**; RSS **not met** (measured); reported, not relaxed |

Per set:

| Set | Rows | Tokens | Max abs log-prob diff | Rows over 1e-3 | Argmax diffs | Viterbi label rows differing | Spans (opf) | Spans matched exactly | Extension-only spans | Full results differing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| (a) fixtures | 5 | 145 | 2.7e-05 | 0 | 0 | 0 | 16 | 16 | 0 | 0 |
| (b) pii300k | 300 | 33,705 | 4.07 | 3 | 0 | 0 | 1,547 | 1,547 | 0 | 0 |
| (c) spy | 200 | 112,949 | 13.19 | 7 | 0 | 0 | 2,915 | 2,915 | 0 | 0 |
| (d) adversarial | 40 | 153,626 | 7.5e-05 | 0 | 0 | 0 | 17,432 | 17,432 | 0 | 0 |

"Full results" compares opf's whole schema-1 output (spans with text and
placeholder, redacted text, summary) after dropping this extension's extra
byte offsets.

Log-probabilities are gated only on (a) and (d). On (b) and (c), 10 of 500
rows differ by more than 1e-3 (3 PII-Masking-300k, 7 SPY), up to 13.2.
Their argmax, Viterbi labels, spans and complete output are still
identical. The large differences sit in labels the model rules out: the
reference log-probability where each row's largest difference occurs is
between -21 and -41. On the argmax label the largest difference is 0.015,
and in probability 0.008 (**cpu-tested**,
`evidence/frozen-eval/reference/rows-over-1e-3.jsonl`).

The cause is router near-ties. In each of the 10 rows, the CPU backend's
top-4 experts first differ from opf's at a token where opf's margin between
the 4th and 5th largest gate logits is at most 6e-7 (once exactly 0). The
median margin in those layers is 0.004 to 0.064. There, the two
implementations pick a different 4th expert. Both compute the gate logits
as FP32 dot products of length 640 but sum them in a different order, and
the rounding difference exceeds such a margin. The changed expert output then spreads through
banded attention (128 tokens each side per later layer). When the flip is
in the last layer, only that token changes (`val-947`, `legal-1467`).
**cpu-tested**: `tools/eval/router_margins.py --choices` (opf) against
`privacy_filter_eval --router-choices` (this backend), compared by
`tools/eval/router_flips.py` (`evidence/frozen-eval/router-flips.json`).

| Row | Tokens | Largest log-prob difference | On the argmax label | In probability | First flip (layer, token) | opf margin there | Median margin in that layer | Tokens with a different top-4, layers 0 to 7 |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| pii300k-en-val-947 | 128 | 0.125 | 4.8e-07 | 4.8e-07 | 7, 106 | 1.5e-08 | 0.0084 | 0 0 0 0 0 0 0 1 |
| pii300k-en-val-5791 | 101 | 2.64 | 0.015 | 8.1e-03 | 1, 74 | 6.0e-07 | 0.0640 | 0 1 0 0 2 0 1 1 |
| pii300k-en-val-7380 | 150 | 4.07 | 1.8e-03 | 1.7e-03 | 3, 33 | 4.2e-07 | 0.0462 | 0 0 0 1 1 3 6 7 |
| spy-legal-868 | 806 | 8.72 | 2.8e-06 | 2.8e-06 | 4, 142 | 0 (exact tie) | 0.0100 | 0 0 0 0 1 2 4 8 |
| spy-legal-1461 | 537 | 6.94 | 1.6e-04 | 1.3e-04 | 5, 273 | 3.0e-08 | 0.0052 | 0 0 0 0 0 1 1 1 |
| spy-legal-1467 | 605 | 0.822 | 5.7e-07 | 5.4e-07 | 7, 421 | 1.1e-07 | 0.0050 | 0 0 0 0 0 0 0 1 |
| spy-legal-1470 | 661 | 3.13 | 2.0e-05 | 2.0e-05 | 6, 579 | 3.4e-07 | 0.0043 | 0 0 0 0 0 0 1 1 |
| spy-legal-1858 | 673 | 2.87 | 9.8e-05 | 5.4e-05 | 3, 572 | 2.1e-07 | 0.0249 | 0 0 0 1 2 1 3 6 |
| spy-medical-1556 | 548 | 13.19 | 4.3e-04 | 2.6e-04 | 4, 500 | 7.5e-08 | 0.0085 | 0 0 0 0 1 0 2 4 |
| spy-medical-2577 | 491 | 9.93 | 3.9e-04 | 3.7e-04 | 3, 256 | 8.9e-08 | 0.0246 | 0 0 0 1 4 6 8 11 |

What this means for the NPU backend: a backend whose gate logits are not
bit-identical to opf's will flip such ties. One with a lower-precision
router (BF16 gate logits, for example) will flip them more often. On natural
text, compare it with this harness on spans and Viterbi labels (gate 3)
and on the argmax-label log-probability, not on the all-label maximum.
Keep the router in FP32, or show its flip rate with `router_flips.py`.

## 2. Span F1 on PII-Masking-300k (sanity, not a gate)

`opf eval`'s span metric (EVALUATION.md) on the 300 English validation
rows, typed and untyped, with the gold spans as the dataset gives them and
with adjacent same-label gold spans merged (the dataset labels first and
last names as separate spans; the model marks the whole name, which the
containment metric counts as a false positive against either part).

| Scoring | Precision | Recall | F1 | Predicted spans | Gold spans |
| --- | ---: | ---: | ---: | ---: | ---: |
| typed, gold as given | 0.883 | 0.959 | 0.920 | 1,547 | 1,471 |
| untyped, gold as given | 0.888 | 0.963 | 0.924 | 1,547 | 1,471 |
| typed, adjacent gold merged | 0.894 | 0.958 | 0.925 | 1,547 | 1,445 |
| untyped, adjacent gold merged | 0.899 | 0.963 | 0.930 | 1,547 | 1,445 |

Identical for the extension and `opf` FP32 (**cpu-tested**, `report.json`).

The card reports span F1 0.926 for its baseline (all labels, all six
languages of the test holdout, with rule-based label corrections that are
not published). These 300 English rows without those corrections are a
different set; the number shows the label mapping is sane, not that the
card's figure is reproduced. The extension's and opf's values are equal
because their spans are (section 1).

## 3. Service (gate 6)

Measured with the module installed by the deployed Gufo 0.41.0 SDK
(`gufo extension install`), `gufo serve decision --context 262144` on
127.0.0.1, default 8 threads, weights on the NFS-backed Library
(`tools/eval/service_check.sh`, evidence `service-report.json`):

- Eight different short requests (from set d: whitespace-only, one
  character, accented Latin, Chinese, Japanese, Korean, Arabic with
  directional marks, Devanagari) sent at once, three rounds: 24/24
  responses identical to the same requests sent one at a time, all HTTP 200.
  Gufo serializes decide calls with a mutex
  (`src/serving/decision/decision_service.cpp`); this checks the result, not
  just the lock.
- One 131,072-character request (151,159 bytes, 56,263 tokens, 14 windows):
  HTTP 200 in 22.1 s with 3,545 spans; the server stayed up.
- Peak resident memory (VmHWM) 3.28 GiB; RSS was 2.95 GiB right after
  load, most of it the memory-mapped, prefaulted BF16 expert and embedding
  tables (2.76 GB by tensor sizes). Gate: under 4 GiB. **measured**
- Load 536 ms with the page cache warm; the eight sequential requests took
  5 to 38 ms each. **measured**

Before this package the backend prefaulted only the expert tables, so
every new token id faulted its embedding row in from the NFS-backed
weights. In the first evaluation run (expert prefault only, busy NFS share)
the five fixtures (145 tokens) took 15.9 s in the pipeline while the
process used about 4.5% CPU; after the 256 MB embedding table was added to
the load-time prefault they took 0.14 s. The page-cache state differed
between the two runs, so this shows first-touch faults, not a controlled
before/after; it is the likely cause of the slow first requests the earlier
serve smoke recorded (STATUS.md). **measured** (both timings), cause
**assumed** from the 4.5% CPU and the code path.

## 4. CPU throughput (the baseline the NPU must beat)

`privacy_filter_probe --bench N --window 4096` (FP32 oracle kernels, no
fused multiply-add), weights page-cache warm, nice 10, 12 GiB cap, on
build-host (AMD Ryzen AI Max+ 395, 32 hardware threads, kernel
7.3.4), **shared with other sessions' jobs** (load average 10 to 15 during
the runs). Tokens are a repeated English paragraph; windows are
independent, so 32,768 tokens are 8 windows. **measured** (evidence
`bench-cpu.log`)

| Threads | 512 tokens | 4,096 tokens | 32,768 tokens |
| ---: | --- | --- | --- |
| 8 | 0.195 to 0.203 s (2,520 to 2,630 tokens/s) | 1.553 to 1.600 s (2,560 to 2,640 tokens/s) | 12.57 to 14.36 s (2,280 to 2,610 tokens/s) |
| 16 | 0.140 to 0.167 s (3,060 to 3,650 tokens/s) | 1.105 to 1.166 s (3,510 to 3,710 tokens/s) | 8.92 to 9.11 s (3,600 to 3,680 tokens/s) |

The frozen evaluation itself ran at 2,210 to 4,290 tokens/s with 16 threads
(per-set totals, including tokenization and Viterbi; short PII-Masking-300k
rows at the low end, 4,096-token windows of `spy-packed` at the high end). The earlier
measurement in STATUS.md (1,260 to 1,340 tokens/s with 8 threads) was taken
at a higher host load; the two are not comparable run to run. A quiet-host
number is still open.

For scale: `opf` FP32 on the same CPU ran at 17 to 27 tokens/s with 16
threads on the natural-text sets and up to 49 on the adversarial strings
(its CPU expert path gathers every token's expert weights; receipts in
`evidence/frozen-eval/reference/`). **measured**

These are the numbers an NPU backend has to beat on this machine, at the
same spans (gate 3). None of them was taken on a quiet host.

## 5. Router: rows per expert (for the NPU dispatch plan)

Recorded by `privacy_filter_eval --router-stats` from the CPU backend's
router choices (top 4 of 128 experts per token), over the natural-text sets
(fixtures, pii300k, spy) plus `spy-packed` (the 200 SPY rows joined into 26
texts of at least 4,096 tokens, so that full windows of natural text
exist): 557 windows, 259,755 tokens. Full tables per layer, per window
size and per expert: `router-summary.json`. **measured**

| Layer | Max / mean rows per expert (all windows) | Top-8 experts' share | ~94-token windows: active experts / rows per active expert / largest | ~607-token windows: active experts / largest | 4,096-token windows: fewest active experts / largest rows (mean, max) |
| ---: | ---: | ---: | --- | --- | --- |
| 0 | 3.97 | 0.177 | 84.8 / 4.53 / 30.6 (max 99) | 126.4 / 100.3 (max 202) | 128 / 608.8, 764 |
| 1 | 3.11 | 0.151 | 89.6 / 4.22 / 20.5 (max 54) | 125.8 / 70.7 (max 112) | 127 / 443.2, 518 |
| 2 | 4.11 | 0.193 | 79.0 / 4.84 / 35.6 (max 80) | 126.1 / 87.1 (max 142) | 128 / 554.3, 683 |
| 3 | 2.59 | 0.140 | 89.1 / 4.25 / 19.8 (max 47) | 127.2 / 60.7 (max 87) | 128 / 376.4, 413 |
| 4 | 4.46 | 0.191 | 87.8 / 4.29 / 21.8 (max 59) | 127.0 / 91.6 (max 143) | 128 / 570.5, 641 |
| 5 | 5.08 | 0.191 | 87.7 / 4.28 / 22.8 (max 61) | 127.6 / 92.6 (max 170) | 128 / 614.6, 711 |
| 6 | 5.38 | 0.210 | 88.4 / 4.26 / 23.7 (max 67) | 126.3 / 97.4 (max 170) | 127 / 637.1, 741 |
| 7 | 4.64 | 0.163 | 91.7 / 4.07 / 22.1 (max 53) | 127.4 / 85.3 (max 152) | 128 / 562.7, 688 |

So a full 4,096-token window activates every expert in every layer (127 or
128), with 128 rows per expert on average and the busiest expert at about
380 to 640 rows on average (at most 764); a typical short request (about 94 tokens) activates
79 to 92 experts on average with about 4 rows each. No expert is unused over the
natural sets. The adversarial set is reported separately in the summary:
its long single-token runs send nearly every token of a window to the same
experts (up to 4,093 rows of 4,096), the worst case for load balance.

## 6. NPU number formats: emulated (format-level), not device

**Nothing in this section ran on an NPU.** The NPU backend's host path
(`npu_backend.cpp`: the CPU backend's attention, router, SwiGLU and
combine, with grouped expert products) ran on the CPU with every product
computed by `gemm_emulated.cpp`, which packs weights as Gufo's host code
does and computes the products as the core kernels are written
(`docs/NPU-PLAN.md` section 4 lists what that assumes about the device).
The routing of the fp32 variant of this path equals the CPU backend's and
its output is bit for bit the CPU backend's (`privacy_filter.npu_forward`,
**cpu-tested**), so the differences below come from the number formats.

Run: `privacy_filter_eval --backend npu-emulated --number-format F` on the
four frozen sets (545 rows, 300,425 tokens; 16 threads, window 4,096),
compared with the CPU FP32 run of section 1 (`ext-cpu-fp32`, identical to
opf FP32 in every span) by `frozen_eval.py formats`. Gate (proposed in the
brief and applied here): span recall on PII-Masking-300k and on SPY at most
0.5 point below the FP32 run (typed, gold spans as given), and no span
change on the five opf fixtures. Report:
`evidence/privacy-npu/formats.json`. **emulated (format-level), not
device**

| Format (program) | Fixtures: spans changed (16 spans) | PII-Masking-300k: spans equal to FP32 / recall change / F1 | SPY: spans equal / recall change / F1 | Adversarial: spans equal, rows changed | Argmax equal to FP32 (300,425 tokens) | Gate |
| --- | --- | --- | --- | --- | --- | --- |
| FP32 (CPU backend, section 1) | 0 | - / recall 95.92% / 0.9195 | - / recall 90.13% / 0.5073 | - | - | - |
| **bfp16** (BfpGemm), default | 0 | 99.10% / -0.20 point / 0.9189 | 98.94% / -0.22 point / 0.5074 | 99.96%, 3 of 40 | 99.71% (871 differ) | pass |
| q8x2 (Q8Gemm, two planes) | 0 | 100% / 0 / 0.9195 | 100% / 0 / 0.5073 | 100%, 0 of 40 | 99.998% (7 differ) | pass |
| q8 (Q8Gemm, one plane) | 0 | 99.23% / -0.07 point / 0.9192 | 99.15% / 0 / 0.5080 | 99.99%, 1 of 40 | 99.95% (136 differ) | pass |

"Spans equal": spans identical in label, start and end to the FP32 run's,
over the FP32 spans plus the format's extra spans. Recall and F1 are
against the datasets' gold spans, scored as in section 2; -0.20 point on
PII-Masking-300k is 3 of 1,471 gold spans, -0.22 on SPY 3 of 1,358. Rows
whose spans changed: bfp16 7 of 300 and 19 of 200, q8 7 and 17, q8x2 none.
Every changed row also changes the redacted text. Typed precision moves by
at most +0.07 point in any format. The largest log-probability differences
(0.008 to 21 per set and format: 0.008 for q8x2 on the fixtures, 4.6 or more
in every other set and format, q8x2 included, whose argmax differs on 7 SPY
tokens only and which changes no Viterbi label or span) were not traced per
token here; as in section 1 they are expected in labels the model rules
out.

**Default format: bfp16.** All three formats pass the gate. q8x2 is the
most exact (no span differs from FP32 in any row) and q8 is close, but both
run on Q8Gemm, which suits the expert calls worse: 2,500 to 42,000 jobs per
window against BfpGemm's 1,000 to 1,100, an assumed 0.31 s (q8x2) against
0.15 s of products per average 291-token request and 3.4 s against 0.2 s
per 4,096-token window, and an instruction-stream cache that grows without
bound with data-dependent expert calls (`docs/NPU-PLAN.md` section 5).
bfp16 is the only format whose plan could beat the CPU baseline, and then
only on windows of about 512 tokens or more: with Gufo's figures (assumed)
its products alone run at about 1,900 tokens/s on the average request, below
the CPU backend's 2,280 to 2,640 tokens/s for the whole forward on 8 threads
(`docs/NPU-PLAN.md` section 5). Its cost is the
largest format error of the three (0.2 point of recall on both public sets,
3 adversarial rows) and the two BfpGemm instances its arena needs. q8x2
was kept selectable as the exact alternative until the device runs of
section 8, where it exhausted the NPU's buffer space; bfp16 is now the only
served format.

`privacy_filter.npu_forward` (23 reference cases, **cpu-tested**, gates: fp32
bit-identical, argmax agreement at least 99% per format, fixture spans kept
by bfp16): fp32 max |dlogp| 0 with routing identical; q8 12.3, 7 of 7,529
argmax differ, spans equal in 21 of 23 cases; q8x2 4.77, 0 differ, 23 of
23; bfp16 6.28, 2 differ, 21 of 23; the five fixtures keep their spans in
every format. Router top-4 choices differ from the CPU backend's in 1,444
(q8), 9 (q8x2) and 1,888 (bfp16) of 30,336 token-layer choices: the format
error moves near-tied experts.

## 7. What was not verified

(Written for 0.1.0; 0.2.0's list is section 9.)

- No GPU run of any kind. The NPU backend ran on one device (section 8);
  not run there: a second process using the NPU at the same time, the
  32,768-token bench, a long soak of the server, GPU and NPU work at once,
  and a quiet host.
- Throughput on a quiet host; first-request latency with a cold page cache
  after this package's prefault change (the cold-cache load itself reads
  2.8 GB from the Library).
- CredData (the card's secret benchmark): licence and pin not checked; the
  card's secret span F1 of 0.617 is not re-measured here.
- Non-English accuracy: only single adversarial strings.
- Gate 5 of the design (Q8 experts): emulated only (section 6); on the
  device q8x2 ran out of NPU buffer space before finishing (section 8).
- NPU tokens/s: measured on a busy host only (section 8); the per-dispatch
  timings in `docs/NPU-PLAN.md` remain assumed from Gufo's notes.
- Router flips were located only in the 10 rows whose log-probabilities
  differ by more than 1e-3; rows below that threshold were not searched.

## 8. NPU backend on the device (measured)

The NPU backend in bfp16 (build `66ecda0`) on a Strix Halo XDNA NPU (Linux
7.4.0-rc6, `amdxdna`, firmware 1.1.2.65, Gufo 0.41.0's XRT), on a host
shared with other jobs. Runs and logs: STATUS.md "NPU on the device";
evidence `evidence/npu-device/`. The frozen evaluation is the one of
section 6 (`privacy_filter_eval --backend npu --number-format bfp16`, 8
host threads, window 4,096), compared by `frozen_eval.py formats` with the
CPU FP32 run (`ext-cpu-fp32`, identical to opf FP32) and with the emulated
bfp16 run of section 6. Report:
`evidence/npu-device/priv-npu-rest-20261213T003844Z/eval-bfp16/formats-npu.json`.
**measured**

| Run | Fixtures: spans changed (16 spans) | PII-Masking-300k: spans equal to FP32 / recall change / changed rows | SPY: spans equal / recall change / changed rows | Adversarial: spans equal, rows changed / argmax equal to FP32 | Gate |
| --- | --- | --- | --- | --- | --- |
| **NPU, bfp16 (device)** | 0 | 1,539 of 1,547 / -0.20 point / 7 | 2,897 of 2,915 / -0.29 point / 20 | 17,429 of 17,432, 3 / 99.48% | **pass** |
| bfp16 emulated on the CPU (section 6) | 0 | 1,539 of 1,547 / -0.20 point / 7 | 2,899 of 2,915 / -0.22 point / 19 | 17,429 of 17,432, 3 / 99.54% | pass |

Gate (section 6): span recall on PII-Masking-300k and on SPY at most 0.5
point below the FP32 run (typed, gold spans as given) and no span change on
the five opf fixtures. Spans equal to FP32 on (b)+(c): 98.97% on the device,
99.00% emulated. Gate 3's 99.9% exact spans is the FP32 port's parity
gate and is not met by bfp16 on the device or in the emulation; the number
format is judged by the gate above, as in section 6.

Device against emulation, row by row
(`eval-bfp16/device_vs_emulated.out`): spans and Viterbi labels identical
in all 5 fixtures and all 300 PII-Masking-300k rows; on SPY they differ in
2 of 200 rows, where the emulation finds 3 `private_url` spans the device
does not (one of them a gold span: recall -0.29 against -0.22 point); on
the adversarial set in 1 of 40 rows (`adv-over-4096-mixed`: two
account-number spans split at different places, same characters covered).
Argmax differences from FP32: 32 and 32 (PII-Masking-300k), 134 and 133
(SPY), 805 and 706 (adversarial), device and emulation. The device test
(`privacy_filter.npu_device`, 23 reference cases) found layer 0 after the
experts equal to the emulation (max abs 0) and the logits within 9.5e-6,
so the device arithmetic matches the emulation's model to float rounding
(NPU-PLAN.md section 4); the remaining differences flip near-tied
decisions further along, as the emulation's own differences from FP32 do.

Throughput on the device (`privacy_filter_probe --bench`, page cache warm,
busy host; the CPU baseline in the same job). **measured**

| Tokens | NPU bfp16 | CPU FP32, 8 threads (same job) |
| ---: | --- | --- |
| 128 | 738 to 948 tokens/s | - |
| 512 | 1,323 to 1,478 tokens/s | 1,403 to 1,597 tokens/s |
| 4,096 | 2,018 to 2,151 tokens/s | 1,477 to 1,688 tokens/s |

The frozen evaluation ran at 469 (fixtures, 145 tokens), 515
(PII-Masking-300k, short rows), 1,446 (SPY) and 1,860 (adversarial) tokens
per second in the pipeline. As planned (NPU-PLAN.md section 5), the NPU
gains only on long windows: it is about 1.3 times the 8-thread CPU at 4,096
tokens and level with it at 512. Its host part (attention, router, SwiGLU)
still uses 8 CPU threads, so the NPU does not free the CPU. The CPU numbers
here are below section 4's (2,520 to 2,640 tokens/s at 512 and 4,096) because
the host was busier.

Service on the NPU (gate 6, `tools/eval/service_check.sh` against the
installed module of `90274e6`, no provider option): eight different short
requests sent at once, three rounds, 24/24 answers identical to the same
requests sent one at a time, all HTTP 200; one 131,072-character request
answered 200 in 18.9 s with 3,551 spans (the CPU backend found 3,545: bfp16
differences), server alive. Load 2.0 s; typed and redacted smoke requests
83 and 31 ms. Peak resident memory 8.30 GiB (VmHWM) against gate 6's 4
GiB, which was set for the CPU backend: the NPU backend adds the two
BfpGemm arenas (planned 5.29 GB pinned) to the 2.8 GB of mapped weights.
Gate 6's resident-memory limit is **not met** on the NPU; it is reported
here, not relaxed. Evidence: `evidence/npu-device/priv-npu-dt-20261213T012203Z/service/`.
**measured**

q8x2 on the device: the probe and the five fixtures ran, then every larger
set failed with `DRM_IOCTL_AMDXDNA_CREATE_BO` ENOSPC after 6 to 31 rows:
Gufo 0.41.0's Q8Gemm keeps one NPU instruction buffer per distinct call
list without eviction, and grouped expert calls differ in almost every
window. It ran at 281 to 777 tokens/s. The provider therefore serves bfp16
only; the Q8 formats remain in the tools for evaluation.

## 9. 0.2.0: what changed and how it measured on the device

0.2.0 changes the expert layout (packs, one BfpGemm instance), the host
buffers and the memory release, not the number format: weights stay bfp16
with bf16 accumulation, and the CPU FP32 backend stays the parity reference.
The 0.2.0 column was measured on the device on 2026-12-13 (Strix Halo NPU,
Linux 7.4.0-rc6, `amdxdna`, firmware 1.1.2.65, Gufo 0.41.0) with the release
configuration (pack 3x4x8, 8 threads, epilogue, reference host kernels), each
row with its kit job (`evidence/npu-perf/`). The gate ran twice, on build
f8b2938 (`pfperf-gate-20261213T082159Z`) and on the release build 1ea3566
(`pfperf-gate-20261213T084441Z`), with identical results.

| Check | 0.1.0 (section 8, measured) | 0.2.0 (measured) |
| --- | --- | --- |
| Number-format gate on the device (no fixture span change, recall at most 0.5 point below FP32 on PII-Masking-300k and SPY) | passes: -0.20 and -0.29 point, fixtures unchanged | **passes: -0.20 and -0.29 point, fixtures unchanged**, 98.97% of spans equal to FP32 |
| Device spans against the emulation `npu-eval/emu-bfp16`, row by row | equal in 542 of 545 rows | equal in 542 of 545 rows (the same three rows: `spy-legal-2603`, `spy-legal-3314`, `adv-over-4096-mixed`) |
| Device spans of 0.2.0 against the 0.1.0 device run, row by row | - | **equal in 545 of 545 rows; Viterbi labels equal in every row. No row moved.** |
| Device test `privacy_filter.npu_device`: device against emulation | layer 0 equal, logits within 9.5e-6, argmax 2 of 7,529, fixtures 5/5 | the same figures with pack 3x4x8 |
| Packed product against the member product | - | cpu-tested: 0 of 30,720 outputs differ; **device: pack 3x4x8 against 1x1x1, layer 0 and logits bit-equal in 21 of 21 cases** |
| Epilogue reads against the plain `y` path, on the device | - | layer 0 and logits bit-equal in 21 of 21 cases |
| Logits checksum at 300 tokens on the device, five geometries | `796e28107406b13c` (0.1.0 path) | `796e28107406b13c` for 1x1x1, 3x1x1, 3x2x4, 3x4x8 and 6x4x8 |
| Emulated logits, log-probabilities and spans of the 23 reference cases, pack 3x4x8 against 1x1x1, 6x4x8, 3x2x4 | - | cpu-tested: bit-identical, bfp16 and fp32 (the emulation computes each row against its own member, so the baseline `npu-eval/emu-bfp16` stays valid) |
| Emulated bfp16 300-token checksum | `45c8eff4f67cdf76` | cpu-tested: `45c8eff4f67cdf76` (unchanged) |
| Service (gate 6: 8 concurrent requests, 131,072-character request, peak resident at most 4 GiB) | 24/24 equal to sequential; 200 in 18.9 s; peak resident 8.30 GiB: **fails** | 24/24 equal to sequential; 200 in 12.7 s; peak resident 3.48 GiB: **passes** (`pfperf-serve-20261213T085032Z`) |
| Window time, 128 / 300 / 512 / 4,096 tokens, same job as the 0.1.0 path | 93.5 / 203.5 / 240.5 / 1,447.5 ms | 97.5 / 118.5 / 158.0 / 917.5 ms (`pfperf-ab-20261213T081222Z`, PERF.md section 4.1) |
| Tokens per second, 4,096 tokens | 2,018 to 2,151 (busy host); 2,830 in the A/B job | 4,464 |

Nothing moved, so there is no list of moved rows. The three rows where the
device differs from its CPU emulation are the same as in 0.1.0 (two SPY rows
lose 3 URL spans; one adversarial row of more than 4,096 tokens differs in 3
spans each way); section 8 explains them.

### Fast host kernels: decision (cpu-tested, 2026-12-13)

`host_kernels = fast` replaces `std::exp` in the attention softmax and the
SwiGLU sigmoid with a fixed-polynomial vector `exp` (`ExpFast`, max relative
error 8.1e-8 over 2^24 values; fast attention within 2.4e-7, fast SwiGLU
within 2.2e-7 relative). It moves low-order bits, so it is on by default only
if both parts of this rule hold: (1) the emulated bfp16 frozen evaluation with
fast kernels passes the number-format gate (recall drop at most 0.5 point on
PII-Masking-300k and SPY, no span change on the 5 fixtures) and (2) the
emulated 4,096-token host stages are at least 15% faster. Three rounds
of interleaved runs, emulated Gemm on the CPU, 8 threads, 5 repeats per run,
median of the 12 steady runs (a shared host, load average 8 to 16; the Gemm
stages are emulation time and not counted):

| Window | Host stages, reference | Host stages, fast | Faster with fast | Attention, ref / fast | SwiGLU, ref / fast |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 tokens | 689.1 ms | 711.4 ms | **-3.2%** (slower) | 551.1 / 553.2 ms | 58.8 / 76.0 ms |
| 300 tokens | 58.1 ms | 51.7 ms | 11.0% | 44.5 / 38.0 ms | 5.8 / 6.2 ms |

Part (2) fails at 4,096 tokens (needs 15%, measures -3.2%), so the rule
cannot hold and **the default stays `reference`; fast kernels are off in
0.2.0** and the baseline `npu-eval/emu-bfp16` stays valid. The emulated
frozen evaluation with fast kernels was therefore not run (its outcome could
not change the decision), no `emu-bfp16-fast` baseline was stored and no rows
are listed as moved. What was measured of the fast kernels (STATUS.md,
"0.2.0"): against the reference kernels on the 23 reference cases, max
absolute logit difference 2.45, argmax equal on 7,529 of 7,529 tokens, 22 of
23 cases keep their spans, the 5 fixtures keep theirs. A likely reason for the
missing gain (not verified): the compiler already vectorises `std::exp` in
the reference kernels through glibc's vector math library, and the fast SwiGLU
makes three passes over the row. The sweep step may pick `fast` only with
`PFPERF_FAST_OK=yes` (RECIPES.md); that would need the emulated evaluation
of this rule first. Raw runs: `evidence/perf-integrate/`.

### What was not verified in 0.2.0

- GPU work of any kind, and GPU and NPU work at once (prepared, not run: the
  owner decides; ROCm/TheRock issue 8709).
- A long soak (the longest served run was 60 s at concurrency 4).
- The emulated frozen evaluation with fast kernels (not needed: the rule fails
  on speed).
- Window sizes above 4,096 tokens other than the adversarial set's long rows
  (no 32,768-token bench).
