# OpenAI Privacy Filter benchmarks (privacy_filter 0.2.3)

AMD Strix Halo (Radeon 8060S, gfx1151, XDNA NPU, 125 GiB unified memory), balanced power
profile, Gufo 0.46.0 (`bfb658d4`) built with Nix with the `privacy_filter 0.2.3` extension at
`ed90f74c0f75506aff6c57674cc2081cbcf5c1ad` as a module. Model: `openai/privacy-filter` at revision `7ffa9a04` (original BF16 safetensors), served on the XDNA NPU (bfp16 projections and expert products; attention, router and SwiGLU on 8 host threads).
Measured on 31 December 2026. The configuration is
[artifacts/bench.json](artifacts/bench.json) and the results are
[benchmarks.json](benchmarks.json).

This model does not take the generic questions of Gufo's decision benchmark
(`state` and `noul`, `choice` and `score` questions): the provider refuses them
with HTTP 400. The requests were therefore sent in the model's own shape, `{"text": ...}`, which returns the detected spans and the redacted text,
with the text of the standard decision requests (a different ticket number
in each), by a small client script, one request at a time: one warm-up and the median
of ten timed requests per row, then filed with `model-bench record` in the suite `ops`, not `requests`, which is the suite of Gufo's canonical cells (see Declined requests). One request
is one decision. The standard 16-question, picture and recording points are
marked unsupported with their reasons. The tables ran one at a time while no other
benchmark job and no model download was running on the host.

<!-- bench:ops -->
| Workload | Words per input | Questions per request | Median request (ms) | Decisions (decisions/s) |
| --- | ---: | ---: | ---: | ---: |
| text | 32 | 1 | 47.76 | 20.9 |
| text | 512 | 1 | 166.66 | 6.0 |
| text | 4,096 | 1 | 1,054.45 | 0.9 |
| text | 512 | 16 | N/A | N/A |
| image | 32 | 1 | N/A | N/A |
| audio | 32 | 1 | N/A | N/A |
<!-- /bench -->

Cold loading: launch to the first successful readiness probe, with the page
cache dropped (`sync; echo 3 > /proc/sys/vm/drop_caches`) before each of three
launches (median). Gufo reports `load_completed` before it listens, so the
weights are loaded when readiness is reached.

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| BF16 weights, bfp16 on the NPU | 3.28 |
<!-- /bench -->

The model runs on the NPU, so Gufo's HIP device-memory counter would read zero. The memory table is the peak resident set (`VmHWM`) of the server process instead, after three rounds of the 4,096-word request.

<!-- bench:memory -->
| Workload | Peak memory (GiB) |
| --- | ---: |
| text | 2.83 |
| image | N/A |
| audio | N/A |
<!-- /bench -->

## Not measured

Input throughput (the server reports no token count for this model), accuracy (see [QUALITY.md](QUALITY.md)), concurrent requests, a reference engine, and a second NPU user at the same time.

## Declined requests

Gufo's canonical decision requests (a ticket text with `noul`, `choice` and `score` questions, a picture, a recording) and its six standard examples are declined: the server refuses each of these 12 requests with HTTP 400 (`unknown request field state`). The driver of gufo-org/gufo 7c21be70 sent the text points and the text examples once and found the refusal; the picture and recording requests were sent once as well, with the same result. They are not timed. Each point and each example carries its reason, and `samples/samples.json` was written by the driver, with no answers.

<!-- bench:requests -->
| Workload | Words per input | Questions per request | Median request (ms) | Decisions (decisions/s) | Input throughput (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| text | 32 | 1 | N/A | N/A | N/A |
| text | 512 | 1 | N/A | N/A | N/A |
| text | 4,096 | 1 | N/A | N/A | N/A |
| text | 512 | 16 | N/A | N/A | N/A |
| image | 32 | 1 | N/A | N/A | N/A |
| audio | 32 | 1 | N/A | N/A | N/A |
<!-- /bench -->
