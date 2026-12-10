# Status

Evidence labels: **written** (code exists, not compiled), **compiled**,
**cpu-tested** (run on CPU, result observed), **reference-captured** (output
of the official runtime recorded), **measured**, **assumed**. Nothing here has
run on a GPU or NPU.

Environment: compute-host, Gufo v0.41.0 (`06aea4c2`, API 0.3.76),
in-tree `checked` configuration, GCC 16.2.0, CMake 4.4.4. Reference env:
CPU-only Python 3.13, torch 2.14.1, transformers 5.17.0, tiktoken 0.12.0,
opf @ `f7f00ca7`.

| Item | State | Evidence |
| --- | --- | --- |
| priv-p0 pins (model `7ffa9a04`, opf `f7f00ca7`, licences, tensor list) | done | written: `extension.json`, `models.lock.json`, `UPSTREAM.md`, `docs/MODEL-CONTRACT.md` |
| priv-p1 opf reference env | done | measured: opf imported from a hash-checked checkout in the shared CPU venv; FP32 via a `param_dtype: fp32` copy of `original/config.json` |
| priv-p2 reference capture | in progress | reference-captured: tokenizer and decoding goldens (`tests/fixtures/`) |
| priv-p3 skeleton | done | compiled |
| priv-p4 tokenizer bridge | compiled | reference-captured: tiktoken o200k_base vs `tokenizer.json`, 0 id mismatches on 500 strings |
| priv-p5 loader | compiled | |
| priv-p6 CPU forward | compiled | |
| priv-p7 spans and Viterbi | cpu-tested | `privacy_filter.unit`: 10 Viterbi and 60 labels_to_spans goldens from opf equal |
| priv-p8 provider glue | compiled | |
| priv-p9 ctest | partial | `privacy_filter.unit` passed |
| priv-p10 build + serve smoke | compiled (in-tree) | |
