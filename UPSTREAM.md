# Source provenance

| Part | Origin | Revision | Licence | How it is used |
| --- | --- | --- | --- | --- |
| Public extension API | Gufo `gufo-org/gufo` | v0.41.0, `06aea4c2a05a199eb053e10a14ec6ee4b858673f` (API 0.3.76) | MIT | Only `<gufo/ext/...>` headers; `extension.json` declares `api_version`. The NPU backend uses the experimental `<gufo/ext/experimental/npu.hpp>` (BfpGemm, Q8Gemm, ProbeDevices, FindDesign, host::EncodeBfp16Blocks). |
| NPU number formats and dispatch planning | Gufo `gufo-org/gufo` `src/platform/npu/{bfp_gemm.cpp, q8_gemm.cpp, host_ops.cpp}`, `src/platform/npu/kernels/{bfpgemm, q8gemm}` | v0.41.0, `06aea4c2` | MIT | Read, not copied: `npu_formats.cpp` emulates the products these programs compute and `npu_plan.cpp` replicates their arena layout and Run planning; each rule cites its file and line. |
| NPU device handling, Q8 two-plane quantization | `gufo-org/lfm3-gufo-extension` `npu/dense.cpp`, `npu/d1.cpp`, `npu/runtime.cpp` | `cd7b8514bfced4d125a32dc990d6e0df71eaa9da` (registry-reviewed; identical to `53d92491` for these files) | MIT | Adapted: `QuantizeQ8Block` (its `Quantize32`), the two-plane upload and x repetition (`npu_formats.cpp`, `gemm_device.cpp`), opening the device and the programs (`gemm_device.cpp`). |
| NPU batching pattern | Gufo `src/models/embedding_gemma2/npu/encoder_npu.cpp` | v0.41.0, `06aea4c2` | MIT | Studied: every row of one product in one Run (`npu_backend.cpp`). No code copied. |
| Model semantics, decoding, span and output schema | OpenAI Privacy Filter (`opf`), github.com/openai/privacy-filter | `f7f00ca7fb869683eb732c010299d901457f19c3` | Apache-2.0 | Ported to C++ (see below); also the numerical reference (`tools/reference/capture_reference.py` checks the SHA-256 of every opf file it imports). |
| HF tensor layout | transformers `convert_openai_privacy_filter_weights_to_hf.py` | `7187177f` | Apache-2.0 | Read only: q/k/v split, sinks multiplied by ln 2, `score.bias` added as zeros. The loader reads the HF layout the model repo ships at its root. |
| Model files | Hugging Face `openai/privacy-filter` | `7ffa9a043d54d1be65afb281eddf0ffbe629385b` | Apache-2.0 | Not copied; pinned in `extension.json` and `models.lock.json`. `tests/fixtures/config.json` and `viterbi_calibration.json` are byte copies (SHA-256 in `models.lock.json`). |
| Safetensors lookup, tokenizer wrapper, Rust tokenizer crate and its CMake, Cargo.lock | `mecattaf/hy-memory-gufo-extension` | `8f420caeadf1fde50fc90b9438e0e11a84f7713b` | Apache-2.0 | Adapted: `model_files.*`, `tokenizer.cpp`, `tokenizer-rs/` (no chat templates; byte-level pieces for offsets; its `CMakeLists.txt` adds the `PRIVACY_FILTER_CARGO_HOME` option). Cargo.lock is hy-memory's, pruned by Cargo (no version changed). The Rust notice bundle is derived from hy-memory's by `tools/subset_rust_licenses.py`. Grouped expert routing order follows its MoE path. |
| Decision provider glue | `ConjunctionCreature/pplx-decider-gufo-extension` (the registry's `pplx_decider`) | `ec304ff66d123e4a65353a1046555012a98ecbcf` (0.1.1, the registry-listed release; `src/provider.cpp` and `src/runner.cpp` are unchanged in 0.1.2, `e03b0ad1`) | MIT, Copyright (c) 2026 Conjunction Creature (notice in `NOTICE`) | Adapted: provider registration and runner shape (`provider.cpp`, about 8 lines of registration). |
| Structural reference | privacy-filter.cpp (LocalAI) | `3b87bf8793f440a20fe8b2dcd00f6f27e3bfd69d` | MIT | Studied for the overall C++ pipeline layout only. No code is copied from it. |

## Ported opf functions

| This repository | opf @ f7f00ca7 |
| --- | --- |
| `cpu_kernels.cpp` `BuildRope`, `ApplyRope` | `opf/_model/model.py` `RotaryEmbedding` (YaRN concentration and inverse frequencies, interleaved pairs) |
| `cpu_kernels.cpp` `BandedSinkAttention` | `model.py` banded `sdpa` with per-head sinks (natural-log sinks in the HF layout) |
| `cpu_kernels.cpp` `TopKSoftmax`, `ClampedSwiglu` | `model.py` `MLPBlock.forward`, `swiglu` |
| `cpu_backend.cpp`, `npu_backend.cpp` | `model.py` `Transformer`, `TransformerBlock`, `AttentionBlock`, `MLPBlock` |
| `decoding.cpp` `ViterbiDecoder` | `opf/_core/decoding.py` `ViterbiCRFDecoder` |
| `decoding.cpp` `LabelsToSpans`, `TokenCharRanges`, `TrimWhitespace`, `DiscardOverlappingByLabel` | `opf/_core/spans.py`, `opf/_core/sequence_labeling.py` |
| `redactor.cpp` | `opf/_core/runtime.py` `predict_text`, `opf/_api.py` `redact` output |

The numerical reference also runs transformers 5.17.0's FP32 port of the HF
layout (`OpenAIPrivacyFilterForTokenClassification`) as a cross-check of the
layout conversion.
