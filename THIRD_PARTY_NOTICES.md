# Third-party notices

This extension is licensed under Apache-2.0 (`LICENSE`). It contains no model
weights. The model, `openai/privacy-filter` at revision
`7ffa9a043d54d1be65afb281eddf0ffbe629385b`, is published by OpenAI under
Apache-2.0 (model card front matter `license: apache-2.0`); Gufo downloads it
at that revision.

Code ported from OpenAI Privacy Filter (opf, Apache-2.0) and adapted from
`mecattaf/hy-memory-gufo-extension` (Apache-2.0, `8f420cae`) is listed in
`NOTICE` and `UPSTREAM.md`. The provider registration follows
`ConjunctionCreature/pplx-decider-gufo-extension` (MIT, `ec304ff6`). The NPU
backend adapts code from `gufo-org/lfm3-gufo-extension` (MIT, `cd7b8514`)
and follows Gufo's NPU host code (MIT, v0.41.0). Both MIT notices (gufo
contributors; Conjunction Creature) are reproduced in `NOTICE`.
`tests/fixtures/model-header.json` is the model's safetensors header (no
weights; Apache-2.0 like the model).
`tests/fixtures/reference-cases.jsonl` includes opf's five synthetic example
texts (Apache-2.0).

## Rust tokenizer bridge

`src/privacy_filter/tokenizer-rs` links Hugging Face tokenizers 0.23.1
(Apache-2.0) with no default features and the Oniguruma regex backend.
`Cargo.lock` pins 88 crates.io packages by version and archive checksum. It is
hy-memory-gufo-extension's lockfile (SHA-256 `c32d71dc...`) pruned by Cargo to
this crate's dependencies: no version or checksum changed. The inventory
`docs/RUST-DEPENDENCIES.json` and the notice bundle
`third_party/RUST-LICENSES.txt` are the corresponding subset of
hy-memory's, which were read from the exact `.crate` archives; the subset is
produced by `tools/subset_rust_licenses.py` and keeps every notice text byte
for byte. Nested Oniguruma source keeps its BSD-2-Clause licence.

Configure and build never download. Cargo runs with `--frozen`; configure
checks that every locked archive is present in `CARGO_HOME` (or that a source
replacement such as a vendored directory is configured) and launches no
process. Prepare the crates once with
`cargo fetch --locked --manifest-path src/privacy_filter/tokenizer-rs/Cargo.toml`,
or set `PRIVACY_FILTER_CARGO_HOME` to a Cargo home whose `config.toml`
replaces crates.io with a vendored directory. No crate is downloaded during
inference, and no Python runtime is linked.
