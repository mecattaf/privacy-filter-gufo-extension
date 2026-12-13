# Registry readiness: review checklist

Self-audit written 2026-12-11 and updated 2026-12-13 after the device runs. A self-audit against the registry's
`.github/pull_request_template.md` and `REVIEW.md`
(gufo-org/gufo-extension at `c9fd7c5`) and the review skill's specifics,
done before any submission. The tables below keep the state at the time they were
written; the registry pull request carries the current state. Evidence labels as in
[STATUS.md](STATUS.md).

## Author checklist (pull request template)

| Item | State | Evidence |
| --- | --- | --- |
| Source licence (SPDX) | Apache-2.0 (`LICENSE`). Code adapted from Apache-2.0 sources (opf, hy-memory) and MIT sources (Gufo's NPU host code, lfm3's `npu/dense.cpp`, the provider registration shape of `ConjunctionCreature/pplx-decider-gufo-extension` at `ec304ff6`, 0.1.1), credited in `NOTICE` (both MIT notices reproduced: gufo contributors; Conjunction Creature), `UPSTREAM.md`, `THIRD_PARTY_NOTICES.md` | written |
| Model weight licence and how users get the weights | `openai/privacy-filter` is Apache-2.0 (card front matter). Not bundled; `extension.json` `models[]` pins revision `7ffa9a04` and six files; `models.lock.json` holds their sizes and SHA-256. The extension opens four of them (`config.json`, `model.safetensors`, `tokenizer.json`, `viterbi_calibration.json`); `README.md` (the model card, which states the licence) and `tokenizer_config.json` are pinned but never opened (read in code: `model_files.cpp`, `provider.cpp`, `tokenizer-rs/src/lib.rs`). Every locked file equals the acquisition receipt (size and SHA-256; the receipt also has `model.sig` and `original/*`, which the extension does not read and does not lock) | measured (compared below) |
| Maintainers reachable | `@mecattaf` owns the source repository | written |
| Builds with `gufo extension install <source>@<commit>` | Installs from a local clean clone with the deployed Gufo 0.41.0 SDK (API 0.3.76) on Linux x86-64, network off (below). By URL is not possible while the repository is private | compiled: a clean clone of `a8ab7de` from GitHub (0 changed files before and after) installed with the deployed SDK and the prepared Cargo home into a fresh store and empty HOME inside `unshare -rn` (only `lo`, down; `curl https://github.com` failed to connect) in 19 s, 0 compiler warnings, recorded digest `9a8cd434e72b...` equal to `registry.py digest` of the clone (`docs/evidence/fix-review/sdk-install-offline-a8ab7de.log`, `offline-install-a8ab7de.out`). The previous candidate `d5cd37b` installed the same way (`docs/evidence/privacy-npu/`) |
| Evidence | `docs/QUALITY.md` (frozen evaluation, CPU; emulated NPU formats), `docs/EVALUATION.md` (protocol), `docs/NPU-PLAN.md` (plan arithmetic), `docs/HARDWARE.md` (what is not run), `docs/STATUS.md` | cpu-tested / measured as labelled there |
| `index.json` regenerated, `registry.py check` | Not run: nothing is submitted, and the registry checkout is read-only here. The draft `registry/privacy_filter.json` pins `a8ab7de` (the fix round's commit; `d5cd37b` before it had the wrong pplx-decider credit) with digest `sha256:9a8cd434e72bcd005a5e53ce14c04750634928a4f273c0b8bfd2cd56ca7503c6` and passes `registry.py`'s entry validation (no errors, no warnings); the clone's `extension.json` name, version, api_version and platforms equal the entry's (the checks `registry.py verify` makes, run on the clone, since `verify` reads entries from the registry checkout) | measured |

## Reviewer checklist (REVIEW.md and the review skill)

| Check | Finding |
| --- | --- |
| No network, process launching, or files outside the model/cache/user paths | Production code (`src/`, `extension.*`) reads only the model directory the host passes. No `getenv`, `system`, `popen`, `exec*`, `fork`, `dlopen`, `dlsym` in `src/` (grep). The device path calls Gufo's NPU programs, which load Gufo's own installed designs (`FindDesign`, `share/gufo/npu`) and their dispatch libraries inside the host; that is Gufo code, used only with `--npu`. |
| CMake (`extension.cmake` and what it includes) | `extension.cmake` declares targets, tests and licence installs. `src/privacy_filter/tokenizer-rs/CMakeLists.txt` finds `cargo`/`rustc`, checks at configure that every crate locked in `Cargo.lock` is already in the Cargo home (or that a source replacement is configured) and stops with the `cargo fetch --locked` command otherwise; it builds with one `add_custom_command` running `cargo build --release --frozen`. No `execute_process`, `file(DOWNLOAD)`, `FetchContent`, `ExternalProject`, `try_run`, `install(CODE|SCRIPT)`. The cargo step is a process the build runs: disclose it, as hy-memory's review accepted. |
| How the Rust crate builds without network | Users prepare the 88 locked crates once with `cargo fetch --locked --manifest-path src/privacy_filter/tokenizer-rs/Cargo.toml` (network at preparation, never at build), or point Cargo at a vendored source, and pass that Cargo home to the install (`CARGO_HOME`) or the in-tree build (`-DPRIVACY_FILTER_CARGO_HOME=`). Configure with an unprepared Cargo home stops with that command before anything is built (measured: this package's first SDK install). Measured on a clean clone of `d5cd37b` with networking off (`unshare -rn`; the crate check is unchanged since, and `a8ab7de` installed the same way with the prepared Cargo home): with an empty Cargo home, configure stopped after 2 s with "88 crates.io packages locked in Cargo.lock are not prepared" and the `cargo fetch --locked` command (`sdk-install-offline-unprepared.log`); with the prepared Cargo home the install succeeded (`sdk-install-offline-prepared.log`). |
| No prebuilt binaries or downloads | No object files or libraries. Binary test data: `tests/fixtures/reference/reference.safetensors` (8.9 MB of float32 tensors captured from opf by `tools/reference/capture_reference.py`; not executable, not in `production_paths`). `tests/fixtures/model-header.json` is the model's safetensors header (JSON). |
| Third-party sources pinned with licences | `Cargo.lock` (88 crates by checksum; notices in `third_party/RUST-LICENSES.txt`); opf, transformers, hy-memory, pplx-decider (`ConjunctionCreature`, `ec304ff6`, the registry-listed 0.1.1), Gufo and lfm3 by commit in `UPSTREAM.md`. |
| Public surface only | `<gufo/ext/...>` headers and `gufo_ext_runtime` / `gufo_ext_core` only. One experimental header: `<gufo/ext/experimental/npu.hpp>` (no API promise, `include/gufo/ext/NO_PROMISE`). Because its presence at older API revisions was not checked, `api_version` is now `>= 0.3.76`, the revision the module was built, tested and installed against (it was `>= 0.3.67`). Expect the usual non-blocking "open-ended api_version" note. Every `gufo::` symbol the module imports is exported by the deployed `gufo` 0.41.0 binary (measured with `nm`). |
| Truthful metadata | Provider `privacy-filter`, capability `decision`, keys `safetensors:openai_privacy_filter` (config `model_type`) and `safetensors:OpenAIPrivacyFilterForTokenClassification` (`architectures`), model id `privacy-filter` (what `ModelId()` returns). No other registry entry uses these ids (index at `c9fd7c5`). Options (updated 2026-12-13): `--privacy-filter-threads`, `--privacy-filter-window` and `--npu` (boolean, the same name and type as lfm3's and Gufo's own NPU switches, so they merge). The provider serves the NPU backend in bfp16 only and refuses to start without an XDNA device; `--privacy-filter-backend` and `--privacy-filter-npu-format` were removed. The device path ran on a Strix Halo NPU (STATUS.md, "NPU on the device"). Targets: the module needs nothing (`requires: []`; Gufo's NPU host library is part of every Linux Gufo build); test targets need `linux` and `testing`. Tests: `unit`, `tokenizer`, `forward`, `npu_unit`, `npu_forward` (CPU); `privacy_filter.npu_device` (label `npu`, needs a device) is registered in CMake but not listed in `tests[]`, so a CPU test run does not select it. |
| Licence allows redistribution; weights not bundled | yes (above). |
| Accountability | `@mecattaf`. |

## Disclosures the pull request should carry

- The NPU backend ran on a Strix Halo XDNA NPU on 2026-12-13 (Linux 7.4.0-rc6,
  Gufo 0.41.0): bfp16 only; evidence in `docs/STATUS.md` ("NPU on the device"),
  `docs/QUALITY.md` section 8 and `docs/HARDWARE.md`. The provider serves the
  NPU only and refuses to start without a device; the CPU backend and the format
  emulation are compiled into the module for tests and references and are never
  selected. The q8x2 format is not served (Gufo's Q8Gemm instruction cache
  exhausted NPU buffer space on the device).
- 0.1.0: the bfp16 expert weights need two BfpGemm program instances (the
  padded layout exceeds one 2 GiB arena; `docs/NPU-PLAN.md` section 3), which
  is up to four hardware contexts; the driver accepted them (`docs/HARDWARE.md`
  N1). 0.2.0 packs 12 or 24 experts per matrix (`docs/NPU-PLAN.md` section 7)
  and needs one instance (arena 1,632,632,832 B, up to two contexts); measured
  on the device on 2026-12-13 (`docs/PERF.md`, `docs/STATUS.md` "0.2.0 on the
  device"), including a second NPU extension serving beside it.
- Q8Gemm caches an instruction stream per distinct call list, unbounded for
  data-dependent expert calls (`docs/NPU-PLAN.md` section 5); the default
  format uses BfpGemm.
- PII-Masking-300k rows are not redistributable and are not in the tree;
  `tools/eval/fetch_datasets.py` rebuilds them.
- The registry entry's `revision` must name the release commit and its
  `digest` must come from a clean clone of it; the draft records the
  procedure (`registry/README.md`).
