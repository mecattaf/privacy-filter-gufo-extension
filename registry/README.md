# Registry entry draft (not submitted)

`privacy_filter.json` is a draft of the entry this extension would add to
[gufo-org/gufo-extension](https://github.com/gufo-org/gufo-extension) as
`extensions/privacy_filter.json`. It has not been submitted. Before a pull
request:

- the repository must be public (the registry fetches `source` at
  `revision`);
- `revision` and `digest` must name the release commit (the draft names a
  release candidate; `tools/registry.py digest` on a clean checkout of the
  release commit gives the digest, as `gufo extension install` records it);
- the release notes must match `docs/QUALITY.md` at that commit;
- `tools/registry.py check` must pass in the registry checkout.

The entry describes the CPU backend, which is the default and the only
backend that has run. The NPU backend is compiled and its number formats
were evaluated in a CPU emulation; the notes say so. `docs/REVIEW.md` is the
self-review against the registry's pull request template and `REVIEW.md`.
