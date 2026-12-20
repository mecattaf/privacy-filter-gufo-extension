# Registry history

[Registry PR #87](https://github.com/gufo-org/gufo-extension/pull/87)
published 0.1.0 and 0.2.0. Use the
[registry entry](https://github.com/gufo-org/gufo-extension/blob/main/extensions/privacy_filter.json)
for available versions and source digests. The draft here and the
[original self-review](../docs/REVIEW.md) document the initial submission.

0.2.1 keeps the AMD XDNA NPU as the sole serving backend. It declares Cargo
and rustc, takes the Q8 planner limit from Gufo, and bounds the extension
API to 0.3.111 because the NPU headers are experimental.

0.2.2 declares only the API floor (>= 0.3.111), so later Gufo revisions accept
it. It changes no code. It includes Gufo experimental headers, which Gufo may
change; if so, a later release fixes the build.
