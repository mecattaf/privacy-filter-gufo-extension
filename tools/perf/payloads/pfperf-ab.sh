#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Kit step pfperf-ab (device, NPU only). $1 = kit output directory.
# Interleaved A/B in one job: the baseline build (0.1.0 path with stage
# timers) against the new build with the sweep's choice, at 300, 4,096, 128
# and 512 tokens, ROUNDS rounds, base and new alternating. The host is
# shared with CPU-lane jobs tonight; comparing two builds measured in
# different jobs mixes code and load. Here both see the same load, so the
# ratio is the claim; the medians of all rounds are reported per build.
set -u
OUT=${1:?kit output directory}
# shellcheck source=pfperf-env.sh
. "${PFPERF_ENV:-/var/tmp/extension-tests/gpu-kit/pfperf-env.sh}"
pf_init "$OUT"
pf_pin "$MODEL/model.safetensors"
pf_load_choice
pf_flags
PFPERF_BUDGET_S=${PFPERF_BUDGET_S:-560}
ROUNDS=${ROUNDS:-3}
REPEAT=${REPEAT:-5}
pf_note "base_head=$(head -1 "$W/pfperf-base.head.txt" 2> /dev/null)"
pf_note "new_head=$(head -1 "$W/pfperf.head.txt" 2> /dev/null)"
pf_note "choice: ${PF_FLAGS[*]}"
for r in $(seq 1 "$ROUNDS"); do
  for n in 300 4096 128 512; do
    pf_step "base-$n-r$r" 120 "${DEV[@]}" "$BASE_BIN/privacy_filter_probe" --model "$MODEL" --backend npu \
      --number-format bfp16 --threads 8 --bench "$n" --repeat "$REPEAT" --profile "$OUT/base-$n-r$r.json"
    pf_step "new-$n-r$r" 120 "${DEV[@]}" "$BIN/privacy_filter_probe" --model "$MODEL" --backend npu \
      --number-format bfp16 "${PF_FLAGS[@]}" --bench "$n" --repeat "$REPEAT" --profile "$OUT/new-$n-r$r.json"
  done
done
# Summary: median over all timed runs (run 0 of each process left out) per build and size.
"$PY" -I - "$OUT" > "$OUT/summary.txt" 2>&1 << 'PYEOF'
import os, re, statistics, sys
out = sys.argv[1]
run = re.compile(r"^run (\d+): (\d+) tokens in ([0-9.]+) s")
acc = {}
for name in sorted(os.listdir(out)):
    m = re.fullmatch(r"(base|new)-(\d+)-r\d+\.log", name)
    if not m:
        continue
    for line in open(os.path.join(out, name), encoding="utf-8", errors="replace"):
        r = run.match(line)
        if r and r.group(1) != "0":
            acc.setdefault((m.group(1), int(m.group(2))), []).append(float(r.group(3)))
for n in (128, 300, 512, 4096):
    b, w = acc.get(("base", n), []), acc.get(("new", n), [])
    if b and w:
        mb, mw = statistics.median(b), statistics.median(w)
        print("tokens=%d base_ms=%.1f new_ms=%.1f speedup=%.2f base_runs=%d new_runs=%d"
              % (n, mb * 1e3, mw * 1e3, mb / mw, len(b), len(w)))
PYEOF
