#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Kit step pfperf-q8 (device, NPU only). $1 = kit output directory.
# Number format: privacy_filter_probe on the device with q8 and with q8x2,
# geometry 1x1x1 (packs are not supported for Q8), one fresh process per
# format and size, the same window repeated 6 times so the instruction
# buffers are created once and the later runs are the cached steady state.
# ENOSPC from the driver is recorded in the step's log, not retried.
set -u
OUT=${1:?kit output directory}
# shellcheck source=pfperf-env.sh
. "${PFPERF_ENV:-/var/tmp/extension-tests/gpu-kit/pfperf-env.sh}"
pf_init "$OUT"
pf_pin "$MODEL/model.safetensors"
pf_load_choice
PFPERF_BUDGET_S=${PFPERF_BUDGET_S:-570}
pf_note "head=$(cat "$W/pfperf.head.txt" 2> /dev/null)"
for fmt in q8x2 q8; do
  for n in 300 128 512; do
    pf_step "$fmt-$n" 120 "${DEV[@]}" "$BIN/privacy_filter_probe" --model "$MODEL" --backend npu \
      --number-format "$fmt" --pack 1x1x1 --threads "$PF_THREADS" --bench "$n" --repeat 6 \
      --profile "$OUT/profile-$fmt-$n.json"
    if grep -qiE 'ENOSPC|No space left' "$OUT/$fmt-$n.log" 2> /dev/null; then
      pf_note "$fmt-$n: ENOSPC from the driver (instruction buffers); recorded, not retried"
    fi
  done
done
