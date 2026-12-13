#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Kit step pfperf-profile-base (device, NPU only). $1 = kit output directory.
# The baseline build (the unchanged 0.1.0 path with stage timers): probe
# benches at 128, 300, 512 and 4,096 tokens with --profile, one real text
# through the whole redactor, the unit costs of BfpGemm and Q8Gemm without a
# model, then the same benches once more with GUFO_NPU_PROFILE=1 (Gufo's own
# pack/npu/unpack timing on stderr; it can disturb timings, so it comes last).
set -u
OUT=${1:?kit output directory}
# shellcheck source=pfperf-env.sh
. "${PFPERF_ENV:-/var/tmp/extension-tests/gpu-kit/pfperf-env.sh}"
pf_init "$OUT"
pf_pin "$MODEL/model.safetensors"
PFPERF_BUDGET_S=${PFPERF_BUDGET_S:-560}
REPEAT=${REPEAT:-5}
PROBE=("${DEV[@]}" "$BASE_BIN/privacy_filter_probe" --model "$MODEL" --backend npu
  --number-format bfp16 --threads 8)

"$PY" -I "$SRC/tools/perf/load_client.py" --size 300 --write-text "$OUT/text-300.txt" 2> /dev/null
pf_note "base_head=$(cat "$W/pfperf-base.head.txt" 2> /dev/null)"

for n in 128 300 512 4096; do
  pf_step "probe-$n" $((n > 1000 ? 150 : 90)) "${PROBE[@]}" --bench "$n" --repeat "$REPEAT" \
    --profile "$OUT/profile-$n.json"
done
pf_step probe-text-300 90 "${PROBE[@]}" --bench-text "$OUT/text-300.txt" --repeat "$REPEAT" \
  --profile "$OUT/profile-text-300.json"
pf_step microbench 240 "${DEV[@]}" "$BIN/privacy_filter_npu_microbench" --out "$OUT/microbench.json"
for n in 128 300 512 4096; do
  pf_step "gufoprofile-$n" $((n > 1000 ? 150 : 90)) "${DEV[@]}" env GUFO_NPU_PROFILE=1 \
    "${PROBE[@]:${#DEV[@]}}" --bench "$n" --repeat "$REPEAT" --profile "$OUT/profile-gufo-$n.json"
done
