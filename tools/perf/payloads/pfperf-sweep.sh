#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Kit step pfperf-sweep (device, NPU only). $1 = kit output directory.
# The new build, one process per geometry and size, 5 timed runs with
# --profile: first 300 tokens for every geometry, then 4,096, then 128 and
# 512 (the decisions need only the first two, so a spent budget cuts the
# rest). Then, for the chosen geometry: threads 2 and 4 (8 is the geometry
# run), --no-epilogue, --small-band-max-tokens 512, --bench-batch 4 and both
# host kernels at 300 tokens. The choice goes to choice.env here and to the
# kit's choice file (read by pfperf-gate); the rules are in
# tools/perf/pfperf_select.py. A choice that differs from the compiled
# defaults means: change the constant, rebuild under the build lock,
# reinstall the module, note the commit.
set -u
OUT=${1:?kit output directory}
# shellcheck source=pfperf-env.sh
. "${PFPERF_ENV:-/var/tmp/extension-tests/gpu-kit/pfperf-env.sh}"
pf_init "$OUT"
pf_pin "$MODEL/model.safetensors"
PFPERF_BUDGET_S=${PFPERF_BUDGET_S:-840}
REPEAT=${REPEAT:-5}
SELECT=("$PY" -I "$SRC/tools/perf/pfperf_select.py")
GEOMETRIES=(1x1x1 3x1x1 3x2x4 3x4x8 6x4x8)
pf_note "head=$(cat "$W/pfperf.head.txt" 2> /dev/null)"

# run LABEL SIZE EXTRA_FLAGS...
run() {
  local label=$1 size=$2
  shift 2
  pf_step "$label" $((size > 1000 ? 180 : 90)) "${DEV[@]}" "$BIN/privacy_filter_probe" \
    --model "$MODEL" --backend npu --number-format bfp16 --bench "$size" --repeat "$REPEAT" \
    --profile "$OUT/$label.json" "$@"
}

for size in 300 4096 128 512; do
  for g in "${GEOMETRIES[@]}"; do
    run "geo-$g-$size" "$size" --pack "$g" --threads 8
  done
done

"${SELECT[@]}" geometry "$OUT" ${BASE_4096_S:+--base-4096 "$BASE_4096_S"} > "$OUT/choice-geometry.json" 2>&1
G=$("$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["chosen"] or "")' \
  "$OUT/choice-geometry.json" 2> /dev/null)
if [ -z "$G" ]; then
  G=3x4x8
  pf_note "geometry: no eligible measurement, compiled default $G kept"
fi
pf_note "geometry=$G"

for t in 2 4; do
  run "threads-$t-300" 300 --pack "$G" --threads "$t"
done
cp "$OUT/geo-$G-300.log" "$OUT/threads-8-300.log" 2> /dev/null
run noepilogue-300 300 --pack "$G" --threads 8 --no-epilogue
run smallband-300 300 --pack "$G" --threads 8 --small-band-max-tokens 512
run batch4-300 300 --pack "$G" --threads 8 --bench-batch 4
run hostkernels-reference-300 300 --pack "$G" --threads 8 --host-kernels reference
run hostkernels-fast-300 300 --pack "$G" --threads 8 --host-kernels fast

BASE=$OUT/geo-$G-300.log
T=$("${SELECT[@]}" threads "$OUT" 2> /dev/null | "$PY" -I -c 'import json,sys; print(json.load(sys.stdin)["chosen"] or 8)')
yes_no() { # LOG -> 1 when at least 10% faster than the geometry run
  "${SELECT[@]}" faster "$BASE" "$1" 2> /dev/null |
    "$PY" -I -c 'import json,sys; print(1 if json.load(sys.stdin)["faster"] else 0)'
}
EPI=1
[ "$(yes_no "$OUT/noepilogue-300.log")" = 1 ] && EPI=0
SB=0
[ "$(yes_no "$OUT/smallband-300.log")" = 1 ] && SB=512
# The fast host kernels are chosen only when the CPU-side rule allowed them
# (PFPERF_FAST_OK=yes, from the integration step) and they are 10% faster.
HK=reference
if [ "${PFPERF_FAST_OK:-no}" = yes ] && [ "$(yes_no "$OUT/hostkernels-fast-300.log")" = 1 ]; then HK=fast; fi
{
  echo "PF_PACK=$G"
  echo "PF_THREADS=$T"
  echo "PF_EPILOGUE=$EPI"
  echo "PF_SMALL_BAND=$SB"
  echo "PF_HOST_KERNELS=$HK"
} > "$OUT/choice.env"
cp "$OUT/choice.env" "$CHOICE_FILE" 2> /dev/null || pf_note "choice file $CHOICE_FILE not writable"
pf_note "choice: $(tr '\n' ' ' < "$OUT/choice.env")"
