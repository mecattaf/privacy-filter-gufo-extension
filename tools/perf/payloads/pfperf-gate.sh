#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Kit step pfperf-gate (device, NPU only). $1 = kit output directory.
# privacy_filter.npu_device (device against emulation, packed against 1x1x1
# on layer 0, epilogue against the plain output), the frozen evaluation of the
# four sets on the device with the chosen configuration, frozen_eval.py
# formats against FP32 and the emulation baseline, and the row-by-row
# comparison with the 0.1.0 device run. Gates: docs/EVALUATION.md and the
# number-format gate (recall drop at most 0.5 point, no fixture span change).
set -u
OUT=${1:?kit output directory}
# shellcheck source=pfperf-env.sh
. "${PFPERF_ENV:-/var/tmp/extension-tests/gpu-kit/pfperf-env.sh}"
pf_init "$OUT"
pf_pin "$MODEL/model.safetensors"
pf_load_choice
pf_flags
pf_note "choice: pack=$PF_PACK threads=$PF_THREADS epilogue=$PF_EPILOGUE small_band=$PF_SMALL_BAND host_kernels=$PF_HOST_KERNELS"
TAG=${PFPERF_RUN_TAG:-perf}
RUN=$DATA/npu-perf/run-$TAG
rm -rf "$RUN"
mkdir -p "$RUN"
EVAL_SCRIPT=$OUT/eval-binary.sh
{
  echo '#!/usr/bin/env bash'
  printf 'exec %q "$@"' "$BIN/privacy_filter_eval"
  printf ' %q' "${PF_FLAGS[@]}"
  echo
} > "$EVAL_SCRIPT"
chmod +x "$EVAL_SCRIPT"

pf_step npu-device 1200 "${DEV[@]}" env GUFO_PRIVACY_FILTER_MODEL="$MODEL" \
  GUFO_PRIVACY_FILTER_NPU_FORMATS=bfp16 GUFO_PRIVACY_FILTER_REPORT="$OUT/npu-device.json" \
  ctest --test-dir "$BUILD" -R '^privacy_filter\.npu_device$' -V
for set in fixtures spy pii300k adversarial; do
  pf_step "eval-$set" 1200 "${DEV[@]}" "$PY" -I "$SRC/tools/eval/frozen_eval.py" extension --data "$DATA" \
    --binary "$EVAL_SCRIPT" --model "$MODEL" --set "$set" --backend npu --number-format bfp16 \
    --threads "$PF_THREADS" --out "$RUN"
done
RUNS=(--run "npu-$TAG=$RUN")
[ -d "$DATA/npu-eval/emu-bfp16" ] && RUNS+=(--run "emulated-bfp16=$DATA/npu-eval/emu-bfp16")
[ -d "$DATA/npu-eval/emu-bfp16-fast" ] && RUNS+=(--run "emulated-bfp16-fast=$DATA/npu-eval/emu-bfp16-fast")
[ -d "$DATA/npu-night/run-bfp16" ] && RUNS+=(--run "device-0.1.0=$DATA/npu-night/run-bfp16")
pf_step formats 300 "${DEV[@]}" "$PY" -I "$SRC/tools/eval/frozen_eval.py" formats --data "$DATA" \
  --tiktoken-cache "$DATA/tiktoken" --opf-source "$DATA/opf-src" --checkpoint "$DATA/ckpt-fp32" \
  --base "$DATA/ext-cpu-fp32" "${RUNS[@]}" --out "$OUT/formats-perf.json"
# Row-by-row: this device run against the 0.1.0 device run and the emulation.
# compare_runs.py exits 1 when rows moved: a result to list, not a failure.
for pair in "0.1.0:$DATA/npu-night/run-bfp16:device-0.1.0:moved-vs-0.1.0" \
  "emulation:$DATA/npu-eval/emu-bfp16:emulated-bfp16:moved-vs-emulation"; do
  IFS=: read -r name dir label out <<< "$pair"
  first=$PF_FIRST_RC
  pf_step "compare-$name" 120 "$PY" -I "$SRC/tools/perf/compare_runs.py" "$dir" "$RUN" \
    --label-a "$label" --label-b "device-$TAG" --out "$OUT/$out.json"
  [ $? = 1 ] && PF_FIRST_RC=$first
done
cp -r "$RUN/." "$OUT/run-$TAG/" 2> /dev/null
