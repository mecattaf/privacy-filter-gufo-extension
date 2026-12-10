#!/usr/bin/env bash
# privacy-npu model runs on compute-host, all CPU-only, under one
# ref.lock acquisition (the caller holds it), a 12 GiB scope and
# runtime-test with every GPU/NPU visibility variable empty.
set -uo pipefail
D=/var/tmp/extension-tests/data/privacy-filter
EXT=/var/tmp/extension-tests/privacy-filter-gufo-extension
B=$D/build
BIN=$B/extensions/build/privacy_filter/build
M=/opt/models/weights/gufoext-privacy-filter
PY=/var/tmp/extension-tests/venv/python/bin/python3
G=/var/tmp/extension-tests/sdk/gufo-0.41.0/bin/gufo
O=$D/npu-eval
mkdir -p "$O"
export HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=
step() { echo "== $(date -Is) $*"; }
step start "$(cut -d' ' -f1-3 /proc/loadavg)" "mem_avail_gib=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)"
ls /sys/class/accel /dev/accel 2>&1 | sed 's/^/accel: /'

step ctest-no-model
ctest --test-dir "$B" -L cpu -LE 'gpu|hip|npu' -R '^privacy_filter\.' --output-on-failure > "$O/ctest-no-model.log" 2>&1
echo "status=$?"; tail -4 "$O/ctest-no-model.log"

step ctest-model
GUFO_PRIVACY_FILTER_MODEL=$M GUFO_PRIVACY_FILTER_THREADS=16 \
  ctest --test-dir "$B" -L cpu -LE 'gpu|hip|npu' -R '^privacy_filter\.' -V > "$O/ctest-model.log" 2>&1
echo "status=$?"; grep -E 'Test +#|tests passed|tests failed|npu_forward|device|max\|dlogp' "$O/ctest-model.log" | grep -v '^[0-9]*: {' | tail -24

step serve-smoke
SM=$D/modules-npu
rm -rf "$O/serve-smoke"
HOME=$SM/home GUFO_EXTENSIONS_DIR=$SM/store SMOKE_NPU_ABSENT=1 \
  bash "$EXT/tools/serve_smoke.sh" "$G" "$M" "$O/serve-smoke" 18957 > "$O/serve-smoke.log" 2>&1
echo "status=$?"; cat "$O/serve-smoke/npu.status" "$O/serve-smoke/decide.status" "$O/serve-smoke/serve.status" 2>&1

for w in 128 512 4096; do
  step plan-stats spy-packed window $w
  $PY -I "$EXT/tools/eval/frozen_eval.py" extension --data "$D" --binary "$BIN/privacy_filter_eval" \
    --model "$M" --set spy-packed --backend cpu --number-format fp32 --threads 16 --window $w \
    --plan-stats --out "$O/plan-w$w" > "$O/plan-w$w.log" 2>&1
  echo "status=$?"; tail -2 "$O/plan-w$w.log"
done
for s in fixtures pii300k spy; do
  step plan-stats $s window 4096
  $PY -I "$EXT/tools/eval/frozen_eval.py" extension --data "$D" --binary "$BIN/privacy_filter_eval" \
    --model "$M" --set $s --backend cpu --number-format fp32 --threads 16 --window 4096 \
    --plan-stats --out "$O/plan-natural" > "$O/plan-natural-$s.log" 2>&1
  echo "status=$?"; tail -1 "$O/plan-natural-$s.log"
done

for f in ${FORMATS:-bfp16 q8x2 q8}; do
  for s in fixtures pii300k spy adversarial; do
    step emulated $f $s
    $PY -I "$EXT/tools/eval/frozen_eval.py" extension --data "$D" --binary "$BIN/privacy_filter_eval" \
      --model "$M" --set $s --backend npu-emulated --number-format $f --threads 16 --window 4096 \
      --out "$O/emu-$f" > "$O/emu-$f-$s.log" 2>&1
    echo "status=$?"; grep -E 'loaded|rows,' "$O/emu-$f-$s.log" | tail -2
  done
done
step done
