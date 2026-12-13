#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Kit step pfperf-serve (device, NPU only). $1 = kit output directory.
# The installed module through the Gufo host: one `gufo decide`, the serve
# smoke, the service check (concurrent requests equal sequential, a
# 131,072-character request), then a served process under tools/perf/
# load_client.py: 20 sequential requests each of 128 and 512 tokens, 50
# sequential and 60 s at concurrency 4 of 300 tokens. Memory (VmRSS, VmHWM,
# VmLck) every 0.2 s; server CPU seconds per 1,000 tokens.
set -u
OUT=${1:?kit output directory}
# shellcheck source=pfperf-env.sh
. "${PFPERF_ENV:-/var/tmp/extension-tests/gpu-kit/pfperf-env.sh}"
pf_init "$OUT"
pf_pin "$MODEL/model.safetensors"
PORT=${PFPERF_PORT:-18961}
export HOME=$MODS/home GUFO_EXTENSIONS_DIR=$MODS/store
pf_note "head=$(cat "$W/pfperf.head.txt" 2> /dev/null)"
printf '%s\n' '{"text": "Hi, I am Maria Garcia. Call me at +1 415 555 0134 or write to maria.garcia@example.org."}' \
  > "$OUT/decide-request.json"
pf_sample_comm gufo "$OUT/mem-gufo.tsv"

pf_step decide 300 "$GUFO" decide --model "$MODEL" --request "$OUT/decide-request.json"
pf_step serve-smoke 600 bash "$SRC/tools/serve_smoke.sh" "$GUFO" "$MODEL" "$OUT/serve-smoke" "$((PORT + 1))"
pf_step service-check 900 env PYTHON="$PY" bash "$SRC/tools/eval/service_check.sh" "$GUFO" "$MODEL" \
  "$DATA/cases/adversarial.jsonl" "$OUT/service" "$((PORT + 2))"

URL=http://127.0.0.1:$PORT/v1/systemone
pf_start_server privacy "$OUT/serve.log" "$GUFO" serve decision --model "$MODEL" --host 127.0.0.1 --port "$PORT"
SP=$PF_PID
pf_sample "$SP" "$OUT/mem-serve.tsv"
ready=$(pf_wait_ready "$SP" 240 -H 'Content-Type: application/json' -d '{"text": "ready check"}' "$URL")
pf_note "serve ready: $ready"
if [ "${ready%% *}" = ready ]; then
  load() { # LABEL MAX ARGS...
    local label=$1 max=$2 before after
    shift 2
    before=$(pf_cpu_ticks "$SP")
    pf_step "load-$label" "$max" "$PY" -I "$SRC/tools/perf/load_client.py" --url "$URL" --out "$OUT/load-$label.json" "$@"
    after=$(pf_cpu_ticks "$SP")
    pf_note "load-$label server_cpu_ticks=$((after - before)) (100 ticks per second)"
  }
  load 128-seq20 120 --size 128 --requests 20 --concurrency 1
  load 512-seq20 120 --size 512 --requests 20 --concurrency 1
  load 300-seq50 300 --size 300 --requests 50 --concurrency 1
  load 300-c4-60s 120 --size 300 --seconds 60 --concurrency 4
  grep -E 'VmRSS|VmHWM|VmLck|VmPin' "/proc/$SP/status" > "$OUT/serve-status.txt" 2>&1
else
  pf_note "server not ready: load steps not run"
  PF_FIRST_RC=3
fi
