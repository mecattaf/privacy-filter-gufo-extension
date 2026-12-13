#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Kit step pfperf-two-npu (device, NPU only). $1 = kit output directory.
# Two extensions serving on the NPU: the Qwen3Guard-Stream decision provider
# (`gufo serve decision --npu`, its own module and port) and privacy_filter
# (`gufo serve decision`, its module, another port).
#   A  guard alone, 60 s of streams (pushes per second, p50, p95)
#   B  privacy alone, 60 s of 300-token requests (requests per second,
#      tokens per second, p50, p95)
#   C  both started, both loaded for 60 s
#   D  both servers up, only privacy loaded for 60 s (idle neighbour)
# Records whether both servers reached ready (hardware contexts accepted) and
# the driver's error text. A server that does not start ends the phases that
# need it; nothing here changes the other extension.
set -u
OUT=${1:?kit output directory}
# shellcheck source=pfperf-env.sh
. "${PFPERF_ENV:-/var/tmp/extension-tests/gpu-kit/pfperf-env.sh}"
pf_init "$OUT"
GUARD_MODS=${GUARD_MODS:-$W/qwen3-guard-npu-stream.modules-npu}
GUARD_MODEL=${GUARD_MODEL:-/opt/models/weights/gufoext-qwen3guard-stream-0.6b}
GUARD_SOAK=${GUARD_SOAK:-$K/payloads/guard_stream_soak.py}
PRIVACY_PORT=${PFPERF_PORT:-18971}
GUARD_PORT=$((PRIVACY_PORT + 1))
SECONDS_PER_PHASE=${PHASE_SECONDS:-60}
GUARD_STREAMS=${GUARD_STREAMS:-1}
PRIVACY_URL=http://127.0.0.1:$PRIVACY_PORT/v1/systemone
GUARD_URL=http://127.0.0.1:$GUARD_PORT/v1/systemone
pf_note "head=$(cat "$W/pfperf.head.txt" 2> /dev/null)"
pf_pin "$MODEL/model.safetensors" "$GUARD_MODEL"/*.safetensors
pf_sample_comm gufo "$OUT/mem-gufo.tsv"

start_guard() {
  HOME=$GUARD_MODS/home GUFO_EXTENSIONS_DIR=$GUARD_MODS/store GUFO_SDK_DIR=$W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk \
    pf_start_server guard "$OUT/guard-serve.log" "$GUFO" serve decision --model "$GUARD_MODEL" --npu \
    --host 127.0.0.1 --port "$GUARD_PORT"
  GUARD_PID=$PF_PID
  GUARD_READY=$(pf_wait_ready "$GUARD_PID" 240 -d '{"op":"status"}' "$GUARD_URL")
  pf_note "guard server: $GUARD_READY"
}
start_privacy() {
  HOME=$MODS/home GUFO_EXTENSIONS_DIR=$MODS/store \
    pf_start_server privacy "$OUT/privacy-serve.log" "$GUFO" serve decision --model "$MODEL" \
    --host 127.0.0.1 --port "$PRIVACY_PORT"
  PRIVACY_PID=$PF_PID
  PRIVACY_READY=$(pf_wait_ready "$PRIVACY_PID" 240 -H 'Content-Type: application/json' -d '{"text": "ready check"}' "$PRIVACY_URL")
  pf_note "privacy server: $PRIVACY_READY"
}
guard_load() { # LABEL
  pf_step "guard-$1" $((SECONDS_PER_PHASE + 120)) "$PY" -I "$GUARD_SOAK" --url "$GUARD_URL" \
    --streams "$GUARD_STREAMS" --seconds "$SECONDS_PER_PHASE" --out "$OUT/guard-$1.json"
}
privacy_load() { # LABEL
  pf_step "privacy-$1" $((SECONDS_PER_PHASE + 60)) "$PY" -I "$SRC/tools/perf/load_client.py" --url "$PRIVACY_URL" \
    --size 300 --seconds "$SECONDS_PER_PHASE" --concurrency 1 --out "$OUT/privacy-$1.json"
}
ready_ok() { [ "${1%% *}" = ready ]; }

# A: guard alone.
start_guard
if ready_ok "$GUARD_READY"; then
  pf_sample "$GUARD_PID" "$OUT/mem-guard-A.tsv"
  guard_load A
else
  pf_note "phase A not run: guard not ready"
fi
pf_stop_server "$GUARD_PID"
pf_note "guard stopped after phase A; neighbour-free privacy next"

# B: privacy alone.
start_privacy
if ready_ok "$PRIVACY_READY"; then
  pf_sample "$PRIVACY_PID" "$OUT/mem-privacy.tsv"
  privacy_load B
else
  pf_note "phase B not run: privacy not ready"
fi

# C and D: the guard server starts beside the running privacy server.
if ready_ok "$PRIVACY_READY"; then
  start_guard
  if ready_ok "$GUARD_READY"; then
    pf_sample "$GUARD_PID" "$OUT/mem-guard-C.tsv"
    guard_load C-guard &
    CG=$!
    privacy_load C-privacy
    wait "$CG"
    privacy_load D-idle-neighbour
  else
    pf_note "phases C and D not run: guard did not become ready beside privacy (contexts?)"
    [ "$PF_FIRST_RC" = 0 ] && PF_FIRST_RC=4
  fi
fi
pf_note "driver text in kernel-span.txt and in guard-serve.log / privacy-serve.log"

# One summary line per phase (pushes and requests per second over the phase).
"$PY" -I - "$OUT" "$SECONDS_PER_PHASE" > "$OUT/summary.txt" 2>&1 << 'PYEOF'
import json, os, sys
out, secs = sys.argv[1], float(sys.argv[2])
for name in sorted(os.listdir(out)):
    if not name.endswith(".json") or not name.startswith(("guard-", "privacy-")):
        continue
    try:
        d = json.load(open(os.path.join(out, name)))
    except ValueError:
        continue
    if name.startswith("guard-"):
        print("%s pushes_per_s=%.2f p50_s=%s p95_s=%s errors=%s" % (
            name, d.get("pushes", 0) / secs, d.get("push_p50_s"), d.get("push_p95_s"), d.get("errors")))
    else:
        print("%s requests_per_s=%s tokens_per_s=%s p50_ms=%s p95_ms=%s errors=%s" % (
            name, d.get("requests_per_second"), d.get("tokens_per_second"), d.get("p50_ms"),
            d.get("p95_ms"), d.get("errors")))
PYEOF
