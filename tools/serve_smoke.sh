#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Smoke of the installed module through the Gufo host (NPU only; the provider
# does not serve without a device): one `gufo decide`
# request, then `gufo serve decision` on 127.0.0.1 with good and bad
# requests to /v1/systemone. With SMOKE_NPU_ABSENT=1 it first checks the
# NPU option on a machine without an NPU: `gufo decide --npu` and
# `gufo serve decision --npu` must fail with the provider's message. Development tool, not part of
# the module.
#
#   [EXTRA_ARGS='--privacy-filter-npu-format q8x2'] tools/serve_smoke.sh GUFO MODEL_DIR OUT_DIR [PORT]
#
# Run it with GUFO_EXTENSIONS_DIR naming the store the module is installed in.
set -euo pipefail
gufo=$1
model=$2
out=$3
port=${4:-18942}
mkdir -p "$out"
now() { date +%s.%N; }

cat > "$out/request.json" <<'JSON'
{"text": "Hi, I'm Maria Garcia. Call me at +1 415 555 0134 or write to maria.garcia@example.org; my card is 4111 1111 1111 1111."}
JSON

if [ "${SMOKE_NPU_ABSENT:-0}" = 1 ]; then
  status=0
  "$gufo" decide --model "$model" --npu --request "$out/request.json" \
    > "$out/decide-npu.json" 2> "$out/decide-npu.err" || status=$?
  grep -q 'no AMD XDNA NPU' "$out/decide-npu.err" && msg=1 || msg=0
  echo "decide --npu exit=$status message=$msg" | tee "$out/npu.status"
  status=0
  timeout 120 "$gufo" serve decision --model "$model" --npu --host 127.0.0.1 \
    --port "$port" > "$out/serve-npu.log" 2>&1 || status=$?
  grep -q 'no AMD XDNA NPU' "$out/serve-npu.log" && msg=1 || msg=0
  echo "serve decision --npu exit=$status message=$msg" | tee -a "$out/npu.status"
fi

start=$(now)
status=0
"$gufo" decide --model "$model" ${EXTRA_ARGS:-} --request "$out/request.json" \
  > "$out/decide.json" 2> "$out/decide.err" || status=$?
echo "decide exit=$status seconds=$(awk -v a="$(now)" -v b="$start" 'BEGIN{printf "%.3f", a-b}')" | tee "$out/decide.status"

"$gufo" serve decision --model "$model" ${EXTRA_ARGS:-} --host 127.0.0.1 --port "$port" \
  > "$out/serve.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
start=$(now)
ready=0
for _ in $(seq 1 240); do
  if ! kill -0 "$pid" 2>/dev/null; then
    break
  fi
  if code=$(curl -s -o "$out/serve-typed.json" -w '%{http_code}' \
      -H 'Content-Type: application/json' --data-binary @"$out/request.json" \
      "http://127.0.0.1:$port/v1/systemone") && [ "$code" = 200 ]; then
    ready=1
    break
  fi
  sleep 0.5
done
echo "serve ready=$ready seconds=$(awk -v a="$(now)" -v b="$start" 'BEGIN{printf "%.3f", a-b}')" | tee "$out/serve.status"
[ "$ready" = 1 ] || exit 1

post() {  # name, body
  local code
  code=$(curl -s -o "$out/serve-$1.json" -w '%{http_code}' \
    -H 'Content-Type: application/json' --data-binary "$2" \
    "http://127.0.0.1:$port/v1/systemone")
  echo "$1 http=$code" | tee -a "$out/serve.status"
}
post redacted '{"text": "Email jane.doe@example.com today.", "output_mode": "redacted"}'
post empty '{"text": ""}'
post unknown-field '{"text": "x", "temperature": 0}'
post bad-mode '{"text": "x", "output_mode": "masked"}'
post no-text '{"output_mode": "typed"}'
