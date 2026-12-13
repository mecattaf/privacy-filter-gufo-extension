#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Kit step pfperf-url-smoke (device, NPU only). $1 = kit output directory.
# Evidence d: the module installed by URL at the tagged commit into an empty
# store (made beforehand, off the lane, by pfperf-url-install.sh), then one
# `gufo decide` and serve_smoke.sh through that store. The smoke script is
# taken from the install's own checkout when there is one.
set -u
OUT=${1:?kit output directory}
# shellcheck source=pfperf-env.sh
. "${PFPERF_ENV:-/var/tmp/extension-tests/gpu-kit/pfperf-env.sh}"
pf_init "$OUT"
URL_ROOT=${PFPERF_URL_ROOT:-$W/pfperf-url-smoke}
export HOME=$URL_ROOT/home GUFO_SDK_DIR=$W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk GUFO_EXTENSIONS_DIR=$URL_ROOT/store
[ -d "$GUFO_EXTENSIONS_DIR" ] || { pf_note "no store at $URL_ROOT: run pfperf-url-install.sh first"; PF_FIRST_RC=2; exit 2; }
cp "$URL_ROOT/install.log" "$OUT/" 2> /dev/null
ls "$GUFO_EXTENSIONS_DIR" > "$OUT/store.txt" 2>&1
"$GUFO" diagnose --section extensions --json > "$OUT/diagnose.json" 2>&1
SMOKE=$SRC/tools/serve_smoke.sh
printf '%s\n' '{"text": "Hi, I am Maria Garcia. Call me at +1 415 555 0134 or write to maria.garcia@example.org."}' \
  > "$OUT/decide-request.json"
pf_pin "$MODEL/model.safetensors"
pf_sample_comm gufo "$OUT/mem-gufo.tsv"
pf_step decide 300 "$GUFO" decide --model "$MODEL" --request "$OUT/decide-request.json"
pf_step serve-smoke 600 bash "$SMOKE" "$GUFO" "$MODEL" "$OUT/serve-smoke" "${PFPERF_PORT:-18981}"
