#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Gate 6 of docs/EVALUATION.md through the Gufo host (`gufo serve decision`):
#  1. eight different requests sent at once are answered exactly as when
#     sent one at a time (Gufo serializes decide calls; this checks that no
#     state leaks between requests);
#  2. a 131,072-character request is windowed and answered without a crash,
#     with the server's peak resident memory (VmHWM) under 4 GiB.
# Development tool, not part of the module.
#
#   tools/eval/service_check.sh GUFO MODEL_DIR CASES_JSONL OUT_DIR [PORT]
#
# CASES_JSONL: the frozen fixtures and adversarial cases (frozen_eval.py
# expand); the first eight non-empty short texts are used. Run with
# GUFO_EXTENSIONS_DIR naming the store the module is installed in.
# REPORT_ONLY=1 recomputes service-report.json from a finished OUT_DIR.
set -euo pipefail
gufo=$1
model=$2
cases=$3
out=$4
port=${5:-18943}
mkdir -p "$out"
py=${PYTHON:-python3}

if [ "${REPORT_ONLY:-0}" != 1 ]; then
# Requests: eight short texts, and one long text built from varied PII prose.
"$py" -I - "$cases" "$out" <<'PY'
import json, sys
from pathlib import Path
cases, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = [json.loads(l) for l in cases.read_text(encoding="utf-8").split("\n") if l.strip()]
short = [r for r in rows if 0 < len(r["text"]) < 400][:8]
assert len(short) == 8, len(short)
for i, r in enumerate(short):
    (out / f"req-{i}.json").write_text(json.dumps({"text": r["text"]}, ensure_ascii=False))
(out / "requests.json").write_text(json.dumps([r["id"] for r in short]))
sentences = [r["text"] for r in rows if 40 < len(r["text"]) < 400]
text, i = [], 0
while sum(len(t) for t in text) < 131072:
    text.append(sentences[i % len(sentences)] + "\n")
    i += 1
long_text = "".join(text)[:131072]
(out / "req-long.json").write_text(json.dumps({"text": long_text}, ensure_ascii=False))
print(f"long request: {len(long_text)} characters, {len(long_text.encode())} bytes")
PY

"$gufo" serve decision --model "$model" --host 127.0.0.1 --port "$port" \
  --context 262144 > "$out/serve.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
post() {  # request-file response-file
  curl -s -o "$2" -w '%{http_code} %{time_total}' -H 'Content-Type: application/json' \
    --data-binary @"$1" "http://127.0.0.1:$port/v1/systemone"
}
ready=0
for _ in $(seq 1 600); do
  kill -0 "$pid" 2>/dev/null || break
  if [ "$(post "$out/req-0.json" "$out/warmup.json" 2>/dev/null | cut -d' ' -f1)" = 200 ]; then
    ready=1
    break
  fi
  sleep 0.5
done
echo "ready=$ready" | tee "$out/status.txt"
[ "$ready" = 1 ] || exit 1
rss() { awk '/^VmRSS|^VmHWM/{printf "%s=%s%s ", $1, $2, $3}' "/proc/$pid/status"; }
echo "after-load $(rss)" | tee -a "$out/status.txt"

for i in $(seq 0 7); do
  echo "sequential $i $(post "$out/req-$i.json" "$out/seq-$i.json")" >> "$out/status.txt"
done
for round in 1 2 3; do
  for i in $(seq 0 7); do
    post "$out/req-$i.json" "$out/con-$round-$i.json" > "$out/con-$round-$i.status" &
  done
  wait $(jobs -p | grep -v "^$pid\$") 2>/dev/null || true
done
echo "after-concurrent $(rss)" | tee -a "$out/status.txt"
echo "long $(post "$out/req-long.json" "$out/long.json")" | tee -a "$out/status.txt"
echo "after-long $(rss)" | tee -a "$out/status.txt"
kill -0 "$pid" && echo "server-alive=1" | tee -a "$out/status.txt"
fi  # REPORT_ONLY=1 recomputes the report from a finished run

"$py" -I - "$out" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
status = (out / "status.txt").read_text()
same, total, codes = 0, 0, []
for r in (1, 2, 3):
    for i in range(8):
        total += 1
        code = (out / f"con-{r}-{i}.status").read_text().split()[0]
        codes.append(code)
        a = json.loads((out / f"seq-{i}.json").read_text())
        b = json.loads((out / f"con-{r}-{i}.json").read_text())
        same += code == "200" and a == b
long = json.loads((out / "long.json").read_text())
hwm_kb = max(int(l.split("VmHWM:=")[1].split("kB")[0]) for l in status.splitlines() if "VmHWM:=" in l)
report = {
    "concurrent_requests_equal_sequential": f"{same}/{total}",
    "concurrent_http_codes": sorted(set(codes)),
    "long_request_characters": len(json.loads((out / "req-long.json").read_text())["text"]),
    "long_request_http": [l.split()[1] for l in status.splitlines() if l.startswith("long ")][0],
    "long_request_seconds": float([l.split()[2] for l in status.splitlines() if l.startswith("long ")][0]),
    "long_request_spans": len(long.get("detected_spans", [])),
    "peak_rss_kib": hwm_kb,
    "peak_rss_gib": round(hwm_kb / 1048576, 3),
    "server_alive_after": "server-alive=1" in status,
}
report["pass"] = (same == total and report["long_request_http"] == "200"
                  and report["peak_rss_kib"] < 4 * 1048576 and report["server_alive_after"])
(out / "service-report.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
PY
