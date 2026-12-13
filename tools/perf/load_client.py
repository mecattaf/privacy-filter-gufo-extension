#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Load client for the privacy_filter decision endpoint (standard library only).

Sends fixed request texts of about 128, 300 or 512 tokens to
POST /v1/systemone ({"text": ...}, the request shape of tools/serve_smoke.sh)
and prints one JSON object: the latency list, p50, p95, requests per second
and tokens per second.

  python3 -I tools/perf/load_client.py --url http://127.0.0.1:18957/v1/systemone \
      --size 300 --requests 50 --concurrency 1
  python3 -I tools/perf/load_client.py --url ... --size 300 --seconds 60 --concurrency 4

The texts are one fixed paragraph repeated, so a run is reproducible. Their
token counts are an estimate (UNIT_TOKENS per paragraph, set from the model's
tokenizer when the file was written): the exact count of a text is measured
with `privacy_filter_probe --bench-text FILE` (write the text with
--write-text) and passed as --tokens, which replaces the estimate in
tokens_per_second. The result states which one it used.
"""
import argparse
import http.client
import json
import math
import sys
import threading
import time
import urllib.parse

PARAGRAPH = (
    "Please send the signed lease to Daniel Okafor at 88 Harbour Road, "
    "Portsmouth PO1 3AB, or email d.okafor@example.net before 2027-02-01. "
)
# Estimated tokens of PARAGRAPH (assumed, not measured here).
UNIT_TOKENS = 40
SIZES = (128, 300, 512)


def make_text(size):
    """The fixed text of about `size` tokens: PARAGRAPH repeated."""
    return PARAGRAPH * max(1, round(size / UNIT_TOKENS))


def percentile(sorted_values, q):
    """Nearest-rank percentile of an ascending list; 0.0 for an empty one."""
    if not sorted_values:
        return 0.0
    rank = max(1, math.ceil(q / 100.0 * len(sorted_values)))
    return sorted_values[rank - 1]


class Worker(threading.Thread):
    def __init__(self, url, body, stop, budget, lock, out):
        super().__init__(daemon=True)
        self.parts = urllib.parse.urlsplit(url)
        self.body = body
        self.stop_at = stop
        self.budget = budget
        self.lock = lock
        self.out = out

    def take(self):
        with self.lock:
            if self.budget["left"] is not None:
                if self.budget["left"] <= 0:
                    return False
                self.budget["left"] -= 1
                return True
        return self.stop_at is None or time.monotonic() < self.stop_at

    def run(self):
        host = self.parts.hostname
        port = self.parts.port or 80
        path = self.parts.path or "/"
        conn = None
        while self.take():
            started = time.monotonic()
            ok, note = False, ""
            try:
                if conn is None:
                    conn = http.client.HTTPConnection(host, port, timeout=120)
                conn.request("POST", path, body=self.body,
                             headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                data = resp.read()
                ok = resp.status == 200
                if ok:
                    json.loads(data)
                else:
                    note = "http %d" % resp.status
            except (OSError, http.client.HTTPException, ValueError) as err:
                note = "%s: %s" % (type(err).__name__, err)
                if conn is not None:
                    conn.close()
                conn = None
            elapsed = (time.monotonic() - started) * 1000.0
            with self.lock:
                self.out.append((elapsed, ok, note))
        if conn is not None:
            conn.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", help="decision endpoint, for example http://127.0.0.1:18957/v1/systemone")
    ap.add_argument("--size", type=int, choices=SIZES, default=300,
                    help="request size in tokens (about): 128, 300 or 512")
    ap.add_argument("--requests", type=int, help="send this many requests in total")
    ap.add_argument("--seconds", type=float, help="send requests for this many seconds")
    ap.add_argument("--concurrency", type=int, default=1, help="parallel connections (default 1)")
    ap.add_argument("--tokens", type=int,
                    help="exact token count of the text, from the model's tokenizer")
    ap.add_argument("--out", help="also write the JSON here")
    ap.add_argument("--write-text", metavar="FILE", help="write the request text of --size to FILE and exit")
    args = ap.parse_args(argv)

    text = make_text(args.size)
    if args.write_text:
        with open(args.write_text, "w", encoding="utf-8") as f:
            f.write(text)
        print("wrote %d characters" % len(text), file=sys.stderr)
        return 0
    if not args.url:
        ap.error("--url is required")
    if (args.requests is None) == (args.seconds is None):
        ap.error("give exactly one of --requests and --seconds")
    if args.concurrency < 1:
        ap.error("--concurrency must be at least 1")

    body = json.dumps({"text": text}).encode("utf-8")
    lock = threading.Lock()
    results = []
    budget = {"left": args.requests}
    begin = time.monotonic()
    stop = None if args.seconds is None else begin + args.seconds
    workers = [Worker(args.url, body, stop, budget, lock, results) for _ in range(args.concurrency)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    wall = time.monotonic() - begin

    good = sorted(ms for ms, ok, _ in results if ok)
    errors = [note for _, ok, note in results if not ok]
    tokens = args.tokens if args.tokens else args.size
    report = {
        "url_path": urllib.parse.urlsplit(args.url).path,
        "size": args.size,
        "tokens_per_request": tokens,
        "tokens_are": "measured" if args.tokens else "estimated",
        "characters": len(text),
        "concurrency": args.concurrency,
        "wall_seconds": round(wall, 3),
        "requests": len(results),
        "ok": len(good),
        "errors": len(errors),
        "first_error": errors[0] if errors else "",
        "latency_ms": [round(ms, 3) for ms, ok, _ in results if ok],
        "p50_ms": round(percentile(good, 50), 3),
        "p95_ms": round(percentile(good, 95), 3),
        "requests_per_second": round(len(good) / wall, 3) if wall > 0 else 0.0,
        "tokens_per_second": round(len(good) * tokens / wall, 1) if wall > 0 else 0.0,
    }
    text_out = json.dumps(report)
    print(text_out)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text_out + "\n")
    return 0 if good and not errors else 1


if __name__ == "__main__":
    sys.exit(main())
