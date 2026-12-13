#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Row-by-row comparison of two frozen-evaluation runs of the extension.

Each run directory holds <set>.00000.jsonl for the sets fixtures, pii300k,
spy and adversarial (tools/eval/frozen_eval.py extension). A row has moved
when its detected spans differ between the runs. Prints one line per set and
writes the ids of every moved row to --out (JSON), so the quality note can
list them. Standard library only; run with python3 -I.

  compare_runs.py RUN_A RUN_B [--label-a A] [--label-b B] [--out FILE]

Exit status 0 when no row moved in any set, 1 when some did, 2 on a missing
or unreadable file.
"""
import argparse
import json
import os
import sys

SETS = ("fixtures", "pii300k", "spy", "adversarial")


def load(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[row["id"]] = row
    return rows


def spans(row):
    return sorted((s["label"], s["start"], s["end"]) for s in row["result"]["detected_spans"])


def compare(dir_a, dir_b):
    report = {}
    for name in SETS:
        a = load(os.path.join(dir_a, "%s.00000.jsonl" % name))
        b = load(os.path.join(dir_b, "%s.00000.jsonl" % name))
        common = [k for k in a if k in b]
        moved = [k for k in common if spans(a[k]) != spans(b[k])]
        labels = [k for k in common if a[k].get("labels") != b[k].get("labels")]
        only_a = sum(len(set(spans(a[k])) - set(spans(b[k]))) for k in moved)
        only_b = sum(len(set(spans(b[k])) - set(spans(a[k]))) for k in moved)
        report[name] = {
            "rows_a": len(a), "rows_b": len(b), "rows_compared": len(common),
            "rows_missing_in_b": len([k for k in a if k not in b]),
            "moved_rows": len(moved), "spans_only_in_a": only_a, "spans_only_in_b": only_b,
            "viterbi_label_rows_differ": len(labels),
            "moved_ids": moved, "label_ids": labels,
        }
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    try:
        report = compare(args.run_a, args.run_b)
    except (OSError, ValueError, KeyError) as err:
        print("compare_runs: %s: %s" % (type(err).__name__, err), file=sys.stderr)
        return 2
    moved = 0
    for name, r in report.items():
        moved += r["moved_rows"]
        print("%s: %d rows; spans differ in %d rows (only in %s: %d, only in %s: %d); "
              "Viterbi labels differ in %d rows" % (
                  name, r["rows_compared"], r["moved_rows"], args.label_a, r["spans_only_in_a"],
                  args.label_b, r["spans_only_in_b"], r["viterbi_label_rows_differ"]))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"a": args.label_a, "b": args.label_b, "sets": report}, f, indent=1)
    return 1 if moved else 0


if __name__ == "__main__":
    sys.exit(main())
