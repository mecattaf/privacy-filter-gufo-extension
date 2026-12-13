# SPDX-License-Identifier: Apache-2.0
# Rows whose spans or Viterbi labels differ between the device run (npu-night/run-bfp16) and the CPU emulation
# of bfp16 (npu-eval/emu-bfp16). Row ids are printed only for the sets in the repository (fixtures, adversarial).
import json, sys
D = sys.argv[1]
def load(p):
    return {r["id"]: r for r in map(json.loads, open(p))}
def spans(r):
    return sorted((s["label"], s["start"], s["end"]) for s in r["result"]["detected_spans"])
for st in ("fixtures", "pii300k", "spy", "adversarial"):
    a = load(f"{D}/npu-night/run-bfp16/{st}.00000.jsonl"); b = load(f"{D}/npu-eval/emu-bfp16/{st}.00000.jsonl")
    rows = [k for k in a if spans(a[k]) != spans(b[k])]
    lab = sum(1 for k in a if a[k]["labels"] != b[k]["labels"])
    dev_only = sum(len(set(spans(a[k])) - set(spans(b[k]))) for k in rows)
    emu_only = sum(len(set(spans(b[k])) - set(spans(a[k]))) for k in rows)
    print(f"{st}: {len(a)} rows; spans differ in {len(rows)} rows (device-only spans {dev_only}, emulated-only {emu_only}); Viterbi labels differ in {lab} rows")
    if st in ("fixtures", "adversarial"):
        for k in rows:
            print("  ", k, "device-only", sorted(set(spans(a[k])) - set(spans(b[k]))), "emulated-only", sorted(set(spans(b[k])) - set(spans(a[k]))))
    elif st == "spy":
        labels = {}
        for k in rows:
            for s in set(spans(b[k])) ^ set(spans(a[k])):
                labels[s[0]] = labels.get(s[0], 0) + 1
        print("   labels of the differing spans:", labels)
