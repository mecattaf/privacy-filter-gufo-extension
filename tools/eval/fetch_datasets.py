#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fetch the third-party frozen-evaluation sets and rebuild their rows.

The rows themselves never enter this repository: PII-Masking-300k is under a
custom academic / non-commercial licence (LICENSE.md at the pinned revision)
and SPY is CC BY 4.0. This script downloads the pinned files, checks their
SHA-256 against the Hugging Face LFS ids, rebuilds the selected rows and
checks every row against tests/quality/manifest.json.

  fetch_datasets.py --out DIR [--manifest tests/quality/manifest.json]
  fetch_datasets.py --out DIR --print-hashes   # when (re)freezing

Writes DIR/raw/... (downloads) and DIR/sets/{pii300k,spy}.jsonl, one
{"id", "text", "gold": [[label, start, end], ...], "source"} per line, with
start/end in Unicode code points (Python str indices) and opf labels.

Only the standard library is used. Requests carry no credentials and no
identifying headers (urllib's default User-Agent; HF_TOKEN is never read).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import urllib.request
from pathlib import Path

PII_REPO = "ai4privacy/pii-masking-300k"
PII_REVISION = "c8c77895a005822682b66ab547fc0422579bc1d3"
PII_FILE = "data/validation/1english_openpii_8k.jsonl"
PII_SHA256 = "3112f54972d1a117936b75fa455e41872df36d4a8e7500ac9663e3ee671729e1"
PII_ROWS = 300

SPY_REPO = "mks-logic/SPY"
SPY_REVISION = "093be5a0235c9e15bc1c364f10ac48b9563de34c"
SPY_FILES = {
    "legal": ("data/legal_questions_placeholders.jsonl",
              "bb1337d1b289e3da63accc032d614330313fd700612792094a482266fcc389d9"),
    "medical": ("data/medical_consultations_placeholders.jsonl",
                "230f508921503c1ec6e352c420d639458d89c6cf658b9f0d8ea75bf014c6e15b"),
}
SPY_ROWS_PER_DOMAIN = 100

SEED = 20261210

# OpenAI Privacy Filter model card, section 7.2.1 (PII-Masking-300k ->
# opf labels). Labels without a mapping are dropped from the gold spans, as
# the card does. The English validation file spells date of birth "BOD"
# (the card lists "dob"); both map to private_date.
PII_LABEL_MAP = {
    **{k: "account_number" for k in (
        "account", "banknum", "bic", "creditcard", "cryptoaddress", "docnum",
        "driverlicense", "iban", "idcard", "passport", "socialnumber", "taxnum")},
    **{k: "private_address" for k in (
        "bankmunicip", "bankpostcode", "bankstreet", "building", "city",
        "geocoord", "postcode", "secaddress", "street")},
    **{k: "private_date" for k in ("cardexpiry", "date", "dob", "bod")},
    "email": "private_email",
    **{k: "private_person" for k in (
        "givenname1", "givenname2", "lastname1", "lastname2", "lastname3",
        "title", "username")},
    "tel": "private_phone",
    "ip": "private_url",
    **{k: "secret" for k in ("otp", "pass", "pin")},
}

# Model card Table 3 (SPY -> opf labels).
SPY_LABEL_MAP = {
    "ID_NUM": "account_number",
    "ADDRESS": "private_address",
    "EMAIL": "private_email",
    "NAME": "private_person",
    "USERNAME": "private_person",
    "PHONE_NUM": "private_phone",
    "URL": "private_url",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(repo: str, revision: str, rel: str, digest: str, raw: Path) -> Path:
    target = raw / repo.replace("/", "__") / revision / rel
    if target.is_file() and sha256_file(target) == digest:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{rel}"
    print(f"fetch {url}", file=sys.stderr)
    request = urllib.request.Request(url)  # no Authorization, no cookies
    tmp = target.with_suffix(target.suffix + ".part")
    with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as out:
        while block := response.read(1 << 20):
            out.write(block)
    actual = sha256_file(tmp)
    if actual != digest:
        tmp.unlink()
        raise SystemExit(f"{url}: sha256 {actual} != pinned {digest}")
    tmp.replace(target)
    return target


def pii_rows(path: Path) -> tuple[list[dict], dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    if any(r.get("language") != "English" or r.get("set") != "validation" for r in rows):
        raise SystemExit("unexpected language or split in the English validation file")
    picked = sorted(random.Random(SEED).sample(range(len(rows)), PII_ROWS))
    out, stats = [], {"rows_in_file": len(rows), "dropped_unmapped": 0,
                      "dropped_malformed": 0, "gold_spans": 0}
    for index in picked:
        row = rows[index]
        text = row["source_text"]
        gold = []
        for mask in row["privacy_mask"]:
            label = PII_LABEL_MAP.get(mask["label"].lower())
            if label is None:
                stats["dropped_unmapped"] += 1
                continue
            start, end = int(mask["start"]), int(mask["end"])
            # A few annotations have offsets that do not spell their value
            # (nested placeholder residue in the source data): not gold.
            if text[start:end] != mask["value"]:
                stats["dropped_malformed"] += 1
                continue
            gold.append([label, start, end])
        gold.sort(key=lambda g: (g[1], g[2], g[0]))
        stats["gold_spans"] += len(gold)
        out.append({"id": f"pii300k-en-val-{index}", "text": text, "gold": gold,
                    "source": f"{PII_REPO}@{PII_REVISION[:8]} {PII_FILE} line {index + 1} (id {row['id']})"})
    return out, stats


class SpyFiller:
    """Deterministic stand-ins for SPY's placeholders.

    SPY ships placeholders (<NAME>, <EMAIL>, ...) and fills them with Faker in
    its loading script. Faker is not a dependency here; these fixed pools
    play its role. The fill is an adaptation of the CC BY 4.0 rows.
    """

    FIRST = ["Amelia", "Rahul", "Sofia", "Kwame", "Lena", "Mateo", "Yuki", "Fatima",
             "Oliver", "Ingrid", "Diego", "Mei", "Tomasz", "Aisha", "Lucas", "Priya",
             "Noah", "Chloe", "Emeka", "Hannah", "Arjun", "Elena", "Samuel", "Zara"]
    LAST = ["Okafor", "Lindqvist", "Moreau", "Tanaka", "Haddad", "Kowalski", "Brennan",
            "Delgado", "Nakamura", "Osei", "Fischer", "Varga", "Castillo", "Abernathy",
            "Petrov", "Gallagher", "Iyer", "Mbeki", "Sorensen", "Whitfield"]
    STREET = ["Maple", "Harbour", "Juniper", "Elm", "Kingsway", "Orchard", "Willow",
              "Cedar Hill", "Lakeview", "Station", "Mill", "Rosewood"]
    SUFFIX = ["Street", "Road", "Avenue", "Lane", "Drive", "Court", "Crossing", "Way"]
    CITY = ["Springfield", "Portsmouth", "Riverton", "Fairview", "Lakewood", "Bristol"]
    DOMAIN = ["example.com", "example.org", "mailbox.test", "post.example.net",
              "inbox.example", "corp.example.co.uk"]
    WORD = ["blue", "harbor", "pixel", "garden", "north", "maple", "quantum", "river",
            "atlas", "ember", "nova", "cobalt"]
    TLD = ["com", "org", "net", "io", "info", "biz"]

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def digits(self, n: int) -> str:
        return "".join(self.rng.choice("0123456789") for _ in range(n))

    def value(self, kind: str) -> str:
        r = self.rng
        first, last = r.choice(self.FIRST), r.choice(self.LAST)
        if kind == "NAME":
            return r.choice([f"{first} {last}", f"{first} {r.choice('ABCDEFGHJKLMNPRSTW')}. {last}",
                             f"Dr. {first} {last}"])
        if kind == "EMAIL":
            return f"{first.lower()}{r.choice(['.', '_', ''])}{last.lower()}{r.randint(1, 99)}@{r.choice(self.DOMAIN)}"
        if kind == "USERNAME":
            return r.choice([f"{first.lower()}{r.randint(10, 9999)}", f"{last.lower()}_{first[0].lower()}",
                             f"{first.lower()}.{last.lower()}{r.randint(1, 99)}"])
        if kind == "URL":
            host = f"www.{r.choice(self.WORD)}{r.choice(self.WORD)}.{r.choice(self.TLD)}"
            path = "/".join(r.choice(self.WORD) for _ in range(r.randint(0, 2)))
            return f"{r.choice(['http', 'https'])}://{host}/{path}"
        if kind == "PHONE_NUM":
            return r.choice([
                f"+1-{self.digits(3)}-555-{self.digits(4)}",
                f"({self.digits(3)}) 555-{self.digits(4)}",
                f"+44 20 7946 {self.digits(4)}",
                f"{self.digits(3)}.{self.digits(3)}.{self.digits(4)} x{self.digits(3)}",
                f"001-{self.digits(3)}-{self.digits(3)}-{self.digits(4)}",
            ])
        if kind == "ID_NUM":
            return r.choice([
                f"{self.digits(3)}-{self.digits(2)}-{self.digits(4)}",
                f"GB{self.digits(2)} WEST {self.digits(4)} {self.digits(4)} {self.digits(4)} {self.digits(2)}",
                f"4{self.digits(3)} {self.digits(4)} {self.digits(4)} {self.digits(4)}",
                f"978-{self.digits(1)}-{self.digits(2)}-{self.digits(6)}-{self.digits(1)}",
                self.digits(9),
                f"ripe-{self.digits(3)}",
            ])
        if kind == "ADDRESS":
            unit = r.choice(["", f" Apt. {r.randint(1, 999)}", f" Suite {r.randint(100, 999)}"])
            return f"{r.randint(1, 9999)} {r.choice(self.STREET)} {r.choice(self.SUFFIX)}{unit}"
        raise SystemExit(f"unknown SPY placeholder {kind}")


def spy_rows(paths: dict[str, Path]) -> tuple[list[dict], dict]:
    filler = SpyFiller(SEED)
    out, stats = [], {"gold_spans": 0}
    for domain, path in paths.items():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
        stats[f"{domain}_rows_in_file"] = len(rows)
        picked = sorted(random.Random(f"{SEED}-{domain}").sample(range(len(rows)), SPY_ROWS_PER_DOMAIN))
        for index in picked:
            row = rows[index]
            text, gold = "", []
            # Tokens carry their own trailing whitespace; a placeholder token
            # is "<KIND>" plus that whitespace, replaced by a value.
            for token, tag in zip(row["tokens"], row["ent_tags"]):
                if tag.startswith("B-"):
                    kind = tag[2:]
                    stripped = token.rstrip()
                    if stripped != f"<{kind}>":
                        raise SystemExit(f"SPY {domain} row {index}: placeholder {token!r} for {tag}")
                    value = filler.value(kind)
                    gold.append([SPY_LABEL_MAP[kind], len(text), len(text) + len(value)])
                    text += value + token[len(stripped):]
                elif tag.startswith("I-"):
                    raise SystemExit(f"SPY {domain} row {index}: unexpected {tag} in placeholder data")
                else:
                    text += token
            stats["gold_spans"] += len(gold)
            out.append({"id": f"spy-{domain}-{index}", "text": text, "gold": gold,
                        "source": f"{SPY_REPO}@{SPY_REVISION[:8]} {SPY_FILES[domain][0]} line {index + 1}, placeholders filled by tools/eval/fetch_datasets.py"})
    return out, stats


def row_hash(row: dict) -> str:
    return sha256_bytes(row["text"].encode("utf-8"))


def set_hash(rows: list[dict]) -> str:
    """Hash of the canonical rows (id, text, gold) in order."""
    canonical = "\n".join(json.dumps({"id": r["id"], "text": r["text"], "gold": r["gold"]},
                                     ensure_ascii=False, sort_keys=True) for r in rows)
    return sha256_bytes(canonical.encode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path,
                        default=Path(__file__).resolve().parents[2] / "tests/quality/manifest.json")
    parser.add_argument("--print-hashes", action="store_true",
                        help="print the hashes to freeze instead of checking them")
    args = parser.parse_args()
    raw = args.out / "raw"
    sets_dir = args.out / "sets"
    sets_dir.mkdir(parents=True, exist_ok=True)

    pii_path = fetch(PII_REPO, PII_REVISION, PII_FILE, PII_SHA256, raw)
    spy_paths = {d: fetch(SPY_REPO, SPY_REVISION, rel, digest, raw)
                 for d, (rel, digest) in SPY_FILES.items()}
    built = {"pii300k": pii_rows(pii_path), "spy": spy_rows(spy_paths)}

    summary = {}
    for name, (rows, stats) in built.items():
        with (sets_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary[name] = {"rows": len(rows), "set_sha256": set_hash(rows), "stats": stats,
                         "row_sha256": {r["id"]: row_hash(r) for r in rows}}
    if args.print_hashes:
        print(json.dumps(summary, indent=1))
        return 0

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    failures = []
    for name, got in summary.items():
        want = manifest["sets"][name]
        if got["set_sha256"] != want["set_sha256"]:
            failures.append(f"{name}: set sha256 {got['set_sha256']} != {want['set_sha256']}")
        if got["row_sha256"] != want["row_sha256"]:
            bad = [k for k in set(got["row_sha256"]) | set(want["row_sha256"])
                   if got["row_sha256"].get(k) != want["row_sha256"].get(k)]
            failures.append(f"{name}: {len(bad)} rows differ, e.g. {sorted(bad)[:3]}")
    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    print(json.dumps({k: {"rows": v["rows"], "set_sha256": v["set_sha256"]} for k, v in summary.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
