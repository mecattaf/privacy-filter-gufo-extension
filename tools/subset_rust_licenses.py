#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Derive this crate's Rust license bundle from hy-memory's verified one.

src/privacy_filter/tokenizer-rs/Cargo.lock is hy-memory-gufo-extension's
Cargo.lock (sha256 c32d71dc...) pruned by Cargo to what tokenizers needs:
the same versions and archive checksums, eight packages fewer. hy-memory read
every notice from the exact .crate archives; this keeps the entries and
notice texts of the packages that remain, byte for byte, and checks that
each locked package has exactly one inventory entry with the lock's checksum.

  python3 -I tools/subset_rust_licenses.py HY_MEMORY_CHECKOUT
"""
import hashlib
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCK = ROOT / "src/privacy_filter/tokenizer-rs/Cargo.lock"
BUNDLE = "third_party/RUST-LICENSES.txt"
INVENTORY = "docs/RUST-DEPENDENCIES.json"


def sections(text):
    head, _, rest = text.partition("\n===== sha256:")
    out = {}
    for chunk in ("===== sha256:" + rest).split("\n===== sha256:"):
        if not chunk.startswith("===== sha256:"):
            chunk = "===== sha256:" + chunk
        first, _, body = chunk.partition("\n")
        key = first.removeprefix("===== ").removesuffix(" =====")
        refs, _, notice = body.partition("\n\n")
        out[key] = (refs.split("\n"), notice)
    return head, out


def main():
    donor = Path(sys.argv[1])
    lock = tomllib.loads(LOCK.read_text())
    locked = {(p["name"], p["version"]): p.get("checksum")
              for p in lock["package"] if "checksum" in p}
    inventory = json.loads((donor / INVENTORY).read_text())
    crates = [c for c in inventory["crates"]
              if (c["crate"], c["version"]) in locked]
    for c in crates:
        assert c["sha256"] == locked[(c["crate"], c["version"])], c
    assert len(crates) == len(locked), sorted(
        set(locked) - {(c["crate"], c["version"]) for c in crates})
    keep_refs = {(c["crate"], c["version"]) for c in crates}
    head, secs = sections((donor / BUNDLE).read_text())
    used = sorted({f["bundle_section"] for c in crates for f in c["license_files"]})
    parts = [head.replace(
        "Rust dependency license and attribution texts",
        "Rust dependency license and attribution texts (privacy_filter tokenizer)", 1)]
    files = 0
    for key in used:
        refs, notice = secs[key]
        kept = []
        for i in range(0, len(refs), 3):
            name_version = refs[i].split(":", 1)[0].rsplit(" ", 1)
            if (name_version[0], name_version[1]) in keep_refs:
                kept += refs[i:i + 3]
        assert kept, key
        files += len(kept) // 3
        parts.append(f"===== {key} =====\n" + "\n".join(kept) + "\n\n" + notice)
    bundle = "\n".join(parts)
    if not bundle.endswith("\n"):
        bundle += "\n"
    (ROOT / BUNDLE).write_text(bundle)
    out = dict(inventory)
    out["schema"] = "privacy_filter.rust-dependencies.v1"
    out["derived_from"] = {
        "repository": "mecattaf/hy-memory-gufo-extension",
        "inventory_sha256": hashlib.sha256((donor / INVENTORY).read_bytes()).hexdigest(),
        "bundle_sha256": hashlib.sha256((donor / BUNDLE).read_bytes()).hexdigest(),
        "cargo_lock_sha256": inventory["cargo_lock_sha256"],
        "method": "Cargo pruned the donor Cargo.lock to this crate's dependencies "
                  "(no version or checksum changed); entries and notice texts of "
                  "the remaining packages are copied unchanged.",
    }
    out["cargo_lock_sha256"] = hashlib.sha256(LOCK.read_bytes()).hexdigest()
    out["crate_count"] = len(crates)
    out["notice_file_count"] = files
    out["unique_notice_count"] = len(used)
    out["license_bundle_sha256"] = hashlib.sha256(bundle.encode()).hexdigest()
    out["crates"] = crates
    (ROOT / INVENTORY).write_text(json.dumps(out, indent=2) + "\n")
    print(f"{len(crates)} crates, {files} notice files, {len(used)} unique notices")


if __name__ == "__main__":
    main()
