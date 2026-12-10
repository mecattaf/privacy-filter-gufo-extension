#!/usr/bin/env bash
# Clean-clone installs of the release candidate with networking off
# (run inside `unshare -rn` under runtime-test, build.lock, 12 GiB scope).
set -uo pipefail
D=/var/tmp/extension-tests/data/privacy-filter
SRC=$D/clean-d5cd37b
G=/var/tmp/extension-tests/sdk/gufo-0.41.0/bin/gufo
SDK=/var/tmp/extension-tests/sdk/gufo-0.41.0-sdk/lib/gufo/sdk
O=$D/offline-install
rm -rf "$O"; mkdir -p "$O"
export HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=
echo "== $(date -Is) source $(git -C "$SRC" rev-parse HEAD) changed_files=$(git -C "$SRC" status --short | wc -l)"
echo "== network"
ip -o link | awk '{print "link", $2, $9}'
if curl -sS -m 10 -o /dev/null https://github.com 2>"$O/curl.err"; then echo "network=reachable"; else echo "network=unreachable ($(head -c 120 "$O/curl.err"))"; fi
echo "== install with an empty Cargo home"
mkdir -p "$O/a/home" "$O/a/store" "$O/a/cargo-home"
start=$(date +%s)
HOME="$O/a/home" CARGO_HOME="$O/a/cargo-home" GUFO_SDK_DIR="$SDK" GUFO_EXTENSIONS_DIR="$O/a/store" \
  "$G" extension install "$SRC" --yes > "$O/unprepared.log" 2>&1
echo "status=$? seconds=$(( $(date +%s) - start ))"; grep -iE 'cargo fetch|not prepared|error' "$O/unprepared.log" | head -6
echo "== install with the prepared Cargo home (cargo fetch --locked, done earlier with network)"
mkdir -p "$O/b/home" "$O/b/store"
start=$(date +%s)
HOME="$O/b/home" CARGO_HOME="$D/cargo-home" GUFO_SDK_DIR="$SDK" GUFO_EXTENSIONS_DIR="$O/b/store" \
  "$G" extension install "$SRC" --yes > "$O/prepared.log" 2>&1
echo "status=$? seconds=$(( $(date +%s) - start ))"; tail -1 "$O/prepared.log"
echo "compiler_warnings=$(grep -c 'warning:' "$O/prepared.log")"
cat "$O/b/store/installed.json"; echo
echo "clone_changed_files_after=$(git -C "$SRC" status --short --ignored | wc -l)"
echo "== $(date -Is) done"
