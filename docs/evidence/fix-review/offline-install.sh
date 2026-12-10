#!/usr/bin/env bash
# Clean-clone install of a release candidate with networking off, with the
# prepared Cargo home (run inside `unshare -rn` under runtime-test,
# build.lock, 12 GiB scope). The privacy-npu package's offline-install.sh,
# with the clone and output directories as arguments; the empty-Cargo-home
# case is not repeated (the crate check did not change).
# Usage: offline-install.sh CLONE_DIR OUT_DIR
set -uo pipefail
SRC=$1
O=$2
D=/var/tmp/extension-tests/data/privacy-filter
G=/var/tmp/extension-tests/sdk/gufo-0.41.0/bin/gufo
SDK=/var/tmp/extension-tests/sdk/gufo-0.41.0-sdk/lib/gufo/sdk
rm -rf -- "$O"; mkdir -p "$O"
export HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES=
echo "== $(date -Is) source $(git -C "$SRC" rev-parse HEAD) changed_files=$(git -C "$SRC" status --short | wc -l)"
echo "== network"
ip -o link | awk '{print "link", $2, $9}'
if curl -sS -m 10 -o /dev/null https://github.com 2>"$O/curl.err"; then echo "network=reachable"; else echo "network=unreachable ($(head -c 120 "$O/curl.err"))"; fi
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
