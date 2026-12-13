#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Not a device step: installs the module by URL at a tagged commit into an
# empty store for pfperf-url-smoke. Network and a build, so run it off the
# device lane, under the build lock, once the release commit is public:
#
#   flock -w 3600 /var/tmp/extension-tests/locks/build.lock \
#     bash pfperf-url-install.sh COMMIT
#
# COMMIT is the tagged release commit of the public repository.
set -u
COMMIT=${1:?tagged commit}
REPO=${PFPERF_REPO_URL:-https://github.com/mecattaf/privacy-filter-gufo-extension}
W=/var/tmp/extension-tests
R=${PFPERF_URL_ROOT:-$W/pfperf-url-smoke}
rm -rf "$R"
mkdir -p "$R/home" "$R/store"
export HOME=$R/home GUFO_SDK_DIR=$W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk GUFO_EXTENSIONS_DIR=$R/store
start=$(date +%s)
systemd-run --user --scope -q -p MemoryMax=32G "$W/sdk/gufo-0.41.0/bin/gufo" extension install \
  "$REPO@$COMMIT" --yes > "$R/install.log" 2>&1
rc=$?
echo "install rc=$rc seconds=$(($(date +%s) - start)) commit=$COMMIT" >> "$R/install.log"
exit "$rc"
