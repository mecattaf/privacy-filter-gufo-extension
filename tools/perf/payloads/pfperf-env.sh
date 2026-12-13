# shellcheck shell=bash disable=SC2034
# SPDX-License-Identifier: Apache-2.0
# Sourced by the pfperf-* kit payloads (device steps of the privacy_filter
# performance work). Names the staged trees and defines the small helpers the
# steps share. Every payload takes the kit's output directory as $1, does
# device work only, writes steps.txt (rc and seconds per step), samples
# VmRSS/VmHWM/VmLck of served processes every 0.2 s and keeps the kernel's
# amdxdna and amdgpu lines of its own time span. No payload opens the GPU.
export LC_ALL=C
W=${PFPERF_WORK:-/work}
K=$W/gpu-kit
SRC=$W/pfperf                      # source tree of the build under test
BUILD=$SRC.build
MODS=$SRC.modules                  # installed module: $MODS/home, $MODS/store
BASE_BUILD=$W/pfperf-base.build    # 0.1.0 path with stage timers (baseline)
BIN=$BUILD/extensions/build/privacy_filter/build
BASE_BIN=$BASE_BUILD/extensions/build/privacy_filter/build
MODEL=${PFPERF_MODEL:-/models/openai-privacy-filter}
DATA=$W/data/privacy-filter
PY=$W/venv/python/bin/python3
GUFO=$W/sdk/gufo-0.41.0/bin/gufo
DEV=(nix develop "$W/sdk/checked-profile" --command)
CURL=${CURL:-/run/current-system/sw/bin/curl}
# The choice the sweep writes for the later steps (pack, threads, switches).
CHOICE_FILE=${CHOICE_FILE:-$K/pfperf-choice.env}
export GUFO_NPU_DESIGNS=$W/sdk/gufo-0.41.0/share/gufo/npu

PF_BG=()        # sampler pids
PF_SERVERS=()   # served processes to stop at exit
PF_FIRST_RC=0

# pf_init OUT: output directory, steps.txt, exit handler.
pf_init() {
  OUT=$1
  mkdir -p "$OUT"
  PF_T0=$(date +%s)
  PF_SINCE=$(date '+%Y-%m-%d %H:%M:%S')
  : > "$OUT/steps.txt"
  trap pf_finish EXIT
}

# pf_pin FILE...: keep the weights in the page cache for this job only. The
# library is on NFS and other jobs churn the page cache, so a load can stall
# on page-ins for minutes. A helper maps the files read-only and calls
# mlockall (the kit's npu-test wrapper lifts the memlock limit); it is killed
# at exit with the samplers. Its locked pages are not counted in any measured
# process's VmLck. Waits at most PF_PIN_WAIT seconds (default 600).
pf_pin() {
  local t0 i pid
  t0=$(date +%s)
  "$PY" -I -c '
import ctypes, mmap, os, sys, time
t = time.time(); maps = []; total = 0
for path in sys.argv[1:]:
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size:
            maps.append(mmap.mmap(f.fileno(), size, prot=mmap.PROT_READ)); total += size
rc = ctypes.CDLL(None, use_errno=True).mlockall(1)
if rc:  # no memlock: at least read every page once
    for m in maps:
        for i in range(0, len(m), mmap.PAGESIZE):
            m[i]
print("mlockall rc=%d errno=%d bytes=%d seconds=%.1f" % (rc, ctypes.get_errno(), total, time.time() - t), flush=True)
time.sleep(86400)
' "$@" > "$OUT/pin.log" 2>&1 &
  pid=$!
  PF_BG+=("$pid")
  for ((i = 0; i < ${PF_PIN_WAIT:-600}; i++)); do
    grep -q mlockall "$OUT/pin.log" 2> /dev/null && break
    kill -0 "$pid" 2> /dev/null || break
    sleep 1
  done
  pf_note "pin: $(tr '\n' ' ' < "$OUT/pin.log") waited=$(($(date +%s) - t0))s"
}

# pf_elapsed: seconds since pf_init.
pf_elapsed() { echo $(($(date +%s) - PF_T0)); }

# pf_step NAME MAX_SECONDS COMMAND...: run with a time limit, output in
# $OUT/NAME.log, one line in steps.txt. Skipped (rc=skipped) when
# PFPERF_BUDGET_S seconds of the payload are used up, so the most useful
# steps are listed first in each payload. Returns the rc.
pf_step() {
  local name=$1 max=$2 t rc
  shift 2
  if [ -n "${PFPERF_BUDGET_S:-}" ] && [ "$(pf_elapsed)" -ge "$PFPERF_BUDGET_S" ]; then
    echo "$name rc=skipped seconds=0 reason=budget" >> "$OUT/steps.txt"
    return 0
  fi
  t=$(date +%s)
  timeout --signal=TERM --kill-after=15 "$max" "$@" > "$OUT/$name.log" 2>&1
  rc=$?
  echo "$name rc=$rc seconds=$(($(date +%s) - t))" >> "$OUT/steps.txt"
  if [ "$rc" != 0 ] && [ "$PF_FIRST_RC" = 0 ]; then PF_FIRST_RC=$rc; fi
  return "$rc"
}

# pf_note TEXT: a free line in steps.txt.
pf_note() { echo "$*" >> "$OUT/steps.txt"; }

# pf_sample PID FILE: VmRSS, VmHWM and VmLck of one process every 0.2 s (TSV).
pf_sample() {
  local pid=$1 file=$2
  printf 'epoch\tVmRSS_kB\tVmHWM_kB\tVmLck_kB\n' > "$file"
  (
    while [ -d "/proc/$pid" ]; do
      rss=- hwm=- lck=-
      while read -r key value _; do
        case $key in
          VmRSS:) rss=$value ;;
          VmHWM:) hwm=$value ;;
          VmLck:) lck=$value ;;
        esac
      done < "/proc/$pid/status" 2> /dev/null
      printf '%s\t%s\t%s\t%s\n' "$EPOCHREALTIME" "$rss" "$hwm" "$lck" >> "$file"
      sleep 0.2
    done
  ) &
  PF_BG+=("$!")
}

# pf_sample_comm NAME FILE: the same for every process called NAME (the
# processes of gufo decide and gufo serve are all called gufo); one more
# column, the pid.
pf_sample_comm() {
  local comm=$1 file=$2
  printf 'epoch\tpid\tVmRSS_kB\tVmHWM_kB\tVmLck_kB\n' > "$file"
  (
    while :; do
      for pid in $(pgrep -x "$comm"); do
        rss=- hwm=- lck=-
        while read -r key value _; do
          case $key in
            VmRSS:) rss=$value ;;
            VmHWM:) hwm=$value ;;
            VmLck:) lck=$value ;;
          esac
        done < "/proc/$pid/status" 2> /dev/null
        printf '%s\t%s\t%s\t%s\t%s\n' "$EPOCHREALTIME" "$pid" "$rss" "$hwm" "$lck" >> "$file"
      done
      sleep 0.2
    done
  ) &
  PF_BG+=("$!")
}

# pf_peaks FILE...: the largest value of each memory column, per pid when
# there is a pid column, to FILE.peak.
pf_peaks() {
  local f
  for f in "$@"; do
    [ -s "$f" ] || continue
    awk -F'\t' 'NR == 1 { pidcol = ($2 == "pid"); next }
      { p = pidcol ? $2 : "-"; o = pidcol ? 2 : 1
        for (i = 1; i <= 3; i++) { v = $(o + i) + 0; if (v > m[p, i]) m[p, i] = v }
        seen[p] = 1 }
      END { for (p in seen) printf "pid=%s VmRSS_peak_kB=%d VmHWM_kB=%d VmLck_peak_kB=%d\n", p, m[p, 1], m[p, 2], m[p, 3] }' \
      "$f" | sort > "$f.peak"
  done
}

# pf_cpu_ticks PID: utime+stime of a process in clock ticks (100 per second).
pf_cpu_ticks() {
  local stat
  stat=$(cat "/proc/$1/stat" 2> /dev/null) || { echo 0; return; }
  stat=${stat##*) }
  # shellcheck disable=SC2086
  set -- $stat
  echo $((${12} + ${13}))
}

# pf_start_server NAME LOGFILE COMMAND...: a served process in the
# background; its pid is left in PF_PID.
pf_start_server() {
  local log=$2
  shift 2
  "$@" > "$log" 2>&1 &
  PF_PID=$!
  PF_SERVERS+=("$PF_PID")
}

# pf_wait_ready PID SECONDS CURL_ARGS...: poll until curl succeeds, the
# process exits, or the time runs out. Prints "ready SECONDS", "exited" or
# "timeout". Returns 0 only for ready.
pf_wait_ready() {
  local pid=$1 limit=$2 start i
  shift 2
  start=$(date +%s)
  for ((i = 0; i < limit * 2; i++)); do
    if "$CURL" -fsS --max-time 5 -o /dev/null "$@" 2> /dev/null; then
      echo "ready $(($(date +%s) - start))"
      return 0
    fi
    kill -0 "$pid" 2> /dev/null || { echo exited; return 1; }
    sleep 0.5
  done
  echo timeout
  return 1
}

# pf_stop_server PID: TERM, then KILL.
pf_stop_server() {
  local pid=$1 i
  kill "$pid" 2> /dev/null || return 0
  for ((i = 0; i < 20; i++)); do
    kill -0 "$pid" 2> /dev/null || { wait "$pid" 2> /dev/null; return 0; }
    sleep 0.5
  done
  kill -9 "$pid" 2> /dev/null
  wait "$pid" 2> /dev/null
  return 0
}

# pf_load_choice: PF_PACK, PF_THREADS, PF_EPILOGUE, PF_SMALL_BAND and
# PF_HOST_KERNELS from the sweep's choice file; the compiled defaults of the
# provider otherwise.
pf_load_choice() {
  PF_PACK=3x4x8 PF_THREADS=8 PF_EPILOGUE=1 PF_SMALL_BAND=0 PF_HOST_KERNELS=reference
  # shellcheck disable=SC1090
  [ -r "$CHOICE_FILE" ] && . "$CHOICE_FILE"
  return 0
}

# pf_flags: the probe and eval flags of the choice, into PF_FLAGS.
pf_flags() {
  PF_FLAGS=(--pack "$PF_PACK" --threads "$PF_THREADS" --small-band-max-tokens "$PF_SMALL_BAND"
    --host-kernels "$PF_HOST_KERNELS")
  if [ "$PF_EPILOGUE" = 0 ]; then PF_FLAGS+=(--no-epilogue); fi
}

# pf_finish: exit handler. Stops samplers and servers, saves the kernel's
# amdxdna and amdgpu lines of this payload's time span, closes steps.txt,
# exits with the first failing step's rc.
pf_finish() {
  local pid
  trap - EXIT
  for pid in "${PF_SERVERS[@]}"; do pf_stop_server "$pid"; done
  for pid in "${PF_BG[@]}"; do kill "$pid" 2> /dev/null; done
  wait 2> /dev/null
  {
    journalctl -k --since "$PF_SINCE" --no-pager 2> /dev/null ||
      dmesg 2> /dev/null
  } | grep -Ei 'amdxdna|amdgpu' > "$OUT/kernel-span.txt"
  pf_peaks "$OUT"/*mem*.tsv
  echo "total seconds=$(pf_elapsed) kernel_lines=$(wc -l < "$OUT/kernel-span.txt")" >> "$OUT/steps.txt"
  exit "$PF_FIRST_RC"
}
