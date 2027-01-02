#!/usr/bin/env bash
# Paper B, task B1: re-run the real-data experiments on one code version at full settings.
# Usage: bash scripts/paperB_rerun.sh   (from the repository root)
set -u
LOG=results/paperB_logs
mkdir -p "$LOG"
[ -f "$LOG/code_version.txt" ] || { git rev-parse HEAD > "$LOG/code_version.txt"; git status --porcelain >> "$LOG/code_version.txt"; }
run() {
  name=$1; shift
  if grep -q "end $name rc=0" "$LOG/timing.txt" 2>/dev/null; then echo "skip $name (done)"; return; fi
  start=$(date +%s)
  echo "[$(date -u +%FT%TZ)] start $name $*" | tee -a "$LOG/timing.txt"
  python -m "experiments.$name" "$@" > "$LOG/$name.log" 2>&1
  rc=$?
  echo "[$(date -u +%FT%TZ)] end $name rc=$rc secs=$(( $(date +%s) - start ))" | tee -a "$LOG/timing.txt"
}
run exp47_tampere_recordings --n-seeds 30 --jobs 4
run exp48_recorded_like_hoppers --n-seeds 30 --jobs 4
run exp46_real_phantom3 --workers 4
run exp45_real_mavic3pro --noisy-seeds 30 --workers 4
run exp44_rfuav
run exp49_tampere_literature --n-seeds 30 --net-seeds 3 --jobs 4 --cache results/cache/exp49
