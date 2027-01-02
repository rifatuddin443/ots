#!/usr/bin/env bash
# Paper B, B1 part 2: datasets fetched from Zenodo (run after scripts/paperB_rerun.sh).
set -u
LOG=results/paperB_logs
while pgrep -f paperB_rerun.sh > /dev/null; do sleep 60; done
run() {
  name=$1; shift
  if grep -q "end $name rc=0" "$LOG/timing.txt" 2>/dev/null; then echo "skip $name (done)"; return; fi
  start=$(date +%s)
  echo "[$(date -u +%FT%TZ)] start $name $*" | tee -a "$LOG/timing.txt"
  python -m "experiments.$name" "$@" > "$LOG/$name.log" 2>&1
  rc=$?
  echo "[$(date -u +%FT%TZ)] end $name rc=$rc secs=$(( $(date +%s) - start ))" | tee -a "$LOG/timing.txt"
}
Z=/home/user/zenodo
run exp50_ble_insectt --data $Z/insectt.zip --workers 4
run exp51_tsch_logatec --data $Z/6tisch_dataset.zip --workers 4 --literature
run exp52_share_rate --data $Z/6tisch_dataset.zip --workers 4
while ! grep -q ALLDONE $Z/dl.log; do sleep 60; done
if [ -s $Z/LoED_LoRaWAN_at_edge_dataset.zip ] && grep -q "ok LoED" $Z/dl.log; then
  run exp53_lorawan_loed --data $Z/LoED_LoRaWAN_at_edge_dataset.zip --workers 4 --literature
  run exp55_leave_one_protocol_out
fi
