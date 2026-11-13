#!/bin/bash
set -u
OUT=${1:-$HOME/vibration_bench/$(date +%Y%m%d_%H%M%S)}
V=${2:-0.5}
REST=${3:-20}
DRIVE=${4:-20}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"

declare -A LAUNCH=(
  [differential]="differential lcmine_husky_world.launch"
  [rocker_bogie]="rocker_bogie lcmine_rocker_bogie_world.launch"
  [tracked]="gazebo_continuous_track_example lcmine_two_track_world.launch"
)

for r in differential rocker_bogie tracked; do
  echo "== $r"
  # shellcheck disable=SC2086
  roslaunch ${LAUNCH[$r]} gui:=true paused:=false seed:=1 \
      > "$OUT/$r.gazebo.log" 2>&1 &
  pid=$!
  python3 "$HERE/vibration_bench.py" run --robot "$r" --out "$OUT" \
      --v "$V" --rest "$REST" --drive "$DRIVE"
  kill -INT "$pid" 2>/dev/null
  wait "$pid" 2>/dev/null
  pkill -f gzserver; pkill -f gzclient; pkill -f roslaunch; pkill -f rosmaster
  sleep 5
done

python3 "$HERE/vibration_bench.py" table "$OUT" | tee "$OUT/table.txt"
