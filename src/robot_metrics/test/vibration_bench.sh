#!/bin/bash
set -u
OUT=${1:-$HOME/vibration_bench/$(date +%Y%m%d_%H%M%S)}
V=${2:-0.5}
REST=${3:-20}
DRIVE=${4:-20}
MU2S=${5:-0.75}
KPS=${6:-1000000.0}
KDS=${7:-1.0}
MU1S=${8:-1.0}
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$(cd "$HERE/../.." && pwd)
mkdir -p "$OUT"

declare -A LAUNCH=(
  [differential]="differential lcmine_husky_world.launch"
  [rocker_bogie]="rocker_bogie lcmine_rocker_bogie_world.launch"
  [tracked]="gazebo_continuous_track_example lcmine_two_track_world.launch"
)
CONTACT=(
  "$SRC/differential/model/differential/model.sdf"
  "$SRC/rocker_bogie/urdf/rocker_bogie.gazebo"
  "$SRC/tracked/gazebo_continuous_track_example/model/two_track_robot/model.sdf"
)

BAK=$(mktemp -d)
for f in "${CONTACT[@]}"; do cp -p "$f" "$BAK/$(echo "$f" | md5sum | cut -c1-8)"; done
restore() {
  for f in "${CONTACT[@]}"; do cp -p "$BAK/$(echo "$f" | md5sum | cut -c1-8)" "$f"; done
}
trap restore EXIT
trap 'exit 130' INT TERM

for mu1 in $MU1S; do
for mu2 in $MU2S; do
for kp in $KPS; do
for kd in $KDS; do
  restore
  LON=$mu1 LAT=$mu2 perl -0pi \
      -e 's#<mu1>0.75</mu1>(\s*)<mu2>1.0</mu2>#<mu1>$ENV{LAT}</mu1>$1<mu2>$ENV{LON}</mu2>#g;' \
      -e 's#<mu>0.75</mu>(\s*)<mu2>1.0</mu2>#<mu>$ENV{LAT}</mu>$1<mu2>$ENV{LON}</mu2>#g;' \
      -e 's#<mu>1.0</mu>(\s*)<mu2>0.75</mu2>#<mu>$ENV{LON}</mu>$1<mu2>$ENV{LAT}</mu2>#g' \
      "${CONTACT[@]}"
  sed -i -e "s#<kp>1000000.0</kp>#<kp>$kp</kp>#g" \
         -e "s#<kd>1.0</kd>#<kd>$kd</kd>#g" "${CONTACT[@]}"
  D="$OUT/mu1_${mu1}_mu2_${mu2}_kp_${kp}_kd_${kd}"
  mkdir -p "$D"
  for r in differential rocker_bogie tracked; do
    echo "== mu1=$mu1 mu2=$mu2 kp=$kp kd=$kd $r"
    # shellcheck disable=SC2086
    roslaunch ${LAUNCH[$r]} gui:=false paused:=false seed:=1 \
        > "$D/$r.gazebo.log" 2>&1 &
    pid=$!
    python3 "$HERE/vibration_bench.py" run --robot "$r" --out "$D" \
        --v "$V" --rest "$REST" --drive "$DRIVE"
    kill -INT "$pid" 2>/dev/null
    wait "$pid" 2>/dev/null
    pkill -f gzserver; pkill -f gzclient; pkill -f roslaunch; pkill -f rosmaster
    sleep 5
  done
  python3 "$HERE/vibration_bench.py" table "$D" | tee "$D/table.txt"
done
done
done
done
restore

python3 "$HERE/vibration_bench.py" sweep "$OUT" | tee "$OUT/sweep.txt"
