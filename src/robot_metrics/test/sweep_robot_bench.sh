#!/bin/bash
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../../devel/setup.bash"
set -u
ROOT=${1:-$HOME/sweep_robot_bench}
PLATFORMS=${PLATFORMS:-differential rocker_bogie tracked}
GUI=${GUI:-false}
export LIBGL_ALWAYS_SOFTWARE=${LIBGL_ALWAYS_SOFTWARE:-1}
TWIN=$(python3 "$HERE/sweep_robot_bench.py" twin)

world_launch() {
  case "$1" in
    differential) echo "differential lcmine_husky_world.launch husky" ;;
    rocker_bogie) echo "rocker_bogie lcmine_rocker_bogie_world.launch rocker_bogie" ;;
    tracked)      echo "gazebo_continuous_track_example lcmine_two_track_world.launch example_two_track" ;;
    *)            echo "unknown platform: $1" >&2; exit 2 ;;
  esac
}

gz=
viz=
trap 'kill -INT $viz $gz 2>/dev/null; wait 2>/dev/null' EXIT
for platform in $PLATFORMS; do
  read -r pkg launch prefix < <(world_launch "$platform")
  OUT=$ROOT/$platform
  mkdir -p "$OUT"
  echo "== $platform: starting Gazebo"
  while pgrep -x gzserver > /dev/null || pgrep -x gzclient > /dev/null; do sleep 1; done
  roslaunch "$pkg" "$launch" gui:="$GUI" paused:=false lidar:=swept \
      retopic_args:="$TWIN" gazebo_args:=--lockstep > "$OUT/gazebo.log" 2>&1 &
  gz=$!
  until rosservice list 2>/dev/null | grep -q /gazebo/spawn_sdf_model; do
    kill -0 $gz 2>/dev/null || { echo "Gazebo died, see $OUT/gazebo.log"; exit 1; }
    sleep 1
  done
  rviz -d "$HERE/sweep_robot_bench.rviz" -f "$prefix/velodyne_base_link" > /dev/null 2>&1 &
  viz=$!
  python3 "$HERE/sweep_robot_bench.py" run --platform "$platform" --out "$OUT" "${@:2}"
  echo "== $platform: closing Gazebo, clouds in $OUT/sweep_robot.npz"
  kill -INT $viz $gz 2>/dev/null
  wait $viz $gz 2>/dev/null
  gz=
  viz=
done
echo "== done; compare and plot with: python3 $HERE/sweep_robot_bench.py compare | plot"
