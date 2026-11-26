#!/bin/bash
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../../devel/setup.bash"
set -u
ONLY=${1:-}
OUT=${2:-$HOME/sweep_raycast_motions}
GUI=${GUI:-false}
MODES=${MODES:-instant parts model}
export LIBGL_ALWAYS_SOFTWARE=${LIBGL_ALWAYS_SOFTWARE:-1}

gz=
viz=
roscore > /dev/null &
core=$!
trap 'kill -INT $gz $viz $core 2>/dev/null; wait 2>/dev/null' EXIT
until rostopic list > /dev/null 2>&1; do sleep 1; done
rosparam set use_sim_time true
rviz -d "$HERE/sweep_raycast_motions.rviz" > /dev/null 2>&1 &
viz=$!

for mode in $MODES; do
  echo "== $mode: starting Gazebo"
  while pgrep -x gzserver > /dev/null || pgrep -x gzclient > /dev/null; do sleep 1; done
  gz=
  until rosservice list 2>/dev/null | grep -q /gazebo/spawn_sdf_model; do
    if ! kill -0 $gz 2>/dev/null; then
      roslaunch robot_metrics sweep_raycast_motions.launch test:=false gui:="$GUI" > /dev/null 2>&1 &
      gz=$!
    fi
    sleep 1
  done
  rosrun robot_metrics test_sweep_raycast_motions.py _mode:=$mode _output:="$OUT" \
      ${ONLY:+"_only:=$ONLY"}
  echo "== $mode: closing Gazebo"
  kill -INT $gz
  wait $gz
  gz=
done
echo "== done, clouds in $OUT; Ctrl-C closes RViz"
wait $viz
