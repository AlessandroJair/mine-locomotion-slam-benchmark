#!/usr/bin/env bash
set -u -o pipefail

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PKG_DIR="$( dirname "$SCRIPT_DIR" )"
SRC_DIR="$( dirname "$PKG_DIR" )"
WS_DIR="$( dirname "$SRC_DIR" )"

ROBOTS="differential tracked rocker_bogie"
RUNS=3
FIRST_RUN=1
DURATION=1200          # hard cap per run, seconds
SETTLE=25              # seconds for Gazebo, controllers and SLAM to come up
OUTPUT_DIR="${HOME}/metrics_output"
DRY_RUN=0
GUI=false
SKIP_PARITY=0
SEED_BASE=0
FIXED_TRAJ=0
LIDAR=normal
DESKEW=0
LAPS=1
ANALYZE_ONLY=0
MAX_RETRIES=2
ATTEMPT=1

FOLLOW_MAX_VEL_X=""
FOLLOW_K_XTE=""
TARGET_RTF=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --robots)   ROBOTS="$2"; shift 2 ;;
    --runs)     RUNS="$2"; shift 2 ;;
    --first-run) FIRST_RUN="$2"; shift 2 ;;
    --duration) DURATION="$2"; shift 2 ;;
    --output)   OUTPUT_DIR="$2"; shift 2 ;;
    --seed-base) SEED_BASE="$2"; shift 2 ;;
    --gui)      GUI=true; shift ;;
    --dry-run)  DRY_RUN=1; shift ;;
    --skip-parity) SKIP_PARITY=1; shift ;;
    --fixed-trajectory) FIXED_TRAJ=1; shift ;;
    --lidar)    LIDAR="$2"; shift 2 ;;
    --laps)     LAPS="$2"; shift 2 ;;
    --max-vel-x) FOLLOW_MAX_VEL_X="$2"; shift 2 ;;
    --k-xte)     FOLLOW_K_XTE="$2"; shift 2 ;;
    --rtf)       TARGET_RTF="$2"; shift 2 ;;
    --max-retries) MAX_RETRIES="$2"; shift 2 ;;
    --analyze-only) ANALYZE_ONLY=1; shift ;;
    --deskew)   DESKEW=1; shift ;;
    -h|--help)  sed -n '2,43p' "$0"; exit 0 ;;
    *) echo "unknown option: $1"; exit 2 ;;
  esac
done

FOLLOW_OVERRIDES=()
FOLLOW_NOTE="none"
if [[ -n "${FOLLOW_MAX_VEL_X}" ]]; then
  FOLLOW_OVERRIDES+=("max_vel_x:=${FOLLOW_MAX_VEL_X}")
  FOLLOW_NOTE="max_vel_x=${FOLLOW_MAX_VEL_X}"
fi
if [[ -n "${FOLLOW_K_XTE}" ]]; then
  FOLLOW_OVERRIDES+=("k_xte:=${FOLLOW_K_XTE}")
  if [[ "${FOLLOW_NOTE}" == "none" ]]; then FOLLOW_NOTE=""; else FOLLOW_NOTE="${FOLLOW_NOTE} "; fi
  FOLLOW_NOTE="${FOLLOW_NOTE}k_xte=${FOLLOW_K_XTE}"
fi
if [[ -n "${TARGET_RTF}" ]]; then
  if [[ "${FOLLOW_NOTE}" == "none" ]]; then FOLLOW_NOTE=""; else FOLLOW_NOTE="${FOLLOW_NOTE} "; fi
  FOLLOW_NOTE="${FOLLOW_NOTE}rtf=${TARGET_RTF}"
fi
if [[ ${#FOLLOW_OVERRIDES[@]} -gt 0 && $FIXED_TRAJ -eq 0 ]]; then
  echo "--max-vel-x and --k-xte only apply with --fixed-trajectory" >&2
  exit 2
fi

if [[ "$LIDAR" != "normal" && "$LIDAR" != "swept" ]]; then
  echo "--lidar only accepts 'normal' or 'swept', not '${LIDAR}'" >&2
  exit 2
fi

if [[ $FIXED_TRAJ -eq 1 ]]; then
  OUTPUT_DIR="${OUTPUT_DIR}/fixed_trajectory"
fi
if [[ "$LIDAR" == "swept" ]]; then
  OUTPUT_DIR="${OUTPUT_DIR}/swept_lidar"
  [[ $DESKEW -eq 1 ]] && OUTPUT_DIR="${OUTPUT_DIR}_deskew"
elif [[ $DESKEW -eq 1 ]]; then
  echo "WARNING: --deskew with --lidar normal: the instantaneous cloud has no time channel, nothing to correct" >&2
  OUTPUT_DIR="${OUTPUT_DIR}/normal_lidar_deskew"
else
  OUTPUT_DIR="${OUTPUT_DIR}/normal_lidar"
fi
DESKEW_ARG=$([[ $DESKEW -eq 1 ]] && echo true || echo false)

world_launch() {
  case "$1" in
    differential) echo "differential lcmine_husky_world.launch" ;;
    tracked)      echo "gazebo_continuous_track_example lcmine_two_track_world.launch" ;;
    rocker_bogie) echo "rocker_bogie lcmine_rocker_bogie_world.launch" ;;
  esac
}
nav_pkg() {
  case "$1" in
    differential) echo "differential" ;;
    tracked)      echo "gazebo_continuous_track_example" ;;
    rocker_bogie) echo "rocker_bogie" ;;
  esac
}
gt_model() {
  case "$1" in
    differential) echo "differential" ;;
    tracked)      echo "two_track_robot" ;;
    rocker_bogie) echo "rocker_bogie" ;;
  esac
}
cmd_topic() {
  case "$1" in
    differential) echo "/husky/cmd_vel" ;;
    tracked)      echo "/example_two_track/cmd_vel" ;;
    rocker_bogie) echo "/rocker_bogie/cmd_vel" ;;
  esac
}

display_name() {
  case "$1" in
    differential) echo "Differential" ;;
    tracked)      echo "Tracked" ;;
    rocker_bogie) echo "Rocker–bogie" ;;
    *)            echo "$1" ;;
  esac
}
wheel_links() {
  case "$1" in
    rocker_bogie) echo "Rueda_6_1,Rueda_4_1,Rueda_2_1,Rueda_1_1,Rueda_3_1,Rueda_5_1" ;;
    *)            echo "" ;;
  esac
}
suspension_joints() {
  case "$1" in
    rocker_bogie) echo "rocker_pivot_left,rocker_pivot_right,rev_3,rev_4,rev_5,rev_6,rev_7,rev_8" ;;
    *)            echo "" ;;
  esac
}
velocity_joints() {
  case "$1" in
    rocker_bogie) echo "rev_9,rev_10,rev_11,rev_12,rev_13,rev_14" ;;
    differential) echo "front_left_joint,front_right_joint,back_left_joint,back_right_joint" ;;
    *)            echo "" ;;
  esac
}
joint_states_topic() {
  case "$1" in
    differential) echo "/husky/joint_states" ;;
    *)            echo "/rocker_bogie/joint_states" ;;
  esac
}
spawn_yaw() {
  case "$1" in
    rocker_bogie) echo "0.0" ;;
    *)            echo "0.0" ;;
  esac
}

base_yaw_offset() {
  case "$1" in
    rocker_bogie) echo "0.0" ;;
    *)            echo "0.0" ;;
  esac
}

start_pose() {
  python3 -c '
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))["start_poses"]
e = c[(int(sys.argv[3]) - 1) % len(c)]
if "x" not in e:
    print(e["s_m"])
else:
    r = e[sys.argv[2]]
    print(e["s_m"], e["x"], e["y"], r["z"], r["roll"], r["pitch"], e["yaw_rad"])
' "${PKG_DIR}/config/sim_config.yaml" "$1" "$2"
}

log()  { echo -e "\033[1;34m[campaign]\033[0m $*"; }
warn() { echo -e "\033[1;33m[campaign]\033[0m $*"; }
err()  { echo -e "\033[1;31m[campaign]\033[0m $*" >&2; }

if [[ -f "${WS_DIR}/devel/setup.bash" ]]; then
  # shellcheck disable=SC1091
  source "${WS_DIR}/devel/setup.bash"
else
  err "no devel/setup.bash in ${WS_DIR}; build the workspace first (catkin_make)"
  exit 1
fi

log "workspace : ${WS_DIR}"
log "output    : ${OUTPUT_DIR}"
log "robots    : ${ROBOTS}"
log "runs each : ${RUNS}"
echo

log "Checking simulation parity..."
PARITY_OK=1
if ! python3 "${SCRIPT_DIR}/check_sim_parity.py" --src "${SRC_DIR}"; then
  PARITY_OK=0
  if [[ $SKIP_PARITY -eq 0 ]]; then
    err "parity check FAILED - the platforms are not running identical"
    err "conditions. Fix that before collecting data for the paper."
    err "To drive one platform anyway for debugging: --skip-parity"
    exit 1
  fi
  warn "================================================================"
  warn "PARITY CHECK FAILED AND WAS BYPASSED WITH --skip-parity."
  warn "This campaign is a DEBUGGING artefact. Its numbers are NOT"
  warn "comparable between platforms and MUST NOT reach the paper."
  warn "Every run_meta.yaml it writes says paper_usable: false."
  warn "================================================================"
  sleep 3
fi
echo

log "Checking the waypoint files match the shared route..."
if ! python3 "${SCRIPT_DIR}/generate_waypoints.py" --src "${SRC_DIR}" --check; then
  err "waypoint files are stale. Run generate_waypoints.py, or if a file was"
  err "hand-edited, move the change into config/route_mine.yaml."
  exit 1
fi
echo

mkdir -p "${OUTPUT_DIR}"
[[ $ANALYZE_ONLY -eq 1 || $DRY_RUN -eq 1 ]] || {
  echo "campaign_started: $(date -Is)"
  echo "control_mode: $([[ $FIXED_TRAJ -eq 1 ]] \
        && echo 'fixed_trajectory (ground-truth pursuit, SLAM observes only)' \
        || echo 'autonomous (move_base navigating on the SLAM estimate)')"
  echo "git_commit: $(git -C "${SRC_DIR}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "robots: ${ROBOTS}"
  echo "runs_per_robot: ${RUNS}"
  echo "duration_cap_s: ${DURATION}"
  echo "seed_base: ${SEED_BASE}"
  echo "seed_rule: 'gazebo_seed = seed_base + run_id'"
  echo "follower_overrides: ${FOLLOW_NOTE}"
  echo "lidar: $([[ "$LIDAR" == "swept" ]] \
        && echo 'swept (sweep distortion applied by formula to the instantaneous cloud)' \
        || echo 'normal (instantaneous gpu_ray: no intra-sweep distortion)')"
  echo "laps: ${LAPS}"
  echo "deskew: ${DESKEW_ARG}"
  echo "parity_check_passed: $([[ $PARITY_OK -eq 1 ]] && echo true || echo false)"
  echo "paper_usable: $([[ $PARITY_OK -eq 1 && ${#FOLLOW_OVERRIDES[@]} -eq 0 && -z "${TARGET_RTF}" ]] && echo true || echo false)"
} > "${OUTPUT_DIR}/campaign_meta.yaml"
if [[ $DRY_RUN -eq 0 ]]; then
  cp "${PKG_DIR}/config/sim_config.yaml" "${OUTPUT_DIR}/" 2>/dev/null || true
  cp "${PKG_DIR}/config/route_mine.yaml" "${OUTPUT_DIR}/" 2>/dev/null || true
fi

cleanup() {
  pkill -INT -f rtabmap >/dev/null 2>&1
  local waited=0
  while pgrep -f rtabmap >/dev/null 2>&1 && [[ ${waited} -lt 60 ]]; do
    sleep 2
    waited=$(( waited + 2 ))
  done
  if pgrep -f rtabmap >/dev/null 2>&1; then
    warn "  rtabmap did not close its database in ${waited}s; forcing it"
    pkill -f rtabmap >/dev/null 2>&1
  fi

  pkill -f gzserver    >/dev/null 2>&1
  pkill -f gzclient     >/dev/null 2>&1
  pkill -f roslaunch    >/dev/null 2>&1
  pkill -f rosmaster    >/dev/null 2>&1
  sleep 5
}
trap 'echo; warn "interrupted"; cleanup; exit 130' INT TERM

run_one() {
  local robot="$1" run_id="$2"
  read -r wpkg wlaunch <<< "$(world_launch "$robot")"
  local npkg
  npkg="$(nav_pkg "$robot")"
  local run_dir="${OUTPUT_DIR}/${robot}/run$(printf '%02d' "$run_id")"

  log "=== ${robot} run ${run_id}/${RUNS} -> ${run_dir}"

  local seed=$(( SEED_BASE + run_id ))

  local sp start_s spawn_args=() follow_start=() viz_yaw
  viz_yaw="$(spawn_yaw "$robot")"
  read -r -a sp <<< "$(start_pose "$robot" "$run_id")"
  start_s="${sp[0]:-0.0}"
  [[ $FIXED_TRAJ -eq 1 ]] || { sp=(); start_s=0.0; }
  if [[ ${#sp[@]} -eq 7 ]]; then
    viz_yaw="${sp[6]}"
    spawn_args=("spawn_x:=${sp[1]}" "spawn_y:=${sp[2]}" "spawn_z:=${sp[3]}"
                "spawn_R:=${sp[4]}" "spawn_P:=${sp[5]}" "spawn_Y:=${sp[6]}")
    follow_start=("start_s:=${start_s}" "spawn_x:=${sp[1]}" "spawn_y:=${sp[2]}")
  fi

  if [[ $DRY_RUN -eq 1 ]]; then
    echo "    roslaunch ${wpkg} ${wlaunch} gui:=${GUI} seed:=${seed} lidar:=${LIDAR} ${spawn_args[*]-}"
    [[ -n "${TARGET_RTF}" ]] && echo "    python3 ${PKG_DIR}/scripts/set_rtf.py ${TARGET_RTF}"
    echo "    roslaunch ${npkg} rtabmap_3d_slam.launch world:=false deskew:=${DESKEW_ARG}"
    if [[ $FIXED_TRAJ -eq 1 ]]; then
      echo "    roslaunch robot_metrics trajectory_follow.launch" \
           "model_name:=$(gt_model "$robot") cmd_vel_topic:=$(cmd_topic "$robot")" \
           "run_id:=${run_id} ${follow_start[*]-} ${FOLLOW_OVERRIDES[*]-}" \
           "  [no move_base: SLAM observes only]"
    else
      echo "    roslaunch ${npkg} waypoint_navigation.launch run_id:=${run_id}"
    fi
    return 0
  fi

  if [[ ${run_id} -eq 1 && ${ATTEMPT} -eq 1 ]]; then
    local old_dirs
    old_dirs=$(ls -d "${OUTPUT_DIR}/${robot}"/* 2>/dev/null | wc -l)
    if [[ ${old_dirs} -gt 0 ]]; then
      warn "  clearing ${OUTPUT_DIR}/${robot} (${old_dirs} directory(ies) from a previous campaign)"
      rm -rf "${OUTPUT_DIR:?}/${robot:?}"
    fi
  fi

  cleanup

  rm -rf "${run_dir}"
  mkdir -p "${run_dir}"

  {
    echo "robot: ${robot}"
    echo "run_id: ${run_id}"
    echo "gazebo_seed: ${seed}"
    echo "steering: $(grep -oP '<arg name="steering" default="\K[^"]+' "$(rospack find "${wpkg}")/launch/${wlaunch}" 2>/dev/null || echo none)"
    echo "start_s_m: ${start_s}"
    echo "spawn: '${spawn_args[*]-launch defaults}'"
    echo "lidar: ${LIDAR}"
    echo "deskew: ${DESKEW_ARG}"
    echo "follower_overrides: ${FOLLOW_NOTE}"
    echo "started: $(date -Is)"
    echo "parity_check_passed: $([[ $PARITY_OK -eq 1 ]] && echo true || echo false)"
    echo "paper_usable: $([[ $PARITY_OK -eq 1 && ${#FOLLOW_OVERRIDES[@]} -eq 0 && -z "${TARGET_RTF}" ]] && echo true || echo false)"
    echo "attempt: ${ATTEMPT}"
  } > "${run_dir}/run_meta.yaml"

  roslaunch "${wpkg}" "${wlaunch}" gui:="${GUI}" paused:=false \
      seed:="${seed}" lidar:="${LIDAR}" "${spawn_args[@]}" \
      > "${run_dir}/gazebo.log" 2>&1 &
  local world_pid=$!
  sleep "${SETTLE}"

  if ! rostopic list >/dev/null 2>&1; then
    err "  ROS master never came up; see ${run_dir}/gazebo.log"
    cleanup
    return 1
  fi

  if [[ -n "${TARGET_RTF}" ]]; then
    if ! python3 "${PKG_DIR}/scripts/set_rtf.py" "${TARGET_RTF}" > "${run_dir}/set_rtf.log" 2>&1; then
      err "  could not set the RTF ceiling to ${TARGET_RTF}; see ${run_dir}/set_rtf.log"
      cleanup
      return 1
    fi
    log "  RTF ceiling set to ${TARGET_RTF}"
  fi

  roslaunch "${npkg}" rtabmap_3d_slam.launch world:=false deskew:="${DESKEW_ARG}" \
      > "${run_dir}/slam.log" 2>&1 &
  sleep 10

  local rc
  if [[ $FIXED_TRAJ -eq 1 ]]; then
    timeout --signal=INT --kill-after=45 "${DURATION}" \
        roslaunch robot_metrics trajectory_follow.launch \
        model_name:="$(gt_model "$robot")" \
        robot_name:="${robot}" \
        cmd_vel_topic:="$(cmd_topic "$robot")" \
        wheel_links:="$(wheel_links "$robot")" \
        suspension_joints:="$(suspension_joints "$robot")" \
        velocity_joints:="$(velocity_joints "$robot")"         effort_joints:="$(velocity_joints "$robot")" \
        suspension_topic:="$(joint_states_topic "$robot")" \
        spawn_yaw:="${viz_yaw}" \
        base_yaw_offset:="$(base_yaw_offset "$robot")" \
        laps:="${LAPS}" \
        "${follow_start[@]}" \
        run_id:="${run_id}" use_rviz:="${GUI}" \
        output_dir:="${OUTPUT_DIR}" \
        use_run_guard:=true \
        guard_trip_file:="${run_dir}/guard_trip.yaml" \
        "${FOLLOW_OVERRIDES[@]}" \
        > "${run_dir}/navigation.log" 2>&1
    rc=$?
  else
    timeout --signal=INT --kill-after=45 "${DURATION}" \
        roslaunch "${npkg}" waypoint_navigation.launch \
        run_id:="${run_id}" use_rviz:="${GUI}" \
        output_dir:="${OUTPUT_DIR}" \
        > "${run_dir}/navigation.log" 2>&1
    rc=$?
  fi
  if [[ $rc -eq 124 || $rc -eq 137 ]]; then
    warn "  hit the ${DURATION}s cap; the run is kept but flagged"
    echo "timed_out: true" >> "${run_dir}/run_meta.yaml"
  fi

  sleep 8
  cleanup

  if [[ -f "${HOME}/.ros/rtabmap_3d.db" ]]; then
    cp "${HOME}/.ros/rtabmap_3d.db" "${run_dir}/rtabmap.db"
    rtabmap-export --poses --poses_format 10 \
        --output_dir "${run_dir}" --output opt_traj \
        "${run_dir}/rtabmap.db" > "${run_dir}/export.log" 2>&1
    local produced
    produced=$(ls -t "${run_dir}"/opt_traj*.txt 2>/dev/null | head -1)
    if [[ -n "${produced}" ]]; then
      mv "${produced}" "${run_dir}/opt_traj.tum"
      log "  optimised graph: $(wc -l < "${run_dir}/opt_traj.tum") poses"
    else
      warn "  could not export the optimised poses; see ${run_dir}/export.log"
    fi
  else
    warn "  no rtabmap database to preserve"
  fi

  if [[ -f "${run_dir}/guard_trip.yaml" ]]; then
    err "  run aborted: $(sed -n 's/^reason: //p' "${run_dir}/guard_trip.yaml")"
    sed -n 's/^detail: //p' "${run_dir}/guard_trip.yaml" | sed 's/^/    /'
    sed -i 's/^paper_usable: .*/paper_usable: false/' "${run_dir}/run_meta.yaml"
    {
      echo "aborted: true"
      echo "aborted_reason: $(sed -n 's/^reason: //p' "${run_dir}/guard_trip.yaml")"
      echo "aborted_declared_by: $(sed -n 's/^declared_by: //p' "${run_dir}/guard_trip.yaml" || echo run_guard)"
    } >> "${run_dir}/run_meta.yaml"
    return 2
  fi

  if [[ -f "${run_dir}/metrics.csv" ]]; then
    local n
    n=$(( $(wc -l < "${run_dir}/metrics.csv") - 1 ))
    log "  OK: ${n} samples logged"
    return 0
  fi
  err "  no metrics.csv was written; see ${run_dir}/navigation.log"
  return 1
}

FAILED=""
RETRIED=""
for robot in $([[ $ANALYZE_ONLY -eq 1 ]] || echo "${ROBOTS}"); do
  for run_id in $(seq "${FIRST_RUN}" "${RUNS}"); do
    ATTEMPT=1
    run_dir_top="${OUTPUT_DIR}/${robot}/run$(printf '%02d' "${run_id}")"
    while : ; do
      rc=0
      run_one "${robot}" "${run_id}" || rc=$?
      [[ $rc -eq 2 ]] || break
      if [[ ${ATTEMPT} -gt ${MAX_RETRIES} ]]; then
        err "  ${robot} run ${run_id}: aborted ${ATTEMPT} time(s), giving up"
        break
      fi
      rm -rf "${run_dir_top:?}"
      RETRIED="${RETRIED} ${robot}/run${run_id}"
      ATTEMPT=$(( ATTEMPT + 1 ))
      warn "  retrying ${robot} run ${run_id} - attempt ${ATTEMPT} of $(( MAX_RETRIES + 1 ))"
    done
    if [[ $rc -ne 0 ]]; then
      FAILED="${FAILED} ${robot}/run${run_id}"
    fi
  done
done

echo
if [[ -n "${RETRIED}" ]]; then
  warn "runs repeated by the guard (wedged or tipped):${RETRIED}"
  warn "the aborted attempts were deleted."
fi

if [[ -n "${FAILED}" ]]; then
  warn "runs that produced no data:${FAILED}"
  warn "the aggregate will use whatever did succeed, but a platform with"
  warn "fewer than 3 runs has no meaningful standard deviation."
fi

if [[ $DRY_RUN -eq 1 ]]; then
  log "dry run complete"
  exit 0
fi

log "Aggregating..."
python3 "${SCRIPT_DIR}/aggregate_runs.py" \
    --results "${OUTPUT_DIR}" \
    --output_dir "${OUTPUT_DIR}/paper_tables"

log "Extracting model specifications..."
python3 "${SCRIPT_DIR}/extract_robot_specs.py" --src "${SRC_DIR}" \
    --output_dir "${OUTPUT_DIR}/paper_tables"
python3 "${SCRIPT_DIR}/extract_sensor_poses.py" --src "${SRC_DIR}" \
    --output_dir "${OUTPUT_DIR}/paper_tables" --standardize

log "Wheel-contact figure (Rocker-Bogie run 1)..."
if [[ -f "${OUTPUT_DIR}/rocker_bogie/run01/metrics.csv" ]]; then
  python3 "${SCRIPT_DIR}/plot_wheel_contact.py" \
      --run "${OUTPUT_DIR}/rocker_bogie/run01" \
      --output_dir "${OUTPUT_DIR}/paper_tables" || true
fi

log "Per-run figures (run01 of each platform)..."
AM_FILES=()
AM_NAMES=()
for robot in $ROBOTS; do
  am_csv="${OUTPUT_DIR}/${robot}/run01/metrics.csv"
  if [[ -f "${am_csv}" ]]; then
    AM_FILES+=("${am_csv}")
    AM_NAMES+=("$(display_name "${robot}")")
  fi
done
if [[ ${#AM_FILES[@]} -gt 0 ]]; then
  python3 "${SCRIPT_DIR}/analyze_metrics.py" \
      --files "${AM_FILES[@]}" \
      --names "${AM_NAMES[@]}" \
      --output_dir "${OUTPUT_DIR}/paper_tables" || true
else
  warn "no run01 metrics.csv anywhere; skipping the per-run figures"
fi

log "Agitation against SLAM heading error..."
python3 "${SCRIPT_DIR}/plot_agitation_heading.py" \
    --results "${OUTPUT_DIR}" \
    --output_dir "${OUTPUT_DIR}/paper_tables" || true

log "Mean instantaneous ATE against attitude and vibration..."
python3 "${SCRIPT_DIR}/plot_ate_vs_attitude.py" \
    --results "${OUTPUT_DIR}" \
    --output_dir "${OUTPUT_DIR}/paper_tables" || true

if [[ $FIXED_TRAJ -eq 1 ]]; then
  log "Position-matched agitation vs heading error..."
  python3 "${SCRIPT_DIR}/plot_position_matched.py" \
      --results "${OUTPUT_DIR}" \
      --output_dir "${OUTPUT_DIR}/paper_tables" \
      --path "${SRC_DIR}/robot_metrics/config/reference_path_mine.yaml" || true
fi

log "Results-section figures (step crossing, attitude, trajectories)..."
python3 "${SCRIPT_DIR}/plot_results_section.py" \
    --results "${OUTPUT_DIR}" \
    --output_dir "${OUTPUT_DIR}/paper_tables" \
    --config "${SRC_DIR}/robot_metrics/config/sim_config.yaml" \
    2>&1 | tee "${OUTPUT_DIR}/paper_tables/results_section_numbers.txt" || true

echo
log "Campaign complete. Every table and figure: ${OUTPUT_DIR}/paper_tables"
log "  tables over the repetitions ... table_*.txt, summary_mean_std.csv"
log "  per-run figures ............. trajectory_comparison, ate_over_time,"
log "                                gt_vs_estimated_trajectory, and the rest"
log "  agitation vs heading ........ agitation_vs_heading.{png,eps}"
log "  results section ............. dynamic_profiles_step, attitude_distribution,"
log "                                trajectories_gt_vs_slam; the scalars the"
log "                                text quotes in results_section_numbers.txt"
if [[ $FIXED_TRAJ -eq 1 ]]; then
  log "  position-matched ............ position_matched.{png,eps}"
fi
log "Still to do by hand: export each RTAB-Map database and score the maps,"
log "  rosrun rtabmap_ros rtabmap-export --cloud map.pcd ~/.ros/rtabmap.db"
log "  python3 ${SCRIPT_DIR}/map_vs_groundtruth.py --map map.pcd \\"
log "      --run ${OUTPUT_DIR}/<robot>/run01 --output_dir ${OUTPUT_DIR}/paper_tables"
