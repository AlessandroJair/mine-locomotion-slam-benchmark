# Rocker–bogie vs. differential vs. tracked robots in an underground mine

Simulation study (ROS Noetic, Gazebo 11, RTAB-Map) of how the locomotion system
of a ground robot affects LiDAR odometry in a mine.

| Platform | Description |
|----------|-------------|
| **Differential** | 4-wheel skid-steer, based on the Clearpath Husky |
| **Tracked** | Continuous-track robot |
| **Rocker–bogie** | 6 wheels, passive rocker–bogie suspension, Ackermann steering, one drive loop per side |

All three have the same mass (45 kg), sensors, sensor height, trajectory
follower and speed limit. Each one drives the same closed route through the
mine twice per run, 5 runs per platform from 5 different start poses, under
three LiDAR conditions on identical trajectories: instantaneous scans, swept
scans without de-skewing, and swept scans with de-skewing.

## Main results

Mean ± std over 5 runs (full data in [`results/`](results/)):

| | Condition | Differential | Tracked | Rocker–bogie |
|---|---|---|---|---|
| Per-sweep rot. error [deg] | instantaneous | 0.146 ± 0.003 | 0.155 ± 0.003 | **0.127 ± 0.003** |
| | swept | 0.211 ± 0.002 | 0.306 ± 0.012 | **0.144 ± 0.003** |
| | de-skewed | 0.152 ± 0.002 | 0.195 ± 0.011 | **0.118 ± 0.002** |
| RPE translational [m/m] | swept | 0.0555 ± 0.0008 | 0.0477 ± 0.0009 | 0.0474 ± 0.0003 |
| RPE rotational [deg/m] | swept | 1.093 ± 0.014 | 0.985 ± 0.013 | 0.982 ± 0.009 |
| ATE online, start-aligned [m] | swept | 4.69 ± 0.94 | **3.29 ± 0.34** | 4.43 ± 0.74 |
| ATE online, Umeyama [m] | swept | 2.47 ± 0.17 | 2.01 ± 0.54 | 2.15 ± 0.09 |
| ATE optimised graph [m] | swept | 0.150 ± 0.007 | 0.129 ± 0.002 | 0.155 ± 0.009 |
| Vibration RMS [m/s²] | – | 1.55 ± 0.01 | 3.81 ± 0.84 | **0.82 ± 0.01** |

- The rocker–bogie has the lowest vibration, attitude rates and per-sweep
  odometry error under all three LiDAR conditions.
- The sweep distortion raises the per-sweep rotational error by 13 %
  (rocker–bogie), 44 % (differential) and 97 % (tracked); de-skewing removes
  most of that increase without closing the gap.
- Over the whole mission no platform leads on every metric: the ATE ranking
  depends on the LiDAR condition and on the alignment.
- After pose-graph optimisation all three fall to 0.13–0.16 m.
- The vibration ranking of the tracked robot depends on the contact stiffness
  (`results/benches/contact_sweep`).

## Structure

```
src/
  rocker_bogie/           rocker–bogie robot (URDF, launch, control)
  differential/           differential robot (Husky-based)
  tracked/                tracked robot (gazebo_continuous_track)
  side_drive_controller/  per-side drive loop of the rocker–bogie
  robot_metrics/          logging, campaign script, analysis and benches
results/                  published data, tables and figures
```

## Build

```bash
cd ~/journal_comparison
catkin_make
source devel/setup.bash
```

Requires Ubuntu 20.04, ROS Noetic, Gazebo 11, RTAB-Map and Python 3 with
numpy, pandas, matplotlib and PyYAML.

## Run

```bash
# full campaign (the one in results/), one call per LiDAR condition
rosrun robot_metrics run_campaign.sh --fixed-trajectory --lidar normal --laps 2 --runs 5 --output ~/metrics_VF_rays
rosrun robot_metrics run_campaign.sh --fixed-trajectory --lidar swept  --laps 2 --runs 5 --output ~/metrics_VF_rays
rosrun robot_metrics run_campaign.sh --fixed-trajectory --lidar swept --deskew --laps 2 --runs 5 --output ~/metrics_VF_rays

# comparison of the three conditions
python3 src/robot_metrics/scripts/compare_lidar_conditions.py --results ~/metrics_VF_rays/fixed_trajectory

# only rebuild tables and figures from existing runs
rosrun robot_metrics run_campaign.sh --analyze-only --fixed-trajectory --lidar swept --runs 5 --output ~/metrics_VF_rays
```

See [`results/README.md`](results/README.md) for the benches and the mapping
to the paper, and [`src/robot_metrics/README.md`](src/robot_metrics/README.md)
for the options and outputs.

## License

MIT, see [LICENSE](LICENSE). The `gazebo_continuous_track` plugin and the mine
world models keep their own licences.
