# Published campaign data

Fixed-trajectory campaign of 2026-11-24/25 (commit `8818f01`). Each platform
drives the same route, two laps per run (265–267 m), 5 runs per platform.
Run *n* uses Gazebo seed *n* and starts at its own point of the loop
(arc length 0, 26.5, 53.0, 79.5 or 106.0 m). The seeds and start poses are the
same for the three platforms and the three LiDAR conditions, so runs with the
same index follow identical trajectories. No run stalled.

```
results/
  normal_lidar/          instantaneous scans (Gazebo ray sensor as is)
  swept_lidar/           swept scans, no de-skewing (main condition of the paper)
  swept_lidar_deskew/    swept scans, de-skewed by RTAB-Map with wheel-inertial odometry
    campaign_meta.yaml   settings, seeds, commit
    route_mine.yaml      the shared route
    sim_config.yaml      physics, sensors and start poses
    paper_tables/        tables and figures of that condition
    <robot>/run01..run05/
  lidar_conditions/      comparison of the three conditions (Table 7, Fig. 10)
  benches/
    contact_sweep/       contact-parameter sensitivity, 81 combinations (Table 2)
    sweep_bench/         swept model vs sequential ray casting (Table 5, Fig. 4)
```

`<robot>` is `differential`, `tracked` or `rocker_bogie`.

## Per run

| File | Content |
|------|---------|
| `run_meta.yaml` | Seed, distance, ground-truth stream counters, SLAM summary |
| `gt_traj.tum` | Ground truth |
| `est_traj.tum` | Online odometry (`/rtabmap/odom`) |
| `opt_traj.tum` | Optimised RTAB-Map graph |
| `events.csv` | Proximity detections, loop closures, tracking losses |
| `columns.csv` | Column names and units of `metrics.csv` |
| `*.log` | Console logs (Gazebo, navigation, SLAM, export) |

Not included because of their size: `metrics.csv`, `gt_highrate.csv` and
`rtabmap.db` (about 450 MB per run). Re-running the campaign regenerates them.

## Paper numbers

| Paper | File |
|-------|------|
| Table 7, Fig. 10 | `lidar_conditions/lidar_conditions.txt`, `lidar_conditions_per_run.csv` |
| Tables 8–9, Section 4 | `swept_lidar/paper_tables/results_section_numbers.txt`, `summary_mean_std.csv`, `per_run_metrics.csv` |
| Table 2 | `benches/contact_sweep/sweep.txt` (one `table.txt` per combination) |
| Table 5, Fig. 4 | `benches/sweep_bench/<robot>/compare.txt` |

The contact bench keeps the per-combination summaries (`*.json`, `table.txt`,
figures) but not the 1 kHz CSVs (2 GB). The sweep bench keeps `compare.txt` and
the figures but not `sweep_robot.npz` (150 MB per platform, above the GitHub
file limit) or the 15 MB `sweep_clouds.eps`.

## Reproduce

```bash
source ~/journal_comparison/devel/setup.bash

# campaign, one call per LiDAR condition
rosrun robot_metrics run_campaign.sh --fixed-trajectory --lidar normal --laps 2 --runs 5 --output ~/metrics_VF_rays
rosrun robot_metrics run_campaign.sh --fixed-trajectory --lidar swept  --laps 2 --runs 5 --output ~/metrics_VF_rays
rosrun robot_metrics run_campaign.sh --fixed-trajectory --lidar swept --deskew --laps 2 --runs 5 --output ~/metrics_VF_rays

# comparison of the three conditions
python3 src/robot_metrics/scripts/compare_lidar_conditions.py --results ~/metrics_VF_rays/fixed_trajectory

# contact bench: 3 x mu1, 3 x mu2, 3 x kp, 3 x kd; 20 s at rest, 20 s at 0.5 m/s
src/robot_metrics/test/vibration_bench.sh ~/vibration_bench/contact_sweep 0.5 20 20 \
    "0.5 0.75 1.0" "100000.0 1000000.0 10000000.0" "0.1 1.0 10.0" "0.75 1.0 1.25"

# swept model vs sequential ray casting
src/robot_metrics/test/sweep_robot_bench.sh ~/sweep_LIDAR_robot_bench
python3 src/robot_metrics/test/sweep_robot_bench.py compare ~/sweep_LIDAR_robot_bench/*/sweep_robot.npz
```

To rebuild only `paper_tables/` from data on disk, add `--analyze-only` to the
campaign call of that condition.

## Notes

- The online ATE (`est_traj.tum`) and the optimised-graph ATE (`opt_traj.tum`)
  differ by more than ten times; only the online odometry shows the platform
  differences.
- No visual loop closure was accepted in any run; the graph uses LiDAR
  proximity detections only, 30–41 % of them during the first lap.
- Ground truth and odometry are paired at acquisition time (`gazebo_ros_p3d`
  stamps and the odometry header stamp), see `run_meta.yaml`.
