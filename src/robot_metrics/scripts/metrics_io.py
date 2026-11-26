#!/usr/bin/env python3
"""Shared schema and I/O for the robot_metrics CSV files."""

import csv
import os
import sys

METRIC_COLUMNS = [
    ('timestamp', 's', 'ROS sim time (use_sim_time:=true)'),

    ('pitch', 'rad', 'Chassis pitch from IMU orientation'),
    ('roll', 'rad', 'Chassis roll from IMU orientation'),
    ('yaw', 'rad', 'Chassis yaw from IMU orientation'),
    ('accel_x', 'm/s^2', 'IMU linear acceleration, body x'),
    ('accel_y', 'm/s^2', 'IMU linear acceleration, body y'),
    ('accel_z', 'm/s^2', 'IMU linear acceleration, body z (includes g)'),
    ('angular_vel_x', 'rad/s', 'IMU angular velocity, body x'),
    ('angular_vel_y', 'rad/s', 'IMU angular velocity, body y'),
    ('angular_vel_z', 'rad/s', 'IMU angular velocity, body z'),
    ('angular_accel_x', 'rad/s^2', 'd(angular_vel_x)/dt, numerical'),
    ('angular_accel_y', 'rad/s^2', 'd(angular_vel_y)/dt, numerical'),
    ('angular_accel_z', 'rad/s^2', 'd(angular_vel_z)/dt, numerical'),

    ('odom_stamp', 's', 'header stamp of the current odometry estimate '
    '(acquisition time of its sweep)'),
    ('odom_x', 'm', 'SLAM position estimate, x'),
    ('odom_y', 'm', 'SLAM position estimate, y'),
    ('odom_z', 'm', 'SLAM position estimate, z'),
    ('odom_roll', 'rad', 'SLAM orientation estimate, roll'),
    ('odom_pitch', 'rad', 'SLAM orientation estimate, pitch'),
    ('odom_yaw', 'rad', 'SLAM orientation estimate, yaw'),
    ('odom_vx', 'm/s', 'SLAM linear velocity estimate, body x'),
    ('odom_vyaw', 'rad/s', 'SLAM yaw rate estimate'),

    ('cmd_vx', 'm/s', 'Commanded linear velocity'),
    ('cmd_vyaw', 'rad/s', 'Commanded yaw rate'),

    ('gt_x', 'm', 'Gazebo ground-truth position, x (world frame)'),
    ('gt_y', 'm', 'Gazebo ground-truth position, y (world frame)'),
    ('gt_z', 'm', 'Gazebo ground-truth position, z (world frame)'),
    ('gt_roll', 'rad', 'Gazebo ground-truth roll'),
    ('gt_pitch', 'rad', 'Gazebo ground-truth pitch'),
    ('gt_yaw', 'rad', 'Gazebo ground-truth yaw'),
    ('gt_vx', 'm/s', 'Gazebo ground-truth linear velocity, world x'),
    ('gt_vy', 'm/s', 'Gazebo ground-truth linear velocity, world y'),
    ('gt_ax', 'm/s^2', 'Ground-truth proper acceleration, body x (no gravity)'),
    ('gt_ay', 'm/s^2', 'Ground-truth proper acceleration, body y (no gravity)'),
    ('gt_az', 'm/s^2', 'Ground-truth proper acceleration, body z (no gravity)'),
    ('gt_distance', 'm', 'Cumulative ground-truth path length'),

    ('loop_closure_count', '-', 'Cumulative loop closures accepted'),
    ('proximity_detection_count', '-', 'Cumulative proximity detections'),
    ('slam_inliers', '-', 'Visual/ICP inliers of the last odometry update'),
    ('slam_matches', '-', 'Feature matches of the last odometry update'),
    ('slam_icp_inliers_ratio', '-', 'ICP inlier ratio'),
    ('slam_icp_correspondences', '-', 'ICP correspondences'),
    ('slam_processing_time', 's', 'Odometry estimation time'),
    ('tracking_lost', '-', '1 while odometry tracking is lost, else 0'),
    ('tracking_loss_count', '-', 'Cumulative tracking-loss events'),
    ('relocalization_count', '-', 'Cumulative recoveries after a loss'),

    ('tf_correction_magnitude', 'm', 'Per-sample |delta| of the map->odom TF'),
    ('tf_correction_yaw', 'rad', 'Per-sample yaw delta of the map->odom TF'),
]

CONTACT_COLUMN_TEMPLATES = [
    ('contact_{}', '-', 'Wheel {} in contact with the ground (1/0)'),
    ('normal_force_{}', 'N', 'Wheel {} contact normal force magnitude'),
]


def contact_columns(wheel_links):
    """Obtain the name/unit/description tuples for each wheel contact and normal force."""
    cols = []
    for link in wheel_links:
        for name, unit, desc in CONTACT_COLUMN_TEMPLATES:
            cols.append((name.format(link), unit, desc.format(link)))
    return cols


def suspension_columns(joints):
    """Angular position of each passive suspension joint."""
    return [('suspension_{}'.format(j), 'rad',
             'Passive suspension joint {} angle'.format(j)) for j in joints]


def velocity_columns(joints):
    """Angular velocity of each driven joint."""
    return [('velocity_{}'.format(j), 'rad/s',
             'Measured joint velocity at driven joint {}'.format(j))
            for j in joints]


def effort_columns(joints):
    """Effort applied at each driven joint."""
    return [('effort_{}'.format(j), 'N.m',
             'Measured joint effort at driven joint {}'.format(j))
            for j in joints]


def csv_header(columns):
    """['timestamp[s]', 'pitch[rad]', ...]"""
    return ['{}[{}]'.format(name, unit) for name, unit, _ in columns]


def load_gt_highrate(metrics_path):
    """Load the high-rate ground truth from gt_highrate.csv, if it exists."""
    import pandas as pd

    d = os.path.dirname(os.path.abspath(metrics_path))
    p = os.path.join(d, 'gt_highrate.csv')
    if not os.path.isfile(p):
        return None
    df = pd.read_csv(p)
    renamed = {}
    for col in df.columns:
        base, _unit = strip_unit(col)
        renamed[col] = base
    df = df.rename(columns=renamed)
    df.attrs['source'] = p
    return df

def vibration_magnitude(df, tag=''):
    """Obtain the magnitude of the ground-truth proper acceleration vector |gt_a|."""
    import numpy as np

    return np.sqrt(df['gt_ax'].values ** 2 + df['gt_ay'].values ** 2
                   + df['gt_az'].values ** 2)


def vibration_rms(df, tag=''):
    """Obtain the RMS of the ground-truth proper acceleration vector |gt_a|."""
    import numpy as np

    a = vibration_magnitude(df, tag)
    if not np.isfinite(a).any():
        return float('nan')
    return float(np.sqrt(np.mean(a[np.isfinite(a)] ** 2)))


def high_rate_windows(hr, t0, window_s):
    """Agitation and vibration metrics computed in windows of window_s seconds from the high-rate ground truth."""
    import numpy as np

    t = hr['timestamp'].values - t0
    p = hr['gt_pitch'].values
    r = hr['gt_roll'].values
    y = np.unwrap(hr['gt_yaw'].values)
    a = vibration_magnitude(hr, 'gt_highrate.csv')
    if len(t) == 0:
        return {}
    edges = np.arange(0.0, t.max() + window_s, window_s)
    idx = np.digitize(t, edges) - 1
    out = {}
    for k in range(len(edges) - 1):
        m = idx == k
        n = int(m.sum())
        if n < 20:
            continue
        out[round(float(edges[k]), 6)] = (
            float(np.hypot(np.std(p[m]), np.std(r[m]))),
            float(np.sqrt(np.nanmean(a[m] ** 2))),
            n,
            float(np.std(y[m])),
            float(np.std(p[m])),
            float(np.std(r[m])))
    return out


def strip_unit(column_name):
    """'pitch[rad]' -> ('pitch', 'rad');  'pitch' -> ('pitch', '')"""
    if column_name.endswith(']') and '[' in column_name:
        base, unit = column_name.rsplit('[', 1)
        return base.strip(), unit[:-1]
    return column_name.strip(), ''


def load_metrics(path):
    """Read a metrics CSV into a DataFrame with unit-free column names."""
    import pandas as pd

    df = pd.read_csv(path)
    units = {}
    renamed = {}
    for col in df.columns:
        base, unit = strip_unit(col)
        renamed[col] = base
        units[base] = unit
    df = df.rename(columns=renamed)
    df.attrs['units'] = units
    df.attrs['source'] = os.path.abspath(path)
    return df


def unit_of(df, column, default=''):
    return df.attrs.get('units', {}).get(column, default)


def write_units_reference(columns, path):
    """Emit a machine-readable data dictionary next to the CSVs."""
    with open(path, 'w') as f:
        w = csv.writer(f)
        w.writerow(['column', 'unit', 'description'])
        for name, unit, desc in columns:
            w.writerow([name, unit, desc])


TUM_HEADER = ('# timestamp[s] tx[m] ty[m] tz[m] qx[-] qy[-] qz[-] qw[-]\n')


def write_tum(path, rows):
    """Write a TUM trajectory file from a list of rows."""
    with open(path, 'w') as f:
        f.write(TUM_HEADER)
        for r in rows:
            f.write('%.9f %.6f %.6f %.6f %.9f %.9f %.9f %.9f\n' % tuple(r))


def read_tum(path):
    """Read a TUM trajectory file into a numpy array."""
    import numpy as np

    data = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            data.append([float(v) for v in line.split()])
    return np.array(data)
