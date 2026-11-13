#!/usr/bin/env python3
"""Vibration bench: each robot at rest and then driving straight, next to its ODE parameters."""
import argparse
import io
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.path.join(HERE, '..', '..'))
CONFIG = os.path.join(HERE, '..', 'config', 'sim_config.yaml')
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))

from metrics_io import vibration_rms               # noqa: E402
import check_sim_parity as csp                     # noqa: E402

ROBOTS = ('differential', 'rocker_bogie', 'tracked')
CMD_VEL = {'differential': '/husky/cmd_vel',
           'rocker_bogie': '/rocker_bogie/cmd_vel',
           'tracked': '/example_two_track/cmd_vel'}
TRACK_SDF = 'tracked/gazebo_continuous_track_example/model/two_track_robot/model.sdf'


def run(a):
    import rospy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from metrics_logger import _rotate_world_to_body

    rows = []

    def cb(m):
        tw, p = m.twist.twist.linear, m.pose.pose
        q = p.orientation
        rows.append((m.header.stamp.to_sec(), tw.x, tw.y, tw.z,
                     q.x, q.y, q.z, q.w,
                     p.position.x, p.position.y, p.position.z))

    rospy.init_node('vibration_bench')
    sub = rospy.Subscriber('/ground_truth/odom', Odometry, cb,
                           queue_size=20000, tcp_nodelay=True)
    pub = rospy.Publisher(CMD_VEL[a.robot], Twist, queue_size=1)
    while not rows and not rospy.is_shutdown():
        rospy.sleep(0.1)

    def hold(duration, v):
        t_end = rows[-1][0] + duration
        rate = rospy.Rate(20)
        tw = Twist()
        tw.linear.x = v
        while not rospy.is_shutdown() and rows[-1][0] < t_end:
            pub.publish(tw)
            rate.sleep()
        return rows[-1][0]

    t_rest = hold(a.settle, 0.0)
    t_drive = hold(a.rest, 0.0)
    t_end = hold(a.drive, a.v)
    hold(1.0, 0.0)
    sub.unregister()

    A = np.array(rows)
    _, idx = np.unique(np.round(A[:, 0] * 1000.0), return_index=True)
    A = A[idx]
    dt = np.diff(A[:, 0])
    aw = np.diff(A[:, 1:4], axis=0) / np.where(dt > 0, dt, np.nan)[:, None]
    ab = np.array([_rotate_world_to_body(w, q) for w, q in zip(aw, A[1:, 4:8])])
    ab[~((dt > 0) & (dt < 0.05))] = np.nan

    out = os.path.join(a.out, a.robot)
    np.savetxt(out + '.csv',
               np.column_stack([A[1:, 0], ab, A[1:, 8:11]]), delimiter=',',
               header='timestamp,gt_ax,gt_ay,gt_az,gt_x,gt_y,gt_z', comments='')
    with io.open(out + '.json', 'w') as f:
        json.dump({'robot': a.robot, 'v_cmd': a.v, 't_rest': [t_rest, t_drive],
                   't_drive': [t_drive, t_end], 'p3d_messages': len(rows)}, f,
                  indent=1)
    rospy.loginfo('vibration_bench: %s saved to %s.csv', a.robot, out)


def spectral_peak(t, a, f_min=2.0):
    """Peak frequency of the power summed over the three axes (|a| would double it)."""
    m = np.isfinite(a).all(axis=1)
    t, a = t[m], a[m]
    if len(a) < 256:
        return float('nan')
    fs = 1.0 / np.median(np.diff(t))
    x = (a - a.mean(axis=0)) * np.hanning(len(a))[:, None]
    f = np.fft.rfftfreq(len(x), 1.0 / fs)
    p = (np.abs(np.fft.rfft(x, axis=0)) ** 2).sum(axis=1)
    m = f > f_min
    return float(f[m][np.argmax(p[m])])


def ode_contact(cfg, robot):
    s = cfg['robot_contact']['surfaces'][robot]
    path = os.path.join(SRC, s['declared_in'])
    link = s['links'][0]
    return (csp._declared_friction(path, s['kind'], link),
            csp._declared_stiffness(path, s['kind'], link), len(s['links']))


def ode_physics(robot):
    ph = ET.parse(os.path.join(SRC, csp.WORLD_PATHS[robot])).getroot().find('.//physics')
    keys = {'step': 'max_step_size', 'solver': 'ode/solver/type',
            'iters': 'ode/solver/iters', 'sor': 'ode/solver/sor',
            'cfm': 'ode/constraints/cfm', 'erp': 'ode/constraints/erp',
            'max_corr_vel': 'ode/constraints/contact_max_correcting_vel',
            'surface_layer': 'ode/constraints/contact_surface_layer'}
    return {k: csp.find_text(ph, p) for k, p in keys.items()}


def track_element_spacing():
    txt = io.open(os.path.join(SRC, TRACK_SDF), encoding='utf-8').read()
    d = float(re.search(r'<pitch_diameter>([\d.]+)<', txt).group(1))
    n = int(re.search(r'<elements_per_round>(\d+)<', txt).group(1))
    return math.pi * d / n, n


def table(out_dir):
    import pandas as pd
    cfg = yaml.safe_load(io.open(CONFIG, encoding='utf-8'))
    res = []
    for robot in ROBOTS:
        base = os.path.join(out_dir, robot)
        if not os.path.isfile(base + '.json'):
            print('%-13s not measured' % robot)
            continue
        meta = json.load(io.open(base + '.json'))
        df = pd.read_csv(base + '.csv')
        t = df['timestamp'].values
        rest = df[(t >= meta['t_rest'][0]) & (t < meta['t_rest'][1])]
        drive = df[(t >= meta['t_drive'][0]) & (t < meta['t_drive'][1])]
        v_rest, v_drive = vibration_rms(rest), vibration_rms(drive)
        dur = drive['timestamp'].iloc[-1] - drive['timestamp'].iloc[0]
        dx = drive['gt_x'].iloc[-1] - drive['gt_x'].iloc[0]
        dy = drive['gt_y'].iloc[-1] - drive['gt_y'].iloc[0]
        res.append(dict(
            robot=robot, rest=v_rest, drive=v_drive,
            corrected=math.sqrt(max(v_drive ** 2 - v_rest ** 2, 0.0)),
            peak_hz=spectral_peak(drive['timestamp'].values,
                                  drive[['gt_ax', 'gt_ay', 'gt_az']].values),
            v_mean=math.hypot(dx, dy) / dur, dx=dx))

    print('\nVIBRATION  |gt_a| RMS [m/s^2], 1 kHz, body frame')
    print('%-13s %8s %8s %10s %8s %8s %8s' % (
        'robot', 'rest', 'drive', 'corrected', 'peak_Hz', 'v_m/s', 'dx_m'))
    for r in res:
        print('%-13s %8.3f %8.3f %10.3f %8.1f %8.3f %8.2f' % (
            r['robot'], r['rest'], r['drive'], r['corrected'],
            r['peak_hz'], r['v_mean'], r['dx']))
        if r['dx'] < 0:
            print('  ! %s drove towards -x: check the spawn heading' % r['robot'])
    spacing, n = track_element_spacing()
    for r in res:
        if r['robot'] == 'tracked':
            print('tracked: element passing frequency at v_mean -> %.1f Hz '
                  '(N=%d, spacing %.4f m).  If it matches peak_Hz, the drive '
                  'phase measures the track, not the terrain.'
                  % (r['v_mean'] / spacing, n, spacing))

    print('\nODE CONTACT declared (first driving link)')
    print('%-13s %5s %6s %6s %9s %6s %9s %7s' % (
        'robot', 'links', 'mu', 'mu2', 'kp', 'kd', 'min_depth', 'max_vel'))
    for robot in ROBOTS:
        (mu, mu2), (kp, kd, md, mv), nl = ode_contact(cfg, robot)
        print('%-13s %5d %6s %6s %9s %6s %9s %7s' % (
            robot, nl, mu, mu2, kp, kd, md, mv))
    print('\nODE PHYSICS of the world')
    for robot in ROBOTS:
        print('%-13s %s' % (robot, ' '.join(
            '%s=%s' % kv for kv in sorted(ode_physics(robot).items()))))


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sp = p.add_subparsers(dest='mode')
    r = sp.add_parser('run')
    r.add_argument('--robot', choices=ROBOTS, required=True)
    r.add_argument('--out', required=True)
    r.add_argument('--v', type=float, default=0.5)
    r.add_argument('--settle', type=float, default=5.0)
    r.add_argument('--rest', type=float, default=20.0)
    r.add_argument('--drive', type=float, default=20.0)
    t = sp.add_parser('table')
    t.add_argument('out_dir')
    a = p.parse_args([x for x in sys.argv[1:] if ':=' not in x])
    if a.mode == 'run':
        run(a)
    elif a.mode == 'table':
        table(a.out_dir)
    else:
        p.print_help()


if __name__ == '__main__':
    main()
