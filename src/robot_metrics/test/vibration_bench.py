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

from metrics_io import vibration_magnitude, vibration_rms  # noqa: E402
import check_sim_parity as csp                     # noqa: E402

ROBOTS = ('differential', 'rocker_bogie', 'tracked')
CMD_VEL = {'differential': '/husky/cmd_vel',
           'rocker_bogie': '/rocker_bogie/cmd_vel',
           'tracked': '/example_two_track/cmd_vel'}
W_MAX = 1.0


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def line_frame(x, y, line):
    """(along, lateral) of a point in the frame of the straight path; lateral > 0 is left."""
    x0, y0, psi = line
    c, s = math.cos(psi), math.sin(psi)
    return c * (x - x0) + s * (y - y0), -s * (x - x0) + c * (y - y0)


def steer(x, y, yaw, line, v, f):
    """trajectory_follower's law on a straight path: pure pursuit plus k_xte * cross-track."""
    _, e = line_frame(x, y, line)
    th = math.atan2(math.sin(yaw - line[2]), math.cos(yaw - line[2]))
    la = clamp(f['lookahead_min_m'] + f['lookahead_k_s'] * abs(v),
               f['lookahead_min_m'], f['lookahead_max_m'])
    lx = math.cos(th) * la - math.sin(th) * e
    ly = -math.sin(th) * la - math.cos(th) * e
    curv = 2.0 * ly / (lx * lx + ly * ly)
    curv += clamp(-f['k_xte'] * e, -f['xte_curv_max'], f['xte_curv_max'])
    return clamp(curv * max(v, f['w_v_floor_m_s']), -W_MAX, W_MAX)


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

    cfg = yaml.safe_load(io.open(CONFIG, encoding='utf-8'))
    follow = cfg['actuation']['trajectory_follower']

    def yaw(r):
        qx, qy, qz, qw = r[4:8]
        return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

    def hold(duration, v, line=None):
        t_end = rows[-1][0] + duration
        rate = rospy.Rate(20)
        tw = Twist()
        tw.linear.x = v
        while not rospy.is_shutdown() and rows[-1][0] < t_end:
            if line:
                r = rows[-1]
                tw.angular.z = steer(r[8], r[9], yaw(r), line, v, follow)
            pub.publish(tw)
            rate.sleep()
        return rows[-1][0]

    t_rest = hold(a.settle, 0.0)
    t_drive = hold(a.rest, 0.0)
    line = (rows[-1][8], rows[-1][9], yaw(rows[-1]))
    t_end = hold(a.drive, a.v, line)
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
                   't_drive': [t_drive, t_end], 'path_line': line,
                   'p3d_messages': len(rows)}, f,
                  indent=1)
    rospy.loginfo('vibration_bench: %s saved to %s.csv', a.robot, out)


def spectrum(t, a):
    """Power summed over the three axes (|a| would double the frequency)."""
    m = np.isfinite(a).all(axis=1)
    t, a = t[m], a[m]
    if len(a) < 256:
        return None, None
    fs = 1.0 / np.median(np.diff(t))
    x = (a - a.mean(axis=0)) * np.hanning(len(a))[:, None]
    f = np.fft.rfftfreq(len(x), 1.0 / fs)
    return f, (np.abs(np.fft.rfft(x, axis=0)) ** 2).sum(axis=1)


def spectral_peak(t, a, f_min=2.0):
    f, p = spectrum(t, a)
    if f is None:
        return float('nan')
    m = f > f_min
    return float(f[m][np.argmax(p[m])])


def ode_contact(cfg, robot):
    s = cfg['robot_contact']['surfaces'][robot]
    path = os.path.join(SRC, s['declared_in'])
    link = s['links'][0]
    mu1, mu2, fdir1 = csp._declared_friction(path, s['kind'], link)
    return (csp._long_lat(mu1, mu2, csp._fdir_axis(fdir1)),
            csp._declared_stiffness(path, s['kind'], link), len(s['links']))


def ode_physics(robot):
    ph = ET.parse(os.path.join(SRC, csp.WORLD_PATHS[robot])).getroot().find('.//physics')
    keys = {'step': 'max_step_size', 'solver': 'ode/solver/type',
            'iters': 'ode/solver/iters', 'sor': 'ode/solver/sor',
            'cfm': 'ode/constraints/cfm', 'erp': 'ode/constraints/erp',
            'max_corr_vel': 'ode/constraints/contact_max_correcting_vel',
            'surface_layer': 'ode/constraints/contact_surface_layer'}
    return {k: csp.find_text(ph, p) for k, p in keys.items()}


def plot(res, out_dir):
    if not res:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(res) + 1, 1, figsize=(10, 2.6 * (len(res) + 1)))
    for ax, r in zip(axes, res):
        df, meta = r['df'], r['meta']
        t0 = meta['t_rest'][0]
        t = df['timestamp'].values - t0
        ax.plot(t, vibration_magnitude(df), linewidth=0.4)
        ax.axvspan(0.0, meta['t_rest'][1] - t0, color='0.9', zorder=0, label='rest')
        ax.axvspan(meta['t_drive'][0] - t0, meta['t_drive'][1] - t0,
                   color='#cfe3f5', zorder=0, label='drive')
        ax.set_xlim(t[0], meta['t_drive'][1] - t0 + 1.0)
        ax.set_title('%s   rest %.3f   drive %.3f   corrected %.3f m/s$^2$ RMS'
                     % (r['robot'], r['rest'], r['drive'], r['corrected']))
        ax.set_ylabel('|a| [m/s$^2$]')
        ax.legend(loc='upper left', fontsize=8)
    axes[-2].set_xlabel('time from rest start [s]')

    ax = axes[-1]
    for r in res:
        drive = r['df'][(r['df']['timestamp'] >= r['meta']['t_drive'][0])
                        & (r['df']['timestamp'] < r['meta']['t_drive'][1])]
        f, p = spectrum(drive['timestamp'].values,
                        drive[['gt_ax', 'gt_ay', 'gt_az']].values)
        if f is not None:
            ax.semilogy(f[1:], p[1:], linewidth=0.6,
                        label='%s (peak %.1f Hz)' % (r['robot'], r['peak_hz']))
    ax.set_xlabel('frequency [Hz]')
    ax.set_ylabel('power, drive phase')
    ax.set_xlim(0, 100)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(out_dir, 'vibration.png')
    fig.savefig(path, dpi=150)
    fig.savefig(path[:-4] + '.eps')
    print('figure: %s' % path)


def measure(out_dir):
    import pandas as pd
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
            v_mean=math.hypot(dx, dy) / dur, dx=dx,
            xte=max(abs(line_frame(x, y, meta['path_line'])[1])
                    for x, y in zip(drive['gt_x'], drive['gt_y']))
            if 'path_line' in meta else float('nan'),
            df=df, meta=meta))
    return res


def sweep(out_dir):
    pat = re.compile(r'^(?:mu1_([^_]+)_)?mu2_([^_]+)_kp_([^_]+)_kd_([^_]+)$')
    runs = sorted((tuple(float(x) if x is not None else 1.0
                         for x in pat.match(d).groups()),
                   os.path.join(out_dir, d))
                  for d in os.listdir(out_dir) if pat.match(d))
    rows = [(k, r) for k, d in runs for r in measure(d)]
    if not rows:
        print('no mu2_*_kp_*_kd_* folders with results in %s' % out_dir)
        return

    def label(k):
        return 'mu1=%g mu2=%g kp=%g kd=%g' % k

    print('\nCONTACT SENSITIVITY  |gt_a| RMS [m/s^2], rest (static) and drive'
          '  (mu1 longitudinal, mu2 lateral)')
    print('%6s %6s %10s %7s %-13s %8s %8s %10s %8s %8s' % (
        'mu1', 'mu2', 'kp', 'kd', 'robot', 'rest', 'drive', 'corrected',
        'peak_Hz', 'v_m/s'))
    for k, r in rows:
        print('%6g %6g %10g %7g %-13s %8.3f %8.3f %10.3f %8.1f %8.3f' % (
            k + (r['robot'], r['rest'], r['drive'], r['corrected'],
                 r['peak_hz'], r['v_mean'])))
    print('\nranking (most vibration first) and tracked ratio')
    for k, _ in runs:
        c = {r['robot']: r['corrected'] for m, r in rows if m == k}
        rank = ' > '.join(sorted(c, key=c.get, reverse=True))
        ratios = '  '.join('tracked/%s %.2f' % (o, c['tracked'] / c[o])
                           for o in ('differential', 'rocker_bogie')
                           if 'tracked' in c and c.get(o))
        print('%-30s %s   %s' % (label(k), rank, ratios))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    keys = [k for k, _ in runs]
    fig, axes = plt.subplots(2, 1, sharex=True,
                             figsize=(max(6, 1.1 * len(keys)), 7))
    for ax, key, ylabel in zip(
            axes, ('rest', 'corrected'),
            ('rest (static) |a| RMS [m/s$^2$]',
             'drive |a| RMS, rest-corrected [m/s$^2$]')):
        for robot in ROBOTS:
            pts = [(keys.index(k), r[key]) for k, r in rows if r['robot'] == robot]
            if pts:
                ax.plot(*zip(*pts), 'o-', label=robot)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axes[0].legend()
    ax = axes[1]
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([label(k).replace(' ', '\n') for k in keys], fontsize=7)
    fig.tight_layout()
    path = os.path.join(out_dir, 'contact_sweep.png')
    fig.savefig(path, dpi=150)
    fig.savefig(path[:-4] + '.eps')
    print('figure: %s' % path)


def table(out_dir):
    cfg = yaml.safe_load(io.open(CONFIG, encoding='utf-8'))
    res = measure(out_dir)
    plot(res, out_dir)

    print('\nVIBRATION  |gt_a| RMS [m/s^2], 1 kHz, body frame')
    print('%-13s %8s %8s %10s %8s %8s %8s %10s' % (
        'robot', 'rest', 'drive', 'corrected', 'peak_Hz', 'v_m/s', 'dx_m',
        'xte_max_m'))
    for r in res:
        print('%-13s %8.3f %8.3f %10.3f %8.1f %8.3f %8.2f %10.3f' % (
            r['robot'], r['rest'], r['drive'], r['corrected'],
            r['peak_hz'], r['v_mean'], r['dx'], r['xte']))
        if r['dx'] < 0:
            print('  ! %s drove towards -x: check the spawn heading' % r['robot'])

    print('\nODE CONTACT declared (first driving link)')
    print('%-13s %5s %6s %6s %9s %6s %9s %7s' % (
        'robot', 'links', 'mu_lon', 'mu_lat', 'kp', 'kd', 'min_depth', 'max_vel'))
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
    s = sp.add_parser('sweep')
    s.add_argument('out_dir')
    a = p.parse_args([x for x in sys.argv[1:] if ':=' not in x])
    if a.mode == 'run':
        run(a)
    elif a.mode == 'table':
        table(a.out_dir)
    elif a.mode == 'sweep':
        sweep(a.out_dir)
    else:
        p.print_help()


if __name__ == '__main__':
    main()
