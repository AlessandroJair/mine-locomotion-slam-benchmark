#!/usr/bin/env python3
"""Robot following GT (differential, rocker_bogie, tracked): instant, parts (lockstep sectors) and model clouds."""
import argparse
import io
import math
import os
import sys
import threading

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
sys.path.insert(0, HERE)

from sweep_distortion import EDGE_ABS, EDGE_REL, phase, quat_mat, slerp, surface  # noqa: E402

CONFIG = os.path.join(HERE, '..', 'config', 'sim_config.yaml')
TRUTH_TOPIC = '/bench/truth_raw'
STEP = 0.0005
TRUTH_HZ = 1000
REV = 0.1
SECTORS = 360
CUT = 0.0
DIRECTION = -1.0
PLATFORMS = {'differential': ('husky/base_link', '/husky/cmd_vel'),
             'rocker_bogie': ('rocker_bogie/base_link', '/rocker_bogie/cmd_vel'),
             'tracked': ('example_two_track/body', '/example_two_track/cmd_vel')}
ROOT = os.path.expanduser('~/sweep_robot_bench')
TAU = 0.05
ALPHAS = (20, 30)
NPT = {1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2', 5: 'i4', 6: 'u4', 7: 'f4', 8: 'f8'}


def cloud(msg, extra=()):
    dt = np.dtype({'names': [f.name for f in msg.fields],
                   'formats': [NPT[f.datatype] for f in msg.fields],
                   'offsets': [f.offset for f in msg.fields],
                   'itemsize': msg.point_step})
    a = np.frombuffer(msg.data, dtype=dt)
    p = np.stack([a['x'], a['y'], a['z']] + [a[e] for e in extra], 1).astype(float)
    return p[np.isfinite(p).all(1)]


def sector(c):
    return np.minimum((phase(c[:, 0], c[:, 1], CUT, DIRECTION) * SECTORS).astype(int),
                      SECTORS - 1)


class Bench(object):
    def __init__(self, base):
        self.base = base
        import rospy
        import tf2_ros
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import PointCloud2
        self.rospy, self.PointCloud2 = rospy, PointCloud2
        self.lock = threading.Lock()
        self.gt = []
        self.recording = False
        self.offset = None
        self.instant, self.model, self.truth = {}, {}, {}
        self.frame = None
        self.tf = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.tf)
        self.pubs = {k: rospy.Publisher('/bench/' + k, PointCloud2, queue_size=1, latch=True)
                     for k in ('instant', 'truth', 'model')}
        rospy.Subscriber('/ground_truth/odom', Odometry, self.cb_gt,
                         queue_size=20000, tcp_nodelay=True)
        rospy.Subscriber('/velodyne_points_raw', PointCloud2, self.cb_raw,
                         queue_size=8, buff_size=2 ** 26)
        rospy.Subscriber('/velodyne_points', PointCloud2, self.cb_model,
                         queue_size=8, buff_size=2 ** 26)
        self.truth_sub = None

    def cb_gt(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        with self.lock:
            self.gt.append((m.header.stamp.to_sec(), p.x, p.y, p.z, q.x, q.y, q.z, q.w))

    def cb_raw(self, msg):
        t = msg.header.stamp.to_sec()
        self.frame = msg.header.frame_id
        if self.offset is None:
            self.offset = t
        elif abs(math.remainder(t - self.offset, REV)) > STEP / 2:
            self.rospy.logwarn_throttle(5.0, 'raw cloud at %.4f s is off the %.1f s grid', t, REV)
        if self.recording:
            c = cloud(msg, ('ring',))
            self.instant[self.rev_index(t)] = c
            self.show('instant', c[:, :3])

    def cb_model(self, msg):
        t = msg.header.stamp.to_sec()
        if self.offset is None or self.rev_index(t) not in self.instant:
            return
        c = cloud(msg, ('ring', 'time'))
        self.model[self.rev_index(t)] = c
        self.show('model', c[:, :3])

    def cb_truth(self, msg):
        if self.offset is None or not self.recording:
            return
        t = msg.header.stamp.to_sec()
        c = cloud(msg, ('ring',))
        k = sector(c)
        for r in (self.rev_index(t) - 1, self.rev_index(t)):
            t0 = self.offset + r * REV
            s = np.arange(SECTORS)
            ts = t0 + (s + 0.5) / SECTORS * REV
            rev = self.truth.setdefault(r, {})
            for si in s[np.abs(ts - t) <= 1.0 / TRUTH_HZ]:
                gap = abs(ts[si] - t)
                if int(si) not in rev or gap < rev[int(si)][0]:
                    rev[int(si)] = (gap, c[k == si])
        cur = self.truth.get(self.rev_index(t), {})
        if cur:
            self.show('truth', np.concatenate([v[1] for v in cur.values()])[:, :3])

    def rev_index(self, t):
        return int(math.floor((t - self.offset) / REV + 1e-6))

    def show(self, key, p):
        from sensor_msgs.msg import PointField
        m = self.PointCloud2()
        m.header.stamp = self.rospy.Time.now()
        m.header.frame_id = self.frame
        m.height, m.width = 1, len(p)
        m.fields = [PointField(n, 4 * i, PointField.FLOAT32, 1) for i, n in enumerate('xyz')]
        m.is_bigendian, m.point_step, m.row_step, m.is_dense = False, 12, 12 * len(p), True
        m.data = np.ascontiguousarray(p, np.float32).tobytes()
        self.pubs[key].publish(m)

    def start(self):
        from sensor_msgs.msg import PointCloud2
        self.recording = True
        self.truth_sub = self.rospy.Subscriber(TRUTH_TOPIC, PointCloud2, self.cb_truth,
                                               queue_size=50, buff_size=2 ** 26)

    def stop(self):
        self.recording = False
        self.truth_sub.unregister()

    def mount(self):
        import rospy
        tr = self.tf.lookup_transform(self.base, self.frame, rospy.Time(0), rospy.Duration(5.0))
        v, r = tr.transform.translation, tr.transform.rotation
        return quat_mat([r.x, r.y, r.z, r.w]), np.array([v.x, v.y, v.z])

    def sensor_pose(self, G, t, mount):
        i = int(np.clip(np.searchsorted(G[:, 0], t), 1, len(G) - 1))
        t0, t1 = G[i - 1, 0], G[i, 0]
        u = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
        x = G[i - 1, 1:4] + u * (G[i, 1:4] - G[i - 1, 1:4])
        R = quat_mat(slerp(G[i - 1, 4:8], G[i, 4:8], u))
        Rm, xm = mount
        return R.dot(Rm), R.dot(xm) + x


def yaw_of(q):
    x, y, z, w = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def run(a):
    import rospy
    from geometry_msgs.msg import Twist
    from vibration_bench import steer

    rospy.init_node('sweep_robot_bench')
    base, cmd = PLATFORMS[a.platform]
    bench = Bench(base)
    pub = rospy.Publisher(cmd, Twist, queue_size=1)
    follow = yaml.safe_load(io.open(CONFIG, encoding='utf-8'))['actuation']['trajectory_follower']
    while not rospy.is_shutdown() and (not bench.gt or bench.offset is None):
        rospy.sleep(0.1)

    def now():
        with bench.lock:
            return bench.gt[-1]

    def hold(duration, v, line=None):
        t_end = now()[0] + duration
        tw = Twist()
        tw.linear.x = v
        while not rospy.is_shutdown() and now()[0] < t_end:
            g = now()
            if line:
                tw.angular.z = steer(g[1], g[2], yaw_of(g[4:8]), line, v, follow)
            pub.publish(tw)
            rospy.sleep(0.02)
        return now()[0]

    hold(a.settle, 0.0)
    g = now()
    line = (g[1], g[2], yaw_of(g[4:8]))
    rospy.loginfo('recording: %.1f s still, %.1f s at %.2f m/s, %.1f s turning %g deg',
                  a.rest, a.drive, a.v, a.turn, a.turn_deg)
    bench.start()
    t_rest = now()[0]
    t_drive = hold(a.rest, 0.0)
    t_turn = hold(a.drive, a.v, line)
    g = now()
    turn_line = (g[1], g[2], line[2] + math.radians(a.turn_deg))
    t_end = hold(a.turn, a.v, turn_line)
    bench.stop()
    hold(3 * REV, 0.0)

    with bench.lock:
        G = np.array(bench.gt)
    mount = bench.mount()
    revs = sorted(r for r in bench.instant if r in bench.model
                  and len(bench.truth.get(r, {})) == SECTORS)
    if not revs:
        rospy.logerr('no complete revolution recorded')
        return 1
    save = {'rev_t0': np.array([bench.offset + r * REV for r in revs]),
            'platform': a.platform, 'gt': G, 'mount_R': mount[0], 'mount_x': mount[1],
            't_rest': np.array([t_rest, t_drive]), 't_drive': np.array([t_drive, t_turn]),
            't_turn': np.array([t_turn, t_end]), 'path_line': np.array(line), 'turn_line': np.array(turn_line)}
    poses = [[bench.sensor_pose(G, t0 + (s + 0.5) / SECTORS * REV, mount)
              for s in range(SECTORS)] for t0 in save['rev_t0']]
    save['pose_R'] = np.array([[p[0] for p in row] for row in poses])
    save['pose_x'] = np.array([[p[1] for p in row] for row in poses])
    for key, src in (('instant', bench.instant), ('model', bench.model)):
        allp = np.concatenate([src[r] for r in revs])
        save[key] = allp[:, :3]
        save[key + '_ring'] = allp[:, 3].astype(np.int16)
        save[key + '_rev'] = np.repeat(np.arange(len(revs)), [len(src[r]) for r in revs])
    save['model_time'] = np.concatenate([bench.model[r][:, 4] for r in revs])
    save['model_sector'] = np.minimum((save['model_time'] / REV * SECTORS).astype(int),
                                      SECTORS - 1)
    parts = [(i, s, bench.truth[r][s][1]) for i, r in enumerate(revs) for s in range(SECTORS)]
    save['truth_gap'] = np.array([[bench.truth[r][s][0] for s in range(SECTORS)] for r in revs])
    allp = np.concatenate([p for _, _, p in parts])
    save['truth'] = allp[:, :3]
    save['truth_ring'] = allp[:, 3].astype(np.int16)
    save['truth_rev'] = np.repeat([i for i, _, _ in parts], [len(p) for _, _, p in parts])
    save['truth_sector'] = np.repeat([s for _, s, _ in parts], [len(p) for _, _, p in parts])
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'sweep_robot.npz')
    np.savez_compressed(path, **save)
    lost = sorted(set(bench.instant) - set(revs))
    rospy.loginfo('%d revolutions saved to %s (%d incomplete dropped); parts sector to capture '
                  'gap max %.2f ms', len(revs), path, len(lost), 1e3 * save['truth_gap'].max())
    rospy.sleep(2.0)
    return 0


def point_to_plane(q, ref, i, n, edge):
    e = q - ref[i]
    d2 = np.abs((e * n[i]).sum(1))
    return np.where(edge[i] | ~np.isfinite(d2), np.linalg.norm(e, axis=1), d2)


def side_dcd(d, i, n, alpha):
    return np.mean(1.0 - np.exp(-alpha * d) / np.bincount(i, minlength=n)[i])


def prf(dp, dg, tau):
    P = 100.0 * np.mean(dp < tau) if len(dp) else float('nan')
    R = 100.0 * np.mean(dg < tau) if len(dg) else float('nan')
    return P, R, 2 * P * R / (P + R) if P + R > 0 else 0.0


def evaluate(z, tau):
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    tc = z['rev_t0'] + REV / 2
    out = []
    for i in range(len(tc)):
        g = z['truth'][z['truth_rev'] == i]
        ge, gn = surface(g, z['truth_ring'][z['truth_rev'] == i])
        tg = cKDTree(g)
        x, R = z['pose_x'][i], z['pose_R'][i]
        row = {'phase': next((n for key, n, _ in PHASES if key in z.files
                              and z[key][0] <= tc[i] < z[key][1]), '-'),
               'move': 1e3 * np.linalg.norm(x[-1] - x[0]),
               'turn': np.degrees(Rotation.from_matrix(R[0].T.dot(R[-1])).magnitude())}
        for k in CLOUDS:
            p = z[k][z[k + '_rev'] == i]
            pedge, pn = surface(p, z[k + '_ring'][z[k + '_rev'] == i])
            dp, ip = tg.query(p)
            dg, ig = cKDTree(p).query(g)
            pe = ge[ip]
            rms = lambda x: 1e3 * np.sqrt(np.mean(x ** 2))
            pct = lambda x, q: 1e3 * np.percentile(x, q) if len(x) else float('nan')
            d2p = point_to_plane(p, g, ip, gn, ge)
            d2g = point_to_plane(g, p, ig, pn, pedge)
            m = {'dp': dp, 'dg': dg, 'pe': pe, 'ge': ge,
                 'cd': 1e3 * 0.5 * (dp.mean() + dg.mean()),
                 'd2': max(rms(d2p), rms(d2g)),
                 'd2s': max(pct(d2p[~pe], 50), pct(d2g[~ge], 50)),
                 'd2s90': max(pct(d2p[~pe], 90), pct(d2g[~ge], 90)),
                 'd2e': max(pct(d2p[pe], 50), pct(d2g[ge], 50))}
            for alpha in ALPHAS:
                m['dcd%d' % alpha] = 0.5 * (side_dcd(dp, ip, len(g), alpha)
                                            + side_dcd(dg, ig, len(p), alpha))
            m['P'], m['R'], m['F'] = prf(dp, dg, tau)
            m['eP'], m['eR'], m['eF'] = prf(dp[pe], dg[ge], tau)
            row[k] = m
        out.append(row)
    return out


SUMMARY = (['dcd%d' % alpha for alpha in ALPHAS]
           + ['cd', 'd2', 'd2s', 'd2s90', 'd2e', 'P', 'R', 'F', 'eP', 'eR', 'eF'])


def compare(a):
    z = np.load(a.path)
    rows = evaluate(z, a.tau)
    print('instant (no warp) and model (scan warping) against parts (sequential ray casting).\n'
          'DCD: density-aware Chamfer, Euclidean distance, alpha in 1/m, 0 = '
          'identical, 1 = disjoint.\nCD: L1 Chamfer, mean of both nearest-neighbour directions, mm.\n'
          'P/R/F: precision (cloud -> parts), recall (parts -> cloud), F-score at tau = %.0f mm '
          '%%.\nedge: parts points with a depth jump to an adjacent column '
          '> max(%.2f m, %.0f%% of range); cloud points whose nearest parts point is one.'
          % (1e3 * a.tau, EDGE_ABS, 100 * EDGE_REL))
    print('%3s %8s %7s %6s | %-35s | %-35s' % ('rev', 'phase', 'move mm', 'turn', 'instant', 'model'))
    print('%27s' % '' + ' | DCD%-4d  CD mm surf50   F    edge F' % ALPHAS[-1] * 2)
    for i, r in enumerate(rows):
        line = '%3d %8s %7.1f %6.2f' % (i, r['phase'], r['move'], r['turn'])
        for k in CLOUDS:
            m = r[k]
            line += ' | %6.3f %6.1f %6.1f %6.1f %6.1f' % (m['dcd%d' % ALPHAS[-1]], m['cd'], m['d2s'],
                                                        m['F'], m['eF'])
        print(line)
    print('\nmean over the revolutions of each phase')
    print('%-9s %-8s %4s' % ('phase', 'cloud', 'revs') + ''.join(' %7s' % h for h in
          ['DCD%d' % alpha for alpha in ALPHAS] + ['CD mm', 'D2 rms', 'surf50', 'surf90', 'edge50', 'P',
                                                  'R', 'F', 'edge P', 'edge R', 'edge F']))
    for _, name, _ in PHASES:
        sel = [r for r in rows if r['phase'] == name]
        for k in CLOUDS:
            if sel:
                v = [np.nanmean([r[k][h] for r in sel]) for h in SUMMARY]
                print('%-9s %-8s %4d' % (name, k, len(sel)) + ''.join(' %7.3f' % x for x in v[:2])
                      + ''.join(' %7.1f' % x for x in v[2:]))
    return 0


PHASES = (('t_rest', 'still', '0.92'), ('t_drive', 'straight', '#dbe9f6'),
          ('t_turn', 'turning', '#f6e3cf'))
CLOUDS = ('instant', 'model')
COLORS = {'instant': '#2ecc71', 'truth': '#ef7d22', 'model': '#3498db'}
LABELS = {'instant': 'instant (no warp)', 'truth': 'parts (sequential ray casting)',
          'model': 'model (scan warping)'}


def plot(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({
        'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'mathtext.fontset': 'cm', 'font.size': 9, 'axes.labelsize': 9,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 7,
        'axes.grid': True, 'grid.color': '0.88', 'grid.linewidth': 0.4,
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03})
    z = np.load(a.path)
    out = a.output_dir or os.path.dirname(os.path.abspath(a.path))
    rows = evaluate(z, a.tau)
    t_start = z['t_rest'][0]
    t = z['rev_t0'] + REV / 2 - t_start
    speed = np.array([r['move'] for r in rows]) / 1e3 / REV
    rot = np.array([r['turn'] for r in rows]) / REV
    col = lambda k, h: np.array([r[k][h] for r in rows])
    dcd = 'dcd%d' % ALPHAS[-1]

    fig, ax = plt.subplots(3, 1, figsize=(3.5, 5.2), sharex=True)
    for axis in ax:
        for key, _, color in PHASES:
            if key in z.files:
                axis.axvspan(*(z[key] - t_start), color=color, lw=0, zorder=0)
    ax[0].plot(t, speed, color='k', lw=0.8)
    ax[0].set_ylabel('speed (m/s)')
    yr = ax[0].twinx()
    yr.plot(t, rot, color='#8e44ad', lw=0.8)
    yr.set_ylabel('rotation (deg/s)', color='#8e44ad')
    yr.grid(False)
    for k in CLOUDS:
        ax[1].plot(t, col(k, dcd), color=COLORS[k], lw=0.9, label=LABELS[k])
        ax[2].plot(t, col(k, 'F'), color=COLORS[k], lw=0.9)
        ax[2].plot(t, col(k, 'eF'), color=COLORS[k], lw=0.9, ls='--')
    ax[1].set_ylabel(r'DCD, $\alpha$ = %d' % ALPHAS[-1])
    ax[1].legend(loc='upper left', frameon=False, fontsize=6)
    ax[2].set_ylabel('F-score (%)')
    ax[2].plot([], [], color='0.3', lw=0.9, label='all points')
    ax[2].plot([], [], color='0.3', lw=0.9, ls='--', label='edge points')
    ax[2].legend(loc='lower left', ncol=2, frameon=False, fontsize=6)
    ax[2].set_xlabel('time (s)')
    for key, name, _ in PHASES:
        if key in z.files:
            ax[0].text(np.mean(z[key] - t_start), ax[0].get_ylim()[1], name, ha='center',
                       va='bottom', fontsize=7)
    fig.align_ylabels(ax)
    for ext in ('png', 'eps'):
        fig.savefig(os.path.join(out, 'sweep_metrics.%s' % ext), dpi=300)
    plt.close(fig)

    d = np.logspace(-3, np.log10(0.5), 80)
    names = [n for key, n, _ in PHASES if key in z.files]
    fig, ax = plt.subplots(1, len(names), figsize=(2.4 * len(names), 2.4), sharey=True)
    for axis, name in zip(np.atleast_1d(ax), names):
        sel = [r for r in rows if r['phase'] == name]
        for k in CLOUDS:
            cat = lambda h: np.concatenate([r[k][h] for r in sel])
            dp, dg, pe, ge = cat('dp'), cat('dg'), cat('pe'), cat('ge')
            axis.semilogx(1e3 * d, [prf(dp, dg, x)[2] for x in d], color=COLORS[k], lw=0.9,
                          label=LABELS[k] + ', all')
            axis.semilogx(1e3 * d, [prf(dp[pe], dg[ge], x)[2] for x in d], color=COLORS[k],
                          lw=0.9, ls='--', label=LABELS[k] + ', edges')
        axis.axvline(1e3 * a.tau, color='0.5', lw=0.6, ls=':')
        axis.set_title('%s (%d revolutions)' % (name, len(sel)), fontsize=8)
        axis.set_xlabel('threshold d (mm)')
    np.atleast_1d(ax)[0].set_ylabel('F-score (%)')
    h, l = np.atleast_1d(ax)[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.3))
    for ext in ('png', 'eps'):
        fig.savefig(os.path.join(out, 'sweep_fscore.%s' % ext), dpi=300)
    plt.close(fig)

    picks = []
    for key, name, _ in PHASES:
        if key in z.files:
            i = int(np.argmin(np.abs(t + t_start - np.mean(z[key]))))
            picks.append((i, name))
    if a.revs:
        picks = [(int(i), 'rev %s' % i) for i in a.revs.split(',')]
    fig = plt.figure(figsize=(4.2 * len(picks), 4.0))
    for j, (i, name) in enumerate(picks):
        axis = fig.add_subplot(1, len(picks), j + 1, projection='3d', computed_zorder=False)
        for k, size in (('instant', 1.0), ('truth', 4.0), ('model', 0.8)):
            p = z[k][z[k + '_rev'] == i]
            p = p[np.abs(p[:, :2]).max(1) <= a.range]
            axis.scatter(p[:, 0], p[:, 1], p[:, 2], s=size, c=COLORS[k], lw=0,
                         depthshade=False, rasterized=True, label=LABELS[k])
        axis.set_xlim(-a.range, a.range)
        axis.set_ylim(-a.range, a.range)
        axis.set_box_aspect((1, 1, 0.35))
        axis.locator_params(axis='z', nbins=3)
        axis.view_init(a.elev, a.azim)
        axis.set_xlabel('x (m)')
        axis.set_ylabel('y (m)')
        axis.set_zlabel('z (m)', labelpad=2)
        axis.tick_params(pad=0)
        axis.set_title('%s, t = %.1f s\n%.2f m/s, %.0f deg/s\nF-score: instant %.1f, model %.1f%%'
                       % (name, t[i], speed[i], rot[i], rows[i]['instant']['F'],
                          rows[i]['model']['F']), fontsize=8)
    h, l = fig.axes[-1].get_legend_handles_labels()
    leg = fig.legend(h, l, loc='lower center', ncol=3, frameon=False)
    for hd in leg.legend_handles:
        hd.set_sizes([30])
    fig.subplots_adjust(left=0.02, right=0.96, bottom=0.12, wspace=0.3)
    for ext in ('png', 'eps'):
        fig.savefig(os.path.join(out, 'sweep_clouds.%s' % ext), dpi=300)
    plt.close(fig)
    print('figures in %s: sweep_metrics, sweep_fscore, sweep_clouds (.png, .eps; revolutions %s)'
          % (out, ', '.join(str(i) for i, _ in picks)))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('twin', help='print the retopic_lidar.py --twin arguments')
    r = sub.add_parser('run')
    r.add_argument('--platform', choices=sorted(PLATFORMS), default='differential')
    r.add_argument('--out', help='default: %s/<platform>' % ROOT)
    r.add_argument('--v', type=float, default=0.5)
    r.add_argument('--settle', type=float, default=1.5)
    r.add_argument('--rest', type=float, default=0.5)
    r.add_argument('--drive', type=float, default=10.0)
    r.add_argument('--turn', type=float, default=2.5)
    r.add_argument('--turn-deg', type=float, default=30.0)
    c = sub.add_parser('compare', help='DCD, Chamfer and F-score of instant and model against parts')
    c.add_argument('paths', nargs='*', help='npz files (default: %s/<platform>/sweep_robot.npz '
                                              'of every platform that has one)' % ROOT)
    c.add_argument('--tau', type=float, default=TAU, help='F-score threshold (m)')
    g = sub.add_parser('plot', help='metrics over the run, F-score curves and 3D clouds, png and eps')
    g.add_argument('paths', nargs='*', help='npz files (default: as compare)')
    g.add_argument('--tau', type=float, default=TAU, help='F-score threshold (m)')
    g.add_argument('--output-dir', help='default: next to each npz')
    g.add_argument('--revs', help='revolution indices for the 3D figure, comma separated '
                                  '(default: the middle of each phase)')
    g.add_argument('--range', type=float, default=8.0, help='half width of the 3D view (m)')
    g.add_argument('--elev', type=float, default=35.0)
    g.add_argument('--azim', type=float, default=-60.0)
    a = ap.parse_args()
    if a.cmd == 'twin':
        print('--twin %d %s' % (TRUTH_HZ, TRUTH_TOPIC))
        return 0
    if a.cmd == 'run':
        a.out = a.out or os.path.join(ROOT, a.platform)
        return run(a)
    paths = a.paths or [q for q in (os.path.join(ROOT, k, 'sweep_robot.npz') for k in sorted(PLATFORMS))
                        if os.path.exists(q)]
    for a.path in paths:
        print('== %s' % a.path)
        (compare if a.cmd == 'compare' else plot)(a)
    return 0


if __name__ == '__main__':
    sys.exit(main())
