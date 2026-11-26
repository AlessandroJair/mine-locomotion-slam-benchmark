#!/usr/bin/env python3
"""Instantaneous, swept and swept+de-skewed LiDAR on identical trajectories."""
import argparse
import io
import json
import os
import re
import sys

import numpy as np
import yaml
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slam_metrics as sm
from aggregate_runs import trim_warmup, optimised_ate, read_events
from metrics_io import load_metrics, load_gt_highrate, vibration_rms

CONDITIONS = [('instant', 'normal_lidar', 'Instantaneous'),
              ('swept', 'swept_lidar', 'Swept, no de-skew'),
              ('deskew', 'swept_lidar_deskew', 'Swept, de-skewed')]
ROBOTS = [('differential', 'Differential'), ('tracked', 'Tracked'),
          ('rocker_bogie', 'Rocker–bogie')]
STALL_RE = re.compile(r'\[WARN\] \[[0-9.]+, ([0-9.]+)\]: trajectory_follower: STALL (\d+) at')
XTE_RE = re.compile(r'cross-track error mean ([0-9.]+) m, max ([0-9.]+) m; (\d+) stall')
STALL_PRE_S = 1.0
STALL_POST_S = 5.0
METRICS = [
    ('ate_origin_trans_rmse', 'ATE online, start-aligned [m]', 1.0),
    ('ate_umeyama_trans_rmse', 'ATE online, Umeyama [m]', 1.0),
    ('ate_opt_trans_rmse', 'ATE optimised graph [m]', 1.0),
    ('ate_origin_rot_rmse_deg', 'ATE rot. online, start-aligned [deg]', 1.0),
    ('rpe_trans_rmse', 'RPE trans. [m/m]', 1.0),
    ('rpe_rot_rmse_deg', 'RPE rot. [deg/m]', 1.0),
    ('rpe_trans_nostall', 'RPE trans., stall-free [m/m]', 1.0),
    ('rpe_rot_nostall_deg', 'RPE rot., stall-free [deg/m]', 1.0),
    ('sweep_rot_rms_deg', 'Per-sweep rot. error RMS [deg]', 1.0),
    ('sweep_trans_rms_mm', 'Per-sweep trans. error RMS [mm]', 1.0),
    ('r_agit_rot', 'r(agitation, sweep rot.)', 1.0),
    ('r_agit_trans', 'r(agitation, sweep trans.)', 1.0),
    ('r_vib_rot', 'r(vibration, sweep rot.)', 1.0),
    ('r_xte_rot', 'r(|XTE|, sweep rot.)', 1.0),
    ('r_xte_trans', 'r(|XTE|, sweep trans.)', 1.0),
    ('pr_agit_rot_xte', 'r(agitation, sweep rot. | XTE)', 1.0),
    ('drift_pct_of_distance', 'Final drift [% dist.]', 1.0),
    ('vibration_rms', 'Vibration RMS [m/s^2]', 1.0),
    ('xte_mean', 'Cross-track error mean [m]', 1.0),
    ('xte_max', 'Cross-track error max [m]', 1.0),
    ('stalls', 'Stalls [count]', 1.0),
    ('nostall_fraction', 'RPE pairs kept, stall-free [%]', 100.0),
    ('proximity_total', 'Proximity detections [count]', 1.0),
    ('gt_distance_m', 'Distance travelled [m]', 1.0),
]
FIG_METRICS = ['ate_origin_trans_rmse', 'ate_umeyama_trans_rmse', 'ate_opt_trans_rmse',
               'rpe_trans_rmse', 'rpe_rot_rmse_deg', 'r_agit_rot']


def load_path(p):
    d = yaml.safe_load(io.open(p, encoding='utf-8'))
    pts = np.array([[q['x'], q['y']] for q in d['points']])
    return np.vstack([pts, pts[:1]])


def cross_track(xy, path):
    a, b = path[:-1], path[1:]
    ab = b - a
    L2 = np.maximum(np.einsum('ij,ij->i', ab, ab), 1e-12)
    out = np.empty(len(xy))
    for k in range(0, len(xy), 4096):
        p = xy[k:k + 4096, None, :]
        t = np.clip(np.einsum('nij,ij->ni', p - a, ab) / L2, 0.0, 1.0)
        q = a + t[..., None] * ab
        out[k:k + 4096] = np.sqrt(((p - q) ** 2).sum(-1)).min(1)
    return out


def read_navigation(run_dir):
    stalls, xte = [], (np.nan, np.nan)
    with io.open(os.path.join(run_dir, 'navigation.log'), encoding='utf-8', errors='replace') as f:
        for line in f:
            m = STALL_RE.search(line)
            if m:
                stalls.append(float(m.group(1)))
            m = XTE_RE.search(line)
            if m:
                xte = (float(m.group(1)), float(m.group(2)))
    return stalls, xte


def stall_free_rpe(df, hr, stalls, delta_m=1.0):
    col = sm._colfn(df)
    idx, Te, Tg = sm._pair_at_estimates(df, hr, col)
    Te, Tg = sm._body(Te), sm._body(Tg)
    t = sm.estimate_times(df, idx)
    s = sm._cumulative_distance(Tg)
    j = np.searchsorted(s, s + delta_m, side='left')
    i = np.flatnonzero(j < len(s))
    j = j[i]
    keep = np.ones(len(i), bool)
    for ts in stalls:
        keep &= ~((t[j] >= ts - STALL_PRE_S) & (t[i] <= ts + STALL_POST_S))
    tr, ro = sm.relative_error(Te[i[keep]], Te[j[keep]], Tg[i[keep]], Tg[j[keep]])
    return sm.rmse(tr), float(np.degrees(sm.rmse(ro))), float(keep.mean())


def evaluate(run_dir, path):
    df = trim_warmup(load_metrics(os.path.join(run_dir, 'metrics.csv')))
    hr = load_gt_highrate(os.path.join(run_dir, 'metrics.csv'))
    res = sm.evaluate(df, rpe_delta_m=1.0, hr=hr)
    out = {k: float(v) for k, v in res.items()
           if np.isscalar(v) and isinstance(v, (int, float, np.floating, np.integer))}
    for k in ('ate_origin_rot_rmse', 'rpe_rot_rmse'):
        out[k + '_deg'] = float(np.degrees(res[k]))
    out.update({k: float(v) for k, v in read_events(run_dir).items() if np.isscalar(v)})
    out.update({k: float(v) for k, v in optimised_ate(run_dir).items() if np.isscalar(v)})
    t = df['timestamp'].values
    tr = hr[(hr['timestamp'] >= t[0]) & (hr['timestamp'] <= t[-1])]
    out['vibration_rms'] = float(vibration_rms(tr, 'gt_highrate.csv'))

    stalls, (xm, xx) = read_navigation(run_dir)
    out['stalls'] = float(len(stalls))
    out['xte_mean'], out['xte_max'] = xm, xx
    out['rpe_trans_nostall'], out['rpe_rot_nostall_deg'], out['nostall_fraction'] = \
        stall_free_rpe(df, hr, stalls)

    sw = res['sweeps']
    cmd = (t, df['cmd_vyaw'].values) if 'cmd_vyaw' in df.columns else None
    corr = sm.sweep_error_correlation(sw, hr, with_ci=False, cmd=cmd)
    rows = corr['windows']
    out['r_agit_rot'] = corr['r_attitude_agitation_rad__sweep_rot_deg']
    out['r_agit_trans'] = corr['r_attitude_agitation_rad__sweep_trans_m']
    out['r_vib_rot'] = corr['r_vibration_rms_m_s2__sweep_rot_deg']
    out['r_vib_trans'] = corr['r_vibration_rms_m_s2__sweep_trans_m']
    rot = np.array([w['sweep_rot_deg'] for w in rows])
    trn = np.array([w['sweep_trans_m'] for w in rows])
    agit = np.array([w['attitude_agitation_rad'] for w in rows])
    out['sweep_rot_rms_deg'] = float(np.sqrt(np.mean(rot ** 2)))
    out['sweep_trans_rms_mm'] = 1000.0 * float(np.sqrt(np.mean(trn ** 2)))

    ts = np.array([w['window_start_s'] for w in rows])
    o = np.argsort(hr['timestamp'].values)
    th = hr['timestamp'].values[o]
    xy = np.c_[np.interp(ts, th, hr['gt_x'].values[o]), np.interp(ts, th, hr['gt_y'].values[o])]
    xte = cross_track(xy, path)
    out['r_xte_rot'] = sm.pearson(xte, rot)[0]
    out['r_xte_trans'] = sm.pearson(xte, trn)[0]
    out['pr_agit_rot_xte'] = sm.partial_correlation(agit, rot, xte)[0]
    out['pr_agit_trans_xte'] = sm.partial_correlation(agit, trn, xte)[0]
    out['xte_sweep_mean'] = float(np.mean(xte))
    return out


def collect(results, path, cache):
    data = json.load(io.open(cache)) if os.path.exists(cache) else {}
    for key, sub, _ in CONDITIONS:
        for robot, _ in ROBOTS:
            d = os.path.join(results, sub, robot)
            for run in sorted(r for r in os.listdir(d) if r.startswith('run')):
                tag = '/'.join((key, robot, run))
                if tag in data:
                    continue
                print('evaluating', tag, flush=True)
                data[tag] = evaluate(os.path.join(d, run), path)
                json.dump(data, io.open(cache, 'w'), indent=1)
    return data


def series(data, cond, robot, metric):
    tags = sorted(t for t in data if t.startswith(cond + '/' + robot + '/'))
    return np.array([data[t].get(metric, np.nan) for t in tags], float)


def welch(a, b):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    d = a.mean() - b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    dof = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if se > 0 else 1.0
    h = stats.t.ppf(0.975, dof) * se
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    n = len(a) + len(b)
    g = (d / sp if sp > 0 else np.nan) * (1 - 3 / (4 * n - 9))
    se_g = np.sqrt(n / (len(a) * len(b)) + g ** 2 / (2 * n))
    p = 2 * stats.t.sf(abs(d / se), dof) if se > 0 else np.nan
    return d, d - h, d + h, g, g - 1.96 * se_g, g + 1.96 * se_g, p


def paired(a, b):
    d = a - b
    d = d[np.isfinite(d)]
    se = d.std(ddof=1) / np.sqrt(len(d))
    h = stats.t.ppf(0.975, len(d) - 1) * se
    p = 2 * stats.t.sf(abs(d.mean() / se), len(d) - 1) if se > 0 else np.nan
    rel = 100.0 * d.mean() / np.nanmean(b) if np.nanmean(b) else np.nan
    return d.mean(), d.mean() - h, d.mean() + h, rel, p


def fmt(v, nd=3):
    return 'n/a' if not np.isfinite(v) else '{:.{}f}'.format(v, nd)


def ndig(metric):
    return 4 if metric.startswith('rpe_trans') else 3


def report(data, out):
    lines = []
    w = lines.append
    w('LIDAR CONDITIONS ON IDENTICAL TRAJECTORIES (same seed and start pose per run index)')
    w('mean +/- sd over runs; n per cell = 5')
    w('')
    for metric, label, scale in METRICS:
        w(label)
        for key, _, cname in CONDITIONS:
            cells = []
            for robot, rname in ROBOTS:
                x = scale * series(data, key, robot, metric)
                cells.append('{:>14} {:>9} +/- {:<8}'.format(rname, fmt(np.nanmean(x), ndig(metric)),
                                                           fmt(np.nanstd(x, ddof=1), ndig(metric))))
            w('  {:<20}'.format(cname) + ''.join(cells))
        w('')

    w('=' * 100)
    w('BETWEEN-PLATFORM EFFECTS within each condition: A - B, 95% CI (Welch t), Hedges g [95% CI], Welch p')
    w('=' * 100)
    pairs = [(0, 1), (0, 2), (1, 2)]
    for metric, label, scale in METRICS[:16]:
        w(label)
        for key, _, cname in CONDITIONS:
            for ia, ib in pairs:
                a = scale * series(data, key, ROBOTS[ia][0], metric)
                b = scale * series(data, key, ROBOTS[ib][0], metric)
                d, lo, hi, g, glo, ghi, p = welch(a, b)
                flag = '*' if lo > 0 or hi < 0 else ' '
                w('  {:<20} {:>13} - {:<13} {:>9} [{:>9}, {:>9}]{}  g {:>6} [{:>6}, {:>6}]  p {}'.format(
                    cname, ROBOTS[ia][1], ROBOTS[ib][1], fmt(d, ndig(metric)), fmt(lo, ndig(metric)),
                    fmt(hi, ndig(metric)), flag, fmt(g, 2), fmt(glo, 2), fmt(ghi, 2), fmt(p, 3)))
        w('')

    w('=' * 100)
    w('SENSOR EFFECT within each platform, paired by run index: B - A, 95% CI (paired t), change %, p')
    w('=' * 100)
    contrasts = [('swept', 'instant', 'swept - instant'), ('deskew', 'swept', 'deskew - swept'),
                 ('deskew', 'instant', 'deskew - instant')]
    for metric, label, scale in METRICS[:16]:
        w(label)
        for cb, ca, cl in contrasts:
            for robot, rname in ROBOTS:
                d, lo, hi, rel, p = paired(scale * series(data, cb, robot, metric),
                                           scale * series(data, ca, robot, metric))
                flag = '*' if lo > 0 or hi < 0 else ' '
                w('  {:<17} {:>14} {:>9} [{:>9}, {:>9}]{}  {:>7}%  p {}'.format(
                    cl, rname, fmt(d, ndig(metric)), fmt(lo, ndig(metric)), fmt(hi, ndig(metric)),
                    flag, fmt(rel, 1), fmt(p, 3)))
        w('')

    w('=' * 100)
    w('INTERACTION: does the sensor change the platform gap? (A-B)|cond2 - (A-B)|cond1, Welch on per-run changes')
    w('=' * 100)
    for metric, label, scale in METRICS[:8]:
        w(label)
        for cb, ca, cl in contrasts:
            for ia, ib in pairs:
                da = scale * (series(data, cb, ROBOTS[ia][0], metric) - series(data, ca, ROBOTS[ia][0], metric))
                db = scale * (series(data, cb, ROBOTS[ib][0], metric) - series(data, ca, ROBOTS[ib][0], metric))
                d, lo, hi, _, _, _, p = welch(da, db)
                flag = '*' if lo > 0 or hi < 0 else ' '
                w('  {:<17} {:>13} vs {:<13} {:>9} [{:>9}, {:>9}]{}  p {}'.format(
                    cl, ROBOTS[ia][1], ROBOTS[ib][1], fmt(d, ndig(metric)), fmt(lo, ndig(metric)),
                    fmt(hi, ndig(metric)), flag, fmt(p, 3)))
        w('')

    w('=' * 100)
    w('RANKINGS (lowest first; for r, highest first)')
    w('=' * 100)
    for metric, label, _ in METRICS[:11]:
        rk = []
        for key, _, cname in CONDITIONS:
            m = [(np.nanmean(series(data, key, r, metric)), n) for r, n in ROBOTS]
            m.sort(reverse=metric.startswith('r_'))
            rk.append('{}: {}'.format(cname, ' < '.join(n for _, n in m) if not metric.startswith('r_')
                                      else ' > '.join(n for _, n in m)))
        w('{:<40} {}'.format(label, ' | '.join(rk)))
    txt = '\n'.join(lines) + '\n'
    io.open(os.path.join(out, 'lidar_conditions.txt'), 'w', encoding='utf-8').write(txt)
    print(txt)


def write_csv(data, out):
    with io.open(os.path.join(out, 'lidar_conditions_per_run.csv'), 'w', encoding='utf-8') as f:
        keys = [m for m, _, _ in METRICS]
        f.write('condition,robot,run,' + ','.join(keys) + '\n')
        for tag in sorted(data):
            c, r, run = tag.split('/')
            f.write('{},{},{},'.format(c, r, run) + ','.join(
                repr(data[tag].get(k, float('nan'))) for k in keys) + '\n')


def figure(data, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'differential': '#1f77b4', 'tracked': '#d62728', 'rocker_bogie': '#2ca02c'}
    labels = {m: l for m, l, _ in METRICS}
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
    for ax, metric in zip(axes.flat, FIG_METRICS):
        for k, (robot, rname) in enumerate(ROBOTS):
            for c, (key, _, _) in enumerate(CONDITIONS):
                x = series(data, key, robot, metric)
                xc = c + (k - 1) * 0.22
                ax.scatter(np.full(len(x), xc) + np.linspace(-0.05, 0.05, len(x)), x, s=10,
                           color=colors[robot], alpha=0.45, lw=0)
                n = np.isfinite(x).sum()
                h = stats.t.ppf(0.975, n - 1) * np.nanstd(x, ddof=1) / np.sqrt(n)
                ax.errorbar(xc, np.nanmean(x), yerr=h, fmt='o', ms=5, color=colors[robot],
                            capsize=3, label=rname if c == 0 else None)
        ax.set_xticks(range(len(CONDITIONS)))
        ax.set_xticklabels(['Instant.', 'Swept', 'Swept +\nde-skew'])
        ax.set_title(labels[metric], fontsize=9)
        ax.grid(alpha=0.3, axis='y')
    axes.flat[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    for ext in ('png', 'eps'):
        fig.savefig(os.path.join(out, 'lidar_conditions.' + ext), dpi=200)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', default=os.path.expanduser('~/metrics_VF_rays/fixed_trajectory'))
    ap.add_argument('--output_dir')
    ap.add_argument('--path', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   '..', 'config', 'reference_path_mine.yaml'))
    a = ap.parse_args()
    out = a.output_dir or os.path.join(a.results, 'lidar_conditions')
    os.makedirs(out, exist_ok=True)
    data = collect(a.results, load_path(a.path), os.path.join(out, 'per_run_cache.json'))
    write_csv(data, out)
    report(data, out)
    figure(data, out)


if __name__ == '__main__':
    main()
