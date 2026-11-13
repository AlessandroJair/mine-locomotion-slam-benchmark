#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Same metre of mine, different platform: does agitation cost heading accuracy?"""
import argparse
import io
import math
import os
import sys

import numpy as np
import yaml

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                          # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import slam_metrics as sm                                # noqa: E402
from metrics_io import (load_metrics, load_gt_highrate,  # noqa: E402
                        high_rate_windows)
from aggregate_runs import trim_warmup                   # noqa: E402

COLORS = {'rocker_bogie': '#2ca02c',
          'differential': '#1f77b4',
          'tracked': '#d62728'}
LABEL = {'rocker_bogie': 'Rocker–bogie',
         'differential': 'Differential',
         'tracked': 'Tracked'}
ORDER = ['rocker_bogie', 'differential', 'tracked']

matplotlib.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'cm',
    'font.size': 9,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.03,
})

WINDOW_S = 0.1


def load_path(p):
    d = yaml.safe_load(io.open(p, encoding='utf-8'))
    pts = np.array([[q['x'], q['y']] for q in d['points']])
    seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    return pts, s


def window_table(df, res, pts, s_of):
    """Per window (see WINDOW_S): route position, agitation and heading-error growth."""
    t = df['timestamp'].values
    t = t - t[0]
    n = min(len(t), len(res['ate_rot_series']))
    t = t[:n]
    e_ro = np.degrees(np.asarray(res['ate_rot_series'][:n], dtype=float))
    pitch = (df['gt_pitch'] if 'gt_pitch' in df.columns else df['pitch']).values[:n]
    roll = (df['gt_roll'] if 'gt_roll' in df.columns else df['roll']).values[:n]
    gx = df['gt_x'].values[:n]
    gy = df['gt_y'].values[:n]

    hr = load_gt_highrate(df.attrs.get('source', ''))
    hr_win = (high_rate_windows(hr, df['timestamp'].values[0], WINDOW_S)
              if hr is not None else {})

    edges = np.arange(0.0, t[-1] + WINDOW_S, WINDOW_S)
    idx = np.digitize(t, edges) - 1
    pos, agit, grow = [], [], []
    for k in range(len(edges) - 1):
        m = idx == k
        if m.sum() < (3 if hr_win else 5):
            continue
        cx, cy = float(np.mean(gx[m])), float(np.mean(gy[m]))
        j = int(np.argmin((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2))
        pos.append(float(s_of[j]))
        key = round(float(edges[k]), 6)
        if hr_win:
            if key not in hr_win:
                continue
            agit.append(math.degrees(hr_win[key][0]))
        else:
            agit.append(math.degrees(math.hypot(float(np.std(pitch[m])),
                                                float(np.std(roll[m])))))
        b = e_ro[m]
        grow.append(float(b[-1] - b[0]))
    return np.array(pos), np.array(agit), np.array(grow)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', required=True)
    ap.add_argument('--output_dir', required=True)
    ap.add_argument('--path', default='/home/alessandro/journal_comparison/'
                                      'src/robot_metrics/config/reference_path_mine.yaml')
    ap.add_argument('--bin-m', type=float, default=2.0)
    a = ap.parse_args()

    pts, s_of = load_path(a.path)
    print('path: %d points, %.1f m' % (len(pts), s_of[-1]))

    rows = []
    for robot in ORDER:
        for run in ('run01', 'run02'):
            p = os.path.join(a.results, robot, run, 'metrics.csv')
            if not os.path.exists(p):
                continue
            df = trim_warmup(load_metrics(p))
            res = sm.evaluate(df, rpe_delta_m=1.0)
            if res is None:
                continue
            pos, agit, grow = window_table(df, res, pts, s_of)
            rows.append((robot, run, pos, agit, grow))
            print('  %-13s %s  %4d windows' % (robot, run, len(pos)))

    nbin = int(math.ceil(s_of[-1] / a.bin_m))
    edges = np.arange(nbin + 1) * a.bin_m

    cell = {}
    for robot, run, pos, agit, grow in rows:
        b = np.clip(np.digitize(pos, edges) - 1, 0, nbin - 1)
        for k in range(nbin):
            m = b == k
            if m.sum() < 2:
                continue
            key = (robot, k)
            cell.setdefault(key, [[], []])
            cell[key][0].append(float(np.mean(agit[m])))
            cell[key][1].append(float(np.mean(grow[m])))

    usable = [k for k in range(nbin)
              if all((r, k) in cell for r in ORDER)]
    print('')
    print('%.1f m bins: %d total, %d with the three platforms'
          % (a.bin_m, nbin, len(usable)))

    A = np.array([[np.mean(cell[(r, k)][0]) for r in ORDER] for k in usable])
    G = np.array([[np.mean(cell[(r, k)][1]) for r in ORDER] for k in usable])

    Ac = A - A.mean(axis=1, keepdims=True)
    Gc = G - G.mean(axis=1, keepdims=True)

    r_within, _ = sm.pearson(Ac.ravel(), Gc.ravel())
    r_pooled, _ = sm.pearson(A.ravel(), G.ravel())

    rng = np.random.RandomState(0)
    boot = []
    for _ in range(2000):
        take = rng.randint(0, len(usable), len(usable))
        rr, _ = sm.pearson(Ac[take].ravel(), Gc[take].ravel())
        if not math.isnan(rr):
            boot.append(rr)
    lo, hi = np.percentile(boot, [2.5, 97.5])

    conc = sum(1 for i in range(len(usable))
               if int(np.argmax(A[i])) == int(np.argmax(G[i])))
    print('')
    print('agitation vs heading-error growth correlation')
    print('  pooled (position not controlled) r = %6.3f' % r_pooled)
    print('  WITHIN-BIN (position controlled)   r = %6.3f   CI95%% [%.3f, %.3f]'
          % (r_within, lo, hi))
    print('  %s' % ('EXCLUDES 0' if not (lo <= 0 <= hi) else 'includes 0'))
    print('')
    print('  the most agitated platform of the bin also has the most error:')
    print('    %d of %d bins (%.1f%%; chance would be 33.3%%)'
          % (conc, len(usable), 100.0 * conc / len(usable)))

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))

    ax = axes[0]
    for j, robot in enumerate(ORDER):
        ax.plot(Ac[:, j], Gc[:, j], 'o', color=COLORS[robot], markersize=3.5,
                alpha=0.6, label=LABEL[robot])
    if len(Ac.ravel()) > 2:
        z = np.polyfit(Ac.ravel(), Gc.ravel(), 1)
        xs = np.linspace(Ac.min(), Ac.max(), 10)
        ax.plot(xs, np.polyval(z, xs), '-', color='0.2', linewidth=1.4)
    ax.axhline(0, color='0.5', linewidth=0.7, linestyle=':')
    ax.axvline(0, color='0.5', linewidth=0.7, linestyle=':')
    ax.set_xlabel('Agitation, deviation from\nthe bin mean (deg)')
    ax.set_ylabel('Heading-error growth,\ndeviation from the bin mean (deg)')
    ax.set_title('(a) position-matched, $r=%.3f$ [%.3f, %.3f]'
                 % (r_within, lo, hi), fontsize=9)
    ax.legend(fontsize=7)

    ax = axes[1]
    x = np.array([edges[k] for k in usable])
    for j, robot in enumerate(ORDER):
        ax.plot(x, A[:, j], '-', color=COLORS[robot], linewidth=1.1,
                label=LABEL[robot])
    ax.set_xlabel('Position along the route (m)')
    ax.set_ylabel('Agitation in the bin (deg)')
    ax.set_title('(b) where each platform is shaken', fontsize=9)
    ax.legend(fontsize=7)

    fig.tight_layout()
    if not os.path.isdir(a.output_dir):
        os.makedirs(a.output_dir)
    for ext in ('eps', 'png'):
        fig.savefig(os.path.join(a.output_dir, 'position_matched.%s' % ext),
                    dpi=200)
    plt.close(fig)
    print('')
    print('figure: %s/position_matched.{eps,png}' % a.output_dir)


if __name__ == '__main__':
    main()
