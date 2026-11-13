#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chassis agitation against SLAM HEADING error - the relationship the"""
import argparse
import math
import os
import sys

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                          # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import slam_metrics as sm                                # noqa: E402
from metrics_io import (load_metrics, load_gt_highrate,  # noqa: E402
                        high_rate_windows, vibration_rms)
from aggregate_runs import trim_warmup                   # noqa: E402

COLORS = {'rocker_bogie': '#2ca02c',
          'differential': '#1f77b4',
          'tracked': '#d62728'}
LABEL = {'rocker_bogie': 'Rocker–bogie',
         'differential': 'Differential',
         'tracked': 'Tracked'}
ORDER = ['rocker_bogie', 'differential', 'tracked']
MARKERS = {'run01': 'o', 'run02': '^'}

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


def _window_label():
    """'100 ms' or '1 s', from WINDOW_S."""
    return ('%.0f ms' % (WINDOW_S * 1000.0) if WINDOW_S < 1.0
            else '%g s' % WINDOW_S)


def windows(df, res):
    """Per-window agitation, vibration, and growth of both error channels."""
    t = df['timestamp'].values
    t = t - t[0]
    n = min(len(t), len(res['ate_trans_series']), len(res['ate_rot_series']))
    t = t[:n]
    e_tr = np.asarray(res['ate_trans_series'][:n], dtype=float)
    e_ro = np.degrees(np.asarray(res['ate_rot_series'][:n], dtype=float))
    pitch = (df['gt_pitch'] if 'gt_pitch' in df.columns else df['pitch']).values[:n]
    roll = (df['gt_roll'] if 'gt_roll' in df.columns else df['roll']).values[:n]

    hr = load_gt_highrate(df.attrs.get('source', ''))
    hr_win = (high_rate_windows(hr, df['timestamp'].values[0], WINDOW_S)
              if hr is not None else {})

    edges = np.arange(0.0, t[-1] + WINDOW_S, WINDOW_S)
    idx = np.digitize(t, edges) - 1
    agit, g_ro, g_tr = [], [], []
    for k in range(len(edges) - 1):
        m = idx == k
        if m.sum() < (3 if hr_win else 5):
            continue
        key = round(float(edges[k]), 6)
        if hr_win:
            if key not in hr_win:
                continue
            agit.append(math.degrees(hr_win[key][0]))
        else:
            agit.append(math.degrees(math.hypot(float(np.std(pitch[m])),
                                                float(np.std(roll[m])))))
        a, b = e_tr[m], e_ro[m]
        g_tr.append(float(a[-1] - a[0]))
        g_ro.append(float(b[-1] - b[0]))
    return np.array(agit), np.array(g_ro), np.array(g_tr)


def collect(results_dir):
    out = []
    for robot in ORDER:
        for run in ('run01', 'run02'):
            p = os.path.join(results_dir, robot, run, 'metrics.csv')
            if not os.path.exists(p):
                continue
            df = trim_warmup(load_metrics(p))
            res = sm.evaluate(df, rpe_delta_m=1.0)
            if res is None:
                continue
            agit, g_ro, g_tr = windows(df, res)
            out.append({
                'robot': robot, 'run': run,
                'agit': agit, 'g_ro': g_ro, 'g_tr': g_tr,
                'ate_rot': res.get('ate_origin_rot_rmse_deg',
                                   math.degrees(res.get('ate_origin_rot_rmse', float('nan')))),
                'vib': vibration_rms(df, '%s %s' % (robot, run)),
            })
            print('  %-13s %s  %4d windows' % (robot, run, len(agit)))
    return out


def panel_trend(ax, data):
    """Binned mean heading-error growth against agitation."""
    bin_x, bin_y, bin_e, all_agit = [], [], [], []
    for robot in ORDER:
        runs = [d for d in data if d['robot'] == robot]
        if not runs:
            continue
        agit = np.concatenate([d['agit'] for d in runs])
        g_ro = np.concatenate([d['g_ro'] for d in runs])
        all_agit.append(agit)
        c = COLORS[robot]
        ax.plot(agit, g_ro, '.', color=c, alpha=0.10, markersize=2,
                rasterized=True)
        qs = np.quantile(agit, np.linspace(0, 1, 11))
        qs = np.unique(qs)
        xs, ys, es = [], [], []
        for lo, hi in zip(qs[:-1], qs[1:]):
            m = (agit >= lo) & (agit < hi)
            if m.sum() < 5:
                continue
            xs.append(float(np.mean(agit[m])))
            ys.append(float(np.mean(g_ro[m])))
            es.append(float(np.std(g_ro[m]) / math.sqrt(m.sum())))
        ax.errorbar(xs, ys, yerr=es, color=c, marker='o', markersize=3.5,
                    linewidth=1.3, capsize=2, label=LABEL[robot])
        bin_x.extend(xs)
        bin_y.extend(ys)
        bin_e.extend(es)
    ax.axhline(0.0, color='0.4', linewidth=0.7, linestyle=':')

    allb = np.array(bin_y)
    alle = np.array(bin_e)
    if len(allb):
        lo = float(np.min(allb - alle))
        hi = float(np.max(allb + alle))
        pad = max(0.05, 0.25 * (hi - lo))
        ax.set_ylim(lo - pad, hi + pad)
    if len(bin_x):
        ax.set_xlim(0.0, float(np.percentile(np.concatenate(all_agit), 98)))
    ax.set_xlabel('Attitude agitation per ' + _window_label() +
                  ' window,' + chr(10) +
                  r'$\sqrt{\sigma_\theta^2+\sigma_\phi^2}$ (deg)')
    ax.set_ylabel('Heading-error growth\nin the window (deg)')
    ax.set_title('(a) binned trend', fontsize=9)
    ax.legend(fontsize=7, loc='upper left')


def panel_forest(ax, data):
    """Every run's r, with its bootstrap CI, for both response channels."""
    rows = []
    for d in data:
        r_ro, _ = sm.pearson(d['agit'], d['g_ro'])
        ci_ro = sm.bootstrap_ci(d['agit'], d['g_ro'])
        r_tr, _ = sm.pearson(d['agit'], d['g_tr'])
        ci_tr = sm.bootstrap_ci(d['agit'], d['g_tr'])
        rows.append((d, r_ro, ci_ro, r_tr, ci_tr))

    y = np.arange(len(rows))[::-1]
    for k, (d, r_ro, ci_ro, r_tr, ci_tr) in enumerate(rows):
        c = COLORS[d['robot']]
        yy = y[k]
        ax.plot([ci_ro[0], ci_ro[1]], [yy + 0.16, yy + 0.16], color=c,
                linewidth=1.4, solid_capstyle='butt')
        ax.plot([r_ro], [yy + 0.16], 'o', color=c, markersize=5)
        ax.plot([ci_tr[0], ci_tr[1]], [yy - 0.16, yy - 0.16], color=c,
                linewidth=1.0, alpha=0.45, solid_capstyle='butt')
        ax.plot([r_tr], [yy - 0.16], 's', color=c, markersize=3.5, alpha=0.45)
    ax.axvline(0.0, color='0.3', linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(['%s %s' % (LABEL[d['robot']].split(' ')[0], d['run'])
                        for d, _, _, _, _ in rows], fontsize=7)
    ax.set_xlabel('Pearson $r$ with 95% bootstrap CI')
    ax.set_title('(b) per run: heading (filled) vs position (faded)',
                 fontsize=9)


def panel_between(ax, data):
    """The strong signal: between platforms."""
    for d in data:
        ax.plot(d['vib'], d['ate_rot'], MARKERS[d['run']],
                color=COLORS[d['robot']], markersize=7,
                label='%s %s' % (LABEL[d['robot']], d['run']))
    for robot in ORDER:
        runs = [d for d in data if d['robot'] == robot]
        if len(runs) > 1:
            ax.plot([r['vib'] for r in runs], [r['ate_rot'] for r in runs],
                    '-', color=COLORS[robot], alpha=0.35, linewidth=1.0)
    ax.set_xlabel(r'Vibration RMS, $|a_{\rm gt}|$ (m/s$^2$)')
    ax.set_ylabel('ATE rotational RMSE (deg)')
    ax.set_title('(c) between platforms', fontsize=9)
    ax.legend(fontsize=6.5, loc='upper left')


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', required=True)
    ap.add_argument('--output_dir', required=True)
    a = ap.parse_args()

    print('reading runs...')
    data = collect(a.results)
    if not data:
        sys.exit('ABORT: no runs found in %s' % a.results)

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.5))
    panel_trend(axes[0], data)
    panel_forest(axes[1], data)
    panel_between(axes[2], data)
    fig.tight_layout()

    if not os.path.isdir(a.output_dir):
        os.makedirs(a.output_dir)
    for ext in ('eps', 'png'):
        fig.savefig(os.path.join(a.output_dir, 'agitation_vs_heading.%s' % ext),
                    dpi=200)
    plt.close(fig)

    print('')
    print('%-13s %6s %8s %8s' % ('robot', 'run', 'r(head)', 'r(pos)'))
    signs = []
    for d in data:
        r_ro, _ = sm.pearson(d['agit'], d['g_ro'])
        r_tr, _ = sm.pearson(d['agit'], d['g_tr'])
        signs.append(r_ro)
        print('%-13s %6s %8.3f %8.3f' % (d['robot'], d['run'], r_ro, r_tr))
    s = np.array(signs)
    print('')
    print('r(heading): mean %.3f, range [%.3f, %.3f], %d of %d positive'
          % (s.mean(), s.min(), s.max(), (s > 0).sum(), len(s)))
    print('figure written to %s/agitation_vs_heading.{eps,png}' % a.output_dir)


if __name__ == '__main__':
    main()
