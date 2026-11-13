#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Mean instantaneous ATE against agitation and against vibration."""
from __future__ import print_function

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
from metrics_io import load_metrics, load_gt_highrate    # noqa: E402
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

N_BINS = 10


def collect(results_dir):
    """[(robot, run, windows)] for every run found."""
    out = []
    for robot in ORDER:
        for run in sorted(os.listdir(os.path.join(results_dir, robot))
                          if os.path.isdir(os.path.join(results_dir, robot))
                          else []):
            p = os.path.join(results_dir, robot, run, 'metrics.csv')
            if not os.path.isfile(p):
                continue
            df = trim_warmup(load_metrics(p))
            res = sm.evaluate(df, rpe_delta_m=1.0)
            if res is None:
                continue
            hr = load_gt_highrate(p)
            corr = sm.stability_error_correlation(
                df, res['ate_trans_series'], hr=hr,
                ate_rot=res.get('ate_rot_series'))
            if corr is None or not corr['windows']:
                continue
            out.append((robot, run, corr))
            print('  %-13s %-8s %5d windows of %.0f ms'
                  % (robot, run, len(corr['windows']),
                     corr['window_s'] * 1000.0))
    return out


def binned(x, y, n=N_BINS):
    """Mean of y in deciles of x.  Returns (centres, means, errors)."""
    x, y = np.asarray(x), np.asarray(y)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < n * 2:
        return None, None, None
    edges = np.percentile(x, np.linspace(0, 100, n + 1))
    edges[-1] += 1e-9
    cx, cy, ce = [], [], []
    for k in range(n):
        m = (x >= edges[k]) & (x < edges[k + 1])
        if m.sum() < 3:
            continue
        cx.append(float(np.mean(x[m])))
        cy.append(float(np.mean(y[m])))
        ce.append(float(np.std(y[m]) / math.sqrt(m.sum())))
    return np.array(cx), np.array(cy), np.array(ce)


def panel(ax, data, key_x, key_y, xlabel, ylabel, scale_x=1.0,
          scale_y=1.0, pct=98.0):
    all_x = []
    for robot, run, corr in data:
        w = corr['windows']
        x = np.array([r[key_x] for r in w]) * scale_x
        y = np.array([r[key_y] for r in w]) * scale_y
        all_x.append(x[np.isfinite(x)])
        c = COLORS.get(robot, '#666666')
        ax.plot(x, y, '.', color=c, alpha=0.06, markersize=1.5,
                rasterized=True)
        bx, by, be = binned(x, y)
        if bx is None:
            continue
        ax.errorbar(bx, by, yerr=be, color=c, marker='o', markersize=3.5,
                    linewidth=1.2, capsize=2,
                    label='%s %s' % (LABEL.get(robot, robot), run))
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() > 10:
            r = float(np.corrcoef(x[ok], y[ok])[0, 1])
            ax.annotate('r = %+.3f' % r, xy=(0.97, 0.05),
                        xycoords='axes fraction', ha='right', fontsize=7,
                        color=c)
    if all_x:
        together = np.concatenate(all_x)
        if len(together) > 20:
            hi = float(np.percentile(together, pct))
            if hi > 0:
                ax.set_xlim(0.0, hi * 1.05)
                outside = int((together > hi).sum())
                if outside:
                    ax.annotate('%d windows off scale' % outside,
                                xy=(0.97, 0.93), xycoords='axes fraction',
                                ha='right', fontsize=6, color='#666666')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', required=True)
    ap.add_argument('--output_dir', required=True)
    a = ap.parse_args()

    print('reading runs from %s' % a.results)
    data = collect(a.results)
    if not data:
        print('no usable runs'); return 1

    w_ms = data[0][2]['window_s'] * 1000.0
    vent = ('%.0f ms' % w_ms) if w_ms < 1000 else ('%g s' % (w_ms / 1000.0))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    ag = 'Attitude agitation per %s window (deg)' % vent

    panel(axes[0], data, 'attitude_agitation_rad', 'ate_mean_m',
          ag, 'Mean instantaneous' + chr(10) + 'ATE translation (m)',
          scale_x=180.0 / math.pi)
    panel(axes[1], data, 'attitude_agitation_rad', 'ate_rot_mean_deg',
          ag, 'Mean instantaneous' + chr(10) + 'ATE rotation (deg)',
          scale_x=180.0 / math.pi)

    axes[0].set_title('(a) translation', fontsize=9)
    axes[1].set_title('(b) rotation', fontsize=9)

    h, l = axes[0].get_legend_handles_labels()
    if h:
        fig.legend(h, l, loc='upper center', ncol=min(3, len(l)),
                   fontsize=7, frameon=False,
                   bbox_to_anchor=(0.5, 1.02))
    fig.suptitle('Mean instantaneous ATE against chassis attitude '
                 'agitation', fontsize=10, y=1.12)
    fig.tight_layout()

    if not os.path.isdir(a.output_dir):
        os.makedirs(a.output_dir)
    for ext in ('png', 'eps'):
        fig.savefig(os.path.join(a.output_dir, 'ate_vs_attitude.%s' % ext),
                    dpi=200 if ext == 'png' else None)
    print('figure written to %s/ate_vs_attitude.{png,eps}' % a.output_dir)
    return 0


if __name__ == '__main__':
    sys.exit(main())
