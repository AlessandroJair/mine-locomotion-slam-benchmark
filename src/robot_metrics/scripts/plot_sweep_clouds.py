#!/usr/bin/env python3
"""3D overlay, per moment s, of the clouds taken at pose s: instant, parts and model."""

import argparse
import os

import numpy as np
from scipy.spatial.transform import Rotation

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                           # noqa: E402

matplotlib.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'cm',
    'font.size': 9, 'axes.labelsize': 9,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 8,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03,
})

SOURCES = (('instant', 'instant', '#2ecc71', 1.0),
           ('truth', 'parts (360 captures)', '#ef7d22', 14.0),
           ('model', 'model (formula)', '#3498db', 3.0))


def plot(path, moments, out_dir, elev, azim, rng):
    name = os.path.splitext(os.path.basename(path))[0]
    z = np.load(path)
    n = len(z['pose_x'])
    fig = plt.figure(figsize=(3.2 * len(moments), 3.6))
    for i, f in enumerate(moments):
        s = max(0, min(n - 1, int(round(f * n)) - 1))
        ax = fig.add_subplot(1, len(moments), i + 1, projection='3d', computed_zorder=False)
        for key, label, color, size in SOURCES:
            k = 'instant_sweep' if key == 'instant' else key
            if k not in z.files:
                continue
            p = z[k][z[key + '_sector'] == s]
            p = p[np.abs(p[:, :2]).max(1) <= rng]
            ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=size, c=color, lw=0,
                       depthshade=False, rasterized=True, label=label)
        ax.set_xlim(-rng, rng)
        ax.set_ylim(-rng, rng)
        ax.set_box_aspect((1, 1, 0.35))
        ax.locator_params(axis='z', nbins=3)
        ax.view_init(elev, azim)
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        ax.set_zlabel('z (m)')
        x = z['pose_x'][s]
        rpy = np.degrees(Rotation.from_matrix(z['pose_R'][s]).as_euler('xyz'))
        ax.set_title('%s, pose %d/%d\nx %.2f, y %.2f, z %.2f m\nroll %.1f, pitch %.1f, '
                     'yaw %.1f deg' % (name.replace('_', ' '), s + 1, n, *x, *rpy),
                     fontsize=8)
    h, l = fig.axes[-1].get_legend_handles_labels()
    leg = fig.legend(h, l, loc='lower center', ncol=3, frameon=False)
    for hd in leg.legend_handles:
        hd.set_sizes([30])
    fig.subplots_adjust(bottom=0.12, wspace=0.05)
    for ext in ('png', 'eps'):
        fig.savefig(os.path.join(out_dir, '%s.%s' % (name, ext)), dpi=300)
    plt.close(fig)
    print('%s: %s' % (name, ', '.join('%.0f%%' % (100 * f) for f in moments)))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--input', default=os.path.expanduser('~/sweep_raycast_motions'))
    a.add_argument('--output-dir')
    a.add_argument('--motions', help='npz names, comma separated (default: all in input)')
    a.add_argument('--moments', default='0.25,0.5,0.75,1.0',
                   help='sweep fractions, comma separated')
    a.add_argument('--elev', type=float, default=35.0)
    a.add_argument('--azim', type=float, default=-60.0)
    a.add_argument('--range', type=float, default=8.0, help='half width of the view (m)')
    a = a.parse_args()
    out_dir = a.output_dir or os.path.join(a.input, 'figures')
    os.makedirs(out_dir, exist_ok=True)
    moments = [float(x) for x in a.moments.split(',')]
    names = ([m.strip() for m in a.motions.split(',')] if a.motions else
             sorted(f[:-4] for f in os.listdir(a.input) if f.endswith('.npz')))
    for m in names:
        path = os.path.join(a.input, m + '.npz')
        if os.path.exists(path):
            plot(path, moments, out_dir, a.elev, a.azim, a.range)
        else:
            print('%s: missing %s' % (m, path))
    print('figures in %s' % out_dir)


if __name__ == '__main__':
    main()
