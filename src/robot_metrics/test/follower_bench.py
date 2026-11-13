#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline follower bench: tunes the integral action without Gazebo."""
import math
import os
import sys

import numpy as np
import pandas as pd
import yaml

ROUTE = ('/home/alessandro/journal_comparison/src/robot_metrics/config/'
        'reference_path_mine.yaml')
B = '/home/alessandro/metrics_output_rtf025_3robots/fixed_trajectory/sliced_lidar'
RUNS = [('differential', f'{B}/differential/run01'),
            ('tracked', f'{B}/tracked/run01'),
            ('rocker_bogie', f'{B}/rocker_bogie/run01')]

V_MAX = 0.5
W_MAX = 1.0
K_CURVE = 0.6
K_XTE = 2.5
XTE_CURV_MAX = 0.5
LA_MIN, LA_K, LA_MAX = 0.6, 1.6, 1.6
W_V_FLOOR = 0.10
MIN_AIM = 0.25
ALIGN_TH = 0.8
DT = 0.02
WARMUP_S = 5.0


def strip_unit(c):
    return c.rsplit('[', 1)[0].strip() if c.endswith(']') and '[' in c else c.strip()


def identify(run_dir):
    df = pd.read_csv(os.path.join(run_dir, 'metrics.csv')).rename(
        columns=lambda c: strip_unit(c))
    t = df['timestamp'].values
    t = t - t[0]
    m = t >= WARMUP_S
    t, cmd, w = t[m], df['cmd_vyaw'].values[m], df['angular_vel_z'].values[m]

    reasons, pesos = [], []
    i, n = 0, len(cmd)
    while i < n:
        j = i + 1
        while j < n and abs(cmd[j] - cmd[i]) <= 0.05:
            j += 1
        if t[j - 1] - t[i] >= 1.0 and abs(np.mean(cmd[i:j])) > 0.10:
            k = i + int(np.searchsorted(t[i:j] - t[i], 0.5))
            if j - k >= 3:
                reasons.append(np.mean(w[k:j]) / np.mean(cmd[i:j]))
                pesos.append(t[j - 1] - t[k])
        i = j
    g = float(np.average(reasons, weights=pesos))

    dt = float(np.median(np.diff(t)))
    best = (1e9, None)
    for tau in np.arange(0.05, 2.01, 0.05):
        a = math.exp(-dt / tau)
        y = np.empty_like(w)
        y[0] = w[0]
        for k in range(1, len(w)):
            y[k] = a * y[k - 1] + (1 - a) * g * cmd[k]
        e = float(np.mean((y - w) ** 2))
        if e < best[0]:
            best = (e, float(tau))
    return g, best[1], dt


def load_route():
    y = yaml.safe_load(open(ROUTE))

    def extract(o):
        if isinstance(o, dict):
            for k in ('path', 'points', 'waypoints', 'poses'):
                if k in o:
                    return extract(o[k])
        return o
    pts = extract(y)
    return np.array([[p['x'], p['y']] if isinstance(p, dict) else [p[0], p[1]]
                     for p in pts])


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def simulate(P, g, tau, k_i, laps=1, i_max=0.4):
    """Return (mean xte, p95, max, oscillation) following P."""
    n = len(P)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    largo = float(seg.sum())
    x, y, th = P[0, 0], P[0, 1], math.atan2(P[1, 1] - P[0, 1], P[1, 0] - P[0, 0])
    w_real = 0.0
    integral = 0.0
    v_prev = 0.0
    a = math.exp(-DT / tau)
    xtes, curvs = [], []
    travelled = 0.0
    steps = 0
    lim = int(laps * largo / (0.3 * DT))
    while travelled < laps * largo and steps < lim:
        steps += 1
        d = np.hypot(P[:, 0] - x, P[:, 1] - y)
        i = int(np.argmin(d))
        j0 = min(i, n - 2)
        tx, ty = P[j0 + 1] - P[j0]
        nx, ny = -ty, tx
        norm = math.hypot(nx, ny) or 1.0
        xte_s = ((x - P[j0, 0]) * nx + (y - P[j0, 1]) * ny) / norm
        xtes.append(abs(xte_s))

        L = min(LA_MAX, LA_MIN + LA_K * v_prev)
        k = i
        acc = 0.0
        while k < n - 1 and acc < L:
            acc += float(np.linalg.norm(P[k + 1] - P[k]))
            k += 1
        txp, typ = P[k]
        dx, dy = txp - x, typ - y
        lx = math.cos(th) * dx + math.sin(th) * dy
        ly = -math.sin(th) * dx + math.cos(th) * dy
        L2 = lx * lx + ly * ly
        aiming = L2 > MIN_AIM * MIN_AIM
        curv = 2.0 * ly / L2 if aiming else 0.0

        term = -(K_XTE * xte_s + k_i * integral)
        sat = abs(term) > XTE_CURV_MAX
        term = max(-XTE_CURV_MAX, min(XTE_CURV_MAX, term))
        if not (sat and term * (-xte_s) > 0) and aiming:
            integral += xte_s * DT
            integral = max(-i_max, min(i_max, integral))
        curv += term
        curvs.append(curv)

        head_err = abs(wrap(math.atan2(dy, dx) - th))
        v = V_MAX / (1.0 + K_CURVE * abs(curv))
        turning = aiming and head_err > ALIGN_TH
        if turning:
            v = 0.0
        w_cmd = curv * max(v, W_V_FLOOR)
        if turning:
            w_cmd = math.copysign(W_MAX, wrap(math.atan2(dy, dx) - th))
        w_cmd = max(-W_MAX, min(W_MAX, w_cmd))
        v = max(0.0, min(V_MAX, v))

        w_real = a * w_real + (1 - a) * g * w_cmd
        th = wrap(th + w_real * DT)
        x += v * math.cos(th) * DT
        y += v * math.sin(th) * DT
        travelled += v * DT
        v_prev = v

    xtes = np.array(xtes)
    c = np.array(curvs)
    crossings = int(np.sum(np.diff(np.sign(c)) != 0))
    return (float(xtes.mean()), float(np.percentile(xtes, 95)),
            float(xtes.max()), crossings / max(travelled, 1e-6))


def main():
    P = load_route()
    print('route: %d points, %.1f m\n' % (len(P), np.linalg.norm(
        np.diff(P, axis=0), axis=1).sum()))

    plants = {}
    print('%-14s %8s %8s' % ('plant', 'g', 'tau [s]'))
    for name, d in RUNS:
        g, tau, _ = identify(d)
        plants[name] = (g, tau)
        print('%-14s %8.3f %8.2f' % (name, g, tau))
    print()

    ks = [0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2]
    print('%-14s %6s %9s %9s %9s %11s' %
          ('plant', 'k_i', 'xte mean', 'xte p95', 'xte max', 'crossings/m'))
    for name, (g, tau) in plants.items():
        for k_i in ks:
            med, p95, mx, osc = simulate(P, g, tau, k_i)
            mark = '   <- hoy' if k_i == 0.0 else ''
            print('%-14s %6.1f %9.3f %9.3f %9.3f %11.2f%s' %
                  (name, k_i, med, p95, mx, osc, mark))
        print()


if __name__ == '__main__':
    main()
