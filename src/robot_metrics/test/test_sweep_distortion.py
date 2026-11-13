#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline test of sweep_distortion.py.  No ROS, no Gazebo."""
import math
import sys

import numpy as np

SCRIPTS = '/home/alessandro/journal_comparison/src/robot_metrics/scripts'
sys.path.insert(0, SCRIPTS)

from sweep_distortion import deform, deskew, phase, quat_mat, slerp  # noqa

REV = 0.1
SECTORS = 360
V = np.array([0.45, 0.03, 0.0])
OMEGA = math.radians(10.0)
N = 20000


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rotx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


X0 = np.array([7.0, -3.0, 0.9])
R0 = rotz(0.7).dot(rotx(0.05))


def pose_real(us):
    """Analytic WORLD pose of the sensor at sweep fraction us."""
    t = us * REV
    return rotz(OMEGA * t).dot(R0), X0 + V * t


def fails(msg):
    print('  FAIL: ' + msg)
    return 1


def main():
    rng = np.random.default_rng(0)
    d = rng.normal(size=(N, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    d[:, 2] *= 0.25
    P = X0 + d * rng.uniform(2.0, 20.0, size=(N, 1))

    Rs0, xs0 = pose_real(0.0)
    ref = (P - xs0).dot(Rs0)

    u = phase(ref[:, 0], ref[:, 1], 0.0, +1.0)
    err = 0

    got = deform(ref, u, SECTORS, pose_real)
    k = np.minimum((u * SECTORS).astype(np.int64), SECTORS - 1)
    us_c = (k + 0.5) / SECTORS
    wants = np.empty_like(ref)
    for s in np.unique(k):
        sel = k == s
        Ri, xi = pose_real((s + 0.5) / SECTORS)
        wants[sel] = (P[sel] - xi).dot(Ri)
    dmax = float(np.abs(got - wants).max())
    print('1. against the truth    : max |deform - real measurement| = %.3e m' % dmax)
    if dmax > 1e-9:
        err |= fails('deform() does not reproduce what the sensor would measure')

    cont = np.empty_like(ref)
    for i in range(0, N, 97):
        Ri, xi = pose_real(u[i])
        cont[i] = (P[i] - xi).dot(Ri)
    sub = slice(0, N, 97)
    dq = float(np.abs(got[sub] - cont[sub]).max())
    print('   quantisation over %d sectors: %.2f mm' % (SECTORS, dq * 1000.0))
    if dq > 0.005:
        err |= fails('the sector quantisation exceeds 5 mm')

    lap = deskew(got, u, SECTORS, pose_real)
    dv = float(np.abs(lap - ref).max())
    print('2. round trip           : max |deskew(deform(p)) - p| = %.3e m' % dv)
    if dv > 1e-9:
        err |= fails('the round trip does not close; check the sign')

    occupied = len(np.unique(k))
    print('3. coverage             : %d/%d sectors with points, u in '
          '[%.4f, %.4f]' % (occupied, SECTORS, u.min(), u.max()))
    if occupied < SECTORS:
        err |= fails('%d sectors left empty' % (SECTORS - occupied))

    u_inv = phase(ref[:, 0], ref[:, 1], 0.0, -1.0)
    got_inv = deform(ref, u_inv, SECTORS, pose_real)
    dif = float(np.abs(got - got_inv).max())
    print('4. chirality            : reversing the direction moves the points '
          'up to %.1f mm' % (dif * 1000.0))
    if dif < 1e-4:
        err |= fails('reversing ~rotor_dir changes nothing; the parameter does not '
                     'do what it says')
    comp = np.abs((u + u_inv) - 1.0)
    comp = np.minimum(comp, np.abs(comp - 1.0))
    if float(comp.max()) > 1e-9:
        err |= fails('phase() is not symmetric when the direction is reversed')

    offset = np.linalg.norm(got - ref, axis=1)
    print('5. magnitude            : mean displacement %.1f mm, '
          'p95 %.1f mm, max %.1f mm'
          % (offset.mean() * 1000.0, np.percentile(offset, 95) * 1000.0,
             offset.max() * 1000.0))
    if not (0.001 < offset.mean() < 0.5):
        err |= fails('the distortion is not in the centimetre range')

    t = u * REV
    print('6. time channel         : offsets %.4f..%.4f s of a '
          '%.3f s sweep' % (t.min(), t.max(), REV))
    if not (t.min() >= 0.0 and t.max() < REV + 1e-12):
        err |= fails('the offsets fall outside [0, T)')

    q = np.array([0.0, 0.0, math.sin(0.35), math.cos(0.35)])
    dm = float(np.abs(quat_mat(q) - rotz(0.7)).max())
    dh = float(np.abs(quat_mat(slerp([0, 0, 0, 1], q, 0.5))
                      - rotz(0.35)).max())
    print('7. quaternions          : quat_mat %.2e, slerp at half %.2e'
          % (dm, dh))
    if max(dm, dh) > 1e-12:
        err |= fails('quat_mat/slerp do not match the expected rotation')

    print('\n%s' % ('ALL OK' if not err else 'FAILURES'))
    return err


if __name__ == '__main__':
    sys.exit(main())
