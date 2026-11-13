#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Height at which each platform stops occluding its own lowest ring."""
from __future__ import print_function

import argparse
import math
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_parser as mp

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
SRC = os.path.join(ROOT, 'src')

SPAWN = {
    'differential': ('sdf', 'differential/model/differential/model.sdf'),
    'tracked': ('sdf', 'tracked/gazebo_continuous_track_example/model/'
                       'two_track_robot/model.sdf'),
    'rocker_bogie': ('xacro', 'rocker_bogie/urdf/rocker_bogie.xacro'),
}
MESH_ROOTS = [os.path.expanduser('~/.gazebo/models'), SRC]

WITH_SENSOR = {'camera_link', 'camera_optical_frame', 'imu_link'}

CAM_R = 0.05


def camera_origin(model):
    """Point the camera looks from, or None if the model has none."""
    for link in model.links.values():
        for s in link.sensors:
            if s.get('type') == 'camera':
                return link.pose.dot(s['pose'])[:3, 3]
    return None


def _stl_bbox(path):
    """(min, max) of an STL, binary or ascii."""
    with open(path, 'rb') as f:
        head = f.read(84)
        if len(head) < 84:
            return None
        n = struct.unpack('<I', head[80:84])[0]
        body = f.read()
    if len(body) >= 50 * n and n > 0:
        P = np.empty((n * 3, 3))
        for i in range(n):
            o = i * 50 + 12
            P[3 * i:3 * i + 3] = np.frombuffer(
                body[o:o + 36], dtype='<f4').reshape(3, 3)
        return P.min(axis=0), P.max(axis=0)
    txt = open(path, 'rb').read().decode('ascii', 'ignore')
    P = np.array([[float(x) for x in l.split()[1:4]]
                  for l in txt.splitlines() if l.strip().startswith('vertex')])
    return (P.min(axis=0), P.max(axis=0)) if len(P) else None


def _find_mesh(uri):
    rel = uri.replace('model://', '').replace('package://', '')
    for root in MESH_ROOTS:
        for cand in (os.path.join(root, rel),
                     os.path.join(root, *rel.split('/')[1:])):
            if os.path.isfile(cand):
                return cand
    for root in MESH_ROOTS:
        for dirpath, _, files in os.walk(root):
            if os.path.basename(rel) in files:
                return os.path.join(dirpath, os.path.basename(rel))
    return None


def points(geom, n=24):
    """Extreme points of a primitive, in its own frame."""
    t = geom['type']
    if t == 'box':
        sx, sy, sz = np.asarray(geom['size'], float) / 2.0
        return np.array([[x, y, z] for x in (-sx, sx)
                         for y in (-sy, sy) for z in (-sz, sz)])
    if t == 'cylinder':
        r, L = float(geom['radius']), float(geom['length']) / 2.0
        a = np.linspace(0, 2 * math.pi, n, endpoint=False)
        rim = np.stack([r * np.cos(a), r * np.sin(a), np.zeros(n)], axis=1)
        return np.vstack([rim + [0, 0, L], rim - [0, 0, L]])
    if t == 'sphere':
        r = float(geom['radius'])
        a = np.linspace(0, 2 * math.pi, n, endpoint=False)
        out = [[0, 0, r], [0, 0, -r]]
        for el in (-0.5, 0.0, 0.5):
            out += [[r * math.cos(el) * math.cos(t_), r * math.cos(el) * math.sin(t_),
                     r * math.sin(el)] for t_ in a]
        return np.array(out)
    if t == 'mesh':
        f = _find_mesh(geom.get('uri', ''))
        if not f:
            return None
        bb = _stl_bbox(f)
        if bb is None:
            return None
        lo, hi = bb
        s = np.asarray(geom.get('scale', (1, 1, 1)), float)
        lo, hi = lo * s, hi * s
        return np.array([[x, y, z] for x in (lo[0], hi[0])
                         for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    return None


def load_data(robot, rocker_drop=None):
    kind, rel = SPAWN[robot]
    path = os.path.join(SRC, rel)
    if kind == 'sdf':
        return mp.load_sdf(path), path
    args = ['xacro', '--inorder', path, 'differential:=false',
            'differential_linkage:=true', 'bogie_upper:=0.6', 'bogie_drop:=0.0']
    if rocker_drop is not None:
        args.append('rocker_drop:=%s' % rocker_drop)
    urdf = subprocess.check_output(args)
    tmp = tempfile.NamedTemporaryFile(suffix='.urdf', delete=False)
    tmp.write(urdf)
    tmp.close()
    sdf = subprocess.check_output(['gz', 'sdf', '-p', tmp.name],
                                  stderr=subprocess.PIPE)
    out = tempfile.NamedTemporaryFile(suffix='.sdf', delete=False)
    out.write(sdf)
    out.close()
    os.unlink(tmp.name)
    return mp.load_sdf(out.name), out.name


def ray_origin(model):
    """(sensor link, ray origin in the model frame)."""
    for name, link in model.links.items():
        for s in link.sensors:
            if s.get('type') == 'gpu_ray':
                T = link.pose.dot(s['pose'])
                return name, T[:3, 3]
    raise SystemExit('sin gpu_ray')


def cloud(model, exclude):
    """[(link, point)] of everything the sensor DOES see."""
    out = []
    no_mesh = set()
    for name, link in model.links.items():
        if name == exclude:
            continue
        geos = link.visuals or link.collisions
        for T, g in geos:
            P = points(g)
            if P is None:
                no_mesh.add((name, g.get('uri', g['type'])))
                continue
            W = link.pose.dot(T)
            for p in P:
                q = W.dot(np.append(p, 1.0))[:3]
                out.append((name, q))
    return out, no_mesh


def analyze(robot, ring, margin, rocker_drop=None, h_actual=0.6700):
    model, path = load_data(robot, rocker_drop)
    sensor_link, O = ray_origin(model)
    z_footprint = O[2] - h_actual
    pts, no_mesh = cloud(model, sensor_link)
    tan = math.tan(math.radians(ring + margin))
    tan0 = math.tan(math.radians(ring))

    worst_h, worst = -1e9, None
    worst_el, worst_el_link = -1e9, None
    cam_el, cam_link = -1e9, None
    O_cam = camera_origin(model)
    for name, q in pts:
        by_pos = O_cam is not None and np.linalg.norm(q - O_cam) <= CAM_R
        if name in WITH_SENSOR or by_pos:
            r = math.hypot(q[0] - O[0], q[1] - O[1])
            el = math.degrees(math.atan2(q[2] - O[2], r)) if r > 1e-9 else 90.0
            if el > cam_el:
                cam_el = el
                cam_link = 'camera on ' + name if by_pos else name
            continue
        r = math.hypot(q[0] - O[0], q[1] - O[1])
        z = q[2] - z_footprint
        h = z + r * tan
        if h > worst_h:
            worst_h, worst = h, (name, r, z)
        el = math.degrees(math.atan2(q[2] - O[2], r)) if r > 1e-9 else \
            (90.0 if q[2] > O[2] else -90.0)
        if el > worst_el:
            worst_el, worst_el_link = el, (name, r, z)
    return dict(robot=robot, path=path, sensor_link=sensor_link,
                n_links=len(model.links), n_pts=len(pts), no_mesh=no_mesh,
                z_footprint=z_footprint, h_min=worst_h, culpable=worst,
                elev=worst_el, elev_link=worst_el_link,
                current_margin=-ring - worst_el, tan0=tan0,
                cam_el=cam_el, cam_link=cam_link,
                cam_margin=-ring - cam_el if cam_link else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ring', type=float, default=15.0,
                    help='elevation of the lowest VLP-16 ring, degrees')
    ap.add_argument('--margin', type=float, default=4.2,
                    help='required margin, degrees')
    ap.add_argument('--rocker-drop', default=None)
    ap.add_argument('--robots', default='differential tracked rocker_bogie')
    a = ap.parse_args()

    print('lowest ring -%.1f deg, required margin %.1f deg\n' % (a.ring, a.margin))
    print('BODY (the only thing that rises relative to the sensor when it is lowered)')
    print('%-14s %-24s %6s %9s %9s %9s' %
          ('platform', 'worst occluder', 'r [m]', 'z [m]', 'elev', 'floor'))
    print('-' * 80)
    h_ref, worst, rows = 0.6700, 0.0, []
    for rb in a.robots.split():
        d = analyze(rb, a.ring, a.margin,
                    a.rocker_drop if rb == 'rocker_bogie' else None)
        worst = max(worst, d['h_min'])
        rows.append(d)
        n, r, z = d['culpable']
        el = math.degrees(math.atan2(z - h_ref, r)) if r > 1e-9 else -90.0
        print('%-14s %-24s %6.3f %9.4f %+8.2f  %8.4f' %
              (d['robot'], n[:24], r, z, el, d['h_min']))
        for miss in sorted(d['no_mesh']):
            print('%-14s   [warn] unresolved mesh: %s' % ('', miss))
    print('-' * 80)
    print('common LiDAR floor: %.4f m  (set by %s)'
          % (worst, max(rows, key=lambda f: f['h_min'])['robot']))
    print()
    print('SENSORS LOWERED WITH THE LIDAR (fixed angle, height independent)')
    for d in rows:
        if d['cam_link']:
            print('%-14s %-24s elev %+6.2f deg, margin %5.2f deg'
                  % (d['robot'], d['cam_link'], d['cam_el'], d['cam_margin']))
        else:
            print('%-14s (fused into base_link: the sensor does not see them)' % d['robot'])


if __name__ == '__main__':
    main()
