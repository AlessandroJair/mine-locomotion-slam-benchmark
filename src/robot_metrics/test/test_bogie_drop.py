#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Test of the bogie_drop arg.  No ROS, no Gazebo: xacro only."""
import io
import math
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
XACRO = os.path.join(ROOT, 'src', 'rocker_bogie', 'urdf', 'rocker_bogie.xacro')
LAUNCH = os.path.join(ROOT, 'src', 'rocker_bogie', 'launch',
                      'lcmine_rocker_bogie_world.launch')

WHEELS = ['Rueda_1_1', 'Rueda_2_1', 'Rueda_3_1', 'Rueda_4_1', 'Rueda_5_1', 'Rueda_6_1']
PIVOTS = ['Acople_Rodamiento_1_1', 'Acople_Rodamiento_2_1']
TOL = 1e-9

failures = []


def check(cond, msg):
    print(('  OK   ' if cond else '  FAIL ') + msg)
    if not cond:
        failures.append(msg)


def generate(drop, rocker=None):
    """Flat URDF with bogie_drop=drop and the other args as in the launch."""
    cmd = ['xacro', '--inorder', XACRO,
           'differential:=false', 'differential_linkage:=true',
           'bogie_upper:=0.6', 'bogie_drop:=%s' % drop]
    if rocker is not None:
        cmd.append('rocker_drop:=%s' % rocker)
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        sys.exit('xacro failed with bogie_drop=%s rocker_drop=%s:\n%s'
                 % (drop, rocker, p.stderr.decode()))
    return p.stdout.decode()


def tree(urdf):
    """{child_link: (parent_link, (x, y, z))} of every joint."""
    t = {}
    for m in re.finditer(r'<joint name="([^"]+)"[^>]*>(.*?)</joint>', urdf, re.S):
        body = m.group(2)
        o = re.search(r'<origin[^>]*xyz="([^"]*)"', body)
        p = re.search(r'<parent link="([^"]+)"', body)
        h = re.search(r'<child link="([^"]+)"', body)
        if not (o and p and h):
            continue
        if h.group(1) == 'chassis_link':
            continue
        t[h.group(1)] = (p.group(1), tuple(float(v) for v in o.group(1).split()))
    return t


def pos(t, link, extra=None):
    """Link position in base_link at zero deflection."""
    xyz = [0.0, 0.0, 0.0] if extra is None else list(extra)
    seen = set()
    while link in t and link not in seen:
        seen.add(link)
        parent, o = t[link]
        xyz = [a + b for a, b in zip(xyz, o)]
        link = parent
    return tuple(xyz)


TOL_IMU = 0.002


def masses(urdf):
    """{link: (mass, inertial origin)} of the links with mass."""
    L = {}
    for m in re.finditer(r'<link name="([^"]+)">(.*?)</link>', urdf, re.S):
        n, b = m.group(1), m.group(2)
        ms = re.search(r'<mass value="([^"]*)"', b)
        o = re.search(r'<inertial>(?:<!--.*?-->|\s)*<origin[^>]*xyz="([^"]*)"',
                      b, re.S)
        if ms and float(ms.group(1)) > 0:
            L[n] = (float(ms.group(1)),
                    tuple(float(v) for v in o.group(1).split()) if o else (0.0, 0.0, 0.0))
    return L


def centre_of_mass(t, L, without='imu_link'):
    """Vehicle CM WITHOUT one link (the IMU sits at the CM of the rest)."""
    M = 0.0
    S = [0.0, 0.0, 0.0]
    for n, (m, c) in L.items():
        if n == without:
            continue
        q = pos(t, n, c)
        M += m
        S = [a + m * b for a, b in zip(S, q)]
    return tuple(v / M for v in S)


print('1. wheels and arms do NOT move when the pivot is lowered')
DROP = 0.10
t0, t1 = tree(generate(0.0)), tree(generate(DROP))
for w in WHEELS:
    a, b = pos(t0, w), pos(t1, w)
    d = max(abs(x - y) for x, y in zip(a, b))
    check(d < TOL, '%-10s still (offset %.2e m)' % (w, d))

for piv, med, tra in [('Acople_Rodamiento_2_1', 'Rueda_3_1', 'Rueda_5_1'),
                      ('Acople_Rodamiento_1_1', 'Rueda_4_1', 'Rueda_2_1')]:
    for w in (med, tra):
        a = pos(t0, w)[0] - pos(t0, piv)[0]
        b = pos(t1, w)[0] - pos(t1, piv)[0]
        check(abs(a - b) < TOL,
              'arm %s->%-10s stays at %+.4f m' % (piv, w, b))

print('\n2. the pivot DOES drop, by exactly the amount')
for piv in PIVOTS:
    dz = pos(t0, piv)[2] - pos(t1, piv)[2]
    check(abs(dz - DROP) < TOL, '%s drops %.4f m (asked %.4f)' % (piv, dz, DROP))
    dxy = max(abs(pos(t0, piv)[i] - pos(t1, piv)[i]) for i in (0, 1))
    check(dxy < TOL, '%s does not move in x or y' % piv)

R = 0.178
h0 = pos(t0, 'Acople_Rodamiento_2_1')[2] - pos(t0, 'Rueda_3_1')[2] + R
h1 = pos(t1, 'Acople_Rodamiento_2_1')[2] - pos(t1, 'Rueda_3_1')[2] + R
print('     K = h_footprint/r : %.2f -> %.2f  (%.0f %% less)'
      % (h0 / R, h1 / R, 100 * (1 - h1 / h0)))
check(h1 < h0, 'the lever gets shorter')
check(h1 > R - TOL, 'the lever stays above r = %.3f m (the footprint is always '
                    'one radius below the axle)' % R)

_xac = io.open(XACRO, newline='').read()
_rd = float(re.search(r'<xacro:arg name="rocker_drop" default="([^"]*)"',
                      _xac).group(1))
BOGIE_STOP = 0.351444 - max(0.0, _rd - 0.170395)
print('     bogie_drop stop with rocker_drop %.6f: %.6f m' % (_rd, BOGIE_STOP))
check(DROP <= BOGIE_STOP,
      'the drop this test uses (%.3f) fits under the stop' % DROP)
_height = pos(tree(generate(BOGIE_STOP)), 'Acople_Rodamiento_2_1')[2] \
    - pos(tree(generate(BOGIE_STOP)), 'Rueda_3_1')[2]
check(abs(_height) < 1e-5,
      'at the stop the bogie pivot lies in the axle plane '
      '(%.2e m), i.e. K = 1.00' % _height)

print('\n3. the arg default is what spawns, and xacro and launch agree')
xac = io.open(XACRO, newline='').read()
def_xacro = re.search(r'<xacro:arg name="bogie_drop" default="([^"]*)"', xac).group(1)
def_launch = re.search(r'<arg name="bogie_drop" default="([^"]*)"',
                       io.open(LAUNCH, newline='').read()).group(1)
check(float(def_xacro) == float(def_launch),
      'xacro default %s == launch default %s' % (def_xacro, def_launch))
no_arg_urdf = subprocess.run(['xacro', '--inorder', XACRO,
                          'differential:=false', 'differential_linkage:=true',
                          'bogie_upper:=0.6'],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout.decode()
check(no_arg_urdf == generate(def_xacro),
      'bogie_drop:=%s reproduces the default model byte for byte' % def_xacro)
check(generate(def_xacro) != generate(DROP), 'and another value gives another model (the arg arrives)')

print('\n4. the IMU follows the centre of mass')
for d in (0.0, 0.060, 0.120, 0.178):
    u = generate(d)
    tt, LL = tree(u), masses(u)
    imu = pos(tt, 'imu_link')
    cm = centre_of_mass(tt, LL)
    arm = sum((a - b) ** 2 for a, b in zip(imu, cm)) ** 0.5
    check(arm < TOL_IMU,
          'drop %.3f -> IMU z %+.6f, CM z %+.6f, arm %.2f mm (limit %.0f)'
          % (d, imu[2], cm[2], 1000 * arm, 1000 * TOL_IMU))

MASS_SCALE = 0.474039
COEF = 2 * 1.39525 * MASS_SCALE / (45.0 - 0.0149159)
z0 = pos(tree(generate(0.0)), 'imu_link')[2]
z1 = pos(tree(generate(0.178)), 'imu_link')[2]
check(abs((z0 - z1) - COEF * 0.178) < 1e-9,
      'the IMU drops %.3f mm with drop 0.178 (closed form %.3f)'
      % (1000 * (z0 - z1), 1000 * COEF * 0.178))

print('\n5. both spawn paths pass the arg')
lan = io.open(LAUNCH, newline='').read()
check(re.search(r'<arg name="bogie_drop"\s+default="[0-9.]+"\s*/>', lan) is not None,
      'the launch declares bogie_drop')
cmds = re.findall(r'command="[^"]*rocker_bogie\.xacro[^"]*"', lan, re.S)
check(len(cmds) == 2, 'two spawn paths exist (found %d)' % len(cmds))
check(any('retopic_lidar.py' in c for c in cmds),
      'one of them is the swept-LiDAR one')
for i, c in enumerate(cmds):
    check('bogie_drop:=$(arg bogie_drop)' in c, 'path %d passes bogie_drop' % (i + 1))

print('\n6. the rescaled footprint')
AREA_TRACKED = 0.3996
R_WHEEL = 0.148
tf = tree(generate(def_xacro))
Q = {w: pos(tf, w) for w in WHEELS}
_cy = sum(q[1] for q in Q.values()) / 6.0
Q = {w: (q[0], q[1] + math.copysign(0.052315, q[1] - _cy), q[2]) for w, q in Q.items()}
xy = [(q[0], q[1]) for q in Q.values()]
cx = sum(a for a, _ in xy) / 6.0
cy = sum(b for _, b in xy) / 6.0
order = sorted(xy, key=lambda z: math.atan2(z[1] - cy, z[0] - cx))
area = 0.5 * abs(sum(order[i][0] * order[(i + 1) % 6][1]
                     - order[(i + 1) % 6][0] * order[i][1] for i in range(6)))
check(abs(area - AREA_TRACKED) / AREA_TRACKED < 0.005,
      'support area %.4f m2, %.1f %% from the tracked one (%.4f)'
      % (area, 100 * abs(area - AREA_TRACKED) / AREA_TRACKED, AREA_TRACKED))
sep = min(abs(Q['Rueda_3_1'][0] - Q['Rueda_1_1'][0]),
          abs(Q['Rueda_5_1'][0] - Q['Rueda_3_1'][0]))
check(sep > 2 * R_WHEEL,
      'wheels do not touch: %.4f m between centres, %+.4f m clearance'
      % (sep, sep - 2 * R_WHEEL))
zs = [q[2] for q in Q.values()]
check(max(zs) - min(zs) < 1e-5,
      'the six wheels stay coplanar at z %+.4f (spread %.1e m, '
      'rescaling round-off)' % (zs[0], max(zs) - min(zs)))

print('\n7. the bogie is one part of straight tubes, visual only')
for d in (0.0, 0.089, 0.178):
    u = generate(d)
    tt = tree(u)
    for part, bar in (('Acople_Rodamiento_1_1', 'BarraRuedas_3_1'),
                        ('Acople_Rodamiento_2_1', 'BarraRuedas_6_1')):
        chunk = re.search(r'<link name="%s">(.*?)</link>' % part, u, re.S).group(1)
        tubes = [float(v) for v in re.findall(r'<cylinder[^>]*length="([0-9.eE+-]+)"', chunk)]
        check(tt[bar][0] == part, 'drop %.3f %s hangs from %s' % (d, bar, tt[bar][0]))
        arm = math.sqrt(sum(v ** 2 for v in tt[bar][1]))
        check(any(abs(v - arm) < 1e-6 for v in tubes),
              'drop %.3f %s: straight arm of %.4f m to the steering pivot' % (d, part, arm))
        check('<collision' not in chunk,
              'drop %.3f %s still has NO collision (visual only)' % (d, part))

print('\n8. rocker_drop: shortening the rocker arm')
RD_CEILING = 0.170395 + 0.211702
r_xacro = float(re.search(r'<xacro:arg name="rocker_drop" default="([^"]*)"',
                          io.open(XACRO, newline='').read()).group(1))
lan8 = io.open(LAUNCH, newline='').read()
r_launch = float(re.search(r'<arg name="rocker_drop" default="([^"]*)"',
                           lan8).group(1))
check(r_xacro == r_launch,
      'xacro default %.6f == launch default %.6f' % (r_xacro, r_launch))
check(0.0 <= r_xacro <= RD_CEILING + 1e-9,
      'the default %.6f lies under the ceiling %.6f (rear branch 0.170395 plus '
      'upright 0.211702)' % (r_xacro, RD_CEILING))
_post = 1.0 - max(0.0, r_xacro - 0.170395) / 0.211702
check(_post > 0.05,
      'the upright keeps %.1f %% of its height (link_r_27 at %.1f mm)'
      % (100 * _post, 1000 * 0.07905 * _post))

for rd in (0.0, 0.08, 0.170395, r_xacro):
    ta, tb = tree(generate(0.0, 0.0)), tree(generate(0.0, rd))
    rises = [pos(tb, w)[2] - pos(ta, w)[2] for w in WHEELS]
    lat = max(abs(pos(tb, w)[i] - pos(ta, w)[i]) for w in WHEELS for i in (0, 1))
    check(max(abs(v - rd) for v in rises) < 1e-6,
          'rocker_drop %.6f: the six wheels rise %.6f m' % (rd, rises[0]))
    check(max(rises) - min(rises) < 1e-6,
          'rocker_drop %.6f: and they rise THE SAME (spread %.1e m, still '
          'coplanar)' % (rd, max(rises) - min(rises)))
    check(lat < 1e-9,
          'rocker_drop %.6f: no wheel moves in x or y (%.1e m)'
          % (rd, lat))

tt = tree(generate(0.0))
z_rock = pos(tt, 'AcopleTuboRB_1_1')[2]
z_bog = pos(tt, 'Acople_Rodamiento_1_1')[2]
z_axle = pos(tt, 'Rueda_4_1')[2]
print('     pivots above the axle: rocker %+.6f  bogie %+.6f  (K %.2f and %.2f)'
      % (z_rock - z_axle, z_bog - z_axle,
         (z_rock - z_axle + 0.178) / 0.178, (z_bog - z_axle + 0.178) / 0.178))
if r_xacro >= 0.170395 - 1e-9:
    check(abs(z_rock - z_bog) < 1e-6,
          'past the first stretch both pivots are level (%.1e m)'
          % abs(z_rock - z_bog))

for sensor in ('velodyne_base_link', 'camera_link'):
    hs = []
    for rd in (0.0, 0.08, 0.170395, r_xacro):
        tc = tree(generate(0.0, rd))
        hs.append(pos(tc, sensor)[2] - (pos(tc, 'Rueda_4_1')[2] - 0.178))
    check(max(hs) - min(hs) < 1e-6,
          '%s stays %.4f m above the footprint for any rocker_drop '
          '(spread %.1e)' % (sensor, hs[0], max(hs) - min(hs)))

for rd in (0.0, 0.08, 0.170395, r_xacro):
    u = generate(0.0, rd)
    tc, LL = tree(u), masses(u)
    arm = sum((a - b) ** 2 for a, b in
                zip(pos(tc, 'imu_link'), centre_of_mass(tc, LL))) ** 0.5
    check(arm < TOL_IMU,
          'rocker_drop %.6f -> IMU lever arm %.2f mm (limit %.0f)'
          % (rd, 1000 * arm, 1000 * TOL_IMU))

Z_SPAWN_R178 = 1.2148
z_expected = Z_SPAWN_R178 - (0.178 - R_WHEEL)
z_spawn = float(re.search(r'<arg name="spawn_z" default="([^"]*)"', lan8).group(1))
check(abs(z_spawn - z_expected) < 0.011,
      'spawn_z %.4f == %.4f (= 1.2148 - (0.178 - r), r = %.3f): base_link sits '
      'at axle height, so it follows the radius, not rocker_drop'
      % (z_spawn, z_expected, R_WHEEL))
for i, c in enumerate(re.findall(r'command="[^"]*rocker_bogie\.xacro[^"]*"',
                                 lan8, re.S)):
    check('rocker_drop:=$(arg rocker_drop)' in c,
          'path %d passes rocker_drop' % (i + 1))

print('\n9. simple shapes: no mesh except the six wheels')
u = generate(0.0)
meshes = re.findall(r'<mesh filename="([^"]*)"', u)
check(len(meshes) == 6, '%d meshes left (should be 6)' % len(meshes))
check(all('/Rueda_' in m for m in meshes),
      'and the six are wheels: %s' % sorted(set(os.path.basename(m) for m in meshes)))

EXEMPT = {
    'AcopleRB_1_1', 'AcopleRB_2_1',
    'Motor_1_1', 'Motor_2_1', 'Motor_3_1', 'Motor_4_1', 'Motor_5_1', 'Motor_6_1',
    'Rueda_1_1', 'Rueda_2_1', 'Rueda_3_1', 'Rueda_4_1', 'Rueda_5_1', 'Rueda_6_1',
    'base_link', 'chassis_link',
    'velodyne_base_link', 'imu_link', 'camera_link', 'camera_optical_frame',
    'differential_beam', 'diff_rod_left', 'diff_rod_right',
}


def tips(chunk):
    """Both ends of every cylinder of the link, in the link frame."""
    out = []
    for m in re.finditer(r'<visual>(.*?)</visual>', chunk, re.S):
        v = m.group(1)
        oxyz = re.search(r'<origin[^>]*\bxyz="([^"]*)"', v)
        orpy = re.search(r'<origin[^>]*\brpy="([^"]*)"', v)
        cil = re.search(r'<cylinder[^>]*length="([0-9.eE+-]+)"', v)
        if not (oxyz and orpy and cil):
            continue
        c = [float(t) for t in oxyz.group(1).split()]
        _, pitch, yaw = [float(t) for t in orpy.group(1).split()]
        L = float(cil.group(1))
        d = [math.sin(pitch) * math.cos(yaw) * L / 2.0,
             math.sin(pitch) * math.sin(yaw) * L / 2.0,
             math.cos(pitch) * L / 2.0]
        out.append([c[i] + d[i] for i in range(3)])
        out.append([c[i] - d[i] for i in range(3)])
    return out


u2 = generate(0.227)
children = {}
for m in re.finditer(r'<joint name="[^"]+"[^>]*>(.*?)</joint>', u2, re.S):
    cu = m.group(1)
    p = re.search(r'<parent link="([^"]+)"', cu)
    o = re.search(r'<origin[^>]*xyz="([^"]*)"', cu)
    if p and o:
        children.setdefault(p.group(1), []).append(
            [float(v) for v in o.group(1).split()])

loose = []
for m in re.finditer(r'<link name="([^"]+)">(.*?)</link>', u2, re.S):
    n, body = m.group(1), m.group(2)
    if n in EXEMPT or n not in children:
        continue
    pts = tips(body)
    for h in children[n]:
        if not any(max(abs(a - b) for a, b in zip(h, q)) < 1e-6 for q in pts):
            loose.append('%s -> (%.4f %.4f %.4f)' % (n, h[0], h[1], h[2]))
check(not loose,
      'the %d linkage parts with a skeleton reach all their joints'
      % (len(children) - len(EXEMPT & set(children)))
      if not loose else 'joints touching no tube: %s' % loose)

print('\n10. no wheel passes under the chassis')
BOX_X, BOX_Y = (-0.055791, 0.544209), (0.0040, 0.1967)
SUSP = ['rocker_pivot_left', 'rocker_pivot_right', 'rev_3', 'rev_4']
R_TYRE, SEMI = 0.178, 0.0572


def axis_tree(urdf):
    """Like tree(), plus the axis of each joint that has one."""
    t = {}
    for m in re.finditer(r'<joint name="([^"]+)"[^>]*>(.*?)</joint>', urdf, re.S):
        name_, body = m.group(1), m.group(2)
        o = re.search(r'<origin[^>]*xyz="([^"]*)"', body)
        p = re.search(r'<parent link="([^"]+)"', body)
        h = re.search(r'<child link="([^"]+)"', body)
        a = re.search(r'<axis[^>]*xyz="([^"]*)"', body)
        if not (o and p and h):
            continue
        if h.group(1) == 'chassis_link':
            continue
        t[h.group(1)] = (name_, p.group(1),
                         tuple(float(v) for v in o.group(1).split()),
                         tuple(float(v) for v in a.group(1).split()) if a else None)
    return t


def pos_q(t, link, q):
    """Link position with the joints in q rotated."""
    x, z = 0.0, 0.0
    y = 0.0
    seen = set()
    while link in t and link not in seen:
        seen.add(link)
        name_, parent, d, axle = t[link]
        if axle and name_ in q and abs(abs(axle[1]) - 1.0) < 1e-6:
            a = q[name_] * (1.0 if axle[1] > 0 else -1.0)
            c, sn = math.cos(a), math.sin(a)
            x, z = c * x + sn * z, -sn * x + c * z
        x += d[0]
        y += d[1]
        z += d[2]
        link = parent
    return x, y, z


te = axis_tree(generate(0.0))
worst = None
grid = [-0.6 + 1.2 * i / 6.0 for i in range(7)]
rocker_grid = [-1.0 + 2.0 * i / 6.0 for i in range(7)]
for a in rocker_grid:
    for b in rocker_grid:
        for c in grid:
            for e in grid:
                q = dict(zip(SUSP, (a, b, c, e)))
                for w in WHEELS:
                    px, py, pz = pos_q(te, w, q)
                    if px + R_TYRE < BOX_X[0] or px - R_TYRE > BOX_X[1]:
                        continue
                    if py + SEMI < BOX_Y[0] or py - SEMI > BOX_Y[1]:
                        continue
                    gap = 0.515 - (pz + R_TYRE)
                    if worst is None or gap < worst[0]:
                        worst = (gap, w, q)
check(worst is None,
      'no wheel enters under the chassis box in 2401 suspension '
      'poses' if worst is None else
      'wheel %s goes under the chassis: gap %+.4f m' % (worst[1], worst[0]))

print('\n%s  (%d failures)' % ('ALL GOOD' if not failures else 'FAILURES', len(failures)))
sys.exit(1 if failures else 0)
