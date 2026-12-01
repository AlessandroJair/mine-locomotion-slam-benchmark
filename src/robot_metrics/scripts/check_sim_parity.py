#!/usr/bin/env python3
"""Verify that the three platforms are simulated under identical conditions."""

import argparse
import hashlib
import io
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_parser as mp                                  # noqa: E402
import extract_robot_specs as specs                        # noqa: E402

WORLD_PATHS = {
    'rocker_bogie': 'rocker_bogie/world/mine/lcmine.world',
    'differential': 'differential/world/mine/lcmine.world',
    'tracked': 'tracked/gazebo_continuous_track_example/world/mine/lcmine.world',
}

TERRAIN_MODELS = ['lc_mine', 'grass_plane', 'smaze_wall', 'sun_2', 'home']

WORLD_DIRS = {
    'rocker_bogie': 'rocker_bogie/world/mine',
    'differential': 'differential/world/mine',
    'tracked': 'tracked/gazebo_continuous_track_example/world/mine',
}

LAUNCH_PATHS = {
    'rocker_bogie': 'rocker_bogie/launch/lcmine_rocker_bogie_world.launch',
    'differential': 'differential/launch/lcmine_husky_world.launch',
    'tracked': ('tracked/gazebo_continuous_track_example/launch/'
                'lcmine_two_track_world.launch'),
}


class Report(object):
    """Collects PASS/FAIL lines and remembers whether anything failed."""

    def __init__(self):
        self.failed = False
        self.lines = []

    def ok(self, msg):
        self.lines.append('  [ OK ] {}'.format(msg))

    def fail(self, msg):
        self.failed = True
        self.lines.append('  [FAIL] {}'.format(msg))

    def warn(self, msg):
        self.lines.append('  [warn] {}'.format(msg))

    def section(self, title):
        self.lines.append('')
        self.lines.append(title)
        self.lines.append('-' * len(title))

    def dump(self):
        print('\n'.join(self.lines))


def md5(path):
    with open(path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


def approx(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


def find_text(elem, path, default=None):
    node = elem.find(path)
    return node.text.strip() if node is not None and node.text else default


def check_worlds_identical(src, rep):
    rep.section('1. World files byte-identical across the three packages')
    hashes = {}
    for robot, rel in WORLD_PATHS.items():
        path = os.path.join(src, rel)
        if not os.path.isfile(path):
            rep.fail('missing world file: {}'.format(rel))
            continue
        hashes[robot] = md5(path)

    if len(set(hashes.values())) == 1 and len(hashes) == len(WORLD_PATHS):
        rep.ok('all 3 lcmine.world identical (md5 {})'.format(
            list(hashes.values())[0][:12]))
    else:
        rep.fail('lcmine.world differs between packages:')
        for robot, h in sorted(hashes.items()):
            rep.fail('    {:<14s} {}'.format(robot, h[:12]))
        rep.fail('    -> the three robots are NOT running the same world')


def check_physics(world_root, cfg, rep):
    rep.section('2. Physics block matches sim_config.yaml')
    phys = world_root.find('./world/physics')
    if phys is None:
        rep.fail('no <physics> block in the world: Gazebo compiled-in defaults '
                 'are being used and cannot be reported in the paper')
        return

    want = cfg['physics']

    engine = phys.get('type')
    if engine == want['engine']:
        rep.ok('engine = {}'.format(engine))
    else:
        rep.fail('engine = {} (config says {})'.format(engine, want['engine']))

    checks = [
        ('max_step_size', 'max_step_size_s', 's'),
        ('real_time_update_rate', 'real_time_update_rate_hz', 'Hz'),
    ]
    for tag, key, unit in checks:
        val = find_text(phys, tag)
        if val is None:
            rep.fail('<{}> not declared'.format(tag))
        elif approx(val, want[key]):
            rep.ok('{} = {} {}'.format(tag, val, unit))
        else:
            rep.fail('{} = {} (config says {})'.format(tag, val, want[key]))

    solver = phys.find('./ode/solver')
    if solver is None:
        rep.fail('no <ode><solver> block')
    else:
        for tag, key in [('type', 'type'), ('iters', 'iters'), ('sor', 'sor')]:
            val = find_text(solver, tag)
            exp = want['solver'][key]
            if val is None:
                rep.fail('solver <{}> not declared'.format(tag))
            elif str(val) == str(exp) or (
                    _is_number(val) and approx(val, exp)):
                rep.ok('solver.{} = {}'.format(tag, val))
            else:
                rep.fail('solver.{} = {} (config says {})'.format(tag, val, exp))

    grav = find_text(world_root, './world/gravity')
    if grav is None:
        rep.warn('<gravity> not declared at world level; Gazebo default '
                 '(0 0 -9.8) applies. Config says {}'.format(
                     want['gravity_mps2']))
    else:
        got = [float(v) for v in grav.split()]
        exp = [float(v) for v in want['gravity_mps2']]
        if all(approx(a, b) for a, b in zip(got, exp)):
            rep.ok('gravity = {} m/s^2'.format(got))
        else:
            rep.fail('gravity = {} (config says {})'.format(got, exp))


def _is_number(s):
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


def check_step_obstacle(world_root, cfg, rep):
    rep.section('3. Step obstacle geometry')
    want = cfg['step_obstacle']
    name = want['model_name']

    model = None
    for m in world_root.findall('./world/model'):
        if m.get('name') == name:
            model = m
            break
    if model is None:
        rep.fail('model "{}" not found in the world'.format(name))
        return

    pose = find_text(model, 'pose')
    if pose is not None:
        got = [float(v) for v in pose.split()]
        exp = [float(v) for v in want['pose_xyzrpy']]
        if all(approx(a, b, 1e-6) for a, b in zip(got, exp)):
            rep.ok('pose = {}'.format(got))
        else:
            rep.fail('pose = {} (config says {})'.format(got, exp))

    size = find_text(model, './link/collision/geometry/box/size')
    if size is None:
        rep.fail('step obstacle has no box collision geometry')
    else:
        got = [float(v) for v in size.split()]
        exp = [float(v) for v in want['size_m']]
        if all(approx(a, b, 1e-6) for a, b in zip(got, exp)):
            rep.ok('size = {} m  (step height {} m)'.format(
                got, want['height_m']))
        else:
            rep.fail('size = {} m (config says {} m) -> the platforms are '
                     'crossing different obstacles'.format(got, exp))

    mu = find_text(model, './link/collision/surface/friction/ode/mu')
    exp_mu = cfg['terrain']['step']['mu1']
    if mu is None:
        rep.fail('step obstacle declares no friction')
    elif approx(mu, exp_mu):
        rep.ok('step friction mu = {}'.format(mu))
    else:
        rep.fail('step friction mu = {} (config says {})'.format(mu, exp_mu))


def check_terrain_friction(src, cfg, rep):
    rep.section('4. Drivable surfaces declare friction explicitly')
    ref_dir = os.path.join(src, WORLD_DIRS['rocker_bogie'])
    for model in ['lc_mine', 'grass_plane']:
        path = os.path.join(ref_dir, model, 'model.sdf')
        if not os.path.isfile(path):
            rep.fail('{}: model.sdf missing'.format(model))
            continue
        root = ET.parse(path).getroot()
        mu = None
        for coll in root.iter('collision'):
            node = coll.find('./surface/friction/ode/mu')
            if node is not None and node.text:
                mu = node.text.strip()
                break
        exp = cfg['terrain'][model]['mu1']
        if mu is None:
            rep.fail('{}: no <surface><friction> -> terrain friction is an '
                     'undocumented ODE default'.format(model))
        elif approx(mu, exp):
            rep.ok('{}: mu = {}'.format(model, mu))
        else:
            rep.fail('{}: mu = {} (config says {})'.format(model, mu, exp))


def _declared_friction(path, kind, link):
    """(mu1, mu2, fdir1) as declared for one link, or (None, None, None)."""
    root = ET.parse(path).getroot()
    if kind == 'sdf_collision':
        for elem in root.iter('link'):
            if elem.get('name') != link:
                continue
            for coll in elem.iter('collision'):
                ode = coll.find('./surface/friction/ode')
                if ode is None:
                    continue
                return (find_text(ode, 'mu'), find_text(ode, 'mu2'),
                        find_text(ode, 'fdir1'))
        return (None, None, None)
    if kind == 'gazebo_reference':
        for elem in root.iter('gazebo'):
            if elem.get('reference') != link:
                continue
            return (find_text(elem, 'mu1'), find_text(elem, 'mu2'),
                    find_text(elem, 'fdir1'))
        return (None, None, None)
    raise ValueError('unknown friction declaration kind: %s' % kind)


def _fdir_axis(fdir1):
    """'axle' for 0 0 +-1, 'travel' for +-1 0 0, else None."""
    if fdir1 is None:
        return None
    v = [abs(float(c)) for c in fdir1.split()]
    if len(v) != 3:
        return None
    if approx(v[0], 0) and approx(v[1], 0) and approx(v[2], 1):
        return 'axle'
    if approx(v[0], 1) and approx(v[1], 0) and approx(v[2], 0):
        return 'travel'
    return None


def _long_lat(mu1, mu2, axis):
    """Gazebo puts mu1 along fdir1: on the axle that is the lateral one."""
    return (mu2, mu1) if axis == 'axle' else (mu1, mu2)


def _declared_stiffness(path, kind, link):
    """(kp, kd, min_depth, max_vel) declared for one link, or Nones."""
    txt = io.open(path, encoding='utf-8').read()
    if kind == 'gazebo_reference':
        m = re.search(r'<gazebo\s+reference=.%s.>(.*?)</gazebo>'
                      % re.escape(link), txt, re.S)
    else:
        m = re.search(r'<collision[^>]*name=[^>]*%s[^>]*>'
                      r'(.*?)</collision>' % re.escape(link), txt, re.S)
        if not m:
            m = re.search(r'<link[^>]*name=.%s.[^>]*>(.*?)</link>'
                          % re.escape(link), txt, re.S)
    if not m:
        return (None, None, None, None)
    b = m.group(1)

    def one(*labels):
        for e in labels:
            g = re.search(r'<%s>\s*([0-9.eE+-]+)\s*</%s>' % (e, e), b)
            if g:
                return float(g.group(1))
        return None

    return (one('kp'), one('kd'), one('min_depth', 'minDepth'),
            one('max_vel', 'maxVel'))


def check_contact_stiffness(src, cfg, rep):
    """16. The three platforms roll on the same contact."""
    rep.section('16. The three platforms roll on the same contact')
    want = cfg.get('robot_contact', {}).get('contact_stiffness')
    if not want:
        rep.fail('sim_config.yaml declares no robot_contact.contact_stiffness')
        return
    surfaces = cfg.get('robot_contact', {}).get('surfaces', {})
    campos = (('kp', 'kp'), ('kd', 'kd'), ('min_depth', 'min_depth'),
              ('max_vel', 'max_vel'))
    for robot, spec in sorted(surfaces.items()):
        path = os.path.join(src, spec['declared_in'])
        if not os.path.isfile(path):
            rep.fail('%s: %s missing' % (robot, spec['declared_in']))
            continue
        bad, missing = [], []
        for link in spec['links']:
            got = _declared_stiffness(path, spec['kind'], link)
            for k, (name_, key) in enumerate(campos):
                exp = want.get(key)
                if got[k] is None:
                    missing.append('%s.%s' % (link, name_))
                elif not approx(got[k], float(exp)):
                    bad.append('%s.%s=%g' % (link, name_, got[k]))
        if missing:
            rep.fail('%-13s undeclared: %s -> falls back to the Gazebo default '
                     '(kp = 1e12), which is NOT the others\''
                     % (robot, ', '.join(sorted(set(missing))[:4])))
        elif bad:
            rep.fail('%-13s %s (config dice kp=%g kd=%g min_depth=%g '
                     'max_vel=%g)'
                     % (robot, ', '.join(sorted(set(bad))[:4]),
                        want['kp'], want['kd'], want['min_depth'],
                        want['max_vel']))
        else:
            rep.ok('%-13s %d links a kp=%g kd=%g min_depth=%g max_vel=%g'
                   % (robot, len(spec['links']), want['kp'], want['kd'],
                      want['min_depth'], want['max_vel']))

    with_fdir = []
    for robot, spec in sorted(surfaces.items()):
        path = os.path.join(src, spec['declared_in'])
        if os.path.isfile(path) and '<fdir1>' in io.open(
                path, encoding='utf-8').read():
            with_fdir.append(robot)
    _rc = cfg.get('robot_contact', {})
    exp1 = float(_rc.get('mu1', 1.0))
    exp2 = float(_rc.get('mu2', 1.0))
    isotropic = approx(exp1, exp2)
    if with_fdir and isotropic:
        rep.fail('fdir1 declared in %s with mu1 == mu2: it selects nothing and '
                 'misleads the reader' % ', '.join(with_fdir))
    elif with_fdir:
        rep.ok('fdir1 in %s, longitudinal %.2f != lateral %.2f: deliberate '
               'anisotropy, axis checked per link in section 14'
               % (', '.join(with_fdir), exp1, exp2))
    elif not isotropic:
        rep.fail('mu1 != mu2 without fdir1: the "lateral" direction is '
                 'undefined and mu2 means nothing')
    else:
        rep.ok('isotropic friction, no fdir1')


def check_robot_contact(src, cfg, rep):
    """The robot side of the contact the terrain check already covers."""
    rep.section('14. Driving surfaces declare the same friction on the three '
                'platforms')
    want = cfg.get('robot_contact')
    if not want:
        rep.fail('sim_config.yaml declares no robot_contact block')
        return
    exp1, exp2 = want['mu1'], want['mu2']
    for robot, spec in sorted(want['surfaces'].items()):
        exp1_robot = spec.get('mu1', exp1)
        path = os.path.join(src, spec['declared_in'])
        if not os.path.isfile(path):
            rep.fail('{}: {} missing'.format(robot, spec['declared_in']))
            continue
        bad, missing, axis_bad = [], [], []
        spinning = set(spec.get('spinning', []))
        for link in spec['links']:
            mu1, mu2, fdir1 = _declared_friction(path, spec['kind'], link)
            axis = _fdir_axis(fdir1)
            if mu1 is None or mu2 is None:
                missing.append(link)
                continue
            if not approx(exp1, exp2):
                want_axis = 'axle' if link in spinning else 'travel'
                if axis != want_axis:
                    axis_bad.append('{}(fdir1 {}, needs the {})'.format(
                        link, fdir1, want_axis))
            mu_long, mu_lat = _long_lat(mu1, mu2, axis)
            if not (approx(mu_long, exp1_robot) and approx(mu_lat, exp2)):
                bad.append('{}({}/{})'.format(link, mu_long, mu_lat))
        if axis_bad:
            rep.fail('{:<13s} {}: a collision that turns with its joint '
                     'carries fdir1 round with it (ODEPhysics.cc rotates it by '
                     'the collision pose, contact.cpp uses it unprojected); '
                     'only its axle stays put'.format(robot,
                                                      ', '.join(axis_bad)))
        if missing:
            rep.fail('{:<13s} no friction declared on {} -> the contact is an '
                     'undocumented ODE default'.format(robot,
                                                       ', '.join(missing)))
        if bad:
            rep.fail('{:<13s} {} (config says {}/{})'.format(
                robot, ', '.join(bad), exp1_robot, exp2))
        if not missing and not bad and not axis_bad:
            note = '' if approx(exp1_robot, exp1) else                    '  <- per-platform mu1, declared'
            rep.ok('{:<13s} {} surfaces at longitudinal/lateral mu {}/{}, '
                   '{} on the axle{}'.format(
                       robot, len(spec['links']), exp1_robot, exp2,
                       len(spinning), note))


def check_terrain_shared(src, rep):
    rep.section('5. Terrain models identical across packages')
    for model in TERRAIN_MODELS:
        hashes = {}
        for robot, wd in WORLD_DIRS.items():
            path = os.path.join(src, wd, model, 'model.sdf')
            if os.path.isfile(path):
                hashes[robot] = md5(path)
        if not hashes:
            continue
        if len(hashes) < len(WORLD_DIRS):
            rep.warn('{}: present in {}/{} packages'.format(
                model, len(hashes), len(WORLD_DIRS)))
        if len(set(hashes.values())) == 1:
            rep.ok('{}: identical'.format(model))
        else:
            rep.fail('{}: differs between packages {}'.format(
                model, {k: v[:8] for k, v in hashes.items()}))


DESCRIPTION_PATHS = {
    'rocker_bogie': 'rocker_bogie/urdf/rocker_bogie.xacro',
    'differential': 'differential/model/differential/model.sdf',
    'tracked': ('tracked/gazebo_continuous_track_example/model/'
                'two_track_robot/model.sdf'),
}

UNSEEDED_NOISE_PLUGINS = ['libgazebo_ros_velodyne_gpu_laser.so']


def _expand_xacro(path):
    """Run xacro and return the expanded document as text."""
    import subprocess
    for cmd in (['xacro', path], ['xacro', '--inorder', path]):
        try:
            return subprocess.check_output(cmd, stderr=subprocess.PIPE)
        except subprocess.CalledProcessError:
            continue
        except OSError:
            break
    raise RuntimeError('xacro failed on {}'.format(path))


def _sensor_noise(root):
    """{(sensor_name, source): stddev} for every noise declaration."""
    out = {}
    for sensor in root.iter('sensor'):
        name = sensor.get('name') or '?'
        for n in sensor.iter('noise'):
            sd = n.find('stddev')
            if sd is None or not (sd.text or '').strip():
                continue
            out.setdefault((name, 'sensor <noise>'), []).append(sd.text.strip())
            for field in ('mean', 'bias_mean', 'bias_stddev', 'dynamic_bias_stddev',
                          'dynamic_bias_correlation_time', 'precision'):
                e = n.find(field)
                txt = (e.text or '').strip() if e is not None else ''
                out.setdefault((name, 'sensor <noise> ' + field), []).append(
                    '%g' % float(txt) if txt else '-')
        for p in sensor.iter('plugin'):
            g = p.find('gaussianNoise')
            if g is None or not (g.text or '').strip():
                continue
            out[(name, p.get('filename') or 'plugin')] = [g.text.strip()]
    return {k: sorted(v) for k, v in out.items()}


def check_sensor_noise(src, cfg, rep):
    rep.section('7. Sensor noise identical across platforms and seeded')
    per_robot = {}
    for robot, rel in DESCRIPTION_PATHS.items():
        path = os.path.join(src, rel)
        if not os.path.isfile(path):
            rep.fail('{}: description not found at {}'.format(robot, rel))
            continue
        try:
            if path.endswith('.xacro'):
                root = ET.fromstring(_expand_xacro(path))
            else:
                root = ET.parse(path).getroot()
        except Exception as exc:                             # noqa: BLE001
            rep.fail('{}: cannot parse ({}); source devel/setup.bash if this '
                     'is a xacro'.format(robot, exc))
            continue
        per_robot[robot] = _sensor_noise(root)

    if len(per_robot) < 2:
        rep.fail('fewer than two descriptions parsed, cannot compare')
        return

    keys = sorted(per_robot)
    ref = per_robot[keys[0]]
    for robot in keys[1:]:
        if per_robot[robot] == ref:
            rep.ok('{}: noise declarations match {}'.format(robot, keys[0]))
        else:
            only_ref = {k: v for k, v in ref.items()
                        if per_robot[robot].get(k) != v}
            rep.fail('{}: noise differs from {} at {}'
                     .format(robot, keys[0], sorted(only_ref)))

    for robot, decls in per_robot.items():
        for (sensor, source), vals in sorted(decls.items()):
            if not any(p in source for p in UNSEEDED_NOISE_PLUGINS):
                continue
            if any(float(v) != 0.0 for v in vals):
                rep.fail('{}/{}: {} declares stddev {} but its generator is '
                         'not covered by the gzserver seed - runs would not be '
                         'reproducible'.format(robot, sensor, source, vals))
            else:
                rep.ok('{}/{}: unseeded plugin noise is 0.0'
                       .format(robot, sensor))

    exp = cfg.get('sensor_noise', {}).get('lidar_range_stddev_m')
    if exp is None:
        rep.warn('sim_config.yaml has no sensor_noise block to check against')
        return
    for robot, decls in sorted(per_robot.items()):
        got = [v for (s, src_), vals in decls.items()
               if 'velodyne' in s.lower() and src_ == 'sensor <noise>'
               for v in vals]
        if not got:
            rep.warn('{}: no LiDAR <noise> block found'.format(robot))
        elif all(approx(v, exp) for v in got):
            rep.ok('{}: LiDAR stddev = {} m'.format(robot, got[0]))
        else:
            rep.fail('{}: LiDAR stddev {} but sim_config says {}'
                     .format(robot, got, exp))


def check_spawn(src, cfg, rep):
    rep.section('6. Spawn pose consistent with sim_config.yaml')
    common = cfg['spawn']['common']
    for robot, rel in LAUNCH_PATHS.items():
        path = os.path.join(src, rel)
        if not os.path.isfile(path):
            rep.fail('{}: launch file missing ({})'.format(robot, rel))
            continue
        text = open(path).read()
        want = cfg['spawn'][robot]
        found_x = ('-x {}'.format(common['x']) in text
                   or 'default="{}"'.format(common['x']) in text)
        found_y = ('-y {}'.format(common['y']) in text
                   or 'default="{}"'.format(common['y']) in text)
        m = re.search(r'name="spawn_z"\s+default="([^"]+)"', text)
        z = float(m.group(1)) if m else None
        if z is None or not approx(z, float(want['z'])):
            rep.fail('{}: spawn_z = {} in {} (config says {})'.format(
                robot, z, os.path.basename(rel), want['z']))
        if found_x and found_y:
            rep.ok('{}: spawns at x={} y={} z={}'.format(
                robot, common['x'], common['y'], z))
        else:
            rep.fail('{}: could not confirm spawn x={} y={} in {}'.format(
                robot, common['x'], common['y'], os.path.basename(rel)))

    if 'model://' in open(os.path.join(src, WORLD_PATHS['rocker_bogie'])).read():
        world_text = open(os.path.join(src, WORLD_PATHS['rocker_bogie'])).read()
        for robot in ['differential', 'two_track_robot', 'rocker_bogie']:
            if 'model://{}<'.format(robot) in world_text.replace(' ', ''):
                rep.fail('the world still instantiates robot "{}" - it will '
                         'differ between packages again'.format(robot))


DRIVE_JOINTS = {
    'rocker_bogie': ['rev_9', 'rev_10', 'rev_11', 'rev_12', 'rev_13', 'rev_14'],
    'tracked': ['left_sprocket_axle', 'right_sprocket_axle'],
    'differential': ['front_left_joint', 'front_right_joint',
                     'back_left_joint', 'back_right_joint'],
}

GAIN_LAUNCH = {
    'rocker_bogie': LAUNCH_PATHS['rocker_bogie'],
    'tracked': LAUNCH_PATHS['tracked'],
    'differential': LAUNCH_PATHS['differential'],
}

TWIST_NODES = {
    'rocker_bogie': 'rocker_bogie/scripts/twist_to_wheels.py',
    'tracked': ('tracked/gazebo_continuous_track_example/scripts/'
                'twist_to_tracks.py'),
    'differential': 'differential/scripts/twist_to_wheels.py',
}

COSTMAP_CFG = {}
for _r, _p in (('rocker_bogie', 'rocker_bogie'),
               ('differential', 'differential'),
               ('tracked', 'tracked/gazebo_continuous_track_example')):
    COSTMAP_CFG[_r] = dict(
        (_w, '{}/config/move_base/{}_costmap_params.yaml'.format(_p, _w))
        for _w in ('local', 'global'))

PLANNER_CFG = {
    'rocker_bogie': 'rocker_bogie/config/move_base/base_local_planner_params.yaml',
    'tracked': ('tracked/gazebo_continuous_track_example/config/move_base/'
                'base_local_planner_params.yaml'),
    'differential': 'differential/config/move_base/base_local_planner_params.yaml',
}

SPAWN_SOURCE = {
    'rocker_bogie': 'rocker_bogie/urdf/rocker_bogie.xacro',
    'differential': 'differential/model/differential/model.sdf',
    'tracked': ('tracked/gazebo_continuous_track_example/model/'
                'two_track_robot/model.sdf'),
}


def _joint_block(text, name):
    """The <joint name="..."> ... </joint> substring, or None."""
    m = re.search(r'<joint\s+name="{}"[^>]*>'.format(re.escape(name)), text)
    if not m:
        return None
    end = text.find('</joint>', m.end())
    return text[m.end():end] if end != -1 else None


def _attr(text, tag, attr):
    """Value of one attribute of one self-closing tag, as float, or None."""
    m = re.search(r'<{}\b[^>]*\b{}="([-\d.eE+]+)"'.format(tag, attr), text or '')
    return float(m.group(1)) if m else None


def _side_gain(text, joint, key):
    """The gain of the side controller whose joints list holds this joint."""
    for m in re.finditer(r'joints:\s*\[([^\]]*)\]\s*\n\s*pid:\s*\{([^}]*)\}', text):
        if joint in [j.strip() for j in m.group(1).split(',')]:
            g = re.search(r'(?<![\w]){}\s*:\s*([-\d.eE+]+)'.format(re.escape(key)),
                          m.group(2))
            return float(g.group(1)) if g else None
    return None


def _gain(text, joint, key):
    """One PID gain of one joint out of a rosparam block."""
    m = re.search(r'\b{}\s*:'.format(re.escape(joint)), text)
    if not m:
        return _side_gain(text, joint, key)
    window = text[m.end():m.end() + 400]
    for other in [j for js in DRIVE_JOINTS.values() for j in js if j != joint]:
        cut = window.find(other + ':')
        if cut != -1:
            window = window[:cut]
    g = re.search(r'(?<![\w]){}\s*:\s*([-\d.eE+]+)'.format(re.escape(key)),
                  window)
    return float(g.group(1)) if g else None


def check_actuation(src, cfg, rep):
    rep.section('8. Actuation budget matches sim_config.yaml')
    want = cfg.get('actuation')
    if not want:
        rep.fail('sim_config.yaml declares no actuation section: the drive '
                 'authority of the three platforms is unconstrained, and the '
                 'mass-matching argument does not hold without it')
        return

    budget = float(want['traction_force_budget_N'])
    rep.ok('tractive-force budget = {:.1f} N (all driven joints summed)'
           .format(budget))

    for robot in cfg['robot_order']:
        spec = want['platforms'][robot]
        n = int(spec['n_driven'])
        r = float(spec['wheel_radius_m'])
        tau = float(spec['tau_max_N_m'])

        got_force = n * tau / r
        if abs(got_force - budget) / budget > 0.005:
            rep.fail('{}: config is self-inconsistent, {} x {} N*m / {} m = '
                     '{:.1f} N but the budget is {:.1f} N'
                     .format(robot, n, tau, r, got_force, budget))
            continue

        path = os.path.join(src, spec['declared_in'])
        if not os.path.isfile(path):
            rep.fail('{}: declared_in file missing ({})'
                     .format(robot, spec['declared_in']))
            continue
        text = open(path).read()
        tag = spec['declared_tag']

        if tag in ('torque', 'wheelTorque'):
            m = re.search(r'<{0}>\s*([-\d.eE+]+)\s*</{0}>'.format(tag), text)
            found = [float(m.group(1))] if m else []
        else:
            found = []
            for joint in DRIVE_JOINTS[robot]:
                blk = _joint_block(text, joint)
                if blk is None:
                    rep.fail('{}: joint {} not found in {}'
                             .format(robot, joint, spec['declared_in']))
                    found = None
                    break
                eff = _attr(blk, 'limit', 'effort')
                if eff is None:
                    rep.fail('{}: joint {} declares no <limit effort=...>, so '
                             'joint_limits_interface registers no saturation '
                             'and this platform drives against an unbounded '
                             'torque ceiling'.format(robot, joint))
                    found = None
                    break
                found.append(eff)
            if found is None:
                continue

        if not found:
            rep.fail('{}: no <{}> found in {}'
                     .format(robot, tag, spec['declared_in']))
        elif all(approx(v, tau, tol=max(0.005 * tau, 1e-6)) for v in found):
            rep.ok('{:<13s} {} x {:.3f} N*m @ r={:.5f} -> {:.0f} N'
                   .format(robot, n, tau, r, n * tau / r))
        else:
            rep.fail('{}: declares {} N*m but the budget derives {:.3f} N*m'
                     .format(robot, sorted(set(found)), tau))

    want_damp = float(want['drive_joint_damping_N_m_s'])
    want_fric = float(want['drive_joint_friction_N_m'])
    for robot, joints in sorted(DRIVE_JOINTS.items()):
        path = os.path.join(src, want['platforms'][robot]['declared_in'])
        if not os.path.isfile(path):
            continue
        text = open(path).read()
        bad = []
        for joint in joints:
            blk = _joint_block(text, joint)
            if blk is None:
                continue
            d = _attr(blk, 'dynamics', 'damping') or 0.0
            f = _attr(blk, 'dynamics', 'friction') or 0.0
            if not (approx(d, want_damp) and approx(f, want_fric)):
                bad.append('{}(damping={}, friction={})'.format(joint, d, f))
        if bad:
            rep.fail('{}: drive joints carry parasitic drag that the other '
                     'platforms do not: {}'.format(robot, ', '.join(bad)))
        else:
            rep.ok('{:<13s} drive-joint damping/friction = {}/{}'
                   .format(robot, want_damp, want_fric))

    loop = want.get('velocity_loop') or {}
    kf_want = float(loop.get('K_F_N_per_m_s', 0.0))
    ki_want = float(loop.get('K_I_N_per_m_s_per_s', 0.0))
    for robot in sorted(GAIN_LAUNCH):
        path = os.path.join(src, GAIN_LAUNCH[robot])
        if not os.path.isfile(path):
            rep.fail('{}: launch file missing'.format(robot))
            continue
        text = open(path).read()
        spec = want['platforms'][robot]
        n = int(spec['n_driven'])
        r = float(spec['wheel_radius_m'])
        tau = float(spec['tau_max_N_m'])

        ps, iss, clamps = [], [], []
        for joint in DRIVE_JOINTS[robot]:
            ps.append(_gain(text, joint, 'p'))
            iss.append(_gain(text, joint, 'i'))
            clamps.append(_gain(text, joint, 'i_clamp'))

        if None in ps or len(set(ps)) != 1:
            rep.fail('{}: could not read one consistent p gain for the drive '
                     'joints (got {})'.format(robot, ps))
            continue

        kf = n * ps[0] / (r * r)
        ki = n * (iss[0] or 0.0) / (r * r)
        if approx(kf, kf_want, tol=max(0.005 * kf_want, 1e-6)):
            rep.ok('{:<13s} K_F = {:.1f} N/(m/s)  (p={})'
                   .format(robot, kf, ps[0]))
        else:
            rep.fail('{}: K_F = {:.1f} N/(m/s) but config says {:.1f} - this '
                     'platform delivers a different tractive force for the '
                     'same speed error'.format(robot, kf, kf_want))
        if approx(ki, ki_want, tol=max(0.005 * ki_want, 1e-6)):
            rep.ok('{:<13s} K_I = {:.1f}           (i={})'
                   .format(robot, ki, iss[0]))
        else:
            rep.fail('{}: K_I = {:.1f} but config says {:.1f}'
                     .format(robot, ki, ki_want))

        missing = [j for j, c in zip(DRIVE_JOINTS[robot], clamps) if c is None]
        if missing:
            rep.fail('{}: no i_clamp declared for {} - control_toolbox '
                     'defaults i_clamp_min/max to 0.0, so the declared i={} '
                     'is clamped to zero and the loop is P-only'
                     .format(robot, missing, iss[0]))
        elif all(approx(c, tau, tol=max(0.005 * tau, 1e-6)) for c in clamps):
            rep.ok('{:<13s} i_clamp = {} N*m (= its torque ceiling)'
                   .format(robot, tau))
        else:
            rep.fail('{}: i_clamp = {} but the budget gives this platform a '
                     '{} N*m ceiling'.format(robot, sorted(set(clamps)), tau))

    if want.get('husky_loop'):
        rep.fail('sim_config.yaml still records husky_loop ({}). That note '
                 'described the Husky running an ODE velocity motor instead of '
                 'a PID loop; if it is back, the three platforms no longer '
                 'respond to load the same way.'.format(want['husky_loop']))

    for robot, g in sorted((loop.get('gains') or {}).items()):
        d = float(g.get('d', 0.0))
        if not approx(d, 0.0):
            rep.fail('{}: d = {} - a derivative term on a velocity loop feeds '
                     'back acceleration, the quantity this study measures. '
                     'Retune the shared K_F instead.'.format(robot, d))
    if all(approx(float(g.get('d', 0.0)), 0.0)
           for g in (loop.get('gains') or {}).values()):
        rep.ok('d = 0.0 on every platform')


def check_command_path(src, cfg, rep):
    rep.section('10. Command path and planner limits equal across platforms')
    want = cfg.get('actuation') or {}
    cmd = want.get('command') or {}
    plan = want.get('planner') or {}

    if not cmd or not plan:
        rep.fail('sim_config.yaml declares no actuation.command / '
                 'actuation.planner section')
        return

    want_min = float(cmd['min_angular_rad_s'])
    for robot in sorted(TWIST_NODES):
        path = os.path.join(src, TWIST_NODES[robot])
        if not os.path.isfile(path):
            rep.fail('{}: twist node missing ({})'
                     .format(robot, TWIST_NODES[robot]))
            continue
        m = re.search(r"get_param\(\s*'~min_angular'\s*,\s*([-\d.eE+]+)\s*\)",
                      open(path).read())
        if m is None:
            rep.fail('{}: twist node declares no min_angular default'
                     .format(robot))
            continue
        default = float(m.group(1))

        launch = os.path.join(src, LAUNCH_PATHS[robot])
        pinned = None
        if os.path.isfile(launch):
            lm = re.search(r'<param\s+name="min_angular"\s+value="'
                           r'([-\d.eE+]+)"', open(launch).read())
            if lm:
                pinned = float(lm.group(1))

        effective = pinned if pinned is not None else default
        if approx(effective, want_min):
            rep.ok('{:<13s} min_angular = {} rad/s'.format(robot, effective))
        else:
            rep.fail('{}: min_angular = {} rad/s but config says {} - this '
                     'platform turns harder than it is commanded to'
                     .format(robot, effective, want_min))

    want_infl = plan.get('inflation_radius')
    if want_infl is not None:
        for robot in sorted(COSTMAP_CFG):
            for which, rel in COSTMAP_CFG[robot].items():
                path = os.path.join(src, rel)
                if not os.path.isfile(path):
                    rep.fail('{}: {} costmap config missing'
                             .format(robot, which))
                    continue
                m = re.search(r'^\s*inflation_radius:\s*([-\d.eE+]+)',
                              open(path).read(), re.M)
                if m is None:
                    rep.fail('{}: {} costmap declares no inflation_radius'
                             .format(robot, which))
                elif approx(float(m.group(1)), float(want_infl)):
                    rep.ok('{:<13s} {:<6s} inflation_radius = {}'
                           .format(robot, which, m.group(1)))
                else:
                    rep.fail('{}: {} inflation_radius = {} but config says {} '
                             '- this platform is given more or less clearance '
                             'than the others'
                             .format(robot, which, m.group(1), want_infl))

    plugin_re = re.compile(r'-\s*\{\s*name:\s*([A-Za-z_0-9]+)\s*,\s*'
                           r'type:\s*"([^"]+)"\s*\}')
    for which in ('local', 'global'):
        seen = {}
        for robot in sorted(COSTMAP_CFG):
            path = os.path.join(src, COSTMAP_CFG[robot][which])
            if not os.path.isfile(path):
                rep.fail('{}: {} costmap config missing'.format(robot, which))
                continue
            seen[robot] = plugin_re.findall(open(path).read())
        if len(seen) < 2:
            continue
        variants = set(tuple(v) for v in seen.values())
        if len(variants) == 1:
            rep.ok('{:<13s} costmap layers identical: {}'
                   .format(which, ', '.join(t for _, t in list(seen.values())[0])))
        else:
            rep.fail('{} costmap plugin stack differs across platforms - each '
                     'platform then builds its obstacle picture differently:'
                     .format(which))
            for robot in sorted(seen):
                rep.fail('    {:<13s} {}'
                         .format(robot,
                                 ', '.join('{}={}'.format(n, t)
                                           for n, t in seen[robot])))

    for robot in sorted(PLANNER_CFG):
        path = os.path.join(src, PLANNER_CFG[robot])
        if not os.path.isfile(path):
            rep.fail('{}: planner config missing'.format(robot))
            continue
        text = open(path).read()
        for key in ('acc_lim_x', 'acc_lim_y', 'acc_lim_theta'):
            m = re.search(r'^\s*{}\s*:\s*([-\d.eE+]+)'.format(key), text,
                          re.M)
            if m is None:
                rep.fail('{}: {} not declared'.format(robot, key))
                continue
            got, exp = float(m.group(1)), float(plan[key])
            if approx(got, exp):
                rep.ok('{:<13s} {} = {}'.format(robot, key, got))
            else:
                rep.fail('{}: {} = {} but config says {} - the planner is '
                         'allowed to demand more of this platform than of the '
                         'others'.format(robot, key, got, exp))


def check_trajectory_follower(src, cfg, rep):
    """15. The fixed-trajectory follower uses the declared gains."""
    rep.section('15. The fixed-trajectory follower uses the declared '
                'gains')
    want = cfg.get('actuation', {}).get('trajectory_follower')
    if not want:
        rep.fail('sim_config.yaml declares no actuation.trajectory_follower')
        return

    PARAM_MAP = {
        'k_xte':               ('k_xte', 'k_xte'),
        'xte_curv_max':        ('xte_curv_max', 'xte_curv_max'),
        'lookahead_min_m':     ('lookahead_min', 'lookahead_min'),
        'lookahead_max_m':     ('lookahead_max', 'lookahead_max'),
        'lookahead_k_s':       ('lookahead_k', 'lookahead_k'),
        'align_threshold_rad': ('align_threshold', 'align_threshold'),
        'curve_slowdown':      ('curve_slowdown', 'curve_slowdown'),
        'w_v_floor_m_s':       ('w_v_floor', 'w_v_floor'),
        'min_aim_dist_m':      ('min_aim_dist', 'min_aim_dist'),
    }

    lp = os.path.join(src, 'robot_metrics/launch/trajectory_follow.launch')
    np_ = os.path.join(src, 'robot_metrics/scripts/trajectory_follower.py')
    if not os.path.isfile(lp) or not os.path.isfile(np_):
        rep.fail('trajectory_follow.launch or trajectory_follower.py missing')
        return
    launch = io.open(lp, encoding='utf-8').read()
    node = io.open(np_, encoding='utf-8').read()

    for key, (arg, param) in sorted(PARAM_MAP.items()):
        expected = want.get(key)
        if expected is None:
            rep.fail('sim_config declares no trajectory_follower.%s' % key)
            continue
        m = re.search(r'<arg\s+name="%s"\s+default="([^"]+)"' % re.escape(arg),
                      launch)
        if not m:
            rep.fail('%-20s is not exposed in trajectory_follow.launch'
                     % key)
            continue
        if not approx(float(m.group(1)), float(expected)):
            rep.fail('%-20s launch dice %s, sim_config dice %s'
                     % (key, m.group(1), expected))
            continue
        d = re.search(r"get_param\('~%s',\s*([0-9.]+)\)" % re.escape(param),
                      node)
        if d and not approx(float(d.group(1)), float(expected)):
            rep.fail('%-20s the node default is %s, sim_config says %s '
                     '- if the launch failed, the run would use the node\'s'
                     % (key, d.group(1), expected))
            continue
        rep.ok('%-20s = %-6s (launch, node and config agree)'
               % (key, expected))

    others = []
    for root, _dirs, files in os.walk(src):
        for f in files:
            if f == 'trajectory_follow.launch':
                others.append(os.path.join(root, f))
    if len(others) == 1:
        rep.ok('a single trajectory_follow.launch: the three platforms '
               'share the follower')
    else:
        rep.fail('%d trajectory_follow.launch found; the platforms could '
                 'be using different gains' % len(others))


def check_spawn_source(src, cfg, rep):
    rep.section('9. Gazebo loads the model files the tooling maintains')
    platforms = (cfg.get('actuation') or {}).get('platforms') or {}
    for robot, rel in sorted(SPAWN_SOURCE.items()):
        loaded = os.path.join(src, rel)
        if not os.path.isfile(loaded):
            rep.fail('{}: launch spawns {} which does not exist'
                     .format(robot, rel))
            continue

        target = float((cfg.get('mass_matching') or {}).get('target_kg', 45.0))
        tol = float((cfg.get('mass_matching') or {}).get('tolerance_kg', 0.05))
        try:
            model = mp.load(loaded)
            mass = model.total_mass()
        except Exception as e:                                  # noqa: BLE001
            rep.fail('{}: cannot weigh {}: {}'.format(robot, rel, e))
            continue

        if abs(mass - target) <= tol:
            rep.ok('{:<13s} spawns {} at {:.4f} kg'
                   .format(robot, rel, mass))
        else:
            rep.fail('{}: Gazebo loads {}, which weighs {:.4f} kg against the '
                     '{:.1f} kg the mass matching sets. This platform is NOT '
                     'mass-matched - scale_masses.py is editing a different '
                     'file from the one that is spawned.'
                     .format(robot, rel, mass, target))

        declared = (platforms.get(robot) or {}).get('declared_in')
        if declared and declared != rel:
            rep.warn('{}: its actuation budget is declared in {} while '
                     'Gazebo spawns {}. Expected wherever the model is spawned '
                     'from an SDF but gazebo_ros_control reads the effort limit '
                     'from robot_description - true for the differential and '
                     'the tracked platform. Keep the two in step.'
                     .format(robot, declared, rel))


GT_NAME_SOURCES = {
    'rocker_bogie': ('rocker_bogie/launch/waypoint_navigation.launch',
                     'rocker_bogie/launch/lcmine_rocker_bogie_world.launch'),
    'differential': ('differential/launch/waypoint_navigation.launch',
                     'differential/launch/lcmine_husky_world.launch'),
    'tracked': ('tracked/gazebo_continuous_track_example/launch/'
                'waypoint_navigation.launch',
                'tracked/gazebo_continuous_track_example/launch/'
                'lcmine_two_track_world.launch'),
}


LIDAR_TF_SOURCE = {
    'differential': 'differential/urdf_xacro/husky_gazebo.urdf.xacro',
    'tracked': ('tracked/gazebo_continuous_track_example/'
                'urdf_xacro/two_track_robot_gazebo.urdf.xacro'),
}


SENSOR_TF_SOURCE = {
    'differential': 'differential/urdf_xacro/husky_gazebo.urdf.xacro',
    'tracked': ('tracked/gazebo_continuous_track_example/'
                'urdf_xacro/two_track_robot_gazebo.urdf.xacro'),
}

SENSOR_MOUNTS = [
    ('lidar', ('gpu_ray', 'ray'), 'lidar_height_above_contact_m'),
    ('camera', ('camera',), 'camera_height_above_contact_m'),
]


def _sensor_pose(model, types):
    """Pose of the first sensor of any of those types, wherever it is."""
    for link in model.links.values():
        for s in link.sensors:
            if s.get('type') in types:
                return link.pose @ s['pose']
    return None


def _contact_z(model, robot, cfg, spec):
    """z of the ground contact plane, in the model file's own frame."""
    mounting = cfg.get('sensor_mounting') or {}
    drop = (mounting.get('contact_plane_below_axle_m') or {}).get(robot)
    wg = specs.wheel_geometry(model, spec.get('wheel_pattern', r'wheel'))
    axle = wg.get('axle_height', float('nan'))
    if drop is None:
        drop = wg.get('radius', float('nan'))
    if not (np.isfinite(axle) and np.isfinite(float(drop))):
        return None
    return axle - float(drop)


def _sensor_heights(model, robot, cfg, spec):
    """{sensor: height of its mount above the contact plane}."""
    contact = _contact_z(model, robot, cfg, spec)
    if contact is None:
        return None
    out = {}
    for sensor, types, _ in SENSOR_MOUNTS:
        T = _sensor_pose(model, types)
        if T is None:
            continue
        out[sensor] = float(T[2, 3]) - contact
    return out


def check_sensor_heights(src, cfg, rep):
    rep.section('13. The three platforms mount their sensors at the same '
                'height, in the files Gazebo spawns')
    mounting = cfg.get('sensor_mounting') or {}
    tol = float(mounting.get('height_tolerance_m', 0.001))
    if not mounting:
        rep.warn('sim_config declares no sensor_mounting block; nothing to '
                 'check the mounting heights against')
        return

    measured = {}
    for robot, rel in sorted(SPAWN_SOURCE.items()):
        spec = specs.ROBOTS.get(robot) or {}
        try:
            model = mp.load(os.path.join(src, rel))
        except Exception as e:                                  # noqa: BLE001
            rep.fail('{}: cannot read {}: {}'.format(robot, rel, e))
            continue
        h = _sensor_heights(model, robot, cfg, spec)
        if not h:
            rep.fail('{}: no sensor mounts, or no wheel geometry to refer them '
                     'to, in {} - the file Gazebo spawns'.format(robot, rel))
            continue
        measured[robot] = h
        for sensor, _, key in SENSOR_MOUNTS:
            if sensor not in h:
                rep.warn('{:<13s} has no {} mount in {}'
                         .format(robot, sensor, rel))
                continue
            exp = mounting.get(key)
            if exp is None:
                rep.warn('{:<13s} {} at {:.4f} m (no {} in sim_config)'
                         .format(robot, sensor, h[sensor], key))
            elif abs(h[sensor] - float(exp)) <= tol:
                rep.ok('{:<13s} {:<7s} {:.4f} m above contact in {}'
                       .format(robot, sensor, h[sensor], rel))
            else:
                rep.fail('{}: Gazebo spawns {}, which puts the {} {:.4f} m '
                         'above the contact plane against the {:.4f} m '
                         'sim_config declares. Sensor placement is NOT '
                         'controlled for on this platform.'
                         .format(robot, rel, sensor, h[sensor], float(exp)))

    for sensor, _, _ in SENSOR_MOUNTS:
        vals = {r: h[sensor] for r, h in measured.items() if sensor in h}
        if len(vals) < 2:
            continue
        spread = max(vals.values()) - min(vals.values())
        if spread <= tol:
            rep.ok('{:<7s} spread across platforms {:.4f} m'
                   .format(sensor, spread))
        else:
            rep.fail('{} height spread across platforms is {:.4f} m ({}). The '
                     'three do not observe the gallery from the same place, so '
                     'the difference is not attributable to locomotion alone.'
                     .format(sensor, spread, ', '.join(
                         '{} {:.4f}'.format(k, v)
                         for k, v in sorted(vals.items()))))

    for robot, rel in sorted(SENSOR_TF_SOURCE.items()):
        if robot not in measured:
            continue
        spec = specs.ROBOTS.get(robot) or {}
        try:
            model = mp.load(os.path.join(src, rel))
        except Exception as e:                                  # noqa: BLE001
            rep.warn('{}: cannot read its robot_description {}: {}'
                     .format(robot, rel, e))
            continue
        h = _sensor_heights(model, robot, cfg, spec)
        if not h:
            rep.warn('{}: no sensor mounts in {}'.format(robot, rel))
            continue
        for sensor, _, _ in SENSOR_MOUNTS:
            if sensor not in h or sensor not in measured[robot]:
                continue
            d = h[sensor] - measured[robot][sensor]
            if abs(d) <= tol:
                rep.ok('{:<13s} robot_description agrees on the {} ({:.4f} m)'
                       .format(robot, sensor, h[sensor]))
            else:
                rep.fail('{}: Gazebo puts the {} {:.4f} m above the contact '
                         'plane but {} - what robot_state_publisher turns into '
                         'TF - says {:.4f} m. Its measurements are transformed '
                         '{:+.4f} m off in z.'
                         .format(robot, sensor, measured[robot][sensor], rel,
                                 h[sensor], d))


def _imu_offset_from_com(model):
    """imu_link minus centre of mass, in the model base frame.  None if missing."""
    link = model.links.get('imu_link')
    if link is None:
        return None
    com = np.asarray(model.center_of_mass(), dtype=float)
    if not np.isfinite(com).all():
        return None
    return np.asarray(link.pose[:3, 3], dtype=float) - com


def check_imu_at_centre_of_mass(src, cfg, rep):
    rep.section('13b. The IMU of the three platforms sits at its centre '
                'of mass')
    mounting = cfg.get('sensor_mounting') or {}
    if not mounting.get('imu_at_centre_of_mass'):
        rep.warn('sim_config does not declare imu_at_centre_of_mass; the IMU '
                 'lever arm is not checked')
        return
    tol = float(mounting.get('imu_lever_arm_tolerance_m', 0.002))

    measured = {}
    for robot, rel in sorted(SPAWN_SOURCE.items()):
        try:
            model = mp.load(os.path.join(src, rel))
        except Exception as e:                                  # noqa: BLE001
            rep.fail('{}: cannot read {}: {}'.format(robot, rel, e))
            continue
        r = _imu_offset_from_com(model)
        if r is None:
            rep.fail('{}: no imu_link, or no centre of mass, in {} - the '
                     'file Gazebo spawns'.format(robot, rel))
            continue
        measured[robot] = r
        d = float(np.linalg.norm(r))
        if d <= tol:
            rep.ok('{:<13s} IMU a {:.4f} m de su CM en {}'
                   .format(robot, d, rel))
        else:
            rep.fail('{}: Gazebo spawns {}, which leaves the IMU {:.4f} m from '
                     'the centre of mass (r = [{:.4f} {:.4f} {:.4f}]) against a '
                     'tolerance of {:.4f} m. Its accelerometer carries a lever-arm '
                     'term the others lack, so its vibration is not comparable. '
                     'Recompute the mount with imu_target.py.'
                     .format(robot, rel, d, r[0], r[1], r[2], tol))

    for robot, rel in sorted(SENSOR_TF_SOURCE.items()):
        if robot not in measured:
            continue
        try:
            model = mp.load(os.path.join(src, rel))
        except Exception as e:                                  # noqa: BLE001
            rep.warn('{}: cannot read its robot_description {}: {}'
                     .format(robot, rel, e))
            continue
        link = model.links.get('imu_link')
        base = model.links.get('base_link') or model.links.get('body')
        if link is None or base is None:
            rep.warn('{}: no imu_link o no link base en {}'.format(robot, rel))
            continue
        p_tf = (np.asarray(link.pose[:3, 3], dtype=float)
                - np.asarray(base.pose[:3, 3], dtype=float))
        try:
            spawned = mp.load(os.path.join(src, SPAWN_SOURCE[robot]))
        except Exception:                                       # noqa: BLE001
            continue
        s_link = spawned.links['imu_link']
        s_base = (spawned.links.get('base_link') or spawned.links.get('body'))
        p_gz = (np.asarray(s_link.pose[:3, 3], dtype=float)
                - np.asarray(s_base.pose[:3, 3], dtype=float))
        d = float(np.linalg.norm(p_tf - p_gz))
        if d <= tol:
            rep.ok('{:<13s} robot_description puts the IMU at the same point '
                   '({:.4f} m)'.format(robot, d))
        else:
            rep.fail('{}: Gazebo puts the IMU at [{:.4f} {:.4f} {:.4f}] '
                     'relative to the base link but {} - what '
                     'robot_state_publisher turns into TF - says '
                     '[{:.4f} {:.4f} {:.4f}], {:.4f} m apart.'
                     .format(robot, p_gz[0], p_gz[1], p_gz[2], rel,
                             p_tf[0], p_tf[1], p_tf[2], d))


def check_ground_truth_name(src, cfg, rep):
    rep.section('12. The ground-truth model name agrees everywhere')
    spawn = cfg.get('spawn', {}) or {}
    for robot in sorted(GT_NAME_SOURCES):
        nav_rel, world_rel = GT_NAME_SOURCES[robot]
        nav_p = os.path.join(src, nav_rel)
        world_p = os.path.join(src, world_rel)
        if not os.path.isfile(nav_p) or not os.path.isfile(world_p):
            rep.fail('{}: launch file missing'.format(robot))
            continue
        m = re.search(r'name="model_name"\s+value="([^"]+)"', open(nav_p).read())
        logger_name = m.group(1) if m else None
        m = re.search(r'-model\s+([A-Za-z_0-9]+)', open(world_p).read())
        spawned_name = m.group(1) if m else None
        declared = (spawn.get(robot) or {}).get('model_name')

        if logger_name is None:
            rep.fail('{}: waypoint_navigation.launch passes no model_name'
                     .format(robot))
            continue
        if spawned_name is None:
            rep.fail('{}: no "-model" in the world launch'.format(robot))
            continue
        if logger_name == spawned_name == declared:
            rep.ok('{:<13s} ground-truth model name = {}'.format(robot, logger_name))
        else:
            rep.fail('{}: the ground truth will be EMPTY - logger looks up "{}", '
                     'Gazebo spawns "{}", sim_config declares "{}"'
                     .format(robot, logger_name, spawned_name, declared))


SLAM_LAUNCH = {
    'rocker_bogie': 'rocker_bogie/launch/rtabmap_3d_slam.launch',
    'differential': 'differential/launch/rtabmap_3d_slam.launch',
    'tracked': ('tracked/gazebo_continuous_track_example/launch/'
                'rtabmap_3d_slam.launch'),
}

SLAM_PER_PLATFORM = ('frame_id', 'odom_frame_id', 'base_frame', 'tf_prefix')


def check_slam_parity(src, cfg, rep):
    rep.section('11. The three platforms configure SLAM identically')
    vals = {}
    for robot, rel in sorted(SLAM_LAUNCH.items()):
        path = os.path.join(src, rel)
        if not os.path.isfile(path):
            rep.fail('{}: {} missing'.format(robot, rel))
            return
        d = {}
        for m in re.finditer(r'<param\s+name="([^"]+)"[^>]*?value="([^"]*)"',
                             open(path).read()):
            d[m.group(1)] = m.group(2)
        vals[robot] = d

    keys = set()
    for d in vals.values():
        keys |= set(d.keys())

    robots = sorted(vals)
    bad = 0
    for k in sorted(keys):
        if any(p in k for p in SLAM_PER_PLATFORM):
            continue
        row = [vals[r].get(k, '(absent)') for r in robots]
        if len(set(row)) == 1:
            continue
        bad += 1
        rep.fail('{} differs: {}'.format(
            k, ', '.join('{}={}'.format(r, v) for r, v in zip(robots, row))))
    if not bad:
        rep.ok('{} SLAM parameters, identical across the three platforms'
               .format(len(keys)))
        rep.ok('(frame and topic names that name the platform are exempt)')


def check_joint_state_rate(src, cfg, rep):
    rep.section('17. The three publish joint_states at the same rate')
    declared = ((cfg.get('sensor_rates') or {}).get('joint_states_hz'))
    vals = {}
    for robot in sorted(LAUNCH_PATHS):
        path = os.path.join(src, LAUNCH_PATHS[robot])
        if not os.path.isfile(path):
            rep.fail('{}: {} missing'.format(robot, LAUNCH_PATHS[robot]))
            return
        m = re.search(r'joint_state_controller:\s*\n'
                      r'(?:\s*#[^\n]*\n)*'
                      r'\s*type:\s*\S+\s*\n'
                      r'(?:\s*#[^\n]*\n)*'
                      r'\s*publish_rate:\s*([0-9.]+)',
                      open(path).read())
        if not m:
            rep.fail('{}: no publish_rate for joint_state_controller'
                     .format(robot))
            return
        vals[robot] = float(m.group(1))

    if len(set(vals.values())) != 1:
        rep.fail('joint_states publish_rate differs: {}'.format(
            ', '.join('{}={:g}'.format(r, v) for r, v in sorted(vals.items()))))
        return
    rate = next(iter(vals.values()))
    if declared is not None and float(declared) != rate:
        rep.fail('joint_states at {:g} Hz but sim_config declares {:g}'
                 .format(rate, float(declared)))
        return
    rep.ok('joint_states at {:g} Hz on the three{}'.format(
        rate, ' (declared in sim_config)' if declared is not None else ''))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_src = os.path.abspath(os.path.join(here, '..', '..'))
    default_cfg = os.path.join(here, '..', 'config', 'sim_config.yaml')

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--src', default=default_src,
                        help='catkin src directory (default: inferred)')
    parser.add_argument('--config', default=default_cfg,
                        help='path to sim_config.yaml')
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    rep = Report()
    print('=' * 72)
    print('SIMULATION PARITY CHECK')
    print('=' * 72)
    print('src    : {}'.format(args.src))
    print('config : {}'.format(os.path.abspath(args.config)))

    check_worlds_identical(args.src, rep)

    ref_world = os.path.join(args.src, WORLD_PATHS['rocker_bogie'])
    if os.path.isfile(ref_world):
        root = ET.parse(ref_world).getroot()
        check_physics(root, cfg, rep)
        check_step_obstacle(root, cfg, rep)
    else:
        rep.fail('reference world not found, skipping content checks')

    check_terrain_friction(args.src, cfg, rep)
    check_robot_contact(args.src, cfg, rep)
    check_terrain_shared(args.src, rep)
    check_spawn(args.src, cfg, rep)
    check_sensor_noise(args.src, cfg, rep)
    check_actuation(args.src, cfg, rep)
    check_spawn_source(args.src, cfg, rep)
    check_command_path(args.src, cfg, rep)
    check_slam_parity(args.src, cfg, rep)
    check_ground_truth_name(args.src, cfg, rep)
    check_sensor_heights(args.src, cfg, rep)
    check_imu_at_centre_of_mass(args.src, cfg, rep)
    check_trajectory_follower(args.src, cfg, rep)
    check_contact_stiffness(args.src, cfg, rep)
    check_joint_state_rate(args.src, cfg, rep)

    rep.dump()
    print('')
    print('=' * 72)
    if rep.failed:
        print('RESULT: FAIL - do not use this configuration for paper results')
        print('=' * 72)
        return 1
    print('RESULT: PASS - the three platforms share world, physics and terrain')
    print('=' * 72)
    return 0


if __name__ == '__main__':
    sys.exit(main())
