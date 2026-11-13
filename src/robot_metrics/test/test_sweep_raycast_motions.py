#!/usr/bin/env python3
import math
import os
import queue
import sys
import xml.etree.ElementTree as ET

import numpy as np
import rospy
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import SetModelState, SpawnModel
from geometry_msgs.msg import Pose
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import PointCloud2

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
SRC = os.path.dirname(PKG)
sys.path.insert(0, os.path.join(PKG, 'scripts'))
from sweep_distortion import deform, phase  # noqa: E402

REV = 0.1
SECTORS = 360
TRUE_DIRECTION = -1.0
X0 = np.array([0.0, 0.0, 0.8])
NPT = {1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2', 5: 'i4', 6: 'u4', 7: 'f4', 8: 'f8'}

BOXES = [((4.0, 0.0, 1.0), (1.0, 2.0, 2.0)),
         ((-2.0, 4.0, 0.75), (1.5, 1.5, 1.5)),
         ((0.0, -5.0, 1.5), (6.0, 0.4, 3.0)),
         ((-6.0, -1.0, 1.0), (0.8, 0.8, 2.0))]
CYLINDERS = [((3.0, 3.5, 1.25), 0.3, 2.5),
             ((2.0, -2.0, 0.9), 0.2, 1.8),
             ((-3.0, -3.0, 1.0), 0.5, 2.0)]

MOTIONS = [('yaw', (0, 0, 3.0), (0, 0, 0)),
               ('roll', (2.0, 0, 0), (0, 0, 0)),
               ('pitch', (0, 2.0, 0), (0, 0, 0)),
               ('forward x', (0, 0, 0), (2.0, 0, 0)),
               ('lateral y', (0, 0, 0), (0, 2.0, 0)),
               ('yaw + forward', (0, 0, 3.0), (2.0, 0, 0)),
               ('three axes', (1.5, 1.5, 1.5), (0, 0, 0)),
               ('three axes + forward', (1.5, 1.5, 1.5), (1.5, 1.0, 0))]


def sdf_scene():
    links = []
    for i, (c, s) in enumerate(BOXES):
        g = '<geometry><box><size>%g %g %g</size></box></geometry>' % s
        links.append('<link name="box%d"><pose>%g %g %g 0 0 0</pose><collision name="c">%s'
                     '</collision><visual name="v">%s</visual></link>' % ((i,) + c + (g, g)))
    for i, (c, r, h) in enumerate(CYLINDERS):
        g = ('<geometry><cylinder><radius>%g</radius><length>%g</length></cylinder>'
             '</geometry>' % (r, h))
        links.append('<link name="cil%d"><pose>%g %g %g 0 0 0</pose><collision name="c">%s'
                     '</collision><visual name="v">%s</visual></link>' % ((i,) + c + (g, g)))
    return ('<sdf version="1.6"><model name="scene"><static>true</static>%s</model></sdf>'
            % ''.join(links))


def sdf_sensor():
    f = os.path.join(SRC, 'differential/model/differential/model.sdf')
    sensor = ET.parse(f).getroot().find(".//sensor[@name='velodyne-VLP16']")
    sensor.find('pose').text = '0 0 0 0 0 0'
    sensor.find('update_rate').text = '50'
    ray = sensor.find('ray')
    noise = ray.find('noise')
    if noise is not None:
        ray.remove(noise)
    plug = sensor.find('plugin')
    plug.find('topicName').text = '/bench/points'
    plug.find('frameName').text = 'bench_lidar'
    plug.find('gaussianNoise').text = '0.0'
    return ('<sdf version="1.6"><model name="bench_lidar"><static>true</static>'
            '<link name="link">%s</link></model></sdf>'
            % ET.tostring(sensor, encoding='unicode'))


def sdf_dist(p):
    d = p[:, 2].copy()
    for c, s in BOXES:
        q = np.abs(p - c) - np.array(s) / 2
        d = np.minimum(d, np.linalg.norm(np.maximum(q, 0), axis=1)
                       + np.minimum(q.max(1), 0))
    for c, r, h in CYLINDERS:
        q = np.stack([np.hypot(p[:, 0] - c[0], p[:, 1] - c[1]) - r,
                      np.abs(p[:, 2] - c[2]) - h / 2], 1)
        d = np.minimum(d, np.linalg.norm(np.maximum(q, 0), axis=1)
                       + np.minimum(q.max(1), 0))
    return d


def occluded(o, p):
    v = p - o
    L = np.linalg.norm(v, axis=1)
    d = v / L[:, None]
    m = np.maximum(0.05, 0.03 * L)
    t = np.full(len(p), 0.05)
    viva = np.ones(len(p), bool)
    for _ in range(400):
        s = sdf_dist(o + t[:, None] * d)
        viva &= (s >= 0.003) & (t < L - m)
        t[viva] += np.maximum(s[viva], 0.002)
        if not viva.any():
            break
    return t < L - m


def cloud(msg):
    dt = np.dtype({'names': [f.name for f in msg.fields],
                   'formats': [NPT[f.datatype] for f in msg.fields],
                   'offsets': [f.offset for f in msg.fields],
                   'itemsize': msg.point_step})
    a = np.frombuffer(msg.data, dtype=dt)
    p = np.stack([a['x'], a['y'], a['z']], 1).astype(float)
    return p[np.isfinite(p).all(1)]


class Bench(object):
    def __init__(self):
        self.q = queue.Queue()
        rospy.Subscriber('/bench/points', PointCloud2, self.q.put,
                         queue_size=4, buff_size=2 ** 26)
        rospy.wait_for_service('/gazebo/spawn_sdf_model')
        spawn = rospy.ServiceProxy('/gazebo/spawn_sdf_model', SpawnModel)
        spawn('scene', sdf_scene(), '', Pose(), 'world')
        spawn('bench_lidar', sdf_sensor(), '', Pose(), 'world')
        self.set = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState)

    def capture(self, R, x):
        st = ModelState(model_name='bench_lidar', reference_frame='world')
        (st.pose.position.x, st.pose.position.y, st.pose.position.z) = x
        (st.pose.orientation.x, st.pose.orientation.y, st.pose.orientation.z,
         st.pose.orientation.w) = Rotation.from_matrix(R).as_quat()
        self.set(st)
        t_set = rospy.get_time()
        while not self.q.empty():
            self.q.get_nowait()
        n = 0
        while n < 2:
            msg = self.q.get(timeout=60.0)
            n += msg.header.stamp.to_sec() > t_set
        return cloud(msg)


def trajectory(w, v):
    w, v = np.array(w, float), np.array(v, float)

    def f(us):
        return (Rotation.from_rotvec(w * us * REV).as_matrix(), X0 + v * us * REV)
    return f


def u_driver(xyz, cut):
    return np.mod(np.arctan2(-xyz[:, 1], xyz[:, 0]) + cut,
                  2 * math.pi) / (2 * math.pi)


def to_world(c, pose_de_u, cut):
    k = np.minimum((u_driver(c, cut) * SECTORS).astype(int), SECTORS - 1)
    w, o = np.empty_like(c), np.empty_like(c)
    for s in np.unique(k):
        sel = k == s
        R, x = pose_de_u((s + 0.5) / SECTORS)
        w[sel] = c[sel].dot(R.T) + x
        o[sel] = x
    return w, o


def fails(msg):
    rospy.logerr('FAIL: ' + msg)
    return 1


def main():
    rospy.init_node('sweep_raycast_motions')
    out_dir = os.path.expanduser(rospy.get_param('~output', '~/sweep_raycast_motions'))
    cut = math.radians(float(rospy.get_param('~cut_angle_deg', 0.0)))
    os.makedirs(out_dir, exist_ok=True)
    err = 0

    phi = np.linspace(-math.pi, math.pi, 1875, endpoint=False)
    dd = np.stack([np.cos(phi), np.sin(phi)], 1)
    e = np.abs(phase(dd[:, 0], dd[:, 1], cut, TRUE_DIRECTION) - u_driver(dd, cut))
    e = np.minimum(e, 1 - e).max()
    rospy.loginfo('phase(%+d) vs driver firing order: max %.2e of a sweep',
                  TRUE_DIRECTION, e)
    if e > 1e-9:
        err |= fails('phase(%+d) does not reproduce the driver firing order' % TRUE_DIRECTION)

    bench = Bench()
    I = np.eye(3)
    a1 = bench.capture(I, X0)
    bench.capture(Rotation.from_rotvec([0, 0, 0.5]).as_matrix(), X0 + 0.3)
    a2 = bench.capture(I, X0)
    if len(a1) != len(a2) or np.abs(a1 - a2).max() > 1e-4:
        return fails('the capture does not follow the teleport')
    g = sdf_dist(a1 + X0)
    rospy.loginfo('static scene: %d points, residual p99 %.2f mm, occluded %d',
                  len(a1), 1e3 * np.percentile(np.abs(g), 99),
                  occluded(np.tile(X0, (len(a1), 1)), a1 + X0).sum())

    for name, w, v in MOTIONS:
        pose_de_u = trajectory(w, v)
        R0, x0 = pose_de_u(0.0)
        parts = []
        for s in range(SECTORS):
            xyz = bench.capture(*pose_de_u((s + 0.5) / SECTORS))
            sel = np.minimum((u_driver(xyz, cut) * SECTORS).astype(int),
                             SECTORS - 1) == s
            parts.append(xyz[sel])
        truth = np.concatenate(parts)
        ref = bench.capture(R0, x0)
        vw, vo = to_world(truth, pose_de_u, cut)
        res_v = np.abs(sdf_dist(vw))
        oc_v = occluded(vo, vw)
        lost = occluded(np.tile(x0, (len(vw), 1)), vw)
        mod = deform(ref, phase(ref[:, 0], ref[:, 1], cut, TRUE_DIRECTION), SECTORS,
                      pose_de_u)
        mw, mo = to_world(mod, pose_de_u, cut)
        res = np.abs(sdf_dist(mw))
        ghosts = occluded(mo, mw)
        q = (np.linalg.norm(w) * np.linalg.norm(mod, axis=1)
             + np.linalg.norm(v)) * REV / SECTORS
        excess = np.percentile(res - q, 99)
        tol = np.percentile(res_v, 99)
        rospy.loginfo('%-18s direction %+d: residual p50 %.2f p99 %.2f mm, above the '
                      'one-sector slack p99 %.2f mm | ghosts %.3f %%', name,
                      TRUE_DIRECTION, 1e3 * np.median(res), 1e3 * np.percentile(res, 99),
                      1e3 * excess, 100 * ghosts.mean())
        rospy.loginfo('%-18s truth: residual p99 %.2f mm, occluded %.3f %% | '
                      'surface lost by the model %.3f %%', name,
                      1e3 * tol, 100 * oc_v.mean(), 100 * lost.mean())
        if excess > tol:
            err |= fails('%s: the model does not reproduce sequential ray casting '
                         '(p99 above slack %.1f mm > %.1f of the sensor itself)'
                         % (name, 1e3 * excess, 1e3 * tol))
        save = {'truth': truth, 'ref': ref, 'model': mod,
                  'ghosts': ghosts, 'lost': lost}
        np.savez_compressed(os.path.join(out_dir, name.replace(' ', '_')
                                         .replace('+', 'plus') + '.npz'), **save)

    rospy.loginfo('clouds in %s', out_dir)
    if err:
        rospy.logerr('FAILURES')
    else:
        rospy.loginfo('ALL OK')
    return err


if __name__ == '__main__':
    sys.exit(main())
