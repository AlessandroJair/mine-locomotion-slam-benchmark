#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sweep distortion of a spinning LiDAR, applied by formula."""
import math
import threading
from collections import deque

import numpy as np

NPT = {1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2', 5: 'i4', 6: 'u4', 7: 'f4', 8: 'f8'}
PF_FLOAT32 = 7
RESERVED = ('t', 'time', 'stamps', 'timestamp')
COLUMNS = 1875
AZ_MIN = -3.14159
AZ_STEP = 2 * 3.14159 / (COLUMNS - 1)
RINGS = 16
EDGE_ABS, EDGE_REL = 0.10, 0.03
GRAZING = 0.1
NORMAL_SPAN = 6
HISTORY = 2.0


def quat_mat(q):
    """3x3 rotation matrix of a quaternion (x, y, z, w)."""
    x, y, z, w = q
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return np.array([
        [1.0 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1.0 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1.0 - (xx + yy)]])


def slerp(q0, q1, u):
    """Spherical interpolation between two quaternions (x, y, z, w)."""
    a = np.asarray(q0, dtype=float)
    b = np.asarray(q1, dtype=float)
    d = float(np.dot(a, b))
    if d < 0.0:
        b, d = -b, -d
    if d > 0.9995:
        r = a + u * (b - a)
        return r / np.linalg.norm(r)
    th = math.acos(max(-1.0, min(1.0, d)))
    s = math.sin(th)
    return (math.sin((1.0 - u) * th) / s) * a + (math.sin(u * th) / s) * b


def phase(x, y, cut, direction):
    """(2): the sweep fraction at which each point was measured, in [0, 1)."""
    return np.mod(direction * (np.arctan2(y, x) - cut),
                  2.0 * math.pi) / (2.0 * math.pi)


def surface(p, ring, span=1):
    """Depth-jump edges within +-span columns and range-image normals of a ring-organised cloud."""
    col = np.mod(np.round(np.mod(np.arctan2(p[:, 1], p[:, 0]) - AZ_MIN, 2 * math.pi)
                          / AZ_STEP).astype(int), COLUMNS - 1)
    r = ring.astype(int) + 1
    img = np.full((RINGS + 2, COLUMNS - 1, 3), np.nan)
    img[r, col] = p
    rng = np.linalg.norm(img, axis=2)
    jump = lambda s: np.nan_to_num(np.abs(rng - np.roll(rng, s, 1)), nan=np.inf)[r, col]
    edge = (np.max([jump(s) for s in range(-span, span + 1) if s], axis=0)
            > np.maximum(EDGE_ABS, EDGE_REL * np.linalg.norm(p, axis=1)))
    h = np.roll(img, -span, 1)[r, col] - np.roll(img, span, 1)[r, col]
    up, down = img[r + 1, col], img[r - 1, col]
    v = np.where(np.isnan(up), p, up) - np.where(np.isnan(down), p, down)
    with np.errstate(invalid='ignore', divide='ignore'):
        n = np.cross(h, v)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
    return edge, n


def deform(xyz, u, sectors, pose_de_u, normal=None):
    """(1) by sectors: apply the sweep distortion to an instantaneous cloud.
    With normals, each point then slides on its local plane back onto its own ray."""
    T0 = pose_de_u(0.0)
    if T0 is None:
        return xyz.copy()
    R0, x0 = T0
    k = np.minimum((u * sectors).astype(np.int64), sectors - 1)
    out = xyz.copy()
    n = None if normal is None else normal.copy()
    for s in np.unique(k):
        sel = k == s
        Ti = pose_de_u((s + 0.5) / sectors)
        if Ti is None:
            continue
        Ri, xi = Ti
        out[sel] = (R0.dot(xyz[sel].T).T + (x0 - xi)).dot(Ri)
        if n is not None:
            n[sel] = R0.dot(normal[sel].T).T.dot(Ri)
    if n is None:
        return out
    ray = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    c = (n * ray).sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        d = (n * out).sum(1) / c
    ok = np.isfinite(d) & (np.abs(c) > GRAZING)
    out[ok] = ray[ok] * d[ok, None]
    return out


def deskew(xyz, u, sectors, pose_de_u):
    """Inverse of deform(): the LIO-SAM correction, p_ref = T0^-1 Ti p."""
    T0 = pose_de_u(0.0)
    if T0 is None:
        return xyz.copy()
    R0, x0 = T0
    k = np.minimum((u * sectors).astype(np.int64), sectors - 1)
    out = xyz.copy()
    for s in np.unique(k):
        sel = k == s
        Ti = pose_de_u((s + 0.5) / sectors)
        if Ti is None:
            continue
        Ri, xi = Ti
        out[sel] = (Ri.dot(xyz[sel].T).T + (xi - x0)).dot(R0)
    return out


class Deformer(object):
    def __init__(self):
        import rospy
        import tf2_ros
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import PointCloud2
        self.rospy, self.PointCloud2 = rospy, PointCloud2

        self.rev = 1.0 / float(rospy.get_param('~rotor_hz', 10.0))
        self.cut = math.radians(float(rospy.get_param('~cut_angle_deg', 0.0)))
        self.dir = 1.0 if float(rospy.get_param('~rotor_dir', -1.0)) >= 0 else -1.0
        self.sectors = int(rospy.get_param('~sectors', 360))
        self.model = rospy.get_param('~model_name', '')
        self.base = rospy.get_param('~base_frame', self.model + '/base_link')
        self.t_field = rospy.get_param('~time_field', 'time')
        self.frame = rospy.get_param('~frame_id', '')

        self.lock = threading.Lock()
        self.poses = deque()
        self.mount = None
        self.dtype = self.dtype_out = self.campos = None
        self.n_in = self.n_out = self.n_no_pose = self.n_no_mount = 0
        self.n_late = 0
        self.pending = []
        self.max_wait = 5.0 * self.rev

        self.tfbuf = tf2_ros.Buffer()
        self.tfl = tf2_ros.TransformListener(self.tfbuf)

        self.pub = rospy.Publisher(
            rospy.get_param('~output', '/velodyne_points'), PointCloud2,
            queue_size=2)
        rospy.Subscriber('/ground_truth/odom', Odometry, self.cb_gt,
                         queue_size=2000, tcp_nodelay=True)
        rospy.Subscriber(rospy.get_param('~input', '/velodyne_points_raw'),
                         PointCloud2, self.cb_cloud, queue_size=8,
                         buff_size=2 ** 26, tcp_nodelay=True)
        rospy.Timer(rospy.Duration(0.01), self.drain)
        rospy.on_shutdown(self.summary)

    def summary(self):
        """Final node summary."""
        deformed = self.n_out - self.n_no_pose
        line = ('sweep_distortion: inputs=%d deformed=%d undeformed=%d '
                 'late=%d no_mount=%d' %
                 (self.n_in, deformed, self.n_no_pose, self.n_late,
                  self.n_no_mount))
        if self.n_no_pose or self.n_no_mount or not deformed:
            self.rospy.logerr('%s  <-- THE RUN IS NOT VALID AS A SWEPT RUN', line)
        else:
            self.rospy.loginfo(line)

    def cb_gt(self, msg):
        """/ground_truth/odom (gazebo_ros_p3d): physics-step stamp."""
        p = msg.pose.pose
        t = msg.header.stamp.to_sec()
        with self.lock:
            self.poses.append((
                t,
                np.array([p.position.x, p.position.y, p.position.z]),
                np.array([p.orientation.x, p.orientation.y,
                          p.orientation.z, p.orientation.w])))
            while self.poses and t - self.poses[0][0] > HISTORY:
                self.poses.popleft()

    def prepare(self, msg):
        """Reuse the time channel if present, else add one."""
        from sensor_msgs.msg import PointField
        names, formats, offsets = [], [], []
        for f in msg.fields:
            names.append(f.name)
            formats.append(NPT[f.datatype])
            offsets.append(f.offset)
        self.dtype = np.dtype({'names': names, 'formats': formats,
                               'offsets': offsets, 'itemsize': msg.point_step})
        ya = [n for n in RESERVED if n in names]
        if ya:
            self.t_field = ya[0]
            self.dtype_out, self.campos = self.dtype, msg.fields
            self.point_step = msg.point_step
            self.rospy.loginfo(
                'the cloud already has a time channel "%s"; reusing it',
                self.t_field)
            return
        self.point_step = msg.point_step + 4
        self.dtype_out = np.dtype({
            'names': names + [self.t_field],
            'formats': formats + ['f4'],
            'offsets': offsets + [msg.point_step],
            'itemsize': self.point_step})
        self.campos = list(msg.fields) + [
            PointField(name=self.t_field, offset=msg.point_step,
                       datatype=PF_FLOAT32, count=1)]

    def pose_base(self, t, P):
        """World pose of the base at t, interpolated from the history snapshot P."""
        if len(P) < 2 or t < P[0][0] or t > P[-1][0]:
            return None
        lo, hi = 0, len(P) - 1
        while hi - lo > 1:
            m = (lo + hi) // 2
            if P[m][0] <= t:
                lo = m
            else:
                hi = m
        t0, x0, q0 = P[lo]
        t1, x1, q1 = P[hi]
        u = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
        return x0 + u * (x1 - x0), slerp(q0, q1, u)

    def pose_sensor(self, t, P):
        """T_mundo<-sensor(t) = T_mundo<-base(t) * T_base<-sensor."""
        pb = self.pose_base(t, P)
        if pb is None or self.mount is None:
            return None
        x, q = pb
        R = quat_mat(q)
        Rm, xm = self.mount
        return R.dot(Rm), R.dot(xm) + x

    def read_mount(self, msg):
        """T_base<-sensor, once, from TF."""
        import rospy
        try:
            tr = self.tfbuf.lookup_transform(
                self.base, msg.header.frame_id, rospy.Time(0),
                rospy.Duration(2.0))
        except Exception as e:                             # noqa: BLE001
            self.n_no_mount += 1
            rospy.logerr_throttle(
                5.0, 'NO CLOUD IS PUBLISHED (%d dropped so far): no '
                'TF %s <- %s (%s).  ~base_frame must be the model ROOT LINK, '
                'which is not always base_link: on the tracked it is '
                '`body`.  rtabmap receives nothing until this is fixed.',
                self.n_no_mount, self.base, msg.header.frame_id, e)
            return False
        v, r = tr.transform.translation, tr.transform.rotation
        self.mount = (quat_mat([r.x, r.y, r.z, r.w]),
                      np.array([v.x, v.y, v.z]))
        rospy.loginfo('mount %s <- %s: xyz=(%.4f, %.4f, %.4f)',
                      self.base, msg.header.frame_id, v.x, v.y, v.z)
        return True

    def cb_cloud(self, msg):
        """Only queue: the needed pose has not happened yet."""
        self.n_in += 1
        if self.mount is None and not self.read_mount(msg):
            return
        if self.dtype is None:
            self.prepare(msg)
        self.pending.append(msg)
        if len(self.pending) > 50:
            del self.pending[0]

    def drain(self, _event=None):
        """Process the clouds whose sweep the pose history already covers."""
        while self.pending:
            msg = self.pending[0]
            t0 = msg.header.stamp.to_sec()
            with self.lock:
                last = self.poses[-1][0] if self.poses else None
            if last is None:
                return
            if last < t0 + self.rev:
                if last - t0 < self.max_wait:
                    return
                self.n_late += 1
            del self.pending[0]
            self.process(msg, t0)

    def process(self, msg, t0):
        a = np.frombuffer(msg.data, dtype=self.dtype)
        x = a['x'].astype(np.float64)
        y = a['y'].astype(np.float64)
        z = a['z'].astype(np.float64)
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        u = phase(x, y, self.cut, self.dir)
        with self.lock:
            P = list(self.poses)

        def pose_de_u(us):
            return self.pose_sensor(t0 + us * self.rev, P)

        if pose_de_u(0.0) is None or pose_de_u(1.0) is None:
            self.n_no_pose += 1
            self.rospy.logerr_throttle(
                5.0, 'UNDEFORMED CLOUD (%d of %d): the pose history does not '
                'cover its sweep.  This measures an INSTANTANEOUS LiDAR, '
                'not a swept one: the run is NOT valid.',
                self.n_no_pose, self.n_in)
            out = np.stack([x, y, z], axis=1)
        else:
            xyz = np.stack([x, y, z], axis=1)
            normal = None
            if 'ring' in self.dtype.names:
                normal = np.full_like(xyz, np.nan)
                edge, n = surface(xyz[ok], a['ring'][ok], NORMAL_SPAN)
                n[edge] = np.nan
                normal[ok] = n
            out = deform(xyz, u, self.sectors, pose_de_u, normal)

        rec = np.zeros(int(np.count_nonzero(ok)), dtype=self.dtype_out)
        for name in self.dtype.names:
            rec[name] = a[name][ok]
        rec['x'], rec['y'], rec['z'] = out[ok, 0], out[ok, 1], out[ok, 2]
        rec[self.t_field] = (u[ok] * self.rev).astype(np.float32)
        rec = rec[np.argsort(rec[self.t_field], kind='stable')]

        empty = self.sectors - len(np.unique(
            np.minimum((u[ok] * self.sectors).astype(np.int64),
                       self.sectors - 1)))
        out_msg = self.PointCloud2()
        out_msg.header.stamp = msg.header.stamp
        out_msg.header.frame_id = self.frame or msg.header.frame_id
        out_msg.height = 1
        out_msg.width = len(rec)
        out_msg.fields = self.campos
        out_msg.is_bigendian = False
        out_msg.point_step = self.point_step
        out_msg.row_step = self.point_step * len(rec)
        out_msg.is_dense = True
        out_msg.data = rec.tobytes()
        self.pub.publish(out_msg)
        self.n_out += 1
        self.rospy.loginfo_throttle(
            5.0, 'cloud: %d points, %d sectors (%d empty), seam at '
            '%.1f deg, direction %+d, offsets %.4f..%.4f s | inputs=%d '
            'DEFORMED=%d undeformed=%d late=%d queue=%d',
            len(rec), self.sectors, empty,
            math.degrees(self.cut), int(self.dir),
            float(rec[self.t_field][0]), float(rec[self.t_field][-1]),
            self.n_in, self.n_out - self.n_no_pose, self.n_no_pose,
            self.n_late, len(self.pending))


if __name__ == '__main__':
    import rospy
    rospy.init_node('sweep_distortion')
    Deformer()
    rospy.spin()
