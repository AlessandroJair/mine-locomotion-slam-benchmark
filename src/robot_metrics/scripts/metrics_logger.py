#!/usr/bin/env python3
"""Per-run logger for the three-platform mine-exploration comparison."""

import math
import os
import subprocess
import sys
import csv as csvmod
import threading
try:
    import queue as queuemod
except ImportError:
    import Queue as queuemod

import rospy
import tf2_ros
import yaml
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, JointState
from tf.transformations import euler_from_quaternion

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from metrics_io import (METRIC_COLUMNS, contact_columns, csv_header,  # noqa: E402
                        suspension_columns,
                        velocity_columns, effort_columns, write_tum, write_units_reference)

def _rotate_world_to_body(v_world, quat):
    """Rotate a vector from the world frame into the body frame."""
    x, y, z, w = quat
    vx, vy, vz = v_world
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return [vx - w * tx + (y * tz - z * ty),
            vy - w * ty + (z * tx - x * tz),
            vz - w * tz + (x * ty - y * tx)]


try:
    from gazebo_msgs.msg import ModelStates
    HAS_GAZEBO_MSGS = True
except ImportError:
    HAS_GAZEBO_MSGS = False

try:
    from gazebo_msgs.msg import ContactsState
    HAS_CONTACT_MSGS = True
except ImportError:
    HAS_CONTACT_MSGS = False

try:
    from rtabmap_msgs.msg import Info as RtabmapInfo
    from rtabmap_msgs.msg import OdomInfo
    HAS_RTABMAP_MSGS = True
except ImportError:
    try:
        from rtabmap_ros.msg import Info as RtabmapInfo
        from rtabmap_ros.msg import OdomInfo
        HAS_RTABMAP_MSGS = True
    except ImportError:
        HAS_RTABMAP_MSGS = False

LOST_COVARIANCE = 9999.0


class MetricsLogger(object):

    def __init__(self):
        rospy.init_node('metrics_logger', anonymous=False)

        self.robot_name = rospy.get_param('~robot_name', 'robot')
        self.run_id = int(rospy.get_param('~run_id', 1))
        self.model_name = rospy.get_param('~model_name', self.robot_name)
        cmd_vel_topic = rospy.get_param('~cmd_vel_topic', '/cmd_vel')
        odom_topic = rospy.get_param('~odom_topic', '/rtabmap/odom')
        self.tracking_loss_timeout = float(
                    rospy.get_param('~tracking_loss_timeout', 1.0))
        self.log_rate = float(rospy.get_param('~rate', 50.0))
        self.physics_rate = float(rospy.get_param('~physics_rate_hz', 2000.0))
        self.gt_rate_req = float(rospy.get_param('~gt_rate_hz', 800.0))
        if self.gt_rate_req > 0.0:
                self.gt_decim = max(1, int(math.floor(self.physics_rate
                                                    / self.gt_rate_req)))
                self.gt_rate = self.physics_rate / self.gt_decim
        else:
            self.gt_decim = 0
            self.gt_rate = 0.0
        wheel_links = rospy.get_param('~wheel_links', [])
        if isinstance(wheel_links, str):
            wheel_links = [w.strip() for w in wheel_links.split(',') if w.strip()]
        self.wheel_links = wheel_links
        susp = rospy.get_param('~suspension_joints', [])
        if isinstance(susp, str):
            susp = [j.strip() for j in susp.split(',') if j.strip()]
        self.suspension_joints = susp
        self.suspension_topic = rospy.get_param(
            '~suspension_topic', '/rocker_bogie/joint_states')
        vel = rospy.get_param('~velocity_joints', [])
        if isinstance(vel, str):
            vel = [j.strip() for j in vel.split(',') if j.strip()]
        self.velocity_joints = vel
        eff = rospy.get_param('~effort_joints', [])
        if isinstance(eff, str):
            eff = [j.strip() for j in eff.split(',') if j.strip()]
        self.effort_joints = eff
        base_output = rospy.get_param(
            '~output_dir', os.path.expanduser('~/metrics_output'))
        self.run_dir = os.path.join(
            base_output, self.robot_name, 'run{:02d}'.format(self.run_id))
        if not os.path.exists(self.run_dir):
            os.makedirs(self.run_dir)

        self.columns = (list(METRIC_COLUMNS)
                        + contact_columns(self.wheel_links)
                        + suspension_columns(self.suspension_joints)
                        + velocity_columns(self.velocity_joints)
                        + effort_columns(self.effort_joints))

        self.rows = []
        self.gt_poses = []
        self.est_poses = []
        self.events = []

        self._init_state()
        self._open_gt_highrate()
        self._init_subscribers(odom_topic, cmd_vel_topic)

        self.rate = rospy.Rate(self.log_rate)
        rospy.on_shutdown(self.save)

        rospy.loginfo('MetricsLogger: robot=%s run=%d', self.robot_name,
                      self.run_id)
        rospy.loginfo('  output    : %s', self.run_dir)
        rospy.loginfo('  odom      : %s', odom_topic)
        rospy.loginfo('  cmd_vel   : %s', cmd_vel_topic)
        rospy.loginfo('  gt model  : %s (via /ground_truth/odom, p3d stamps)',
                      self.model_name)
        if self.wheel_links:
            rospy.loginfo('  contacts  : %d wheels', len(self.wheel_links))
        if self.suspension_joints:
            rospy.loginfo('  suspension: %d joints on %s',
                          len(self.suspension_joints), self.suspension_topic)
        if self.velocity_joints:
            rospy.loginfo('  velocities: %d driven joints',
                          len(self.velocity_joints))
        if self.effort_joints:
            rospy.loginfo('  efforts   : %d driven joints',
                          len(self.effort_joints))
        rospy.loginfo('  metrics   : %.1f Hz', self.log_rate)
    def _open_gt_highrate(self):
        """Stream data of ground truth at a high rate to a separate file."""
        self._gt_hr_file = None
        self._gt_hr_writer = None
        self._gt_hr_count = 0
        self._gt_hr_msgs = 0
        self._gt_hr_first_t = None
        self._gt_hr_last_t = None
        self._gt_hr_dropped_q = 0
        self._gt_hr_thread = None
        if not self.gt_decim:
            return
        path = os.path.join(self.run_dir, 'gt_highrate.csv')
        self._gt_hr_file = open(path, 'w')
        self._gt_hr_writer = csvmod.writer(self._gt_hr_file)

        self._gt_hr_q = queuemod.Queue(maxsize=200000)
        self._gt_hr_stop = threading.Event()
        self._gt_hr_thread = threading.Thread(target=self._gt_hr_drain)
        self._gt_hr_thread.daemon = True
        self._gt_hr_thread.start()
        self._gt_hr_writer.writerow([
            'timestamp[s]',
            'gt_x[m]', 'gt_y[m]', 'gt_z[m]',
            'gt_qx[-]', 'gt_qy[-]', 'gt_qz[-]', 'gt_qw[-]',
            'gt_roll[rad]', 'gt_pitch[rad]', 'gt_yaw[rad]',
            'gt_vx[m/s]', 'gt_vy[m/s]', 'gt_vz[m/s]',
            'gt_wx[rad/s]', 'gt_wy[rad/s]', 'gt_wz[rad/s]',
            'gt_ax[m/s^2]', 'gt_ay[m/s^2]', 'gt_az[m/s^2]',
        ])

    def _gt_hr_drain(self):
        """Drain the queue of high-rate ground truth messages and write them to the CSV file."""
        while True:
            try:
                row = self._gt_hr_q.get(timeout=0.2)
            except queuemod.Empty:
                if self._gt_hr_stop.is_set():
                    return
                continue
            if row is None:
                return
            try:
                self._gt_hr_writer.writerow(row)
            except (ValueError, IOError):
                return

    def _init_state(self):
        """Initialize the state variables."""
        self.pitch = self.roll = self.yaw = 0.0
        self.accel = [0.0, 0.0, 0.0]
        self.ang_vel = [0.0, 0.0, 0.0]
        self.ang_acc_x = self.ang_acc_y = self.ang_acc_z = 0.0
        self._prev_wx = self._prev_wy = self._prev_wz = None
        self._prev_imu_t = None

        self.odom = [0.0] * 3
        self.odom_rpy = [0.0] * 3
        self.odom_vx = self.odom_vyaw = 0.0
        self.odom_stamp = float('nan')

        self.cmd_vx = self.cmd_vyaw = 0.0

        self.gt = [0.0] * 3
        self.gt_rpy = [0.0] * 3
        self.gt_v = [0.0, 0.0]
        self.gt_quat = [0.0, 0.0, 0.0, 1.0]
        self.gt_distance = 0.0

        self.gt_a = [0.0, 0.0, 0.0]
        self._prev_gt_v3 = None
        self._prev_gt_v_t = None
        self._prev_gt_xy = None
        self.gt_ready = False
        self.gt_stamp = float('nan')

        self.loop_closures = 0
        self.proximity = 0
        self.loop_true_radius = float(rospy.get_param('~loop_true_radius', 3.0))
        self.proximity_true_radius = float(rospy.get_param('~proximity_true_radius', 20.0))
        self._node_gt = {}
        self.inliers = self.matches = 0
        self.icp_ratio = 0.0
        self.icp_corr = 0
        self.proc_time = 0.0

        self.tracking_lost = 0
        self.tracking_loss_count = 0
        self.relocalization_count = 0
        self._last_odom_time = None


        self.contact = {l: 0 for l in self.wheel_links}
        self.normal_force = {l: 0.0 for l in self.wheel_links}
        self.suspension = {j: float('nan') for j in self.suspension_joints}
        self.velocity = {j: float('nan') for j in self.velocity_joints}
        self.effort = {j: float('nan') for j in self.effort_joints}
        self._susp_seen = 0

        self.tf_dx = self.tf_dy = self.tf_dyaw = 0.0
        self._prev_tf = None

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

    def _init_subscribers(self, odom_topic, cmd_vel_topic):
        rospy.Subscriber('/imu/data', Imu, self.imu_cb)
        rospy.Subscriber(odom_topic, Odometry, self.odom_cb)
        rospy.Subscriber(cmd_vel_topic, Twist, self.cmd_cb)

        rospy.Subscriber('/ground_truth/odom', Odometry,
                         self.model_states_cb, queue_size=2000,
                         tcp_nodelay=True)

        if HAS_CONTACT_MSGS:
            for link in self.wheel_links:
                rospy.Subscriber('/wheel_contacts/{}'.format(link),
                                ContactsState, self.contact_cb,
                                callback_args=link, queue_size=1)
        elif self.wheel_links:
            rospy.logwarn('gazebo_msgs.ContactsState unavailable: wheel '
                          'contact columns will stay at zero.')

        if self.suspension_joints or self.velocity_joints or self.effort_joints:
            rospy.Subscriber(self.suspension_topic, JointState,
                             self.suspension_cb, queue_size=1)

        if HAS_RTABMAP_MSGS and 'rtabmap' in odom_topic:
            rospy.Subscriber('/rtabmap/info', RtabmapInfo, self.info_cb)
            rospy.Subscriber('/rtabmap/odom_info', OdomInfo, self.odom_info_cb)

    def imu_cb(self, msg):
        q = msg.orientation
        self.roll, self.pitch, self.yaw = euler_from_quaternion(
            [q.x, q.y, q.z, q.w])
        self.accel = [msg.linear_acceleration.x,
                      msg.linear_acceleration.y,
                      msg.linear_acceleration.z]
        wx, wy, wz = (msg.angular_velocity.x, msg.angular_velocity.y,
                      msg.angular_velocity.z)
        t = msg.header.stamp.to_sec()
        if self._prev_imu_t is not None:
            dt = t - self._prev_imu_t
            if dt > 0:
                self.ang_acc_x = (wx - self._prev_wx) / dt
                self.ang_acc_y = (wy - self._prev_wy) / dt
                self.ang_acc_z = (wz - self._prev_wz) / dt
        self._prev_wx, self._prev_wy, self._prev_wz = wx, wy, wz
        self._prev_imu_t = t
        self.ang_vel = [wx, wy, wz]

    def odom_cb(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.odom = [p.x, p.y, p.z]
        self.odom_rpy = list(euler_from_quaternion([q.x, q.y, q.z, q.w]))
        self.odom_vx = msg.twist.twist.linear.x
        self.odom_vyaw = msg.twist.twist.angular.z
        self._last_odom_time = rospy.get_time()
        self.odom_stamp = msg.header.stamp.to_sec()

        lost = msg.pose.covariance[0] >= LOST_COVARIANCE
        self._set_tracking(lost, 'covariance')

        self.est_poses.append((self.odom_stamp, p.x, p.y, p.z,
                               q.x, q.y, q.z, q.w))

    def cmd_cb(self, msg):
        self.cmd_vx = msg.linear.x
        self.cmd_vyaw = msg.angular.z

    def model_states_cb(self, msg):
        pose = msg.pose.pose
        tw = msg.twist.twist
        self.gt_stamp = msg.header.stamp.to_sec()
        q = pose.orientation
        self.gt = [pose.position.x, pose.position.y, pose.position.z]
        self.gt_quat = [q.x, q.y, q.z, q.w]
        self.gt_rpy = list(euler_from_quaternion([q.x, q.y, q.z, q.w]))
        self.gt_v = [tw.linear.x, tw.linear.y]

        if self._prev_gt_xy is not None:
            self.gt_distance += math.hypot(self.gt[0] - self._prev_gt_xy[0],
                                           self.gt[1] - self._prev_gt_xy[1])
        self._prev_gt_xy = (self.gt[0], self.gt[1])
        self.gt_ready = True

        self._gt_hr_msgs += 1
        step = self.gt_decim or 1
        if self._gt_hr_msgs % step:
            return
        now = self.gt_stamp

        v3 = (tw.linear.x, tw.linear.y, tw.linear.z)
        dt = (now - self._prev_gt_v_t) if self._prev_gt_v3 is not None else 0.0
        if 0.0 < dt < 0.05:
            aw = [(v3[i] - self._prev_gt_v3[i]) / dt for i in range(3)]
            self.gt_a = _rotate_world_to_body(aw, self.gt_quat)
        else:
            self.gt_a = [float('nan')] * 3
        self._prev_gt_v3 = v3
        self._prev_gt_v_t = now

        if self._gt_hr_writer is None:
            return
        if self._gt_hr_first_t is None:
            self._gt_hr_first_t = now
        self._gt_hr_last_t = now
        self._gt_hr_count += 1
        try:
            self._gt_hr_q.put_nowait(['%.6f' % v for v in (
                now,
                pose.position.x, pose.position.y, pose.position.z,
                q.x, q.y, q.z, q.w,
                self.gt_rpy[0], self.gt_rpy[1], self.gt_rpy[2],
                tw.linear.x, tw.linear.y, tw.linear.z,
                tw.angular.x, tw.angular.y, tw.angular.z,
                self.gt_a[0], self.gt_a[1], self.gt_a[2],
            )])
        except queuemod.Full:
            self._gt_hr_dropped_q += 1

    def contact_cb(self, msg, link):
        if not msg.states:
            self.contact[link] = 0
            self.normal_force[link] = 0.0
            return
        self.contact[link] = 1

        n = len(msg.states)
        total = 0.0
        for st in msg.states:
            f = st.total_wrench.force
            total += math.sqrt(f.x * f.x + f.y * f.y + f.z * f.z)
        self.normal_force[link] = total / n if n else 0.0

    def suspension_cb(self, msg):
        self._susp_seen += 1
        for name, pos in zip(msg.name, msg.position):
            if name in self.suspension:
                self.suspension[name] = pos
        for name, w in zip(msg.name, msg.velocity):
            if name in self.velocity:
                self.velocity[name] = w
        for name, e in zip(msg.name, msg.effort):
            if name in self.effort:
                self.effort[name] = e

    def info_cb(self, msg):
        if getattr(msg, 'refId', 0) > 0 and self.gt_ready:
            self._node_gt[msg.refId] = (self.gt[0], self.gt[1])

        lc_id = getattr(msg, 'loopClosureId', 0)
        if lc_id > 0:
            self.loop_closures += 1
            self._classify_closure('loop_closure', lc_id)

        prox_id = getattr(msg, 'proximityDetectionId', 0)
        if prox_id > 0:
            self.proximity += 1
            self._classify_closure('proximity_detection', prox_id)

    def _classify_closure(self, kind, node_id):
        radius = (self.proximity_true_radius
                  if kind == 'proximity_detection' else self.loop_true_radius)
        ref = self._node_gt.get(node_id)
        if ref is None or not self.gt_ready:
            verdict, dist = 'unknown', float('nan')
        else:
            dist = math.hypot(self.gt[0] - ref[0], self.gt[1] - ref[1])
            verdict = 'true' if dist <= radius else 'false'
        self.log_event(kind, 'id={} verdict={} gt_gap={:.3f}m'.format(node_id, verdict, dist))

    def odom_info_cb(self, msg):
        self.inliers = msg.inliers
        self.matches = msg.matches
        self.icp_ratio = getattr(msg, 'icpInliersRatio', 0.0)
        self.icp_corr = getattr(msg, 'icpCorrespondences', 0)
        self.proc_time = getattr(msg, 'timeEstimation', 0.0)
        if hasattr(msg, 'lost'):
            self._set_tracking(bool(msg.lost), 'odom_info')

    def _set_tracking(self, lost, source):
        if lost and not self.tracking_lost:
            self.tracking_lost = 1
            self.tracking_loss_count += 1
            self.log_event('tracking_loss', 'source={}'.format(source))
        elif not lost and self.tracking_lost:
            self.tracking_lost = 0
            self.relocalization_count += 1
            self.log_event('relocalization', 'source={}'.format(source))

    def log_event(self, kind, detail):
        self.events.append((rospy.get_time(), kind, detail,
                            self.gt[0], self.gt[1], self.gt_distance))
        rospy.loginfo('[event] %-15s %s  at gt=(%.2f, %.2f) s=%.1fm',
                      kind, detail, self.gt[0], self.gt[1], self.gt_distance)

    def _check_odom_timeout(self):
        if self._last_odom_time is None:
            return
        if rospy.get_time() - self._last_odom_time > self.tracking_loss_timeout:
            self._set_tracking(True, 'timeout')

    def _update_tf_correction(self):
        try:
            tr = self.tf_buffer.lookup_transform('map', 'odom', rospy.Time(0),
                                                 rospy.Duration(0.05))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException):
            return
        t = tr.transform.translation
        q = tr.transform.rotation
        _, _, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
        if self._prev_tf is not None:
            self.tf_dx = t.x - self._prev_tf[0]
            self.tf_dy = t.y - self._prev_tf[1]
            self.tf_dyaw = yaw - self._prev_tf[2]
        self._prev_tf = (t.x, t.y, yaw)

    def run(self):
        while not rospy.is_shutdown():
            self._update_tf_correction()
            self._check_odom_timeout()

            t = rospy.get_time()
            row = [
                t,
                self.pitch, self.roll, self.yaw,
                self.accel[0], self.accel[1], self.accel[2],
                self.ang_vel[0], self.ang_vel[1], self.ang_vel[2],
                self.ang_acc_x, self.ang_acc_y, self.ang_acc_z,
                self.odom_stamp,
                self.odom[0], self.odom[1], self.odom[2],
                self.odom_rpy[0], self.odom_rpy[1], self.odom_rpy[2],
                self.odom_vx, self.odom_vyaw,
                self.cmd_vx, self.cmd_vyaw,
                self.gt[0], self.gt[1], self.gt[2],
                self.gt_rpy[0], self.gt_rpy[1], self.gt_rpy[2],
                self.gt_v[0], self.gt_v[1],
                self.gt_a[0], self.gt_a[1], self.gt_a[2],
                self.gt_distance,
                self.loop_closures, self.proximity,
                self.inliers, self.matches,
                self.icp_ratio, self.icp_corr, self.proc_time,
                self.tracking_lost, self.tracking_loss_count,
                self.relocalization_count,
                math.hypot(self.tf_dx, self.tf_dy), self.tf_dyaw,
            ]
            for link in self.wheel_links:
                row.append(self.contact[link])
                row.append(self.normal_force[link])
            for j in self.suspension_joints:
                row.append(self.suspension[j])
            for j in self.velocity_joints:
                row.append(self.velocity[j])
            for j in self.effort_joints:
                row.append(self.effort[j])

            self.rows.append(row)

            if self.gt_ready:
                self.gt_poses.append((self.gt_stamp,) + tuple(self.gt) + tuple(self.gt_quat))

            self.rate.sleep()

    def save(self):
        if self._gt_hr_file is not None:

            if getattr(self, '_gt_hr_thread', None) is not None:
                self._gt_hr_stop.set()
                try:
                    self._gt_hr_q.put_nowait(None)
                except queuemod.Full:
                    pass
                self._gt_hr_thread.join(timeout=30.0)
                if self._gt_hr_thread.is_alive():
                    rospy.logwarn('gt_highrate: the writer thread did not finish in '
                                  '30 s; %d rows left unwritten',
                                  self._gt_hr_q.qsize())
                self._gt_hr_thread = None
            if self._gt_hr_dropped_q:
                rospy.logwarn('gt_highrate: %d rows dropped on a full queue '
                              '(the disk did not keep up)',
                              self._gt_hr_dropped_q)
            self._gt_hr_file.close()
            self._gt_hr_file = None

        if not self.rows:
            rospy.logwarn('No data collected; nothing written.')
            return

        path = os.path.join(self.run_dir, 'metrics.csv')
        with open(path, 'w') as f:
            w = csvmod.writer(f)
            w.writerow(csv_header(self.columns))
            w.writerows(self.rows)

        write_units_reference(self.columns,
                              os.path.join(self.run_dir, 'columns.csv'))
        write_tum(os.path.join(self.run_dir, 'gt_traj.tum'), self.gt_poses)
        write_tum(os.path.join(self.run_dir, 'est_traj.tum'), self.est_poses)

        with open(os.path.join(self.run_dir, 'events.csv'), 'w') as f:
            w = csvmod.writer(f)
            w.writerow(['timestamp[s]', 'event[-]', 'detail[-]',
                        'gt_x[m]', 'gt_y[m]', 'gt_distance[m]'])
            w.writerows(self.events)

        self._write_meta()

        rospy.loginfo('Run %s/%02d saved to %s',
                      self.robot_name, self.run_id, self.run_dir)
        rospy.loginfo('  %d samples, %d GT poses, %d events',
                      len(self.rows), len(self.gt_poses), len(self.events))
        if self.gt_decim:
            rospy.loginfo('  %d high-rate GT samples from %d messages '
                          '(%.1f Hz over %.1f s)', self._gt_hr_count,
                          self._gt_hr_msgs, self.gt_rate,
                          self._gt_hr_span())
        rospy.loginfo('  distance travelled (GT): %.2f m', self.gt_distance)
        rospy.loginfo('  tracking losses: %d, relocalizations: %d',
                      self.tracking_loss_count, self.relocalization_count)
        rospy.loginfo('  loop closures: %d (visual), %d (proximity)',
                      self.loop_closures, self.proximity)

    def _write_meta(self):
        duration = (self.rows[-1][0] - self.rows[0][0]) if self.rows else 0.0
        meta = {
            'robot': self.robot_name,
            'run_id': self.run_id,
            'gazebo_model': self.model_name,
            'samples': len(self.rows),
            'duration_s': round(duration, 3),
            'gt_distance_m': round(self.gt_distance, 3),
            'log_rate_hz': self.log_rate,
            'ground_truth': {
                'topic': '/gazebo/model_states',
                'type': 'nav_msgs/Odometry (gazebo_ros_p3d, updateRate 0)',
                'filtering': 'none',
                'added_noise': 'none',
                'frame': 'gazebo world frame, model canonical link',
                'timestamping': 'header.stamp = sim time of the physics step '
                                '(acquisition); odometry: header.stamp of '
                                'its input cloud',
            },

            'gt_highrate': self._gt_highrate_meta(),
            'slam': {
                'loop_closures': self.loop_closures,
                'proximity_detections': self.proximity,
                'tracking_losses': self.tracking_loss_count,
                'relocalizations': self.relocalization_count,
            },
            'wheel_links': self.wheel_links,
            'suspension_joints': self.suspension_joints,
            'suspension_topic': (self.suspension_topic
                                 if self.suspension_joints else None),
            'suspension_messages': self._susp_seen,
            'velocity_joints': self.velocity_joints,
            'effort_joints': self.effort_joints,
            'ros_time_is_sim_time': rospy.get_param('/use_sim_time', False),
            'git_commit': self._git_commit(),
        }
        with open(os.path.join(self.run_dir, 'run_meta.yaml'), 'w') as f:
            yaml.safe_dump(meta, f, default_flow_style=False, sort_keys=False)

    def _gt_hr_span(self):
        if self._gt_hr_first_t is None or self._gt_hr_last_t is None:
            return 0.0
        return self._gt_hr_last_t - self._gt_hr_first_t

    def _gt_highrate_meta(self):
        if not self.gt_decim:
            return {'enabled': False}
        span = self._gt_hr_span()
        return {
            'enabled': True,
            'file': 'gt_highrate.csv',
            'requested_hz': self.gt_rate_req,
            'nominal_hz': round(self.gt_rate, 4),
            'measured_hz': round((self._gt_hr_count - 1) / span, 4)
                           if span > 0 and self._gt_hr_count > 1 else 0.0,
            'physics_hz': self.physics_rate,
            'decimation': self.gt_decim,
            'samples': self._gt_hr_count,
            'messages_seen': self._gt_hr_msgs,
            'messages_expected': int(round(span * self.physics_rate))
                                 if span > 0 else 0,
            'rows_dropped_queue_full': self._gt_hr_dropped_q,
            'span_s': round(span, 4),
            'note': 'decimated by RECEIVED message count, so an interval is '
                    '`decimation` physics steps only while nothing is lost. '
                    'Compare messages_seen against messages_expected: a '
                    'shortfall means ModelStates was dropped before the '
                    'callback, and measured_hz falls below nominal_hz.',
        }

    @staticmethod
    def _git_commit():
        try:
            here = os.path.dirname(os.path.abspath(__file__))
            out = subprocess.check_output(
                ['git', '-C', here, 'rev-parse', '--short', 'HEAD'],
                stderr=subprocess.DEVNULL)
            return out.decode().strip()
        except Exception:
            return 'unknown'


if __name__ == '__main__':
    try:
        MetricsLogger().run()
    except rospy.ROSInterruptException:
        pass
