#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Wheel odometry for the three platforms, with a single model."""
import math
import threading

import numpy as np
import rospy
import tf.transformations as tft
from geometry_msgs.msg import Quaternion, TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, JointState
from tf2_ros import TransformBroadcaster


class WheelOdometry(object):

    def __init__(self):
        rospy.init_node('wheel_odometry', anonymous=False)

        self.radio = float(rospy.get_param('~wheel_radius'))
        self.sign = float(rospy.get_param('~joint_sign', 1.0))
        self.base = rospy.get_param('~base_frame')
        self.marco = rospy.get_param('~odom_frame', 'wheel_odom')
        self.pub_tf = bool(rospy.get_param('~publish_tf', True))
        self.yaw_source = rospy.get_param('~yaw_source', 'gyro')
        if self.yaw_source not in ('gyro', 'wheels'):
            rospy.logfatal('~yaw_source must be gyro or wheels, not "%s"',
                           self.yaw_source)
            raise rospy.ROSInitException('invalid yaw_source')
        self.dt_max = float(rospy.get_param('~max_dt', 0.5))

        wheels = rospy.get_param('~wheels')
        if not wheels:
            rospy.logfatal('~wheels empty: no geometry, no odometry')
            raise rospy.ROSInitException('~wheels empty')
        self.wheels = [{'joint': w['joint'],
                        'x': float(w.get('x', 0.0)),
                        'y': float(w['y']),
                        'steer': w.get('steer')} for w in wheels]

        self.x = self.y = self.z = self.yaw = 0.0
        self.roll = self.pitch = 0.0
        self.vx = 0.0
        self.w_wheels = 0.0
        self.t_prev = None
        self.lock = threading.Lock()
        self.n_pub = 0
        self.n_joint = 0
        self.n_incomplete = 0

        self.pub = rospy.Publisher('~odom', Odometry, queue_size=100)
        self.bc = TransformBroadcaster()
        rospy.Subscriber(rospy.get_param('~joint_states_topic',
                                         'joint_states'),
                         JointState, self.cb_joints, queue_size=50)
        rospy.Subscriber(rospy.get_param('~imu_topic', '/imu/data'),
                         Imu, self.cb_imu, queue_size=100)

        rospy.loginfo('wheel_odometry: %d wheels (%d steered), r=%.5f m, '
                      'sign=%+.0f, yaw from %s, %s -> %s',
                      len(self.wheels),
                      sum(1 for w in self.wheels if w['steer']),
                      self.radio, self.sign, self.yaw_source,
                      self.marco, self.base)
        rospy.on_shutdown(self.summary)

    def summary(self):
        rospy.loginfo('wheel_odometry: %d published, %d joint_states, '
                      '%d dropped for missing joints',
                      self.n_pub, self.n_joint, self.n_incomplete)

    def cb_joints(self, msg):
        pos, vel = {}, {}
        for i, n in enumerate(msg.name):
            if i < len(msg.position):
                pos[n] = msg.position[i]
            if i < len(msg.velocity):
                vel[n] = msg.velocity[i]

        A, b = [], []
        for w in self.wheels:
            if w['joint'] not in vel:
                continue
            d = 0.0
            if w['steer'] is not None:
                if w['steer'] not in pos:
                    continue
                d = pos[w['steer']]
            s = self.sign * vel[w['joint']] * self.radio
            c, sn = math.cos(d), math.sin(d)
            A.append([c, w['x'] * sn - w['y'] * c])
            b.append(s)

        if len(A) < 2:
            self.n_incomplete += 1
            rospy.logwarn_throttle(
                10.0, 'only %d usable wheels in joint_states; '
                '2 are needed to solve (vx, w)', len(A))
            return

        sol, *_ = np.linalg.lstsq(np.asarray(A), np.asarray(b), rcond=None)
        with self.lock:
            self.vx = float(sol[0])
            self.w_wheels = float(sol[1])
        self.n_joint += 1

    def cb_imu(self, msg):
        q = msg.orientation
        roll, pitch, _ = tft.euler_from_quaternion([q.x, q.y, q.z, q.w])
        wz = msg.angular_velocity.z
        t = msg.header.stamp.to_sec()
        if t <= 0.0:
            t = rospy.Time.now().to_sec()

        with self.lock:
            self.roll, self.pitch = roll, pitch
            vx = self.vx
            w = wz if self.yaw_source == 'gyro' else self.w_wheels
            if self.t_prev is not None:
                dt = t - self.t_prev
                if 0.0 < dt < self.dt_max:
                    dyaw = w * dt
                    med = self.yaw + 0.5 * dyaw
                    advance = vx * dt
                    horiz = advance * math.cos(pitch)
                    self.x += horiz * math.cos(med)
                    self.y += horiz * math.sin(med)
                    self.z += -advance * math.sin(pitch)
                    self.yaw += dyaw
            self.t_prev = t
            X, Y, Z, YAW = self.x, self.y, self.z, self.yaw

        self.publish_msg(t, X, Y, Z, roll, pitch, YAW, vx, w)

    def publish_msg(self, t, X, Y, Z, roll, pitch, yaw, vx, w):
        q = tft.quaternion_from_euler(roll, pitch, yaw)
        stamp = rospy.Time.from_sec(t)

        if self.pub_tf:
            tr = TransformStamped()
            tr.header.stamp = stamp
            tr.header.frame_id = self.marco
            tr.child_frame_id = self.base
            tr.transform.translation.x = X
            tr.transform.translation.y = Y
            tr.transform.translation.z = Z
            tr.transform.rotation = Quaternion(*q)
            self.bc.sendTransform(tr)

        o = Odometry()
        o.header.stamp = stamp
        o.header.frame_id = self.marco
        o.child_frame_id = self.base
        o.pose.pose.position.x = X
        o.pose.pose.position.y = Y
        o.pose.pose.position.z = Z
        o.pose.pose.orientation = Quaternion(*q)
        o.twist.twist.linear.x = vx
        o.twist.twist.angular.z = w
        self.pub.publish(o)
        self.n_pub += 1


if __name__ == '__main__':
    try:
        WheelOdometry()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
