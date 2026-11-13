#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build /imu/data from /imu/data_raw, fusing the orientation with a complementary filter."""
import math

import rospy
import tf.transformations as tft
from geometry_msgs.msg import Quaternion
from sensor_msgs.msg import Imu


def median(v):
    """Median without numpy; robust to contact chatter."""
    s = sorted(v)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


class Ahrs(object):

    def __init__(self):
        rospy.init_node('imu_ahrs')

        w_sd = float(rospy.get_param('~angular_velocity_stddev', 0.009))
        a_sd = float(rospy.get_param('~linear_acceleration_stddev', 0.021))
        o_sd = float(rospy.get_param('~orientation_stddev', 0.02))
        self.w_var, self.a_var, self.o_var = w_sd ** 2, a_sd ** 2, o_sd ** 2

        self.tau = float(rospy.get_param('~tau', 1.0))
        self.g = float(rospy.get_param('~gravity', 9.81))
        self.tol_g = float(rospy.get_param('~accel_gate', 0.15))
        self.n_cal = int(rospy.get_param('~bias_samples', 200))
        self.cal_max_s = float(rospy.get_param('~bias_timeout_s', 30.0))
        self.cal_w_max = float(rospy.get_param('~bias_gyro_max', 0.05))
        self.cal_a_tol = float(rospy.get_param('~bias_accel_tol', 2.0))
        self.compensate = bool(rospy.get_param('~publish_bias_corrected', True))

        self.roll = self.pitch = self.yaw = 0.0
        self.t_prev = None
        self.bias = [0.0, 0.0, 0.0]
        self.cal = []
        self.calibrating = True
        self.t0 = None
        self.n_no_gravity = 0
        self.n_total = 0

        self.pub = rospy.Publisher('~output', Imu, queue_size=20)
        rospy.Subscriber('~input', Imu, self.cb, queue_size=20)
        rospy.loginfo('imu_ahrs: complementary filter tau=%.2f s, '
                      'gate |a|/g +-%.0f%%, bias from %d still samples',
                      self.tau, 100 * self.tol_g, self.n_cal)
        rospy.on_shutdown(self.summary)

    def summary(self):
        rospy.loginfo('imu_ahrs: %d samples, %d without usable gravity '
                      '(%.1f%%), bias=[%+.5f %+.5f %+.5f] rad/s',
                      self.n_total, self.n_no_gravity,
                      100.0 * self.n_no_gravity / max(1, self.n_total),
                      *self.bias)

    def calibrate(self, w, a, t):
        """Average the gyro while the robot stands still."""
        if self.t0 is None:
            self.t0 = t
        still = (max(abs(x) for x in w) < self.cal_w_max and
                  abs(math.sqrt(sum(x * x for x in a)) - self.g)
                  < self.cal_a_tol)
        if still:
            self.cal.append((w, a))
        if len(self.cal) >= self.n_cal:
            self.bias = [median([c[0][i] for c in self.cal]) for i in range(3)]
            am = [median([c[1][i] for c in self.cal]) for i in range(3)]
            self.roll, self.pitch = self.from_accelerometer(am)
            self.yaw = 0.0
            self.calibrating = False
            rospy.loginfo('imu_ahrs: gyro bias [%+.5f %+.5f %+.5f] '
                          'rad/s from %d samples; initial attitude '
                          'roll=%+.2f pitch=%+.2f deg',
                          self.bias[0], self.bias[1], self.bias[2], len(self.cal),
                          math.degrees(self.roll), math.degrees(self.pitch))
        elif t - self.t0 > self.cal_max_s:
            self.calibrating = False
            rospy.logwarn('imu_ahrs: only %d still samples in %.0f s; '
                          'continuing with zero bias, yaw will drift more',
                          len(self.cal), self.cal_max_s)
            if self.cal:
                am = [median([c[1][i] for c in self.cal]) for i in range(3)]
                self.roll, self.pitch = self.from_accelerometer(am)

    def from_accelerometer(self, a):
        """Roll and pitch from the gravity direction; a is the specific force."""
        ax, ay, az = a
        return (math.atan2(ay, az),
                math.atan2(-ax, math.sqrt(ay * ay + az * az)))

    def cb(self, msg):
        self.n_total += 1
        w = [msg.angular_velocity.x, msg.angular_velocity.y,
             msg.angular_velocity.z]
        a = [msg.linear_acceleration.x, msg.linear_acceleration.y,
             msg.linear_acceleration.z]
        t = msg.header.stamp.to_sec()
        if t <= 0.0:
            t = rospy.Time.now().to_sec()

        if self.calibrating:
            self.calibrate(w, a, t)
            self.t_prev = t
            self.publish_msg(msg, w, a)
            return

        wc = [w[i] - self.bias[i] for i in range(3)]
        dt = t - self.t_prev if self.t_prev is not None else 0.0
        self.t_prev = t

        if 0.0 < dt < 0.5:
            cr, sr = math.cos(self.roll), math.sin(self.roll)
            cp = math.cos(self.pitch)
            tp = math.tan(self.pitch)
            if abs(cp) < 1e-3:
                cp = 1e-3 if cp >= 0 else -1e-3
            dr = wc[0] + sr * tp * wc[1] + cr * tp * wc[2]
            dp = cr * wc[1] - sr * wc[2]
            dy = (sr * wc[1] + cr * wc[2]) / cp

            roll = self.roll + dr * dt
            pitch = self.pitch + dp * dt
            self.yaw += dy * dt

            norma = math.sqrt(sum(x * x for x in a))
            if abs(norma - self.g) <= self.tol_g * self.g:
                ra, pa = self.from_accelerometer(a)
                al = self.tau / (self.tau + dt)
                roll += (1.0 - al) * math.atan2(math.sin(ra - roll),
                                                math.cos(ra - roll))
                pitch += (1.0 - al) * math.atan2(math.sin(pa - pitch),
                                                 math.cos(pa - pitch))
            else:
                self.n_no_gravity += 1
            self.roll, self.pitch = roll, pitch

        self.publish_msg(msg, wc if self.compensate else w, a)

    def publish_msg(self, orig, w, a):
        m = Imu()
        m.header = orig.header
        m.orientation = Quaternion(*tft.quaternion_from_euler(
            self.roll, self.pitch, self.yaw))
        m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = w
        m.linear_acceleration.x = a[0]
        m.linear_acceleration.y = a[1]
        m.linear_acceleration.z = a[2]
        m.orientation_covariance = [self.o_var, 0, 0,
                                    0, self.o_var, 0,
                                    0, 0, self.o_var]
        m.angular_velocity_covariance = [self.w_var, 0, 0,
                                         0, self.w_var, 0,
                                         0, 0, self.w_var]
        m.linear_acceleration_covariance = [self.a_var, 0, 0,
                                            0, self.a_var, 0,
                                            0, 0, self.a_var]
        self.pub.publish(m)


if __name__ == '__main__':
    try:
        Ahrs()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
