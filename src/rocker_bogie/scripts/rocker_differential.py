#!/usr/bin/env python3
"""Rocker differential for the Rocker-Bogie suspension."""

import math

import rospy
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64


LEFT_JOINT = 'rocker_pivot_left'
RIGHT_JOINT = 'rocker_pivot_right'


class RockerDifferential(object):

    def __init__(self):
        rospy.init_node('rocker_differential', anonymous=False)

        self.enabled = rospy.get_param('~enabled', True)
        self.stiffness = rospy.get_param('~stiffness', 948.08)
        self.damping = rospy.get_param('~damping', 28.44)
        self.max_torque = rospy.get_param('~max_torque', 189.6)
        self.inertia = rospy.get_param('~inertia', 4.046)
        self.rate_hz = rospy.get_param('~rate', 200.0)

        joint_states_topic = rospy.get_param(
            '~joint_states_topic', 'joint_states')

        self.phi_l = None
        self.phi_r = None
        self.dphi_l = 0.0
        self.dphi_r = 0.0
        self.last_stamp = None

        self._err_sq_sum = 0.0
        self._err_abs_max = 0.0
        self._err_n = 0

        self.pub_left = rospy.Publisher(
            'rocker_diff_effort_left/command', Float64, queue_size=1)
        self.pub_right = rospy.Publisher(
            'rocker_diff_effort_right/command', Float64, queue_size=1)

        rospy.Subscriber(joint_states_topic, JointState, self.joint_state_cb)

        rospy.on_shutdown(self.report)

        if self.enabled:
            omega_n = math.sqrt(self.stiffness / self.inertia)
            zeta = self.damping / (2.0 * math.sqrt(self.stiffness * self.inertia))
            rospy.loginfo('Rocker differential ENABLED')
            rospy.loginfo('  stiffness   = %.1f N*m/rad', self.stiffness)
            rospy.loginfo('  damping     = %.1f N*m*s/rad', self.damping)
            rospy.loginfo('  max torque  = %.1f N*m', self.max_torque)
            rospy.loginfo('  -> omega_n ~ %.1f rad/s (%.1f Hz), zeta ~ %.2f',
                          omega_n, omega_n / (2.0 * math.pi), zeta)
        else:
            rospy.logwarn('Rocker differential DISABLED (~enabled=false): '
                          'rockers are independent. This is the ablation '
                          'configuration, not the nominal robot.')

    def joint_state_cb(self, msg):
        try:
            il = msg.name.index(LEFT_JOINT)
            ir = msg.name.index(RIGHT_JOINT)
        except ValueError:
            rospy.logwarn_throttle(
                10.0,
                'Suspension joint states do not contain %s / %s. Got: %s',
                LEFT_JOINT, RIGHT_JOINT, list(msg.name))
            return

        self.phi_l = msg.position[il]
        self.phi_r = msg.position[ir]

        if len(msg.velocity) > max(il, ir):
            self.dphi_l = msg.velocity[il]
            self.dphi_r = msg.velocity[ir]

    def step(self):
        if self.phi_l is None:
            return

        error = self.phi_l + self.phi_r
        error_dot = self.dphi_l + self.dphi_r

        tau = -self.stiffness * error - self.damping * error_dot
        tau = max(-self.max_torque, min(self.max_torque, tau))

        self.pub_left.publish(Float64(tau))
        self.pub_right.publish(Float64(tau))

        self._err_sq_sum += error * error
        self._err_abs_max = max(self._err_abs_max, abs(error))
        self._err_n += 1

    def run(self):
        rate = rospy.Rate(self.rate_hz)
        while not rospy.is_shutdown():
            if self.enabled:
                self.step()
            else:
                self.pub_left.publish(Float64(0.0))
                self.pub_right.publish(Float64(0.0))
            rate.sleep()

    def report(self):
        if not self.enabled or self._err_n == 0:
            return
        rms = math.sqrt(self._err_sq_sum / self._err_n)
        rospy.loginfo('Rocker differential constraint residual '
                      '(phi_l + phi_r, ideal 0):')
        rospy.loginfo('  RMS = %.5f rad (%.3f deg)', rms, math.degrees(rms))
        rospy.loginfo('  max = %.5f rad (%.3f deg)',
                      self._err_abs_max, math.degrees(self._err_abs_max))
        if rms > 0.02:
            rospy.logwarn('  residual is large: the differential is behaving '
                          'compliantly. Increase ~stiffness or report the '
                          'residual alongside the results.')


if __name__ == '__main__':
    try:
        RockerDifferential().run()
    except rospy.ROSInterruptException:
        pass
