#!/usr/bin/env python3
"""cmd_vel -> six wheel velocities, plus four steering angles when ~steering is true."""

import math

import rospy
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64

WHEELS = ('fl', 'fr', 'ml', 'mr', 'rl', 'rr')
STEERED = ('fl', 'fr', 'rl', 'rr')


class TwistToWheels(object):
    def __init__(self):
        rospy.init_node('twist_to_wheels', anonymous=False)
        self.steering = rospy.get_param('~steering', False)
        self.track_width = rospy.get_param('~track_width', 0.5325)
        self.wheel_radius = rospy.get_param('~wheel_radius', 0.148)
        self.min_angular = rospy.get_param('~min_angular', 0.0)
        self.half_wb = rospy.get_param('~wheelbase', 0.7354) / 2.0
        half_ft = rospy.get_param('~front_track', 0.2370) / 2.0
        self.half_rt = rospy.get_param('~rear_track', 0.3664) / 2.0
        self.max_steer = rospy.get_param('~max_steer_angle', 1.1)
        self.max_radius = rospy.get_param('~max_radius', 200.0)
        self.geom = {'fl': (self.half_wb, half_ft), 'fr': (self.half_wb, -half_ft),
                     'ml': (0.0, self.half_rt), 'mr': (0.0, -self.half_rt),
                     'rl': (-self.half_wb, self.half_rt), 'rr': (-self.half_wb, -self.half_rt)}

        self.pub_side = {k: rospy.Publisher('side_controller_%s/command' % k,
                                            Float64, queue_size=1)
                         for k in ('left', 'right')}
        self.pub_s = {k: rospy.Publisher('steer_controller_%s/command' % k,
                                         Float64, queue_size=1)
                      for k in STEERED} if self.steering else {}
        rospy.Subscriber('cmd_vel', Twist, self.cmd_vel_callback)

        if self.steering:
            rospy.loginfo('twist_to_wheels (Rocker-Bogie, 4-wheel counter-steer)')
            rospy.loginfo('  wheelbase %.4f  front track %.4f  rear track %.4f  '
                          'max steer %.3f rad', 2 * self.half_wb, 2 * half_ft,
                          2 * self.half_rt, self.max_steer)
        else:
            rospy.loginfo('twist_to_wheels (Rocker-Bogie, skid-steer, no steering)')
            rospy.loginfo('  track_width  = %.4f m', self.track_width)
        rospy.loginfo('  wheel_radius = %.4f m', self.wheel_radius)
        if self.min_angular > 0.0:
            rospy.logwarn('  min_angular = %.2f rad/s is ACTIVE: this platform '
                          'will turn harder than commanded, which breaks the '
                          'command-path parity declared in sim_config.yaml',
                          self.min_angular)

    def joint(self, ground_speed):
        return -ground_speed / self.wheel_radius

    def publish(self, vel, steer):
        for side, tag in (('left', 'l'), ('right', 'r')):
            q = [v for k, v in vel.items() if k[1] == tag]
            self.pub_side[side].publish(Float64(sum(q) / len(q)))
        for k, s in steer.items():
            self.pub_s[k].publish(Float64(s))

    def clamp(self, a):
        return max(-self.max_steer, min(self.max_steer, a))

    @staticmethod
    def fold(dx, dy):
        a = math.atan2(dy, dx)
        if a > math.pi / 2.0:
            a -= math.pi
        elif a <= -math.pi / 2.0:
            a += math.pi
        return a

    def cmd_vel_callback(self, msg):
        v = msg.linear.x
        w = msg.angular.z
        if self.min_angular > 0.0 and 0.01 < abs(w) < self.min_angular:
            w = math.copysign(self.min_angular, w)
        if not self.steering:
            half = self.track_width / 2.0
            ql = self.joint(v - w * half)
            qr = self.joint(v + w * half)
            self.publish({k: (ql if k[1] == 'l' else qr) for k in WHEELS}, {})
            return
        moving, turning = abs(v) > 0.01, abs(w) > 0.01
        if not turning or (moving and abs(v / w) > self.max_radius):
            self.publish(dict.fromkeys(WHEELS, self.joint(v)), dict.fromkeys(STEERED, 0.0))
        elif not moving:
            self.spin(w)
        else:
            r_min = self.half_rt + self.half_wb / math.tan(self.max_steer)
            R = v / w
            if abs(R) < r_min:
                R = math.copysign(r_min, R)
            self.ackermann(v, R)

    def ackermann(self, v, R):
        vel, steer = {}, {}
        for k, (x, y) in self.geom.items():
            d = R - y
            r = math.hypot(x, d) if k in STEERED else abs(d)
            vel[k] = self.joint(v * r / abs(R))
            if k in STEERED:
                steer[k] = self.clamp(self.fold(d, x))
        self.publish(vel, steer)

    def spin(self, w):
        vel, steer = {}, {}
        for k, (x, y) in self.geom.items():
            vx, vy = -w * y, w * x
            d = self.clamp(self.fold(vx, vy)) if k in STEERED else 0.0
            if k in STEERED:
                steer[k] = d
            vel[k] = self.joint(vx * math.cos(d) + vy * math.sin(d))
        self.publish(vel, steer)


if __name__ == '__main__':
    try:
        TwistToWheels()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
