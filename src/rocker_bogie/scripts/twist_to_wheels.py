#!/usr/bin/env python3
"""cmd_vel -> six wheel velocities (Rocker-Bogie, skid-steer)."""

import rospy
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64


class TwistToWheels(object):
    def __init__(self):
        rospy.init_node('twist_to_wheels', anonymous=False)
        self.track_width = rospy.get_param('~track_width', 0.5325)
        self.wheel_radius = rospy.get_param('~wheel_radius', 0.148)
        self.min_angular = rospy.get_param('~min_angular', 0.0)

        def pub(k):
            return rospy.Publisher('wheel_vel_controller_%s/command' % k,
                                   Float64, queue_size=1)
        self.pubs_left = [pub(k) for k in ('fl', 'ml', 'rl')]
        self.pubs_right = [pub(k) for k in ('fr', 'mr', 'rr')]
        rospy.Subscriber('cmd_vel', Twist, self.cmd_vel_callback)

        rospy.loginfo('twist_to_wheels (Rocker-Bogie, skid-steer, no steering)')
        rospy.loginfo('  track_width  = %.4f m', self.track_width)
        rospy.loginfo('  wheel_radius = %.4f m', self.wheel_radius)
        if self.min_angular > 0.0:
            rospy.logwarn('  min_angular = %.2f rad/s is ACTIVE: this platform '
                          'will turn harder than commanded, which breaks the '
                          'command-path parity declared in sim_config.yaml',
                          self.min_angular)

    def cmd_vel_callback(self, msg):
        v = msg.linear.x
        w = msg.angular.z
        if self.min_angular > 0.0 and 0.01 < abs(w) < self.min_angular:
            w = self.min_angular if w > 0 else -self.min_angular
        half = self.track_width / 2.0
        q_left = -(v - w * half) / self.wheel_radius
        q_right = -(v + w * half) / self.wheel_radius
        for p in self.pubs_left:
            p.publish(Float64(q_left))
        for p in self.pubs_right:
            p.publish(Float64(q_right))


if __name__ == '__main__':
    try:
        TwistToWheels()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
