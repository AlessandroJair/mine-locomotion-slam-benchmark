#!/usr/bin/env python3
"""cmd_vel -> four wheel velocities (Husky, skid-steer)."""

import rospy
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64


class TwistToWheels(object):
    def __init__(self):
        rospy.init_node('twist_to_wheels', anonymous=False)

        self.track_width = rospy.get_param('~track_width', 0.5709)
        self.wheel_radius = rospy.get_param('~wheel_radius', 0.17775)
        self.min_angular = rospy.get_param('~min_angular', 0.0)

        self.pubs_left = [
            rospy.Publisher('wheel_vel_controller_fl/command',
                            Float64, queue_size=10),
            rospy.Publisher('wheel_vel_controller_rl/command',
                            Float64, queue_size=10),
        ]
        self.pubs_right = [
            rospy.Publisher('wheel_vel_controller_fr/command',
                            Float64, queue_size=10),
            rospy.Publisher('wheel_vel_controller_rr/command',
                            Float64, queue_size=10),
        ]

        self.sub = rospy.Subscriber('cmd_vel', Twist, self.cmd_vel_callback)

        rospy.loginfo('twist_to_wheels (Husky, skid-steer) started')
        rospy.loginfo('  track_width  = %.4f m', self.track_width)
        rospy.loginfo('  wheel_radius = %.5f m', self.wheel_radius)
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
        v_left = (v - w * half) / self.wheel_radius
        v_right = (v + w * half) / self.wheel_radius

        for pub in self.pubs_left:
            pub.publish(Float64(v_left))
        for pub in self.pubs_right:
            pub.publish(Float64(v_right))

    def run(self):
        rospy.spin()


if __name__ == '__main__':
    try:
        TwistToWheels().run()
    except rospy.ROSInterruptException:
        pass
