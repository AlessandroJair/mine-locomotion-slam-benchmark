#!/usr/bin/env python3
"""DEPRECATED since 2026-09-09: replaced by imu_ahrs.py."""
import rospy
from sensor_msgs.msg import Imu


class ImuCovariance(object):
    def __init__(self):
        w_sd = float(rospy.get_param('~angular_velocity_stddev', 0.009))
        a_sd = float(rospy.get_param('~linear_acceleration_stddev', 0.021))
        o_sd = float(rospy.get_param('~orientation_stddev', 0.01))

        self.w_var = w_sd * w_sd
        self.a_var = a_sd * a_sd
        self.o_var = o_sd * o_sd

        self.pub = rospy.Publisher('~output', Imu, queue_size=10)
        rospy.Subscriber('~input', Imu, self.cb, queue_size=10)

        rospy.loginfo('imu_covariance: filling the diagonals')
        rospy.loginfo('  angular velocity    stddev %.4f -> var %.3e', w_sd, self.w_var)
        rospy.loginfo('  linear acceleration stddev %.4f -> var %.3e', a_sd, self.a_var)
        rospy.loginfo('  orientation         stddev %.4f -> var %.3e  (modelling value)',
                      o_sd, self.o_var)

    def cb(self, msg):
        msg.orientation_covariance = [self.o_var, 0.0, 0.0,
                                      0.0, self.o_var, 0.0,
                                      0.0, 0.0, self.o_var]
        msg.angular_velocity_covariance = [self.w_var, 0.0, 0.0,
                                           0.0, self.w_var, 0.0,
                                           0.0, 0.0, self.w_var]
        msg.linear_acceleration_covariance = [self.a_var, 0.0, 0.0,
                                              0.0, self.a_var, 0.0,
                                              0.0, 0.0, self.a_var]
        self.pub.publish(msg)


if __name__ == '__main__':
    rospy.init_node('imu_covariance')
    ImuCovariance()
    rospy.spin()
