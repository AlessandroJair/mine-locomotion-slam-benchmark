#!/usr/bin/env python3
"""Cancel the current move_base goal when the vehicle rears against something."""

import math

import rospy
from actionlib_msgs.msg import GoalID
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu


def rpy(q):
    sinr = 2.0 * (q.w * q.x + q.y * q.z)
    cosr = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
    sinp = max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x)))
    return math.atan2(sinr, cosr), math.asin(sinp)


class RearingGuard(object):

    def __init__(self):
        cmd_topic = rospy.get_param('~cmd_vel_topic', '/cmd_vel')
        odom_topic = rospy.get_param('~odom_topic', '/rtabmap/odom')
        imu_topic = rospy.get_param('~imu_topic', '/imu/data')

        self.cmd_min = rospy.get_param('~commanded_min', 0.15)
        self.speed_max = rospy.get_param('~speed_max', 0.05)
        self.stall_time = rospy.get_param('~stall_time', 1.0)
        self.pitch_warn = rospy.get_param('~pitch_warn', 15.0)
        self.pitch_abort = rospy.get_param('~pitch_abort', 30.0)
        self.cooldown = rospy.get_param('~cooldown', 5.0)

        self.cmd_vx = 0.0
        self.speed = 0.0
        self.pitch = 0.0
        self.roll = 0.0
        self.stalled_since = None
        self.last_cancel = -1e9
        self.cancels = 0

        self.backoff_speed = rospy.get_param('~backoff_speed', -0.25)
        self.backoff_time = rospy.get_param('~backoff_time', 2.0)
        self.backing_until = 0.0

        self.pub = rospy.Publisher('move_base/cancel', GoalID, queue_size=1)
        self.cmd_pub = rospy.Publisher(cmd_topic, Twist, queue_size=1)
        rospy.Subscriber(cmd_topic, Twist, self.cmd_cb)
        rospy.Subscriber(odom_topic, Odometry, self.odom_cb)
        rospy.Subscriber(imu_topic, Imu, self.imu_cb)

        rospy.loginfo('rearing_guard: cmd=%s odom=%s imu=%s', cmd_topic,
                      odom_topic, imu_topic)
        rospy.loginfo('rearing_guard: stall if |cmd_vx|>%.2f and speed<%.2f for '
                      '%.1fs; rear at %.0f deg; abort outright at %.0f deg',
                      self.cmd_min, self.speed_max, self.stall_time,
                      self.pitch_warn, self.pitch_abort)
        rospy.on_shutdown(self.report)

    def cmd_cb(self, msg):
        self.cmd_vx = msg.linear.x

    def odom_cb(self, msg):
        v = msg.twist.twist.linear
        self.speed = math.hypot(v.x, v.y)

    def imu_cb(self, msg):
        self.roll, self.pitch = (math.degrees(a)
                                 for a in rpy(msg.orientation))

    def step(self):
        now = rospy.get_time()

        if now < self.backing_until:
            tw = Twist()
            tw.linear.x = self.backoff_speed
            self.cmd_pub.publish(tw)
            return
        if 0.0 < self.backing_until <= now:
            self.cmd_pub.publish(Twist())
            self.backing_until = 0.0
            self.stalled_since = None
            return

        stalled = abs(self.cmd_vx) > self.cmd_min and self.speed < self.speed_max
        if stalled:
            if self.stalled_since is None:
                self.stalled_since = now
        else:
            self.stalled_since = None

        held = (self.stalled_since is not None
                and now - self.stalled_since >= self.stall_time)
        reason = None
        if abs(self.pitch) >= self.pitch_abort:
            reason = ('pitch %.1f deg past the %.0f deg abort threshold'
                      % (self.pitch, self.pitch_abort))
        elif held and abs(self.pitch) >= self.pitch_warn:
            reason = ('reared: %.1f s stalled (cmd %.2f m/s, moving %.2f m/s) '
                      'at pitch %.1f deg'
                      % (now - self.stalled_since, self.cmd_vx, self.speed,
                         self.pitch))

        if reason and now - self.last_cancel >= self.cooldown:
            self.last_cancel = now
            self.cancels += 1
            self.pub.publish(GoalID())
            self.backing_until = now + self.backoff_time
            rospy.logwarn('rearing_guard: cancelling goal and backing off '
                          '%.2f m/s for %.1f s - %s',
                          self.backoff_speed, self.backoff_time, reason)
            self.stalled_since = None

    def report(self):
        rospy.loginfo('rearing_guard: intervened %d time(s)', self.cancels)

    def run(self):
        rate = rospy.Rate(rospy.get_param('~rate', 20.0))
        while not rospy.is_shutdown():
            self.step()
            rate.sleep()


if __name__ == '__main__':
    rospy.init_node('rearing_guard')
    try:
        RearingGuard().run()
    except rospy.ROSInterruptException:
        pass
