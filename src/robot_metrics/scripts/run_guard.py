#!/usr/bin/env python3
"""Abort a run that is wedged or has rolled over, so the campaign can redo it."""

import math
import os
from collections import deque

import rospy
from geometry_msgs.msg import Twist

try:
    from gazebo_msgs.msg import ModelStates
except ImportError:
    ModelStates = None


def roll_pitch_yaw(q):
    """Roll and pitch in DEGREES, yaw in RADIANS."""
    sinr = 2.0 * (q.w * q.x + q.y * q.z)
    cosr = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
    sinp = max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x)))
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return (math.degrees(math.atan2(sinr, cosr)),
            math.degrees(math.asin(sinp)),
            math.atan2(siny, cosy))


def wrap(a):
    """Angle difference wrapped to (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


class RunGuard(object):

    def __init__(self):
        self.model_name = rospy.get_param('~model_name')
        cmd_topic = rospy.get_param('~cmd_vel_topic', '/cmd_vel')
        self.trip_file = rospy.get_param('~trip_file', '')

        self.grace = rospy.get_param('~grace', 30.0)

        self.cmd_min = rospy.get_param('~cmd_min', 0.10)
        self.ang_min = rospy.get_param('~ang_min', 0.20)
        self.stuck_time = rospy.get_param('~stuck_time', 25.0)
        self.progress_min = rospy.get_param('~progress_min', 1.5)
        self.cmd_fraction = rospy.get_param('~cmd_fraction', 0.7)
        self.yaw_progress_min = rospy.get_param('~yaw_progress_min', 0.5)

        self.roll_limit = rospy.get_param('~roll_limit', 50.0)
        self.pitch_limit = rospy.get_param('~pitch_limit', 60.0)
        self.tip_time = rospy.get_param('~tip_time', 1.5)

        self.rate_hz = rospy.get_param('~rate', 10.0)

        self.cmd_v = 0.0
        self.cmd_w = 0.0
        self.pose = None
        self.first_seen = None
        self.tipped_since = None
        self.track = deque()
        self.tripped = False

        if ModelStates is None:
            rospy.logfatal('run_guard: gazebo_msgs is missing, so there is no '
                           'ground truth to guard on.  Refusing to pretend to '
                           'watch this run.')
            raise SystemExit(1)

        rospy.Subscriber(cmd_topic, Twist, self.cmd_cb)
        rospy.Subscriber('/gazebo/model_states', ModelStates, self.ms_cb)

        rospy.loginfo('run_guard: model=%s cmd=%s', self.model_name, cmd_topic)
        rospy.loginfo('run_guard: wedged if commanded (>%.2f m/s or >%.2f rad/s) '
                      'for >=%.0f%% of %.0fs while getting neither >%.2f m '
                      'from the window start nor >%.2f rad of heading',
                      self.cmd_min, self.ang_min, 100.0 * self.cmd_fraction,
                      self.stuck_time, self.progress_min,
                      self.yaw_progress_min)
        rospy.loginfo('run_guard: rolled if |roll|>%.0f or |pitch|>%.0f deg '
                      'held %.1fs', self.roll_limit, self.pitch_limit,
                      self.tip_time)
        if not self.trip_file:
            rospy.logwarn('run_guard: no ~trip_file set, so a trip will abort '
                          'the run but the campaign will not know to redo it')

    def cmd_cb(self, msg):
        self.cmd_v = msg.linear.x
        self.cmd_w = msg.angular.z

    def ms_cb(self, msg):
        try:
            i = msg.name.index(self.model_name)
        except ValueError:
            rospy.logwarn_throttle(
                10.0, 'run_guard: model "%s" not in /gazebo/model_states; '
                'names=%s', self.model_name, msg.name)
            return
        p = msg.pose[i]
        r, pi, yw = roll_pitch_yaw(p.orientation)
        self.pose = (p.position.x, p.position.y, p.position.z, r, pi, yw)
        if self.first_seen is None:
            self.first_seen = rospy.get_time()

    def translating(self):
        return abs(self.cmd_v) > self.cmd_min

    def rotating(self):
        return abs(self.cmd_w) > self.ang_min

    def check_rolled(self, now):
        _, _, _, roll, pitch, _ = self.pose
        over = abs(roll) >= self.roll_limit or abs(pitch) >= self.pitch_limit
        if not over:
            self.tipped_since = None
            return None
        if self.tipped_since is None:
            self.tipped_since = now
            return None
        if now - self.tipped_since < self.tip_time:
            return None
        return ('rolled_over',
                'roll %.1f deg, pitch %.1f deg held %.1f s (limits %.0f / %.0f)'
                % (roll, pitch, now - self.tipped_since,
                   self.roll_limit, self.pitch_limit))

    def check_wedged(self, now):
        x, y, yaw = self.pose[0], self.pose[1], self.pose[5]
        self.track.append((now, x, y, yaw,
                           self.translating(), self.rotating()))
        while self.track and now - self.track[0][0] > self.stuck_time:
            self.track.popleft()

        if len(self.track) < 2:
            return None
        span = now - self.track[0][0]
        if span < self.stuck_time:
            return None

        _, x0, y0, yaw0, _, _ = self.track[0]
        moved = max(math.hypot(bx - x0, by - y0)
                    for (_, bx, by, _, _, _) in self.track)
        turned = max(abs(wrap(byaw - yaw0))
                     for (_, _, _, byaw, _, _) in self.track)

        n = float(len(self.track))
        asked_trans = sum(1 for s in self.track if s[4]) / n >= self.cmd_fraction
        asked_rot = sum(1 for s in self.track if s[5]) / n >= self.cmd_fraction
        frac = sum(1 for s in self.track if s[4] or s[5]) / n

        if ((asked_trans or asked_rot)
                and moved < self.progress_min
                and turned < self.yaw_progress_min):
            return ('wedged',
                    'commanded for %.0f%% of %.1f s (linear=%s angular=%s) '
                    'but never got further than %.3f m from (%.2f, %.2f) '
                    'nor turned more than %.3f rad; last command %.2f m/s, '
                    '%.2f rad/s'
                    % (100.0 * frac, span, asked_trans, asked_rot, moved,
                       x0, y0, turned, self.cmd_v, self.cmd_w))
        return None

    def trip(self, reason, detail):
        self.tripped = True
        rospy.logerr('run_guard: TRIP (%s) - %s', reason, detail)
        x, y, z, roll, pitch = self.pose[:5]
        if self.trip_file:
            try:
                d = os.path.dirname(self.trip_file)
                if d and not os.path.isdir(d):
                    os.makedirs(d)
                with open(self.trip_file, 'w') as f:
                    f.write('tripped: true\n')
                    f.write('reason: %s\n' % reason)
                    f.write('detail: "%s"\n' % detail.replace('"', "'"))
                    f.write('model: %s\n' % self.model_name)
                    f.write('sim_time_s: %.2f\n' % rospy.get_time())
                    f.write('pose: {x: %.3f, y: %.3f, z: %.3f, '
                            'roll_deg: %.2f, pitch_deg: %.2f}\n'
                            % (x, y, z, roll, pitch))
            except (IOError, OSError) as exc:
                rospy.logerr('run_guard: could not write %s: %s',
                             self.trip_file, exc)
        rospy.signal_shutdown('run_guard: %s' % reason)

    def step(self):
        if self.tripped or self.pose is None or self.first_seen is None:
            return
        now = rospy.get_time()
        if now - self.first_seen < self.grace:
            return

        hit = self.check_rolled(now)
        if hit is None:
            hit = self.check_wedged(now)
        if hit is not None:
            self.trip(*hit)

    def run(self):
        rate = rospy.Rate(self.rate_hz)
        while not rospy.is_shutdown():
            self.step()
            try:
                rate.sleep()
            except rospy.ROSInterruptException:
                break
        if not self.tripped:
            rospy.loginfo('run_guard: no trip; the run ended on its own terms')


if __name__ == '__main__':
    rospy.init_node('run_guard')
    try:
        RunGuard().run()
    except rospy.ROSInterruptException:
        pass
