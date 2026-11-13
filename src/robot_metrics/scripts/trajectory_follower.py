#!/usr/bin/env python3
"""Drive a fixed path using ground truth, so the SLAM is an observer."""

import collections
import math
import os

import rospy
import yaml
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import Twist
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def off_heading(th, pts, i, threshold):
    """True if the robot heading departs more than `threshold` from route segment i."""
    ax, ay = pts[i]
    bx, by = pts[min(i + 1, len(pts) - 1)]
    if (bx - ax) ** 2 + (by - ay) ** 2 < 1e-12:
        return False
    return abs(wrap(th - math.atan2(by - ay, bx - ax))) > threshold


def wrap(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


class Follower(object):

    def __init__(self):
        path_file = rospy.get_param('~path_file')
        self.model = rospy.get_param('~model_name')
        cmd_topic = rospy.get_param('~cmd_vel_topic', '/cmd_vel')

        self.v_max = rospy.get_param('~max_vel_x', 0.5)
        self.w_max = rospy.get_param('~max_vel_theta', 1.0)
        self.goal_tol = rospy.get_param('~goal_tolerance', 0.5)
        self.close_tol = rospy.get_param('~close_tolerance', 0.15)
        self.close_timeout = rospy.get_param('~close_timeout', 15.0)
        self._close_since = None
        self.closure_m = float('nan')
        self.k_curve = rospy.get_param('~curve_slowdown', 0.6)
        self.align_thresh = rospy.get_param('~align_threshold', 0.8)
        self.align_min_radius = rospy.get_param('~align_min_radius', 1.0)
        self.align_v = rospy.get_param('~align_v', 0.25)
        self.min_aim_dist = rospy.get_param('~min_aim_dist', 0.25)
        self.reverse_ok = rospy.get_param('~allow_reverse', False)

        self.lookahead = rospy.get_param('~lookahead', 1.0)
        self.la_min = rospy.get_param('~lookahead_min', 0.30)
        self.la_max = rospy.get_param('~lookahead_max', 1.0)
        self.la_k = rospy.get_param('~lookahead_k', 0.8)
        self.k_xte = rospy.get_param('~k_xte', 2.5)
        self.xte_curv_max = rospy.get_param('~xte_curv_max', 0.5)
        self.w_v_floor = rospy.get_param('~w_v_floor', 0.10)
        self.last_v = 0.0

        self.commanded_min = rospy.get_param('~commanded_min', 0.15)
        self.speed_max = rospy.get_param('~speed_max', 0.05)
        self.stall_time = rospy.get_param('~stall_time', 1.0)
        self.backoff_speed = rospy.get_param('~backoff_speed', -0.25)
        self.backoff_time = rospy.get_param('~backoff_time', 2.0)
        self.cooldown = rospy.get_param('~cooldown', 5.0)
        self.max_stalls = rospy.get_param('~max_stalls', 8)
        self.trip_file = rospy.get_param('~trip_file', '')

        with open(path_file) as fh:
            doc = yaml.safe_load(fh)
        self.pts = [(p['x'], p['y']) for p in doc['points']]
        if len(self.pts) < 2:
            raise RuntimeError('reference path has %d points' % len(self.pts))
        start_s = float(rospy.get_param('~start_s', 0.0))
        if start_s > 0.0:
            s, k = 0.0, 0
            while k < len(self.pts) - 1 and s < start_s - 0.01:
                s += math.hypot(self.pts[k + 1][0] - self.pts[k][0],
                                self.pts[k + 1][1] - self.pts[k][1])
                k += 1
            self.pts = self.pts[k:] + self.pts[:k + 1]
            rospy.loginfo('trajectory_follower: start at s=%.2f m, point %d '
                          '(%.3f, %.3f)', s, k, self.pts[0][0], self.pts[0][1])
        rospy.loginfo('trajectory_follower: %d points, %.2f m, from %s',
                      len(self.pts), doc.get('path_length_m', float('nan')),
                      path_file)
        rospy.loginfo('trajectory_follower: model=%s cmd=%s v<=%.2f w<=%.2f '
                      'lookahead=%.2f', self.model, cmd_topic, self.v_max,
                      self.w_max, self.lookahead)

        self.pose = None
        self.idx = 0
        self.done = False
        self.laps = max(1, int(rospy.get_param('~laps', 1)))
        self.lap = 0
        self.max_xte = 0.0
        self.sum_xte = 0.0
        self.n_xte = 0

        self.track = collections.deque()
        self.cmd_v = 0.0
        self.backoff_until = 0.0
        self.cooldown_until = 0.0
        self.stall_count = 0

        self.spawn_x = rospy.get_param('~spawn_x', 33.5)
        self.spawn_y = rospy.get_param('~spawn_y', 0.2)
        self.spawn_yaw = rospy.get_param('~spawn_yaw', 0.0)
        self.base_yaw_offset = rospy.get_param('~base_yaw_offset', 0.0)
        self.viz_frame = rospy.get_param('~viz_frame', 'map')

        self.cmd = rospy.Publisher(cmd_topic, Twist, queue_size=1)
        self.viz = rospy.Publisher('~reference_path', Path, queue_size=1, latch=True)
        self.truth_pub = rospy.Publisher('~ground_truth_path', Path, queue_size=1)
        self.truth = Path()
        self.truth.header.frame_id = self.viz_frame
        self._last_truth = None

        rospy.Subscriber('/gazebo/model_states', ModelStates, self.ms_cb)
        self.publish_path()
        rospy.on_shutdown(self.report)

    def world_to_viz(self, x, y):
        """World -> the frame RViz is showing (map, anchored at the spawn)."""
        dx, dy = x - self.spawn_x, y - self.spawn_y
        a = -(self.spawn_yaw + self.base_yaw_offset)
        c, s = math.cos(a), math.sin(a)
        return c * dx - s * dy, s * dx + c * dy

    def publish_path(self):
        m = Path()
        m.header.frame_id = self.viz_frame
        for x, y in self.pts:
            vx, vy = self.world_to_viz(x, y)
            ps = PoseStamped()
            ps.header.frame_id = self.viz_frame
            ps.pose.position.x = vx
            ps.pose.position.y = vy
            ps.pose.orientation.w = 1.0
            m.poses.append(ps)
        self.viz.publish(m)
        rospy.loginfo('trajectory_follower: reference path published on '
                      '~reference_path in frame "%s" (%d poses)',
                      self.viz_frame, len(m.poses))

    def publish_truth(self, x, y):
        if (self._last_truth is not None
                and math.hypot(x - self._last_truth[0],
                               y - self._last_truth[1]) < 0.10):
            return
        self._last_truth = (x, y)
        vx, vy = self.world_to_viz(x, y)
        ps = PoseStamped()
        ps.header.frame_id = self.viz_frame
        ps.header.stamp = rospy.Time.now()
        ps.pose.position.x = vx
        ps.pose.position.y = vy
        ps.pose.orientation.w = 1.0
        self.truth.poses.append(ps)
        self.truth.header.stamp = ps.header.stamp
        self.truth_pub.publish(self.truth)

    def ms_cb(self, msg):
        try:
            i = msg.name.index(self.model)
        except ValueError:
            rospy.logwarn_throttle(
                10.0, 'trajectory_follower: model "%s" not in /gazebo/model_states;'
                      ' names=%s', self.model, list(msg.name))
            return
        p = msg.pose[i]
        self.pose = (p.position.x, p.position.y,
                     wrap(yaw_of(p.orientation) + self.base_yaw_offset))
        now = rospy.Time.now().to_sec()
        self.track.append((now, p.position.x, p.position.y))
        while self.track and now - self.track[0][0] > self.stall_time:
            self.track.popleft()
        self.publish_truth(p.position.x, p.position.y)

    def nearest(self, x, y):
        """Closest point ON the path, searched forward only so the robot cannot"""
        best_i, best_d2, best_sign = self.idx, 1e18, 0.0
        hi = min(len(self.pts) - 1, self.idx + 200)
        for i in range(self.idx, max(self.idx + 1, hi)):
            ax, ay = self.pts[i]
            bx, by = self.pts[i + 1]
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy
            if L2 < 1e-12:
                t = 0.0
            else:
                t = ((x - ax) * dx + (y - ay) * dy) / L2
                t = max(0.0, min(1.0, t))
            cx, cy = ax + t * dx, ay + t * dy
            d2 = (x - cx) ** 2 + (y - cy) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_i = i
                best_sign = 1.0 if (dx * (y - ay) - dy * (x - ax)) >= 0.0 else -1.0
        return best_i, best_sign * math.sqrt(best_d2)

    def lookahead_now(self):
        """Lookahead for the speed the vehicle is currently being given."""
        return max(self.la_min,
                   min(self.la_max, self.la_min + self.la_k * abs(self.last_v)))

    def target(self, i, x, y, lookahead=None):
        if lookahead is None:
            lookahead = self.lookahead
        acc = 0.0
        j = i
        while j + 1 < len(self.pts) and acc < lookahead:
            acc += math.hypot(self.pts[j + 1][0] - self.pts[j][0],
                              self.pts[j + 1][1] - self.pts[j][1])
            j += 1
        return j

    def window_motion(self):
        """How far the vehicle actually got, over the guard's window."""
        if len(self.track) < 2:
            return 0.0, 0.0
        t0, x0, y0 = self.track[0]
        t1, x1, y1 = self.track[-1]
        return math.hypot(x1 - x0, y1 - y0), t1 - t0

    def stall_guard(self):
        """True when the guard is driving, so step() must not also command."""
        now = rospy.Time.now().to_sec()

        if now < self.backoff_until:
            tw = Twist()
            tw.linear.x = self.backoff_speed
            self.cmd.publish(tw)
            return True

        moved, span = self.window_motion()
        if span < self.stall_time:
            return False
        speed = moved / span
        if self.cmd_v < self.commanded_min or speed > self.speed_max:
            return False
        if now < self.cooldown_until:
            return False

        self.stall_count += 1
        x, y = (self.pose[0], self.pose[1]) if self.pose else (float('nan'),) * 2
        rospy.logwarn('trajectory_follower: STALL %d at (%.2f, %.2f): '
                      'commanded %.2f m/s but moved %.3f m in %.1f s '
                      '(%.4f m/s); backing off %.2f m/s for %.1f s',
                      self.stall_count, x, y, self.cmd_v, moved, span, speed,
                      self.backoff_speed, self.backoff_time)
        self.backoff_until = now + self.backoff_time
        self.cooldown_until = now + self.backoff_time + self.cooldown

        if self.max_stalls and self.stall_count >= self.max_stalls:
            rospy.logerr('trajectory_follower: %d stalls, giving up at '
                         '(%.2f, %.2f) after %.1f m of %.1f m. Shutting the '
                         'run down rather than running out the clock.',
                         self.stall_count, x, y,
                         self.lap * 137.31, self.laps * 137.31)
            self.cmd.publish(Twist())
            self.write_trip(
                'stalled_out',
                '%d stalls; reached point %d of %d on lap %d of %d, %.1f m '
                'of %.1f m, stopped at (%.2f, %.2f)'
                % (self.stall_count, self.idx, len(self.pts), self.lap,
                   self.laps, self.lap * 137.31, self.laps * 137.31, x, y),
                x, y)
            rospy.signal_shutdown('stalled %d times' % self.stall_count)
            return True
        return True

    def write_trip(self, reason, detail, x, y):
        """Record that this run was aborted, for the campaign to see."""
        if not self.trip_file:
            rospy.logwarn('trajectory_follower: no ~trip_file, the campaign '
                          'will not learn that this run was aborted')
            return
        try:
            d = os.path.dirname(self.trip_file)
            if d and not os.path.isdir(d):
                os.makedirs(d)
            with open(self.trip_file, 'w') as fh:
                fh.write('tripped: true\n')
                fh.write('reason: %s\n' % reason)
                fh.write('detail: "%s"\n' % detail.replace('"', "'"))
                fh.write('declared_by: trajectory_follower\n')
                fh.write('sim_time_s: %.2f\n' % rospy.get_time())
                fh.write('pose: {x: %.3f, y: %.3f}\n' % (x, y))
        except (IOError, OSError) as exc:
            rospy.logerr('trajectory_follower: could not write %s: %s',
                         self.trip_file, exc)

    def step(self):
        if self.pose is None or self.done:
            return
        if self.stall_guard():
            return
        x, y, th = self.pose
        i, xte_signed = self.nearest(x, y)
        xte = abs(xte_signed)
        self.idx = i
        self.max_xte = max(self.max_xte, xte)
        self.sum_xte += xte
        self.n_xte += 1

        ex, ey = self.pts[-1]
        d_end = math.hypot(ex - x, ey - y)
        near_end = i >= len(self.pts) - 10
        en_el_final = near_end and d_end < self.close_tol
        if near_end and self._close_since is None:
            self._close_since = rospy.get_time()
        gave_up = (self._close_since is not None
                   and rospy.get_time() - self._close_since > self.close_timeout)
        if gave_up:
            rospy.logwarn('trajectory_follower: %.1f s near the end without '
                          'entering close_tolerance=%.2f m; closing with the '
                          'loop open by %.3f m',
                          self.close_timeout, self.close_tol, d_end)
        if en_el_final or gave_up:
            self.closure_m = d_end
            self.lap += 1
            if self.lap < self.laps:
                self.idx = 0
                self._close_since = None
                rospy.loginfo('trajectory_follower: lap %d of %d complete, '
                              'loop closed at %.3f m', self.lap, self.laps,
                              d_end)
                return
            self.done = True
            self.cmd.publish(Twist())
            rospy.loginfo('trajectory_follower: path complete (%d lap(s)); '
                          'loop closed %.3f m from the start point',
                          self.laps, d_end)
            rospy.signal_shutdown('path complete')
            return

        j = self.target(i, x, y, self.lookahead_now())
        tx, ty = self.pts[j]
        dx, dy = tx - x, ty - y
        lx = math.cos(th) * dx + math.sin(th) * dy
        ly = -math.sin(th) * dx + math.cos(th) * dy
        L2 = lx * lx + ly * ly
        aiming = L2 > self.min_aim_dist * self.min_aim_dist
        curv = 2.0 * ly / L2 if aiming else 0.0

        curv_e = -self.k_xte * xte_signed
        curv_e = max(-self.xte_curv_max, min(self.xte_curv_max, curv_e))
        curv += curv_e

        head_err_signed = wrap(math.atan2(dy, dx) - th)
        v = self.v_max / (1.0 + self.k_curve * abs(curv))
        correcting = aiming and off_heading(th, self.pts, i, self.align_thresh)
        if correcting and self.align_min_radius > 0.0:
            v = min(self.align_v, self.v_max)
            w = math.copysign(v / self.align_min_radius, head_err_signed)
        elif correcting:
            v = 0.0
            w = math.copysign(self.w_max, head_err_signed)
        else:
            w = curv * max(v, self.w_v_floor)

        tw = Twist()
        tw.linear.x = max(-self.v_max, min(self.v_max, v))
        tw.angular.z = max(-self.w_max, min(self.w_max, w))
        self.cmd_v = tw.linear.x
        self.last_v = tw.linear.x
        self.cmd.publish(tw)

    def report(self):
        self.cmd.publish(Twist())
        if self.n_xte:
            done = min(self.lap + (0 if self.done else 1), self.laps)
            rospy.loginfo('trajectory_follower: reached point %d of %d, '
                          'lap %d of %d; cross-track error mean %.3f m, '
                          'max %.3f m; %d stall(s)',
                          self.idx, len(self.pts), done, self.laps,
                          self.sum_xte / self.n_xte, self.max_xte,
                          self.stall_count)
            if self.closure_m == self.closure_m:
                rospy.loginfo('trajectory_follower: loop closed at %.3f m '
                              '(close_tolerance %.2f m)',
                              self.closure_m, self.close_tol)
            else:
                rospy.loginfo('trajectory_follower: the loop did NOT '
                              'close (close_tolerance %.2f m)',
                              self.close_tol)

    def run(self):
        rate = rospy.Rate(rospy.get_param('~rate', 20.0))
        while not rospy.is_shutdown():
            self.step()
            rate.sleep()


if __name__ == '__main__':
    rospy.init_node('trajectory_follower')
    try:
        Follower().run()
    except rospy.ROSInterruptException:
        pass
