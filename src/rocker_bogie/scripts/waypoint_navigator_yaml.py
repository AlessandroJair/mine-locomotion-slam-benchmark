#!/usr/bin/env python3

import rospy
import math
import yaml
import actionlib
from geometry_msgs.msg import Twist, PoseStamped, Quaternion
from nav_msgs.msg import Odometry, Path, OccupancyGrid
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from actionlib_msgs.msg import GoalStatus
from tf.transformations import euler_from_quaternion, quaternion_from_euler
from visualization_msgs.msg import Marker, MarkerArray

class WaypointNavigatorYAML:
    def __init__(self):
        rospy.init_node('waypoint_navigator_yaml', anonymous=False)

        config_file = rospy.get_param('~config_file', 'waypoints_config.yaml')
        self.load_config(config_file)

        self.use_move_base = rospy.get_param('~use_move_base', self.use_move_base)

        self.current_waypoint_index = 0
        self.current_pose = None
        self.move_base_client = None
        self.map_ready = False
        self.map_update_count = 0

        self.cmd_vel_pub = rospy.Publisher('/rocker_bogie/cmd_vel', Twist, queue_size=10)
        self.path_pub = rospy.Publisher('/waypoint_path', Path, queue_size=10)
        self.markers_pub = rospy.Publisher('/waypoint_markers', MarkerArray, queue_size=10, latch=True)

        odom_topic = rospy.get_param('~odom_topic', '/rtabmap/odom')
        self.odom_sub = rospy.Subscriber(odom_topic, Odometry, self.odom_callback)
        self.skip_map_wait = rospy.get_param('~skip_map_wait', False)
        map_topic = rospy.get_param('~map_topic', '/rtabmap/grid_map')
        if not self.skip_map_wait:
            self.map_sub = rospy.Subscriber(map_topic, OccupancyGrid, self.map_callback)

        if self.use_move_base:
            self._init_move_base_client()

        rospy.loginfo("Waypoint Navigator (YAML) - Rocker-Bogie started")
        rospy.loginfo(f"Total de waypoints: {len(self.waypoints)}")
        rospy.loginfo(f"Navigation mode: {'move_base' if self.use_move_base else 'simple control'}")

        self.publish_waypoint_markers()

    def load_config(self, config_file):
        """Load the configuration from a YAML file."""
        try:
            with open(config_file, 'r') as f:
                config = yaml.safe_load(f)

            self.waypoints = []
            for wp in config['waypoints']:
                x = wp['x']
                y = wp['y']
                yaw_deg = wp['yaw']
                yaw_rad = math.radians(yaw_deg)
                name = wp.get('name', f"Waypoint {len(self.waypoints)}")

                self.waypoints.append({
                    'name': name,
                    'x': x,
                    'y': y,
                    'yaw': yaw_rad
                })

            nav_params = config.get('navigation_params', {})
            self.goal_tolerance = nav_params.get('goal_tolerance', 0.5)
            self.angular_tolerance = nav_params.get('angular_tolerance', 0.1)
            self.max_linear_speed = nav_params.get('max_linear_speed', 0.5)
            self.max_angular_speed = nav_params.get('max_angular_speed', 1.0)
            self.linear_kp = nav_params.get('linear_kp', 0.5)
            self.angular_kp = nav_params.get('angular_kp', 1.0)
            self.use_move_base = nav_params.get('use_move_base', False)
            self.move_base_timeout = nav_params.get('move_base_timeout', 120.0)
            self.move_base_retry_count = nav_params.get('move_base_retry_count', 2)

            self.approach_distance = nav_params.get('approach_distance', 2.0)
            self.approach_speed = nav_params.get('approach_speed', 0.2)

            self.min_turn_radius = nav_params.get('min_turn_radius', 0.0)
            self.can_pivot_in_place = nav_params.get('can_pivot_in_place', True)

            rospy.loginfo(f"Configuration loaded from: {config_file}")

        except Exception as e:
            rospy.logerr(f"Error loading configuration: {e}")
            rospy.signal_shutdown("Configuration error")

    def map_callback(self, msg):
        """Detect when the SLAM map holds real obstacle data to navigate on."""
        self.map_update_count += 1
        if not self.map_ready:
            has_obstacles = any(c == 100 for c in msg.data)
            if (has_obstacles and self.map_update_count >= 3) or self.map_update_count >= 40:
                self.map_ready = True
                status = "with obstacles" if has_obstacles else "WITHOUT obstacles (timeout)"
                rospy.loginfo(f"SLAM map ready {status}: {self.map_update_count} updates. Starting navigation.")

    def odom_callback(self, msg):
        """Store the current robot pose."""
        self.current_pose = msg.pose.pose

    def get_current_position(self):
        """Return the current position and heading."""
        if self.current_pose is None:
            return None, None, None

        x = self.current_pose.position.x
        y = self.current_pose.position.y

        orientation = self.current_pose.orientation
        quaternion = (orientation.x, orientation.y, orientation.z, orientation.w)
        _, _, yaw = euler_from_quaternion(quaternion)

        return x, y, yaw

    def distance_to_goal(self, goal_x, goal_y):
        """Distance to the goal."""
        x, y, _ = self.get_current_position()
        if x is None:
            return float('inf')
        return math.sqrt((goal_x - x)**2 + (goal_y - y)**2)

    def angle_to_goal(self, goal_x, goal_y):
        """Bearing to the goal."""
        x, y, yaw = self.get_current_position()
        if x is None:
            return 0.0

        angle_to_target = math.atan2(goal_y - y, goal_x - x)
        angle_diff = angle_to_target - yaw

        while angle_diff > math.pi:
            angle_diff -= 2 * math.pi
        while angle_diff < -math.pi:
            angle_diff += 2 * math.pi

        return angle_diff

    def publish_waypoint_markers(self):
        """Publish the waypoint markers for RViz."""
        marker_array = MarkerArray()

        for i, wp in enumerate(self.waypoints):
            marker = Marker()
            marker.header.frame_id = "map"
            marker.header.stamp = rospy.Time.now()
            marker.ns = "waypoints"
            marker.id = i
            marker.type = Marker.ARROW
            marker.action = Marker.ADD

            marker.pose.position.x = wp['x']
            marker.pose.position.y = wp['y']
            marker.pose.position.z = 0.5

            marker.pose.orientation.z = math.sin(wp['yaw'] / 2)
            marker.pose.orientation.w = math.cos(wp['yaw'] / 2)

            marker.scale.x = 0.5
            marker.scale.y = 0.1
            marker.scale.z = 0.1

            marker.color.r = 0.0
            marker.color.g = 1.0
            marker.color.b = 0.0
            marker.color.a = 0.8

            marker_array.markers.append(marker)

            text_marker = Marker()
            text_marker.header = marker.header
            text_marker.ns = "waypoint_labels"
            text_marker.id = i + 1000
            text_marker.type = Marker.TEXT_VIEW_FACING
            text_marker.action = Marker.ADD

            text_marker.pose.position.x = wp['x']
            text_marker.pose.position.y = wp['y']
            text_marker.pose.position.z = 1.0

            text_marker.text = f"{i+1}: {wp['name']}"
            text_marker.scale.z = 0.3

            text_marker.color.r = 1.0
            text_marker.color.g = 1.0
            text_marker.color.b = 1.0
            text_marker.color.a = 1.0

            marker_array.markers.append(text_marker)

        self.markers_pub.publish(marker_array)

    def _init_move_base_client(self):
        """Start the move_base action client, with fallback."""
        rospy.loginfo("Connecting to the move_base action server...")
        self.move_base_client = actionlib.SimpleActionClient('move_base', MoveBaseAction)
        connected = self.move_base_client.wait_for_server(rospy.Duration(30.0))
        if connected:
            rospy.loginfo("Connected to the move_base action server")
        else:
            rospy.logwarn("Could not connect to move_base in 30 s. Falling back to simple control.")
            self.move_base_client = None
            self.use_move_base = False

    def navigate_to_waypoint_move_base(self, waypoint):
        """Navigate to a waypoint with move_base, with retries."""
        goal_x = waypoint['x']
        goal_y = waypoint['y']
        goal_yaw = waypoint['yaw']
        name = waypoint['name']

        for attempt in range(self.move_base_retry_count + 1):
            if rospy.is_shutdown():
                return False

            if attempt > 0:
                rospy.logwarn(f"Retry {attempt}/{self.move_base_retry_count} for {name}")

            goal = MoveBaseGoal()
            goal.target_pose.header.frame_id = "map"
            goal.target_pose.header.stamp = rospy.Time.now()
            goal.target_pose.pose.position.x = goal_x
            goal.target_pose.pose.position.y = goal_y
            goal.target_pose.pose.position.z = 0.0

            q = quaternion_from_euler(0, 0, goal_yaw)
            goal.target_pose.pose.orientation = Quaternion(*q)

            rospy.loginfo(f"[move_base] Sending goal: {name} ({goal_x:.2f}, {goal_y:.2f}, {math.degrees(goal_yaw):.1f} deg)")
            self.move_base_client.send_goal(goal)

            finished = self.move_base_client.wait_for_result(rospy.Duration(self.move_base_timeout))

            if not finished:
                rospy.logwarn(f"[move_base] Timeout ({self.move_base_timeout}s) reached for {name}")
                self.move_base_client.cancel_goal()
                continue

            state = self.move_base_client.get_state()
            if state == GoalStatus.SUCCEEDED:
                rospy.loginfo(f"[move_base] {name} reached!")
                return True
            else:
                state_text = GoalStatus._to_str.get(state, str(state)) if hasattr(GoalStatus, '_to_str') else str(state)
                rospy.logwarn(f"[move_base] Failed to reach {name} (state: {state_text})")

        rospy.logerr(f"[move_base] Could not reach {name} after {self.move_base_retry_count + 1} attempts")
        return False

    def navigate_to_waypoint(self, waypoint):
        """Simple navigation with proportional control."""
        goal_x = waypoint['x']
        goal_y = waypoint['y']
        goal_yaw = waypoint['yaw']
        name = waypoint['name']

        rate = rospy.Rate(10)
        timeout = self.move_base_timeout
        start_time = rospy.Time.now()
        stall_check_time = rospy.Time.now()
        last_distance = float('inf')
        stall_threshold = 0.1

        rospy.loginfo(f"Navigating to: {name} ({goal_x:.2f}, {goal_y:.2f}, {math.degrees(goal_yaw):.2f})")

        while not rospy.is_shutdown():
            elapsed = (rospy.Time.now() - start_time).to_sec()
            if elapsed > timeout:
                rospy.logwarn(f"Timeout ({timeout}s) navigating to {name}")
                break

            distance = self.distance_to_goal(goal_x, goal_y)

            stall_elapsed = (rospy.Time.now() - stall_check_time).to_sec()
            if stall_elapsed > 10.0:
                if abs(last_distance - distance) < stall_threshold:
                    rospy.logwarn(f"Robot stalled navigating to {name}. Aborting waypoint.")
                    break
                last_distance = distance
                stall_check_time = rospy.Time.now()

            if distance < self.goal_tolerance:
                rospy.loginfo(f"{name} reached! Distance: {distance:.2f}m")

                self.adjust_orientation(goal_yaw)
                break

            angle_diff = self.angle_to_goal(goal_x, goal_y)
            cmd = self.compute_command(distance, angle_diff)
            self.cmd_vel_pub.publish(cmd)
            rate.sleep()

        self.stop_robot()

    def compute_command(self, distance, angle_diff):
        """Twist toward the goal, respecting the platform's turning limits."""
        cmd = Twist()

        if distance > self.approach_distance:
            v = self.max_linear_speed
        else:
            span = max(self.approach_distance - self.goal_tolerance, 1e-3)
            frac = (distance - self.goal_tolerance) / span
            frac = max(0.0, min(1.0, frac))
            v = self.approach_speed + frac * (self.max_linear_speed -
                                              self.approach_speed)

        v *= max(0.0, 1.0 - abs(angle_diff) / math.pi)
        v = min(v, self.linear_kp * distance + self.approach_speed)

        w = self.angular_kp * angle_diff
        w = max(-self.max_angular_speed, min(self.max_angular_speed, w))

        if not self.can_pivot_in_place and self.min_turn_radius > 0.0:
            if abs(angle_diff) > math.radians(100.0):
                v = -self.approach_speed
                w = math.copysign(abs(v) / self.min_turn_radius, -angle_diff)
            else:
                v = max(v, self.approach_speed)
                w_max = abs(v) / self.min_turn_radius
                w = max(-w_max, min(w_max, w))

        cmd.linear.x = v
        cmd.angular.z = w
        return cmd

    def adjust_orientation(self, goal_yaw):
        """Turn the robot to its final heading."""
        if not self.can_pivot_in_place:
            rospy.loginfo('Steered platform: skipping in-place heading '
                          'correction (target yaw %.1f deg).',
                          math.degrees(goal_yaw))
            self.stop_robot()
            return

        rate = rospy.Rate(10)

        while not rospy.is_shutdown():
            _, _, current_yaw = self.get_current_position()
            if current_yaw is None:
                continue

            yaw_diff = goal_yaw - current_yaw

            while yaw_diff > math.pi:
                yaw_diff -= 2 * math.pi
            while yaw_diff < -math.pi:
                yaw_diff += 2 * math.pi

            if abs(yaw_diff) < self.angular_tolerance:
                break

            cmd = Twist()
            cmd.angular.z = max(-self.max_angular_speed,
                               min(self.max_angular_speed,
                                   self.angular_kp * yaw_diff))

            self.cmd_vel_pub.publish(cmd)
            rate.sleep()

        self.stop_robot()

    def stop_robot(self):
        """Stop the robot."""
        cmd = Twist()
        self.cmd_vel_pub.publish(cmd)

    def run(self):
        """Navigate through every waypoint."""
        if self.skip_map_wait:
            rospy.loginfo("skip_map_wait set (SLAM without a grid map, e.g. ORB-SLAM3). Navigating directly.")
        else:
            rospy.loginfo("Waiting for the SLAM map before navigating...")
            wait_start = rospy.Time.now()
            poll_rate = rospy.Rate(1.0)
            while not rospy.is_shutdown() and not self.map_ready:
                elapsed = (rospy.Time.now() - wait_start).to_sec()
                if elapsed > 90.0:
                    rospy.logwarn("Timeout of 90 s waiting for the SLAM map. Starting anyway.")
                    break
                rospy.loginfo_throttle(10.0, f"Waiting for the SLAM map... ({elapsed:.0f}s, updates={self.map_update_count})")
                poll_rate.sleep()
            rospy.sleep(3.0)

        while not rospy.is_shutdown() and self.current_waypoint_index < len(self.waypoints):
            waypoint = self.waypoints[self.current_waypoint_index]

            rospy.loginfo(f"\n{'='*60}")
            rospy.loginfo(f"Progress: {self.current_waypoint_index + 1}/{len(self.waypoints)}")

            if self.use_move_base and self.move_base_client is not None:
                success = self.navigate_to_waypoint_move_base(waypoint)
                if not success:
                    rospy.logwarn("move_base failed. Using simple control for this waypoint.")
                    self.navigate_to_waypoint(waypoint)
            else:
                self.navigate_to_waypoint(waypoint)

            self.current_waypoint_index += 1
            rospy.sleep(2.0)

        rospy.loginfo("\n" + "="*60)
        rospy.loginfo("MISSION COMPLETE! All waypoints reached")
        rospy.loginfo("="*60)
        self.stop_robot()

if __name__ == '__main__':
    try:
        navigator = WaypointNavigatorYAML()
        navigator.run()
    except rospy.ROSInterruptException:
        pass
