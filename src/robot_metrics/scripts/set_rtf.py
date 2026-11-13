#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Set the Gazebo real-time factor at runtime, without touching the world."""
import sys

import rospy
from gazebo_msgs.srv import GetPhysicsProperties, SetPhysicsProperties


def main():
    if len(sys.argv) != 2:
        sys.stderr.write('usage: set_rtf.py <target rtf>\n')
        return 2
    target = float(sys.argv[1])
    if not 0.0 < target <= 10.0:
        sys.stderr.write('rtf out of range: %r\n' % target)
        return 2

    rospy.init_node('set_rtf', anonymous=True)
    rospy.loginfo('waiting for the Gazebo physics services...')
    rospy.wait_for_service('/gazebo/get_physics_properties', timeout=120.0)
    rospy.wait_for_service('/gazebo/set_physics_properties', timeout=120.0)

    lee = rospy.ServiceProxy('/gazebo/get_physics_properties', GetPhysicsProperties)
    pon = rospy.ServiceProxy('/gazebo/set_physics_properties', SetPhysicsProperties)

    p = lee()
    ceiling_before = p.time_step * p.max_update_rate
    new = target / p.time_step

    rospy.loginfo('before: time_step=%.6f s  max_update_rate=%.1f Hz  -> RTF ceiling %.3f',
                  p.time_step, p.max_update_rate, ceiling_before)
    rospy.loginfo('asking: max_update_rate=%.1f Hz  -> RTF ceiling %.3f', new, target)

    r = pon(time_step=p.time_step,
            max_update_rate=new,
            gravity=p.gravity,
            ode_config=p.ode_config)
    if not r.success:
        rospy.logerr('the service refused: %s', r.status_message)
        return 1

    q = lee()
    rospy.loginfo('after : time_step=%.6f s  max_update_rate=%.1f Hz  -> RTF ceiling %.3f',
                  q.time_step, q.max_update_rate, q.time_step * q.max_update_rate)
    rospy.loginfo('solver: %d iterations, w=%.3f (the world declares 100)',
                  q.ode_config.sor_pgs_iters, q.ode_config.sor_pgs_w)
    if abs(q.time_step * q.max_update_rate - target) > 1e-6:
        rospy.logerr('NOT applied: the ceiling is still %.3f', q.time_step * q.max_update_rate)
        return 1
    rospy.loginfo('RTF ceiling set to %.3f', target)
    return 0


if __name__ == '__main__':
    sys.exit(main())
