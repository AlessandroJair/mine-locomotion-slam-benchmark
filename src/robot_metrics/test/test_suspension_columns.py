#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Test of the suspension columns.  No ROS, no Gazebo."""
import io
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, 'src/robot_metrics/scripts'))

from metrics_io import (METRIC_COLUMNS, contact_columns,      # noqa: E402
                        csv_header, suspension_columns)

WHEELS = 'Rueda_6_1,Rueda_4_1,Rueda_2_1,Rueda_1_1,Rueda_3_1,Rueda_5_1'.split(',')


def fails(msg):
    print('  FAIL: %s' % msg)
    return 1


def plugin_list():
    p = os.path.join(ROOT, 'src/rocker_bogie/urdf/rocker_bogie.gazebo')
    s = io.open(p, encoding='utf-8').read()
    m = re.search(r'suspension_joint_state_publisher.*?<jointName>(.*?)'
                  r'</jointName>', s, re.S)
    if not m:
        return None
    return [x.strip() for x in m.group(1).split(',') if x.strip()]


def list_of(path):
    s = io.open(os.path.join(ROOT, path), encoding='utf-8').read()
    m = re.search(r'rocker_pivot_left[^"\s]*', s)
    return [x.strip() for x in m.group(0).split(',')] if m else None


def main():
    err = 0

    plugin = plugin_list()
    if not plugin:
        return fails('plugin jointName not found in the .gazebo')
    print('1. Gazebo plugin publishes: %s' % ','.join(plugin))
    for path in ('src/rocker_bogie/launch/waypoint_navigation.launch',
                 'src/robot_metrics/scripts/run_campaign.sh'):
        other = list_of(path)
        if other is None:
            err |= fails('%s declares no joint' % path)
        elif sorted(other) != sorted(plugin):
            err |= fails('%s asks for %s' % (path, ','.join(other)))
        else:
            print('   coincide con %s' % path)

    base = list(METRIC_COLUMNS) + contact_columns(WHEELS)
    cols = base + suspension_columns(plugin)
    h, hb = csv_header(cols), csv_header(base)

    print('2. %d columns, %d suspension ones at the end' % (len(cols), len(plugin)))
    if h[:len(hb)] != hb:
        err |= fails('the suspension columns moved the earlier ones')
    expected = ['suspension_%s[rad]' % j for j in plugin]
    if h[len(hb):] != expected:
        err |= fails('unexpected names: %s' % h[len(hb):])
    if len(cols) != len(METRIC_COLUMNS) + 2 * len(WHEELS) + len(plugin):
        err |= fails('the column count does not add up')

    gaz = io.open(os.path.join(
        ROOT, 'src/rocker_bogie/urdf/rocker_bogie.gazebo'),
        encoding='utf-8').read()
    block = gaz[gaz.index('suspension_joint_state_publisher'):]
    block = block[:block.index('</plugin>')]
    block = re.sub(r'<!--.*?-->', '', block, flags=re.S)
    if '<topicName>' in block:
        err |= fails('the plugin declares <topicName>, which is NOT read: the topic '
                     'is always <robotNamespace>/joint_states')
    else:
        print('3. the .gazebo declares no <topicName> (good: it is inert)')

    for path, mark in (
            ('src/robot_metrics/launch/metrics_logger.launch',
             'suspension_topic'),
            ('src/robot_metrics/scripts/metrics_logger.py',
             "'~suspension_topic'")):
        t = io.open(os.path.join(ROOT, path), encoding='utf-8').read()
        i = t.index(mark)
        segment = t[i:i + 240]
        if '/joint_states' not in segment or 'suspension_joint_states' in segment:
            err |= fails('%s does not point to <ns>/joint_states' % path)
        else:
            print('   %s points to <ns>/joint_states' % path)

    print('4. without joints: %d columns' % len(hb))
    if csv_header(base + suspension_columns([])) != hb:
        err |= fails('a platform without suspension sees its CSV changed')

    print('\n%s' % ('ALL OK' if not err else 'FAILURES'))
    return err


if __name__ == '__main__':
    sys.exit(main())
