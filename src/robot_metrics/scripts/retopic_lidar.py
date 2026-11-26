#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Move a model's LiDAR topic aside so the sweep-distortion node can sit in between."""
import argparse
import subprocess
import sys
import xml.etree.ElementTree as ET

RAW_TOPIC = '/velodyne_points_raw'


def find_lidar_sdf(root):
    """Return the first gpu_ray sensor of the SDF."""
    for model in root.iter('model'):
        for link in model.findall('link'):
            for sensor in link.findall('sensor'):
                if sensor.get('type') in ('gpu_ray', 'ray'):
                    return link, sensor
    return None, None


def find_lidar_urdf(root):
    """Return the first gpu_ray sensor in the <gazebo> blocks of a URDF."""
    for gz in root.findall('gazebo'):
        for sensor in gz.findall('sensor'):
            if sensor.get('type') in ('gpu_ray', 'ray'):
                return gz, sensor
    return None, None


def add_twin(parent, sensor, hz, topic):
    twin = ET.fromstring(ET.tostring(sensor))
    twin.set('name', sensor.get('name') + '-twin')
    twin.find('update_rate').text = str(hz)
    for plug in twin.findall('plugin'):
        plug.set('name', plug.get('name') + '_twin')
        plug.find('topicName').text = topic
    parent.append(twin)


def retopic(root, is_urdf, twin=None):
    parent, sensor = find_lidar_urdf(root) if is_urdf else find_lidar_sdf(root)
    if sensor is None:
        return 'the model has no gpu_ray sensor'
    if twin:
        add_twin(parent, sensor, *twin)
    touched = 0
    for plug in sensor.findall('plugin'):
        t = plug.find('topicName')
        if t is not None:
            t.text = RAW_TOPIC
            touched += 1
    if not touched:
        return ('the sensor declares no topicName in any plugin; without it the '
                'distortion node cannot sit in between')
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model', nargs='?',
                    help='model.sdf to convert (differential, tracked)')
    ap.add_argument('--xacro', help='robot xacro to convert (rocker_bogie)')
    ap.add_argument('--xacro-arg', nargs='*', default=[], metavar='n:=v',
                    help='args passed to xacro.  MUST match the ones that build '
                         'robot_description; the xacro defaults differ from '
                         'the launch ones')
    ap.add_argument('--twin', nargs=2, metavar=('HZ', 'TOPIC'),
                    help='also add a copy of the LiDAR at HZ publishing on TOPIC')
    a = ap.parse_args()

    if a.xacro:
        try:
            xml_text = subprocess.check_output(
                ['xacro', a.xacro] + list(a.xacro_arg))
        except (OSError, subprocess.CalledProcessError) as exc:
            sys.stderr.write('xacro failed on %s: %s\n' % (a.xacro, exc))
            return 1
        root = ET.fromstring(xml_text)
        error = retopic(root, True, a.twin)
    elif a.model:
        root = ET.parse(a.model).getroot()
        error = retopic(root, False, a.twin)
    else:
        ap.error('a model.sdf or --xacro is required')
        return 1

    if error:
        sys.stderr.write('%s\n' % error)
        return 1
    sys.stdout.write(ET.tostring(root, encoding='unicode'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
