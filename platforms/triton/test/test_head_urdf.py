"""Verify the re-rooted STS3215 rev_i head URDF kinematics."""
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def _rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def transform(rotation, translation) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = translation
    return out


def test_head_urdf_roots_on_base_link_with_camera_forward():
    urdf = (Path(__file__).resolve().parents[3]
            / 'description/humanoid_leg_description/urdf/human_offset_corrected_with_head.urdf')
    root = ET.parse(urdf).getroot()
    links = {el.attrib['name'] for el in root.findall('link')}
    assert 'base_link' in links
    assert 'world' not in links
    assert {'head_base_link', 'neck_yaw_link', 'neck_pitch_link', 'camera_link', 'head_imu_link'} <= links

    # Verify zero-angle chain base_link -> torso -> head_base_link -> neck_yaw -> neck_pitch -> camera_link
    joints = {j.find('child').attrib['link']: j for j in root.findall('joint')}
    def _rot_x(roll: float) -> np.ndarray:
        c, s = math.cos(roll), math.sin(roll)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

    def _joint_T(child_name):
        j = joints[child_name]
        orig = j.find('origin')
        xyz = [float(v) for v in orig.attrib.get('xyz', '0 0 0').split()]
        r, p, y = [float(v) for v in orig.attrib.get('rpy', '0 0 0').split()]
        assert abs(p) < 1e-6
        return transform(_rot_z(y) @ _rot_x(r), xyz)

    T = np.eye(4)
    for link in ('torso', 'head_base_link', 'neck_yaw_link', 'neck_pitch_link', 'camera_link'):
        T = T @ _joint_T(link)
    # Physical D435 is mounted upside-down (roll = pi about +X forward):
    # camera_link aligns with (+X forward, +Y right, +Z down) relative to base_link.
    np.testing.assert_allclose(T[:3, :3], np.diag([1.0, -1.0, -1.0]), atol=1e-5)
    # D435 left imager should sit slightly forward (+X), slightly left (+Y), and ~0.195 m above base_link (+Z)
    assert 0.03 < T[0, 3] < 0.07
    assert 0.01 < T[1, 3] < 0.03
    assert 0.17 < T[2, 3] < 0.22
