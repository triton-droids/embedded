"""Leg odometry stance-foot anchoring with stubbed kinematics."""
import math

import numpy as np
import pytest

from humanoid_localization.leg_odometry import (LegOdometry, body_from_base,
                                                matrix_to_quat_xyzw, quat_xyzw_to_matrix)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


class StubOdometry(LegOdometry):
    """Feet given directly (world axes, relative to the base): no Pinocchio needed."""

    def __init__(self, **kw):
        self.robot = None
        self.body_from_base = body_from_base('positive_y')
        self.imu_to_body = np.eye(3)
        self.margin = 0.01
        self.reset()

    def feet(self, joint_positions, world_from_body):
        return joint_positions  # the test passes the feet dict here


def test_quaternion_round_trip():
    R = rot_z(2.0) @ np.array([[1, 0, 0], [0, math.cos(.3), -math.sin(.3)], [0, math.sin(.3), math.cos(.3)]])
    assert quat_xyzw_to_matrix(matrix_to_quat_xyzw(R)) == pytest.approx(R)
    with pytest.raises(ValueError):
        quat_xyzw_to_matrix([0, 0, 0, 0])


def test_stance_anchor_moves_the_base_by_the_step_length():
    """Body forward is +y (positive_y). Each step the swing foot lands 0.1 m ahead of the stance foot."""
    odo = StubOdometry()
    up = (0, 0, 0, 1)
    h = -0.6
    # Start: both feet down, left slightly lower -> left is stance.
    est = odo.update({'left_foot': np.array([-0.1, 0.0, h]), 'right_foot': np.array([0.1, 0.0, h + 0.005])}, up)
    assert est.stance == 'left_foot' and est.odom_from_base[:3, 3] == pytest.approx([0, 0, 0.6])
    # Base moves 0.05 m forward over the stance foot; right swings to 0.1 m ahead and lands lower.
    est = odo.update({'left_foot': np.array([-0.1, -0.05, h]), 'right_foot': np.array([0.1, 0.05, h + 0.04])}, up)
    assert est.stance == 'left_foot'
    assert est.odom_from_base[:2, 3] == pytest.approx([0.05, 0.0])  # odom x = robot forward
    est = odo.update({'left_foot': np.array([-0.1, -0.05, h + 0.02]), 'right_foot': np.array([0.1, 0.05, h])}, up)
    assert est.stance == 'right_foot' and est.switches == 1
    # Base moves on over the right foot: total progress 0.1 m.
    est = odo.update({'left_foot': np.array([-0.1, -0.1, h + 0.04]), 'right_foot': np.array([0.1, 0.0, h])}, up)
    assert est.odom_from_base[:2, 3] == pytest.approx([0.1, 0.0])
    assert est.odom_from_footprint[2, 3] == 0.0 and est.footprint_from_base[2, 3] == pytest.approx(0.6)


def test_hysteresis_keeps_the_stance_in_double_support():
    odo = StubOdometry()
    up = (0, 0, 0, 1)
    odo.update({'left_foot': np.array([-0.1, 0, -0.6]), 'right_foot': np.array([0.1, 0, -0.598])}, up)
    for dz in (0.004, -0.004, 0.009, -0.009):  # within the 1 cm margin
        est = odo.update({'left_foot': np.array([-0.1, 0, -0.6]), 'right_foot': np.array([0.1, 0, -0.6 + dz])}, up)
        assert est.stance == 'left_foot' and est.switches == 0


def test_odom_starts_at_the_first_footprint_and_follows_imu_yaw():
    odo = StubOdometry()
    yaw0 = 0.7
    q0 = matrix_to_quat_xyzw(rot_z(yaw0))
    feet = {'left_foot': np.array([0.0, 0.0, -0.6]), 'right_foot': np.array([0.2, 0.0, -0.59])}
    est = odo.update(feet, q0)
    assert est.odom_from_footprint == pytest.approx(np.eye(4))  # IMU yaw at start is odom's zero
    est = odo.update(feet, matrix_to_quat_xyzw(rot_z(yaw0 + 0.3)))
    assert math.atan2(est.odom_from_footprint[1, 0], est.odom_from_footprint[0, 0]) == pytest.approx(0.3)



def test_given_stance_overrides_foot_heights():
    """The walking controller's stance foot wins even when the swing foot is barely higher."""
    odo = StubOdometry()
    up = (0, 0, 0, 1)
    feet = {'left_foot': np.array([-0.1, 0.0, -0.6]), 'right_foot': np.array([0.1, 0.1, -0.598])}
    assert odo.update(feet, up, 'left_foot').stance == 'left_foot'
    est = odo.update(feet, up, 'right_foot')  # within the height margin, but the controller says so
    assert est.stance == 'right_foot' and est.switches == 1
    with pytest.raises(ValueError):
        odo.update(feet, up, 'hand')
