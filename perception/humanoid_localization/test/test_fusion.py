import math

import numpy as np

from humanoid_localization.fusion import (FusionConfig, VioFusion, VoAttitudeFusion, invert, matrix_to_quat,
                                          quat_to_matrix, rot_z, transform)


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])


def simulate(fusion, n=200, dt=1/15, odom_offset=None, imu_yaw_bias=0.4):
    """Base walks an arc while the camera head pans; VO sees the rig in an arbitrary frame."""
    odom_offset = odom_offset if odom_offset is not None else transform(rot_z(1.0) @ rot_x(0.3), (5., -2., 1.))
    truth = []
    for k in range(n):
        t = k * dt
        yaw = 0.3 * t
        world_base = transform(rot_z(yaw), (0.2 * math.sin(yaw) / 0.3, 0.2 * (1 - math.cos(yaw)) / 0.3, 0.6))
        head = 0.5 * math.sin(2 * t)  # Pan, so base->rig changes every frame.
        base_rig = transform(rot_z(head) @ rot_x(-0.5), (0.05, 0.0, 0.3))
        world_rig = world_base @ base_rig
        if k == 0:
            odom_world = odom_offset @ invert(world_rig)  # VO frame starts at an arbitrary pose.
        # Game rotation vector: same attitude, yaw relative to power-on (bias).
        imu = rot_z(imu_yaw_bias) @ world_base[:3, :3]
        fusion.add_imu(t, matrix_to_quat(imu))
        fusion.add_vo(t, odom_world @ world_rig, base_rig)
        truth.append(world_base)
    return truth


def test_quaternion_round_trip():
    r = rot_z(2.5) @ rot_x(-1.1)
    assert np.allclose(quat_to_matrix(matrix_to_quat(r)), r)


def test_recovers_pose_with_moving_head_and_imu_yaw_offset():
    fusion = VioFusion(FusionConfig(initial_position=(0.0, 0.0, 0.6), initial_yaw=0.0))
    truth = simulate(fusion)
    assert fusion.accepted == len(truth) - 1
    assert np.allclose(fusion.position, truth[-1][:3, 3], atol=1e-6)
    assert np.allclose(fusion.orientation(), truth[-1][:3, :3], atol=1e-6)


def test_rejects_jump_and_keeps_position():
    fusion = VioFusion(FusionConfig(initial_position=(0.0, 0.0, 0.6)))
    simulate(fusion, n=20)
    before = fusion.position.copy()
    t = 20 / 15
    fusion.add_imu(t, matrix_to_quat(rot_z(0.4)))
    jump = transform(np.eye(3), (50.0, 0.0, 0.0))
    assert fusion.add_vo(t, jump, np.eye(4)) == 'rejected'
    assert np.allclose(fusion.position, before)


def test_waits_for_imu():
    fusion = VioFusion()
    assert fusion.add_vo(0.0, np.eye(4), np.eye(4)) == 'no_imu'
    assert not fusion.initialized


class WithoutImu:
    """Feeds VoAttitudeFusion from simulate(): the IMU samples are discarded."""

    def __init__(self, fusion):
        self.fusion = fusion

    def add_imu(self, stamp_s, quat_wxyz):
        pass

    def add_vo(self, *args):
        return self.fusion.add_vo(*args)


def test_vo_attitude_recovers_pose_with_moving_head():
    # simulate() starts the base level at yaw 0, as VoAttitudeFusion assumes.
    fusion = VoAttitudeFusion(FusionConfig(initial_position=(0.0, 0.0, 0.6), initial_yaw=0.0))
    truth = simulate(WithoutImu(fusion))
    assert fusion.accepted == len(truth) - 1
    assert np.allclose(fusion.position, truth[-1][:3, 3], atol=1e-6)
    assert np.allclose(fusion.orientation(), truth[-1][:3, :3], atol=1e-6)


def test_vo_attitude_applies_initial_heading():
    fusion = VoAttitudeFusion(FusionConfig(initial_position=(1.0, 2.0, 0.6), initial_yaw=math.pi / 2))
    rig = transform(rot_x(-0.5), (0.05, 0.0, 0.3))  # camera tilted down on the base
    odom_offset = transform(rot_z(1.0) @ rot_x(0.3), (5., -2., 1.))
    assert fusion.add_vo(0.0, odom_offset, rig) == 'initialized'
    # The base drives 0.1 m forward along its own x axis.
    forward = odom_offset @ invert(rig) @ transform(np.eye(3), (0.1, 0.0, 0.0)) @ rig
    assert fusion.add_vo(0.1, forward, rig) == 'accepted'
    assert np.allclose(fusion.position, (1.0, 2.1, 0.6), atol=1e-9)  # +x of the base is world +y
    assert np.allclose(fusion.orientation(), rot_z(math.pi / 2), atol=1e-9)


def test_vo_attitude_rejects_jump_and_keeps_position():
    fusion = VoAttitudeFusion(FusionConfig(initial_position=(0.0, 0.0, 0.6)))
    simulate(WithoutImu(fusion), n=20)
    before = fusion.position.copy()
    jump = transform(np.eye(3), (50.0, 0.0, 0.0))
    assert fusion.add_vo(20 / 15, jump, np.eye(4)) == 'rejected'
    assert np.allclose(fusion.position, before)


def test_vo_attitude_reanchors_on_cuvslam_reset_after_gap():
    """After a >0.5s VO gap where cuVSLAM resets its odom origin, attitude & heading stay continuous."""
    fusion = VoAttitudeFusion(FusionConfig(initial_position=(0.0, 0.0, 0.6), initial_yaw=0.0))
    truth = simulate(WithoutImu(fusion), n=30)
    pos_before = fusion.position.copy()
    att_before = fusion.orientation().copy()

    # Simulate a 1.0s dropout during which cuVSLAM resets its odom frame to identity at a tilted head pose.
    rig = transform(rot_x(-0.9), (0.05, 0.0, 0.3))
    t_resume = 30 / 15 + 1.0
    assert fusion.add_vo(t_resume, np.eye(4), rig) == 'restarted'
    assert np.allclose(fusion.position, pos_before, atol=1e-9)
    assert np.allclose(fusion.orientation(), att_before, atol=1e-9)

    # Next step: base moves +0.1 m along its true forward (+x_base) axis in the reset odom frame.
    odom_base_0 = np.eye(4) @ invert(rig)
    odom_rig_1 = odom_base_0 @ transform(np.eye(3), (0.1, 0.0, 0.0)) @ rig
    assert fusion.add_vo(t_resume + 0.1, odom_rig_1, rig) == 'accepted'
    expected_pos = pos_before + att_before @ np.array([0.1, 0.0, 0.0])
    assert np.allclose(fusion.position, expected_pos, atol=1e-6)
    assert np.allclose(fusion.orientation(), att_before, atol=1e-6)


def test_vo_attitude_reanchors_on_servo_brownout_pitch_slam():
    """Stationary base + sudden -62 deg head pitch slam during brownout must not teleport base pose."""
    fusion = VoAttitudeFusion(FusionConfig(initial_position=(0.0, 0.0, 0.6), initial_yaw=0.0))
    rig_before = transform(rot_x(0.0), (0.05, 0.0, 0.2))
    assert fusion.add_vo(0.0, rig_before, rig_before) == 'initialized'
    assert fusion.add_vo(0.05, rig_before, rig_before) == 'accepted'

    # Servo drops torque and head slams -62 deg downward; encoder TF jumps discontinuously.
    rig_after = transform(rot_x(-math.radians(62.0)), (0.05, 0.0, 0.18))
    assert fusion.add_vo(0.10, rig_after, rig_after) == 'restarted'
    assert np.allclose(fusion.position, (0.0, 0.0, 0.6), atol=1e-9)
    assert np.allclose(fusion.orientation(), np.eye(3), atol=1e-9)

    # Also verify explicit force_restart (from /joint_states gap detection).
    assert fusion.add_vo(0.15, rig_after, rig_after, force_restart=True) == 'restarted'
    assert np.allclose(fusion.position, (0.0, 0.0, 0.6), atol=1e-9)


def test_vo_attitude_rejects_stale_tf_angular_spike_and_recovers():
    """A 1-frame 30 deg fake base rotation from stale TF is rejected without poisoning the next frame."""
    fusion = VoAttitudeFusion(FusionConfig(initial_position=(0.0, 0.0, 0.6), initial_yaw=0.0))
    rig = transform(np.eye(3), (0.05, 0.0, 0.2))
    assert fusion.add_vo(0.0, rig, rig) == 'initialized'

    # Camera pitched 30 deg in 33ms, but TF lagged -> fake 30 deg base rotation (> 4 rad/s).
    glitched_odom = transform(rot_x(-math.radians(30.0)), (0.05, 0.0, 0.2))
    assert fusion.add_vo(0.033, glitched_odom, rig) == 'rejected'
    assert np.allclose(fusion.position, (0.0, 0.0, 0.6), atol=1e-9)
    assert np.allclose(fusion.orientation(), np.eye(3), atol=1e-9)

    # Next frame has matching TF and clean 0.01 m base step -> accepted smoothly.
    next_odom = transform(np.eye(3), (0.06, 0.0, 0.2))
    assert fusion.add_vo(0.066, next_odom, rig) == 'accepted'
    assert np.allclose(fusion.position, (0.01, 0.0, 0.6), atol=1e-6)
