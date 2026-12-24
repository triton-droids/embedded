"""Exercise real ROS message decoding, TF rejection and the command watchdog."""
import time

import cv2
import numpy as np
import pytest
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import CameraInfo
from humanoid_ball_chase.vision_node import BallChaseVision
from rclpy._rclpy_pybind11 import RCLError
from unittest.mock import Mock
from itertools import chain, repeat


@pytest.fixture
def node():
    rclpy.init(args=['--ros-args','-p','detector:=orange_test','-p','world_model:=false'])
    n=BallChaseVision()
    yield n
    n.destroy_node()
    rclpy.shutdown()


def frame(node):
    rgb=np.zeros((120,160,3),np.uint8)
    cv2.circle(rgb,(80,60),18,(255,100,0),-1)
    bridge=CvBridge()
    color=bridge.cv2_to_imgmsg(rgb,encoding='rgb8')
    depth=bridge.cv2_to_imgmsg(np.full((120,160),2000,np.uint16),encoding='16UC1')
    info=CameraInfo();info.width=160;info.height=120
    info.k=[100.,0.,79.5,0.,100.,59.5,0.,0.,1.]
    for msg in (color,depth,info):
        msg.header.stamp=node.get_clock().now().to_msg() if msg is color else color.header.stamp
        msg.header.frame_id='camera_color_optical_frame'
    t=TransformStamped();t.header.stamp=color.header.stamp;t.header.frame_id='base_link'
    t.child_frame_id=color.header.frame_id
    # optical z -> base x, optical x -> -base y, optical y -> -base z.
    t.transform.rotation.x=-.5;t.transform.rotation.y=.5
    t.transform.rotation.z=-.5;t.transform.rotation.w=.5
    node._tf_buffer.set_transform(t,'test')
    return color,depth,info


def test_actual_messages_track_then_loss_and_stale_stop(node):
    color,depth,info=frame(node)
    node._process_frame(color,depth,info)
    assert node._valid
    assert node._target.vx>0
    node._control_tick()
    # Receipt watchdog uses monotonic time independently of source ROS time.
    from dataclasses import replace
    node._target=replace(node._target,receipt_monotonic=time.monotonic()-1)
    node._control_tick()
    assert not node._valid
    color,depth,info=frame(node)
    node._process_frame(color,depth,info)
    assert node._valid
    color.data=bytes(len(color.data))
    node._process_frame(color,depth,info)
    assert not node._valid


def test_command_publish_failure_latches_zero_even_after_new_detection(node):
    color, depth, info = frame(node)
    node._process_frame(color, depth, info)
    assert node._valid
    node._command_publisher = Mock()
    node._command_publisher.publish.side_effect = chain([RCLError('injected')], repeat(None))
    node._control_tick()
    assert not node._valid
    color, depth, info = frame(node)
    node._process_frame(color, depth, info)
    node._control_tick()
    command = node._command_publisher.publish.call_args.args[0]
    assert command.twist.linear.x == 0
    assert command.twist.angular.z == 0


def test_frame_mismatch_and_missing_tf_cannot_keep_previous_target(node):
    color,depth,info=frame(node)
    node._process_frame(color,depth,info);assert node._valid
    depth.header.frame_id='wrong_frame'
    node._process_frame(color,depth,info);assert not node._valid
    color,depth,info=frame(node)
    for m in (color,depth,info):m.header.frame_id='unknown_camera'
    node._process_frame(color,depth,info);assert not node._valid


def test_future_and_old_source_images_rejected(node):
    for seconds in (-2,2):
        color,depth,info=frame(node)
        color.header.stamp.sec+=seconds
        depth.header.stamp=color.header.stamp;info.header.stamp=color.header.stamp
        node._process_frame(color,depth,info)
        assert not node._valid


def test_inference_discards_intermediate_frames_without_blocking_watchdog(node):
    import threading
    entered=threading.Event();release=threading.Event();done=threading.Event()
    processed=[]
    def slow_frame(color,depth,info,receipt=None):
        processed.append(color)
        if color==1:
            entered.set();release.wait(1)
        if color==3:done.set()
    node._process_frame=slow_frame
    node._on_frame(1,None,None)
    assert entered.wait(1)
    node._on_frame(2,None,None)
    node._on_frame(3,None,None)
    node._control_tick()  # Still runs while inference is blocked.
    release.set()
    assert done.wait(1)
    assert processed==[1,3]


def test_confidence_describes_accepted_frame_while_next_inference_is_running(node):
    from humanoid_ball_chase import core
    class Detector:
        last_confidence=.91
        detect=staticmethod(core.detect_ball)
    node._detector=Detector()
    node._process_frame(*frame(node))
    assert node._valid
    node._detector.last_confidence=0.0  # Next inference has not finished yet.
    status=node._status_locked(node.get_clock().now().nanoseconds*1e-9,time.monotonic(),.2,0.)
    assert status['detection_confidence']==.91


def test_cpu_budget_accepts_bounded_latency_and_still_expires(node):
    from humanoid_ball_chase.vision_node import _FrameRejected
    node.TARGET_TIMEOUT_S=1.0
    now=node.get_clock().now().nanoseconds*1e-9
    node._check_timing(now-.5,time.monotonic())
    with pytest.raises(_FrameRejected):node._check_timing(now-1.1,time.monotonic())
    with pytest.raises(_FrameRejected):node._check_timing(now,time.monotonic()-1.1)


# ----------------------------------------------------------------- world model
@pytest.fixture
def wm_node():
    rclpy.init(args=['--ros-args','-p','detector:=orange_test'])
    n=BallChaseVision()
    t=TransformStamped();t.header.frame_id='odom';t.child_frame_id='base_link'
    t.transform.translation.x=0.3;t.transform.rotation.w=1.0
    n._tf_buffer.set_transform_static(t,'test')
    yield n
    n.destroy_node()
    rclpy.shutdown()


def blank(color):
    color.data=bytes(len(color.data))
    return color


def test_world_model_confirms_then_coasts_through_misses(wm_node):
    n=wm_node
    assert n.world_model
    n._process_frame(*frame(n))
    assert n._tracker.status==0  # tentative: one sighting does not drive
    vx,wz,chase,_=n._world_command(n._tracker.peek(n.get_clock().now().nanoseconds*1e-9),
                                   n.get_clock().now().nanoseconds*1e-9)
    assert chase.mode=='none' and vx==0
    for _ in range(4):  # 6 Hz spacing so the velocity estimate settles
        time.sleep(1/6)
        n._process_frame(*frame(n))
    assert n._tracker.status==1
    out=n._tracker.peek(n._tracker.kf.t)
    # Depth 2.0 m hits the front surface; the center is 2.1 m ahead, plus odom offset 0.3.
    assert out.x[:2]==pytest.approx([2.4,0.0],abs=0.02)
    now=n._tracker.kf.t
    vx,wz,chase,reason=n._world_command(out,now)
    assert reason=='ok' and chase.mode=='tracking' and vx>0 and abs(wz)<0.05

    n._head_publisher=Mock()
    n._command_publisher=Mock()
    color,depth,info=frame(n)
    n._process_frame(blank(color),depth,info)
    assert not n._valid
    n._command_publisher.publish.assert_not_called()  # a miss does not stop at once
    assert n._tracker.status==2
    head=n._head_publisher.publish.call_args.args[0]  # head aims at the prediction
    # Prediction is the ball center one radius above the floor; this test camera sits on the floor.
    assert head.point.x==pytest.approx(80.0,abs=1.0)
    assert head.point.y==pytest.approx(59.5-100*0.1/2.1,abs=1.0)

    t=n._tracker.kf.t+1.0
    vx_c,_,chase,_=n._world_command(n._tracker.peek(t),t)
    assert chase.mode=='coasting' and 0<vx_c<vx
    t=n._tracker.kf.t+5.0
    assert n._tracker.peek(t).status==3
    assert n._world_command(n._tracker.peek(t),t)[:2]==(0.0,0.0)


@pytest.mark.parametrize('step_s', [1478.0, -1478.0])
def test_ball_is_found_again_after_the_system_clock_is_set(wm_node, step_s):
    """The K1's camera goes on stamping images with the old time after the clock was set."""
    from humanoid_ball_chase.clock_step import ClockStep
    n = wm_node
    shift = [-step_s]  # The clock as it was before being set to the present time.
    n._clock_step = ClockStep(lambda: time.time() + shift[0], time.monotonic)

    def camera_frame(behind_s):
        msgs = frame(n)
        stamp = msgs[0].header.stamp
        stamp.sec -= int(behind_s)
        for msg in msgs:
            msg.header.stamp = stamp
        return msgs

    n._control_tick()
    n._process_frame(*camera_frame(0))
    assert n._valid
    n._process_frame(*camera_frame(step_s))  # Old for no known reason.
    assert not n._valid
    n._process_frame(*camera_frame(0))
    assert n._valid

    shift[0] = 0.0
    n._control_tick()
    assert not n._valid and n._reason == 'system_clock_set'
    for _ in range(5):  # The camera has not followed yet.
        time.sleep(1/6)
        n._process_frame(*camera_frame(step_s))
        assert n._valid, n._reason
    assert n._tracker.status == 1
    n._control_tick()
    assert n._valid and 0.0 <= n.get_clock().now().nanoseconds*1e-9 - n._target.stamp_sec < 0.35

    n._process_frame(*camera_frame(0))       # Now it has.
    assert n._valid
    n._process_frame(*camera_frame(step_s))  # So the old time is old again.
    assert not n._valid


@pytest.mark.parametrize('fixture', ['node', 'wm_node'])
def test_camera_stall_stops_before_target_timeout_and_coasting(fixture, request):
    n=request.getfixturevalue(fixture)
    n.TARGET_TIMEOUT_S=2.0  # the K1 profile
    for _ in range(3):
        n._process_frame(*frame(n))
        time.sleep(0.05)
    n._command_publisher=Mock()
    def forward():
        n._control_tick()
        return n._command_publisher.publish.call_args.args[0].twist.linear.x
    n._last_image_rx=time.monotonic()
    assert forward()>0
    n._last_image_rx=time.monotonic()-0.6
    assert forward()==0
    n._last_image_rx=time.monotonic()  # frames are back
    n._process_frame(*frame(n))
    assert forward()>0


def test_world_model_status_and_missing_odom_tf(wm_node):
    n=wm_node
    for _ in range(2):
        n._process_frame(*frame(n))
    n._control_tick()
    n.odom_frame='odom_missing'
    n._process_frame(*frame(n))  # no odom TF: rejected, nothing chased
    assert not n._valid
    n._command_publisher=Mock()
    n._control_tick()
    command=n._command_publisher.publish.call_args.args[0]
    assert command.twist.linear.x==0 and command.twist.angular.z==0
    status=n._status_locked(0.0,time.monotonic(),0.,0.)
    assert 'world_model' not in status  # added by the timer only


def test_shooting_plan_uses_gravity_aligned_frame(node):
    from humanoid_ball_chase.kick import KickDecision
    node.shoot_enabled = node.kick_enabled = True
    node._kick.state = 'approach'
    node._kick_decision = Mock(return_value=KickDecision(True))
    node._lookup_transform = Mock(return_value=(np.eye(3),np.zeros(3)))
    node._world_command(None,1.)
    node._lookup_transform.assert_called_once_with('base_footprint',node.odom_frame,None,'odom_tf')


def test_world_hit_inflates_covariance_under_imu_ego_motion(wm_node):
    from sensor_msgs.msg import Imu

    n = wm_node
    captured = []
    orig_step = n._tracker.step

    def spy_step(t, meas):
        captured.append(meas)
        return orig_step(t, meas)

    n._tracker.step = spy_step
    n._process_frame(*frame(n))
    still_cov = captured[-1][0].R.copy()

    imu = Imu()
    imu.angular_velocity.z = 2.0
    n._on_imu(imu)
    n._process_frame(*frame(n))
    spin_cov = captured[-1][0].R.copy()

    assert spin_cov[0, 0] > still_cov[0, 0] * 1.5
    assert spin_cov[1, 1] > still_cov[1, 1] * 1.5


def test_world_miss_leads_head_target_along_ball_velocity(wm_node):
    n = wm_node
    n._head_publisher = Mock()
    for _ in range(2):
        n._process_frame(*frame(n))
    # Inject lateral (+y in odom = left of camera, -x in optical) ball velocity and force a miss.
    n._tracker.kf.x[2:] = [0.0, 2.0]
    color, depth, info = frame(n)
    color.data = bytes(len(color.data))  # no ball -> miss
    n._head_lead_s = 0.0
    n._process_frame(color, depth, info)
    u_zero_lead = n._head_publisher.publish.call_args.args[0].point.x

    n._head_lead_s = 0.25
    color2, depth2, info2 = frame(n)
    color2.data = bytes(len(color2.data))
    n._process_frame(color2, depth2, info2)
    u_with_lead = n._head_publisher.publish.call_args.args[0].point.x
    # Moving left (+y_odom -> -x_optical) shifts predicted pixel further left (smaller u).
    assert u_with_lead < u_zero_lead - 5.0


def test_optional_depth_rgb_only_monocular_fallback():
    rclpy.init(args=[
        '--ros-args', '-p', 'detector:=orange_test',
        '-p', 'world_model:=false', '-p', 'require_depth:=false',
    ])
    try:
        n = BallChaseVision()

        class MonoOnlyDetector:
            last_confidence = 0.88
            last_depth_is_center = True

            @staticmethod
            def detect(rgb, depth_m, k, **_kwargs):
                assert depth_m is None
                return (80.0, 60.0, 0.0, 0.0, 2.0)

        n._detector = MonoOnlyDetector()
        color, _depth, info = frame(n)
        n._process_frame(color, None, info)
        assert n._valid
        assert n._target.vx > 0
        n.destroy_node()
    finally:
        if rclpy.ok():
            rclpy.shutdown()


def test_restamp_image_to_local_clock_accepts_skewed_stamp():
    rclpy.init(args=[
        '--ros-args', '-p', 'detector:=orange_test',
        '-p', 'world_model:=false', '-p', 'restamp_image_to_local_clock:=true',
    ])
    try:
        n = BallChaseVision()
        color, depth, info = frame(n)
        # Simulate 10s cross-board clock skew on Booster camera stream.
        color.header.stamp.sec -= 10
        depth.header.stamp = color.header.stamp
        info.header.stamp = color.header.stamp
        # Provide static camera TF so restamped lookup succeeds cleanly.
        t = TransformStamped()
        t.header.frame_id = 'base_link'
        t.child_frame_id = color.header.frame_id
        t.transform.rotation.x = -0.5
        t.transform.rotation.y = 0.5
        t.transform.rotation.z = -0.5
        t.transform.rotation.w = 0.5
        n._tf_buffer.set_transform_static(t, 'test')
        n._process_frame(color, depth, info)
        assert n._valid
        assert n._target.vx > 0
        n.destroy_node()
    finally:
        if rclpy.ok():
            rclpy.shutdown()


@pytest.mark.parametrize('restamp', [False, True])
def test_camera_pose_when_the_image_was_taken(node, restamp):
    """The head turned after the image: only a restamped image takes the newer pose."""
    node._restamp_image = restamp
    now = node.get_clock().now().nanoseconds
    for age_s, x in ((0.6, 1.0), (0.4, 1.0), (0.1, 3.0), (0.0, 3.0)):
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = node.base_frame, 'cam_moving'
        t.header.stamp.sec, t.header.stamp.nanosec = divmod(now - int(age_s * 1e9), 10**9)
        t.transform.translation.x, t.transform.rotation.w = x, 1.0
        node._tf_buffer.set_transform(t, 'test')
    stamp = type(t.header.stamp)()
    stamp.sec, stamp.nanosec = divmod(now - int(0.5e9), 10**9)
    _, position = node._lookup_camera_transform('cam_moving', stamp)
    assert position[0] == pytest.approx(3.0 if restamp else 1.0)


@pytest.mark.parametrize('lag_s,max_lag_s,used', [
    (0.2, 0.3, True), (0.2, 0.0, False), (0.6, 0.3, False), (-0.2, 0.3, False)])
def test_late_odom_transform(wm_node, lag_s, max_lag_s, used):
    """A slightly late odom TF is used when allowed; the head is aimed either way."""
    from humanoid_ball_chase.vision_node import _FrameRejected
    n = wm_node
    n.TF_TIMEOUT_S = 0.01
    n._odom_tf_max_lag_s = max_lag_s
    n.odom_frame = 'odom_live'
    now = n.get_clock().now()
    t = TransformStamped()
    t.header.frame_id, t.child_frame_id = 'odom_live', 'cam_live'
    t.header.stamp.sec, t.header.stamp.nanosec = divmod(now.nanoseconds - int(lag_s*1e9), 10**9)
    t.transform.translation.x, t.transform.rotation.w = 0.5, 1.0
    n._tf_buffer.set_transform(t, 'test')
    n._head_publisher = Mock()
    hit = lambda: n._world_hit(now.nanoseconds*1e-9, 'cam_live', now.to_msg(), (0., 0., 2.), 80., 60.)
    if used:
        hit()
        assert n._tracker.kf is not None
    else:
        with pytest.raises(_FrameRejected):
            hit()
    n._head_publisher.publish.assert_called_once()


def test_sensor_thread_fills_tf_and_imu_without_the_node_executor():
    """Nothing spins the vision node here: /tf, /tf_static and the IMU come from the thread."""
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from rclpy.serialization import serialize_message
    from rclpy.time import Time
    from sensor_msgs.msg import Imu
    from tf2_msgs.msg import TFMessage
    from humanoid_ball_chase.sensor_thread import SensorThread, only_ignored

    def transform(parent, child, x):
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = parent, child
        t.header.stamp.sec = 5
        t.transform.translation.x, t.transform.rotation.w = x, 1.0
        return t

    rclpy.init(args=['--ros-args', '-p', 'detector:=orange_test', '-p', 'sensor_thread:=true',
                     '-p', 'tf_ignored_frames:=leaf_a, leaf_b', '-p', 'imu_topic:=/imu_thread_test'])
    n = BallChaseVision()
    sender = rclpy.create_node('sensor_thread_sender', use_global_arguments=False)
    try:
        thread = n._sensor_thread
        assert isinstance(thread, SensorThread) and n._tf_listener is None
        for frames, dropped in ((['leaf_a'], True), (['leaf_a', 'leaf_b'], True),
                                (['leaf_a', 'base_link'], False), (['leaf_ab'], False), ([], False)):
            msg = TFMessage(transforms=[transform('parent', f, 1.0) for f in frames])
            assert only_ignored(serialize_message(msg), thread._ignored) == dropped, frames
        tf_pub = sender.create_publisher(TFMessage, '/tf', 10)
        static_pub = sender.create_publisher(
            TFMessage, '/tf_static', QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        imu_pub = sender.create_publisher(Imu, '/imu_thread_test', 10)
        static_pub.publish(TFMessage(transforms=[transform('base_link', 'cam', 2.0)]))
        imu = Imu()
        imu.angular_velocity.z = 1.5
        end = time.monotonic() + 5.0
        ready = lambda: (n._tf_buffer.can_transform('odom', 'cam', Time())
                         and n._current_angular_speed() == pytest.approx(1.5))
        while not ready() and time.monotonic() < end:
            tf_pub.publish(TFMessage(transforms=[transform('odom', 'base_link', 1.0)]))
            tf_pub.publish(TFMessage(transforms=[transform('base_link', 'leaf_a', 1.0)]))
            imu_pub.publish(imu)
            time.sleep(0.02)
        assert ready()
        found = n._tf_buffer.lookup_transform('odom', 'cam', Time())
        assert found.transform.translation.x == pytest.approx(3.0)
        assert not n._tf_buffer.can_transform('odom', 'leaf_a', Time())
    finally:
        sender.destroy_node()
        n.destroy_node()
        rclpy.shutdown()


def test_camera_is_polled_at_the_detection_rate_and_its_watchdog_kept():
    """The worker takes the newest image; a slow detection is no stall, a silent camera is."""
    import threading

    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    rclpy.init(args=['--ros-args', '-p', 'detector:=orange_test', '-p', 'sensor_thread:=true',
                     '-p', 'require_depth:=false', '-p', 'world_model:=false',
                     '-p', 'max_detection_rate_hz:=5.0', '-p', 'rgb_topic:=/poll/rgb',
                     '-p', 'camera_info_topic:=/poll/info', '-p', 'depth_topic:=/poll/depth',
                     '-p', 'depth_camera_info_topic:=/poll/depth_info'])
    n = BallChaseVision()
    sender = rclpy.create_node('camera_sender', use_global_arguments=False)
    stop, seen, delay = threading.Event(), [], [0.0]

    def process(color, depth, info, receipt=None):
        age = n.get_clock().now().nanoseconds - n._stamp_ns(color.header.stamp)
        seen.append((time.monotonic(), age * 1e-9, depth is not None))
        time.sleep(delay[0])

    n._process_frame = process
    color, depth, info = frame(n)
    pubs = [(sender.create_publisher(kind, topic, qos_profile_sensor_data), msg) for kind, topic, msg in (
        (Image, '/poll/rgb', color), (CameraInfo, '/poll/info', info), (Image, '/poll/depth', depth),
        (CameraInfo, '/poll/depth_info', info))]

    def camera():
        while not stop.wait(1 / 30):
            stamp = sender.get_clock().now().to_msg()
            for pub, msg in reversed(pubs):
                msg.header.stamp = stamp
                pub.publish(msg)

    stalled = lambda: time.monotonic() - n._last_image_rx > n._image_timeout
    thread = threading.Thread(target=camera)
    thread.start()
    try:
        time.sleep(0.7)
        seen.clear()
        time.sleep(1.5)
        assert 6 <= len(seen) <= 9
        assert np.median([age for _, age, _ in seen]) < 0.08
        assert all(with_depth for *_, with_depth in seen)
        delay[0] = 1.2
        time.sleep(0.3)
        for _ in range(16):
            assert not stalled()
            time.sleep(0.05)
        delay[0] = 0.0
        stop.set()
        thread.join()
        time.sleep(0.7)
        assert stalled()
    finally:
        stop.set()
        thread.join()
        sender.destroy_node()
        n.destroy_node()
        rclpy.shutdown()
