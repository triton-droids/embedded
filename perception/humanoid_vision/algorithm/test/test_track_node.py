"""Verify visual tracking with synthetic measurements on isolated ROS domain 71.

Source ROS and the tracker install, then run with /usr/bin/python3. ``--launch``
exercises the unified launch with camera, detector, and Agent disabled. Commands
are remapped to /track_test/command; no physical servo command topic is used.
The final plant simulation checks pixel centering with an ideal instantaneous
servo, not real actuator dynamics, transport latency, backlash, or camera noise.
"""
import math
import os
import subprocess
import sys
import time

os.environ['ROS_DOMAIN_ID'] = '71'

import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Imu
from std_msgs.msg import Float32


def verify_vor_and_off_image(node):
    """Verify IMU VOR stabilization feedforward, IMU expiry fallback, and off-image aiming."""
    import signal

    cmd = [
        'ros2', 'run', 'humanoid_vision', 'track_node', '--ros-args',
        '-p', 'axis:=yaw',
        '-p', 'target_topic:=/track_vor/center',
        '-p', 'camera_info_topic:=/track_vor/info',
        '-p', 'command_topic:=/track_vor/command',
        '-p', 'imu_topic:=/track_vor/imu',
        '-p', 'allow_off_image:=true',
        '-p', 'vor_gain:=1.0',
        '-p', 'imu_timeout_s:=0.15',
        '-p', 'min_angle_rad:=-0.6', '-p', 'max_angle_rad:=0.6',
        '-p', 'max_speed_rad_s:=0.8', '-p', 'max_accel_rad_s2:=4.0',
    ]
    proc = subprocess.Popen(cmd, start_new_session=True)
    centers = node.create_publisher(PointStamped, '/track_vor/center', qos_profile_sensor_data)
    infos = node.create_publisher(CameraInfo, '/track_vor/info', qos_profile_sensor_data)
    imus = node.create_publisher(Imu, '/track_vor/imu', qos_profile_sensor_data)
    received = []
    sub = node.create_subscription(Float32, '/track_vor/command',
                                   lambda msg: received.append((time.monotonic(), msg.data)), 100)
    info = CameraInfo()
    info.header.frame_id = 'camera_color_optical_frame'
    info.width, info.height = 640, 480
    info.k = [500., 0., 320., 0., 500., 240., 0., 0., 1.]

    def step(seconds, pixel, omega_z=None):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            stamp = node.get_clock().now().to_msg()
            info.header.stamp = stamp
            infos.publish(info)
            point = PointStamped()
            point.header.frame_id = info.header.frame_id
            point.header.stamp = stamp
            point.point.x, point.point.y = pixel
            centers.publish(point)
            if omega_z is not None:
                imu = Imu()
                imu.header.stamp = stamp
                imu.angular_velocity.z = omega_z
                imus.publish(imu)
            rclpy.spin_once(node, timeout_sec=0.01)
            time.sleep(0.01)

    try:
        deadline = time.monotonic() + 10
        while centers.get_subscription_count() == 0 or imus.get_subscription_count() == 0:
            if proc.poll() is not None or time.monotonic() > deadline:
                raise AssertionError('VOR tracker did not start')
            rclpy.spin_once(node, timeout_sec=0.1)
        # Centered target + body rotating left (+0.5 rad/s): VOR counters rightward (-angle).
        step(0.6, (320., 240.), omega_z=0.5)
        assert len(received) > 10, 'no VOR commands published'
        after_vor = received[-1][1]
        assert after_vor < -0.15, f'VOR failed to counter +z rotation (angle={after_vor:.3f})'
        # Stop IMU -> after imu_timeout_s, head stops drifting while still holding centered target.
        step(0.35, (320., 240.), omega_z=None)
        held = received[-1][1]
        step(0.3, (320., 240.), omega_z=None)
        assert abs(received[-1][1] - held) < 1e-4, 'stale IMU kept driving VOR'
        # Off-image left target (u = -200) must drive yaw positively (leftward).
        step(0.6, (-200., 240.), omega_z=None)
        assert received[-1][1] > held + 0.15, 'allow_off_image failed to drive toward off-image target'
        print(f'PASS: VOR counter-rotation (angle={after_vor:.3f}), IMU timeout hold, '
              f'and off-image coasting aiming (angle={received[-1][1]:.3f})')
    finally:
        os.killpg(proc.pid, signal.SIGINT)
        proc.wait(timeout=10)
        node.destroy_subscription(sub)
        node.destroy_publisher(centers)
        node.destroy_publisher(infos)
        node.destroy_publisher(imus)


def verify_pitch_vor_yaw_projection(node):
    """Verify pitch VOR projects body gyro (wx, wy) onto the yawed pitch axis wx*cos(psi)+wy*sin(psi)."""
    import signal

    cmd = [
        'ros2', 'run', 'humanoid_vision', 'track_node', '--ros-args',
        '-p', 'axis:=pitch',
        '-p', 'direction:=1.0',
        '-p', 'target_topic:=/track_pvor/center',
        '-p', 'camera_info_topic:=/track_pvor/info',
        '-p', 'command_topic:=/track_pvor/command',
        '-p', 'imu_topic:=/track_pvor/imu',
        '-p', 'yaw_angle_topic:=/track_pvor/yaw',
        '-p', 'vor_gain:=1.0',
        '-p', 'min_angle_rad:=-1.0', '-p', 'max_angle_rad:=0.75',
        '-p', 'max_speed_rad_s:=1.0', '-p', 'max_accel_rad_s2:=5.0',
    ]
    proc = subprocess.Popen(cmd, start_new_session=True)
    centers = node.create_publisher(PointStamped, '/track_pvor/center', qos_profile_sensor_data)
    infos = node.create_publisher(CameraInfo, '/track_pvor/info', qos_profile_sensor_data)
    imus = node.create_publisher(Imu, '/track_pvor/imu', qos_profile_sensor_data)
    yaws = node.create_publisher(Float32, '/track_pvor/yaw', 2)
    received = []
    sub = node.create_subscription(Float32, '/track_pvor/command',
                                   lambda msg: received.append((time.monotonic(), msg.data)), 100)
    info = CameraInfo()
    info.header.frame_id = 'camera_color_optical_frame'
    info.width, info.height = 640, 480
    info.k = [500., 0., 320., 0., 500., 240., 0., 0., 1.]

    def step(seconds, wx, wy, yaw_rad):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            stamp = node.get_clock().now().to_msg()
            info.header.stamp = stamp
            infos.publish(info)
            point = PointStamped()
            point.header.frame_id = info.header.frame_id
            point.header.stamp = stamp
            point.point.x, point.point.y = 320., 240.
            centers.publish(point)
            yaws.publish(Float32(data=float(yaw_rad)))
            imu = Imu()
            imu.header.stamp = stamp
            imu.angular_velocity.x = float(wx)
            imu.angular_velocity.y = float(wy)
            imus.publish(imu)
            rclpy.spin_once(node, timeout_sec=0.01)
            time.sleep(0.01)

    try:
        deadline = time.monotonic() + 10
        while (centers.get_subscription_count() == 0 or infos.get_subscription_count() == 0
               or imus.get_subscription_count() == 0 or yaws.get_subscription_count() == 0):
            if proc.poll() is not None or time.monotonic() > deadline:
                raise AssertionError('Pitch VOR tracker did not start')
            rclpy.spin_once(node, timeout_sec=0.1)
        # At yaw = +pi/2 (looking left), pure body pitch wx=-0.5 should project to ~0 on camera pitch.
        step(0.7, wx=-0.5, wy=0.0, yaw_rad=0.5 * math.pi)
        assert len(received) > 10, f'too few pitch VOR commands published ({len(received)})'
        at_90_wx = received[-1][1]
        assert abs(at_90_wx) < 0.03, f'wx leaked into pitch at yaw=90deg (angle={at_90_wx:.3f})'
        # At yaw = +pi/2, body roll left (wy=-0.5) pitches camera down -> VOR must pitch up (-angle).
        step(0.6, wx=0.0, wy=-0.5, yaw_rad=0.5 * math.pi)
        at_90_wy = received[-1][1]
        assert at_90_wy < at_90_wx - 0.15, f'wy failed to counter-pitch at yaw=90deg (angle={at_90_wy:.3f})'
        print(f'PASS: pitch VOR yaw projection at +90 deg (wx leak={at_90_wx:.4f}, wy counter={at_90_wy:.3f})')
    finally:
        os.killpg(proc.pid, signal.SIGINT)
        proc.wait(timeout=10)
        node.destroy_subscription(sub)
        node.destroy_publisher(centers)
        node.destroy_publisher(infos)
        node.destroy_publisher(imus)
        node.destroy_publisher(yaws)


def main():
    """Start a test controller, verify output behavior, and stop its process group.

    Raises:
        AssertionError: Startup, freshness, direction, limits, or centering fails.
        subprocess.TimeoutExpired: The child fails to exit within cleanup timeout.
    """
    command = [
        'ros2', 'run', 'humanoid_vision', 'track_node', '--ros-args',
        '-p', 'target_topic:=/track_test/center',
        '-p', 'camera_info_topic:=/track_test/info',
        '-p', 'command_topic:=/track_test/command',
        '-p', 'max_angle_rad:=0.12', '-p', 'min_angle_rad:=-0.12',
        '-p', 'max_speed_rad_s:=0.2', '-p', 'max_accel_rad_s2:=0.5',
    ]
    if '--launch' in sys.argv:
        command = [
            'ros2', 'launch', 'humanoid_vision', 'head_tracking.launch.py',
            'start_camera:=false', 'start_agent:=false', 'start_detector:=false',
            'target_topic:=/track_test/center', 'camera_info_topic:=/track_test/info',
            'command_topic:=/track_test/command',
            'max_angle_rad:=0.12', 'min_angle_rad:=-0.12',
            'max_speed_rad_s:=0.2', 'max_accel_rad_s2:=0.5',
        ]
    process = subprocess.Popen(command, start_new_session=True)
    rclpy.init()
    node = Node('track_integration_test')
    centers = node.create_publisher(PointStamped, '/track_test/center', qos_profile_sensor_data)
    infos = node.create_publisher(CameraInfo, '/track_test/info', qos_profile_sensor_data)
    received = []
    sub = node.create_subscription(Float32, '/track_test/command',
                                   lambda msg: received.append((time.monotonic(), msg.data)), 100)
    # Synthetic 640x480 pinhole camera: centered principal point, focal length 500 px.
    info = CameraInfo()
    info.header.frame_id = 'camera_color_optical_frame'
    info.width, info.height = 640, 480
    info.k = [500., 0., 320., 0., 500., 240., 0., 0., 1.]

    def run(seconds, pixel=None, stale=False, send_info=True, plant=False):
        """Publish a scenario while spinning the command subscriber.

        Args:
            seconds: Scenario duration measured with monotonic wall time.
            pixel: Optional (u, v) tuple; None simulates missing detections.
            stale: Shift image acquisition stamps two seconds into the past.
            send_info: Publish intrinsics; false tests missing calibration.
            plant: Recompute the target pixel using the latest angle command and
                a fixed world-target offset of 0.08 rad on each iteration.
        """
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            stamp = node.get_clock().now().to_msg()
            info.header.stamp = stamp
            if send_info:
                infos.publish(info)
            if plant:
                # Fixed world target: changing the joint command shifts its
                # observed pixel position. The ideal servo follows instantly.
                joint_angle = received[-1][1] if received else 0.0
                pixel = (320. + 500. * math.tan(0.08 + joint_angle), 240.)
            if pixel is not None:
                point = PointStamped()
                point.header.frame_id = info.header.frame_id
                point.header.stamp = stamp
                if stale:
                    point.header.stamp.sec -= 2
                point.point.x, point.point.y = pixel
                centers.publish(point)
            rclpy.spin_once(node, timeout_sec=0.01)
            time.sleep(0.01)

    try:
        deadline = time.monotonic() + 10
        while centers.get_subscription_count() == 0:
            if process.poll() is not None or time.monotonic() > deadline:
                raise AssertionError('tracker did not start')
            rclpy.spin_once(node, timeout_sec=0.1)
        # Readiness gates must prevent output even with an off-center detection.
        run(0.3, (480., 240.), send_info=False)
        assert not received, 'motion without CameraInfo'
        run(0.3)
        assert not received, 'motion without target'
        # Constant right-side error should integrate negatively with direction=-1.
        run(1.8, (480., 240.))
        assert len(received) > 30, 'insufficient command samples'
        assert received[-1][1] < -0.10, 'wrong direction / no integration'
        assert all(math.isfinite(v) and abs(v) <= 0.120001 for _, v in received)
        # Centered target stays still after acceleration-limited deceleration.
        run(0.5, (320., 240.))
        angle = received[-1][1]
        run(0.3, (324., 240.))
        assert abs(received[-1][1] - angle) < 1e-5, 'deadband drift'
        run(1.2, (160., 240.))
        assert received[-1][1] > angle + 0.10, 'target reversal failed'
        # After the freshness grace period, no new commands may be published.
        run(0.3)
        count = len(received)
        run(0.4)
        assert len(received) == count, 'continued output after target loss'
        run(0.4, (480., 240.), stale=True)
        assert len(received) == count, 'stale detections drove servo'
        run(0.4, (float('nan'), 240.))
        assert len(received) == count, 'NaN detection drove servo'
        run(5.0, plant=True)
        final_pixel_error = 500. * math.tan(0.08 + received[-1][1])
        assert abs(final_pixel_error) <= 9., 'closed-loop image centering failed'
        print('PASS: missing intrinsics/target, direction, integration, limits, '
              'deadband, reversal, loss, stale timestamp, NaN, simulated image '
              f'centering (error={final_pixel_error:.2f}px); hardware untouched')
        verify_vor_and_off_image(node)
        verify_pitch_vor_yaw_projection(node)
    finally:
        # ros2 run starts a child executable; terminate the isolated process group.
        import signal
        os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=10)
        node.destroy_subscription(sub)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
