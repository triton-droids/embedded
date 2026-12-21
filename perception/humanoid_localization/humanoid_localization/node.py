"""vio_localizer: base pose from the body IMU and stereo visual odometry.
attitude_source selects where the base attitude comes from:
  imu (default)  orientation quaternion of ``imu_topic``; VO gives translation only.
  vo             the VO rig pose alone (VoAttitudeFusion); ``imu_topic`` is unused.
                 For a body IMU without orientation output. Assumes the base is
                 level at the first VO sample.


Subscribes
  /imu/data_raw                     sensor_msgs/Imu with orientation (attitude_source imu;
                                    BNO085 game rotation vector in simulation)
  /visual_slam/tracking/odometry    nav_msgs/Odometry, pose of ``rig_frame`` (cuVSLAM)
  TF ``base_frame`` -> ``rig_frame`` at each VO stamp (head forward kinematics)

Publishes
  /localization/odom     nav_msgs/Odometry, frame ``world``, child ``base_frame``;
                         twist is expressed in world-frame coordinates
  /localization/status   std_msgs/String JSON, 1 Hz

The start pose (``initial_x``, ``initial_y``, ``initial_z``, ``initial_yaw``)
is the known placement, e.g. the kickoff position; it is not read from the
simulator. Nothing here subscribes to simulator ground truth.
"""
from __future__ import annotations

import json

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener

from .fusion import (FusionConfig, VioFusion, VoAttitudeFusion, matrix_to_quat,
                     quat_to_matrix, transform)


def _invert_rigid(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ T[:3, 3]
    return out


def compute_vio_tf(world_from_base: np.ndarray, odom_from_base: np.ndarray | None,
                   world_frame: str, odom_frame: str, base_frame: str) -> tuple[str, str, np.ndarray]:
    """Choose a loop-free REP-105 TF edge for vio_localizer.

    When leg_odometry (or another local odom source) already owns odom -> base,
    broadcast world -> odom = T_{world<-base} * inv(T_{odom<-base}) so the full
    chain field -> world -> odom -> base_footprint -> base_link stays a single
    tree. Otherwise broadcast world -> base directly.
    """
    if odom_frame and odom_from_base is not None:
        return world_frame, odom_frame, world_from_base @ _invert_rigid(odom_from_base)
    return world_frame, base_frame, world_from_base


def _stamp_s(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def _pose_matrix(pose) -> np.ndarray:
    q = pose.orientation
    p = pose.position
    return transform(quat_to_matrix((q.w, q.x, q.y, q.z)), (p.x, p.y, p.z))


class VioLocalizer(Node):
    def __init__(self):
        super().__init__('vio_localizer')
        defaults = {
            'imu_topic': '/imu/data_raw',
            'attitude_source': 'imu',
            'vo_topic': '/visual_slam/tracking/odometry',
            'joint_states_topic': '/joint_states',
            'odom_topic': '/localization/odom',
            'world_frame': 'world',
            'odom_frame': 'odom',
            'base_frame': 'base_link',
            'rig_frame': 'camera_link',
            'publish_tf': True,
            'initial_x': 0.0, 'initial_y': 0.0, 'initial_z': 0.0, 'initial_yaw': 0.0,
            'max_speed_m_s': 2.0,
            'max_angular_speed_rad_s': 4.0,
            'joint_gap_threshold_s': 0.15,
            'publish_rate_hz': 50.0,
            'tf_timeout_s': 0.05,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        p = {name: self.get_parameter(name).value for name in defaults}
        self.p = p
        if p['attitude_source'] not in ('imu', 'vo'):
            raise ValueError('attitude_source must be imu or vo')
        self.vo_attitude = p['attitude_source'] == 'vo'
        self.fusion = self._new_fusion()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tf_pub = TransformBroadcaster(self) if p['publish_tf'] else None
        self.odom_pub = self.create_publisher(Odometry, p['odom_topic'], 2)
        self.status_pub = self.create_publisher(String, '/localization/status', 2)
        self.create_service(Trigger, '/localization/reset', self._reset)
        if not self.vo_attitude:
            self.create_subscription(Imu, p['imu_topic'], self._on_imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, p['vo_topic'], self._on_vo, qos_profile_sensor_data)
        js_topic = str(p.get('joint_states_topic', '')).strip()
        if js_topic:
            self.create_subscription(JointState, js_topic, self._on_joint_states, 10)
        self.create_timer(1.0 / float(p['publish_rate_hz']), self._publish)
        self.create_timer(1.0, self._publish_status)
        self.outcomes = {}
        self.tf_failures = 0
        self.joint_gap_restarts = 0
        self.last_vo_stamp = None
        self.last_imu_stamp = None
        self._last_vo_stamp_s = None
        self._last_joint_stamp_s = None
        self._last_joint_gap_stamp_s = None
        self.velocity = np.zeros(3)
        self._velocity_sample = None

    def _new_fusion(self):
        p = self.p
        config = FusionConfig(
            initial_position=(float(p['initial_x']), float(p['initial_y']), float(p['initial_z'])),
            initial_yaw=float(p['initial_yaw']),
            max_speed_m_s=float(p['max_speed_m_s']),
            max_angular_speed_rad_s=float(p.get('max_angular_speed_rad_s', 4.0)))
        return VoAttitudeFusion(config) if self.vo_attitude else VioFusion(config)

    def _reset(self, _request, response):
        self.fusion = self._new_fusion()
        self.outcomes = {}
        self.tf_failures = 0
        self.joint_gap_restarts = 0
        self.last_vo_stamp = None
        self.last_imu_stamp = None
        self._last_vo_stamp_s = None
        self._last_joint_gap_stamp_s = None
        self.velocity = np.zeros(3)
        self._velocity_sample = None
        self._publish_status()
        response.success = True
        response.message = 'Localization reset'
        return response

    def _on_joint_states(self, msg: JointState):
        js_s = _stamp_s(msg.header.stamp)
        if js_s <= 0.0:
            return
        if self._last_joint_stamp_s is not None:
            gap = js_s - self._last_joint_stamp_s
            if gap > float(self.p['joint_gap_threshold_s']):
                self._last_joint_gap_stamp_s = js_s
        if self._last_joint_stamp_s is None or js_s > self._last_joint_stamp_s:
            self._last_joint_stamp_s = js_s

    def _on_imu(self, msg: Imu):
        q = msg.orientation
        if msg.orientation_covariance[0] < 0:
            return  # No orientation in this message.
        try:
            self.fusion.add_imu(_stamp_s(msg.header.stamp), (q.w, q.x, q.y, q.z))
        except ValueError:
            return
        self.last_imu_stamp = msg.header.stamp

    def _on_vo(self, msg: Odometry):
        stamp = Time.from_msg(msg.header.stamp)
        stamp_s = _stamp_s(msg.header.stamp)
        gap_thr = float(self.p['joint_gap_threshold_s'])
        force_restart = False
        if self._last_joint_stamp_s is not None:
            if stamp_s - self._last_joint_stamp_s > gap_thr:
                # Head servo encoders are offline (e.g. brownout): refuse stale/extrapolated TF.
                self.tf_failures += 1
                self.get_logger().warn(
                    f'Skipping VO while head /joint_states stale ({stamp_s - self._last_joint_stamp_s:.2f}s)',
                    throttle_duration_sec=2.0)
                return
            if (self._last_joint_gap_stamp_s is not None
                    and self._last_vo_stamp_s is not None
                    and self._last_vo_stamp_s <= self._last_joint_gap_stamp_s <= stamp_s):
                force_restart = True
                self.joint_gap_restarts += 1
        try:
            tf = self.tf_buffer.lookup_transform(
                self.p['base_frame'], self.p['rig_frame'], stamp,
                timeout=Duration(seconds=float(self.p['tf_timeout_s'])))
        except TransformException as exc:
            self.tf_failures += 1
            self.get_logger().warn(
                f"VO TF lookup {self.p['base_frame']} -> {self.p['rig_frame']} failed: {exc}",
                throttle_duration_sec=5.0)
            return
        r, t = tf.transform.rotation, tf.transform.translation
        base_from_rig = transform(quat_to_matrix((r.w, r.x, r.y, r.z)), (t.x, t.y, t.z))
        outcome = self.fusion.add_vo(
            stamp_s, _pose_matrix(msg.pose.pose), base_from_rig, force_restart=force_restart)
        self.outcomes[outcome] = self.outcomes.get(outcome, 0) + 1
        self.last_vo_stamp = msg.header.stamp
        self._last_vo_stamp_s = stamp_s
        if outcome == 'accepted':
            if self._velocity_sample is not None and stamp_s > self._velocity_sample[0]:
                self.velocity = ((self.fusion.position - self._velocity_sample[1])
                                 / (stamp_s - self._velocity_sample[0]))
            self._velocity_sample = (stamp_s, self.fusion.position.copy())
        elif outcome in ('restarted', 'initialized'):
            self._velocity_sample = (stamp_s, self.fusion.position.copy())
            self.velocity = np.zeros(3)

    def _publish(self):
        orientation = self.fusion.orientation()
        stamp = self.last_vo_stamp if self.vo_attitude else self.last_imu_stamp
        if orientation is None or not self.fusion.initialized or stamp is None:
            return
        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = self.p['world_frame']
        msg.child_frame_id = self.p['base_frame']
        pose = msg.pose.pose
        pose.position.x, pose.position.y, pose.position.z = map(float, self.fusion.position)
        w, x, y, z = matrix_to_quat(orientation)
        pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z = (
            float(w), float(x), float(y), float(z))
        msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z = map(
            float, self.velocity)
        self.odom_pub.publish(msg)
        if self.tf_pub is not None:
            world_from_base = transform(orientation, self.fusion.position)
            odom_from_base = None
            odom_frame = str(self.p.get('odom_frame', '')).strip()
            if odom_frame and odom_frame != self.p['world_frame']:
                try:
                    tf_ob = self.tf_buffer.lookup_transform(odom_frame, self.p['base_frame'], Time())
                    r, t = tf_ob.transform.rotation, tf_ob.transform.translation
                    odom_from_base = transform(quat_to_matrix((r.w, r.x, r.y, r.z)), (t.x, t.y, t.z))
                except TransformException:
                    odom_from_base = None
            parent, child, T = compute_vio_tf(
                world_from_base, odom_from_base,
                self.p['world_frame'], odom_frame, self.p['base_frame'])
            tf_msg = TransformStamped()
            tf_msg.header.stamp = stamp
            tf_msg.header.frame_id = parent
            tf_msg.child_frame_id = child
            tf_msg.transform.translation.x, tf_msg.transform.translation.y, tf_msg.transform.translation.z = (
                float(T[0, 3]), float(T[1, 3]), float(T[2, 3]))
            tw, tx, ty, tz = matrix_to_quat(T[:3, :3])
            tf_msg.transform.rotation.w, tf_msg.transform.rotation.x = float(tw), float(tx)
            tf_msg.transform.rotation.y, tf_msg.transform.rotation.z = float(ty), float(tz)
            self.tf_pub.sendTransform(tf_msg)

    def _publish_status(self):
        now = self.get_clock().now()

        def age(stamp):
            return None if stamp is None else round((now - Time.from_msg(stamp)).nanoseconds * 1e-9, 3)
        status = {
            'initialized': self.fusion.initialized,
            'vo_outcomes': self.outcomes,
            'tf_failures': self.tf_failures,
            'joint_gap_restarts': self.joint_gap_restarts,
            'vo_age_s': age(self.last_vo_stamp),
            'imu_age_s': age(self.last_imu_stamp),
            'attitude_source': self.p['attitude_source'],
            'position': None if self.fusion.position is None else [round(float(v), 3) for v in self.fusion.position],
        }
        self.status_pub.publish(String(data=json.dumps(status)))


def main(args=None):
    rclpy.init(args=args)
    node = VioLocalizer()
    # TransformListener places /tf and /tf_static in a ReentrantCallbackGroup;
    # a 2-thread executor lets TF updates arrive while _on_vo waits on
    # lookup_transform() without deadlocking VioLocalizer's default group.
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
