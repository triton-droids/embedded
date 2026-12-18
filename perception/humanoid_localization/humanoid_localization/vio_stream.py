"""Lightweight ROS 2 HTTP RGB + IR + VIO + Ball-Detection streamer.

Streams:
  GET  /stream.mjpg    Persistent MJPEG stream of RGB color image (falls back to IR)
  GET  /frame.jpg      Latest RGB JPEG frame
  GET  /ir.jpg         Latest IR stereo JPEG frame (for dual RGB+IR comparison)
  GET  /api/telemetry  Poses, trails, statuses, IMU, rates, and YOLO ball track
  POST /api/clear      Clear accumulated trajectory trails
"""
from __future__ import annotations

import collections
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image, Imu
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection2D

from .fusion import quat_to_matrix, transform


def _quat_to_rpy(w: float, x: float, y: float, z: float) -> tuple[float, float, float]:
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def _decode_ros_image(raw_bytes: bytes, h: int, w: int, enc: str) -> np.ndarray | None:
    if h <= 0 or w <= 0:
        return None
    enc = enc.lower()
    raw = np.frombuffer(raw_bytes, dtype=np.uint8)
    if enc in ('mono8', '8uc1'):
        if raw.size < h * w:
            return None
        return raw[: h * w].reshape((h, w))
    if enc in ('bgr8', 'rgb8', '8uc3'):
        if raw.size < h * w * 3:
            return None
        img = raw[: h * w * 3].reshape((h, w, 3))
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if enc == 'rgb8' else img
    if enc in ('bgra8', 'rgba8'):
        if raw.size < h * w * 4:
            return None
        img = raw[: h * w * 4].reshape((h, w, 4))
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if enc == 'rgba8' else cv2.COLOR_BGRA2BGR)
    return None


class VioStreamNode(Node):
    def __init__(self):
        super().__init__('vio_stream')
        defaults = {
            'host': '127.0.0.1',
            'http_port': 8766,
            'base_frame': 'base_link',
            'camera_frame': 'camera_link',
            'color_topic': '/camera/camera/color/image_raw',
            'ir_topic': '/camera/camera/infra1/image_rect_raw',
            'odom_topic': '/localization/odom',
            'vo_topic': '/visual_slam/tracking/odometry',
            'loc_status_topic': '/localization/status',
            'bridge_status_topic': '/head/bridge_status',
            'imu_topic': '/head/imu',
            'track_topic': '/vision/target_track',
            'max_fps': 25.0,
            'jpeg_quality': 68,
            'trail_max_points': 1500,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        p = {name: self.get_parameter(name).value for name in defaults}
        self.p = p

        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._raw_cond = threading.Condition(self._lock)
        self._frame_cond = threading.Condition(self._lock)

        self._raw_rgb = None
        self._raw_rgb_seq = 0
        self._raw_ir = None
        self._raw_ir_seq = 0

        self._rgb_jpeg: bytes | None = None
        self._rgb_seq = 0
        self._ir_jpeg: bytes | None = None
        self._ir_seq = 0

        self._min_frame_dt = 1.0 / max(1.0, float(p['max_fps']))
        self._jpeg_quality = int(p['jpeg_quality'])

        max_pts = int(p['trail_max_points'])
        self._base_trail = collections.deque(maxlen=max_pts)
        self._vo_trail = collections.deque(maxlen=max_pts)
        self._z_trail = collections.deque(maxlen=300)
        self._base_pose = None
        self._vo_pose = None
        self._loc_status = None
        self._bridge_status = None
        self._imu = None
        self._ball = None
        self._ball_t = 0.0
        self._ball_times = collections.deque(maxlen=60)
        self._vo_times = collections.deque(maxlen=60)
        self._rgb_times = collections.deque(maxlen=60)
        self._ir_times = collections.deque(maxlen=60)

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self.create_subscription(Image, str(p['color_topic']), self._on_rgb, qos_profile_sensor_data)
        self.create_subscription(Image, str(p['ir_topic']), self._on_ir, qos_profile_sensor_data)
        self.create_subscription(Odometry, str(p['odom_topic']), self._on_odom, qos_profile_sensor_data)
        self.create_subscription(Odometry, str(p['vo_topic']), self._on_vo, qos_profile_sensor_data)
        self.create_subscription(String, str(p['loc_status_topic']), self._on_loc_status, 2)
        self.create_subscription(String, str(p['bridge_status_topic']), self._on_bridge_status, 2)
        self.create_subscription(Imu, str(p['imu_topic']), self._on_imu, qos_profile_sensor_data)
        self.create_subscription(Detection2D, str(p['track_topic']), self._on_ball, qos_profile_sensor_data)

        self._enc_thread = threading.Thread(target=self._encode_loop, name='vio-jpeg-enc', daemon=True)
        self._enc_thread.start()
        self._httpd = self._start_http(str(p['host']), int(p['http_port']))
        self.get_logger().info(
            f"vio_stream listening on http://{p['host']}:{p['http_port']}/ "
            f"(rgb={p['color_topic']}, ir={p['ir_topic']}, track={p['track_topic']})"
        )

    def _on_rgb(self, msg: Image):
        now = time.monotonic()
        raw_tuple = (bytes(msg.data), int(msg.height), int(msg.width), msg.encoding)
        with self._raw_cond:
            self._rgb_times.append(now)
            self._raw_rgb = raw_tuple
            self._raw_rgb_seq += 1
            self._raw_cond.notify()

    def _on_ir(self, msg: Image):
        now = time.monotonic()
        raw_tuple = (bytes(msg.data), int(msg.height), int(msg.width), msg.encoding)
        with self._raw_cond:
            self._ir_times.append(now)
            self._raw_ir = raw_tuple
            self._raw_ir_seq += 1
            self._raw_cond.notify()

    def _encode_loop(self):
        last_rgb_seq = 0
        last_ir_seq = 0
        last_rgb_t = 0.0
        last_ir_t = 0.0
        while not self._stop_evt.is_set():
            with self._raw_cond:
                if self._raw_rgb_seq == last_rgb_seq and self._raw_ir_seq == last_ir_seq:
                    self._raw_cond.wait(timeout=0.1)
                    continue
                rgb_item = self._raw_rgb if self._raw_rgb_seq != last_rgb_seq else None
                new_rgb_seq = self._raw_rgb_seq
                ir_item = self._raw_ir if self._raw_ir_seq != last_ir_seq else None
                new_ir_seq = self._raw_ir_seq

            now = time.monotonic()
            if rgb_item is not None and (now - last_rgb_t) >= self._min_frame_dt:
                last_rgb_seq = new_rgb_seq
                last_rgb_t = now
                img = _decode_ros_image(*rgb_item)
                if img is not None:
                    ok, enc = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality])
                    if ok:
                        data = enc.tobytes()
                        with self._frame_cond:
                            self._rgb_jpeg = data
                            self._rgb_seq += 1
                            self._frame_cond.notify_all()

            if ir_item is not None and (now - last_ir_t) >= 0.08:  # ~12 Hz IR PIP
                last_ir_seq = new_ir_seq
                last_ir_t = now
                img = _decode_ros_image(*ir_item)
                if img is not None:
                    ok, enc = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
                    if ok:
                        data = enc.tobytes()
                        with self._frame_cond:
                            self._ir_jpeg = data
                            self._ir_seq += 1
                            if self._rgb_jpeg is None:
                                self._frame_cond.notify_all()
            time.sleep(0.005)

    @staticmethod
    def _extract_odom(msg: Odometry) -> dict:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        v = msg.twist.twist.linear
        roll, pitch, yaw = _quat_to_rpy(q.w, q.x, q.y, q.z)
        return {
            'x': round(float(p.x), 4), 'y': round(float(p.y), 4), 'z': round(float(p.z), 4),
            'roll_deg': round(math.degrees(roll), 2),
            'pitch_deg': round(math.degrees(pitch), 2),
            'yaw_deg': round(math.degrees(yaw), 2),
            'vx': round(float(v.x), 3), 'vy': round(float(v.y), 3), 'vz': round(float(v.z), 3),
        }

    @staticmethod
    def _append_trail(trail: collections.deque, x: float, y: float, z: float, min_step: float = 0.003):
        if not trail:
            trail.append([round(x, 4), round(y, 4), round(z, 4)])
            return
        lx, ly, lz = trail[-1]
        if (x - lx) ** 2 + (y - ly) ** 2 + (z - lz) ** 2 >= min_step * min_step:
            trail.append([round(x, 4), round(y, 4), round(z, 4)])

    def _on_odom(self, msg: Odometry):
        pose = self._extract_odom(msg)
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        t_world_base = transform(quat_to_matrix((q.w, q.x, q.y, q.z)), (p.x, p.y, p.z))

        cam_pose = None
        try:
            tf = self._tf_buffer.lookup_transform(
                str(self.p['base_frame']), str(self.p['camera_frame']), Time()
            )
            tr, tt = tf.transform.rotation, tf.transform.translation
            t_base_cam = transform(quat_to_matrix((tr.w, tr.x, tr.y, tr.z)), (tt.x, tt.y, tt.z))
            t_world_cam = t_world_base @ t_base_cam
            cam_yaw = math.atan2(float(t_world_cam[1, 0]), float(t_world_cam[0, 0]))
            cam_pose = {
                'x': round(float(t_world_cam[0, 3]), 4),
                'y': round(float(t_world_cam[1, 3]), 4),
                'z': round(float(t_world_cam[2, 3]), 4),
                'roll_deg': 0.0,
                'pitch_deg': round(math.degrees(math.asin(max(-1.0, min(1.0, float(t_world_cam[2, 0]))))), 2),
                'yaw_deg': round(math.degrees(cam_yaw), 2),
            }
        except TransformException:
            pass

        with self._lock:
            self._base_pose = pose
            self._append_trail(self._base_trail, pose['x'], pose['y'], pose['z'])
            self._z_trail.append(round(pose['z'], 4))
            if cam_pose is not None:
                self._vo_pose = cam_pose
                self._append_trail(self._vo_trail, cam_pose['x'], cam_pose['y'], cam_pose['z'])

    def _on_vo(self, _msg: Odometry):
        with self._lock:
            self._vo_times.append(time.monotonic())

    def _on_loc_status(self, msg: String):
        try:
            obj = json.loads(msg.data)
        except ValueError:
            return
        with self._lock:
            self._loc_status = obj

    def _on_bridge_status(self, msg: String):
        try:
            obj = json.loads(msg.data)
        except ValueError:
            return
        with self._lock:
            self._bridge_status = obj

    def _on_imu(self, msg: Imu):
        g = msg.angular_velocity
        a = msg.linear_acceleration
        with self._lock:
            self._imu = {
                'gx': round(float(g.x), 3), 'gy': round(float(g.y), 3), 'gz': round(float(g.z), 3),
                'ax': round(float(a.x), 2), 'ay': round(float(a.y), 2), 'az': round(float(a.z), 2),
            }

    def _on_ball(self, msg: Detection2D):
        now = time.monotonic()
        score = float(msg.results[0].hypothesis.score) if msg.results else 0.0
        cls_id = str(msg.results[0].hypothesis.class_id) if msg.results else ''
        item = {
            'cx': round(float(msg.bbox.center.position.x), 1),
            'cy': round(float(msg.bbox.center.position.y), 1),
            'w': round(float(msg.bbox.size_x), 1),
            'h': round(float(msg.bbox.size_y), 1),
            'score': round(score, 3),
            'id': str(msg.id),
            'class_id': cls_id,
        }
        with self._lock:
            self._ball = item
            self._ball_t = now
            self._ball_times.append(now)

    @staticmethod
    def _calc_hz(times: collections.deque) -> float:
        if len(times) < 2:
            return 0.0
        dt = times[-1] - times[0]
        if dt <= 0.0 or (time.monotonic() - times[-1]) > 1.5:
            return 0.0
        return round((len(times) - 1) / dt, 1)

    def clear_trails(self):
        with self._lock:
            self._base_trail.clear()
            self._vo_trail.clear()
            self._z_trail.clear()

    def telemetry(self) -> dict:
        now = time.monotonic()
        with self._lock:
            ball_out = None
            if self._ball is not None and (now - self._ball_t) < 0.5:
                ball_out = dict(self._ball, age_ms=round((now - self._ball_t) * 1000.0, 1))
            return {
                'timestamp': time.time(),
                'frame_seq': self._rgb_seq or self._ir_seq,
                'img_hz': self._calc_hz(self._rgb_times) or self._calc_hz(self._ir_times),
                'rgb_hz': self._calc_hz(self._rgb_times),
                'ir_hz': self._calc_hz(self._ir_times),
                'vo_hz': self._calc_hz(self._vo_times),
                'ball_hz': self._calc_hz(self._ball_times),
                'ball': ball_out,
                'base_pose': self._base_pose,
                'vo_pose': self._vo_pose,
                'base_trail': list(self._base_trail),
                'vo_trail': list(self._vo_trail),
                'z_trail': list(self._z_trail),
                'loc_status': self._loc_status,
                'bridge_status': self._bridge_status,
                'imu': self._imu,
            }

    def latest_rgb(self) -> tuple[bytes | None, int]:
        with self._lock:
            if self._rgb_jpeg is not None:
                return self._rgb_jpeg, self._rgb_seq
            return self._ir_jpeg, self._ir_seq

    def latest_ir(self) -> tuple[bytes | None, int]:
        with self._lock:
            return self._ir_jpeg, self._ir_seq

    def wait_next_rgb(self, last_seq: int, timeout: float = 1.0) -> tuple[bytes | None, int]:
        with self._frame_cond:
            cur_seq = self._rgb_seq if self._rgb_jpeg is not None else self._ir_seq
            if cur_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
            if self._rgb_jpeg is not None:
                return self._rgb_jpeg, self._rgb_seq
            return self._ir_jpeg, self._ir_seq

    def _start_http(self, host: str, port: int) -> ThreadingHTTPServer:
        node = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, _fmt, *_args):
                return

            def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
                self.send_response(code)
                self.send_header('Content-Type', ctype)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = urlsplit(self.path).path
                if path == '/api/telemetry':
                    data = json.dumps(node.telemetry(), separators=(',', ':')).encode('utf-8')
                    return self._send(200, data, 'application/json; charset=utf-8')
                if path == '/frame.jpg':
                    jpg, seq = node.latest_rgb()
                    if jpg is None:
                        return self._send(503, b'no frame yet', 'text/plain')
                    return self._send(200, jpg, 'image/jpeg', {'X-Frame-Seq': str(seq)})
                if path == '/ir.jpg':
                    jpg, seq = node.latest_ir()
                    if jpg is None:
                        return self._send(503, b'no ir yet', 'text/plain')
                    return self._send(200, jpg, 'image/jpeg', {'X-Frame-Seq': str(seq)})
                if path == '/stream.mjpg':
                    self.send_response(200)
                    self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                    self.send_header('Cache-Control', 'no-store')
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    seq = -1
                    try:
                        while not node._stop_evt.is_set():
                            jpg, seq = node.wait_next_rgb(seq, timeout=1.0)
                            if jpg is None:
                                continue
                            hdr = (
                                f'--frame\r\nContent-Type: image/jpeg\r\n'
                                f'Content-Length: {len(jpg)}\r\n\r\n'
                            ).encode('ascii')
                            self.wfile.write(hdr + jpg + b'\r\n')
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                self._send(404, b'not found', 'text/plain')

            def do_POST(self):
                path = urlsplit(self.path).path
                n = int(self.headers.get('Content-Length') or 0)
                if n > 0:
                    self.rfile.read(n)
                if path == '/api/clear':
                    node.clear_trails()
                    return self._send(200, b'{"ok":true}', 'application/json')
                self._send(404, b'{"ok":false}', 'application/json')

        httpd = ThreadingHTTPServer((host, port), Handler)
        httpd.daemon_threads = True
        t = threading.Thread(target=httpd.serve_forever, kwargs={'poll_interval': 0.2}, daemon=True)
        t.start()
        return httpd

    def destroy_node(self):
        self._stop_evt.set()
        with self._raw_cond:
            self._raw_cond.notify_all()
        with self._frame_cond:
            self._frame_cond.notify_all()
        try:
            self._httpd.shutdown()
            self._httpd.server_close()
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = VioStreamNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
