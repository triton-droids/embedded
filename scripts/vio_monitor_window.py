#!/usr/bin/env python3
"""Native local desktop window for live D435 RGB + IR + YOLO Ball Detection + VIO Motion.

Streams RGB via persistent MJPEG (``/stream.mjpg``), IR stereo PIP via keep-alive
(``/ir.jpg``), and telemetry + YOLO detections via keep-alive (``/api/telemetry``).

Keys:
  v : Cycle view mode (RGB + IR PIP -> RGB only -> IR only)
  f : Flip camera display 180 deg (0 <-> 180)
  c : Clear trajectory trail
  r : Reset auto-zoom view
  + / - : Manual zoom in / out
  q / ESC : Quit
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
import threading
import time
from urllib.parse import urlsplit

import cv2
import numpy as np

WIN_NAME = "STS3215 + D435 Live RGB/IR + Ball Detection + VIO"
CAM_W, CAM_H = 640, 480
PANEL_W = 620
CANVAS_W = CAM_W + PANEL_W
CANVAS_H = 520
MAP_H = 345


class StreamClient:
    def __init__(self, base_url: str):
        parsed = urlsplit(base_url)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or 8766
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._rgb: np.ndarray | None = None
        self._rgb_t = 0.0
        self._rx_fps = 0.0
        self._ir: np.ndarray | None = None
        self._ir_t = 0.0
        self._tel: dict | None = None
        self._err: str | None = None
        self._t_rgb = threading.Thread(target=self._mjpeg_loop, daemon=True)
        self._t_tel = threading.Thread(target=self._tel_and_ir_loop, daemon=True)

    def start(self):
        self._t_rgb.start()
        self._t_tel.start()

    def stop(self):
        self._stop.set()

    def clear_trails(self):
        try:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=1.5)
            conn.request("POST", "/api/clear", body=b"{}", headers={"Content-Type": "application/json"})
            conn.getresponse().read()
            conn.close()
        except Exception:
            pass

    def snapshot(self):
        with self._lock:
            return self._rgb, self._rgb_t, self._rx_fps, self._ir, self._ir_t, self._tel, self._err

    def _mjpeg_loop(self):
        while not self._stop.is_set():
            conn = None
            try:
                conn = http.client.HTTPConnection(self.host, self.port, timeout=4.0)
                conn.request("GET", "/stream.mjpg")
                resp = conn.getresponse()
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}")
                buf = bytearray()
                fps_t0 = time.monotonic()
                fps_cnt = 0
                while not self._stop.is_set():
                    chunk = resp.read(16384)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    latest_jpg = None
                    while True:
                        soi = buf.find(b"\xff\xd8")
                        if soi == -1:
                            if len(buf) > 65536:
                                del buf[:-4]
                            break
                        eoi = buf.find(b"\xff\xd9", soi + 2)
                        if eoi == -1:
                            if soi > 0:
                                del buf[:soi]
                            break
                        latest_jpg = bytes(buf[soi : eoi + 2])
                        del buf[: eoi + 2]
                    if latest_jpg is not None:
                        img = cv2.imdecode(np.frombuffer(latest_jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if img is not None:
                            fps_cnt += 1
                            now = time.monotonic()
                            dt = now - fps_t0
                            rx_fps = None
                            if dt >= 1.0:
                                rx_fps = fps_cnt / dt
                                fps_cnt = 0
                                fps_t0 = now
                            with self._lock:
                                self._rgb = img
                                self._rgb_t = now
                                if rx_fps is not None:
                                    self._rx_fps = rx_fps
                                self._err = None
            except Exception as exc:
                with self._lock:
                    self._err = str(exc)
                self._stop.wait(0.3)
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

    def _tel_and_ir_loop(self):
        conn = None
        tick = 0
        while not self._stop.is_set():
            try:
                if conn is None:
                    conn = http.client.HTTPConnection(self.host, self.port, timeout=2.0)
                conn.request("GET", "/api/telemetry", headers={"Connection": "keep-alive"})
                resp = conn.getresponse()
                data = resp.read()
                if resp.status == 200:
                    obj = json.loads(data.decode("utf-8"))
                    with self._lock:
                        self._tel = obj

                # Fetch IR PIP every 2nd tick (~6-8 Hz) over the same keep-alive socket.
                if (tick % 2) == 0:
                    conn.request("GET", "/ir.jpg", headers={"Connection": "keep-alive"})
                    r_ir = conn.getresponse()
                    ir_data = r_ir.read()
                    if r_ir.status == 200 and ir_data:
                        ir_img = cv2.imdecode(np.frombuffer(ir_data, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if ir_img is not None:
                            with self._lock:
                                self._ir = ir_img
                                self._ir_t = time.monotonic()
                tick += 1
            except Exception as exc:
                with self._lock:
                    self._err = str(exc)
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
                    conn = None
                self._stop.wait(0.3)
                continue
            self._stop.wait(0.08)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _draw_ball_overlay(cam: np.ndarray, ball: dict | None, rotate_deg: int):
    h, w = cam.shape[:2]
    # Image center crosshair
    cv2.drawMarker(cam, (w // 2, h // 2), (90, 110, 130), cv2.MARKER_CROSS, 18, 1)
    if not ball:
        return
    cx, cy, bw, bh = float(ball["cx"]), float(ball["cy"]), float(ball["w"]), float(ball["h"])
    if rotate_deg == 180:
        cx = w - cx
        cy = h - cy
    x1 = int(round(max(0, cx - bw * 0.5)))
    y1 = int(round(max(0, cy - bh * 0.5)))
    x2 = int(round(min(w - 1, cx + bw * 0.5)))
    y2 = int(round(min(h - 1, cy + bh * 0.5)))
    score = float(ball.get("score", 0.0))
    color = (60, 240, 120) if score > 0.0 else (60, 210, 255)  # green=detected, amber=coasting
    cv2.rectangle(cam, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    cv2.circle(cam, (int(round(cx)), int(round(cy))), 4, color, -1, cv2.LINE_AA)
    cv2.line(cam, (w // 2, h // 2), (int(round(cx)), int(round(cy))), color, 1, cv2.LINE_AA)
    label = f"BALL #{ball.get('id', '?')} {score:.2f} ({int(bw)}x{int(bh)})"
    ty = max(44, y1 - 6)
    cv2.putText(cam, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)


def _draw_topdown_map(
    canvas: np.ndarray, x0: int, y0: int, w: int, h: int, tel: dict | None, manual_span_m: float | None
):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (22, 27, 36), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (55, 68, 88), 1)

    base_trail = (tel or {}).get("base_trail") or []
    vo_trail = (tel or {}).get("vo_trail") or []
    base_pose = (tel or {}).get("base_pose")
    vo_pose = (tel or {}).get("vo_pose")
    bs = (tel or {}).get("bridge_status") or {}
    ball_world = bs.get("ball_world")
    ball_vel = bs.get("ball_vel")

    pts_x = [p[0] for p in base_trail] + [p[0] for p in vo_trail]
    pts_y = [p[1] for p in base_trail] + [p[1] for p in vo_trail]
    if base_pose:
        pts_x.append(base_pose["x"]); pts_y.append(base_pose["y"])
    if vo_pose:
        pts_x.append(vo_pose["x"]); pts_y.append(vo_pose["y"])
    if ball_world and len(ball_world) >= 2:
        pts_x.append(ball_world[0]); pts_y.append(ball_world[1])

    if pts_x:
        min_x, max_x = min(0.0, min(pts_x)), max(0.0, max(pts_x))
        min_y, max_y = min(0.0, min(pts_y)), max(0.0, max(pts_y))
        cx, cy = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y)
        auto_span = max(0.6, max(max_x - min_x, max_y - min_y) * 1.45)
    else:
        cx, cy, auto_span = 0.0, 0.0, 1.0

    span_m = manual_span_m if manual_span_m is not None else auto_span
    px_per_m = min(w - 60, h - 60) / max(0.2, span_m)

    def to_px(wx: float, wy: float) -> tuple[int, int]:
        return (
            int(round(x0 + w * 0.5 - (wy - cy) * px_per_m)),
            int(round(y0 + h * 0.5 - (wx - cx) * px_per_m)),
        )

    step = 0.1 if span_m <= 1.2 else (0.25 if span_m <= 3.0 else (0.5 if span_m <= 7.0 else 1.0))
    gx0 = math.floor((cx - span_m) / step) * step
    gy0 = math.floor((cy - span_m) / step) * step
    for k in range(int(2 * span_m / step) + 3):
        vx = gx0 + k * step
        _, py = to_px(vx, cy)
        if y0 + 22 < py < y0 + h - 8:
            col = (58, 70, 86) if abs(vx) < 1e-6 else (34, 42, 54)
            cv2.line(canvas, (x0 + 6, py), (x0 + w - 6, py), col, 1)
        vy = gy0 + k * step
        px, _ = to_px(cx, vy)
        if x0 + 6 < px < x0 + w - 6:
            col = (58, 70, 86) if abs(vy) < 1e-6 else (34, 42, 54)
            cv2.line(canvas, (px, y0 + 22), (px, y0 + h - 8), col, 1)

    ox, oy = to_px(0.0, 0.0)
    if x0 < ox < x0 + w and y0 < oy < y0 + h:
        cv2.drawMarker(canvas, (ox, oy), (110, 130, 155), cv2.MARKER_CROSS, 12, 1)

    for trail, color, thick in ((vo_trail, (220, 195, 60), 1), (base_trail, (95, 235, 135), 2)):
        if len(trail) >= 2:
            poly = np.array([to_px(p[0], p[1]) for p in trail], dtype=np.int32)
            poly[:, 0] = np.clip(poly[:, 0], x0 + 2, x0 + w - 2)
            poly[:, 1] = np.clip(poly[:, 1], y0 + 22, y0 + h - 2)
            cv2.polylines(canvas, [poly], False, color, thick, cv2.LINE_AA)

    if base_pose and vo_pose:
        bx, by = to_px(base_pose["x"], base_pose["y"])
        cxp, cyp = to_px(vo_pose["x"], vo_pose["y"])
        if x0 < bx < x0 + w and y0 < by < y0 + h and x0 < cxp < x0 + w and y0 < cyp < y0 + h:
            cv2.line(canvas, (bx, by), (cxp, cyp), (170, 185, 205), 1, cv2.LINE_AA)

    for pose, color, radius in ((vo_pose, (235, 210, 75), 5), (base_pose, (105, 245, 145), 7)):
        if not pose:
            continue
        px, py = to_px(pose["x"], pose["y"])
        if not (x0 < px < x0 + w and y0 < py < y0 + h):
            continue
        yaw = math.radians(pose["yaw_deg"])
        ax = int(round(px - math.sin(yaw) * 24))
        ay = int(round(py - math.cos(yaw) * 24))
        cv2.arrowedLine(canvas, (px, py), (ax, ay), color, 2, cv2.LINE_AA, tipLength=0.32)
        cv2.circle(canvas, (px, py), radius, color, -1, cv2.LINE_AA)

    if ball_world and len(ball_world) >= 2:
        bpx, bpy = to_px(ball_world[0], ball_world[1])
        if x0 < bpx < x0 + w and y0 < bpy < y0 + h:
            if ball_vel and len(ball_vel) >= 2:
                vx_m, vy_m = float(ball_vel[0]), float(ball_vel[1])
                if math.hypot(vx_m, vy_m) > 0.08:
                    avx, avy = to_px(ball_world[0] + vx_m * 0.4, ball_world[1] + vy_m * 0.4)
                    cv2.arrowedLine(canvas, (bpx, bpy), (avx, avy), (60, 180, 255), 2, cv2.LINE_AA, tipLength=0.3)
            cv2.circle(canvas, (bpx, bpy), 7, (40, 140, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, (bpx, bpy), 8, (230, 245, 255), 1, cv2.LINE_AA)
            d_m = bs.get("ball_depth_m")
            d_src = bs.get("ball_depth_src", "")
            b_lbl = f"BALL {d_m:.2f}m({d_src})" if d_m is not None else "BALL 3D"
            cv2.putText(canvas, b_lbl, (bpx + 10, bpy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 195, 255), 1, cv2.LINE_AA)

    causal = bs.get("causal") or {}
    ag_w = causal.get("agent_world")
    if ag_w and len(ag_w) >= 2:
        apx, apy = to_px(ag_w[0], ag_w[1])
        if x0 < apx < x0 + w and y0 < apy < y0 + h:
            if ball_world and len(ball_world) >= 2 and causal.get("regime") in ("dribble", "trap"):
                bpx, bpy = to_px(ball_world[0], ball_world[1])
                if x0 < bpx < x0 + w and y0 < bpy < y0 + h:
                    cv2.line(canvas, (apx, apy), (bpx, bpy), (235, 120, 245), 1, cv2.LINE_AA)
            cv2.circle(canvas, (apx, apy), 6, (230, 95, 240), -1, cv2.LINE_AA)
            cv2.putText(canvas, f"FOOT {causal.get('regime', '').upper()}", (apx + 8, apy - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (240, 150, 250), 1, cv2.LINE_AA)

    cv2.putText(canvas, f"TOP-DOWN VIO (+X UP, +Y LEFT)  grid={step:.2f}m  span={span_m:.2f}m",
                (x0 + 10, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 205, 225), 1, cv2.LINE_AA)
    cv2.putText(canvas, "GREEN: base_link (world)", (x0 + 10, y0 + h - 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (105, 245, 145), 1, cv2.LINE_AA)
    cv2.putText(canvas, "CYAN:  camera_link (world = base * head_FK)", (x0 + 10, y0 + h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (235, 210, 75), 1, cv2.LINE_AA)


def _draw_telemetry_panel(canvas: np.ndarray, x0: int, y0: int, w: int, h: int, tel: dict | None, view_mode: str):
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (18, 23, 31), -1)
    cv2.rectangle(canvas, (x0, y0), (x0 + w, y0 + h), (55, 68, 88), 1)

    bp = (tel or {}).get("base_pose")
    bs = (tel or {}).get("bridge_status") or {}
    ls = (tel or {}).get("loc_status") or {}
    ball = (tel or {}).get("ball")
    z_trail = (tel or {}).get("z_trail") or []

    lines = []
    if bp:
        lines.append((f"POS  X:{bp['x']:+6.3f}m  Y:{bp['y']:+6.3f}m  Z:{bp['z']:+6.3f}m", (110, 245, 155)))
        lines.append((f"ATT  R:{bp['roll_deg']:+6.1f}  P:{bp['pitch_deg']:+6.1f}  Y:{bp['yaw_deg']:+6.1f} deg", (225, 235, 245)))
    else:
        lines.append(("POS  waiting for /localization/odom ...", (120, 140, 165)))
        lines.append(("ATT  waiting ...", (120, 140, 165)))

    yaw_d, pit_d = bs.get("yaw_deg"), bs.get("pitch_deg")
    head_txt = (
        f"HEAD Yaw:{yaw_d:+6.1f}  Pitch:{pit_d:+6.1f} deg  ({bs.get('servo_hz', 0):.0f}Hz)"
        if yaw_d is not None and pit_d is not None
        else "HEAD waiting ..."
    )
    lines.append((head_txt, (245, 210, 90)))

    causal = bs.get("causal") or {}
    c_reg = causal.get("regime", "free")
    c_conf = int(round(float(causal.get("confidence", 0.0)) * 100))
    c_tag = f" | {c_reg.upper()} {c_conf}%" if c_conf > 0 else ""

    if ball:
        d_m = bs.get("ball_depth_m")
        d_src = bs.get("ball_depth_src", "")
        d_txt = f" Z={d_m:.2f}m({d_src})" if d_m is not None else ""
        if score := float(ball.get("score", 0.0)):
            trk_tag = " [3D]" if bs.get("auto_track") else ""
            col = (240, 140, 250) if c_reg in ("dribble", "trap") else (80, 245, 130)
            st_txt = f"s={score:.2f}"
        else:
            trk_tag = " [COAST]" if bs.get("auto_track") else " [PRED]"
            col = (60, 210, 255)
            st_txt = "PRED"
        lines.append((
            f"BALL #{ball['id']}{d_txt} {st_txt}{trk_tag}{c_tag}",
            col,
        ))
    else:
        tmode = bs.get("track_mode", "off")
        if tmode == "causal_couple":
            lines.append((f"BALL occluded -> [CAUSAL: {c_reg.upper()} {c_conf}%]", (240, 140, 250)))
        elif tmode == "hold_occ":
            lines.append((f"BALL occluded -> [GUARD HOLD]{c_tag}", (60, 210, 255)))
        elif tmode == "follow":
            lines.append((f"BALL lost -> [3D FOLLOW-THROUGH]{c_tag}", (60, 210, 255)))
        elif tmode == "scan":
            lines.append(("BALL lost -> [ZIG-ZAG SCAN: yaw+pitch]", (245, 200, 90)))
        elif tmode == "cooldown":
            lines.append(("BALL lost -> [SCAN COOLDOWN: next sweep soon]", (180, 190, 210)))
        elif bs.get("auto_track"):
            lines.append(("BALL no ball locked [AUTO-TRACK: WAITING]", (130, 150, 175)))
        else:
            lines.append(("BALL no ball locked (hold ball in RGB view)", (130, 150, 175)))

    acc = (ls.get("vo_outcomes") or {}).get("accepted", 0)
    tff = ls.get("tf_failures", 0)
    tff_col = (100, 235, 140) if tff == 0 else (80, 110, 255)
    lines.append((
        f"VIO  acc:{acc} tf_err:{tff} vo:{(tel or {}).get('vo_hz', 0):.0f}Hz "
        f"imu:{bs.get('imu_hz', 0):.0f}Hz [{view_mode}]",
        tff_col,
    ))

    for i, (txt, col) in enumerate(lines):
        cv2.putText(canvas, txt, (x0 + 10, y0 + 23 + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, col, 1, cv2.LINE_AA)

    zx0, zy0, zw, zh = x0 + w - 155, y0 + 10, 145, h - 38
    cv2.rectangle(canvas, (zx0, zy0), (zx0 + zw, zy0 + zh), (26, 33, 44), -1)
    cv2.rectangle(canvas, (zx0, zy0), (zx0 + zw, zy0 + zh), (60, 72, 92), 1)
    cv2.putText(canvas, "Z-HEIGHT (m)", (zx0 + 6, zy0 + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 175, 195), 1, cv2.LINE_AA)
    if len(z_trail) >= 2:
        zmin, zmax = min(-0.15, min(z_trail)), max(0.15, max(z_trail))
        zspan = max(0.05, zmax - zmin)
        z0y = int(round(zy0 + zh - 6 - (0.0 - zmin) / zspan * (zh - 26)))
        cv2.line(canvas, (zx0 + 2, z0y), (zx0 + zw - 2, z0y), (55, 65, 80), 1)
        pts = [
            (
                int(round(zx0 + 4 + idx / max(1, len(z_trail) - 1) * (zw - 8))),
                int(round(zy0 + zh - 6 - (zv - zmin) / zspan * (zh - 26))),
            )
            for idx, zv in enumerate(z_trail)
        ]
        cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, (105, 245, 145), 1, cv2.LINE_AA)

    cv2.putText(canvas, "[V] RGB+IR/RGB/IR  [F] Flip180  [C] Clear  [R] Zoom  [Q] Quit",
                (x0 + 10, y0 + h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (130, 148, 172), 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description="Live RGB/IR + Ball Detection + VIO desktop window.")
    parser.add_argument("--url", default="http://127.0.0.1:8766", help="vio_stream base URL.")
    parser.add_argument("--rotate", type=int, default=180, choices=[0, 180])
    args = parser.parse_args()

    client = StreamClient(args.url)
    client.start()
    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_NAME, CANVAS_W, CANVAS_H)

    rotate_deg = args.rotate
    modes = ("RGB+IR", "RGB", "IR")
    mode_idx = 0
    manual_span_m: float | None = None

    try:
        while True:
            rgb, rgb_t, rx_fps, ir, ir_t, tel, err = client.snapshot()
            view_mode = modes[mode_idx]
            canvas = np.full((CANVAS_H, CANVAS_W, 3), (12, 16, 22), dtype=np.uint8)

            src = ir if view_mode == "IR" else (rgb if rgb is not None else ir)
            if src is not None:
                cam = cv2.resize(src, (CAM_W, CAM_H)) if src.shape[:2] != (CAM_H, CAM_W) else src.copy()
                if rotate_deg == 180:
                    cam = cv2.rotate(cam, cv2.ROTATE_180)
                if view_mode != "IR":
                    _draw_ball_overlay(cam, (tel or {}).get("ball"), rotate_deg)
                # Picture-in-picture IR stereo view in bottom-right corner (different FOV from RGB!)
                if view_mode == "RGB+IR" and ir is not None:
                    pip = cv2.resize(ir, (200, 150))
                    if rotate_deg == 180:
                        pip = cv2.rotate(pip, cv2.ROTATE_180)
                    px0, py0 = CAM_W - 208, CAM_H - 158
                    cv2.rectangle(cam, (px0 - 2, py0 - 16), (px0 + 202, py0 + 152), (45, 58, 78), -1)
                    cv2.putText(cam, "IR STEREO (cuVSLAM 87x58)", (px0 + 2, py0 - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.36, (235, 210, 75), 1, cv2.LINE_AA)
                    cam[py0 : py0 + 150, px0 : px0 + 200] = pip
            else:
                cam = np.full((CAM_H, CAM_W, 3), (20, 24, 32), dtype=np.uint8)
                cv2.putText(cam, f"Waiting for D435 RGB/IR ({args.url}) ...",
                            (35, CAM_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (160, 180, 200), 1, cv2.LINE_AA)
                if err:
                    cv2.putText(cam, err[:70], (35, CAM_H // 2 + 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 110, 240), 1, cv2.LINE_AA)

            cv2.rectangle(cam, (0, 0), (CAM_W, 30), (10, 14, 20), -1)
            now = time.monotonic()
            cam_live = src is not None and (now - (ir_t if view_mode == "IR" else rgb_t)) < 2.0
            status_txt = (
                f"{view_mode} LIVE  rx:{rx_fps:.1f}fps  rgb:{(tel or {}).get('rgb_hz', 0):.0f}Hz  "
                f"ir:{(tel or {}).get('ir_hz', 0):.0f}Hz  vo:{(tel or {}).get('vo_hz', 0):.0f}Hz"
                if cam_live
                else "D435 OFFLINE / WAITING"
            )
            cv2.putText(cam, status_txt, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.47,
                        (105, 245, 145) if cam_live else (90, 110, 250), 1, cv2.LINE_AA)

            canvas[20 : 20 + CAM_H, 0:CAM_W] = cam
            cv2.putText(canvas, f"D435 RGB (69x42 YOLO) + IR STEREO (87x58 VIO)  ROT {rotate_deg}d", (10, 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, (165, 185, 210), 1, cv2.LINE_AA)

            _draw_topdown_map(canvas, CAM_W + 6, 8, PANEL_W - 12, MAP_H, tel, manual_span_m)
            _draw_telemetry_panel(canvas, CAM_W + 6, MAP_H + 14, PANEL_W - 12, CANVAS_H - MAP_H - 22, tel, view_mode)

            cv2.imshow(WIN_NAME, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("v"), ord("V")):
                mode_idx = (mode_idx + 1) % len(modes)
            elif key in (ord("f"), ord("F")):
                rotate_deg = 0 if rotate_deg == 180 else 180
            elif key in (ord("c"), ord("C")):
                client.clear_trails()
            elif key in (ord("r"), ord("R")):
                manual_span_m = None
            elif key in (ord("+"), ord("=")):
                cur = manual_span_m if manual_span_m is not None else 1.5
                manual_span_m = max(0.3, cur * 0.75)
            elif key in (ord("-"), ord("_")):
                cur = manual_span_m if manual_span_m is not None else 1.5
                manual_span_m = min(20.0, cur * 1.35)
            if cv2.getWindowProperty(WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        client.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
