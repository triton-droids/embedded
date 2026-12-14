#!/usr/bin/env python3
"""Read-only Flight Recorder / Blackbox for Cyber-HUD.

Provides two complementary recording mechanisms while preserving the bridge's
strict zero-publisher / zero-service-client invariant:

1. Always-on in-memory ring buffer (default 30 s @ 10 Hz) storing compact
   telemetry snapshots. Supports manual one-click dump and automatic dump on a
   rising edge of `/safety/estop`. Saved captures use `events.jsonl` + `meta.json`
   under `log/blackbox/<name>/`, directly compatible with
   `hud_web_bridge.py --replay`.
2. Optional on-demand native ROS 2 MCAP bag recording (`ros2 bag record -s mcap`)
   for a curated list of control, safety, perception, localization, and BT topics.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

DEFAULT_MCAP_TOPICS = [
    '/clock',
    '/safety/estop',
    '/safety/status',
    '/mode_manager/state',
    '/task_bt/state',
    '/task_bt/tree_snapshot',
    '/ball_chase/status',
    '/ball_chase/cmd_vel',
    '/ball_chase/cmd_vel_direct',
    '/ball_chase/goal',
    '/walk/status',
    '/walk/kick',
    '/odom',
    '/sim/ground_truth/odom',
    '/localization/odom',
    '/localization/global_pose',
    '/localization/global_status',
    '/local_costmap/costmap',
    '/obstacles/track_grid',
    '/imu/data_raw',
    '/joint_states',
    '/head/joint_states',
    '/head/servo_target_rad',
]

_SAFE_NAME_RE = re.compile(r'^[A-Za-z0-9._-]+$')


def _compact_snapshot(snap: dict[str, Any]) -> dict[str, Any]:
    """Strip bulky/redundant fields so ring-buffer frames stay small & fast."""
    out = dict(snap)
    # Trim long trails in per-frame ring snapshots (latest pose is already present)
    if isinstance(out.get('leg_trail'), list) and len(out['leg_trail']) > 40:
        out['leg_trail'] = out['leg_trail'][-40:]
    if isinstance(out.get('gt_trail'), list) and len(out['gt_trail']) > 40:
        out['gt_trail'] = out['gt_trail'][-40:]
    if isinstance(out.get('persist_obs'), list) and len(out['persist_obs']) > 120:
        out['persist_obs'] = out['persist_obs'][-120:]
    return out


def _dir_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for p in path.rglob('*'):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


class BlackboxRecorder:
    """Thread-safe telemetry ring buffer + optional `ros2 bag record -s mcap` controller."""

    def __init__(
        self,
        store: Any,
        output_dir: Path,
        ring_seconds: float = 30.0,
        sample_hz: float = 10.0,
        auto_dump_on_estop: bool = True,
        mcap_topics: list[str] | None = None,
        popen_fn: Callable[..., Any] = subprocess.Popen,
    ):
        self._store = store
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._ring_seconds = max(5.0, float(ring_seconds))
        self._sample_hz = max(1.0, min(20.0, float(sample_hz)))
        self._maxlen = int(round(self._ring_seconds * self._sample_hz))
        self._auto_dump_on_estop = bool(auto_dump_on_estop)
        self._mcap_topics = list(mcap_topics) if mcap_topics else list(DEFAULT_MCAP_TOPICS)
        self._popen = popen_fn

        self._lock = threading.Lock()
        self._ring: deque[tuple[float, dict[str, Any]]] = deque(maxlen=self._maxlen)
        self._prev_estop = False
        self._last_auto_dump_wall = -1e9
        self._auto_dump_cooldown_s = 5.0
        self._last_dump: dict[str, Any] | None = None

        # On-demand ros2 bag record -s mcap subprocess state
        self._mcap_proc: Any = None
        self._mcap_dir: Path | None = None
        self._mcap_started_wall: float = 0.0
        self._mcap_topics_active: list[str] = []
        self._mcap_last_error: str = ''

        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name='blackbox-ring')
        self._thread.start()

    def stop(self):
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.stop_mcap()

    def _loop(self):
        period = 1.0 / self._sample_hz
        while not self._stop_ev.is_set():
            t0 = time.monotonic()
            try:
                self.sample_once()
            except Exception:
                pass
            dt = period - (time.monotonic() - t0)
            if dt > 0:
                self._stop_ev.wait(dt)

    def sample_once(self) -> dict[str, Any] | None:
        """Capture one snapshot into the ring buffer and check estop rising edge."""
        snap = self._store.snapshot()
        now_wall = time.monotonic()
        compact = _compact_snapshot(snap)
        estop_now = bool(snap.get('estop', False))
        trigger_auto = False

        with self._lock:
            self._ring.append((now_wall, compact))
            if (self._auto_dump_on_estop and estop_now and not self._prev_estop
                    and (now_wall - self._last_auto_dump_wall) >= self._auto_dump_cooldown_s):
                self._last_auto_dump_wall = now_wall
                trigger_auto = True
            self._prev_estop = estop_now

        if trigger_auto:
            return self.dump_ring(reason='estop_auto')
        return None

    def set_auto_estop(self, enabled: bool):
        with self._lock:
            self._auto_dump_on_estop = bool(enabled)

    def dump_ring(self, reason: str = 'manual') -> dict[str, Any]:
        """Persist current ring buffer to `output_dir/<name>/events.jsonl`."""
        with self._lock:
            frames = list(self._ring)

        ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
        safe_reason = re.sub(r'[^a-zA-Z0-9_-]+', '_', str(reason or 'manual'))[:24] or 'manual'
        name = f'{safe_reason}_{ts}'
        out_dir = self._output_dir / name
        out_dir.mkdir(parents=True, exist_ok=True)

        events_path = out_dir / 'events.jsonl'
        with events_path.open('w', encoding='utf-8') as f:
            for wall_t, snap in frames:
                rec = {'wall_t': round(wall_t, 4), 't': snap.get('t', 0.0), 'snapshot': snap}
                f.write(json.dumps(rec, separators=(',', ':')) + '\n')

        span_s = round(frames[-1][0] - frames[0][0], 2) if len(frames) >= 2 else 0.0
        size_bytes = events_path.stat().st_size if events_path.exists() else 0
        meta = {
            'name': name,
            'kind': 'ring_jsonl',
            'reason': safe_reason,
            'created_at': datetime.now().isoformat(timespec='seconds'),
            'frames': len(frames),
            'span_s': span_s,
            'size_bytes': size_bytes,
            'path': str(out_dir),
            'events_file': str(events_path),
        }
        (out_dir / 'meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
        with self._lock:
            self._last_dump = meta
        return meta

    def start_mcap(self, topics: list[str] | None = None, tag: str = 'mcap') -> tuple[int, dict[str, Any]]:
        """Start `ros2 bag record -s mcap` subprocess for selected topics."""
        with self._lock:
            if self._mcap_proc is not None and self._mcap_proc.poll() is None:
                return 409, {'ok': False, 'error': 'MCAP recording already active', 'status': self._mcap_status_locked()}

            ros2_bin = shutil.which('ros2')
            if not ros2_bin:
                self._mcap_last_error = 'ros2 CLI not found in PATH'
                return 503, {'ok': False, 'error': self._mcap_last_error}

            use_topics = [t for t in (topics or self._mcap_topics) if isinstance(t, str) and t.startswith('/')]
            if not use_topics:
                return 400, {'ok': False, 'error': 'No valid ROS topics provided'}

            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
            safe_tag = re.sub(r'[^a-zA-Z0-9_-]+', '_', str(tag or 'mcap'))[:20] or 'mcap'
            bag_dir = self._output_dir / f'{safe_tag}_{ts}'
            cmd = [ros2_bin, 'bag', 'record', '-s', 'mcap', '-o', str(bag_dir)] + use_topics
            try:
                proc = self._popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    start_new_session=True,
                )
            except OSError as exc:
                self._mcap_last_error = str(exc)
                return 500, {'ok': False, 'error': f'Failed to launch ros2 bag record: {exc}'}

            self._mcap_proc = proc
            self._mcap_dir = bag_dir
            self._mcap_started_wall = time.monotonic()
            self._mcap_topics_active = use_topics
            self._mcap_last_error = ''
            return 200, {'ok': True, 'status': self._mcap_status_locked()}

    def stop_mcap(self) -> tuple[int, dict[str, Any]]:
        """Gracefully stop active `ros2 bag record` subprocess so MCAP flushes cleanly."""
        with self._lock:
            proc = self._mcap_proc
            bag_dir = self._mcap_dir
            started = self._mcap_started_wall
            self._mcap_proc = None
            self._mcap_dir = None
            self._mcap_topics_active = []

        if proc is None:
            return 200, {'ok': True, 'was_recording': False}

        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGINT)
            except Exception:
                try:
                    proc.send_signal(signal.SIGINT)
                except Exception:
                    pass
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except Exception:
                    proc.kill()

        duration_s = round(max(0.0, time.monotonic() - started), 2)
        size_bytes = _dir_size_bytes(bag_dir) if bag_dir else 0
        return 200, {
            'ok': True,
            'was_recording': True,
            'name': bag_dir.name if bag_dir else '',
            'path': str(bag_dir) if bag_dir else '',
            'duration_s': duration_s,
            'size_bytes': size_bytes,
        }

    def _mcap_status_locked(self) -> dict[str, Any]:
        active = False
        if self._mcap_proc is not None:
            if self._mcap_proc.poll() is None:
                active = True
            else:
                self._mcap_proc = None
        return {
            'recording': active,
            'name': self._mcap_dir.name if (active and self._mcap_dir) else '',
            'duration_s': round(time.monotonic() - self._mcap_started_wall, 1) if active else 0.0,
            'size_bytes': _dir_size_bytes(self._mcap_dir) if (active and self._mcap_dir) else 0,
            'topics_count': len(self._mcap_topics_active) if active else len(self._mcap_topics),
            'ros2_available': shutil.which('ros2') is not None,
            'last_error': self._mcap_last_error,
        }

    def list_captures(self, limit: int = 12) -> list[dict[str, Any]]:
        if not self._output_dir.exists():
            return []
        entries = []
        for child in sorted(self._output_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not child.is_dir():
                continue
            meta_file = child / 'meta.json'
            if meta_file.exists():
                try:
                    meta = json.loads(meta_file.read_text(encoding='utf-8'))
                    meta['downloadable'] = (child / 'events.jsonl').exists()
                    entries.append(meta)
                    continue
                except Exception:
                    pass
            # Check if it's an MCAP rosbag2 directory
            mcap_files = list(child.glob('*.mcap'))
            if mcap_files or (child / 'metadata.yaml').exists():
                entries.append({
                    'name': child.name,
                    'kind': 'rosbag2_mcap',
                    'reason': 'mcap',
                    'created_at': datetime.fromtimestamp(child.stat().st_mtime).isoformat(timespec='seconds'),
                    'size_bytes': _dir_size_bytes(child),
                    'path': str(child),
                    'downloadable': False,
                })
            if len(entries) >= limit:
                break
        return entries[:limit]

    def resolve_download_file(self, name: str) -> Path | None:
        """Return safe `events.jsonl` path for a named ring capture, or None."""
        if not name or not _SAFE_NAME_RE.match(name) or '..' in name:
            return None
        candidate = (self._output_dir / name / 'events.jsonl').resolve()
        try:
            candidate.relative_to(self._output_dir.resolve())
        except ValueError:
            return None
        return candidate if candidate.is_file() else None

    def status(self) -> dict[str, Any]:
        with self._lock:
            n = len(self._ring)
            span_s = round(self._ring[-1][0] - self._ring[0][0], 1) if n >= 2 else 0.0
            return {
                'ring': {
                    'frames': n,
                    'max_frames': self._maxlen,
                    'span_s': span_s,
                    'window_s': self._ring_seconds,
                    'sample_hz': self._sample_hz,
                    'auto_dump_on_estop': self._auto_dump_on_estop,
                    'last_dump': self._last_dump,
                },
                'mcap': self._mcap_status_locked(),
                'output_dir': str(self._output_dir),
                'captures': self.list_captures(limit=10),
            }
