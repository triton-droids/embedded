#!/usr/bin/env python3
"""Unit tests for Cyber-HUD tactical telemetry & BlackboxRecorder."""

from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

HUD_DIR = Path(__file__).resolve().parent
if str(HUD_DIR) not in sys.path:
    sys.path.insert(0, str(HUD_DIR))

from blackbox_recorder import BlackboxRecorder  # noqa: E402
from hud_web_bridge import MotorProxy, TelemetryStore, make_handler  # noqa: E402


def test_telemetry_store_tactical_fields_and_costmap_ball_position():
    store = TelemetryStore(source='test')
    store.update_leg_odom(0.0, 0.0, 0.0, 0.0)
    store.update_ball_status({
        'world_model': {
            'status': 'tracking',
            'position': [1.0, 0.5],
            'position_cov': [0.04, 0.01, 0.09],
            'chase_point': [1.2, 0.6],
            'lead': True,
        }
    })
    store.update_global_pose(1.5, -0.5, 0.4, 0.02, 0.005, 0.03)
    store.update_global_status({'sigma_xy': 0.14, 'status': 'locked'})
    store.update_goal_pose('field', 4.5, 0.0)
    store.update_global_path([[0.0, 0.0], [1.0, 0.5]])

    grid = np.zeros((40, 40), dtype=np.int8)
    grid[20, 25] = 100
    store.update_costmap(grid, ox=-1.0, oy=-1.0, res=0.1)
    store.update_track_grid(grid, ox=-1.0, oy=-1.0, res=0.1)

    snap = store.snapshot()
    assert snap['global_pose']['x'] == 1.5
    assert snap['global_pose']['cov'] == [0.02, 0.005, 0.03]
    assert snap['global_status']['sigma_xy'] == 0.14
    assert snap['goal_pose'] == {'frame': 'field', 'x': 4.5, 'y': 0.0}
    assert len(snap['track_obs']) == 1
    assert len(snap['global_path']) == 2
    assert len(snap['astar_path']) >= 2


def test_blackbox_ring_dump_auto_estop_and_path_traversal(tmp_path: Path):
    store = TelemetryStore(source='test')
    bb = BlackboxRecorder(store, output_dir=tmp_path, ring_seconds=10.0, sample_hz=10.0, auto_dump_on_estop=True)

    # Normal samples do not auto-dump
    assert bb.sample_once() is None
    assert bb.sample_once() is None

    # Rising edge of estop triggers automatic dump
    store.update_estop(True)
    auto_meta = bb.sample_once()
    assert auto_meta is not None
    assert auto_meta['reason'] == 'estop_auto'
    assert auto_meta['frames'] == 3
    events_file = Path(auto_meta['events_file'])
    assert events_file.is_file()
    lines = [json.loads(line) for line in events_file.read_text(encoding='utf-8').splitlines()]
    assert len(lines) == 3
    assert lines[-1]['snapshot']['estop'] is True

    # Manual dump works and appears in captures list
    manual = bb.dump_ring(reason='manual_check')
    assert manual['frames'] == 3
    caps = bb.list_captures()
    names = [c['name'] for c in caps]
    assert manual['name'] in names
    assert auto_meta['name'] in names

    # Download resolution blocks path traversal
    assert bb.resolve_download_file(manual['name']) == Path(manual['events_file']).resolve()
    assert bb.resolve_download_file('../etc/passwd') is None
    assert bb.resolve_download_file('bad/name') is None


def test_blackbox_mcap_lifecycle_mocked(tmp_path: Path, monkeypatch):
    class FakeProc:
        def __init__(self):
            self.pid = 99999
            self._rc = None

        def poll(self):
            return self._rc

        def send_signal(self, _sig):
            self._rc = 0

        def wait(self, timeout=None):
            self._rc = 0
            return 0

    launched = []

    def fake_popen(cmd, **_kwargs):
        launched.append(cmd)
        return FakeProc()

    monkeypatch.setattr('blackbox_recorder.shutil.which', lambda _name: '/opt/ros/jazzy/bin/ros2')
    monkeypatch.setattr('blackbox_recorder.os.getpgid', lambda _pid: 99999)
    monkeypatch.setattr('blackbox_recorder.os.killpg', lambda _pgid, _sig: None)

    store = TelemetryStore(source='test')
    bb = BlackboxRecorder(store, output_dir=tmp_path, popen_fn=fake_popen)

    code, res = bb.start_mcap(topics=['/safety/estop', '/task_bt/state'], tag='unit')
    assert code == 200 and res['ok'] is True
    assert launched and launched[0][:4] == ['/opt/ros/jazzy/bin/ros2', 'bag', 'record', '-s']
    assert bb.status()['mcap']['recording'] is True

    # Duplicate start rejected with 409
    code2, _ = bb.start_mcap()
    assert code2 == 409

    code3, stop_res = bb.stop_mcap()
    assert code3 == 200 and stop_res['was_recording'] is True
    assert bb.status()['mcap']['recording'] is False


def test_http_blackbox_endpoints_and_same_origin(tmp_path: Path):
    store = TelemetryStore(source='test')
    motor_proxy = MotorProxy(store, motor_url='http://127.0.0.1:1', enable_actions=False)
    bb = BlackboxRecorder(store, output_dir=tmp_path)
    bb.sample_once()

    stop_ev = threading.Event()
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(store, motor_proxy, 10.0, stop_ev, blackbox=bb))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f'http://127.0.0.1:{port}'
        # GET status
        with urllib.request.urlopen(f'{base}/api/blackbox/status', timeout=2) as r:
            st = json.loads(r.read().decode())
            assert st['ring']['frames'] == 1

        # Cross-origin POST rejected with 403
        bad_req = urllib.request.Request(
            f'{base}/api/blackbox/dump',
            data=b'{}',
            headers={'Content-Type': 'application/json', 'Origin': 'http://evil.example:9999'},
            method='POST',
        )
        try:
            urllib.request.urlopen(bad_req, timeout=2)
            assert False, 'Expected HTTP 403'
        except urllib.error.HTTPError as e:
            assert e.code == 403

        # Same-origin POST succeeds and download works
        good_req = urllib.request.Request(
            f'{base}/api/blackbox/dump',
            data=json.dumps({'reason': 'http_test'}).encode(),
            headers={'Content-Type': 'application/json', 'Origin': base},
            method='POST',
        )
        with urllib.request.urlopen(good_req, timeout=2) as r:
            res = json.loads(r.read().decode())
            assert res['ok'] is True
            name = res['capture']['name']

        with urllib.request.urlopen(f'{base}/api/blackbox/download?name={name}', timeout=2) as r:
            body = r.read().decode()
            assert '"snapshot"' in body
    finally:
        stop_ev.set()
        server.shutdown()
        server.server_close()
        t.join(timeout=2)
