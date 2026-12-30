"""Offline test of scripts/cyber_hud/hud_web_bridge.py."""
import importlib.util
from pathlib import Path

import cv2
import numpy as np


def test_cyber_hud_downscales_high_res_rgb_stream():
    hud_path = Path(__file__).resolve().parents[3] / 'scripts' / 'cyber_hud' / 'hud_web_bridge.py'
    spec = importlib.util.spec_from_file_location('hud_web_bridge_test', hud_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    store = mod.TelemetryStore(source='ros2', jpeg_quality=75, max_rgb_width=640)
    hi_res = np.zeros((1080, 1920, 3), dtype=np.uint8)
    store.update_rgb_raw(hi_res.tobytes(), 1920, 1080, 'rgb8')
    seq, jpeg = store.get_rgb_jpeg()
    assert seq == 1 and jpeg is not None
    decoded = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[:2] == (360, 640)
    snap = store.snapshot()
    assert snap['rgb_meta']['w'] == 1920
    assert snap['rgb_meta']['h'] == 1080
    assert snap['rgb_meta']['stream_w'] == 640
    assert snap['rgb_meta']['stream_h'] == 360
