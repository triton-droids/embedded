"""The CPU detector's search around the last ball, without real images."""
import hashlib
import json

import numpy as np
import pytest

pytest.importorskip('onnxruntime')
from humanoid_ball_chase.assets import assets_directory
from humanoid_ball_chase.football_detector import FootballDetector

IMAGE = np.zeros((448, 544, 3), np.uint8)
K = [212., 0., 272., 0., 212., 224., 0., 0., 1.]


@pytest.fixture
def det():
    """A detector whose networks are replaced by a ball (or none) at self.ball."""
    d = FootballDetector('td-perception-vio-544x640.onnx', near_model_path='td-perception-vio-320x320.onnx',
                         clock=lambda: d.now)
    d.now, d.ball, d.calls, d.near_blind = 100.0, (200., 300., 30., 30.), [], False

    def boxes(img, session=None, input_hw=None):
        near = session is not None
        d.calls.append('near' if near else 'full')
        if d.ball is None or (near and d.near_blind):
            return []
        u, v, bw, bh = d.ball
        if near:  # as _detect_near cuts it
            _, lu, lv, *_ = d._last_box
            u -= min(max(round(lu - 136), 0), 544 - 272)
            v -= min(max(round(lv - 136), 0), 448 - 272)
            assert img.shape == (272, 272, 3)  # enlarged as the whole image is
            if not (0 <= u < 272 and 0 <= v < 272):
                return []
        return [(0.9, u, v, bw, bh)]
    d._detect_boxes = boxes

    def look(dt=0.2):
        d.now += dt
        d.calls.clear()
        return d.detect(IMAGE, np.full((448, 544), 1.5, np.float32), K)
    d.look = look
    return d


def test_near_after_a_ball_and_the_whole_image_every_second(det):
    seen = []
    for _ in range(11):
        assert det.look()[:2] == pytest.approx((200., 300.))
        seen.append(det.calls[:])
    assert seen[0] == ['full'] and seen[1:5] == [['near']] * 4
    assert seen.count(['full']) == 3


def test_falls_back_to_the_whole_image_at_once(det):
    det.look()
    det.near_blind = True
    assert det.look()[:2] == pytest.approx((200., 300.))
    assert det.calls == ['near', 'full'] and det.last_search == 'full'
    det.ball = None
    assert det.look() is None and det.calls == ['near', 'full']
    assert det.look() is None and det.calls == ['full']  # nothing to look near of


@pytest.mark.parametrize('ball,dt', [((200., 300., 200., 200.), 0.2),  # too large for the crop
                                     ((200., 300., 30., 30.), 1.2)])   # seen too long ago
def test_whole_image_when_near_does_not_fit(det, ball, dt):
    det.ball = ball
    det.look()
    det.look(dt)
    assert det.calls == ['full']


def test_a_box_cut_by_the_crop_is_not_used(det):
    det.look()
    det.ball = (334., 300., 30., 30.)  # the crop ends at 336
    assert det.look()[:2] == pytest.approx((334., 300.)) and det.calls == ['near', 'full']


def test_resized_models_match_their_record():
    record = json.loads((assets_directory() / 'VIO_RESIZED_SOURCE.json').read_text())
    for name, size in (('td-perception-vio-544x640.onnx', (544, 640)), ('td-perception-vio-320x320.onnx', (320, 320))):
        data = (assets_directory() / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == record[name]['sha256']
        assert FootballDetector(name).input_hw == size
