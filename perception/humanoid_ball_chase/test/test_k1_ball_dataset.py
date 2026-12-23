"""Pure-function tests for scripts/k1_ball_dataset.py (no ROS, no model)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "k1_ball_dataset.py"
if not SCRIPT.exists():
    pytest.skip("scripts/ not available", allow_module_level=True)
spec = importlib.util.spec_from_file_location("k1_ball_dataset", SCRIPT)
ds = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ds)


def test_decode_rgb8_swaps_channels_and_honours_row_padding():
    rgb = np.zeros((2, 2, 3), np.uint8)
    rgb[0, 1] = (10, 20, 30)
    padded = np.zeros((2, 8), np.uint8)
    padded[:, :6] = rgb.reshape(2, 6)
    out = ds.decode_bgr(padded.tobytes(), 2, 2, 8, "rgb8")
    assert out[0, 1].tolist() == [30, 20, 10]


def test_decode_rejects_bad_buffers():
    with pytest.raises(ValueError):
        ds.decode_bgr(b"\0" * 10, 4, 4, 4, "nv12")
    with pytest.raises(ValueError):
        ds.decode_bgr(b"\0" * 16, 4, 4, 4, "mono8")


@pytest.mark.parametrize("size", [200, 320, 448, 544, 1280])
def test_tiles_cover_the_axis_with_overlap(size):
    starts = ds.tile_origins(size)
    assert starts[0] == 0 and starts[-1] + ds.TILE >= size
    assert all(b - a <= ds.TILE * 0.75 + 1 for a, b in zip(starts, starts[1:]))


def fake_detector():
    """Finds the marked ball box in any crop by its pixel extent, cut off at crop edges."""
    def detect(rgb):
        ys, xs = np.nonzero(rgb[:, :, 0])
        if not len(xs):
            return []
        x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        return [(0.5, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)]
    return detect


@pytest.mark.parametrize("x,y", [(0, 0), (218, 122), (315, 200), (532, 436)])
def test_propose_returns_one_whole_ball_in_image_coordinates(x, y):
    rgb = np.zeros((448, 544, 3), np.uint8)
    rgb[y:y + 12, x:x + 12] = 255
    boxes = ds.propose(fake_detector(), rgb)
    assert len(boxes) == 1
    assert boxes[0][1:] == pytest.approx((x + 6, y + 6, 12, 12))


def test_yolo_line_is_clipped_to_the_image():
    values = [float(v) for v in ds.yolo_line((0.9, 0, 50, 20, 10), 100, 100).split()]
    assert values == pytest.approx([0, 0.05, 0.5, 0.1, 0.1])
