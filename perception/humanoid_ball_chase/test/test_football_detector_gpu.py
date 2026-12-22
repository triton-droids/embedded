"""TensorRT (device='gpu') must give the same football as ONNX Runtime CPU.

Skipped where no engine was built (scripts/build_ball_chase_engines.sh).
"""
import json
from pathlib import Path

import numpy as np
import pytest

from humanoid_ball_chase.football_detector import FootballDetector, engine_path
from humanoid_ball_chase.assets import assets_directory

MODELS = sorted(p for p in assets_directory().glob('*.onnx'))


def _frame():
    """A football-like disc on a pitch-green background with flat 1.8 m depth."""
    import cv2
    rgb = np.full((240, 424, 3), (30, 95, 28), np.uint8)
    cv2.circle(rgb, (200, 110), 13, (240, 240, 240), -1)
    for dx, dy in ((0, 0), (-7, -6), (7, -6), (-6, 7), (6, 7)):
        cv2.circle(rgb, (200 + dx, 110 + dy), 3, (10, 10, 10), -1)
    depth = np.full((240, 424), 1.8, np.float32)
    k = [216.0, 0, 211.5, 0, 216.0, 119.5, 0, 0, 1]
    return rgb, depth, k


@pytest.mark.parametrize('onnx', MODELS, ids=[p.stem for p in MODELS])
def test_gpu_matches_cpu(onnx):
    if not engine_path(onnx).exists():
        pytest.skip(f'no engine for {onnx.name}')
    cpu, gpu = FootballDetector(str(onnx), device='cpu'), FootballDetector(str(onnx), device='gpu')
    rgb = np.random.default_rng(0).integers(0, 255, (1, 3, 640, 640)).astype(np.float32) / 255
    a, b = cpu._infer(rgb)[0], gpu._infer(rgb)[0]
    assert a.shape == b.shape
    assert np.abs(a[4:] - b[4:]).max() < 0.02               # class scores, FP16 vs FP32
    confident = a[4:].max(axis=0) > 0.25                     # boxes of near-zero score may drift
    assert np.abs(a[:4, confident] - b[:4, confident]).max(initial=0) < 1.0   # pixels of 640 input
    frame = _frame()
    ra, rb = cpu.detect(*frame), gpu.detect(*frame)
    assert (ra is None) == (rb is None)
    if ra is not None:
        assert np.allclose(ra[:2], rb[:2], atol=1.0)
        assert abs(cpu.last_confidence - gpu.last_confidence) < 0.02


def test_gpu_rejects_engine_from_other_onnx(tmp_path):
    onnx = next((p for p in MODELS if engine_path(p).exists()), None)
    if onnx is None:
        pytest.skip('no engine built')
    copy = tmp_path / onnx.name
    engine = engine_path(copy)
    engine.write_bytes(engine_path(onnx).read_bytes())
    Path(str(engine) + '.json').write_text(json.dumps({'onnx_sha256': '0' * 64}))
    copy.write_bytes(onnx.read_bytes())
    with pytest.raises(ValueError, match='different ONNX'):
        FootballDetector(str(copy), device='gpu')


def test_gpu_without_engine_names_the_build_script(tmp_path):
    copy = tmp_path / MODELS[0].name
    copy.write_bytes(MODELS[0].read_bytes())
    with pytest.raises(FileNotFoundError, match='build_ball_chase_engines.sh'):
        FootballDetector(str(copy), device='gpu')


def test_auto_device_falls_back_to_cpu_and_supports_none_depth(tmp_path):
    import cv2
    from humanoid_ball_chase.depth_projection import MonocularDepthConfig

    td_onnx = assets_directory() / 'td-perception.onnx'
    copy = tmp_path / td_onnx.name
    copy.write_bytes(td_onnx.read_bytes())
    det = FootballDetector(
        str(copy),
        confidence=0.25,
        device='auto',
        mono_size_cfg=MonocularDepthConfig(enabled=True, ball_diameter_m=0.19),
    )
    assert det.device == 'cpu'
    assert det.fallback_reason is not None
    # High-contrast soccer ball on green turf (1280x720) with depth_m=None.
    rgb = np.full((720, 1280, 3), (38, 135, 42), np.uint8)
    cv2.circle(rgb, (640, 420), 42, (245, 245, 245), -1)
    for dx, dy in ((0, 0), (-20, -14), (20, -14), (-16, 20), (16, 20)):
        cv2.circle(rgb, (640 + dx, 420 + dy), 9, (25, 25, 25), -1)
    k = [931.0, 0.0, 640.0, 0.0, 931.0, 360.0, 0.0, 0.0, 1.0]
    res = det.detect(rgb, None, k)
    assert res is not None, 'Expected real ONNX monocular detection with depth_m=None'
    assert det.last_depth_source == 'mono_size'
    assert det.last_depth_is_center is True
    assert 1.0 < res[4] < 4.0


def test_gpu_image_path_matches_tensor_path():
    """run_image (one pass into the pinned buffer) == the float32 tensor path."""
    onnx = next((p for p in MODELS if engine_path(p).exists()), None)
    if onnx is None:
        pytest.skip('no engine built')
    gpu = FootballDetector(str(onnx), device='gpu')
    image = np.random.default_rng(1).integers(0, 256, (640, 640, 3)).astype(np.uint8)
    tensor = np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    expected = gpu._runner.run(tensor).copy()
    got = gpu._runner.run_image(image)
    assert np.array_equal(gpu._runner.h_in, tensor)
    assert np.array_equal(got, expected)


def test_gpu_cuda_graph_matches_plain_enqueue():
    """The captured CUDA graph gives the same output as launching layer by layer."""
    onnx = next((p for p in MODELS if engine_path(p).exists()), None)
    if onnx is None:
        pytest.skip('no engine built')
    gpu = FootballDetector(str(onnx), device='gpu')
    runner = gpu._runner
    if runner.graph is None:
        pytest.skip('CUDA graph capture not available')
    image = np.random.default_rng(2).integers(0, 256, (640, 640, 3)).astype(np.uint8)
    graph_out = runner.run_image(image)
    plain_out = runner._execute(use_graph=False)
    assert np.array_equal(graph_out, plain_out)
    image2 = np.random.default_rng(3).integers(0, 256, (640, 640, 3)).astype(np.uint8)
    assert not np.array_equal(runner.run_image(image2), graph_out)  # the graph reads new input
