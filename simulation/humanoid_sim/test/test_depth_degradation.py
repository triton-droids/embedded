import numpy as np
import pytest

from humanoid_sim.depth_degradation import DepthDegrader, DepthDegradationSettings


FX_PX = 500.0
SHAPE = (240, 320)


def _textured_rgb() -> np.ndarray:
    yy, xx = np.indices(SHAPE)
    checker = ((xx // 4 + yy // 4) & 1).astype(np.uint8) * 255
    return np.repeat(checker[..., None], 3, axis=2)


def test_ideal_is_an_exact_passthrough():
    depth = np.linspace(0.1, 7.0, np.prod(SHAPE), dtype=np.float32).reshape(SHAPE)
    output = DepthDegrader(DepthDegradationSettings(model='ideal'), FX_PX).apply(depth)
    assert output is depth


def test_same_seed_and_frame_are_pixelwise_reproducible():
    settings = DepthDegradationSettings(model='d435_passive', seed=17)
    depth = np.full(SHAPE, 2.0, np.float32)
    rgb = np.full((*SHAPE, 3), 96, np.uint8)
    first = DepthDegrader(settings, FX_PX).apply(depth, rgb, frame_idx=23)
    second = DepthDegrader(settings, FX_PX).apply(depth, rgb, frame_idx=23)
    assert np.array_equal(first, second)


@pytest.mark.parametrize('distance_m', [1.0, 2.0, 3.0, 4.0])
def test_disparity_noise_matches_theoretical_depth_sigma(distance_m):
    settings = DepthDegradationSettings(
        model='d435_passive', hole_prob=0.0, edge_fly_prob=0.0,
        speckle_drop_prob=0.0, seed=5)
    output = DepthDegrader(settings, FX_PX).apply(
        np.full(SHAPE, distance_m, np.float32), _textured_rgb(), frame_idx=9)
    samples = output[output > 0.0]
    measured = float(np.std(samples))
    expected = distance_m**2 * settings.disparity_noise_px / (FX_PX * settings.baseline_m)
    assert measured == pytest.approx(expected, rel=0.15)


def test_low_texture_has_many_more_holes_than_high_texture():
    settings = DepthDegradationSettings(model='d435_passive', seed=11)
    depth = np.full(SHAPE, 2.0, np.float32)
    low = np.full((*SHAPE, 3), 128, np.uint8)
    low_output = DepthDegrader(settings, FX_PX).apply(depth, low, frame_idx=4)
    high_output = DepthDegrader(settings, FX_PX).apply(depth, _textured_rgb(), frame_idx=4)
    low_holes = float(np.mean(low_output == 0.0))
    high_holes = float(np.mean(high_output == 0.0))
    assert 0.40 < low_holes < 0.80
    assert high_holes < 0.10
    assert low_holes > high_holes + 0.30


def test_passive_model_clips_sensor_range():
    depth = np.array([[0.279, 0.28, 6.0, 6.001]], dtype=np.float32)
    settings = DepthDegradationSettings(
        model='d435_passive', disparity_noise_px=0.0,
        low_texture_disparity_noise_px=0.0, hole_prob=0.0,
        edge_fly_prob=0.0, speckle_drop_prob=0.0)
    output = DepthDegrader(settings, FX_PX).apply(depth)
    assert output[0, 0] == 0.0
    assert output[0, 3] == 0.0
    assert output[0, 1] == pytest.approx(0.28)
    assert output[0, 2] == pytest.approx(6.0)
