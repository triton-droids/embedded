"""Unit tests for pico_head_bridge (clock drift correction, parsing, safety limits)."""
import math
import numpy as np

from humanoid_bringup.pico_head_bridge import (
    CENTER_TICK,
    HARD_MAX_SPEED_RAD_S,
    TICKS_US_MOD,
    ClockDriftEstimator,
    clamp_rad,
    cosine_waypoints,
    parse_imu_line,
    parse_joint_line,
    rad_to_tick,
    tick_to_rad,
)


def test_clock_drift_estimator_compensates_50ppm_and_stays_monotonic():
    est = ClockDriftEstimator(window_size=100, max_ppm=1000.0)
    rng = np.random.default_rng(42)
    t0_ns = 1_700_000_000_000_000_000
    drift = 1.0 + 53e-6  # +53 ppm like measured Pico crystal
    stamps = []
    for i in range(400):
        pico_us = (i * 4854) % TICKS_US_MOD
        true_host_ns = t0_ns + int(round(i * 4854 * 1000.0 * drift))
        noisy_host_ns = true_host_ns + int(rng.normal(0.0, 150_000.0))  # 0.15 ms USB jitter
        stamps.append(est.update(pico_us, noisy_host_ns))

    diffs_ns = np.diff(stamps)
    assert np.all(diffs_ns > 0), "Timestamps must be strictly monotonic"
    # After warm-up window, residual dt jitter should be tightly bounded (< 0.5 ms)
    tail_dt_ms = diffs_ns[120:] / 1e6
    assert abs(tail_dt_ms.mean() - 4.854 * drift) < 0.02
    assert tail_dt_ms.std() < 0.2


def test_clock_drift_estimator_handles_30bit_ticks_wrap():
    est = ClockDriftEstimator(window_size=40)
    t0_ns = 2_000_000_000_000_000_000
    start_us = TICKS_US_MOD - 50_000
    stamps = []
    for i in range(60):
        raw_us = (start_us + i * 5000) % TICKS_US_MOD
        host_ns = t0_ns + i * 5_000_000
        stamps.append(est.update(raw_us, host_ns))
    diffs_ms = np.diff(stamps) / 1e6
    assert np.all(diffs_ms > 4.0) and np.all(diffs_ms < 6.0)


def test_line_parsers():
    assert parse_imu_line("I 123456 10 -20 30 100 -200 8192") == (
        123456, 10, -20, 30, 100, -200, 8192
    )
    assert parse_imu_line("READY who=0x6c") is None
    assert parse_joint_line("J 999 2048 1900 1 0") == (999, 2048, 1900, True, False)
    assert parse_joint_line("J bad") is None


def test_servo_conversions_and_safety_waypoints():
    assert rad_to_tick(0.0) == CENTER_TICK
    assert abs(tick_to_rad(rad_to_tick(0.5)) - 0.5) < 0.002
    assert clamp_rad(3.0, -1.65, 1.65) == 1.65

    wps = cosine_waypoints(1.0, 0.0, speed_rad_s=5.0, dt=0.02)  # clamped to HARD_MAX_SPEED_RAD_S
    assert math.isclose(wps[-1], 0.0, abs_tol=1e-6)
    max_step_speed = max(abs(b - a) / 0.02 for a, b in zip([1.0] + wps[:-1], wps))
    assert max_step_speed <= HARD_MAX_SPEED_RAD_S + 0.05
