# Humanoid Soccer Tactical Benchmark Report

- **Generated**: `2026-12-14T01:29:26`
- **Git Revision**: `0db0e77c-dirty`
- **Tier**: `tier_a_deterministic_kinematic_bt` (`20.0 Hz`)
- **BT XML**: `/home/rcli/Github/Humanoid_ros2_simulation/control/humanoid_task_bt/config/soccer_bt.xml`
- **Raw JSON**: `evaluation/soccer_bench/results/soccer_bench_post_orbit_fix_20261214_012926.json`

## Summary

| Metric | Value | Δ vs Baseline |
|---|---|---|
| Pass Rate | **6/6 (100.0%)** | +16.70% ✅ |
| Mean Score | **98.3 / 100** | +9.20 ✅ |
| Worst BT Tick p99 | **182.8 µs** | +71.00 µs ⚠️ |

## Scenario Breakdown

| Scenario | Pass | Score | Sim Time (s) | Kick Err (°) | Orbit / Guard / Glance ticks | Estop Viol | Tick Mean / p99 (µs) | Δ Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `S1_static_chase_kick` | PASS | 98.6 | 11.55 | 9.1 | 0 / 0 / 0 | 0 | 75.0 / 182.8 | 0 |
| `S2_rolling_intercept` | PASS | 98.9 | 10.80 | 4.1 | 0 / 0 / 0 | 0 | 96.1 / 175.0 | 0 |
| `S3_orbit_behind_ball` | PASS | 94.9 | 20.80 | 7.6 | 301 / 0 / 0 | 0 | 50.7 / 121.5 | +54.90 ✅ |
| `S4_field_boundary_guard` | PASS | 100.0 | 25.00 | — | 163 / 231 / 0 | 0 | 32.2 / 62.3 | 0 |
| `S5_active_glance_high_sigma` | PASS | 97.2 | 15.05 | 2.2 | 0 / 0 / 10 | 0 | 36.6 / 73.3 | 0 |
| `S6_loss_search_and_estop_safety` | PASS | 100.0 | 14.00 | — | 0 / 0 / 0 | 0 | 54.5 / 98.8 | 0 |

## Scenario Notes

- **`S1_static_chase_kick`** — Static ball straight chase, foot alignment, settle, and goal kick (`kicks=1`, `final_ball_dist=0.345m`, `max_overrun=0.0m`, notes: `all checks passed`)
- **`S2_rolling_intercept`** — Cross-rolling ball with turf friction; intercept, align, and kick (`kicks=1`, `final_ball_dist=0.345m`, `max_overrun=0.0m`, notes: `all checks passed`)
- **`S3_orbit_behind_ball`** — Robot starts facing away from goal; must orbit behind ball before kicking (`kicks=1`, `final_ball_dist=0.341m`, `max_overrun=0.0m`, notes: `all checks passed`)
- **`S4_field_boundary_guard`** — Robot outside safe field margin recovers inward without oscillation (`kicks=0`, `final_ball_dist=0.439m`, `max_overrun=0.13m`, notes: `all checks passed`)
- **`S5_active_glance_high_sigma`** — Far chase with localization drift triggers periodic landmark glance (`kicks=1`, `final_ball_dist=0.346m`, `max_overrun=0.0m`, notes: `all checks passed`)
- **`S6_loss_search_and_estop_safety`** — Mid-chase ball loss enters timed search; sudden estop enforces zero-velocity invariant (`kicks=0`, `final_ball_dist=0.765m`, `max_overrun=0.0m`, notes: `all checks passed`)

## Reproduce

```bash
source /opt/ros/jazzy/setup.bash && source install/setup.bash
python3 evaluation/soccer_bench/run_bench.py
# Compare against a saved baseline:
python3 evaluation/soccer_bench/run_bench.py --compare evaluation/soccer_bench/results/soccer_bench_post_orbit_fix_20261214_012926.json
```
