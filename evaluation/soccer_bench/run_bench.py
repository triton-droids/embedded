#!/usr/bin/env python3
"""Deterministic Soccer Tactical Benchmark Runner & Markdown Report Generator.

Runs the compiled C++ `soccer_bt_bench` closed-loop benchmark against
`control/humanoid_task_bt/config/soccer_bt.xml`, stores a timestamped JSON
snapshot in `evaluation/soccer_bench/results/`, optionally compares against a
previous baseline JSON, and writes `evaluation/soccer_bench/REPORT.md`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_XML = REPO_ROOT / 'control' / 'humanoid_task_bt' / 'config' / 'soccer_bt.xml'
DEFAULT_RESULTS_DIR = BENCH_DIR / 'results'
DEFAULT_REPORT = BENCH_DIR / 'REPORT.md'


def find_bench_binary() -> Path | None:
    candidates = [
        REPO_ROOT / 'install' / 'humanoid_task_bt' / 'lib' / 'humanoid_task_bt' / 'soccer_bt_bench',
        REPO_ROOT / 'build' / 'humanoid_task_bt' / 'soccer_bt_bench',
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def git_short_rev() -> str:
    try:
        out = subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'],
            cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL,
        ).strip()
        dirty = subprocess.call(
            ['git', 'diff', '--quiet'], cwd=REPO_ROOT,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ) != 0
        return f'{out}{"-dirty" if dirty else ""}'
    except Exception:
        return 'unknown'


def format_delta(cur: float | None, base: float | None, unit: str = '', invert: bool = False) -> str:
    if cur is None or base is None:
        return '—'
    diff = cur - base
    if abs(diff) < 1e-6:
        return f'0{unit}'
    sign = '+' if diff > 0 else ''
    good = (diff < 0) if invert else (diff > 0)
    mark = '✅' if good else '⚠️'
    return f'{sign}{diff:.2f}{unit} {mark}'


def build_markdown(report: dict[str, Any], baseline: dict[str, Any] | None, json_path: Path) -> str:
    base_by_id = {s['id']: s for s in baseline.get('scenarios', [])} if baseline else {}
    lines = [
        '# Humanoid Soccer Tactical Benchmark Report',
        '',
        f'- **Generated**: `{report["generated_at"]}`',
        f'- **Git Revision**: `{report["git_rev"]}`',
        f'- **Tier**: `{report["tier"]}` (`{report["hz"]} Hz`)',
        f'- **BT XML**: `{report["xml_path"]}`',
        f'- **Raw JSON**: `{json_path.relative_to(REPO_ROOT)}`',
        '',
        '## Summary',
        '',
        '| Metric | Value |' + (' Δ vs Baseline |' if baseline else ''),
        '|---|---|' + ('---|' if baseline else ''),
        f'| Pass Rate | **{report["passed_scenarios"]}/{report["total_scenarios"]} ({report["pass_rate"]}%)** |'
        + (f' {format_delta(report["pass_rate"], baseline.get("pass_rate"), "%")} |' if baseline else ''),
        f'| Mean Score | **{report["mean_score"]} / 100** |'
        + (f' {format_delta(report["mean_score"], baseline.get("mean_score"))} |' if baseline else ''),
        f'| Worst BT Tick p99 | **{report["max_tick_p99_us"]} µs** |'
        + (f' {format_delta(report["max_tick_p99_us"], baseline.get("max_tick_p99_us"), " µs", invert=True)} |' if baseline else ''),
        '',
        '## Scenario Breakdown',
        '',
        '| Scenario | Pass | Score | Sim Time (s) | Kick Err (°) | Orbit / Guard / Glance ticks | Estop Viol | Tick Mean / p99 (µs) |'
        + (' Δ Score |' if baseline else ''),
        '|---|---:|---:|---:|---:|---:|---:|---:|' + ('---:|' if baseline else ''),
    ]

    for sc in report['scenarios']:
        status = 'PASS' if sc['passed'] else 'FAIL'
        k_err = '—' if sc['goal_err_at_kick_deg'] is None else f'{sc["goal_err_at_kick_deg"]:.1f}'
        tactics = f'{sc["orbit_ticks"]} / {sc["boundary_ticks"]} / {sc["glance_ticks"]}'
        lat = f'{sc["tick_us_mean"]:.1f} / {sc["tick_us_p99"]:.1f}'
        row = (
            f'| `{sc["id"]}` | {status} | {sc["score"]:.1f} | {sc["sim_time_s"]:.2f} | {k_err} | '
            f'{tactics} | {sc["estop_violations"]} | {lat} |'
        )
        if baseline:
            b = base_by_id.get(sc['id'])
            row += f' {format_delta(sc["score"], b["score"] if b else None)} |'
        lines.append(row)

    lines += [
        '',
        '## Scenario Notes',
        '',
    ]
    for sc in report['scenarios']:
        note_txt = ', '.join(sc.get('notes') or []) or 'all checks passed'
        lines.append(
            f'- **`{sc["id"]}`** — {sc["description"]} '
            f'(`kicks={sc["kicks"]}`, `final_ball_dist={sc["final_ball_dist_m"]}m`, '
            f'`max_overrun={sc["max_field_overrun_m"]}m`, notes: `{note_txt}`)'
        )

    lines += [
        '',
        '## Reproduce',
        '',
        '```bash',
        'source /opt/ros/jazzy/setup.bash && source install/setup.bash',
        'python3 evaluation/soccer_bench/run_bench.py',
        '# Compare against a saved baseline:',
        f'python3 evaluation/soccer_bench/run_bench.py --compare {json_path.relative_to(REPO_ROOT)}',
        '```',
        '',
    ]
    return '\n'.join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description='Run deterministic Humanoid Soccer BT Benchmark')
    ap.add_argument('--xml', type=Path, default=DEFAULT_XML, help='Path to soccer_bt.xml')
    ap.add_argument('--hz', type=float, default=20.0, help='Closed-loop tick rate Hz (default 20)')
    ap.add_argument('--results-dir', type=Path, default=DEFAULT_RESULTS_DIR, help='Output JSON directory')
    ap.add_argument('--report', type=Path, default=DEFAULT_REPORT, help='Output Markdown report path')
    ap.add_argument('--compare', type=Path, default=None, help='Optional baseline JSON for A/B diff')
    ap.add_argument('--tag', default='baseline', help='Short tag appended to saved JSON filename')
    args = ap.parse_args()

    binary = find_bench_binary()
    if binary is None:
        print(
            '[soccer_bench] soccer_bt_bench binary not found. Build it first:\n'
            '  source /opt/ros/jazzy/setup.bash && colcon build --symlink-install --packages-select humanoid_task_bt',
            file=sys.stderr,
        )
        return 2

    args.results_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_json = args.results_dir / f'soccer_bench_{args.tag}_{ts}.json'

    proc = subprocess.run(
        [str(binary), '--xml', str(args.xml), '--hz', str(args.hz), '--out', str(out_json)],
        text=True,
        capture_output=True,
    )
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)
    if not out_json.is_file():
        print(f'[soccer_bench] Benchmark exited {proc.returncode} without writing {out_json}', file=sys.stderr)
        return proc.returncode or 1

    report = json.loads(out_json.read_text(encoding='utf-8'))
    report['generated_at'] = datetime.now().isoformat(timespec='seconds')
    report['git_rev'] = git_short_rev()
    out_json.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

    baseline = None
    if args.compare is not None and args.compare.is_file():
        baseline = json.loads(args.compare.read_text(encoding='utf-8'))

    md = build_markdown(report, baseline, out_json)
    args.report.write_text(md, encoding='utf-8')

    print(f'[soccer_bench] Pass rate: {report["passed_scenarios"]}/{report["total_scenarios"]} ({report["pass_rate"]}%) | '
          f'Mean score: {report["mean_score"]}/100 | Worst p99 tick: {report["max_tick_p99_us"]} us')
    print(f'[soccer_bench] JSON  -> {out_json}')
    print(f'[soccer_bench] Report -> {args.report}')
    return proc.returncode


if __name__ == '__main__':
    raise SystemExit(main())
