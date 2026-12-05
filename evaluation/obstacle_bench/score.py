#!/usr/bin/env python3
"""Offline scorer for Stage 1 obstacle benchmark runs (mapping quality + Jetson resources)."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np


TEGRA_RAM_RE = re.compile(r'RAM\s+(\d+)/(\d+)MB')
TEGRA_CPU_RE = re.compile(r'CPU\s+\[([^\]]+)\]')
TEGRA_GR3D_RE = re.compile(r'GR3D_FREQ\s+(\d+)%')
TEGRA_PWR_RE = re.compile(r'VDD_IN\s+(\d+)mW')


def parse_tegrastats(path: Path) -> dict[str, float | None]:
    if not path.is_file():
        return {'ram_mb_mean': None, 'ram_mb_peak': None, 'cpu_pct_mean': None,
                'cpu_cores_mean': None, 'gpu_pct_mean': None, 'gpu_pct_peak': None,
                'pwr_mw_mean': None, 'samples': 0}
    rams, cpus, gpus, pwrs = [], [], [], []
    for line in path.read_text(encoding='utf-8', errors='ignore').splitlines():
        m = TEGRA_RAM_RE.search(line)
        if m:
            rams.append(float(m.group(1)))
        m = TEGRA_CPU_RE.search(line)
        if m:
            vals = [float(x.split('%')[0]) for x in m.group(1).split(',') if '%' in x]
            if vals:
                cpus.append((sum(vals) / len(vals), sum(vals) / 100.0))
        m = TEGRA_GR3D_RE.search(line)
        if m:
            gpus.append(float(m.group(1)))
        m = TEGRA_PWR_RE.search(line)
        if m:
            pwrs.append(float(m.group(1)))
    if not rams:
        return {'ram_mb_mean': None, 'ram_mb_peak': None, 'cpu_pct_mean': None,
                'cpu_cores_mean': None, 'gpu_pct_mean': None, 'gpu_pct_peak': None,
                'pwr_mw_mean': None, 'samples': 0}
    # Trim initial 15% warm-up and final 5% teardown samples for steady-state mean.
    n = len(rams)
    lo, hi = int(0.15 * n), max(int(0.95 * n), int(0.15 * n) + 1)
    r_sl = rams[lo:hi]
    c_sl = cpus[lo:hi] if len(cpus) >= hi else cpus
    g_sl = gpus[lo:hi] if len(gpus) >= hi else gpus
    p_sl = pwrs[lo:hi] if len(pwrs) >= hi else pwrs
    return {
        'ram_mb_mean': round(float(np.mean(r_sl)), 1),
        'ram_mb_peak': round(float(np.max(rams)), 1),
        'cpu_pct_mean': round(float(np.mean([c[0] for c in c_sl])), 1) if c_sl else None,
        'cpu_cores_mean': round(float(np.mean([c[1] for c in c_sl])), 2) if c_sl else None,
        'gpu_pct_mean': round(float(np.mean(g_sl)), 1) if g_sl else None,
        'gpu_pct_peak': round(float(np.max(gpus)), 1) if gpus else None,
        'pwr_mw_mean': round(float(np.mean(p_sl)), 0) if p_sl else None,
        'samples': n,
    }


def score_trace(trace_path: Path) -> dict[str, Any]:
    frames: list[dict] = []
    summary: dict[str, Any] = {}
    if not trace_path.is_file():
        return {'error': 'missing_trace'}
    for line in trace_path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj.get('type') == 'summary':
            summary = obj
        else:
            frames.append(obj)

    if not frames:
        return {'frames': 0, **summary}
    sidecar = trace_path.with_suffix('.summary.json')
    if not summary and sidecar.is_file():
        summary = json.loads(sidecar.read_text(encoding='utf-8'))

    # Standing & fallen recall (fraction of frames where visible obstacle within 3.5 m / 2.5 m has >= 2 hits)
    stand_vis = stand_hit = 0
    fallen_vis = fallen_hit = 0
    fp_rates = []
    ball_vis_frames = ball_fp_frames = 0

    # Detection latency: time from obstacle becoming visible to first >= 2 hits
    first_vis_t: dict[str, float] = {}
    first_hit_t: dict[str, float] = {}

    # Ghost clearing in B1: opp_moving_0 leaves (1.35, -0.15) after t=122.0s (START_SEC=100 + 22s).
    # Track last time ghost_hits >= 2 after t >= 122.5 s while t <= 130.0 s.
    ghost_seen_before_leave = False
    ghost_clear_s: float | None = None
    ghost_leave_t = 122.5

    for fr in frames:
        t = float(fr['stamp_s'])
        total_cells = max(1, int(fr.get('total_cells', 14400)))
        fp_rates.append(float(fr.get('fp_cells', 0)) / total_cells)

        if fr.get('ball_visible'):
            ball_vis_frames += 1
            if int(fr.get('ball_hits', 0)) >= 1:
                ball_fp_frames += 1

        gh = int(fr.get('ghost_hits', 0))
        if 118.0 <= t <= 122.2 and gh >= 2:
            ghost_seen_before_leave = True
        if ghost_seen_before_leave and 122.5 <= t <= 130.0:
            if gh == 0 and ghost_clear_s is None:
                ghost_clear_s = round(t - ghost_leave_t, 2)

        for ob in fr.get('obstacles', []):
            oid = ob['id']
            dist = float(ob.get('dist_m', 99.0))
            hits = int(ob.get('hits', 0))
            vis = bool(ob.get('visible', False))
            if not vis:
                continue
            if ob['state'] == 'standing' and dist <= 3.5:
                stand_vis += 1
                if hits >= 2:
                    stand_hit += 1
                if oid not in first_vis_t:
                    first_vis_t[oid] = t
                if oid not in first_hit_t and hits >= 2:
                    first_hit_t[oid] = t
            elif ob['state'] == 'fallen' and dist <= 2.5:
                fallen_vis += 1
                if hits >= 2:
                    fallen_hit += 1
                if oid not in first_vis_t:
                    first_vis_t[oid] = t
                if oid not in first_hit_t and hits >= 2:
                    first_hit_t[oid] = t

    latencies_ms = [
        max(0.0, (first_hit_t[oid] - first_vis_t[oid]) * 1e3)
        for oid in first_vis_t
        if oid in first_hit_t
    ]
    if ghost_seen_before_leave and ghost_clear_s is None:
        ghost_clear_s = 7.5  # Never cleared within the 7.5 s window

    return {
        'frames': len(frames),
        'costmap_hz': round(len(frames) / max(1.0, frames[-1]['stamp_s'] - frames[0]['stamp_s']), 1) if len(frames) > 1 else 0.0,
        'stand_recall_pct': round(100.0 * stand_hit / stand_vis, 1) if stand_vis else None,
        'fallen_recall_pct': round(100.0 * fallen_hit / fallen_vis, 1) if fallen_vis else None,
        'detect_latency_ms': round(float(np.median(latencies_ms)), 0) if latencies_ms else None,
        'ghost_clear_s': ghost_clear_s,
        'ground_fp_pct': round(100.0 * float(np.mean(fp_rates)), 3),
        'ball_fp_pct': round(100.0 * ball_fp_frames / ball_vis_frames, 1) if ball_vis_frames else None,
        'yolo_msgs': summary.get('yolo_msgs'),
        'yolo_robot_dets': summary.get('yolo_robot_dets'),
        'yolo_ball_dets': summary.get('yolo_ball_dets'),
        'yolo_lat_p50_ms': summary.get('yolo_latency_p50_ms'),
        'vo_msgs': summary.get('vo_msgs'),
        'probe_p99_ms': summary.get('probe_jitter_p99_ms'),
    }


def score_run_dir(run_dir: Path, idle_baseline: dict[str, float | None] | None = None) -> dict[str, Any]:
    meta_path = run_dir / 'meta.json'
    meta = json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.is_file() else {'tag': run_dir.name}
    trace = score_trace(run_dir / 'trace.jsonl')
    tegra = parse_tegrastats(run_dir / 'tegrastats.log')
    out = {**meta, **trace, **tegra}
    if idle_baseline and idle_baseline.get('ram_mb_mean') is not None and tegra.get('ram_mb_mean') is not None:
        out['delta_ram_mb'] = round(tegra['ram_mb_mean'] - idle_baseline['ram_mb_mean'], 1)
        out['delta_ram_peak_mb'] = round(tegra['ram_mb_peak'] - idle_baseline['ram_mb_mean'], 1)
    if idle_baseline and idle_baseline.get('pwr_mw_mean') is not None and tegra.get('pwr_mw_mean') is not None:
        out['delta_pwr_mw'] = round(tegra['pwr_mw_mean'] - idle_baseline['pwr_mw_mean'], 0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description='Score Stage 1 benchmark runs under a root directory.')
    parser.add_argument('out_root', type=Path)
    parser.add_argument('--csv', type=Path, default=None)
    args = parser.parse_args()

    idle_path = args.out_root / 'idle_tegrastats.log'
    idle = parse_tegrastats(idle_path) if idle_path.is_file() else None
    rows = []
    for sub in sorted(args.out_root.iterdir()):
        if sub.is_dir() and (sub / 'trace.jsonl').is_file():
            rows.append(score_run_dir(sub, idle))

    if not rows:
        print('No scored runs found.')
        return

    cols = [
        'tag', 'config', 'scenario', 'depth', 'pose', 'ball_mask',
        'costmap_hz', 'stand_recall_pct', 'fallen_recall_pct', 'ghost_clear_s',
        'ground_fp_pct', 'ball_fp_pct', 'ram_mb_mean', 'ram_mb_peak', 'delta_ram_mb',
        'cpu_cores_mean', 'gpu_pct_mean', 'pwr_mw_mean', 'yolo_lat_p50_ms', 'probe_p99_ms',
    ]
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open('w', newline='', encoding='utf-8') as fp:
            w = csv.DictWriter(fp, fieldnames=cols, extrasaction='ignore')
            w.writeheader()
            for r in rows:
                w.writerow(r)

    header = '| ' + ' | '.join(cols) + ' |'
    sep = '| ' + ' | '.join(['---'] * len(cols)) + ' |'
    print(header)
    print(sep)
    for r in rows:
        print('| ' + ' | '.join(str(r.get(c, '-')) for c in cols) + ' |')


if __name__ == '__main__':
    main()
