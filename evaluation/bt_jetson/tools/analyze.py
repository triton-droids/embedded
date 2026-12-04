#!/usr/bin/env python3
"""Summarize one or more run directories (run_sim.sh / run_real.sh) into load.json + a table.

  python3 analyze.py results/sim/<run> [...]

Per run: whole-board load from tegrastats (CPU per core, RAM, GPU, temperature,
input power) for the idle baseline and the run, per-process CPU/RSS from pidstat
grouped by ROS executable, and node deaths before shutdown from launch.log.
"""
import json
import os
import re
import statistics
import sys
from collections import defaultdict


def tegra(path):
    rows = []
    if not os.path.exists(path):
        return None
    for line in open(path, errors='replace'):
        r = {}
        m = re.search(r'RAM (\d+)/(\d+)MB', line)
        if m:
            r['ram_mb'], r['ram_total_mb'] = int(m[1]), int(m[2])
        m = re.search(r'CPU \[([^\]]+)\]', line)
        if m:
            cores = [int(x.split('%')[0]) for x in m[1].split(',') if '%' in x]
            if cores:
                r['cpu_avg'] = sum(cores) / len(cores)
                r['cpu_max_core'] = max(cores)
        m = re.search(r'GR3D_FREQ (\d+)%', line)
        if m:
            r['gpu'] = int(m[1])
        temps = [float(t) for t in re.findall(r'(?:cpu|soc\d|tj)@([\d.]+)C', line)]
        if temps:
            r['temp_max_c'] = max(temps)
        m = re.search(r'VDD_IN (\d+)mW', line)
        if m:
            r['power_w'] = int(m[1]) / 1000
        if r:
            rows.append(r)
    if not rows:
        return None

    def agg(key, fn):
        vals = [r[key] for r in rows if key in r]
        return round(fn(vals), 1) if vals else None

    def p95(v):
        return sorted(v)[int(0.95 * (len(v) - 1))]
    return {'samples': len(rows),
            'cpu_avg_pct': agg('cpu_avg', statistics.fmean), 'cpu_avg_p95': agg('cpu_avg', p95),
            'cpu_busiest_core_p95': agg('cpu_max_core', p95),
            'ram_mb_mean': agg('ram_mb', statistics.fmean), 'ram_mb_max': agg('ram_mb', max),
            'gpu_pct_mean': agg('gpu', statistics.fmean), 'gpu_pct_p95': agg('gpu', p95),
            'temp_max_c': agg('temp_max_c', max), 'power_w_mean': agg('power_w', statistics.fmean)}


def label(cmd):
    m = re.search(r'__node:=(\S+)', cmd)
    if m:
        return m[1]
    m = re.search(r'/lib/[^/ ]+/([^/ ]+)', cmd)
    if m:
        return m[1]
    for tok in cmd.split():
        if tok.endswith('.py'):
            return os.path.basename(tok)
    return os.path.basename(cmd.split()[0]) if cmd.split() else '?'


def pidstat(path, keep):
    """keep(cmd) -> bool selects the processes of the run."""
    if not os.path.exists(path):
        return None
    cols = None
    per = defaultdict(lambda: {'cpu': [], 'rss': []})
    for line in open(path, errors='replace'):
        if line.startswith('#'):
            cols = line[1:].split()
            continue
        if not cols or not line.strip():
            continue
        line = re.sub(r'^(\S+) (AM|PM) ', r'\1_\2 ', line)   # 12-hour locale time
        parts = line.split(None, len(cols) - 1)
        if len(parts) < len(cols):
            continue
        row = dict(zip(cols, parts))
        cmd = row.get('Command', '')
        if not keep(cmd):
            continue
        try:
            per[(label(cmd), row['PID'])]['cpu'].append(float(row['%CPU']))
            per[(label(cmd), row['PID'])]['rss'].append(int(row['RSS']) / 1024)
        except (KeyError, ValueError):
            continue
    by_label = defaultdict(lambda: {'cpu_mean': 0.0, 'cpu_max': 0.0, 'rss_mb_max': 0.0, 'procs': 0})
    for (lab, _pid), v in per.items():
        if len(v['cpu']) < 3:   # short-lived helpers (ros2 CLI, curl)
            continue
        b = by_label[lab]
        b['cpu_mean'] += statistics.fmean(v['cpu'])
        b['cpu_max'] = max(b['cpu_max'], max(v['cpu']))
        b['rss_mb_max'] += max(v['rss'])
        b['procs'] += 1
    out = {k: {kk: round(vv, 1) for kk, vv in v.items()} for k, v in by_label.items()}
    return dict(sorted(out.items(), key=lambda kv: -kv[1]['cpu_mean']))


RUN_PATTERNS = ('bt-verify', 'ros2 launch', 'humanoid', 'motor_control', 'robstride', 'task_bt',
                'walking_controller', 'mujoco', 'ball_chase', 'mode_manager', 'safety',
                'camera_replay', 'fake_', 'system_monitor', 'track_node', 'bt_web_monitor')


def deaths(path):
    if not os.path.exists(path):
        return []
    died, stopping = [], False
    for line in open(path, errors='replace'):
        if 'user interrupted' in line or 'signal_handler' in line and 'SIGINT' in line:
            stopping = True
        if 'process has died' in line and not stopping:
            died.append(line.strip()[:240])
    return died


def errors(path):
    if not os.path.exists(path):
        return {}
    c = defaultdict(int)
    for line in open(path, errors='replace'):
        if 'user interrupted' in line:
            break
        m = re.search(r'\[(ERROR|WARN|WARNING|FATAL)\]\s*\[[\d.]+\]\s*\[([^\]]+)\]:\s*(.{0,90})', line)
        if m:
            msg = re.sub(r'[\d.]+', '#', m[3])
            c[f'{m[1]} {m[2]}: {msg}'] += 1
    return dict(sorted(c.items(), key=lambda kv: -kv[1])[:25])


def main():
    for run in sys.argv[1:]:
        res = {'run': run,
               'baseline': tegra(os.path.join(run, 'baseline_tegrastats.log')),
               'board': tegra(os.path.join(run, 'tegrastats.log')),
               'processes': pidstat(os.path.join(run, 'pidstat.log'),
                                    lambda c: any(p in c for p in RUN_PATTERNS)),
               'deaths_before_shutdown': deaths(os.path.join(run, 'launch.log')),
               'log_errors': errors(os.path.join(run, 'launch.log'))}
        with open(os.path.join(run, 'load.json'), 'w') as f:
            json.dump(res, f, indent=1)
        print(json.dumps({k: res[k] for k in ('baseline', 'board', 'deaths_before_shutdown')}, indent=1))
        procs = res['processes'] or {}
        print(f"{'process':32s} {'CPU% mean':>9s} {'max':>6s} {'RSS MB':>7s}")
        for k, v in list(procs.items())[:18]:
            print(f"{k[:32]:32s} {v['cpu_mean']:9.1f} {v['cpu_max']:6.0f} {v['rss_mb_max']:7.0f}")


if __name__ == '__main__':
    main()
