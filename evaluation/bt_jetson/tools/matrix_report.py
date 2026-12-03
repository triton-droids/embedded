#!/usr/bin/env python3
"""Summarise run_round3.sh matrix (r17_<cfg>_long and r17_<cfg>_NN) as a Markdown table.

  python3 matrix_report.py evaluation/bt_jetson/results/real [--prefix r17]

Long run (300 s): board CPU (mean, p95, busiest core p95), CPU of the main
processes, policy inference and tick interval (p99 / max), skipped ticks per
second, cpp_control command age (rx_age_ms at receipt, tx_age_ms when sent) and
control loop gap, max over the run (CPPDIAG lines, after the first 10 s).
Start-up trials: ENABLE verified on the first attempt, interrupted enables, CAN
command timeouts, JointState timeouts, policy state at the end.
"""
import argparse
import glob
import json
import os
import re

CONFIGS = [('base', 'default'), ('pin', 'cpu_pinning'), ('rt', 'realtime'), ('pinrt', 'cpu_pinning + realtime')]
PROCS = ['ball_chase_vision', 'tracking_policy_node', 'robstride_can_node', 'cpp_control_node', 'safety_node',
         'mode_manager', 'motor_web_node', 'bt_web_monitor', 'task_bt_node']


def count(path, pattern):
    try:
        return len(re.findall(pattern, open(path, errors='replace').read()))
    except OSError:
        return None


def cppdiag(path):
    rows = []
    for line in open(path, errors='replace'):
        if 'CPPDIAG ' in line:
            try:
                rows.append(json.loads(line.split('CPPDIAG ', 1)[1]))
            except ValueError:
                pass
    rows = rows[10:]
    if not rows:
        return None
    return {k: max(r.get(k, 0.0) for r in rows) for k in ('rx_age_ms', 'tx_age_ms', 'loop_gap_ms')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('--prefix', default='r17')
    args = ap.parse_args()
    print('| config | board CPU mean / p95 | busiest core p95 | ' + ' | '.join(PROCS) +
          ' | policy inference p99 / max (ms) | tick interval p99 / max (ms) | skipped ticks/s |'
          ' cpp rx/tx command age max (ms) | cpp loop gap max (ms) | final |')
    print('|' + '---|' * (9 + len(PROCS)))
    for cfg, label in CONFIGS:
        d = os.path.join(args.root, f'{args.prefix}_{cfg}_long')
        try:
            load = json.load(open(os.path.join(d, 'load.json')))
            s = json.load(open(os.path.join(d, 'summary.json')))
        except OSError:
            continue
        b = load['board']
        procs = [load['processes'].get(p, {}).get('cpu_mean') for p in PROCS]
        running = [p for p in s['policy_status'] if p[1] == 'running']
        last = running[-1] if running else None
        skips = (last[7] / s['wall_s']) if last and last[7] is not None else None
        diag = cppdiag(os.path.join(d, 'launch.log'))
        print(f'| {label} | {b["cpu_avg_pct"]} / {b["cpu_avg_p95"]} | {b["cpu_busiest_core_p95"]} | '
              + ' | '.join('' if v is None else f'{v:.1f}' for v in procs)
              + (f' | {last[4][1]} / {last[4][2]} | {last[5][1]} / {last[5][2]} | {skips:.2f}' if last else ' | | |')
              + (f' | {diag["rx_age_ms"]:.1f} / {diag["tx_age_ms"]:.1f} | {diag["loop_gap_ms"]:.1f}' if diag else ' | |')
              + f' | {s["policy_status"][-1][1]} |')
    print()
    print('| config | trials | ENABLE verified first try | interrupted enables | CAN command timeouts |'
          ' JointState timeouts | policy running at end |')
    print('|---|---|---|---|---|---|---|')
    for cfg, label in CONFIGS:
        dirs = sorted(glob.glob(os.path.join(args.root, f'{args.prefix}_{cfg}_[0-9][0-9]')))
        if not dirs:
            continue
        first = interrupted = can = js = running = 0
        for d in dirs:
            op = os.path.join(d, 'operator.log')
            accepted = count(op, r'ENABLE accepted=True') or 0
            verified = count(op, r'ENABLE verified') or 0
            interrupted += count(op, r'Lifecycle operation interrupted') or 0
            first += int(verified >= 1 and accepted == 1)
            can += count(os.path.join(d, 'robstride_can_node.log'), r'Command timeout') or 0
            js += count(os.path.join(d, 'launch.log'), r'JointState timeout') or 0
            try:
                running += json.load(open(os.path.join(d, 'summary.json')))['policy_status'][-1][1] == 'running'
            except (OSError, ValueError, IndexError, KeyError):
                pass
        print(f'| {label} | {len(dirs)} | {first} | {interrupted} | {can} | {js} | {running} |')


if __name__ == '__main__':
    main()
