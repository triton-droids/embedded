#!/usr/bin/env python3
"""Per-thread CPU and function timing from a PROFILE=1 run (tools/pyprof).

  python3 thread_report.py <run dir>/profile [--from 40 --to 140]

Threads: CPU rate (% of one core) of each OS thread between the two
<name>-<pid>.threads.jsonl snapshots closest to --from and --to (seconds since
the process started), named by Python thread name where known.
Functions (BT_TIME_FUNCS): calls per second and CPU per call over the whole
run, inclusive of callees, with the % of a core they add up to.
"""
import argparse
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir')
    ap.add_argument('--from', dest='start', type=float, default=40.0)
    ap.add_argument('--to', dest='end', type=float, default=1e9)
    args = ap.parse_args()
    for path in sorted(glob.glob(os.path.join(args.dir, '*.threads.jsonl'))):
        snaps = [json.loads(line) for line in open(path) if line.strip()]
        if len(snaps) < 2:
            continue
        a = min(snaps, key=lambda s: abs(s['t'] - args.start))
        b = min(snaps, key=lambda s: abs(s['t'] - min(args.end, snaps[-1]['t'])))
        span = b['t'] - a['t']
        if span <= 0:
            continue
        base = path[:-len('.threads.jsonl')]
        print(f'=== {os.path.basename(base)}: {a["t"]:.0f}-{b["t"]:.0f} s, process '
              f'{100 * (b["process_cpu_s"] - a["process_cpu_s"]) / span:.1f}% of a core')
        rates = {t: 100 * (cpu - a['threads'].get(t, 0.0)) / span for t, cpu in b['threads'].items()}
        for t, r in sorted(rates.items(), key=lambda kv: -kv[1]):
            if r >= 0.5:
                print(f'  {r:6.1f}%  {t}')
        funcs = base + '.funcs.json'
        if os.path.exists(funcs):
            data = json.load(open(funcs))
            wall = snaps[-1]['t'] or 1.0
            print('  functions (whole run; inclusive):  %core  calls/s  cpu ms/call  wall ms/call  threads')
            for name, v in sorted(data.items(), key=lambda kv: -kv[1]['cpu_s']):
                if not v['calls']:
                    continue
                print(f'  {100 * v["cpu_s"] / wall:6.1f} {v["calls"] / wall:8.1f} {1000 * v["cpu_s"] / v["calls"]:10.3f}'
                      f' {1000 * v["wall_s"] / v["calls"]:11.3f}  {name}  [{", ".join(v["threads"])[:60]}]')
        print()


if __name__ == '__main__':
    main()
