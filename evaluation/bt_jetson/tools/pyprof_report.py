#!/usr/bin/env python3
"""Summarise the PROFILE=1 output of run_real.sh (tools/pyprof/sitecustomize.py).

  python3 pyprof_report.py <run dir>/profile [--top 15]

Per process: CPU as % of one core over the profiled time, how much of it was on
Python threads, then the functions with the most CPU, inclusive (the function and
everything it called) and self (the innermost Python frame, which includes time in
C extensions it called). Frames are file:function; line numbers are folded.
"""
import argparse
import glob
import json
import os
from collections import defaultdict


def func(frame):
    file, name, _line = frame.rsplit(':', 2)
    return f'{file}:{name}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir')
    ap.add_argument('--top', type=int, default=15)
    args = ap.parse_args()
    for meta_path in sorted(glob.glob(os.path.join(args.dir, '*.json'))):
        meta = json.load(open(meta_path))
        folded = meta_path[:-5] + '.folded'
        if not os.path.exists(folded):
            continue
        inclusive, self_cpu, by_thread, self_line = defaultdict(float), defaultdict(float), defaultdict(float), defaultdict(float)
        total = 0.0
        for row in open(folded):
            key, us = row.rsplit(' ', 1)
            cpu = int(us) / 1e6
            thread, *frames = key.split(';')
            total += cpu
            by_thread[thread] += cpu
            if frames:
                self_cpu[func(frames[-1])] += cpu
                self_line[frames[-1]] += cpu
                for f in {func(f) for f in frames}:
                    inclusive[f] += cpu
        wall = meta['wall_s'] or 1.0
        print(f"=== {meta['prog']} pid {meta['pid']}: {wall:.0f} s, process {100 * meta['process_cpu_s'] / wall:.0f}% "
              f"of a core, Python threads on CPU {100 * total / wall:.0f}% "
              f"({100 * total / max(meta['process_cpu_s'], 1e-9):.0f}% of the process)")
        os_threads = meta.get('os_threads_cpu_s', {})
        if os_threads:
            print('  OS threads (% of a core, whole lifetime): ' + ', '.join(
                f'{t} {100 * c / wall:.1f}%' for t, c in list(os_threads.items())[:10]))
        print('  Python threads on CPU: ' + ', '.join(f'{t} {100 * c / wall:.1f}%' for t, c in
                                        sorted(by_thread.items(), key=lambda kv: -kv[1])[:6]))
        print('  inclusive (% of a core):')
        for f, c in sorted(inclusive.items(), key=lambda kv: -kv[1])[:args.top]:
            print(f'    {100 * c / wall:6.1f}  {f}')
        print('  self, by line (% of a core):')
        for f, c in sorted(self_line.items(), key=lambda kv: -kv[1])[:args.top]:
            print(f'    {100 * c / wall:6.1f}  {f}')
        print()


if __name__ == '__main__':
    main()
