"""CPU-weighted sampling profiler for Python ROS nodes, loaded through PYTHONPATH.

run_real.sh PROFILE=1 puts this directory first on PYTHONPATH. Every Python
process then imports it at start-up; it does nothing unless the program name
(basename of sys.argv[0]) is listed in BT_PROFILE_MATCH (comma separated).

A daemon thread wakes every BT_PROFILE_INTERVAL_S (default 0.005 s) and reads
each Python thread's stack (sys._current_frames). A stack is counted only if
that thread is on CPU at that moment (state R in /proc/self/task/<tid>/stat),
weighted by the time since the previous sample, so a thread that runs briefly
and then blocks is not charged to the line it blocks on. Threads waiting in
rclpy, sockets or sleeps add nothing. Time in C extensions (numpy, cv2, the
rclpy wait set, TensorRT bindings) is charged to the Python line that called
them. Like any in-process sampler it needs the GIL, so it sees a thread that
holds the GIL only at GIL switch points.

Every 10 s and at exit it writes <BT_PROFILE_DIR>/<name>-<pid>.folded
(collapsed stacks, microseconds of on-CPU samples) and <name>-<pid>.json:
process CPU, CPU per OS thread from /proc (names such as dds.recv or cuda
threads included), and the on-CPU sample time on Python threads.
No ptrace, no extra package. Remove PROFILE=1 to run without it.
"""
import os
import sys


def _chain_system_sitecustomize():
    """Run the distribution's sitecustomize, which this module shadows."""
    here = os.path.dirname(os.path.abspath(__file__))
    for entry in sys.path:
        if not entry or os.path.abspath(entry) == here:
            continue
        path = os.path.join(entry, 'sitecustomize.py')
        if os.path.isfile(path):
            try:
                with open(path) as f:
                    exec(compile(f.read(), path, 'exec'), {'__name__': 'sitecustomize', '__file__': path})
            except Exception:
                pass
            return


def _start():
    match = {m.strip() for m in os.environ.get('BT_PROFILE_MATCH', '').split(',') if m.strip()}
    prog = os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else ''
    out_dir = os.environ.get('BT_PROFILE_DIR')
    if not out_dir or prog not in match:
        return
    import atexit
    import json
    import threading
    import time

    interval = float(os.environ.get('BT_PROFILE_INTERVAL_S', '0.005'))
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, f'{prog}-{os.getpid()}')
    stacks = {}
    last_cpu = {}
    seen = {'python_cpu_s': 0.0, 'samples': 0}
    names = {}
    t0_wall, t0_cpu = time.monotonic(), time.process_time()
    lock = threading.Lock()
    me = None

    def frame_key(frame):
        parts = []
        while frame is not None:
            code = frame.f_code
            parts.append(f'{os.path.basename(code.co_filename)}:{code.co_name}:{frame.f_lineno}')
            frame = frame.f_back
        return ';'.join(reversed(parts))

    tick = os.sysconf('SC_CLK_TCK')

    def task_stat(tid):
        """(state, comm, cpu seconds) of one OS thread of this process."""
        with open(f'/proc/self/task/{tid}/stat') as f:
            raw = f.read()
        comm = raw[raw.index('(') + 1:raw.rindex(')')]
        fields = raw[raw.rindex(')') + 2:].split()
        return fields[0], comm, (int(fields[11]) + int(fields[12])) / tick

    def sample():
        now = time.monotonic()
        frames = sys._current_frames()
        for thread in threading.enumerate():
            names[thread.ident] = (thread.name, thread.native_id)
        for ident, frame in frames.items():
            if ident == me:
                continue
            name, tid = names.get(ident, (str(ident), None))
            prev = last_cpu.get(ident)
            last_cpu[ident] = now
            if tid is None or prev is None:
                continue
            try:
                state = task_stat(tid)[0]
            except (OSError, ValueError, IndexError):
                continue
            if state != 'R':
                continue
            key = name + ';' + frame_key(frame)
            with lock:
                stacks[key] = stacks.get(key, 0.0) + (now - prev)
                seen['python_cpu_s'] += now - prev
        seen['samples'] += 1

    def os_threads():
        """CPU seconds per live OS thread, named by Python thread name where known."""
        py_names = {tid: name for name, tid in names.values() if tid is not None}
        totals = {}
        for tid in os.listdir('/proc/self/task'):
            try:
                _state, comm, cpu = task_stat(tid)
            except (OSError, ValueError, IndexError):
                continue
            label = py_names.get(int(tid), f'{comm}[{tid}]')
            totals[label] = round(cpu, 2)
        return dict(sorted(totals.items(), key=lambda kv: -kv[1]))

    def dump():
        with lock:
            items = sorted(stacks.items(), key=lambda kv: -kv[1])
            python_cpu = seen['python_cpu_s']
        with open(base + '.folded.tmp', 'w') as f:
            for key, cpu in items:
                f.write(f'{key} {int(cpu * 1e6)}\n')
        os.replace(base + '.folded.tmp', base + '.folded')
        wall = time.monotonic() - t0_wall
        info = {'prog': prog, 'pid': os.getpid(), 'wall_s': round(wall, 2),
                'process_cpu_s': round(time.process_time() - t0_cpu, 3),
                'python_thread_cpu_s': round(python_cpu, 3), 'samples': seen['samples'],
                'os_threads_cpu_s': os_threads(),
                'interval_s': interval}
        with open(base + '.json', 'w') as f:
            json.dump(info, f)

    def run():
        nonlocal me
        me = threading.get_ident()
        next_dump = time.monotonic() + 10.0
        while True:
            time.sleep(interval)
            try:
                sample()
                if time.monotonic() >= next_dump:
                    dump()
                    next_dump += 10.0
            except Exception:
                pass

    threading.Thread(target=run, name='bt_profiler', daemon=True).start()
    atexit.register(lambda: (dump() if stacks else None))


_chain_system_sitecustomize()
try:
    _start()
except Exception:
    pass
