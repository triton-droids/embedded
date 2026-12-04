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
Each dump also appends a snapshot {t, threads: {name: cpu seconds}} to
<name>-<pid>.threads.jsonl; the difference of two snapshots is each thread's
CPU rate over that window (unaffected by the GIL bias of the sampler).
BT_PROFILE_SAMPLE=0 keeps only these snapshots (1 s loop, no stack sampling).

BT_TIME_FUNCS=module:qualname,...: those functions are wrapped when their module
is imported; every call adds its thread CPU time (time.thread_time) and wall
time, inclusive of what it calls. Written with each dump to <name>-<pid>.funcs.json
as {function: {calls, cpu_s, wall_s, threads}}. (cProfile cannot be used per
thread on Python 3.12: it profiles the whole interpreter through sys.monitoring.)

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

    sampling = os.environ.get('BT_PROFILE_SAMPLE', '1') != '0'
    interval = float(os.environ.get('BT_PROFILE_INTERVAL_S', '0.005')) if sampling else 1.0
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
        for thread in threading.enumerate():
            names[thread.ident] = (thread.name, thread.native_id)
        if not sampling:
            return
        frames = sys._current_frames()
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
            label = f'{py_names[int(tid)]}[{tid}]' if int(tid) in py_names else f'{comm}[{tid}]'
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
        dump_funcs()
        with open(base + '.threads.jsonl', 'a') as f:
            f.write(json.dumps({'t': round(wall, 2), 'process_cpu_s': info['process_cpu_s'],
                                'threads': info['os_threads_cpu_s']}) + '\n')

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

    timed = {}
    specs = [f.strip() for f in os.environ.get('BT_TIME_FUNCS', '').split(',') if f.strip()]
    if specs:
        import functools
        import importlib.abc
        by_module = {}
        for spec in specs:
            module, qualname = spec.split(':', 1)
            by_module.setdefault(module, []).append(qualname)

        def wrap(owner, attr, label):
            fn = getattr(owner, attr)
            stats = timed.setdefault(label, {'calls': 0, 'cpu_s': 0.0, 'wall_s': 0.0, 'threads': set()})

            @functools.wraps(fn)
            def timed_fn(*a, **kw):
                c0, w0 = time.thread_time(), time.perf_counter()
                try:
                    return fn(*a, **kw)
                finally:
                    stats['cpu_s'] += time.thread_time() - c0
                    stats['wall_s'] += time.perf_counter() - w0
                    stats['calls'] += 1
                    stats['threads'].add(threading.current_thread().name)
            if isinstance(owner, type) and isinstance(owner.__dict__.get(attr), staticmethod):
                timed_fn = staticmethod(timed_fn)
            setattr(owner, attr, timed_fn)

        def patch(module):
            for qualname in by_module.get(module.__name__, []):
                try:
                    owner, parts = module, qualname.split('.')
                    for part in parts[:-1]:
                        owner = getattr(owner, part)
                    wrap(owner, parts[-1], f'{module.__name__.rsplit(".", 1)[-1]}:{qualname}')
                except AttributeError:
                    pass

        class _PatchFinder(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname not in by_module:
                    return None
                sys.meta_path.remove(self)
                try:
                    spec = importlib.util.find_spec(fullname)
                finally:
                    sys.meta_path.insert(0, self)
                if spec is None or spec.loader is None:
                    return None
                exec_module = spec.loader.exec_module

                def exec_and_patch(module):
                    exec_module(module)
                    patch(module)
                spec.loader.exec_module = exec_and_patch
                return spec
        import importlib.util
        sys.meta_path.insert(0, _PatchFinder())

    def dump_funcs():
        if not timed:
            return
        with open(base + '.funcs.json', 'w') as f:
            json.dump({k: {'calls': v['calls'], 'cpu_s': round(v['cpu_s'], 4), 'wall_s': round(v['wall_s'], 4),
                           'threads': sorted(v['threads'])} for k, v in timed.items()}, f, indent=1)

    threading.Thread(target=run, name='bt_profiler', daemon=True).start()
    atexit.register(lambda: (dump() if (stacks or not sampling) else None))


_chain_system_sitecustomize()
try:
    _start()
except Exception:
    pass
