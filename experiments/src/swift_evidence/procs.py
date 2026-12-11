"""Process measurement on Linux: pinned processes, GNU time resources, pools of independent runs.

Linux only (``taskset -c``, ``/usr/bin/time -f``, ``/proc``).
"""
from __future__ import annotations

import math
import os
import platform
import re
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from queue import Queue


def physical_first_cpus(topology: str, allowed: set[int]) -> list[int]:
    """Logical CPUs ordered one per physical core first, then the SMT siblings (lscpu -p=CPU,CORE,SOCKET)."""
    rows = []
    for line in topology.splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        cpu, core, socket = map(int, line.strip().split(','))
        if cpu in allowed:
            rows.append((socket, core, cpu))
    if not rows:
        raise ValueError('no allowed CPU in the lscpu topology')
    primary, siblings, seen = [], [], set()
    for socket, core, cpu in sorted(rows):
        (siblings if (socket, core) in seen else primary).append(cpu)
        seen.add((socket, core))
    return primary + siblings


def select_cpus() -> tuple[list[int], dict]:
    topology = subprocess.check_output(['lscpu', '-p=CPU,CORE,SOCKET'], text=True)
    allowed = set(os.sched_getaffinity(0))
    cpus = physical_first_cpus(topology, allowed)
    cores = set()
    for line in topology.splitlines():
        if line.strip() and not line.lstrip().startswith('#'):
            cpu, core, socket = map(int, line.strip().split(','))
            if cpu in allowed:
                cores.add((socket, core))
    physical = len(cores)
    return cpus, {'host': platform.node(), 'kernel': platform.release(),
                  'logical_cpus': len(cpus), 'physical_cores': physical, 'order': cpus,
                  'policy': 'one thread per physical core first, then SMT siblings', 'lscpu_topology': topology}


def process_rss(pid: int) -> int:
    pending, maximum = [pid], 0
    while pending:
        child = pending.pop()
        try:
            status = Path(f'/proc/{child}/status').read_text()
            value = re.search(r'^VmRSS:\s*(\d+)\s+kB', status, re.MULTILINE)
            maximum = max(maximum, int(value[1]) * 1024 if value else 0)
            pending.extend(map(int, Path(f'/proc/{child}/task/{child}/children').read_text().split()))
        except (OSError, ValueError):
            continue
    return maximum


TIME_FORMAT = '%U\t%S\t%M\t%x\t%R\t%F\t%c\t%w'
TIME_COUNTERS = ('minor_faults', 'major_faults', 'involuntary_switches', 'voluntary_switches')


def parse_time_record(text: str) -> dict:
    """Last line of a GNU time record in ``TIME_FORMAT``; the four counters are optional (older records)."""
    parts = (text.strip().splitlines() or [''])[-1].split('\t')
    if len(parts) not in (4, 8):
        return {}
    user, system, rss = float(parts[0]), float(parts[1]), int(parts[2]) * 1024
    if not all(math.isfinite(v) and v >= 0 for v in (user, system, rss)):
        return {}
    out = {'user_s': user, 'system_s': system, 'peak_rss_bytes': rss}
    if len(parts) == 8:
        counts = [int(v) for v in parts[4:]]
        if all(v >= 0 for v in counts):
            out.update(zip(TIME_COUNTERS, counts))
    return out


def pin_argv(cpus: list[int], metrics: Path, argv: list[str]) -> list[str]:
    """Wrap ``argv`` with ``taskset -c`` and GNU ``/usr/bin/time`` (avoids multithreaded ``preexec_fn`` while
    keeping ``/usr/bin/time`` as a small freshly exec'd parent that isolates child RSS from Python)."""
    if not cpus:
        raise ValueError('cpus must be non-empty')
    return ['taskset', '-c', ','.join(str(c) for c in cpus), '/usr/bin/time', '-f', TIME_FORMAT, '-o', str(metrics),
            '--', *argv]


def measure(argv: list[str], *, cwd: Path, log: Path, cpus: list[int], timeout_s: float, rss_limit: int,
            poll_s: float = 0.2, on_poll=None) -> dict:
    """Run one process pinned to ``cpus``; wall time, GNU-time user/system/peak RSS, page faults and context
    switches, killed on limits."""
    metrics = log.with_suffix('.time.tsv')
    metrics.unlink(missing_ok=True)
    started = time.monotonic()
    out = {'status': 'FAIL', 'exit_code': None, 'wall_s': None, 'user_s': None, 'system_s': None,
           'peak_rss_bytes': None, 'error': None}
    process = None
    try:
        with log.open('w') as sink:
            process = subprocess.Popen(
                pin_argv(cpus, metrics, argv), cwd=cwd,
                stdout=sink, stderr=subprocess.STDOUT, start_new_session=True)
            done, state = threading.Event(), {}

            def reap():
                state['code'] = process.wait()
                state['end'] = time.monotonic()
                done.set()
            threading.Thread(target=reap, daemon=True).start()
            while not done.wait(poll_s):
                rss = process_rss(process.pid)
                if on_poll is not None:
                    on_poll(rss)
                if time.monotonic() - started >= timeout_s:
                    out['error'] = f'timeout after {timeout_s:g} s'
                elif rss > rss_limit:
                    out['error'] = 'process RSS exceeded the configured limit'
                if out['error']:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    break
            done.wait()
            out.update(exit_code=state['code'], wall_s=state['end'] - started)
        if metrics.is_file():
            out.update(parse_time_record(metrics.read_text()))
        if out['error'] is None and out['exit_code'] != 0:
            out['error'] = f'exit status {out["exit_code"]}'
        if out['error'] is None and out['peak_rss_bytes'] is None:
            out['error'] = 'GNU time gave no resource record'
        out['status'] = 'PASS' if out['error'] is None else 'FAIL'
    except Exception as error:                                  # report, never hide
        out['error'] = out['error'] or f'{type(error).__name__}: {error}'
        out['wall_s'] = out['wall_s'] or time.monotonic() - started
    finally:
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
    return out


def measure_pool(jobs: list[dict], *, workers: int, cpus: list[int], timeout_s: float, rss_limit: int,
                 on_progress=None, heartbeat_s: float = 5.0, stop_on_failure: bool = True, on_done=None) -> dict:
    """Independent single-thread runs, at most ``workers`` at a time, each pinned to one CPU slot
    (the equivalent of ``xargs -P W`` on a pinned CPU set). ``jobs`` hold argv, cwd, log.

    A timed pool stops at the first failure (``stop_on_failure``); a pool of reference runs keeps going and reports
    every run through ``on_done(index, result)``. ``runs`` holds every run's own result."""
    if workers > len(cpus):
        raise ValueError('more pool workers than selected CPUs')
    slots: Queue = Queue()
    for cpu in cpus[:workers]:
        slots.put(cpu)
    results: list[dict] = [{}] * len(jobs)
    abort = threading.Event()
    finished = [0]
    lock = threading.Lock()
    if on_progress is not None:
        on_progress(0, len(jobs))

    def run(index: int):
        if abort.is_set():
            results[index] = {'status': 'SKIPPED', 'error': 'pool aborted'}
            return
        cpu = slots.get()
        try:
            job = jobs[index]
            results[index] = measure(job['argv'], cwd=job['cwd'], log=job['log'], cpus=[cpu],
                                     timeout_s=timeout_s, rss_limit=rss_limit)
            if results[index]['status'] != 'PASS' and stop_on_failure:
                abort.set()
            if on_done is not None:
                on_done(index, results[index])
        finally:
            slots.put(cpu)
            with lock:
                finished[0] += 1
                if on_progress is not None:
                    on_progress(finished[0], len(jobs))

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run, i) for i in range(len(jobs))]
        # Report while long runs are in flight, not only when one ends (the status page flags silent runs).
        while True:
            _, pending = wait(futures, timeout=heartbeat_s)
            if on_progress is not None:
                with lock:
                    on_progress(finished[0], len(jobs))
            if not pending:
                break
        for f in futures:
            f.result()
    wall = time.monotonic() - started
    rss = sorted((r.get('peak_rss_bytes') or 0 for r in results), reverse=True)
    failed = [r for r in results if r.get('status') != 'PASS']
    return {'status': 'PASS' if not failed else 'FAIL', 'wall_s': wall, 'jobs': len(jobs), 'workers': workers,
            'peak_rss_bytes': rss[0] if rss else 0, 'rss_upper_bound_bytes': sum(rss[:workers]),
            'user_s': sum(r.get('user_s') or 0.0 for r in results),
            'system_s': sum(r.get('system_s') or 0.0 for r in results),
            'error': failed[0].get('error') if failed else None, 'runs': results}
