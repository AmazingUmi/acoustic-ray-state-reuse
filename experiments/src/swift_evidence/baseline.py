"""Official BELLHOP baseline: reference runs and official timing, independent of SWIFT_Ray.

Everything the official program computes is a function of the BELLHOP build and of the input files evidence writes
(scene, frequency, ray count, receivers, run string). Nothing depends on the SWIFT_Ray commit, so the baseline lives
in its own fixed directory, ``<root>/latest/<profile>/baseline/``, and is reused by every later SWIFT run:

``runs/<layout>/<scene>[-<track>]-<mode>-<beam>/[bNNN/]fHHHHH/``
    One official run per (receiver layout, batch, frequency in Hz): ``case.env`` and side files, the official product
    (``case.shd`` or ``case.arr``), ``run.log`` and ``run.json`` (status, wall time, BELLHOP build). Each run is kept;
    s0, Q1, Q2, Q3 and Q5 read their references from here, and a frequency that two tasks share is run once.
``timing/<task>/<workload>/official_wN/``
    Inputs of the timed official executions (Q2 serial and parallel, Q5 per batch); products are dropped.
``records/<task>.jsonl``
    One line per timed official execution, in the format of the SWIFT records.

A run or a timed unit is valid only while its stored input files equal, byte for byte, the files the current
configuration produces and its BELLHOP build metadata equals the current build's; otherwise it is rerun (and the
records of a timed unit are dropped). This compares inputs, never results. ``baseline`` reruns only what is missing,
stale or failed. An unscoped ``--rerun`` replaces the whole baseline; with a task it forces only that timing.
"""
from __future__ import annotations

import json
import shutil
import threading
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from . import config, procs, scenes, workloads
from .workloads import Unit, Workload

STEM = 'case'
TIMED_TASKS = ('q2-grid-performance', 'q5-batch-performance', 'q5c-lossy-comparison')
ANCHOR = 'a0-anchor'


# ------------------------------------------------------------------- layout ----


def root(settings: dict) -> Path:
    return config.base_dir(settings) / 'baseline'


def runs_root(settings: dict) -> Path:
    return root(settings) / 'runs'


def is_session(w: Workload) -> bool:
    return w.kind == 'batch' and w.track != 'lattice'


def batches_of(w: Workload) -> list[int | None]:
    """Batches the reference covers: ``[]`` when not official-comparable, ``None`` for a single lattice/grid run,
    else the first ``official_batches``."""
    if not w.official_comparable:
        return []
    return list(range(w.official_batches)) if is_session(w) else [None]


def layout_key(w: Workload) -> str:
    if not w.layout:
        raise ValueError(f'workload {w.wid} has no receiver layout')
    parts = [w.scene.scene_id] + ([w.track] if is_session(w) else []) + [w.mode, w.beam]
    return f"{w.layout}/{'-'.join(parts)}"


def run_dir(base: Path, w: Workload, frequency: int, k: int | None = None) -> Path:
    d = base / layout_key(w)
    if k is not None:
        d = d / f'b{k:03d}'
    return d / f'f{int(frequency):05d}'


def product(d: Path, w: Workload) -> Path:
    return d / (f'{STEM}.shd' if w.mode == 'C' else f'{STEM}.arr')


def ref_files(base: Path, w: Workload, k: int | None = None) -> list[Path]:
    """Official products of one batch (or of the single run), one per frequency in workload order."""
    return [product(run_dir(base, w, f, k), w) for f in w.frequencies]


# ------------------------------------------------------------------- inputs ----


def lattice_of(w: Workload, k: int | None) -> tuple[list[float] | None, list[float] | None]:
    """Official receiver axes: the workload's own, or for a session batch ``k`` the strictly increasing unique
    range (km) and depth (m) axes of that batch's targets (1 x P' for constant-depth tracks, P' x 1 for dive)."""
    if k is None or w.track == 'lattice':
        return w.ranges_km, w.depths_m
    pts = w.targets_of(k)
    ranges = sorted({r for r, _ in pts})
    depths = sorted({z for _, z in pts})
    return [r / 1000.0 for r in ranges], depths


def expected_env(w: Workload, frequency: float, k: int | None) -> str:
    rr, rd = lattice_of(w, k)
    return w.scene.env_text(frequency=frequency, beams=w.n_rays, mode=w.mode, beam=w.beam,
                            ranges_km=rr, depths_m=rd, sources_m=w.elements_m or None)


def write_inputs(w: Workload, d: Path, frequency: float, k: int | None) -> Path:
    return scenes.write_env(d, STEM, expected_env(w, frequency, k), w.scene.side)


def inputs_match(d: Path, w: Workload, frequency: float, k: int | None) -> bool:
    try:
        env = d / f'{STEM}.env'
        return env.read_bytes() == expected_env(w, frequency, k).encode() and scenes.sidecars(env) == w.scene.side
    except OSError:
        return False


def bellhop_meta(settings: dict) -> dict:
    """Metadata of the current official build (toolbox path, compiler, flags, compiler version)."""
    path = settings['bellhop']['build_workspace'] / 'build-metadata.json'
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return {}


# ------------------------------------------------------------------ catalog ----


def ref_workloads(settings: dict) -> list[Workload]:
    """Every workload whose official reference some task reads. Q1 and Q3 take every candidate cell (not only the
    admitted ones), so the baseline does not depend on the SWIFT screening."""
    from . import screen
    out = [w for probe in screen.probes(settings) for w in probe['workloads'] if w.official_comparable]
    for task in ('q1-grid-consistency', 'q3-batch-consistency', 'q2-grid-performance',
                 'q5-batch-performance', 'q5c-lossy-comparison'):
        if task in settings['tasks']:
            out += [w for w, _ in workloads.expand(settings, task, workloads.ADMIT_ALL) if w.official_comparable]
    return out


def ref_runs(settings: dict, items: list[Workload] | None = None,
             base: Path | None = None) -> dict[Path, tuple[Workload, int, int | None]]:
    """Unique official runs: run directory -> (a workload that needs it, frequency, batch)."""
    base = base or runs_root(settings)
    out: dict[Path, tuple[Workload, int, int | None]] = {}
    for w in items if items is not None else ref_workloads(settings):
        for k in batches_of(w):
            for f in w.frequencies:
                d = run_dir(base, w, f, k)
                if d in out:
                    other, of, ok = out[d]
                    if expected_env(other, of, ok) != expected_env(w, f, k) or other.scene.side != w.scene.side:
                        raise ValueError(f'{d}: {other.wid} and {w.wid} need different official inputs under one name')
                    continue
                out[d] = (w, f, k)
    return out


def timing_units(w: Workload, task: dict) -> list[Unit]:
    """Timed official units of a Q2 or Q5 workload (same uids as the earlier combined plan)."""
    base = dict(warmups=task['warmups'])
    if w.task == 'q2-grid-performance':
        if w.wid.startswith('serial-'):
            return [Unit(f'{w.wid}:official:w1', w.task, w.wid, 'official', 1, group='serial',
                         repeats=task['serial_repeats'], **base)]
        return [Unit(f'{w.wid}:official:w{n}', w.task, w.wid, 'official', n, group='parallel',
                     repeats=task['parallel_repeats'], **base) for n in task['workers']]
    if w.task == 'q5-batch-performance':
        return [Unit(f'{w.wid}:official:w{n}', w.task, w.wid, 'official', n, repeats=task['repeats'], **base)
                for n in task['workers']]
    if w.task == 'q5c-lossy-comparison':
        wlist = [task['workers']] if isinstance(task['workers'], int) else list(task['workers'])
        return [Unit(f'{w.wid}:official:w{n}', w.task, w.wid, 'official', n, repeats=task['repeats'], **base)
                for n in wlist]
    raise KeyError(w.task)


def timing_plan(settings: dict, task: str) -> list[tuple[Workload, list[Unit]]]:
    spec = settings['tasks'][task]
    return [(w, timing_units(w, spec)) for w, _ in workloads.expand(settings, task, workloads.ADMIT_ALL)
            if w.official_comparable]


def anchor_plan(settings: dict) -> list[tuple[Workload, list[Unit]]]:
    """Independent Q2 parallel C-hat remeasurements at the configured worker counts, before and after Q2/Q5."""
    task = settings['tasks'].get('q2-grid-performance', {})
    workers = task.get('anchor_workers')
    if not workers:
        return []
    if isinstance(workers, int):
        workers = [workers]
    if set(workers) - set(task['workers']):
        raise ValueError('each anchor worker count needs a Q2 parallel baseline')
    out = []
    for w, units in timing_plan(settings, 'q2-grid-performance'):
        if w.wid.startswith('parallel-') and w.mode == 'C' and w.beam == 'hat':
            picked = [replace(u, warmups=task.get('anchor_warmups', 1), repeats=task.get('anchor_repeats', 1))
                      for u in units if u.workers in workers]
            if picked:
                out.append((w, picked))
    return out


# -------------------------------------------------------------------- state ----


def product_error(d: Path, w: Workload) -> str | None:
    path = product(d, w)
    if not path.is_file() or not path.stat().st_size:
        return f'missing or empty official product: {path}'
    for path in (d / 'run.log', d / f'{STEM}.prt'):
        if path.is_file():
            with path.open('rb') as f:
                f.seek(max(0, path.stat().st_size - 4096))
                if b'fatal error' in f.read().lower():
                    return f'official program reported a fatal error: {path}'
    return None


def run_state(d: Path, w: Workload, frequency: int, k: int | None, meta: dict) -> str:
    """'ok' | 'failed' | 'stale' | 'missing' for one stored official run."""
    info = d / 'run.json'
    if not info.is_file():
        return 'missing'
    try:
        rec = json.loads(info.read_text())
    except ValueError:
        return 'missing'
    if rec.get('bellhop') != meta or not inputs_match(d, w, frequency, k):
        return 'stale'
    if rec.get('status') != 'PASS' or product_error(d, w):
        return 'failed'
    return 'ok'


def summarize(settings: dict, runs: dict, meta: dict) -> dict:
    counts = {'ok': 0, 'failed': 0, 'stale': 0, 'missing': 0}
    for d, (w, f, k) in runs.items():
        counts[run_state(d, w, f, k, meta)] += 1
    return counts


def ref_status(base: Path, w: Workload, meta: dict) -> dict:
    """State of all official runs of one workload: ok, the sum of their wall times, the first problem."""
    total, first = 0.0, None
    for k in batches_of(w):
        for f in w.frequencies:
            d = run_dir(base, w, f, k)
            state = run_state(d, w, f, k, meta)
            if state != 'ok':
                if first is None:
                    error = ''
                    if state == 'failed':
                        error = (json.loads((d / 'run.json').read_text()).get('error') or 'official run failed')
                    first = {'state': state, 'dir': str(d), 'error': error, 'log': d / 'run.log'}
                continue
            total += json.loads((d / 'run.json').read_text()).get('wall_s') or 0.0
    return {'ok': first is None, 'wall_s': total, 'problem': first}


def ref_record(ctx, w: Workload, u: Unit) -> dict:
    """The record of a workload's official reference in a SWIFT task, taken from the baseline."""
    from .executor import _record
    status = ref_status(ctx.baseline, w, ctx.bellhop_meta)
    if status['ok']:
        out = {'status': 'PASS', 'error': None, 'wall_s': status['wall_s'], 'batches': len(batches_of(w))}
    else:
        p = status['problem']
        out = {'status': 'FAIL', 'wall_s': None,
               'error': f"official reference {p['state']} at {p['dir']}" + (f": {p['error']}" if p['error'] else '')
                        + ('' if p['state'] == 'failed' else ' (run `make baseline`)')}
    rec = _record(w, u, 0, out)
    rec['source'] = 'baseline'
    return rec


def require(settings: dict, items: list[Workload], meta: dict, base: Path | None = None, *,
            allow_failed: bool = False) -> list[str]:
    """Problems that keep a SWIFT run from using the baseline (empty: every reference is there and current)."""
    if not meta:
        return ['no official BELLHOP build metadata: run `make baseline` first']
    counts = summarize(settings, ref_runs(settings, items, base), meta)
    bad = {k: v for k, v in counts.items() if k != 'ok' and v and not (allow_failed and k == 'failed')}
    return [f'{v} official reference runs {k}' for k, v in bad.items()]


# ------------------------------------------------------------- execution ----


def run_refs(ctx, settings: dict, *, rerun: bool, log=print) -> dict:
    """Run every official reference that is missing, stale or failed (all of them with ``rerun``)."""
    meta = ctx.bellhop_meta
    runs = ref_runs(settings)
    todo = [(d, w, f, k) for d, (w, f, k) in runs.items() if rerun or run_state(d, w, f, k, meta) != 'ok']
    log(f'[baseline] official references: {len(runs)} runs, {len(todo)} to run')
    jobs = []
    for d, w, f, k in todo:
        shutil.rmtree(d, ignore_errors=True)
        write_inputs(w, d, f, k)
        jobs.append({'argv': [str(ctx.bellhop), STEM], 'cwd': d, 'log': d / 'run.log'})
    progress, lock = ctx.progress, threading.Lock()
    if progress:
        progress.add_steps('b0-references', len(jobs))
        if jobs:
            progress.note('b0-references', 'official single-frequency references')

    def done(index: int, result: dict) -> None:
        d, w, f, k = todo[index]
        rec = {k_: result.get(k_) for k_ in ('status', 'error', 'wall_s', 'user_s', 'system_s', 'peak_rss_bytes',
                                              'exit_code')}
        rec.update(frequency=f, batch=k, workload=w.wid, bellhop=meta)
        if rec['status'] == 'PASS' and (error := product_error(d, w)):
            rec.update(status='FAIL', error=error)
        (d / 'run.json').write_text(json.dumps(rec, indent=1) + '\n')
        if progress:
            with lock:
                progress.tick('b0-references', str(d.relative_to(runs_root(settings))), ok=rec['status'] == 'PASS',
                              keep_current=True)

    def beat(done_count, total):
        with lock:
            progress.beat(pool=(done_count, total))
    if not jobs:
        return summarize(settings, runs, meta)
    workers = min(settings['baseline']['reference_workers'], len(ctx.cpus))
    procs.measure_pool(jobs, workers=workers, cpus=ctx.cpus, stop_on_failure=False, on_done=done,
                       on_progress=beat if progress else None, **ctx.limits())
    if progress:
        progress.current = None
    return summarize(settings, runs, meta)


def timing_metadata(ctx, w: Workload, u: Unit) -> dict:
    return {'bellhop': ctx.bellhop_meta, 'frequencies': w.frequencies, 'timed_batches': timed_batches(w),
            'workers': u.workers, 'warmups': u.warmups, 'repeats': u.repeats, 'cpus': ctx.cpus,
            'seed': ctx.settings['run']['seed'], 'host': ctx.machine.get('host'), 'kernel': ctx.machine.get('kernel'),
            'lscpu_topology': ctx.machine.get('lscpu_topology')}


def timing_dir_valid(ctx, w: Workload, u: Unit) -> bool:
    d = unit_dir(ctx, w, u)
    try:
        if json.loads((d / 'bellhop.json').read_text()) != timing_metadata(ctx, w, u):
            return False
        batches = timed_batches(w)
        freqs = {f'f{f:05d}' for f in w.frequencies}
        children = {p.name for p in d.iterdir() if p.is_dir()}
        if children != ({f'b{k:03d}' for k in batches} if is_session(w) else freqs):
            return False
        if is_session(w) and any({p.name for p in (d / f'b{k:03d}').iterdir() if p.is_dir()} != freqs for k in batches):
            return False
    except (OSError, ValueError):
        return False
    return all(inputs_match(job_dir(d, f, k), w, f, k) for k in timed_batches(w) for f in w.frequencies)


def prune_timing(ctx, task: str, plan: list, *, rerun: bool) -> list[str]:
    """Drop the records (and inputs) of timed units that are no longer valid; returns their uids."""
    from .executor import read_records, replace_records
    valid = {u.uid: (w, u) for w, units in plan for u in units if not rerun and timing_dir_valid(ctx, w, u)}
    records = read_records(ctx, task)
    keep = []
    for r in records:
        if r['uid'] in valid:
            w, u = valid[r['uid']]
            if (0 <= r['block'] < u.warmups + u.repeats and r['warmup'] == (r['block'] < u.warmups)
                    and (r['status'] != 'PASS' or valid_timing_block(r, w))):
                keep.append(r)
    if len(records) != len(keep):
        replace_records(ctx, task, keep)
    paths = {unit_dir(ctx, w, u) for w, u in valid.values()}
    for path in (ctx.work / task).glob('*/*'):
        if path.is_dir() and path not in paths:
            shutil.rmtree(path)
    return [u.uid for _, units in plan for u in units if u.uid not in valid]


def unit_dir(ctx, w: Workload, u: Unit) -> Path:
    return ctx.dir(w, u.uid.split(':', 1)[1].replace(':', '_'))


def timed_batches(w: Workload) -> list[int | None]:
    if not w.official_comparable:
        return []
    return w.official_timed_indices if is_session(w) else [None]


def job_dir(d: Path, frequency: int, k: int | None) -> Path:
    return (d / f'b{k:03d}' if k is not None else d) / f'f{int(frequency):05d}'


def run_official(ctx, w: Workload, u: Unit, block: int, *, source: str = 'baseline') -> dict:
    """One timed official execution: every frequency (of every timed batch) through a pool of ``u.workers``."""
    from .executor import _record
    d = unit_dir(ctx, w, u)
    if not timing_dir_valid(ctx, w, u):
        shutil.rmtree(d, ignore_errors=True)
        for k in timed_batches(w):
            for f in w.frequencies:
                write_inputs(w, job_dir(d, f, k), f, k)
        (d / 'bellhop.json').write_text(json.dumps(timing_metadata(ctx, w, u), indent=1) + '\n')
    # Rotate the sampled positions across blocks to separate run order from track position.
    indices = timed_batches(w)
    shift = (block - u.warmups) % len(indices)
    order = indices[shift:] + indices[:shift]
    observations, status, error = {}, 'PASS', None
    for k in order:
        jobs = [{'argv': [str(ctx.bellhop), STEM], 'cwd': job_dir(d, f, k), 'log': job_dir(d, f, k) / 'run.log'}
                for f in w.frequencies]
        for job in jobs:
            product(job['cwd'], w).unlink(missing_ok=True)
            (job['cwd'] / f'{STEM}.prt').unlink(missing_ok=True)
        last = procs.measure_pool(jobs, workers=u.workers, cpus=ctx.cpus, on_progress=ctx.pool_progress(),
                                  **ctx.limits())
        observations[k] = last
        error = last.get('error')
        if last['status'] == 'PASS':
            error = next((e for job in jobs if (e := product_error(job['cwd'], w))), None)
        if error or last['status'] != 'PASS':
            status = 'FAIL'
            break
    out = {'status': status, 'error': error, 'batches': len(observations)}
    for key, reduce in (('wall_s', sum), ('user_s', sum), ('system_s', sum), ('peak_rss_bytes', max),
                        ('rss_upper_bound_bytes', max)):
        values = [r[key] for r in observations.values() if r.get(key) is not None]
        out[key] = reduce(values) if values else None
    if is_session(w):
        out['batch_indices'] = sorted(observations)
        out['batch_walls_s'] = [observations[k]['wall_s'] for k in out['batch_indices']]
    rec = _record(w, u, block, out)
    rec['source'] = source
    return rec


def timing_records(ctx, task: str, plan: list) -> tuple[list[dict], list[str]]:
    """Only complete units supply denominators. Retain current failures for diagnostic exports."""
    from .executor import read_records
    by_unit = defaultdict(list)
    for r in read_records(ctx, task):
        by_unit[r['uid']].append(r)
    records, missing = [], []
    for w, units in plan:
        for u in units:
            if not timing_dir_valid(ctx, w, u):
                missing.append(u.uid)
                continue
            blocks = range(u.warmups + u.repeats)
            rows = [r for r in by_unit[u.uid] if r['block'] in blocks and r['warmup'] == (r['block'] < u.warmups)]
            latest = {r['block']: r for r in rows}
            complete = all(b in latest and valid_timing_block(latest[b], w) for b in blocks)
            if not complete:
                missing.append(u.uid)
            records.extend(r for r in rows if complete or r['status'] != 'PASS')
    return records, missing


def valid_timing_block(row: dict, w: Workload) -> bool:
    if row['status'] != 'PASS' or not (row.get('wall_s') or 0) > 0:
        return False
    if not is_session(w):
        return True
    walls = row.get('batch_walls_s', [])
    return (row.get('batch_indices') == timed_batches(w) and len(walls) == len(timed_batches(w))
            and all(isinstance(v, (int, float)) and v > 0 for v in walls))


def baseline_context(ctx, settings: dict):
    """The context of the baseline layer: timing inputs and records under baseline/."""
    base = root(settings)
    return replace(ctx, work=base / 'timing', records=base / 'records')
