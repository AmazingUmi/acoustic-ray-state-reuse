"""Execution of the C++ solver side of the tasks: inputs, Grid/Batch runs, checks, records.

The official program does not run here: its reference outputs and timing are the baseline layer (``baseline.py``).
A ``ref`` unit records the state of the workload's official reference from the baseline (Q1, Q2, Q3, Q5, s0) or, in
Q4, runs the default Batch session that every other level is compared with. Every other unit is checked against the
reference on its first execution (``block 0``) and timed in all blocks.
"""
from __future__ import annotations

import json
import math
import random
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import baseline, compare, procs, scenes
from .baseline import STEM, lattice_of
from .workloads import Unit, Workload

GRID_FLAGS = {
    'nonreuse': [],
    'reuse-serial': ['--execution-mode', 'reuse', '--reuse-parallelism', 'serial'],
    'reuse-frequency': ['--execution-mode', 'reuse', '--reuse-parallelism', 'frequency'],
    'reuse-range': ['--execution-mode', 'reuse', '--reuse-parallelism', 'range'],
}
KEEP_FILES = ('grid.ini', 'batch.ini', 'track.csv', 'run.log', 'run.time.tsv')     # inputs and the run's own log
PAIR_TASKS = ('q1-grid-consistency', 'q3-batch-consistency')
DUAL_CHECK_TASKS = ('q5c-lossy-comparison', 'q6c-frequency-seabed')     # official parity + full-session peer check
# Phase timings and range projection diagnostics of the Grid PRT, by export name.
PRT_PHASES = {
    'Trace seconds': 'trace_s', 'Project seconds': 'project_s', 'Influence seconds': 'influence_s',
    'Scale seconds': 'scale_s', 'Solver wall seconds': 'solver_wall_s', 'writer seconds': 'writer_s',
    'writer finalize seconds': 'writer_finalize_s', 'Total solver and product seconds': 'solver_and_product_s',
    'SSP preparation seconds': 'ssp_preparation_s', 'Trace passes': 'trace_passes',
    'effective reuse worker count': 'effective_reuse_workers',
    'Range worker launch seconds': 'range_worker_launch_s', 'Range kernel setup worker seconds': 'range_kernel_setup_s',
    'Range projection budget bytes': 'range_budget_bytes', 'Range projection buffer peak bytes': 'range_buffer_peak_bytes',
    'Range projection bytes per frequency': 'range_bytes_per_frequency',
    'Range projection batch frequency capacity': 'range_batch_capacity', 'Range projection batch count': 'range_batch_count',
}


@dataclass
class Context:
    settings: dict
    grid: Path
    batch: Path
    bellhop: Path
    snapshot: Path
    cpus: list[int]
    work: Path                     # <root>/latest/<profile>/work (SWIFT) or baseline/timing
    records: Path                  # <root>/latest/<profile>/records (SWIFT) or baseline/records
    parity: object = None          # upstream bellhop_parity
    machine: dict = field(default_factory=dict)
    progress: object = None          # progress.Progress or None
    batch_parity: object = None    # upstream batch_parity (Batch readers, session index)
    gates: dict | None = None      # upstream gate constants (compare.upstream_gates)
    baseline: Path = Path()        # baseline/runs: official reference runs
    bellhop_meta: dict = field(default_factory=dict)

    def limits(self) -> dict:
        run = self.settings['run']
        return dict(timeout_s=run['timeout_s'], rss_limit=run['max_process_rss_bytes'])

    def dir(self, w: Workload, *parts: str) -> Path:
        return self.work.joinpath(w.task, w.wid, *parts)

    def poll(self):
        """Heartbeat callback for one measured process, or None when no progress is tracked."""
        p = self.progress
        return None if p is None else (lambda rss: p.beat(rss_bytes=rss))

    def pool_progress(self):
        p = self.progress
        return None if p is None else (lambda done, total: p.beat(pool=(done, total)))


def f17(x: float) -> str:
    return format(x, '.17g')


# ------------------------------------------------------------------ inputs ----


def env_text(w: Workload, frequency: float) -> str:
    sources = w.elements_m or None
    return w.scene.env_text(frequency=frequency, beams=w.n_rays, mode=w.mode, beam=w.beam,
                            ranges_km=w.ranges_km, depths_m=w.depths_m, sources_m=sources)


def swift_dir(ctx: Context, w: Workload, u: Unit) -> Path:
    return ctx.dir(w, u.uid.split(':', 1)[1].replace(':', '_'))


def input_texts(w: Workload) -> dict[str, str]:
    freqs = ','.join(str(f) for f in w.frequencies)
    if w.kind == 'grid':
        formats = 'origin,hdf5' if w.task == 'q1-grid-consistency' else 'origin'
        ini = (f'[inputs]\nenv = {STEM}.env\n[acoustic]\nfrequencies-hz = {freqs}\n'
               f'[products]\noutput = out\noutput-format = {formats}\n')
        return {f'{STEM}.env': env_text(w, w.frequencies[0]), 'grid.ini': ini}
    rr, rd = lattice_of(w, 0)
    env = w.scene.env_text(frequency=w.frequencies[0], beams=w.n_rays, mode=w.mode, beam=w.beam,
                           ranges_km=rr, depths_m=rd, sources_m=w.elements_m[:1])
    track = 'range_m,depth_m,time_s\n' + ''.join(
        f'{f17(r)},{f17(z)},{i if w.dt_s == 1.0 else f17(i * w.dt_s)}\n' for i, (r, z) in enumerate(w.points))
    ini = (f'[inputs]\nenv = {STEM}.env\narray-depths = {",".join(f17(z) for z in w.elements_m)}\n'
           f'target-trajectory = track.csv\n[acoustic]\nmode = {w.mode}\nfrequencies-hz = {freqs}\n'
           '[products]\noutput = out\n')
    return {f'{STEM}.env': env, 'batch.ini': ini, 'track.csv': track}


def write_swift_inputs(w: Workload, d: Path) -> Path:
    texts = input_texts(w)
    scenes.write_env(d, STEM, texts.pop(f'{STEM}.env'), w.scene.side)
    for name, body in texts.items():
        (d / name).write_text(body)
    return d / f'{w.kind}.ini'


def clear_products(d: Path) -> None:
    """Remove everything a SWIFT run wrote in ``d`` (products, session directories such as ``.swift-batch-*``,
    sidecars), keeping the inputs (``case.*``, the ini, the track) and the run log."""
    if not d.is_dir():
        return
    for path in d.iterdir():
        if path.name in KEEP_FILES or path.name.startswith(f'{STEM}.'):
            continue
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        else:
            path.unlink(missing_ok=True)


def swift_argv(ctx: Context, w: Workload, u: Unit, ini: Path) -> list[str]:
    if w.kind == 'grid':
        argv = [str(ctx.grid), '--config', str(ini), '--workers', str(u.workers), '--accumulation', 'binary32',
                *GRID_FLAGS[u.method]]
    else:
        projection = u.params.get('projection', 'sparse' if u.method == 'sparse' else 'prefix')
        param_key = 'prefix_cache_bytes' if projection == 'prefix' else 'stride'
        if (w.task in ('q5-batch-performance', 'q5b-speed-sensitivity', 'q5c-lossy-comparison')
                and (param_key not in u.params or u.params[param_key] is None)):
            raise ValueError('Q5/Q5b/Q5c execution requires parameters selected by Q4')
        argv = [str(ctx.batch), '--config', str(ini), '--workers', str(u.workers), '--accumulation', 'binary32',
                '--projection-mode', projection]
        if projection == 'prefix' and u.params.get('prefix_cache_bytes') is not None:
            argv += ['--prefix-cache-bytes', str(u.params['prefix_cache_bytes'])]
        if projection == 'sparse':
            argv += ['--projection-checkpoint-stride', str(u.params.get('stride', 64))]
        if w.batch_count > 1:
            argv += ['--target-batch-size', str(w.batch_points)]
    if 'trace_workers' in u.params:
        argv += ['--trace-workers', str(u.params['trace_workers'])]
    return argv


# --------------------------------------------------------------- reference ----


def run_ref(ctx: Context, w: Workload, u: Unit) -> dict:
    """Reference of a workload: the default Batch session (Q4, run here) or the official runs (from the baseline)."""
    if w.task != 'q4-batch-parameters':
        return baseline.ref_record(ctx, w, u)
    root = ctx.dir(w, 'ref')
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    ini = write_swift_inputs(w, root)
    argv = swift_argv(ctx, w, u, ini)
    out = procs.measure(argv, cwd=root, log=root / 'run.log', cpus=ctx.cpus[:u.workers], on_poll=ctx.poll(), **ctx.limits())
    if out['status'] == 'PASS':
        try:
            compare.read_session(ctx.batch_parity, root)
        except Exception as error:
            out.update(status='FAIL', error=f'invalid default session: {error}')
    return _record(w, u, 0, out)


def _record(w: Workload, u: Unit, block: int, out: dict, extra: dict | None = None, check: dict | None = None) -> dict:
    keep = ('status', 'error', 'wall_s', 'user_s', 'system_s', 'peak_rss_bytes', 'rss_upper_bound_bytes',
            'exit_code', 'batches', 'batch_indices', 'batch_walls_s', *procs.TIME_COUNTERS)
    rec = {'task': w.task, 'uid': u.uid, 'wid': w.wid, 'label': w.label, 'method': u.method, 'workers': u.workers,
           'group': u.group, 'params': u.params, 'block': block, 'warmup': block < u.warmups,
           'frequency_count': len(w.frequencies), 'n_rays': w.n_rays, 'mode': w.mode, 'beam': w.beam,
           'track': w.track, 'pattern_class': w.pattern_class, 'official_comparable': w.official_comparable,
           'kind': 'ref' if u.method == 'ref' else 'unit',
           'recorded_utc': datetime.now(timezone.utc).isoformat()}
    if w.pool:
        rec['pool'] = w.pool
    if w.task == 'q1-grid-consistency':
        rec['grid_range'] = w.grid_range
    if w.medium:
        rec['medium'] = w.medium
    if w.base_scene:
        rec['base_scene'] = w.base_scene
    if w.task == 'q5b-speed-sensitivity' or w.speed_m_s is not None:
        rec.update(scene=w.scene.scene_id, speed_m_s=w.speed_m_s, mean_range_m=w.mean_range_m,
                   range_span_m=w.range_span_m, bounce_count=w.bounce_count)
    if w.task in DUAL_CHECK_TASKS:
        rec['scene'] = w.scene.scene_id
    if u.method in ('prefix-0', 'prefix-tight', 'prefix-ample'):
        rec['parameter_source'] = 'configuration'
    rec.update({k: out[k] for k in keep if k in out})
    if extra:
        rec['extra'] = extra
    if check is not None:
        rec['check'] = check
    return rec


# -------------------------------------------------------------------- units ----


def read_prt_phases(path: Path) -> dict:
    """First value of each ``PRT_PHASES`` line (``name = number``) of a Grid PRT; absent names are left out."""
    out = {}
    if not path.is_file():
        return out
    for line in path.read_text(errors='replace').splitlines():
        name, sep, value = line.partition(' = ')
        key = PRT_PHASES.get(name.strip()) if sep else None
        if key and key not in out:
            try:
                number = float(value)
            except ValueError:
                continue
            if math.isfinite(number):
                out[key] = number
    return out


def needs_peer_session_check(w: Workload) -> bool:
    """Multi-batch workloads without an official 1:1 lattice (e.g. ``scattered-2d`` in Q5, all of Q5b) verify
    consistency on block 0 by full-session bitwise HDF5 comparison against ``sparse`` at each worker count."""
    return w.kind == 'batch' and w.batch_count > 1 and not w.official_comparable and w.task != 'q4-batch-parameters'


def needs_dual_session_check(w: Workload) -> bool:
    """Q5c (and the Q6 frequency-dependent seabed task) workloads verify BOTH official BELLHOP 1:1 parity on
    ``batches [0, 1]`` (``rec['check']``) AND full-session bitwise HDF5 identity across all SWIFT methods on block 0
    (``rec['peer_check']``)."""
    return w.kind == 'batch' and w.batch_count > 1 and w.task in DUAL_CHECK_TASKS


def run_unit(ctx: Context, w: Workload, u: Unit, block: int) -> dict:
    d = swift_dir(ctx, w, u)
    ini = d / ('grid.ini' if w.kind == 'grid' else 'batch.ini')
    if block == 0 or not ini.is_file():
        shutil.rmtree(d, ignore_errors=True)
        write_swift_inputs(w, d)
    else:
        clear_products(d)
    argv = swift_argv(ctx, w, u, ini)
    out = procs.measure(argv, cwd=d, log=d / 'run.log', cpus=ctx.cpus[:u.workers], on_poll=ctx.poll(), **ctx.limits())
    extra, check = {}, None
    defer_peer_check = needs_peer_session_check(w) and block == 0
    dual_peer_check = needs_dual_session_check(w) and block == 0
    if out['status'] == 'PASS':
        try:
            if w.kind == 'batch' and w.batch_count > 1:
                extra = _session_extra(out, d, ctx.batch_parity, w)
            elif w.kind == 'grid' and (phases := read_prt_phases(d / 'out.prt')):
                extra = {'phases': phases}
            if block == 0:
                if defer_peer_check:
                    compare.validate_session(ctx.batch_parity, d)
                else:
                    check = check_unit(ctx, w, u, d)
        except Exception as error:
            why = f'check could not run: {type(error).__name__}: {error}'
            check = {'against': 'official', 'passed': False, 'violations': [why]}
            if w.task == 'q4-batch-parameters':
                check.update(against='default-session', identical=False)
            elif defer_peer_check:
                check.update(against='sparse-session', identical=False)
            if w.batch_count > 1 and not extra:
                out.update(status='FAIL', error=why)
    if w.task not in PAIR_TASKS and not defer_peer_check and not dual_peer_check:
        clear_products(d)
    return _record(w, u, block, out, extra, check)


def _session_extra(out: dict, d: Path, bp, w: Workload) -> dict:
    """First-batch and follow-up times of a ``--target-batch-size`` session from its sidecar."""
    meta, _ = compare.session_files(bp, d)
    if (meta['batch_count'], meta['batch_size'], meta['point_count'], meta['frequency_count'], meta['element_count'],
        meta['mode']) != (w.batch_count, w.batch_points, len(w.points), len(w.frequencies), len(w.elements_m), w.mode):
        raise ValueError('batch index disagrees with the requested session')
    batches = meta['batches']
    per = [b['query_seconds'] + b['write_seconds'] for b in batches]
    first_total = out['wall_s'] - sum(per[1:])
    if (not math.isfinite(first_total) or first_total <= 0
            or any(not math.isfinite(b[k]) or b[k] < 0 for b in batches for k in ('query_seconds', 'write_seconds'))):
        raise ValueError('batch durations are invalid or exceed the process wall time')
    last = batches[-1]
    hot_cache = {k: last[k] for k in ('hot_cache_hits', 'hot_cache_misses', 'hot_cache_evictions',
                                      'hot_cache_bytes', 'hot_cache_peak_bytes', 'prefix_resumes',
                                      'projected_points', 'sparse_windows', 'sparse_replayed_points',
                                      'sparse_reconstructed_points')}
    for opt in ('prepared_event_capacity_entries', 'prepared_event_prefix_bytes'):
        if opt in last:
            hot_cache[opt] = last[opt]
    return {'setup_s': meta['setup_seconds'], 'sparse_precompute_s': meta['sparse_precompute_seconds'],
            'sparse_checkpoint_count': meta.get('sparse_checkpoint_count'),
            'sparse_checkpoint_bytes': meta.get('sparse_checkpoint_bytes'),
            'first_batch_total_s': first_total, 'followup_s': per[1:], 'batch_s': per,
            'peak_rss_by_batch_bytes': [b['peak_rss_bytes'] for b in batches],
            'hot_cache': hot_cache,
            'hot_cache_by_batch': [{k: b[k] for k in ('hot_cache_hits', 'hot_cache_misses', 'hot_cache_evictions',
                                                      'hot_cache_bytes')} for b in batches]}


# ------------------------------------------------------------------- checks ----


def combine(results: list[dict]) -> dict:
    """Worst case over several comparisons (batches) of the same kind."""
    if any(not r.get('ok') for r in results):
        return next(r for r in results if not r.get('ok'))
    out = {'ok': True}
    for key in results[0]:
        if key == 'ok':
            continue
        values = [r[key] for r in results]
        if isinstance(values[0], bool):
            out[key] = all(values)
        elif isinstance(values[0], (int, float)):
            low = key in ('equal_fraction', 'nonzero')
            out[key] = min(values) if low else (sum(values) if key in ('zero_mismatch', 'cells', 'count_mismatch_cells',
                                                                         'bounce_mismatch', 'n_official', 'n_swift')
                                                 else max(values))
    return out


def check_unit(ctx: Context, w: Workload, u: Unit, d: Path) -> dict:
    parity, bp = ctx.parity, ctx.batch_parity
    program = w.kind
    batches = []
    if w.task == 'q4-batch-parameters':
        diff = compare.sessions_equal(bp, ctx.dir(w, 'ref'), d)
        return {'against': 'default-session', 'passed': not diff, 'identical': not diff, 'differs': diff[:5], 'violations': diff[:5]}
    if program == 'grid':
        official = baseline.ref_files(ctx.baseline, w)
        if w.mode == 'C':
            c = compare.compare_grid_tl(parity, official, d / 'out.shd', w.frequencies)
        else:
            c = compare.compare_grid_arr(parity, official, compare.grid_arr_files(d, w.frequencies), w.frequencies)
        violations = compare.gate(program, w.mode, c, ctx.gates)
    else:
        results, violations = [], []
        fn = compare.compare_batch_tl if w.mode == 'C' else compare.compare_batch_arr
        for k in baseline.batches_of(w):
            if k is None:
                shape = (len(w.points), len(w.frequencies), len(w.elements_m))
                data, targets = compare.read_single_batch(bp, d / 'out.h5', w.mode, shape), w.points
            else:
                data, targets = compare.read_session_batch(bp, d, k), w.targets_of(k)
            import numpy as np
            if not np.array_equal(data.get('axes/element_depth_m'), w.elements_m):
                raise ValueError('axes/element_depth_m differs from requested array depths')
            result = fn(parity, data, targets, w.frequencies, baseline.ref_files(ctx.baseline, w, k))
            results.append(result)
            batch_violations = compare.gate(program, w.mode, result, ctx.gates)
            if k is not None:
                coverage = 'nonzero' if w.mode == 'C' else 'n_official'
                batches.append({'index': k, coverage: result.get(coverage), 'passed': not batch_violations,
                                'violations': batch_violations})
            for why in batch_violations:
                violations.append(why if k is None else f'batch {k}: {why}')
        c = combine(results)
    check = {'against': 'official', 'summary': {k: v for k, v in c.items() if k != 'frequencies'},
             'violations': violations, 'passed': not violations}
    if batches:
        check['batches'] = batches
    return check


# -------------------------------------------------------------------- driver ----


def write_records(ctx: Context, task: str, rec: dict) -> None:
    ctx.records.mkdir(parents=True, exist_ok=True)
    with (ctx.records / f'{task}.jsonl').open('a') as f:
        f.write(json.dumps(rec) + '\n')


def read_records(ctx: Context, task: str) -> list[dict]:
    path = ctx.records / f'{task}.jsonl'
    if not path.is_file():
        return []
    with path.open('rb') as stream:
        rows = []
        for line in stream:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    if line.endswith(b'\n'):
                        raise
                    print(f'{path}: ignoring an interrupted final record')
        return rows


def replace_records(ctx: Context, task: str, rows: list[dict]) -> None:
    ctx.records.mkdir(parents=True, exist_ok=True)
    path = ctx.records / f'{task}.jsonl'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    tmp.replace(path)


def planned_records(ctx: Context, task: str, plan: list) -> list[dict]:
    """Match current units and their actual inputs before resume or export. Keep all attempts of matching units."""
    allowed = {}
    for w, units in plan:
        inputs = input_texts(w)
        for u in units:
            if u.method != 'ref' or w.task == 'q4-batch-parameters':
                d = swift_dir(ctx, w, u)
                if not all((d / name).is_file() and (d / name).read_bytes() == body.encode()
                           for name, body in inputs.items()) or scenes.sidecars(d / f'{STEM}.env') != w.scene.side:
                    continue
            allowed[u.uid] = (w, u)
    rows = []
    for r in read_records(ctx, task):
        if r['uid'] not in allowed:
            continue
        w, u = allowed[r['uid']]
        if (r['params'] == u.params and r['workers'] == u.workers and r['n_rays'] == w.n_rays
                and r['frequency_count'] == len(w.frequencies) and 0 <= r['block'] < u.warmups + u.repeats
                and r['warmup'] == (r['block'] < u.warmups)):
            rows.append(r)
    return rows


def finished_blocks(records: list[dict], plan: list) -> set:
    latest = {(r['uid'], r['block']): r for r in records}
    done = {key for key, r in latest.items()
            if r['status'] == 'PASS'
            and not (r.get('check') or {}).get('violations')
            and not (r.get('peer_check') or {}).get('violations')}
    for w, units in plan:
        dual = needs_dual_session_check(w)
        peer_only = needs_peer_session_check(w)
        for u in units:
            if u.method in ('ref', 'official') or (u.uid, 0) not in done:
                continue
            check = latest[u.uid, 0].get('check') or {}
            peer_check = latest[u.uid, 0].get('peer_check') or {}
            if (check.get('passed') is not True
                    or ((w.task == 'q4-batch-parameters' or peer_only) and check.get('identical') is not True)
                    or (dual and (peer_check.get('passed') is not True or peer_check.get('identical') is not True))):
                done.discard((u.uid, 0))
        keys = [(u.uid, 0) for u in units if u.method != 'ref']
        if w.task in PAIR_TASKS and not (all(k in done for k in keys)
                and any(latest[k].get('pair', {}).get('identical') is True for k in keys)):
            done.difference_update(keys)
        if peer_only or dual:
            by_workers: dict[int, list[tuple[str, int]]] = {}
            for u in units:
                if u.method != 'ref':
                    by_workers.setdefault(u.workers, []).append((u.uid, 0))
            for group_keys in by_workers.values():
                if not all(k in done for k in group_keys):
                    done.difference_update(group_keys)
        if any(k not in done for k in keys):
            done.difference_update((u.uid, 0) for u in units if u.method == 'ref')
    return done


def unfinished_units(records, plan):
    """Distinguish interrupted measurements from the documented stop after a unit or reference fails."""
    latest = {(r['uid'], r['block']): r for r in records}
    missing = []
    for _, units in plan:
        for u in units:
            blocks = [latest.get((u.uid, b)) for b in range(u.warmups + u.repeats)]
            if any(row and row['status'] != 'PASS' for row in blocks):
                if u.method == 'ref':
                    break
            elif not all(blocks):
                missing.append(u.uid)
    return missing


def check_pair(ctx: Context, w: Workload, units: list[Unit]) -> dict:
    """Bitwise HDF5 comparison of N >= 2 units of a consistency workload against the anchor route
    (``nonreuse`` for Grid, ``prefix`` for Batch, else ``units[0]``)."""
    anchor = 'nonreuse' if w.kind == 'grid' else 'prefix'
    ordered = sorted(units, key=lambda u: (0 if u.method == anchor else 1, units.index(u)))
    paths = [swift_dir(ctx, w, u) / 'out.h5' for u in ordered]
    try:
        reader = ctx.parity._hdf5_arrays if w.kind == 'grid' else ctx.batch_parity.read_batch
        arrays = []
        for path in paths:
            compare.check_product_header(path, w.mode)
            data = reader(path)
            required = ('arrivals/count', 'arrivals/offsets') if w.mode == 'A' else (
                ('field/value_real', 'field/value_imag') if w.kind == 'grid' else ('field/transfer_real', 'field/transfer_imag'))
            if not set(required).issubset(data):
                raise ValueError(f'{path}: required {w.mode} datasets missing')
            arrays.append(data)
        diff: list[str] = []
        ref_data = arrays[0]
        for other_u, other_data in zip(ordered[1:], arrays[1:]):
            d = ctx.parity.arrays_equal(ref_data, other_data)
            if d:
                if len(ordered) == 2:
                    diff.extend(d)
                else:
                    diff.extend(f'{other_u.method}: {msg}' for msg in d)
    except Exception as error:
        diff = [f'pair check could not run: {type(error).__name__}: {error}']
    return {'methods': [u.method for u in ordered], 'workers': {u.method: u.workers for u in ordered},
            'identical': not diff, 'differences': diff[:10]}


def verify_peer_sessions(ctx: Context, w: Workload, items: list[tuple[Unit, dict]], *, field: str = 'check') -> None:
    """Attach block-0 full-session bitwise HDF5 checks (against ``sparse`` per worker count) into ``rec[field]``
    (``'check'`` for non-official-comparable workloads like ``scattered-2d``/Q5b; ``'peer_check'`` for dual-checked
    workloads like Q5c so official parity in ``rec['check']`` is never overwritten). Mutates records in place."""
    by_workers: dict[int, list[tuple[Unit, dict]]] = {}
    for u, rec in items:
        by_workers.setdefault(u.workers, []).append((u, rec))
    for group in by_workers.values():
        sparse_item = next(((u, r) for u, r in group if u.method == 'sparse'), None)
        peers = [(u, r) for u, r in group if u.method != 'sparse']
        sparse_bad = (sparse_item is None or sparse_item[1]['status'] != 'PASS'
                      or (field == 'check' and sparse_item[1].get('check')
                          and not sparse_item[1]['check'].get('passed', True)))
        if sparse_bad:
            why = ('missing sparse reference unit on block 0' if sparse_item is None
                   else 'sparse reference unit failed on block 0')
            for _, rec in peers:
                if rec['status'] == 'PASS' and not (rec.get(field) and rec[field].get('violations')):
                    rec[field] = {'against': 'sparse-session', 'passed': False, 'identical': False,
                                  'violations': [why]}
            continue
        su, srec = sparse_item
        ref_dir = swift_dir(ctx, w, su)
        try:
            compare.validate_session(ctx.batch_parity, ref_dir)
        except Exception as error:
            why = f'sparse reference session could not be read: {type(error).__name__}: {error}'
            srec[field] = {'against': 'peer-sessions', 'passed': False, 'identical': False, 'violations': [why]}
            for _, rec in peers:
                if rec['status'] == 'PASS' and not (rec.get(field) and rec[field].get('violations')):
                    rec[field] = {'against': 'sparse-session', 'passed': False, 'identical': False,
                                  'violations': [why]}
            continue
        group_violations: list[str] = []
        if not peers:
            group_violations.append('no peer unit to compare')
        for u, rec in peers:
            if rec['status'] != 'PASS':
                group_violations.append(f'{u.method} failed on block 0')
                continue
            if rec.get(field) and rec[field].get('violations'):
                group_violations.extend(f'{u.method}: {v}' for v in rec[field]['violations'])
                continue
            try:
                diff = compare.sessions_equal(ctx.batch_parity, ref_dir, swift_dir(ctx, w, u))
            except Exception as error:
                diff = [f'peer session check could not run: {type(error).__name__}: {error}']
            rec[field] = {'against': 'sparse-session', 'passed': not diff, 'identical': not diff,
                          'differs': diff[:5], 'violations': diff[:5]}
            if diff:
                group_violations.extend(f'{u.method}: {d}' for d in diff[:5])
        srec[field] = {'against': 'peer-sessions', 'passed': not group_violations,
                       'identical': not group_violations, 'violations': group_violations[:5]}


def run_plan(ctx: Context, task: str, plan: list[tuple[Workload, list[Unit]]], *, resume: bool,
             log=print, unit_runner=None, measurement_session=None, append=False) -> dict:
    """Execute a task plan: refs first, then randomized blocks of the timed units of each workload.
    ``unit_runner`` replaces ``run_unit`` (the baseline layer passes its timed official execution)."""
    runner = unit_runner or run_unit
    seed = ctx.settings['run']['seed']
    session = measurement_session or datetime.now(timezone.utc).isoformat()
    rows = read_records(ctx, task) if resume else []
    done = finished_blocks(rows, plan)
    if resume:
        replace_records(ctx, task, rows)
    elif not append:
        (ctx.records / f'{task}.jsonl').unlink(missing_ok=True)
        if unit_runner is None:
            shutil.rmtree(ctx.work / task, ignore_errors=True)
    failed = 0
    progress = ctx.progress
    for wi, (w, units) in enumerate(plan):
        log(f'[{task}] workload {wi + 1}/{len(plan)} {w.label}')
        timed = [u for u in units if u.method != 'ref']
        ref_failed = False
        for u in (u for u in units if u.method == 'ref'):
            if (u.uid, 0) in done:
                continue
            if progress:
                progress.begin(task, w, u, 0)
            rec = run_ref(ctx, w, u)
            write_records(ctx, task, rec)
            if progress:
                progress.finish(task, w, u, 0, rec)
            failed += rec['status'] != 'PASS'
            if rec['status'] != 'PASS':
                ref_failed = True
                log(f'  ref FAILED: {rec.get("error")}')
        if ref_failed:
            if progress:
                progress.skip_workload(task, w.wid)
            _drop_outputs(ctx.dir(w))
            continue
        dead: set[str] = set()
        pair_outputs = []
        for block in range(max((u.warmups + u.repeats for u in timed), default=0)):
            order = [u for u in timed if block < u.warmups + u.repeats and u.uid not in dead]
            random.Random(f'{seed}:{task}:{w.wid}:{block}').shuffle(order)
            dual_block0 = (block == 0 and unit_runner is None and needs_dual_session_check(w))
            defer_peer_block0 = (block == 0 and unit_runner is None and needs_peer_session_check(w))
            pending_block0: list[tuple[Unit, dict]] = []
            for u in order:
                if (u.uid, block) in done:
                    continue
                if progress:
                    progress.begin(task, w, u, block)
                rec = runner(ctx, w, u, block)
                rec['measurement_session'] = session
                if defer_peer_block0 or dual_block0:
                    pending_block0.append((u, rec))
                    continue
                if task in PAIR_TASKS and block == 0 and rec['status'] == 'PASS':
                    pair_outputs.append(u)
                    if len(pair_outputs) == len(timed):
                        rec['pair'] = check_pair(ctx, w, pair_outputs)
                        if not rec['pair']['identical']:
                            log(f'  {w.wid} internal comparison: {rec["pair"]["differences"]}')
                            failed += 1
                write_records(ctx, task, rec)
                if progress:
                    progress.finish(task, w, u, block, rec)
                if rec['status'] != 'PASS':
                    failed += 1
                    dead.add(u.uid)
                    log(f'  {u.uid} block {block} FAILED: {rec.get("error")}')
                elif rec.get('check') and rec['check'].get('violations'):
                    log(f'  {u.uid} check: {rec["check"]["violations"]}')
                    failed += 1
            if pending_block0:
                peer_field = 'peer_check' if dual_block0 else 'check'
                if ctx.batch_parity is not None or any(r['status'] == 'PASS' and r.get(peer_field) is None
                                                       for _, r in pending_block0):
                    verify_peer_sessions(ctx, w, pending_block0, field=peer_field)
                for u, rec in pending_block0:
                    write_records(ctx, task, rec)
                    if progress:
                        progress.finish(task, w, u, 0, rec)
                    if rec['status'] != 'PASS':
                        failed += 1
                        dead.add(u.uid)
                        log(f'  {u.uid} block 0 FAILED: {rec.get("error")}')
                    else:
                        bad = False
                        if rec.get('check') and rec['check'].get('violations'):
                            log(f'  {u.uid} check: {rec["check"]["violations"]}')
                            bad = True
                        if rec.get('peer_check') and rec['peer_check'].get('violations'):
                            log(f'  {u.uid} peer_check: {rec["peer_check"]["violations"]}')
                            bad = True
                        if bad:
                            failed += 1
                    clear_products(swift_dir(ctx, w, u))
        _drop_outputs(ctx.dir(w))
    return {'failed': failed}


def _drop_outputs(directory: Path) -> None:
    """Remove bulky product files of a finished workload; logs, inputs and sidecars stay."""
    for pattern in ('.swift-batch-*', '.swift-stage-*'):
        for path in sorted(directory.rglob(pattern)):
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
    for path in directory.rglob('*'):
        if path.is_file() and (path.suffix in ('.shd', '.arr', '.h5', '.ray') or path.name == 'out_batches.json'):
            path.unlink()
