"""q6e-session-peer: full-session bitwise peer check of the Q5 1D workloads.

The Q5 1D tracks (``sail``, ``dive``, ``patrol``, ``scattered-1d``) across both beams (``hat``, ``gaussian``) are
rebuilt with ``session_workloads`` and run once (block 0, no warm-up) as ``prefix-0``, ``prefix`` (``prefix_mib``)
and ``sparse`` (``sparse_stride``) at ``workers``. The workloads are marked as having no official lattice here so that
the executor's block-0 peer check compares every complete session HDF5 bit for bit against ``sparse``
(``executor.verify_peer_sessions``, field ``check``). The official parity of these workloads is Q5's; this subtask
only extends the internal check from batches [0, 1] to all batches. Times are recorded but not used.
"""
from __future__ import annotations

import shutil
from dataclasses import replace

from .. import executor, export, workloads
from ..workloads import Unit
from . import common

TASK = 'q6e-session-peer'


def validate(settings: dict, spec: dict) -> None:
    perf = settings['scenes']['perf']
    for key in ('frequency_count', 'batches', 'batch_points', 'workers', 'prefix_mib', 'sparse_stride'):
        common.positive_int(spec, key, TASK)
    if spec['batches'] < 2:
        raise ValueError(f'{TASK}: batches must be at least 2')
    if not spec.get('modes') or any(m not in ('C', 'A') for m in spec['modes']):
        raise ValueError(f'{TASK}: modes must be a non-empty subset of C, A')
    if not spec.get('beams') or any(b not in ('hat', 'gaussian') for b in spec['beams']):
        raise ValueError(f'{TASK}: beams must be a non-empty subset of hat, gaussian')
    for sid in spec['scenes']:
        for track in spec['tracks']:
            if sid not in perf or track not in perf[sid].get('tracks', {}):
                raise ValueError(f'{TASK}: unknown scene or track {sid}/{track}')
            if not workloads.track_official_comparable(perf[sid], track):
                raise ValueError(f'{TASK}: {track} is not a 1D track')


def build_plan(settings: dict, spec: dict) -> list:
    validate(settings, spec)
    task = {**spec, 'official_batches': 0, 'official_timed_indices': []}
    out = []
    workers = spec['workers']
    for w in workloads.session_workloads(settings, task, TASK):
        w = replace(w, task=TASK, official_comparable=False, official_batches=0, official_timed_indices=[])
        us = [Unit(f'{w.wid}:prefix-0:w{workers}', TASK, w.wid, 'prefix-0', workers,
                   params={'projection': 'prefix', 'prefix_cache_bytes': 0}, warmups=0, repeats=1),
              Unit(f'{w.wid}:prefix:w{workers}', TASK, w.wid, 'prefix', workers,
                   params={'projection': 'prefix', 'prefix_cache_bytes': int(spec['prefix_mib']) << 20},
                   warmups=0, repeats=1),
              Unit(f'{w.wid}:sparse:w{workers}', TASK, w.wid, 'sparse', workers,
                   params={'projection': 'sparse', 'stride': spec['sparse_stride']}, warmups=0, repeats=1)]
        out.append((w, us))
    return out


def plan(settings: dict, spec: dict) -> dict:
    p = build_plan(settings, spec)
    assert all(executor.needs_peer_session_check(w) for w, _ in p)
    return workloads.describe(p)


def run(ctx, spec: dict, *, resume: bool = False, log=print) -> int:
    p = build_plan(ctx.settings, spec)
    if not resume:
        shutil.rmtree(ctx.work, ignore_errors=True)
    if ctx.progress:
        records = executor.read_records(ctx, TASK) if resume else []
        ctx.progress.add_task(TASK, p, executor.finished_blocks(records, p), records)
    return executor.run_plan(ctx, TASK, p, resume=resume, log=log)['failed']


def summary(records: list[dict], p: list) -> tuple[dict, list[dict]]:
    latest = {(r['uid'], r['block']): r for r in records}
    rows, totals = [], {'workloads': 0, 'identical_workloads': 0, 'units': 0, 'identical_units': 0}
    for w, units in p:
        totals['workloads'] += 1
        ok_all = True
        for u in units:
            r = latest.get((u.uid, 0))
            check = (r or {}).get('check') or {}
            ok = bool(r and r['status'] == 'PASS' and check.get('passed') is True and check.get('identical') is True)
            ok_all &= ok
            totals['units'] += 1
            totals['identical_units'] += ok
            rows.append({'workload': w.label, 'scene': w.scene.scene_id, 'track': w.track, 'mode': w.mode,
                         'beam': w.beam, 'method': u.method, 'workers': u.workers, 'batches': w.batch_count,
                         'status': (r or {}).get('status'), 'against': check.get('against'),
                         'identical': check.get('identical'), 'violations': '; '.join(check.get('violations', [])[:3]),
                         'wall_s': (r or {}).get('wall_s')})
        totals['identical_workloads'] += ok_all
    return totals, rows


def export_results(ctx, spec: dict, *, log=print) -> int:
    p = build_plan(ctx.settings, spec)
    records = executor.read_records(ctx, TASK)
    if not records:
        log(f'[{TASK}] no records; run make q6 ID=q6e')
        return 1
    totals, rows = summary(records, p)
    payload = {'task': TASK, 'spec': spec, 'totals': totals, 'rows': rows,
               'failed_attempts': export.failures(records), 'records': len(records),
               'scope': 'every batch of the session; prefix-0 and prefix against sparse at the same worker count'}
    results = common.results_root(ctx.settings)
    common.write_json(results / 'data' / f'{TASK}.json', payload)
    export.write_csv(results / 'tables' / f'{TASK}.csv', rows)
    return 0 if totals['identical_units'] == totals['units'] else 4
