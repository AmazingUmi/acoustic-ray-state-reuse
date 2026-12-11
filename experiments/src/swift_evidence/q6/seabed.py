"""q6c-frequency-seabed: Q5c structure with a frequency-dependent bottom reflection (dB/m bottom).

The scene pairs are ``[const-R, -rf]``: the ``-rf`` scene differs only in the attenuation unit (``M``, dB/m) and the
bottom attenuation, so the water column stays attenuation-free and only the bottom reflection coefficient varies with
frequency. Workloads and SWIFT units are those of Q5c (``workloads.q5c_workloads``/``q5c_units``) with the strategy
parameters fixed in the configuration (``prefix-0``, ``prefix-tight``, ``prefix-ample``, ``sparse`` at
``sparse_stride``; no Q4 hand-off). Checks are those of Q5c: official parity on batches ``[0, official_batches)`` and
the full-session bitwise peer check (``executor.DUAL_CHECK_TASKS``). The official timing (one pool per timed batch,
``baseline.run_official``) is measured in the same invocation before the SWIFT blocks; both seabed models are rerun.
"""
from __future__ import annotations

import shutil
from dataclasses import replace
from functools import partial

from .. import baseline, config, executor, export, workloads
from ..workloads import Unit
from . import common

TASK = 'q6c-frequency-seabed'
OFFICIAL = f'{TASK}-official'


def task_dict(spec: dict) -> dict:
    return {k: v for k, v in spec.items() if k != 'sparse_stride'}


def validate(settings: dict, spec: dict) -> None:
    try:
        config._validate_q5c(task_dict(spec), settings['scenes']['perf'])
    except ValueError as error:
        raise ValueError(f'{TASK}: {str(error).replace("q5c-lossy-comparison ", "")}') from None
    common.positive_int(spec, 'sparse_stride', TASK)
    common.nonneg_int(spec, 'warmups', TASK)
    for _, rf in spec['scene_pairs']:
        if settings['scenes']['perf'][rf].get('ssp_opt', 'CVW')[2:3] != 'M':
            raise ValueError(f'{TASK}: {rf} must use the dB/m attenuation unit (third ssp_opt letter M)')


def parameters(spec: dict) -> dict:
    """Fixed strategy parameters in the shape ``q5c_units`` takes; matching ``ample_prefix_mib`` omits ``prefix-q4``."""
    return {'prefix_continuous_cache_bytes': int(spec['ample_prefix_mib']) << 20, 'sparse_stride': spec['sparse_stride']}


def build_plan(settings: dict, spec: dict) -> list:
    validate(settings, spec)
    task = task_dict(spec)
    out = []
    for w in workloads.q5c_workloads(settings, task):
        w = replace(w, task=TASK)
        out.append((w, workloads.q5c_units(w, task, parameters(spec))))
    return out


def official_plan(p: list, spec: dict) -> list:
    workers = spec['workers']
    return [(w, [Unit(f'{w.wid}:official:w{workers}', TASK, w.wid, 'official', workers, warmups=spec['warmups'],
                      repeats=spec['repeats'])]) for w, _ in p]


def plan(settings: dict, spec: dict) -> dict:
    p = build_plan(settings, spec)
    info = workloads.describe(p)
    official = workloads.describe(official_plan(p, spec))
    info.update(official_units=official['units'], official_executions=official['executions'],
                official_reference_runs=sum(len(w.frequencies) * len(baseline.batches_of(w)) for w, _ in p),
                media={w.scene.scene_id: w.medium for w, _ in p})
    return info


def official_context(ctx):
    return replace(ctx, work=ctx.work.parent / 'official-timing')


def run(ctx, spec: dict, *, resume: bool = False, log=print) -> int:
    p = build_plan(ctx.settings, spec)
    state = common.official_refs(ctx, [w for w, _ in p], label=f'{TASK}-references', log=log)
    if state['failed'] or state['missing'] or state['stale']:
        log(f'[{TASK}] official references not ready: {state}')
        return 1
    octx = official_context(ctx)
    op = official_plan(p, spec)
    if not resume:
        shutil.rmtree(ctx.work, ignore_errors=True)
        shutil.rmtree(octx.work, ignore_errors=True)
    if ctx.progress:
        orecs = executor.read_records(ctx, OFFICIAL) if resume else []
        ctx.progress.add_task(OFFICIAL, op, executor.finished_blocks(orecs, op), orecs)
        srecs = executor.read_records(ctx, TASK) if resume else []
        ctx.progress.add_task(TASK, p, executor.finished_blocks(srecs, p), srecs)
    failed = executor.run_plan(octx, OFFICIAL, op, resume=resume, log=log,
                               unit_runner=partial(baseline.run_official, source=TASK))['failed']
    failed += executor.run_plan(ctx, TASK, p, resume=resume, log=log)['failed']
    return failed


def _relabel_rf_rows(rows: list[dict]) -> list[dict]:
    """Rename ``lossy_over_lossless_*`` columns to ``rf_over_const_r_*``: water stays attenuation-free in both media."""
    out = []
    for row in rows:
        out.append({(k.replace('lossy_over_lossless_', 'rf_over_const_r_') if k.startswith('lossy_over_lossless_') else k): v
                    for k, v in row.items()})
    return out


def _relabel_rf_comparison(comp: dict) -> dict:
    out = {}
    for pkey, entry in comp.items():
        renamed = {k: v for k, v in entry.items() if k not in ('lossless_medium', 'lossy_medium')}
        renamed['const_r_medium'] = entry.get('lossless_medium')
        renamed['rf_medium'] = entry.get('lossy_medium')
        out[pkey] = renamed
    return out


def export_results(ctx, spec: dict, *, log=print) -> int:
    p = build_plan(ctx.settings, spec)
    octx = official_context(ctx)
    records = executor.read_records(ctx, TASK)
    if not records:
        log(f'[{TASK}] no records; run make q6 ID=q6c')
        return 1
    for r in records:
        if r['kind'] == 'unit':
            r['parameter_source'] = 'configuration'
    official, missing_official = baseline.timing_records(octx, OFFICIAL, official_plan(p, spec))
    unfinished = executor.unfinished_units(records, p)
    try:
        payload, rows = export.lossy_comparison(records + official, spec=task_dict(spec),
                                                measured_params=parameters(spec))
    except Exception as error:
        log(f'[{TASK}] export failed: {type(error).__name__}: {error}')
        return 1
    rows = _relabel_rf_rows(rows)
    rf_comp = _relabel_rf_comparison(payload.pop('lossy_vs_lossless', {}))
    payload.update(task=TASK, spec=spec, media={w.scene.scene_id: w.medium for w, _ in p},
                   rf_vs_const_r=rf_comp,
                   official_source=f'{TASK} (same invocation, measured before SWIFT blocks)',
                   missing_official_units=missing_official, unfinished_swift_units=unfinished,
                   check_failures=[{k: r.get(k) for k in ('uid', 'block', 'check', 'peer_check')} for r in records
                                   if (r.get('check') or {}).get('violations')
                                   or (r.get('peer_check') or {}).get('violations')],
                   records=len(records), baseline_records=len(official),
                   note='rf_over_const_r_* compares the dB/m seabed (-rf, CVM, attenuation-free water) with its '
                        'frequency-independent dB/wavelength seabed partner (CVW)')
    results = common.results_root(ctx.settings)
    common.write_json(results / 'data' / f'{TASK}.json', payload)
    export.write_csv(results / 'tables' / f'{TASK}.csv', rows)
    complete = not missing_official and not unfinished and not payload['check_failures']
    return 0 if complete else 4
