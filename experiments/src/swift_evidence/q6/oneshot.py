"""q6d-oneshot-bound: offline bound when every batch position is known in advance.

Per scene (``sail``, C, hat, both elements), arms in randomized blocks:

  official-oneshot  BELLHOP, one process per frequency over the sorted unique 1 x (batches x batch_points) lattice,
                    both elements as sources, a pool of ``workers``
  swift-oneshot     SWIFT Grid reuse-frequency over the same lattice in one process with both elements as sources,
                    ``workers`` threads, native ``.shd`` output
  prefix-0, prefix  the sequential Batch sessions of the same track (Prefix budget 0 and ``prefix_mib``)

Block 0 checks ``swift-oneshot`` against the two-source official references of the lattice and both sessions against
the two-source official references of batch 0 (this subtask's ``refs/``). The export gives the session wall time over
each offline bound.
"""
from __future__ import annotations

import shutil
from dataclasses import replace

from .. import baseline, compare, config, executor, export, procs, scenes, workloads
from ..baseline import STEM
from ..workloads import Unit, Workload
from . import common

TASK = 'q6d-oneshot-bound'
ARMS = ('official-oneshot', 'swift-oneshot', 'prefix-0', 'prefix')


def validate(settings: dict, spec: dict) -> None:
    perf = settings['scenes']['perf']
    for key in ('frequency_count', 'batches', 'batch_points', 'workers', 'repeats'):
        common.positive_int(spec, key, TASK)
    common.nonneg_int(spec, 'warmups', TASK)
    if spec.get('mode') != 'C' or spec['batches'] < 2:
        raise ValueError(f'{TASK}: mode must be C and batches at least 2')
    if spec.get('beam') not in ('hat', 'gaussian'):
        raise ValueError(f'{TASK}: beam must be hat or gaussian')
    mib = spec.get('prefix_mib')
    if isinstance(mib, bool) or not isinstance(mib, int) or mib <= 0:
        raise ValueError(f'{TASK}: prefix_mib must be a positive integer')
    for sid in spec['scenes']:
        if sid not in perf or spec['track'] not in perf[sid].get('tracks', {}):
            raise ValueError(f'{TASK}: unknown scene or track {sid}/{spec["track"]}')
        points = workloads.make_track(perf[sid], spec['track'], spec['batch_points'], spec['batches'])
        if len({z for _, z in points}) != 1:
            raise ValueError(f'{TASK}: the one-shot lattice needs a constant-depth track')


def session_workload(settings: dict, spec: dict, sid: str) -> Workload:
    scene, sspec = workloads.perf_scene(settings, sid, session=True)
    n = workloads.n_rays_for(settings, 1000.0 * workloads.session_ray_range_km(sspec), scene.c0())
    track = spec['track']
    points = workloads.make_track(sspec, track, spec['batch_points'], spec['batches'])
    return Workload(f'{sid}-{track}-{spec["mode"]}-{spec["beam"]}', TASK, 'batch', scene, spec['mode'], spec['beam'],
                    config.study_frequencies(settings, spec['frequency_count']), n,
                    elements_m=list(sspec['elements_m']), track=track,
                    pattern_class=workloads.track_class(sspec, track), official_comparable=True, points=points,
                    batch_points=spec['batch_points'], batch_count=spec['batches'], official_batches=1,
                    label=f'{sid} {track} {spec["mode"]} {spec["beam"]}', layout='q6d-session')


def oneshot_workload(w: Workload) -> Workload:
    """The Grid workload of all positions at once: sorted unique ranges (km) at the track depth."""
    ranges = sorted({r for r, _ in w.points})
    depths = sorted({z for _, z in w.points})
    return replace(w, kind='grid', track='', pattern_class='', points=[], batch_points=0, batch_count=0,
                   official_batches=0, official_timed_indices=[], ranges_km=[r / 1000.0 for r in ranges],
                   depths_m=depths, layout='q6d-oneshot')


def units(w: Workload, spec: dict) -> list[Unit]:
    base = dict(warmups=spec['warmups'], repeats=spec['repeats'])
    workers = spec['workers']
    params = {'official-oneshot': {}, 'swift-oneshot': {},
              'prefix-0': {'projection': 'prefix', 'prefix_cache_bytes': 0},
              'prefix': {'projection': 'prefix', 'prefix_cache_bytes': int(spec['prefix_mib']) << 20}}
    return [Unit(f'{w.wid}:{arm}:w{workers}', TASK, w.wid, arm, workers, params=params[arm], **base) for arm in ARMS]


def build_plan(settings: dict, spec: dict) -> list:
    validate(settings, spec)
    return [(w, units(w, spec)) for w in (session_workload(settings, spec, sid) for sid in spec['scenes'])]


def reference_items(p: list) -> list[Workload]:
    return [x for w, _ in p for x in (w, oneshot_workload(w))]


def plan(settings: dict, spec: dict) -> dict:
    p = build_plan(settings, spec)
    info = workloads.describe(p)
    info.update(official_reference_runs=sum(len(x.frequencies) * len(baseline.batches_of(x)) for x in reference_items(p)),
                lattice_points={w.wid: len(oneshot_workload(w).ranges_km) for w, _ in p})
    return info


def run_swift_oneshot(ctx, w: Workload, u: Unit, block: int) -> dict:
    g = oneshot_workload(w)
    d = executor.swift_dir(ctx, w, u)
    shutil.rmtree(d, ignore_errors=True)
    scenes.write_env(d, STEM, baseline.expected_env(g, g.frequencies[0], None), g.scene.side)
    ini = d / 'grid.ini'
    ini.write_text(common.grid_ini(g.frequencies))
    out = procs.measure(common.grid_argv(ctx, ini, 'reuse-frequency', u.workers), cwd=d, log=d / 'run.log',
                        cpus=ctx.cpus[:u.workers], on_poll=ctx.poll(), **ctx.limits())
    check = None
    if out['status'] == 'PASS' and block == 0:
        try:
            c = compare.compare_grid_tl(ctx.parity, baseline.ref_files(ctx.baseline, g), d / 'out.shd', g.frequencies)
            violations = compare.gate('grid', 'C', c, ctx.gates)
            check = {'against': 'official', 'summary': {k: v for k, v in c.items() if k != 'frequencies'},
                     'violations': violations, 'passed': not violations}
        except Exception as error:
            check = {'against': 'official', 'passed': False, 'violations': [f'check could not run: {error}']}
    common.drop_products(d)
    rec = executor._record(w, u, block, out, None, check)
    rec['source'] = TASK
    return rec


def runner(ctx, w: Workload, u: Unit, block: int) -> dict:
    if u.method in ('prefix-0', 'prefix'):
        return executor.run_unit(ctx, w, u, block)
    if u.method == 'swift-oneshot':
        return run_swift_oneshot(ctx, w, u, block)
    g = oneshot_workload(w)
    rec = baseline.run_official(ctx, g, replace(u, wid=g.wid), block, source=TASK)
    common.drop_products(baseline.unit_dir(ctx, g, u))
    rec['check'] = {'against': 'none', 'passed': True, 'violations': []} if block == 0 and rec['status'] == 'PASS' else None
    return rec


def run(ctx, spec: dict, *, resume: bool = False, log=print) -> int:
    p = build_plan(ctx.settings, spec)
    state = common.official_refs(ctx, reference_items(p), label=f'{TASK}-references', log=log)
    if state['failed'] or state['missing'] or state['stale']:
        log(f'[{TASK}] official references not ready: {state}')
        return 1
    if not resume:
        shutil.rmtree(ctx.work, ignore_errors=True)
    if ctx.progress:
        records = executor.read_records(ctx, TASK) if resume else []
        ctx.progress.add_task(TASK, p, executor.finished_blocks(records, p), records)
    return executor.run_plan(ctx, TASK, p, resume=resume, log=log, unit_runner=runner)['failed']


def bound_summary(records: list[dict]) -> tuple[dict, list[dict]]:
    out, rows = {}, []
    for wid, recs in export.by_workload(records).items():
        measured = export.measured(recs)
        by_method = {next(iter(b.values()))['method']: b for b in measured.values()}
        q = {m: export.quartiles([r['wall_s'] for r in b.values()]) for m, b in by_method.items()}
        sessions = {m: {k: {'wall_s': r['wall_s'], 'measurement_session': r.get('measurement_session')}
                        for k, r in b.items()} for m, b in by_method.items()}
        entry = {'wall_s': q, 'ratios': {}}
        for num in ('prefix-0', 'prefix'):
            for den in ('official-oneshot', 'swift-oneshot'):
                if num in q and den in q:
                    r = export.ratio_summary(q[num], q[den])
                    pr = export.paired_ratio(sessions[num], sessions[den])
                    entry['ratios'][f'{num}/{den}'] = {'independent': r, 'paired': pr}
                    rows.append({'workload': wid, 'session': num, 'bound': den, 'ratio': r['median'],
                                 'ratio_low': r['low'], 'ratio_high': r['high'], 'paired_median': pr.get('median'),
                                 'paired_q1': pr.get('q1'), 'paired_q3': pr.get('q3'),
                                 'session_s': q[num].get('median'), 'bound_s': q[den].get('median')})
        out[wid] = entry
    return out, rows


def export_results(ctx, spec: dict, *, log=print) -> int:
    p = build_plan(ctx.settings, spec)
    records = executor.read_records(ctx, TASK)
    if not records:
        log(f'[{TASK}] no records; run make q6 ID=q6d')
        return 1
    missing = executor.unfinished_units(records, p)
    data, rows = bound_summary(records)
    failed_checks = [{k: r.get(k) for k in ('uid', 'block', 'check')} for r in records
                     if (r.get('check') or {}).get('violations')]
    payload = {'task': TASK, 'spec': spec, 'workloads': data, 'unfinished_units': missing,
               'check_failures': failed_checks, 'failed_attempts': export.failures(records), 'records': len(records),
               'note': 'ratios > 1: the sequential session takes longer than the offline bound with all positions known'}
    results = common.results_root(ctx.settings)
    common.write_json(results / 'data' / f'{TASK}.json', payload)
    export.write_csv(results / 'tables' / f'{TASK}.csv', rows)
    return 0 if not missing and not failed_checks else 4
