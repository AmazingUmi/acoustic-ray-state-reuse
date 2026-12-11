"""q6b-cost-decomposition: end-to-end S_cum(16) against per-batch BELLHOP as a chain of same-epoch arms.

One ``sail`` session per scene (C, hat, both elements). Arms, run in randomized blocks:

  official        BELLHOP, one process per frequency, both elements as sources (the Q5 baseline structure)
  swift-pool      SWIFT Grid nonreuse, one process per frequency, both elements as sources (same process and
                  source structure as ``official``; native ``.shd`` output)
  swift-group     SWIFT Grid reuse-frequency, one process per batch with all frequencies and both elements
                  (``workers`` threads, native ``.shd`` output)
  prefix-0        SWIFT Batch session, Prefix budget 0 (geometry kept, no cross-batch frequency state,
                  synchronous HDF5 shards)

The per-batch arms time the batches ``timed_indices`` and are interpolated in between, exactly as the Q5 official
timing; ``prefix-0`` times every batch. Block 0 checks every SWIFT arm on batch 0 against the two-source official
references of this subtask (``refs/``).

Ratios of cumulative medians telescope: official/prefix-0 = (official/swift-pool) x (swift-pool/swift-group)
x (swift-group/prefix-0); the export reports each factor and the identity.
"""
from __future__ import annotations

import shutil

from .. import baseline, compare, config, executor, export, procs, scenes, workloads
from ..baseline import STEM
from ..workloads import Unit, Workload
from . import common

TASK = 'q6b-cost-decomposition'
ARMS = ('official', 'swift-pool', 'swift-group', 'prefix-0')
CHAIN = (('official', 'swift-pool'), ('swift-pool', 'swift-group'), ('swift-group', 'prefix-0'))
MEANING = {
    ('official', 'swift-pool'): 'implementation, same process and source structure',
    ('swift-pool', 'swift-group'): 'process, I/O and cross-frequency reuse inside a batch',
    ('swift-group', 'prefix-0'): 'one session with cross-batch geometry reuse (and Batch HDF5)',
    ('official', 'prefix-0'): 'end-to-end (the Prefix (0) S_cum of Q5)',
}


def validate(settings: dict, spec: dict) -> None:
    perf = settings['scenes']['perf']
    for key in ('frequency_count', 'batches', 'batch_points', 'workers', 'repeats'):
        common.positive_int(spec, key, TASK)
    common.nonneg_int(spec, 'warmups', TASK)
    if spec['batches'] < 2:
        raise ValueError(f'{TASK}: batches must be at least 2')
    common.check_indices(spec.get('timed_indices'), spec['batches'], TASK, 'timed_indices')
    if spec.get('mode') != 'C':
        raise ValueError(f'{TASK}: mode must be C (the arms compare TL products)')
    if spec.get('beam') not in ('hat', 'gaussian'):
        raise ValueError(f'{TASK}: beam must be hat or gaussian')
    for sid in spec['scenes']:
        if sid not in perf or spec['track'] not in perf[sid].get('tracks', {}):
            raise ValueError(f'{TASK}: unknown scene or track {sid}/{spec["track"]}')
        if not workloads.track_official_comparable(perf[sid], spec['track']):
            raise ValueError(f'{TASK}: track {spec["track"]} has no official lattice')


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
                    official_timed_indices=list(spec['timed_indices']),
                    label=f'{sid} {track} {spec["mode"]} {spec["beam"]}', layout='q6b-session')


def units(w: Workload, spec: dict) -> list[Unit]:
    base = dict(warmups=spec['warmups'], repeats=spec['repeats'])
    workers = spec['workers']
    out = []
    for arm in ARMS:
        params = {'projection': 'prefix', 'prefix_cache_bytes': 0} if arm == 'prefix-0' else {}
        out.append(Unit(f'{w.wid}:{arm}:w{workers}', TASK, w.wid, arm, workers, params=params, **base))
    return out


def build_plan(settings: dict, spec: dict) -> list[tuple[Workload, list[Unit]]]:
    validate(settings, spec)
    return [(w, units(w, spec)) for w in (session_workload(settings, spec, sid) for sid in spec['scenes'])]


def reference_items(plan: list) -> list[Workload]:
    return [w for w, _ in plan]


def plan(settings: dict, spec: dict) -> dict:
    p = build_plan(settings, spec)
    info = workloads.describe(p)
    w = p[0][0]
    groups = len(w.official_timed_indices)
    info.update(official_reference_runs=sum(len(x.frequencies) * len(baseline.batches_of(x)) for x in reference_items(p)),
                processes_per_block={'official': groups * len(w.frequencies),
                                     'swift-pool': groups * len(w.frequencies),
                                     'swift-group': groups, 'prefix-0': 1})
    return info


# ------------------------------------------------------------------------ arms ----


def _job_dir(d, k: int, f: int | None = None):
    j = d / f'b{k:03d}'
    return j if f is None else j / f'f{int(f):05d}'


def write_arm_inputs(w: Workload, u: Unit, d) -> None:
    shutil.rmtree(d, ignore_errors=True)
    for k in w.official_timed_indices:
        if u.method == 'swift-group':
            j = _job_dir(d, k)
            scenes.write_env(j, STEM, baseline.expected_env(w, w.frequencies[0], k), w.scene.side)
            (j / 'grid.ini').write_text(common.grid_ini(w.frequencies))
            continue
        for f in w.frequencies:
            j = _job_dir(d, k, f)
            scenes.write_env(j, STEM, baseline.expected_env(w, f, k), w.scene.side)
            (j / 'grid.ini').write_text(common.grid_ini([f]))


def run_grid_arm(ctx, w: Workload, u: Unit, block: int) -> dict:
    """One timed execution of ``swift-pool`` or ``swift-group`` over the timed batches (both elements in one process)."""
    d = executor.swift_dir(ctx, w, u)
    write_arm_inputs(w, u, d)
    observations, status, error = {}, 'PASS', None
    for k in common.rotation(w.official_timed_indices, block, u.warmups):
        if u.method == 'swift-group':
            j = _job_dir(d, k)
            last = procs.measure(common.grid_argv(ctx, j / 'grid.ini', 'reuse-frequency', u.workers), cwd=j,
                                 log=j / 'run.log', cpus=ctx.cpus[:u.workers], on_poll=ctx.poll(), **ctx.limits())
        else:
            jobs = []
            for f in w.frequencies:
                j = _job_dir(d, k, f)
                jobs.append({'argv': common.grid_argv(ctx, j / 'grid.ini', 'nonreuse', 1), 'cwd': j,
                             'log': j / 'run.log'})
            last = procs.measure_pool(jobs, workers=u.workers, cpus=ctx.cpus, on_progress=ctx.pool_progress(),
                                      **ctx.limits())
        observations[k] = last
        if last['status'] != 'PASS':
            status, error = 'FAIL', last.get('error')
            break
    out = {'status': status, 'error': error, 'batches': len(observations), **common.aggregate(observations)}
    check = None
    if status == 'PASS' and block == 0:
        try:
            check = check_grid_arm(ctx, w, u, d)
        except Exception as error_:
            check = {'against': 'official', 'passed': False, 'violations': [f'check could not run: {error_}']}
    common.drop_products(d)
    rec = executor._record(w, u, block, out, None, check)
    rec['source'] = TASK
    return rec


def check_grid_arm(ctx, w: Workload, u: Unit, d) -> dict:
    """Batch 0 of a SWIFT Grid arm against the two-source official references of this subtask."""
    k = 0
    refs = baseline.ref_files(ctx.baseline, w, k)
    if u.method == 'swift-group':
        c = compare.compare_grid_tl(ctx.parity, refs, _job_dir(d, k) / 'out.shd', w.frequencies)
    else:
        results = [compare.compare_grid_tl(ctx.parity, [ref], _job_dir(d, k, f) / 'out.shd', [f])
                   for f, ref in zip(w.frequencies, refs)]
        c = executor.combine(results)
    violations = compare.gate('grid', 'C', c, ctx.gates)
    return {'against': 'official', 'batch': k, 'summary': {key: v for key, v in c.items() if key != 'frequencies'},
            'violations': violations, 'passed': not violations}


def runner(ctx, w: Workload, u: Unit, block: int) -> dict:
    if u.method == 'prefix-0':
        return executor.run_unit(ctx, w, u, block)
    if u.method == 'official':
        rec = baseline.run_official(ctx, w, u, block, source=TASK)
        common.drop_products(baseline.unit_dir(ctx, w, u))
        return rec
    return run_grid_arm(ctx, w, u, block)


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


# ---------------------------------------------------------------------- export ----


def arm_stats(blocks: dict, method: str, count: int) -> tuple[dict, dict]:
    """Per-batch, follow-up and cumulative quartiles of one arm, and the cumulative total of each block."""
    if method == 'prefix-0':
        curves = {b: [r['extra']['first_batch_total_s'], *r['extra']['followup_s']] for b, r in blocks.items()}
    else:
        curves = {b: export.official_curve(r, count) for b, r in blocks.items()}
    if any(len(v) != count for v in curves.values()):
        raise ValueError(f'{method}: inconsistent batch counts')
    totals = {b: sum(v) for b, v in curves.items()}
    return export.sequence_stats(list(curves.values()), count), totals


def decompose(records: list[dict]) -> tuple[dict, list[dict]]:
    out, rows = {}, []
    for wid, recs in export.by_workload(records).items():
        measured = export.measured(recs)
        count = recs[0].get('batch_count') or None
        stats, totals, sessions = {}, {}, {}
        by_method = {}
        for uid, blocks in measured.items():
            by_method[next(iter(blocks.values()))['method']] = blocks
        if count is None:
            p0 = by_method.get('prefix-0')
            count = 1 + len(next(iter(p0.values()))['extra']['followup_s']) if p0 else None
        if count is None:
            raise ValueError(f'{wid}: the batch count needs a measured prefix-0 session')
        for method, blocks in by_method.items():
            stats[method], totals[method] = arm_stats(blocks, method, count)
            sessions[method] = {b: {'wall_s': t, 'measurement_session': blocks[b].get('measurement_session')}
                                for b, t in totals[method].items()}
        ratios = []
        for a, b in (*CHAIN, ('official', 'prefix-0')):
            if a not in stats or b not in stats:
                continue
            r = export.ratio_summary(stats[a]['cumulative'][-1], stats[b]['cumulative'][-1])
            paired = export.paired_ratio(sessions[a], sessions[b])
            first = export.ratio_summary(stats[a]['per_batch'][0], stats[b]['per_batch'][0])
            follow = export.ratio_summary(stats[a]['followup_mean'], stats[b]['followup_mean'])
            ratios.append({'numerator': a, 'denominator': b, 'meaning': MEANING[a, b], 'cumulative': r,
                           'paired_cumulative': paired, 'first': first, 'followup': follow})
            rows.append({'workload': wid, 'numerator': a, 'denominator': b, 'meaning': MEANING[a, b],
                         'S_cumulative': r['median'], 'S_cumulative_low': r['low'], 'S_cumulative_high': r['high'],
                         'paired_n': paired.get('n'), 'paired_median': paired.get('median'),
                         'paired_q1': paired.get('q1'), 'paired_q3': paired.get('q3'),
                         'S_first': first['median'], 'S_followup': follow['median']})
        chain_set = set(CHAIN)
        chain = [x['cumulative']['median'] for x in ratios if (x['numerator'], x['denominator']) in chain_set]
        direct = next((x['cumulative']['median'] for x in ratios if (x['numerator'], x['denominator'])
                       == ('official', 'prefix-0')), None)
        product = None
        if len(chain) == len(CHAIN) and all(v is not None for v in chain):
            product = 1.0
            for v in chain:
                product *= v
        checks = {m: export.check_of(recs, next(iter(by_method[m].values()))['uid']) for m in by_method}
        out[wid] = {'batches': count, 'arms': {m: {'cumulative_s': stats[m]['cumulative'][-1],
                                                   'per_batch_s': stats[m]['per_batch'],
                                                   'followup_mean_s': stats[m]['followup_mean'],
                                                   'check': checks.get(m)} for m in stats},
                    'ratios': ratios, 'chain_product': product, 'direct': direct,
                    'chain_identity_relative_error': (abs(product / direct - 1.0) if product and direct else None)}
    return out, rows


def export_results(ctx, spec: dict, *, log=print) -> int:
    p = build_plan(ctx.settings, spec)
    records = executor.read_records(ctx, TASK)
    if not records:
        log(f'[{TASK}] no records; run make q6 ID=q6b')
        return 1
    for r in records:
        r.setdefault('batch_count', spec['batches'])
    missing = executor.unfinished_units(records, p)
    try:
        data, rows = decompose(records)
    except Exception as error:
        log(f'[{TASK}] export failed: {type(error).__name__}: {error}')
        return 1
    failed_checks = [{k: r.get(k) for k in ('uid', 'block', 'check')} for r in records
                     if (r.get('check') or {}).get('violations')]
    payload = {'task': TASK, 'spec': spec, 'workloads': data, 'unfinished_units': missing,
               'check_failures': failed_checks, 'failed_attempts': export.failures(records), 'records': len(records)}
    results = common.results_root(ctx.settings)
    common.write_json(results / 'data' / f'{TASK}.json', payload)
    export.write_csv(results / 'tables' / f'{TASK}.csv', rows)
    return 0 if not missing and not failed_checks else 4
