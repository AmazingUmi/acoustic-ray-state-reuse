"""q6f-adapted-fan: per-frequency default fans against the shared f_max fan (deep water only).

BELLHOP's default beam count (AT 2026-10-27 ``angleMod.f90``) at receiver range R (the last receiver range, m),
bottom depth D, frequency f and its fixed c0 = 1500 m/s is

    N(f) = max(int(pi / atan(D / (10 R))), max(int(0.3 R f / c0), 300)).

The study writes one odd f_max fan into every environment instead. Arms (Q2 deep C receivers, randomized blocks):

  adapted-pool   SWIFT Grid nonreuse, one process per frequency with N(f) written explicitly, a pool of ``workers``
  shared-pool    the same with the shared fan
  shared-reuse   SWIFT Grid reuse-frequency with the shared fan, one process, ``workers`` threads

Block 0 checks each arm against official runs with the same fans (``refs/``). Shallow water is not run: its default
fan (6283) already exceeds the shared 4001.
"""
from __future__ import annotations

import math
import shutil
from dataclasses import replace

from .. import baseline, compare, config, executor, export, procs, scenes, workloads
from ..baseline import STEM
from ..workloads import Unit, Workload
from . import common

TASK = 'q6f-adapted-fan'
ARMS = ('adapted-pool', 'shared-pool', 'shared-reuse')


def default_beam_count(range_m: float, depth_m: float, frequency_hz: float, c0: float = 1500.0) -> int:
    """BELLHOP's default number of beams for a positive receiver range and bottom depth."""
    if not (range_m > 0 and depth_m > 0 and frequency_hz > 0 and c0 > 0):
        raise ValueError('default_beam_count needs positive range, depth, frequency and c0')
    n = max(int(0.3 * range_m * frequency_hz / c0), 300)
    return max(int(math.pi / math.atan(depth_m / (10.0 * range_m))), n)


def validate(settings: dict, spec: dict) -> None:
    for key in ('frequency_count', 'workers', 'repeats'):
        common.positive_int(spec, key, TASK)
    common.nonneg_int(spec, 'warmups', TASK)
    common.positive_number(spec, 'rule_c0', TASK)
    if spec.get('scene') not in settings['scenes']['perf'] or spec.get('mode') != 'C':
        raise ValueError(f'{TASK}: needs a performance scene and mode C')
    if spec.get('beam') not in ('hat', 'gaussian'):
        raise ValueError(f'{TASK}: beam must be hat or gaussian')


def shared_workload(settings: dict, spec: dict) -> Workload:
    sid = spec['scene']
    scene, sspec = workloads.perf_scene(settings, sid)
    rr, rd = workloads.perf_receivers(sspec, spec['mode'])
    n = workloads.n_rays_for(settings, 1000.0 * sspec.get('ray_range_km', max(rr)), scene.c0())
    return Workload(f'{sid}-{spec["mode"]}-{spec["beam"]}', TASK, 'grid', scene, spec['mode'], spec['beam'],
                    config.study_frequencies(settings, spec['frequency_count']), n, rr, rd,
                    label=f'{sid} {spec["mode"]} {spec["beam"]}', layout='q6f-shared')


def adapted_workloads(w: Workload, spec: dict) -> list[Workload]:
    """One single-frequency workload per frequency with its default fan."""
    depth = float(w.scene.params['water_depth_m'])
    r_last = 1000.0 * w.ranges_km[-1]
    return [replace(w, wid=f'{w.wid}-f{f}', frequencies=[f],
                    n_rays=default_beam_count(r_last, depth, f, spec['rule_c0']), layout='q6f-adapted')
            for f in w.frequencies]


def build_plan(settings: dict, spec: dict) -> list:
    validate(settings, spec)
    w = shared_workload(settings, spec)
    base = dict(warmups=spec['warmups'], repeats=spec['repeats'])
    return [(w, [Unit(f'{w.wid}:{arm}:w{spec["workers"]}', TASK, w.wid, arm, spec['workers'], **base) for arm in ARMS])]


def plan(settings: dict, spec: dict) -> dict:
    p = build_plan(settings, spec)
    w = p[0][0]
    fans = [x.n_rays for x in adapted_workloads(w, spec)]
    info = workloads.describe(p)
    info.update(shared_fan=w.n_rays, adapted_fan_min=min(fans), adapted_fan_max=max(fans),
                adapted_over_shared_rays=sum(fans) / (w.n_rays * len(fans)), official_reference_runs=2 * len(fans))
    return info


def run_arm(ctx, w: Workload, u: Unit, block: int, spec: dict) -> dict:
    d = executor.swift_dir(ctx, w, u)
    shutil.rmtree(d, ignore_errors=True)
    if u.method == 'shared-reuse':
        ini = common.write_grid_inputs(d, baseline.expected_env(w, w.frequencies[0], None), w.scene.side, w.frequencies)
        out = procs.measure(common.grid_argv(ctx, ini, 'reuse-frequency', u.workers), cwd=d, log=d / 'run.log',
                            cpus=ctx.cpus[:u.workers], on_poll=ctx.poll(), **ctx.limits())
        products = [(w, d / 'out.shd')]
    else:
        items = adapted_workloads(w, spec) if u.method == 'adapted-pool' else [
            replace(w, wid=f'{w.wid}-f{f}', frequencies=[f]) for f in w.frequencies]
        jobs, products = [], []
        for x in items:
            j = d / f'f{x.frequencies[0]:05d}'
            ini = common.write_grid_inputs(j, baseline.expected_env(x, x.frequencies[0], None), w.scene.side,
                                           x.frequencies)
            jobs.append({'argv': common.grid_argv(ctx, ini, 'nonreuse', 1), 'cwd': j, 'log': j / 'run.log'})
            products.append((x, j / 'out.shd'))
        out = procs.measure_pool(jobs, workers=u.workers, cpus=ctx.cpus, on_progress=ctx.pool_progress(),
                                 **ctx.limits())
        out = {k: v for k, v in out.items() if k != 'runs'}
    check = None
    if out['status'] == 'PASS' and block == 0:
        try:
            results = []
            for x, path in products:
                ref_w = x if u.method == 'adapted-pool' else w
                refs = baseline.ref_files(ctx.baseline, ref_w)
                if ref_w is w and len(x.frequencies) == 1:
                    refs = [refs[w.frequencies.index(x.frequencies[0])]]
                results.append(compare.compare_grid_tl(ctx.parity, refs, path, x.frequencies))
            c = executor.combine(results)
            violations = compare.gate('grid', 'C', c, ctx.gates)
            check = {'against': 'official', 'summary': {k: v for k, v in c.items() if k != 'frequencies'},
                     'violations': violations, 'passed': not violations}
        except Exception as error:
            check = {'against': 'official', 'passed': False, 'violations': [f'check could not run: {error}']}
    common.drop_products(d)
    extra = {'rays_total': sum(x.n_rays for x, _ in products)}
    rec = executor._record(w, u, block, out, extra, check)
    rec['source'] = TASK
    return rec


def run(ctx, spec: dict, *, resume: bool = False, log=print) -> int:
    p = build_plan(ctx.settings, spec)
    w = p[0][0]
    state = common.official_refs(ctx, [w, *adapted_workloads(w, spec)], label=f'{TASK}-references', log=log)
    if state['failed'] or state['missing'] or state['stale']:
        log(f'[{TASK}] official references not ready: {state}')
        return 1
    if not resume:
        shutil.rmtree(ctx.work, ignore_errors=True)
    if ctx.progress:
        records = executor.read_records(ctx, TASK) if resume else []
        ctx.progress.add_task(TASK, p, executor.finished_blocks(records, p), records)
    return executor.run_plan(ctx, TASK, p, resume=resume, log=log,
                             unit_runner=lambda c, w_, u, b: run_arm(c, w_, u, b, spec))['failed']


def export_results(ctx, spec: dict, *, log=print) -> int:
    p = build_plan(ctx.settings, spec)
    w = p[0][0]
    records = executor.read_records(ctx, TASK)
    if not records:
        log(f'[{TASK}] no records; run make q6 ID=q6f')
        return 1
    missing = executor.unfinished_units(records, p)
    measured = export.measured(records)
    by_method = {next(iter(b.values()))['method']: b for b in measured.values()}
    q = {m: export.quartiles([r['wall_s'] for r in b.values()]) for m, b in by_method.items()}
    pairs = {}
    rows = []
    for num, den in (('adapted-pool', 'shared-pool'), ('adapted-pool', 'shared-reuse'), ('shared-pool', 'shared-reuse')):
        if num in by_method and den in by_method:
            r = export.median_ratio(by_method[num], by_method[den])
            pr = export.paired_ratio(by_method[num], by_method[den])
            pairs[f'{num}/{den}'] = {'independent': r, 'paired': pr}
            rows.append({'workload': w.label, 'numerator': num, 'denominator': den, 'ratio': r['median'],
                         'ratio_low': r['low'], 'ratio_high': r['high'], 'paired_median': pr.get('median'),
                         'paired_q1': pr.get('q1'), 'paired_q3': pr.get('q3')})
    fans = {x.frequencies[0]: x.n_rays for x in adapted_workloads(w, spec)}
    failed_checks = [{k: r.get(k) for k in ('uid', 'block', 'check')} for r in records
                     if (r.get('check') or {}).get('violations')]
    payload = {'task': TASK, 'spec': spec, 'shared_fan': w.n_rays, 'adapted_fans': fans,
               'adapted_over_shared_rays': sum(fans.values()) / (w.n_rays * len(fans)), 'wall_s': q, 'ratios': pairs,
               'checks': {m: export.check_of(records, next(iter(b.values()))['uid']) for m, b in by_method.items()},
               'unfinished_units': missing, 'check_failures': failed_checks,
               'failed_attempts': export.failures(records), 'records': len(records)}
    results = common.results_root(ctx.settings)
    common.write_json(results / 'data' / f'{TASK}.json', payload)
    export.write_csv(results / 'tables' / f'{TASK}.csv', rows)
    return 0 if records and not missing and not failed_checks else 4
