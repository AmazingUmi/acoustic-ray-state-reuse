"""q6g-arrival-synthesis: broadband pressure synthesized from one arrival run against coherent reuse-frequency.

Per scene (Grid source, Q2 ray count, the Q2 A receivers, hat):

  accuracy phase (untimed)
    SWIFT Grid A at ``reference_hz`` and C ``reuse-frequency`` over the F study frequencies, each checked against the
    official runs of this subtask (``refs/``). From the arrivals,
        p(f) = sum_j a_j exp(2 pi f Im tau_j) exp(s i 2 pi f Re tau_j),   a_j = A_j exp(i phi_j),
    with the delay sign s and one complex scale fitted at ``reference_hz`` only (the arrival and C conventions of the
    beam family differ by a global factor); the relative L2 error of every frequency is then reported.
  timing phase (randomized blocks)
    ``arrivals``: the A process plus parsing and synthesis in this Python process; ``coherent``: the C process.
    Because Python ASCII parsing of ``out.arr`` is test-reader overhead rather than a compiled synthesizer, the export
    reports the C++ A process wall time, Python parse time, and NumPy synthesis time separately alongside the combined
    totals.

The synthesis applies the arrival amplitudes of one frequency to every frequency, so its error measures what the
coherent per-frequency computation adds (merging, caustic and beam-width terms), not an independent truth.
"""
from __future__ import annotations

import json
import math
import shutil
import statistics
import time

from .. import baseline, compare, config, executor, export, procs, workloads
from ..workloads import Unit, Workload
from . import common

TASK = 'q6g-arrival-synthesis'
ARMS = ('arrivals', 'coherent')


def validate(settings: dict, spec: dict) -> None:
    for key in ('frequency_count', 'workers', 'repeats', 'reference_hz'):
        common.positive_int(spec, key, TASK)
    common.nonneg_int(spec, 'warmups', TASK)
    if spec.get('beam') not in ('hat', 'gaussian'):
        raise ValueError(f'{TASK}: beam must be hat or gaussian')
    for sid in spec['scenes']:
        if sid not in settings['scenes']['perf']:
            raise ValueError(f'{TASK}: unknown performance scene {sid}')
    freqs = config.study_frequencies(settings, spec['frequency_count'])
    if spec['reference_hz'] not in freqs:
        raise ValueError(f'{TASK}: reference_hz must be one of the study frequencies {freqs[0]}..{freqs[-1]}')


def coherent_workload(settings: dict, spec: dict, sid: str) -> Workload:
    scene, sspec = workloads.perf_scene(settings, sid)
    rr, rd = workloads.perf_receivers(sspec, 'A')
    n = workloads.n_rays_for(settings, 1000.0 * sspec.get('ray_range_km', max(rr)), scene.c0())
    return Workload(f'{sid}-{spec["beam"]}', TASK, 'grid', scene, 'C', spec['beam'],
                    config.study_frequencies(settings, spec['frequency_count']), n, rr, rd,
                    label=f'{sid} synthesis {spec["beam"]}', layout='q6g-coherent')


def arrival_workload(w: Workload, spec: dict) -> Workload:
    from dataclasses import replace
    return replace(w, mode='A', frequencies=[spec['reference_hz']], layout='q6g-arrivals')


def build_plan(settings: dict, spec: dict) -> list:
    validate(settings, spec)
    out = []
    for sid in spec['scenes']:
        w = coherent_workload(settings, spec, sid)
        out.append((w, [Unit(f'{w.wid}:{arm}:w{spec["workers"]}', TASK, w.wid, arm, spec['workers'],
                             warmups=spec['warmups'], repeats=spec['repeats']) for arm in ARMS]))
    return out


def plan(settings: dict, spec: dict) -> dict:
    p = build_plan(settings, spec)
    info = workloads.describe(p)
    info.update(official_reference_runs=sum(len(w.frequencies) + 1 for w, _ in p))
    return info


# ------------------------------------------------------------------ synthesis ----


def arrival_table(cells: list[list[list[float]]]):
    """Flat arrays (cell index, complex amplitude, real delay, imaginary delay) from per-cell ARR rows."""
    import numpy as np
    index, amp, tr, ti = [], [], [], []
    for c, rows in enumerate(cells):
        for row in rows:
            index.append(c)
            amp.append(row[0] * complex(math.cos(math.radians(row[1])), math.sin(math.radians(row[1]))))
            tr.append(row[2])
            ti.append(row[3])
    return (np.array(index, np.int64), np.array(amp, np.complex128), np.array(tr, float), np.array(ti, float))


def synthesize(table, cells: int, frequencies, sign: int):
    """p[f, cell] = sum over the cell's arrivals of a exp(w Im tau) exp(sign i w Re tau), w = 2 pi f."""
    import numpy as np
    index, amp, tr, ti = table
    out = np.zeros((len(frequencies), cells), np.complex128)
    for k, f in enumerate(frequencies):
        omega = 2.0 * math.pi * f
        terms = amp * np.exp(omega * ti) * np.exp(sign * 1j * omega * tr)
        out[k] = (np.bincount(index, terms.real, minlength=cells) + 1j * np.bincount(index, terms.imag, minlength=cells))
    return out


def fit_scale(p_syn, p_ref) -> complex:
    """Least-squares complex scale c minimizing |c p_syn - p_ref|."""
    import numpy as np
    den = complex(np.vdot(p_syn, p_syn))
    return complex(np.vdot(p_syn, p_ref)) / den if den != 0 else 0j


def rel_l2(a, b) -> float:
    import numpy as np
    den = float(np.linalg.norm(b))
    num = float(np.linalg.norm(a - b))
    return num / den if den > 0 else (0.0 if num == 0 else math.inf)


def calibrated_errors(table, cells: int, frequencies, reference_hz: int, p_coherent) -> dict:
    """Delay sign and complex scale fitted at ``reference_hz``; relative L2 error of every frequency."""
    k_ref = list(frequencies).index(reference_hz)
    best = None
    for sign in (-1, 1):
        p_ref = synthesize(table, cells, [reference_hz], sign)[0]
        scale = fit_scale(p_ref, p_coherent[k_ref])
        err = rel_l2(scale * p_ref, p_coherent[k_ref])
        if best is None or err < best[2]:
            best = (sign, scale, err)
    sign, scale, _ = best
    p = synthesize(table, cells, frequencies, sign)
    errors = [rel_l2(scale * p[k], p_coherent[k]) for k in range(len(frequencies))]
    finite_errors = [e for e in errors if math.isfinite(e)]
    return {'sign': sign, 'scale_real': scale.real, 'scale_imag': scale.imag, 'reference_hz': reference_hz,
            'rel_l2_by_frequency': [common.finite_or_none(e) for e in errors],
            'rel_l2_median': statistics.median(finite_errors) if finite_errors else None,
            'rel_l2_max': max(finite_errors) if finite_errors and len(finite_errors) == len(errors) else None,
            'rel_l2_at_reference': common.finite_or_none(errors[k_ref])}


# ------------------------------------------------------------------- running ----


def _arrival_run(ctx, w: Workload, spec: dict, d, workers: int) -> tuple[dict, dict]:
    a = arrival_workload(w, spec)
    out = common.run_grid(ctx, d, baseline.expected_env(a, a.frequencies[0], None), w.scene.side, a.frequencies,
                          'nonreuse', workers)
    timing = {}
    if out['status'] == 'PASS':
        try:
            started = time.perf_counter()
            header, per_source = compare.parse_arr_multi(ctx.parity, d / 'out.arr')
            parsed = time.perf_counter()
            table = arrival_table(per_source[0])
            p = synthesize(table, len(per_source[0]), w.frequencies, -1)
            done = time.perf_counter()
        except Exception as error:
            out.update(status='FAIL', error=f'arrival synthesis failed: {type(error).__name__}: {error}')
            return out, timing
        timing = {'parse_s': parsed - started, 'synthesis_s': done - parsed, 'cells': len(per_source[0]),
                  'arrivals': int(len(table[0])), 'table': table, 'field': p}
    return out, timing


def accuracy(ctx, w: Workload, spec: dict, log=print) -> dict:
    a = arrival_workload(w, spec)
    da, dc = ctx.dir(w, 'accuracy-arrivals'), ctx.dir(w, 'accuracy-coherent')
    out_a, timing = _arrival_run(ctx, w, spec, da, 1)
    out_c = common.run_grid(ctx, dc, baseline.expected_env(w, w.frequencies[0], None), w.scene.side, w.frequencies,
                            'reuse-frequency', spec['workers'])
    row = {'wid': w.wid, 'scene': w.scene.scene_id, 'n_rays': w.n_rays, 'frequencies': len(w.frequencies),
           'cells': len(w.ranges_km) * len(w.depths_m),
           'runs': {'arrivals': {k: out_a.get(k) for k in ('status', 'error', 'wall_s')},
                    'coherent': {k: out_c.get(k) for k in ('status', 'error', 'wall_s')}}}
    if out_a['status'] != 'PASS' or out_c['status'] != 'PASS':
        row.update(passed=False, why='a run failed')
        return row
    try:
        ca = compare.compare_grid_arr(ctx.parity, baseline.ref_files(ctx.baseline, a), [da / 'out.arr'], a.frequencies)
        cc = compare.compare_grid_tl(ctx.parity, baseline.ref_files(ctx.baseline, w), dc / 'out.shd', w.frequencies)
        va, vc = compare.gate('grid', 'A', ca, ctx.gates), compare.gate('grid', 'C', cc, ctx.gates)
        _, _, rz, rr, p = ctx.parity.read_shd_frequencies(dc / 'out.shd')
        p_coherent = p[:, 0].reshape(len(w.frequencies), -1)
        if p_coherent.shape[1] != timing['cells']:
            raise ValueError('arrival cells and coherent receivers differ')
        errors = calibrated_errors(timing['table'], timing['cells'], w.frequencies, spec['reference_hz'], p_coherent)
        row.update(official_arrivals={'violations': va, 'passed': not va},
                   official_coherent={'violations': vc, 'passed': not vc},
                   arrivals=timing['arrivals'], synthesis=errors, passed=not va and not vc)
    except Exception as error:
        row.update(passed=False, why=f'accuracy could not be computed: {type(error).__name__}: {error}')
    common.drop_products(ctx.dir(w))
    return row


def runner(ctx, w: Workload, u: Unit, block: int, spec: dict, checks: dict) -> dict:
    d = executor.swift_dir(ctx, w, u)
    extra = {}
    if u.method == 'arrivals':
        out, timing = _arrival_run(ctx, w, spec, d, u.workers)
        if out['status'] == 'PASS':
            extra = {k: timing[k] for k in ('parse_s', 'synthesis_s', 'cells', 'arrivals')}
            extra['process_wall_s'] = out['wall_s']
            out['wall_s'] = out['wall_s'] + timing['parse_s'] + timing['synthesis_s']
    else:
        out = common.run_grid(ctx, d, baseline.expected_env(w, w.frequencies[0], None), w.scene.side, w.frequencies,
                              'reuse-frequency', u.workers)
    common.drop_products(d)
    check = checks.get(w.wid) if block == 0 and out['status'] == 'PASS' else None
    rec = executor._record(w, u, block, out, extra, check)
    rec['source'] = TASK
    return rec


def run(ctx, spec: dict, *, resume: bool = False, log=print) -> int:
    p = build_plan(ctx.settings, spec)
    items = [x for w, _ in p for x in (w, arrival_workload(w, spec))]
    state = common.official_refs(ctx, items, label=f'{TASK}-references', log=log)
    if state['failed'] or state['missing'] or state['stale']:
        log(f'[{TASK}] official references not ready: {state}')
        return 1
    acc_path = ctx.records / f'{TASK}.accuracy.json'
    expected_wids = [w.wid for w, _ in p]
    rows = None
    if resume and acc_path.is_file():
        try:
            loaded = json.loads(acc_path.read_text())
            by_wid = {r['wid']: r for r in loaded}
            if all(wid in by_wid and by_wid[wid].get('passed') for wid in expected_wids):
                rows = [by_wid[wid] for wid in expected_wids]
        except (ValueError, KeyError, TypeError):
            rows = None
    if not resume:
        shutil.rmtree(ctx.work, ignore_errors=True)
    if rows is None:
        rows = [accuracy(ctx, w, spec, log) for w, _ in p]
        common.write_json(acc_path, rows)
    checks = {r['wid']: {'against': 'official+synthesis', 'passed': bool(r.get('passed')),
                         'violations': [] if r.get('passed') else [r.get('why', 'official check failed')]} for r in rows}
    if ctx.progress:
        records = executor.read_records(ctx, TASK) if resume else []
        ctx.progress.add_task(TASK, p, executor.finished_blocks(records, p), records)
    failed = sum(not r.get('passed') for r in rows)
    failed += executor.run_plan(ctx, TASK, p, resume=resume, log=log,
                                unit_runner=lambda c, w, u, b: runner(c, w, u, b, spec, checks))['failed']
    return failed


def _arrivals_components(blocks: dict) -> dict:
    """Split quartiles of the arrivals arm: C++ process, Python ASCII parse, NumPy synthesis, and solver + synthesis."""
    proc_v, parse_v, synth_v, no_parse_v = [], [], [], []
    for r in blocks.values():
        ex = r.get('extra') or {}
        pw, ps, sy = ex.get('process_wall_s'), ex.get('parse_s'), ex.get('synthesis_s')
        if pw is not None:
            proc_v.append(pw)
        if ps is not None:
            parse_v.append(ps)
        if sy is not None:
            synth_v.append(sy)
        if pw is not None and sy is not None:
            no_parse_v.append(pw + sy)
    return {'process_wall_s': export.quartiles(proc_v), 'parse_s': export.quartiles(parse_v),
            'synthesis_s': export.quartiles(synth_v), 'solver_plus_synthesis_s': export.quartiles(no_parse_v)}


def export_results(ctx, spec: dict, *, log=print) -> int:
    p = build_plan(ctx.settings, spec)
    path = ctx.records / f'{TASK}.accuracy.json'
    accuracy_rows = json.loads(path.read_text()) if path.is_file() else []
    records = executor.read_records(ctx, TASK)
    if not records and not accuracy_rows:
        log(f'[{TASK}] no records; run make q6 ID=q6g')
        return 1
    missing = executor.unfinished_units(records, p)
    out, rows = {}, []
    for wid, recs in export.by_workload(records).items():
        measured = export.measured(recs)
        by_method = {next(iter(b.values()))['method']: b for b in measured.values()}
        q = {m: export.quartiles([r['wall_s'] for r in b.values()]) for m, b in by_method.items()}
        components = _arrivals_components(by_method['arrivals']) if 'arrivals' in by_method else {}
        acc = next((r for r in accuracy_rows if r['wid'] == wid), {})
        ratio = (export.median_ratio(by_method['arrivals'], by_method['coherent'])
                 if {'arrivals', 'coherent'} <= set(by_method) else None)
        ratio_no_parse = (export.ratio_summary(components['solver_plus_synthesis_s'], q['coherent'])
                          if components.get('solver_plus_synthesis_s', {}).get('median') is not None
                          and q.get('coherent', {}).get('median') is not None else None)
        ratio_solver = (export.ratio_summary(components['process_wall_s'], q['coherent'])
                        if components.get('process_wall_s', {}).get('median') is not None
                        and q.get('coherent', {}).get('median') is not None else None)
        out[wid] = {'wall_s': q, 'arrivals_components_s': components,
                    'arrivals_over_coherent': ratio,
                    'arrivals_solver_plus_synthesis_over_coherent': ratio_no_parse,
                    'arrivals_solver_over_coherent': ratio_solver, 'accuracy': acc}
        syn = acc.get('synthesis') or {}
        rows.append({'workload': wid, 'arrivals_s': q.get('arrivals', {}).get('median'),
                     'arrivals_process_s': components.get('process_wall_s', {}).get('median'),
                     'arrivals_parse_s': components.get('parse_s', {}).get('median'),
                     'arrivals_synthesis_s': components.get('synthesis_s', {}).get('median'),
                     'arrivals_solver_plus_synthesis_s': components.get('solver_plus_synthesis_s', {}).get('median'),
                     'coherent_s': q.get('coherent', {}).get('median'),
                     'arrivals_over_coherent': (ratio or {}).get('median'),
                     'arrivals_solver_plus_synthesis_over_coherent': (ratio_no_parse or {}).get('median'),
                     'arrivals_solver_over_coherent': (ratio_solver or {}).get('median'),
                     'rel_l2_at_reference': syn.get('rel_l2_at_reference'),
                     'rel_l2_median': syn.get('rel_l2_median'),
                     'rel_l2_max': syn.get('rel_l2_max'), 'delay_sign': syn.get('sign'), 'passed': acc.get('passed')})
    payload = {'task': TASK, 'spec': spec, 'workloads': out, 'unfinished_units': missing,
               'failed_attempts': export.failures(records), 'records': len(records),
               'note': 'arrivals_s includes Python ASCII parse_s; use arrivals_solver_plus_synthesis_s or '
                       'arrivals_process_s to separate compiled A-mode solver time from Python ASCII parsing'}
    results = common.results_root(ctx.settings)
    common.write_json(results / 'data' / f'{TASK}.json', payload)
    export.write_csv(results / 'tables' / f'{TASK}.csv', rows)
    ok = records and not missing and accuracy_rows and all(r.get('passed') for r in accuracy_rows)
    return 0 if ok else 4
