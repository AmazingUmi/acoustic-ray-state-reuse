"""q6a-field-rays: coherent TL fields and ray traces for the field figures, checked against BELLHOP.

Per scene (Grid source, Q2 ray count, the dense receivers of ``receivers.<scene>``):
  1. official BELLHOP C references per frequency (``refs/``);
  2. SWIFT Grid ``nonreuse`` (W = 1) and ``reuse-frequency`` (W = ``reuse_workers``), origin + HDF5 output;
  3. the reuse SHD against the official files (upstream Grid C gate), the two SWIFT HDF5 products bitwise, and
     |dTL| statistics over the cells where both TL values are at most ``tl_floor_db``;
  4. ray traces (mode R, thinned fan ``ray_fan``) by BELLHOP and SWIFT, compared point by point.
Fields and rays are staged under ``records/fields/`` during ``run`` and published to ``results/q6/fields/q6a/*.npz``
by ``export_results``. Nothing is timed.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

from .. import baseline, compare, workloads
from ..workloads import Workload
from . import common

TASK = 'q6a-field-rays'


def validate(settings: dict, spec: dict) -> None:
    perf = settings['scenes']['perf']
    for sid in spec.get('scenes', []):
        if sid not in perf:
            raise ValueError(f'{TASK}: unknown performance scene {sid}')
        rcv = spec.get('receivers', {}).get(sid)
        if not rcv:
            raise ValueError(f'{TASK}: missing receivers.{sid}')
        for key in ('ranges', 'depths', 'ray_fan'):
            common.positive_int(rcv, key, TASK)
        if not (0 < rcv['range_km'][0] < rcv['range_km'][1] and 0 <= rcv['depth_m'][0] < rcv['depth_m'][1]
                <= perf[sid]['water_depth_m']):
            raise ValueError(f'{TASK}: receivers.{sid} needs increasing positive ranges and depths inside the water')
        line_z = rcv.get('line_depth_m')
        if (isinstance(line_z, bool) or not isinstance(line_z, (int, float)) or not math.isfinite(line_z)
                or not (rcv['depth_m'][0] <= line_z <= rcv['depth_m'][1])):
            raise ValueError(f'{TASK}: receivers.{sid}.line_depth_m must lie within depth_m')
    freqs = spec.get('frequencies_hz', [])
    if len(freqs) < 2 or any(type(f) is not int or f <= 0 for f in freqs) or freqs != sorted(set(freqs)):
        raise ValueError(f'{TASK}: frequencies_hz must be at least 2 increasing positive integers')
    if spec.get('beam') not in ('hat', 'gaussian'):
        raise ValueError(f'{TASK}: beam must be hat or gaussian')
    common.positive_int(spec, 'reuse_workers', TASK)
    common.positive_int(spec, 'ray_frequency_hz', TASK)
    common.positive_number(spec, 'tl_floor_db', TASK)


def field_workload(settings: dict, spec: dict, sid: str) -> Workload:
    scene, sspec = workloads.perf_scene(settings, sid)
    rcv = spec['receivers'][sid]
    rr = workloads.linspace(rcv['range_km'][0], rcv['range_km'][1], rcv['ranges'])
    rd = workloads.linspace(rcv['depth_m'][0], rcv['depth_m'][1], rcv['depths'])
    n = workloads.n_rays_for(settings, 1000.0 * sspec.get('ray_range_km', max(rr)), scene.c0())
    return Workload(f'{sid}-C-{spec["beam"]}', TASK, 'grid', scene, 'C', spec['beam'], list(spec['frequencies_hz']),
                    n, rr, rd, label=f'{sid} field C {spec["beam"]}', layout='q6a-field')


def ray_workload(settings: dict, spec: dict, sid: str) -> Workload:
    scene, sspec = workloads.perf_scene(settings, sid)
    rr, rd = workloads.perf_receivers(sspec, 'C')
    return Workload(f'{sid}-R-{spec["beam"]}', TASK, 'grid', scene, 'R', spec['beam'], [spec['ray_frequency_hz']],
                    spec['receivers'][sid]['ray_fan'], rr, rd, label=f'{sid} rays', layout='q6a-ray')


def plan(settings: dict, spec: dict) -> dict:
    fields = [field_workload(settings, spec, sid) for sid in spec['scenes']]
    return {'workloads': len(fields) * 2,
            'official_reference_runs': sum(len(w.frequencies) for w in fields),
            'swift_runs': 3 * len(fields), 'bellhop_ray_runs': len(fields),
            'cells': {w.wid: len(w.ranges_km) * len(w.depths_m) for w in fields},
            'n_rays': {w.wid: w.n_rays for w in fields}}


# ------------------------------------------------------------------ pure helpers ----


def tl_db(p):
    """TL = -20 log10 |p| (inf where p = 0)."""
    import numpy as np
    mag = np.abs(np.asarray(p))
    with np.errstate(divide='ignore'):
        return -20.0 * np.log10(mag)


def tl_difference(p_swift, p_official, floor_db: float) -> dict:
    """|dTL| statistics over the cells where both TL values are finite and at most ``floor_db``."""
    import numpy as np
    a, b = tl_db(p_swift), tl_db(p_official)
    mask = np.isfinite(a) & np.isfinite(b) & (a <= floor_db) & (b <= floor_db)
    d = np.abs(a[mask] - b[mask])
    if not d.size:
        return {'cells': int(mask.size), 'counted': 0, 'max_db': None, 'p90_db': None, 'median_db': None}
    return {'cells': int(mask.size), 'counted': int(d.size), 'max_db': float(d.max()),
            'p90_db': float(np.percentile(d, 90)), 'median_db': float(np.median(d))}


def compare_rays(official: list, swift: list) -> dict:
    """Ray-by-ray comparison of two parsed ray files (``bellhop_parity.parse_ray`` lists)."""
    if len(official) != len(swift):
        return {'ok': False, 'why': f'ray count {len(official)} vs {len(swift)}', 'bitwise': False}
    bad, max_diff, bounce, length_mismatch = 0, 0.0, 0, 0
    for x, y in zip(official, swift):
        bounce += int(x[1:3] != y[1:3])
        if not (x[0] == y[0] and x[1:3] == y[1:3] and x[3] == y[3]):
            bad += 1
            if len(x[3]) == len(y[3]):
                for p, q in zip(x[3], y[3]):
                    max_diff = max(max_diff, abs(p[0] - q[0]), abs(p[1] - q[1]))
            else:
                length_mismatch += 1
    return {'ok': True, 'rays': len(official), 'rays_not_bitwise': bad, 'bounce_mismatch': bounce,
            'point_count_mismatch': length_mismatch,
            'max_point_diff_m': None if length_mismatch else max_diff, 'bitwise': bad == 0}


def ray_arrays(rays: list) -> dict:
    """Parsed rays as flat arrays: launch angle, surface and bottom bounce counts, point offsets, r and z."""
    import numpy as np
    offsets = [0]
    for ray in rays:
        offsets.append(offsets[-1] + len(ray[3]))
    pts = [p for ray in rays for p in ray[3]]
    return {'alpha_deg': np.array([r[0] for r in rays], float), 'top_bounces': np.array([r[1] for r in rays], int),
            'bottom_bounces': np.array([r[2] for r in rays], int), 'offsets': np.array(offsets, np.int64),
            'range_m': np.array([p[0] for p in pts], float), 'depth_m': np.array([p[1] for p in pts], float)}


def nearest_index(values, x) -> int:
    return min(range(len(values)), key=lambda i: abs(float(values[i]) - x))


def _stage_dir(ctx) -> Path:
    return ctx.records / 'fields'


# ------------------------------------------------------------------------ running ----


def run(ctx, spec: dict, *, resume: bool = False, log=print) -> int:
    import numpy as np
    validate(ctx.settings, spec)
    settings = ctx.settings
    if resume:
        log(f'[{TASK}] note: {TASK} reuses cached official references and reruns its untimed SWIFT fields/rays')
    stage_dir = _stage_dir(ctx)
    shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True)
    shutil.rmtree(ctx.work, ignore_errors=True)
    fields = [field_workload(settings, spec, sid) for sid in spec['scenes']]
    state = common.official_refs(ctx, fields, label=f'{TASK}-references', log=log)
    rows, failed = [], 0
    for w in fields:
        log(f'[{TASK}] {w.label}: {len(w.ranges_km)} x {len(w.depths_m)} receivers, N = {w.n_rays}')
        env = baseline.expected_env(w, w.frequencies[0], None)
        runs = {}
        for method, workers in (('nonreuse', 1), ('reuse-frequency', spec['reuse_workers'])):
            d = ctx.dir(w, method)
            runs[method] = (d, common.run_grid(ctx, d, env, w.scene.side, w.frequencies, method, workers,
                                               'origin,hdf5'))
        row = {'kind': 'field', 'wid': w.wid, 'scene': w.scene.scene_id, 'beam': w.beam, 'n_rays': w.n_rays,
               'frequencies_hz': w.frequencies, 'ranges': len(w.ranges_km), 'depths': len(w.depths_m),
               'runs': {m: {k: r.get(k) for k in ('status', 'error', 'wall_s', 'peak_rss_bytes')}
                        for m, (_, r) in runs.items()}}
        status = baseline.ref_status(ctx.baseline, w, ctx.bellhop_meta)
        if any(r['status'] != 'PASS' for _, r in runs.values()) or not status['ok']:
            row.update(passed=False, why='a run or an official reference failed', reference=status['problem'])
            rows.append(row)
            failed += 1
            continue
        d1, dw = runs['nonreuse'][0], runs['reuse-frequency'][0]
        try:
            diff = ctx.parity.arrays_equal(ctx.parity._hdf5_arrays(d1 / 'out.h5'), ctx.parity._hdf5_arrays(dw / 'out.h5'))
            official = baseline.ref_files(ctx.baseline, w)
            c = compare.compare_grid_tl(ctx.parity, official, dw / 'out.shd', w.frequencies)
            violations = compare.gate('grid', 'C', c, ctx.gates)
            freq, sz, rz, rr, p = ctx.parity.read_shd_frequencies(dw / 'out.shd')
            freq_rows = c.get('frequencies') or []
            per_freq = []
            line_index = nearest_index(rz, spec['receivers'][w.scene.scene_id]['line_depth_m'])
            for k, f in enumerate(w.frequencies):
                _, sz0, rz0, rr0, p0 = ctx.parity.read_shd(official[k])
                stats = tl_difference(p[k, 0], p0[0], spec['tl_floor_db'])
                f_rel_l2 = (freq_rows[k].get('rel_l2') if k < len(freq_rows)
                            else c.get('rel_l2_max'))
                per_freq.append({'frequency_hz': f, 'rel_l2': f_rel_l2, **stats})
                np.savez_compressed(stage_dir / f'{w.scene.scene_id}-{f}Hz.npz', p_swift=p[k, 0], p_bellhop=p0[0],
                                    range_m=rr, depth_m=rz, source_depth_m=sz, frequency_hz=np.float64(f),
                                    line_index=np.int64(line_index), n_rays=np.int64(w.n_rays))
            row.update(pair_identical=not diff, pair_differences=diff[:5],
                       official={'summary': {k: v for k, v in c.items() if k != 'frequencies'},
                                 'violations': violations, 'passed': not violations},
                       tl_difference=per_freq, tl_floor_db=spec['tl_floor_db'],
                       line_depth_m=float(rz[line_index]), passed=not diff and not violations)
        except Exception as error:
            row.update(passed=False, why=f'check could not run: {type(error).__name__}: {error}')
        failed += not row['passed']
        rows.append(row)
        common.drop_products(ctx.dir(w))
    for sid in spec['scenes']:
        w = ray_workload(settings, spec, sid)
        log(f'[{TASK}] {w.label}: {w.n_rays} rays at {w.frequencies[0]} Hz')
        env = baseline.expected_env(w, w.frequencies[0], None)
        db, ds = ctx.dir(w, 'bellhop'), ctx.dir(w, 'swift')
        ob = common.run_bellhop(ctx, db, env, w.scene.side, '.ray')
        os_ = common.run_grid(ctx, ds, env, w.scene.side, w.frequencies, 'nonreuse', 1, 'origin')
        row = {'kind': 'rays', 'wid': w.wid, 'scene': sid, 'n_rays': w.n_rays, 'frequency_hz': w.frequencies[0],
               'runs': {'bellhop': {k: ob.get(k) for k in ('status', 'error', 'wall_s')},
                        'swift': {k: os_.get(k) for k in ('status', 'error', 'wall_s')}}}
        if ob['status'] != 'PASS' or os_['status'] != 'PASS':
            row.update(passed=False, why='a ray run failed')
        else:
            try:
                _, rays_b = ctx.parity.parse_ray(db / 'case.ray')
                _, rays_s = ctx.parity.parse_ray(ds / 'out.ray')
                cmp = compare_rays(rays_b, rays_s)
                arrays = {f'bellhop_{k}': v for k, v in ray_arrays(rays_b).items()}
                arrays.update({f'swift_{k}': v for k, v in ray_arrays(rays_s).items()})
                np.savez_compressed(stage_dir / f'{sid}-rays.npz', frequency_hz=np.float64(w.frequencies[0]), **arrays)
                row.update(comparison=cmp, passed=cmp['ok'] and cmp['bitwise'],
                           top_bounce_histogram=_histogram([r[1] for r in rays_s]),
                           bottom_bounce_histogram=_histogram([r[2] for r in rays_s]))
            except Exception as error:
                row.update(passed=False, why=f'ray comparison could not run: {type(error).__name__}: {error}')
        failed += not row['passed']
        rows.append(row)
        common.drop_products(ctx.dir(w))
    common.write_json(ctx.records / f'{TASK}.json', {'references': state, 'rows': rows})
    return failed


def _histogram(values: list[int]) -> dict:
    out: dict[str, int] = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items(), key=lambda kv: int(kv[0])))


def _publish_fields(stage_dir: Path, out_dir: Path) -> None:
    if not stage_dir.is_dir():
        return
    tmp = out_dir.with_name(f'.{out_dir.name}.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(stage_dir, tmp)
    shutil.rmtree(out_dir, ignore_errors=True)
    tmp.replace(out_dir)


def export_results(ctx, spec: dict, *, log=print) -> int:
    path = ctx.records / f'{TASK}.json'
    if not path.is_file():
        log(f'[{TASK}] no records; run make q6 ID=q6a')
        return 1
    data = json.loads(path.read_text())
    rows = data['rows']
    out_dir = common.fields_dir(ctx.settings, TASK)
    _publish_fields(_stage_dir(ctx), out_dir)
    table = []
    for r in rows:
        if r['kind'] == 'field':
            summary = (r.get('official') or {}).get('summary') or {}
            rel_l2_max = summary.get('rel_l2_max', summary.get('rel_l2'))
            for t in r.get('tl_difference', []):
                table.append({'scene': r['scene'], 'kind': 'field', 'frequency_hz': t['frequency_hz'],
                              'n_rays': r['n_rays'], 'cells': t['cells'], 'counted': t['counted'],
                              'max_abs_dtl_db': t['max_db'], 'p90_abs_dtl_db': t['p90_db'],
                              'median_abs_dtl_db': t['median_db'], 'pair_identical': r.get('pair_identical'),
                              'official_passed': (r.get('official') or {}).get('passed'),
                              'rel_l2': t.get('rel_l2', rel_l2_max), 'rel_l2_max': rel_l2_max})
        else:
            cmp = r.get('comparison') or {}
            table.append({'scene': r['scene'], 'kind': 'rays', 'frequency_hz': r['frequency_hz'], 'n_rays': r['n_rays'],
                          'rays_not_bitwise': cmp.get('rays_not_bitwise'), 'bounce_mismatch': cmp.get('bounce_mismatch'),
                          'point_count_mismatch': cmp.get('point_count_mismatch'),
                          'max_point_diff_m': cmp.get('max_point_diff_m'), 'bitwise': cmp.get('bitwise')})
    payload = {'task': TASK, 'spec': spec, 'references': data['references'], 'rows': rows,
               'passed': all(r.get('passed') for r in rows) and bool(rows),
               'fields_dir': str(out_dir)}
    results = common.results_root(ctx.settings)
    common.write_json(results / 'data' / f'{TASK}.json', payload)
    from ..export import write_csv
    write_csv(results / 'tables' / f'{TASK}.csv', table)
    return 0 if payload['passed'] else 4
