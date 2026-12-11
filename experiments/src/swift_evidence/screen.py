"""s0-screening: scene admission, capability probes and the official time per frequency.

Every (scene, mode, beam) cell is probed with two frequencies (band edges). ``probes`` lists the probe workloads; the
official runs of these workloads are part of the baseline (criterion 1: the official program runs and produces
SHD/ARR), so ``screen`` only reads them and runs the SWIFT_Ray side: the four Grid methods and the two Batch
strategies, each checked against the official reference. A cell is *admitted* for Q1 when the official run and both
Q1 Grid methods pass the upstream gates, for Q3 when the official run and both Batch strategies do. Rejected cells
keep their reason, so the tables can list what was excluded and why. The official time per frequency of the
performance scenes is recorded from the baseline; the scene parameters are then adjusted by hand in the
configuration, nothing is calibrated automatically.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from . import baseline, config, scenes, workloads
from .executor import Context, run_unit, swift_dir
from .workloads import Unit, Workload

TASK = 's0-screening'
PROBE_BATCH_RANGES, PROBE_BATCH_DEPTHS = 6, 4
# (track, batch_points, batch_count, wid_suffix, result_key, reason_prefix)
# `sail` keeps 4x2 and `-session` suffix for 100% existing baseline reuse; `patrol` uses 8x2 (16 pts, leg1=5, leg2=5,
# leg3=6) so both loiter excursions (r_a +/- amp, r_b +/- amp) and transit are genuinely sampled.
PROBE_SESSION_TRACKS = (
    ('sail', 4, 2, 'session', 'batch_methods', 'batch'),
    ('patrol', 8, 2, 'patrol', 'patrol_batch_methods', 'patrol'),
    ('scattered-1d', 4, 2, 'scattered-1d', 'scattered_batch_methods', 'scattered'),
)


def _tail(path: Path, n: int = 240) -> str:
    try:
        return path.read_text(errors='replace')[-n:].strip()
    except OSError:
        return ''


def _ok(rec: dict) -> tuple[bool, str]:
    if rec['status'] != 'PASS':
        return False, rec.get('error') or 'failed'
    check = rec.get('check') or {}
    if check.get('violations'):
        return False, '; '.join(check['violations'])[:300]
    return True, ''


def _cells(settings: dict) -> tuple[list[str], list[str]]:
    spec = settings['tasks'].get(TASK, {})
    return spec.get('modes', list(config.MODES)), spec.get('beams', list(config.BEAMS))


def conditions(settings: dict) -> dict:
    modes, beams = _cells(settings)
    return {'study': settings['study'], 'scenes': settings['scenes'], 'modes': modes, 'beams': beams,
            'tests_dir': str(settings['bellhop']['tests_dir']), 'probe_ranges': PROBE_BATCH_RANGES,
            'probe_depths': PROBE_BATCH_DEPTHS,
            'probe_session_tracks': {t: [bp, bc] for t, bp, bc, _, _, _ in PROBE_SESSION_TRACKS},
            'timeout_s': settings['run']['timeout_s'],
            'rss_limit': settings['run']['max_process_rss_bytes']}


def probes(settings: dict) -> list[dict]:
    """The probe cells: consistency scenes (``kind='consistency'``, a parse failure carries ``error``) and
    performance scenes (``kind='perf'``), each with its Grid and Batch probe workloads."""
    study = settings['study']
    fband = [study['frequency_min_hz'], study['frequency_max_hz']]
    modes, beams = _cells(settings)
    tests = settings['bellhop']['tests_dir']
    out = []
    for sid, spec in settings['scenes'].get('consistency', {}).items():
        try:
            scene = scenes.official_scene(sid, tests, spec['source'], max_ranges=spec.get('max_ranges'),
                                          max_depths=spec.get('max_depths'), max_range_km=spec.get('max_range_km'))
        except scenes.SceneError as error:
            out.append({'kind': 'consistency', 'sid': sid, 'source': spec['source'], 'error': str(error),
                        'workloads': []})
            continue
        n = workloads.n_rays_for(settings, scene.r_max_m(), scene.c0())
        rr, rd = scenes.lattice(scene)
        brr, brd = scenes.thinned(rr, PROBE_BATCH_RANGES), scenes.thinned(rd, PROBE_BATCH_DEPTHS)
        points = [(1000.0 * r, scenes.f32(z)) for r in brr for z in brd]
        for mode in modes:
            for beam in beams:
                key = f'{mode}-{beam}'
                grid_w = Workload(f's0-{sid}-{key}-grid', TASK, 'grid', scene, mode, beam, fband, n, rr, rd,
                                  label=f'{sid} {mode} {beam}', layout='lattice')
                batch_w = Workload(f's0-{sid}-{key}-batch', TASK, 'batch', scene, mode, beam, fband, n, brr, brd,
                                   elements_m=scene.source_depths(), track='lattice', points=points,
                                   batch_points=len(points), batch_count=1, official_batches=1,
                                   label=f'{sid} {mode} {beam} batch', layout='lattice-probe')
                out.append({'kind': 'consistency', 'sid': sid, 'source': spec['source'], 'key': key, 'scene': scene,
                            'n_rays': n, 'grid': grid_w, 'batch': batch_w, 'workloads': [grid_w, batch_w]})
    for sid in settings['scenes'].get('perf', {}):
        scene, spec = workloads.perf_scene(settings, sid)
        session_scene, _ = workloads.perf_scene(settings, sid, session=True)
        session_n = workloads.n_rays_for(settings, 1000.0 * workloads.session_ray_range_km(spec), scene.c0())
        probe_grid = bool(spec.get('screen_grid', True))
        scene_beams = [b for b in beams if b in spec.get('screen_beams', beams)]
        track_points = {
            t: (bp, bc, suffix, workloads.make_track(spec, t, bp, bc),
                workloads.track_class(spec, t), workloads.track_official_comparable(spec, t))
            for t, bp, bc, suffix, _, _ in PROBE_SESSION_TRACKS if t in spec.get('tracks', {})
        }
        for mode in modes:
            rr, rd, n = None, None, session_n
            if probe_grid:
                rr, rd = workloads.perf_receivers(spec, mode)
                n = workloads.n_rays_for(settings, 1000.0 * spec.get('ray_range_km', max(rr)), scene.c0())
            for beam in scene_beams:
                key = f'{mode}-{beam}'
                grid_w = (Workload(f's0-{sid}-{key}-grid', TASK, 'grid', scene, mode, beam, fband, n, rr, rd,
                                   label=f'{sid} {mode} {beam}', layout='perf') if probe_grid else None)
                sessions = {}
                for t, (bp, bc, suffix, pts, pclass, comparable) in track_points.items():
                    sessions[t] = Workload(f's0-{sid}-{key}-{suffix}', TASK, 'batch', session_scene, mode, beam,
                                           fband, session_n, elements_m=list(spec['elements_m']), track=t,
                                           pattern_class=pclass, official_comparable=comparable, points=pts,
                                           batch_points=bp, batch_count=bc, official_batches=bc if comparable else 0,
                                           label=f'{sid} {mode} {beam} {suffix}', layout='session-probe')
                wlist = ([grid_w] if grid_w is not None else []) + list(sessions.values())
                out.append({'kind': 'perf', 'sid': sid, 'key': key, 'n_rays': n, 'grid': grid_w,
                            'batch': sessions['sail'], 'sessions': sessions, 'workloads': wlist})
    return out


def _probe(ctx: Context, w: Workload, methods: list[str], workers: int = 1) -> dict:
    """Official state from the baseline, then each SWIFT method once with its check."""
    shutil.rmtree(ctx.dir(w), ignore_errors=True)
    status = baseline.ref_status(ctx.baseline, w, ctx.bellhop_meta)
    out = {'official': status['ok'], 'official_wall_s': status['wall_s'] if status['ok'] else None,
           'official_reason': '', 'methods': {}}
    if not status['ok']:
        p = status['problem']
        out['official_reason'] = f"{p['state']}: {p['error']} {_tail(p['log'])}".strip()
        return out
    for m in methods:
        u = Unit(f'{w.wid}:{m}:w{workers}', w.task, w.wid, m, workers, warmups=1, repeats=0)
        try:
            r = run_unit(ctx, w, u, 0)
        except Exception as error:                   # reported as a rejected cell, never aborts the screening
            out['methods'][m] = {'ok': False, 'reason': f'{type(error).__name__}: {error}', 'wall_s': None,
                                 'summary': None}
            continue
        ok, why = _ok(r)
        if not ok and r['status'] != 'PASS':
            why += ' ' + _tail(swift_dir(ctx, w, u) / 'run.log')
        out['methods'][m] = {'ok': ok, 'reason': why.strip(), 'wall_s': r.get('wall_s'),
                             'summary': (r.get('check') or {}).get('summary')}
    return out


def screen(ctx: Context, *, log=print) -> dict:
    settings = ctx.settings
    fband = [settings['study']['frequency_min_hz'], settings['study']['frequency_max_hz']]
    result: dict = {'scenes': {}, 'perf': {}, 'machine': ctx.machine, 'frequencies_hz': fband,
                    'official_source': 'baseline', 'conditions': conditions(settings)}
    cells = probes(settings)
    modes, beams = _cells(settings)
    progress = ctx.progress
    if progress:
        progress.add_steps(TASK, sum(1 if 'error' not in c else len(modes) * len(beams) for c in cells))
    for cell in cells:
        sid = cell['sid']
        if cell['kind'] == 'consistency':
            entry = result['scenes'].setdefault(sid, {'source': cell['source'], 'combos': {}})
            if 'error' in cell:
                entry['parse'] = f"rejected: {cell['error']}"
                log(f"[s0] {sid}: {cell['error']}")
                if progress:
                    for _ in range(len(modes) * len(beams)):
                        progress.tick(TASK, f"{sid} (rejected: {cell['error']})", ok=False)
                continue
            scene = cell['scene']
            entry.update(parse='ok', n_rays=cell['n_rays'], sources_m=scene.source_depths(),
                         receivers={'ranges': len(scene.ranges_km()), 'depths': len(scene.depths_m())})
        else:
            entry = result['perf'].setdefault(sid, {'combos': {}})
            entry['n_rays'] = cell['n_rays']
        key = cell['key']
        label = f"{'perf ' if cell['kind'] == 'perf' else ''}{sid} {key.replace('-', ' ')}"
        log(f'[s0] {label}')
        if progress:
            progress.note(TASK, label)
        g = _probe(ctx, cell['grid'], list(workloads.GRID_METHODS)) if cell['grid'] is not None else None
        b = _probe(ctx, cell['batch'], list(workloads.SWIFT_BATCH_METHODS))
        reasons = {**({'official': g['official_reason']} if g is not None and not g['official'] else {}),
                   **({f'grid:{m}': v['reason'] for m, v in g['methods'].items() if not v['ok']} if g is not None else {}),
                   **{f'batch:{m}': v['reason'] for m, v in b['methods'].items() if not v['ok']},
                   **({'batch-official': b['official_reason']} if not b['official'] else {})}
        off_per_freq = ((g['official_wall_s'] / len(fband)) if (g is not None and g.get('official_wall_s'))
                        else ((b['official_wall_s'] / (len(fband) * cell['batch'].official_batches))
                              if (g is None and b.get('official_wall_s') and cell['batch'].official_batches) else None))
        combo = {'official_s_per_frequency': off_per_freq,
                 'grid_methods': ({m: v['ok'] for m, v in g['methods'].items()} if g is not None else {}),
                 'batch_methods': {m: v['ok'] for m, v in b['methods'].items()}, 'reasons': reasons}
        if cell['kind'] == 'consistency':
            grid_ok = (g is not None and g['official']
                       and all(g['methods'].get(m, {}).get('ok') for m in ('nonreuse', 'reuse-serial', 'reuse-frequency')))
            grid_range = bool(grid_ok and g['methods'].get('reuse-range', {}).get('ok'))
            batch_ok = b['official'] and all(b['methods'].get(m, {}).get('ok') for m in workloads.SWIFT_BATCH_METHODS)
            combo = {'grid': bool(grid_ok), 'grid_range': grid_range, 'batch': bool(batch_ok), **combo}
            ok = bool(grid_ok or batch_ok)
        else:
            extra_ok = True
            for track, _, _, _, result_key, prefix in PROBE_SESSION_TRACKS:
                if track == 'sail' or track not in cell.get('sessions', {}):
                    continue
                res = _probe(ctx, cell['sessions'][track], list(workloads.SWIFT_BATCH_METHODS))
                combo[result_key] = {m: v['ok'] for m, v in res['methods'].items()}
                if not res['official']:
                    reasons[f'{prefix}-official'] = res['official_reason']
                for m, v in res['methods'].items():
                    if not v['ok']:
                        reasons[f'{prefix}:{m}'] = v['reason']
                extra_ok = extra_ok and res['official'] and all(combo[result_key].get(m) for m in workloads.SWIFT_BATCH_METHODS)
            grid_pass = True if g is None else (g['official'] and all(combo['grid_methods'].get(m) for m in workloads.GRID_METHODS))
            ok = (grid_pass and b['official'] and extra_ok
                  and all(combo['batch_methods'].get(m) for m in workloads.SWIFT_BATCH_METHODS))
            combo['passed'] = bool(ok)
        entry['combos'][key] = combo
        if progress:
            progress.tick(TASK, label, ok=ok)
    out = ctx.work / TASK / 'screen.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=1) + '\n')
    tmp.replace(out)
    return result
