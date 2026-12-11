"""Expansion of the five tasks into workloads and measurable units.

A *workload* fixes the physics: scene, mode, beam, frequency set, ray count, receivers or target track.
A *unit* is one way to compute a workload (a method with a thread count and its parameters) that the
executor times in randomized blocks. A ``ref`` unit stands for the workload's reference: the official runs, read from
the baseline (``baseline.py``), or in Q4 the default Batch session. The timed official units of Q2 and Q5 belong to
the baseline layer (``baseline.timing_plan``); the plans here hold only SWIFT_Ray units.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from . import config, scenes

GRID_METHODS = ('nonreuse', 'reuse-serial', 'reuse-frequency', 'reuse-range')
SWIFT_BATCH_METHODS = ('prefix', 'sparse')
ADMIT_ALL = None                 # screen argument of expand(): every candidate cell (the baseline catalog)


@dataclass
class Workload:
    wid: str
    task: str
    kind: str                       # 'grid' | 'batch'
    scene: scenes.Scene
    mode: str
    beam: str
    frequencies: list[int]
    n_rays: int
    ranges_km: list[float] | None = None      # grid / official lattice (None keeps the scene's own)
    depths_m: list[float] | None = None
    elements_m: list[float] = field(default_factory=list)      # batch array depths
    track: str = ''                           # 'lattice' | 'sail' | 'dive' | 'patrol' | 'scattered-1d' | 'scattered-2d'
    pattern_class: str = ''                   # 'continuous' | 'scattered' | '' (grid/lattice)
    official_comparable: bool = True          # False for arbitrary 2D multi-batch targets with no 1:1 official lattice
    points: list[tuple[float, float]] = field(default_factory=list)   # batch targets (range_m, depth_m)
    batch_points: int = 0
    batch_count: int = 0
    official_batches: int = 0                  # batches the official reference runs and the numerical check cover
    official_timed_indices: list[int] = field(default_factory=list)
    label: str = ''
    layout: str = ''                           # receiver-layout family of the official runs (baseline directory)
    dt_s: float = 1.0
    speed_m_s: float | None = None
    mean_range_m: float | None = None
    range_span_m: float | None = None
    bounce_count: int | None = None
    pool: str = ''                            # Q1: 'consistency' | 'perf-bitwise'
    grid_range: bool = True                   # Q1: whether reuse-range is included in the 4-route bitwise check
    medium: str = ''                          # Q5c: 'CVW' | 'CVWT'
    base_scene: str = ''                      # Q5c: base lossless scene id ('shallow-waveguide', 'deep-munk')

    def targets_of(self, k: int) -> list[tuple[float, float]]:
        return self.points[k * self.batch_points:(k + 1) * self.batch_points]


@dataclass
class Unit:
    uid: str
    task: str
    wid: str
    method: str                     # official | ref | nonreuse | reuse-* | prefix | sparse
    workers: int = 1
    params: dict = field(default_factory=dict)
    timed: bool = True
    group: str = 'main'             # reporting group inside the task (e.g. serial / parallel / levels)
    warmups: int = 1
    repeats: int = 3


def linspace(first: float, last: float, count: int) -> list[float]:
    if count == 1:
        return [first]
    return [first + (last - first) * i / (count - 1) for i in range(count)]


# ------------------------------------------------------------ scene registry ----


def consistency_scenes(settings: dict, screen: dict) -> list[scenes.Scene]:
    """Official scenes that parse; admission per mode/beam comes from the screening record."""
    out = []
    tests = settings['bellhop']['tests_dir']
    for sid, spec in settings['scenes'].get('consistency', {}).items():
        try:
            out.append(scenes.official_scene(sid, tests, spec['source'], max_ranges=spec.get('max_ranges'),
                                             max_depths=spec.get('max_depths'),
                                             max_range_km=spec.get('max_range_km')))
        except scenes.SceneError:
            continue                                  # reported by s0-screening
    return out


SESSION_KEYS = ('session_box_range_km', 'session_ray_range_km')
PERF_META_KEYS = ('receivers', 'tracks', 'ray_range_km', 'screen_grid', 'screen_beams', *SESSION_KEYS)


def perf_scene(settings: dict, sid: str, *, session: bool = False) -> tuple[scenes.Scene, dict]:
    """A generated performance scene. ``session=True`` is the scene of the Batch sessions (Q4, Q5, Q5b, Q5c): its range
    box can be larger than the Grid scene's (``session_box_range_km``) so that the target tracks fit; everything else is
    shared."""
    spec = dict(settings['scenes']['perf'][sid])
    params = {k: v for k, v in spec.items() if k not in PERF_META_KEYS}
    if session and 'session_box_range_km' in spec:
        params['box_range_km'] = spec['session_box_range_km']
    return scenes.generated_scene(sid, params), spec


def session_ray_range_km(spec: dict) -> float:
    """Range that sets the ray count of the Batch sessions."""
    return spec.get('session_ray_range_km', spec.get('ray_range_km', spec['box_range_km']))


def perf_receivers(spec: dict, mode: str) -> tuple[list[float], list[float]]:
    r = spec['receivers'][mode]
    return (linspace(r['range_km'][0], r['range_km'][1], r['ranges']),
            linspace(r['depth_m'][0], r['depth_m'][1], r['depths']))


def n_rays_for(settings: dict, r_max_m: float, c0: float) -> int:
    return config.ray_count(r_max_m, c0, settings['study']['frequency_max_hz'], cap=settings['study']['ray_count_cap'])


# --------------------------------------------------------------- track makers ----


def track_class(spec: dict, track: str) -> str:
    tclass = spec['tracks'][track].get('class', 'scattered' if track.startswith('scattered') else 'continuous')
    if tclass not in config.TRACK_CLASSES:
        raise scenes.SceneError(f'track {track}: class must be one of {config.TRACK_CLASSES}')
    return tclass


def track_official_comparable(spec: dict, track: str) -> bool:
    return bool(spec['tracks'][track].get('official_comparable', track != 'scattered-2d'))


def make_track(spec: dict, track: str, batch_points: int, batch_count: int) -> list[tuple[float, float]]:
    """The target points of a session.

    ``sail`` and ``dive`` support an optional fixed ``step_m`` so that shorter Q4 sessions are the exact prefix of
    longer Q5 sessions. ``patrol`` runs a 3-leg loiter-transit-loiter trajectory across the full session length.
    ``scattered-1d`` samples per-batch unique integer ranges without replacement and ``scattered-2d`` draws uniform
    2D targets across range and depth (both seeded deterministically so Q4 is the exact prefix of Q5).
    """
    total = batch_points * batch_count
    t = spec['tracks'][track]
    if track == 'sail':
        step = t.get('step_m') or max(1, (t['end_range_m'] - t['start_range_m']) // total)
        if int(step) != step or step < 1:
            raise scenes.SceneError('sail step must be a positive integer number of metres')
        last = t['start_range_m'] + (total - 1) * int(step)
        if last > t['end_range_m']:
            raise scenes.SceneError(f"sail track of {total} points with step {step} m ends at {last} m, beyond "
                                    f"its window end {t['end_range_m']} m")
        return scenes.sail_points(t['start_range_m'], int(step), total, t['depth_m'])
    if track == 'dive':
        step = t.get('step_m') or max(1 / 64, math.floor((t['end_depth_m'] - t['start_depth_m']) / total * 64) / 64)
        last = t['start_depth_m'] + (total - 1) * step
        if last > t['end_depth_m']:
            raise scenes.SceneError(f"dive track of {total} points with step {step} m ends at {last} m, beyond "
                                    f"its window end {t['end_depth_m']} m")
        return scenes.dive_points(t['range_m'], t['start_depth_m'], step, total)
    if track == 'patrol':
        return scenes.patrol_points(float(t['r_a_m']), float(t['r_b_m']), float(t['amplitude_m']), total,
                                    float(t['depth_m']), cycles=int(t.get('cycles', 2)))
    if track == 'scattered-1d':
        return scenes.scattered_1d_points(int(t['start_range_m']), int(t['end_range_m']), batch_points, batch_count,
                                          float(t['depth_m']), seed=int(t.get('seed', 20260929)))
    if track == 'scattered-2d':
        return scenes.scattered_2d_points(int(t['start_range_m']), int(t['end_range_m']), float(t['start_depth_m']),
                                          float(t['end_depth_m']), total, seed=int(t.get('seed', 20260929)))
    raise scenes.SceneError(f'unknown track {track}')


# --------------------------------------------------------------- Q1 / Q3 ----


def _admitted(screen: dict | None, sid: str, mode: str, beam: str, family: str) -> bool:
    if screen is ADMIT_ALL:
        return True
    entry = screen.get('scenes', {}).get(sid, {}).get('combos', {}).get(f'{mode}-{beam}', {})
    return bool(entry.get(family))


def _admitted_range(screen: dict | None, sid: str, mode: str, beam: str) -> bool:
    if screen is ADMIT_ALL:
        return True
    entry = screen.get('scenes', {}).get(sid, {}).get('combos', {}).get(f'{mode}-{beam}', {})
    if 'grid_range' in entry:
        return bool(entry['grid_range'])
    gm = entry.get('grid_methods', {})
    if 'reuse-range' in gm:
        return bool(gm['reuse-range'])
    return True


def q1_workloads(settings: dict, task: dict, screen: dict) -> list[Workload]:
    freqs = config.study_frequencies(settings, task['frequency_count'])
    out = []
    for scene in consistency_scenes(settings, screen)[:task.get('scenes_limit') or None]:
        n = n_rays_for(settings, scene.r_max_m(), scene.c0())
        rr, rd = scenes.lattice(scene)
        for mode in task['modes']:
            for beam in task['beams']:
                if not _admitted(screen, scene.scene_id, mode, beam, 'grid'):
                    continue
                out.append(Workload(f'{scene.scene_id}-{mode}-{beam}', 'q1-grid-consistency', 'grid', scene,
                                    mode, beam, freqs, n, rr, rd, label=f'{scene.scene_id} {mode} {beam}',
                                    layout='lattice', pool='consistency',
                                    grid_range=_admitted_range(screen, scene.scene_id, mode, beam)))
    if screen is ADMIT_ALL or (isinstance(screen, dict) and screen.get('scenes')):
        for sid in task.get('perf_scenes', []):
            scene, spec = perf_scene(settings, sid)
            for mode in task['modes']:
                rr, rd = perf_receivers(spec, mode)
                r_rule = 1000.0 * spec.get('ray_range_km', max(rr))
                n = n_rays_for(settings, r_rule, scene.c0())
                for beam in task['beams']:
                    out.append(Workload(f'perf-{sid}-{mode}-{beam}', 'q1-grid-consistency', 'grid', scene,
                                        mode, beam, freqs, n, rr, rd, label=f'perf {sid} {mode} {beam}',
                                        layout='perf', pool='perf-bitwise', grid_range=True))
    return out


def q1_units(w: Workload, task: dict) -> list[Unit]:
    pw = task.get('parallel_workers', 8)
    base = dict(warmups=task['warmups'], repeats=task['repeats'])
    units = [
        Unit(f'{w.wid}:ref', w.task, w.wid, 'ref', 1, timed=False, warmups=0, repeats=1),
        Unit(f'{w.wid}:nonreuse:w1', w.task, w.wid, 'nonreuse', 1, **base),
        Unit(f'{w.wid}:reuse-serial:w1', w.task, w.wid, 'reuse-serial', 1, **base),
        Unit(f'{w.wid}:reuse-frequency:w{pw}', w.task, w.wid, 'reuse-frequency', pw, **base),
    ]
    if w.grid_range:
        units.append(Unit(f'{w.wid}:reuse-range:w{pw}', w.task, w.wid, 'reuse-range', pw, **base))
    return units


def q3_workloads(settings: dict, task: dict, screen: dict) -> list[Workload]:
    freqs = config.study_frequencies(settings, task['frequency_count'])
    out = []
    for scene in consistency_scenes(settings, screen)[:task.get('scenes_limit') or None]:
        n = n_rays_for(settings, scene.r_max_m(), scene.c0())
        rr, rd = scenes.lattice(scene)
        rr = scenes.thinned(rr, task['max_ranges'])
        rd = scenes.thinned(rd, task['max_depths'])
        # Range-major, time = index. The range is the same product the programs form from the kilometre
        # value (1000.0 * r) and the depth the binary32 value BELLHOP reads, so both see identical targets.
        points = [(1000.0 * r, scenes.f32(z)) for r in rr for z in rd]
        for mode in task['modes']:
            for beam in task['beams']:
                if not _admitted(screen, scene.scene_id, mode, beam, 'batch'):
                    continue
                out.append(Workload(f'{scene.scene_id}-{mode}-{beam}', 'q3-batch-consistency', 'batch', scene,
                                    mode, beam, freqs, n, rr, rd, elements_m=scene.source_depths(),
                                    track='lattice', points=points, batch_points=len(points), batch_count=1,
                                    official_batches=1, label=f'{scene.scene_id} {mode} {beam}',
                                    layout='lattice-thinned'))
    return out


def q3_units(w: Workload, task: dict) -> list[Unit]:
    ref = Unit(f'{w.wid}:ref', w.task, w.wid, 'ref', 1, timed=False, warmups=0, repeats=1)
    return [ref] + [Unit(f'{w.wid}:{m}:w1', w.task, w.wid, m, 1, warmups=task['warmups'], repeats=task['repeats'])
                    for m in SWIFT_BATCH_METHODS]


# --------------------------------------------------------------------- Q2 ----


def q2_workloads(settings: dict, task: dict) -> list[Workload]:
    out = []
    for group, count in (('serial', task['serial_frequency_count']), ('parallel', task['parallel_frequency_count'])):
        freqs = config.study_frequencies(settings, count)
        for sid in task['scenes']:
            scene, spec = perf_scene(settings, sid)
            for mode in task['modes']:
                rr, rd = perf_receivers(spec, mode)
                r_rule = 1000.0 * spec.get('ray_range_km', max(rr))
                n = n_rays_for(settings, r_rule, scene.c0())
                for beam in task['beams']:
                    wid = f'{group}-{sid}-{mode}-{beam}'
                    out.append(Workload(wid, 'q2-grid-performance', 'grid', scene, mode, beam, freqs, n, rr, rd,
                                        label=f'{group} {sid} {mode} {beam}', layout='perf'))
    return out


def q2_units(w: Workload, task: dict) -> list[Unit]:
    serial = w.wid.startswith('serial-')
    units = [Unit(f'{w.wid}:ref', w.task, w.wid, 'ref', 1, timed=False, warmups=0, repeats=1)]
    if serial:
        reps = task['serial_repeats']
        for method in ('nonreuse', 'reuse-serial'):
            units.append(Unit(f'{w.wid}:{method}:w1', w.task, w.wid, method, 1, group='serial',
                              warmups=task['warmups'], repeats=reps))
        return units
    reps = task['parallel_repeats']
    for workers in task['workers']:
        for method in ('reuse-frequency', 'reuse-range'):
            units.append(Unit(f'{w.wid}:{method}:w{workers}', w.task, w.wid, method, workers, group='parallel',
                              warmups=task['warmups'], repeats=reps))
    control = task.get('trace_control_workers')
    if control:
        for method in ('reuse-frequency', 'reuse-range'):
            units.append(Unit(f'{w.wid}:{method}:w{control}:trace1', w.task, w.wid, method, control,
                              params={'trace_workers': 1}, group='trace-control',
                              warmups=task['warmups'], repeats=reps))
    return units


# ---------------------------------------------------------------- Q4 / Q5 ----


def session_workloads(settings: dict, task: dict, task_name: str) -> list[Workload]:
    freqs = config.study_frequencies(settings, task['frequency_count'])
    indices = task.get('official_timed_indices', [])
    by_track = task.get('official_timed_indices_by_track', {})
    if task_name == 'q5-batch-performance':
        def _valid_indices(seq):
            return (isinstance(seq, list) and bool(seq) and all(type(i) is int for i in seq)
                    and seq == sorted(set(seq)) and seq[0] == 0 and seq[-1] == task['batches'] - 1)
        if (task['batches'] < 2 or not 1 <= task['official_batches'] <= task['batches']
                or not _valid_indices(indices)
                or any(not _valid_indices(v) for v in by_track.values())):
            raise ValueError('Q5 timed indices must increase from zero to the last batch, with valid reference coverage')
    out = []
    for sid in task['scenes']:
        scene, spec = perf_scene(settings, sid, session=True)
        n = n_rays_for(settings, 1000.0 * session_ray_range_km(spec), scene.c0())
        for track in task['tracks']:
            points = make_track(spec, track, task['batch_points'], task['batches'])
            pclass = track_class(spec, track)
            comparable = track_official_comparable(spec, track)
            track_indices = list(by_track.get(track, indices)) if comparable else []
            for mode in task['modes']:
                for beam in task['beams']:
                    out.append(Workload(f'{sid}-{track}-{mode}-{beam}', task_name, 'batch', scene, mode, beam, freqs,
                                        n, elements_m=list(spec['elements_m']), track=track, pattern_class=pclass,
                                        official_comparable=comparable, points=points,
                                        batch_points=task['batch_points'], batch_count=task['batches'],
                                        official_batches=task.get('official_batches', 0) if comparable else 0,
                                        official_timed_indices=track_indices,
                                        label=f'{sid} {track} {mode} {beam}', layout='session'))
    return out


def q4_units(w: Workload, task: dict) -> list[Unit]:
    default = {'projection': 'prefix', 'prefix_cache_bytes': task['default_prefix_mib'] << 20}
    units = [Unit(f'{w.wid}:ref', w.task, w.wid, 'ref', task['workers'], params=default, timed=False,
                  warmups=0, repeats=1)]
    base = dict(warmups=task['warmups'], repeats=task['repeats'])
    check_workers = task.get('check_workers', [])
    check_tracks = task.get('check_tracks', task['tracks'])
    check_beams = task.get('check_beams', task['beams'])
    if check_workers and set(check_tracks) - set(task['tracks']):
        raise ValueError(f'q4 check_tracks must be a subset of tracks: {sorted(set(check_tracks) - set(task["tracks"]))}')
    if check_workers and set(check_beams) - set(task['beams']):
        raise ValueError(f'q4 check_beams must be a subset of beams: {sorted(set(check_beams) - set(task["beams"]))}')
    worker_list = [task['workers']] + ([wk for wk in check_workers if w.track in check_tracks and w.beam in check_beams])
    for workers in worker_list:
        levels = task['prefix_budgets_mib'] if workers == task['workers'] else task['check_prefix_budgets_mib']
        for mib in levels:
            units.append(Unit(f'{w.wid}:prefix:{mib}MiB:w{workers}', w.task, w.wid, 'prefix', workers,
                              params={'prefix_cache_bytes': mib << 20}, group=f'prefix-w{workers}', **base))
        strides = task['sparse_strides'] if workers == task['workers'] else task['check_sparse_strides']
        for stride in strides:
            units.append(Unit(f'{w.wid}:sparse:{stride}:w{workers}', w.task, w.wid, 'sparse', workers,
                              params={'stride': stride}, group=f'sparse-w{workers}', **base))
    return units


def q5_units(w: Workload, task: dict, parameters: dict | None = None) -> list[Unit]:
    """Without a Q4 selection only the workload dimensions and upper-bound execution counts are known.

    Every workload runs ``prefix-0`` (0 MiB, Layer 1: geometry reuse + spatial candidate filtering, zero cross-batch
    frequency-state retention) alongside Q4-selected ``prefix`` and ``sparse``. On ``scattered`` workloads, a separate
    ``prefix-scattered`` unit runs at Q4's ``prefix_scattered_cache_bytes`` unless that budget equals either the
    continuous Prefix budget or 0 (in which case it is deduplicated against ``prefix`` or ``prefix-0``).
    """
    units = [Unit(f'{w.wid}:ref', w.task, w.wid, 'ref', 1, timed=False, warmups=0, repeats=1)] if w.official_comparable else []
    base = dict(warmups=task['warmups'], repeats=task['repeats'])
    p_cont = None if parameters is None else parameters.get('prefix_continuous_cache_bytes', parameters.get('prefix_cache_bytes'))
    p_scat = None if parameters is None else parameters.get('prefix_scattered_cache_bytes')
    include_scattered_prefix = (w.pattern_class == 'scattered'
                                and (parameters is None or (p_scat is not None and p_scat != p_cont and p_scat != 0)))
    for workers in task['workers']:
        units.append(Unit(f'{w.wid}:prefix-0:w{workers}', w.task, w.wid, 'prefix-0', workers,
                          params={'projection': 'prefix', 'prefix_cache_bytes': 0}, **base))
        units.append(Unit(f'{w.wid}:prefix:w{workers}', w.task, w.wid, 'prefix', workers,
                          params={'prefix_cache_bytes': p_cont} if p_cont is not None else {}, **base))
        if include_scattered_prefix:
            ps_params = {'projection': 'prefix', 'prefix_cache_bytes': p_scat} if p_scat is not None else {'projection': 'prefix'}
            units.append(Unit(f'{w.wid}:prefix-scattered:w{workers}', w.task, w.wid, 'prefix-scattered', workers,
                              params=ps_params, **base))
        units.append(Unit(f'{w.wid}:sparse:w{workers}', w.task, w.wid, 'sparse', workers,
                          params={'stride': parameters['sparse_stride']} if parameters and 'sparse_stride' in parameters else {},
                          **base))
    return units


def speed_tag(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f'{v:g}'


def q5b_workloads(settings: dict, task: dict) -> list[Workload]:
    sid = task['scene']
    scene, spec = perf_scene(settings, sid, session=True)
    n = n_rays_for(settings, 1000.0 * session_ray_range_km(spec), scene.c0())
    freqs = config.study_frequencies(settings, task['frequency_count'])
    total = task['batches'] * task['batch_points']
    start_r, end_r, depth_m, dt_s = (float(task['start_range_m']), float(task['end_range_m']),
                                     float(task['depth_m']), float(task['dt_s']))
    out = []
    for v in task['speeds_m_s']:
        pts = scenes.centered_bounce_points(start_r, end_r, float(v), dt_s, total, depth_m)
        stats = scenes.centered_bounce_stats(pts, start_r, end_r, float(v), dt_s)
        vtag = speed_tag(v)
        track = f'speed-{vtag}'
        for mode in task['modes']:
            for beam in task['beams']:
                wid = f'{sid}-{track}-{mode}-{beam}'
                out.append(Workload(wid, 'q5b-speed-sensitivity', 'batch', scene, mode, beam, freqs, n,
                                    elements_m=list(spec['elements_m']), track=track, pattern_class='speed-sweep',
                                    official_comparable=False, points=pts, batch_points=task['batch_points'],
                                    batch_count=task['batches'], official_batches=0, official_timed_indices=[],
                                    label=f'{sid} {track} {mode} {beam}', layout='session', dt_s=dt_s,
                                    speed_m_s=float(v), mean_range_m=stats['mean_range_m'],
                                    range_span_m=stats['range_span_m'], bounce_count=stats['bounce_count']))
    if task.get('include_scattered_1d', False):
        pts = make_track(spec, 'scattered-1d', task['batch_points'], task['batches'])
        rs = [r for r, _ in pts]
        mean_r, span_r = sum(rs) / len(rs), round(max(rs) - min(rs), 6)
        for mode in task['modes']:
            for beam in task['beams']:
                wid = f'{sid}-scattered-1d-{mode}-{beam}'
                out.append(Workload(wid, 'q5b-speed-sensitivity', 'batch', scene, mode, beam, freqs, n,
                                    elements_m=list(spec['elements_m']), track='scattered-1d', pattern_class='scattered',
                                    official_comparable=False, points=pts, batch_points=task['batch_points'],
                                    batch_count=task['batches'], official_batches=0, official_timed_indices=[],
                                    label=f'{sid} scattered-1d {mode} {beam}', layout='session', dt_s=dt_s,
                                    speed_m_s=None, mean_range_m=mean_r, range_span_m=span_r, bounce_count=None))
    return out


def q5b_units(w: Workload, task: dict, parameters: dict | None = None) -> list[Unit]:
    """Units of one speed-sensitivity workload: Layer-1 ``prefix-0`` (0 MiB), fixed tight-budget Prefix (256 MiB),
    Q4 continuous Prefix (auto-deduplicated when equal to ``tight_prefix_mib`` or 0), and Q4 universal Sparse.
    No official ``ref`` unit."""
    base = dict(warmups=task['warmups'], repeats=task['repeats'])
    workers = task['workers']
    tight_bytes = int(task['tight_prefix_mib']) << 20
    p_cont = None if parameters is None else parameters.get('prefix_continuous_cache_bytes',
                                                            parameters.get('prefix_cache_bytes'))
    include_q4 = parameters is None or (p_cont is not None and p_cont != tight_bytes and p_cont != 0)
    units = [Unit(f'{w.wid}:prefix-0:w{workers}', w.task, w.wid, 'prefix-0', workers,
                  params={'projection': 'prefix', 'prefix_cache_bytes': 0}, **base)]
    if tight_bytes != 0:
        units.append(Unit(f'{w.wid}:prefix-tight:w{workers}', w.task, w.wid, 'prefix-tight', workers,
                          params={'projection': 'prefix', 'prefix_cache_bytes': tight_bytes}, **base))
    if include_q4:
        q4_params = {'projection': 'prefix', 'prefix_cache_bytes': p_cont} if p_cont is not None else {'projection': 'prefix'}
        units.append(Unit(f'{w.wid}:prefix-q4:w{workers}', w.task, w.wid, 'prefix-q4', workers, params=q4_params, **base))
    units.append(Unit(f'{w.wid}:sparse:w{workers}', w.task, w.wid, 'sparse', workers,
                      params={'stride': parameters['sparse_stride']} if parameters and 'sparse_stride' in parameters else {},
                      **base))
    return units


def q5c_workloads(settings: dict, task: dict) -> list[Workload]:
    freqs = config.study_frequencies(settings, task['frequency_count'])
    indices = list(task['official_timed_indices'])
    out = []
    for base_sid, lossy_sid in task['scene_pairs']:
        for sid in (base_sid, lossy_sid):
            scene, spec = perf_scene(settings, sid, session=True)
            medium = spec.get('ssp_opt', 'CVW')
            n = n_rays_for(settings, 1000.0 * session_ray_range_km(spec), scene.c0())
            for track in task['tracks']:
                points = make_track(spec, track, task['batch_points'], task['batches'])
                pclass = track_class(spec, track)
                for mode in task['modes']:
                    for beam in task['beams']:
                        wid = f'{sid}-{track}-{mode}-{beam}'
                        out.append(Workload(wid, 'q5c-lossy-comparison', 'batch', scene, mode, beam, freqs, n,
                                            elements_m=list(spec['elements_m']), track=track, pattern_class=pclass,
                                            official_comparable=True, points=points,
                                            batch_points=task['batch_points'], batch_count=task['batches'],
                                            official_batches=task['official_batches'],
                                            official_timed_indices=indices,
                                            label=f'{sid} {track} {mode} {beam}', layout='session',
                                            medium=medium, base_scene=base_sid))
    return out


def q5c_units(w: Workload, task: dict, parameters: dict | None = None) -> list[Unit]:
    """Units of one lossy-comparison workload: official ``ref`` + Layer-1 ``prefix-0`` (0 MiB), fixed tight-budget
    ``prefix-tight`` (256 MiB), fixed abundant-budget ``prefix-ample`` (2048 MiB), optional ``prefix-q4`` (only when Q4
    continuous budget falls outside {0, tight, ample}), and Q4 universal ``sparse``."""
    base = dict(warmups=task['warmups'], repeats=task['repeats'])
    workers = task['workers']
    tight_bytes = int(task['tight_prefix_mib']) << 20
    ample_bytes = int(task['ample_prefix_mib']) << 20
    p_cont = None if parameters is None else parameters.get('prefix_continuous_cache_bytes',
                                                            parameters.get('prefix_cache_bytes'))
    fixed_budgets = {0, tight_bytes, ample_bytes}
    include_q4 = parameters is None or (p_cont is not None and p_cont not in fixed_budgets)
    units = [
        Unit(f'{w.wid}:ref', w.task, w.wid, 'ref', 1, timed=False, warmups=0, repeats=1),
        Unit(f'{w.wid}:prefix-0:w{workers}', w.task, w.wid, 'prefix-0', workers,
             params={'projection': 'prefix', 'prefix_cache_bytes': 0}, **base),
    ]
    if tight_bytes != 0:
        units.append(Unit(f'{w.wid}:prefix-tight:w{workers}', w.task, w.wid, 'prefix-tight', workers,
                          params={'projection': 'prefix', 'prefix_cache_bytes': tight_bytes}, **base))
    if ample_bytes not in (0, tight_bytes):
        units.append(Unit(f'{w.wid}:prefix-ample:w{workers}', w.task, w.wid, 'prefix-ample', workers,
                          params={'projection': 'prefix', 'prefix_cache_bytes': ample_bytes}, **base))
    if include_q4:
        q4_params = {'projection': 'prefix', 'prefix_cache_bytes': p_cont} if p_cont is not None else {'projection': 'prefix'}
        units.append(Unit(f'{w.wid}:prefix-q4:w{workers}', w.task, w.wid, 'prefix-q4', workers, params=q4_params, **base))
    units.append(Unit(f'{w.wid}:sparse:w{workers}', w.task, w.wid, 'sparse', workers,
                      params={'stride': parameters['sparse_stride']} if parameters and 'sparse_stride' in parameters else {},
                      **base))
    return units


# ------------------------------------------------------------------- plan ----


def expand(settings: dict, task_name: str, screen: dict | None, *,
           q5_parameters: dict | None = None) -> list[tuple[Workload, list[Unit]]]:
    """Plan of one task; ``screen`` is the screening record (Q1, Q3) or ``ADMIT_ALL`` for every candidate cell."""
    task = settings['tasks'][task_name]
    if task_name == 'q1-grid-consistency':
        return [(w, q1_units(w, task)) for w in q1_workloads(settings, task, screen)]
    if task_name == 'q2-grid-performance':
        return [(w, q2_units(w, task)) for w in q2_workloads(settings, task)]
    if task_name == 'q3-batch-consistency':
        return [(w, q3_units(w, task)) for w in q3_workloads(settings, task, screen)]
    if task_name == 'q4-batch-parameters':
        return [(w, q4_units(w, task)) for w in session_workloads(settings, task, task_name)]
    if task_name == 'q5-batch-performance':
        return [(w, q5_units(w, task, q5_parameters)) for w in session_workloads(settings, task, task_name)]
    if task_name == 'q5b-speed-sensitivity':
        return [(w, q5b_units(w, task, q5_parameters)) for w in q5b_workloads(settings, task)]
    if task_name == 'q5c-lossy-comparison':
        return [(w, q5c_units(w, task, q5_parameters)) for w in q5c_workloads(settings, task)]
    raise KeyError(task_name)


def describe(plan: list[tuple[Workload, list[Unit]]]) -> dict:
    units = [u for _, us in plan for u in us]
    executions = sum((u.warmups + u.repeats) if u.timed else 1 for u in units)
    return {'workloads': len(plan), 'units': len(units), 'executions': executions}
