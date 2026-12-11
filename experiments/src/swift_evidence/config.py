"""Configuration: TOML loading, profile merge, frequency sets and the ray-count rule.

Everything here is pure Python and standard library only, so the shared parts can be unit-tested
anywhere; numerical benchmarks require Linux (taskset, GNU time, /proc).
"""
from __future__ import annotations

import math
import os
import tomllib
from pathlib import Path

BASELINE_DEFAULTS = {'reference_workers': 8}
TASKS = ('q1-grid-consistency', 'q2-grid-performance', 'q3-batch-consistency',
         'q4-batch-parameters', 'q5-batch-performance', 'q5b-speed-sensitivity', 'q5c-lossy-comparison')
PRE_TASKS = ('s0-screening',)
ALL_TASKS = PRE_TASKS + TASKS
PROFILES = ('full', 'verification')
MODES = ('C', 'A')
BEAMS = {'hat': 'G', 'gaussian': 'B'}          # Cartesian hat and Cartesian Gaussian run-string letters
TRACK_CLASSES = ('continuous', 'scattered')


def frequency_set(count: int, fmin: float, fmax: float) -> list[int]:
    """Integer frequencies f_k = round(fmin + (fmax-fmin) k/(F-1)), halves rounded up."""
    if count < 1:
        raise ValueError('frequency count must be positive')
    if count == 1:
        return [int(fmin)]
    return [int(math.floor(fmin + (fmax - fmin) * k / (count - 1) + 0.5)) for k in range(count)]


def ray_count(r_max_m: float, c0: float, f_max_hz: float, *, cap: int, floor: int = 300,
              coefficient: float = 0.3) -> int:
    """BELLHOP's default beam-count rule evaluated at the highest frequency, made odd and capped.

    N = max(int(coefficient * R_max * f_max / c0), floor); the same N is then written into
    every environment of the scene, so no program derives a frequency-dependent count.
    """
    if not (r_max_m > 0 and c0 > 0 and f_max_hz > 0 and cap >= 1):
        raise ValueError('ray_count needs positive range, sound speed, frequency and cap')
    n = max(int(coefficient * r_max_m * f_max_hz / c0), floor)
    n += (n + 1) % 2                       # odd: symmetric fan
    top = cap if cap % 2 else cap - 1
    return min(n, top)


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def effective_task(raw: dict, profile: str) -> dict:
    """The task table with its [task.<profile>] table merged over the shared keys."""
    shared = {k: v for k, v in raw.items() if k not in PROFILES}
    return _merge(shared, raw.get(profile, {}))


def absolute(value) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f'path must be absolute: {value}')
    return path


def resolve_path(value, base: Path) -> Path:
    path = Path(os.path.expandvars(str(value))).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def load(path: str | Path, profile: str | None = None) -> dict:
    """Read and validate the configuration; returns a plain dict with effective tasks."""
    config_path = Path(path).resolve()
    config_dir = config_path.parent
    raw = tomllib.loads(config_path.read_text())
    if raw.get('schema_version') != 1:
        raise ValueError('configuration requires schema_version = 1')
    profile = profile or raw.get('profile', 'full')
    if profile not in PROFILES:
        raise ValueError(f'profile must be one of {PROFILES}')
    for section in ('run', 'bellhop', 'study', 'scenes', 'tasks'):
        if section not in raw:
            raise ValueError(f'missing [{section}]')
    run = raw['run']
    for key in ('upstream', 'build_workspace', 'cxx', 'jobs', 'seed', 'timeout_s', 'poll_interval_s',
                'max_process_rss_bytes'):
        if key not in run:
            raise ValueError(f'missing run.{key}')
    for key in ('upstream', 'build_workspace'):
        run[key] = resolve_path(run[key], config_dir)
    bellhop = raw['bellhop']
    for key in ('upstream', 'build_workspace', 'fc', 'fflags', 'rebuild', 'tests_dir'):
        if key not in bellhop:
            raise ValueError(f'missing bellhop.{key}')
    for key in ('upstream', 'build_workspace', 'tests_dir'):
        bellhop[key] = resolve_path(bellhop[key], config_dir)
    study = raw['study']
    for key in ('frequency_min_hz', 'frequency_max_hz', 'ray_count_cap'):
        if key not in study:
            raise ValueError(f'missing study.{key}')
    if not study['frequency_min_hz'] < study['frequency_max_hz']:
        raise ValueError('study frequency band must be increasing')
    perf_scenes = raw['scenes'].get('perf', {})
    for sid, spec in perf_scenes.items():
        if 'ssp_opt' in spec:
            opt = spec['ssp_opt']
            if not isinstance(opt, str) or not opt.strip() or "'" in opt:
                raise ValueError(f'scene {sid}: ssp_opt must be a non-empty string without quotes')
        if 'screen_grid' in spec and not isinstance(spec['screen_grid'], bool):
            raise ValueError(f'scene {sid}: screen_grid must be a boolean')
        if 'screen_beams' in spec:
            sb = spec['screen_beams']
            if not isinstance(sb, list) or not sb or set(sb) - set(BEAMS):
                raise ValueError(f'scene {sid}: screen_beams must be a non-empty subset of {sorted(BEAMS)}')
        for track, tspec in spec.get('tracks', {}).items():
            tclass = tspec.get('class', 'continuous')
            if tclass not in TRACK_CLASSES:
                raise ValueError(f'scene {sid} track {track}: class must be one of {TRACK_CLASSES}')
            if 'official_comparable' in tspec and not isinstance(tspec['official_comparable'], bool):
                raise ValueError(f'scene {sid} track {track}: official_comparable must be a boolean')
    tasks = {}
    for name in ALL_TASKS:
        if name not in raw['tasks']:
            if name in TASKS:
                raise ValueError(f'missing task {name}')
            continue
        task = effective_task(raw['tasks'][name], profile)
        if not task.get('enabled', True):
            continue
        if name == 'q1-grid-consistency':
            pw = task.get('parallel_workers', 8)
            if isinstance(pw, bool) or not isinstance(pw, int) or pw < 1:
                raise ValueError('q1-grid-consistency parallel_workers must be a positive integer')
            unknown_perf = set(task.get('perf_scenes', [])) - set(perf_scenes)
            if unknown_perf:
                raise ValueError(f'q1-grid-consistency unknown perf_scenes: {sorted(unknown_perf)}')
        if name == 'q4-batch-parameters':
            if 'check_tracks' in task:
                unknown_check = set(task['check_tracks']) - set(task.get('tracks', []))
                if unknown_check:
                    raise ValueError(f'q4-batch-parameters check_tracks must be a subset of tracks: {sorted(unknown_check)}')
            if 'check_beams' in task:
                unknown_beams = set(task['check_beams']) - set(task.get('beams', []))
                if unknown_beams:
                    raise ValueError(f'q4-batch-parameters check_beams must be a subset of beams: {sorted(unknown_beams)}')
        if name == 'q5-batch-performance' and 'official_timed_indices_by_track' in task:
            by_track = task['official_timed_indices_by_track']
            if not isinstance(by_track, dict):
                raise ValueError('q5-batch-performance official_timed_indices_by_track must be a table')
            unknown_t = set(by_track) - set(task.get('tracks', []))
            if unknown_t:
                raise ValueError(f'q5-batch-performance official_timed_indices_by_track unknown tracks: {sorted(unknown_t)}')
            for tname, idxs in by_track.items():
                if (not isinstance(idxs, list) or not idxs or any(type(i) is not int for i in idxs)
                        or idxs != sorted(set(idxs)) or idxs[0] != 0 or idxs[-1] != task['batches'] - 1):
                    raise ValueError(f'q5-batch-performance official_timed_indices_by_track.{tname} must increase from 0 to batches - 1')
        if name == 'q5b-speed-sensitivity':
            _validate_q5b(task, perf_scenes)
        if name == 'q5c-lossy-comparison':
            _validate_q5c(task, perf_scenes)
        tasks[name] = task
    baseline = {**BASELINE_DEFAULTS, **raw.get('baseline', {})}
    if not (isinstance(baseline['reference_workers'], int) and baseline['reference_workers'] >= 1):
        raise ValueError('baseline.reference_workers must be a positive integer')
    root = resolve_path(raw['root'], config_dir)
    return {'root': root, 'profile': profile, 'run': run, 'bellhop': bellhop, 'study': study, 'baseline': baseline,
            'scenes': raw['scenes'], 'tasks': tasks, 'q6': raw.get('q6', {}), 'schema_version': 1}


def _validate_q5b(task: dict, perf_scenes: dict) -> None:
    sid = task.get('scene')
    if sid not in perf_scenes:
        raise ValueError(f'q5b-speed-sensitivity unknown perf scene: {sid}')
    spec = perf_scenes[sid]
    box_range_m = 1000.0 * spec.get('session_box_range_km', spec['box_range_km'])
    water_depth_m = float(spec['water_depth_m'])
    speeds = task.get('speeds_m_s', [])
    if (not isinstance(speeds, list) or not speeds
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in speeds)
            or len({float(v) for v in speeds}) != len(speeds)):
        raise ValueError('q5b-speed-sensitivity speeds_m_s must be a non-empty list of unique positive numbers')
    if 'include_scattered_1d' in task and not isinstance(task['include_scattered_1d'], bool):
        raise ValueError('q5b-speed-sensitivity include_scattered_1d must be a boolean')
    if task.get('include_scattered_1d') and 'scattered-1d' not in spec.get('tracks', {}):
        raise ValueError(f'q5b-speed-sensitivity include_scattered_1d requires tracks.scattered-1d on scene {sid}')
    dt_s = task.get('dt_s')
    if isinstance(dt_s, bool) or not isinstance(dt_s, (int, float)) or not math.isfinite(dt_s) or dt_s <= 0:
        raise ValueError('q5b-speed-sensitivity dt_s must be positive')
    start_r, end_r = task.get('start_range_m'), task.get('end_range_m')
    if (any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in (start_r, end_r))
            or not (0 < start_r < end_r <= box_range_m)):
        raise ValueError('q5b-speed-sensitivity requires 0 < start_range_m < end_range_m <= box_range_m')
    depth_m = task.get('depth_m')
    if (isinstance(depth_m, bool) or not isinstance(depth_m, (int, float)) or not math.isfinite(depth_m)
            or not (0 < depth_m < water_depth_m)):
        raise ValueError('q5b-speed-sensitivity requires 0 < depth_m < water_depth_m')
    tight = task.get('tight_prefix_mib')
    if isinstance(tight, bool) or not isinstance(tight, int) or tight < 0:
        raise ValueError('q5b-speed-sensitivity tight_prefix_mib must be a non-negative integer')
    if task.get('batches', 0) < 2 or task.get('batch_points', 0) < 1 or task.get('workers', 0) < 1:
        raise ValueError('q5b-speed-sensitivity requires batches >= 2, batch_points >= 1 and workers >= 1')


def _validate_q5c(task: dict, perf_scenes: dict) -> None:
    pairs = task.get('scene_pairs')
    if not isinstance(pairs, list) or not pairs:
        raise ValueError('q5c-lossy-comparison scene_pairs must be a non-empty list of [lossless, lossy] pairs')
    seen_scenes: set[str] = set()
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(s, str) for s in pair):
            raise ValueError('q5c-lossy-comparison scene_pairs entries must be [lossless_scene, lossy_scene]')
        lossless_sid, lossy_sid = pair
        for sid in pair:
            if sid not in perf_scenes:
                raise ValueError(f'q5c-lossy-comparison unknown perf scene: {sid}')
            if sid in seen_scenes:
                raise ValueError(f'q5c-lossy-comparison duplicate scene in scene_pairs: {sid}')
            seen_scenes.add(sid)
        if perf_scenes[lossless_sid].get('ssp_opt', 'CVW') != 'CVW':
            raise ValueError(f'q5c-lossy-comparison lossless scene {lossless_sid} must use ssp_opt = "CVW"')
        if perf_scenes[lossy_sid].get('ssp_opt', 'CVW') == 'CVW':
            raise ValueError(f'q5c-lossy-comparison lossy scene {lossy_sid} must use a lossy ssp_opt (e.g. "CVWT")')
    tracks = task.get('tracks', [])
    if not isinstance(tracks, list) or not tracks:
        raise ValueError('q5c-lossy-comparison tracks must be non-empty')
    for sid in seen_scenes:
        spec = perf_scenes[sid]
        for track in tracks:
            if track not in spec.get('tracks', {}):
                raise ValueError(f'q5c-lossy-comparison scene {sid} missing track {track}')
            if not spec['tracks'][track].get('official_comparable', track != 'scattered-2d'):
                raise ValueError(f'q5c-lossy-comparison requires official-comparable tracks ({sid}/{track})')
    if not task.get('modes') or set(task['modes']) - set(MODES):
        raise ValueError(f'q5c-lossy-comparison modes must be a subset of {MODES}')
    if not task.get('beams') or set(task['beams']) - set(BEAMS):
        raise ValueError(f'q5c-lossy-comparison beams must be a subset of {sorted(BEAMS)}')
    tight = task.get('tight_prefix_mib')
    ample = task.get('ample_prefix_mib')
    if isinstance(tight, bool) or not isinstance(tight, int) or tight < 0:
        raise ValueError('q5c-lossy-comparison tight_prefix_mib must be a non-negative integer')
    if isinstance(ample, bool) or not isinstance(ample, int) or ample < 0 or ample == tight:
        raise ValueError('q5c-lossy-comparison ample_prefix_mib must be a non-negative integer distinct from tight_prefix_mib')
    if task.get('batches', 0) < 2 or task.get('batch_points', 0) < 1 or task.get('workers', 0) < 1:
        raise ValueError('q5c-lossy-comparison requires batches >= 2, batch_points >= 1 and workers >= 1')
    idxs = task.get('official_timed_indices', [])
    if (not 1 <= task.get('official_batches', 0) <= task['batches']
            or not isinstance(idxs, list) or not idxs or any(type(i) is not int for i in idxs)
            or idxs != sorted(set(idxs)) or idxs[0] != 0 or idxs[-1] != task['batches'] - 1):
        raise ValueError('q5c-lossy-comparison official_timed_indices must increase from 0 to batches - 1 with valid official_batches')


def base_dir(settings: dict) -> Path:
    """Fixed directory of one profile: baseline/, work/, records/, results/ (replaced by the next run)."""
    return settings['root'] / 'latest' / settings['profile']


def study_frequencies(settings: dict, count: int) -> list[int]:
    study = settings['study']
    return frequency_set(count, study['frequency_min_hz'], study['frequency_max_hz'])
