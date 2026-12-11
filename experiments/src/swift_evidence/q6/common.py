"""Q6 shared parts: configuration, directories, official references and single-process runs.

Q6 adds control and analysis experiments without touching Q1-Q5c. Its configuration is the
``[q6]`` table of the TOML: ``[q6.scenes.<id>]`` derives a performance scene from ``base`` with overrides, and
``[q6.<subtask>]`` holds one subtask (profile tables merged as for the tasks). Every subtask works in the fixed
directory ``<root>/latest/<profile>/q6/<subtask>/`` (``work/``, ``records/``, ``refs/`` for its own official
references) and exports to ``results/q6/{data,tables,fields}/``; the next run replaces both.
"""
from __future__ import annotations

import copy
import json
import math
import shutil
import threading
from dataclasses import replace
from pathlib import Path

from .. import baseline, config, executor, procs, scenes
from ..baseline import STEM

IDS = ('q6a-field-rays', 'q6b-cost-decomposition', 'q6c-frequency-seabed', 'q6d-oneshot-bound', 'q6e-session-peer',
       'q6f-adapted-fan', 'q6g-arrival-synthesis', 'q6x-reanalysis')
SHORT = {ident.split('-', 1)[0]: ident for ident in IDS}          # 'q6a' -> 'q6a-field-rays'
SCENE_KEYS_REQUIRED_DIFFERENT = ('title',)


def resolve_id(ident: str) -> str:
    """Full subtask id from a full or short id (``q6a``)."""
    if ident in IDS:
        return ident
    if ident in SHORT:
        return SHORT[ident]
    raise KeyError(f'unknown Q6 subtask {ident}; choose from {", ".join(SHORT)}')


# ------------------------------------------------------------------ configuration ----


def scene_specs(settings: dict) -> dict:
    """Resolved ``[q6.scenes]``: a deep copy of the base performance scene with the listed keys replaced."""
    perf = settings['scenes'].get('perf', {})
    out = {}
    for sid, spec in settings.get('q6', {}).get('scenes', {}).items():
        if sid in perf:
            raise ValueError(f'q6 scene {sid} shadows a performance scene')
        base = spec.get('base')
        if base not in perf:
            raise ValueError(f'q6 scene {sid}: unknown base performance scene {base!r}')
        merged = config._merge(copy.deepcopy(perf[base]), {k: v for k, v in spec.items() if k != 'base'})
        for key in SCENE_KEYS_REQUIRED_DIFFERENT:
            if merged.get(key) == perf[base].get(key):
                raise ValueError(f'q6 scene {sid}: {key} must differ from its base {base}')
        opt = merged.get('ssp_opt', 'CVW')
        if not isinstance(opt, str) or not opt.strip() or "'" in opt:
            raise ValueError(f'q6 scene {sid}: ssp_opt must be a non-empty string without quotes')
        out[sid] = merged
    return out


def q6_settings(settings: dict) -> dict:
    """The settings with the Q6 scenes added to ``scenes.perf`` (used only inside Q6)."""
    out = dict(settings)
    out['scenes'] = dict(settings['scenes'])
    out['scenes']['perf'] = {**settings['scenes'].get('perf', {}), **scene_specs(settings)}
    return out


def task_spec(settings: dict, ident: str) -> dict:
    raw = settings.get('q6', {}).get(ident)
    if raw is None:
        raise KeyError(f'missing [q6.{ident}] in the configuration')
    return config.effective_task(raw, settings['profile'])


def positive_int(spec: dict, key: str, ident: str) -> int:
    value = spec.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'{ident}: {key} must be a positive integer')
    return value


def nonneg_int(spec: dict, key: str, ident: str) -> int:
    value = spec.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f'{ident}: {key} must be a non-negative integer')
    return value


def positive_number(spec: dict, key: str, ident: str) -> float:
    value = spec.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{ident}: {key} must be a positive finite number')
    return float(value)


def check_indices(indices, batches: int, ident: str, key: str) -> list[int]:
    if (not isinstance(indices, list) or not indices or any(type(i) is not int for i in indices)
            or indices != sorted(set(indices)) or indices[0] != 0 or indices[-1] != batches - 1):
        raise ValueError(f'{ident}: {key} must increase from 0 to batches - 1')
    return indices


# -------------------------------------------------------------------- directories ----


def root(settings: dict, ident: str) -> Path:
    return config.base_dir(settings) / 'q6' / ident


def results_root(settings: dict) -> Path:
    return config.base_dir(settings) / 'results' / 'q6'


def fields_dir(settings: dict, ident: str) -> Path:
    return results_root(settings) / 'fields' / ident.split('-', 1)[0]


def subcontext(ctx, ident: str):
    """Context of one subtask: SWIFT and timing work, records and official references below its fixed directory."""
    r = root(ctx.settings, ident)
    return replace(ctx, work=r / 'work', records=r / 'records', baseline=r / 'refs')


def _sanitize_json(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    try:
        import numpy as np
        if isinstance(value, np.generic):
            item = value.item()
            return item if not isinstance(item, float) or math.isfinite(item) else None
        if isinstance(value, np.ndarray):
            return _sanitize_json(value.tolist())
    except ImportError:                                            # pragma: no cover
        pass
    return value


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(_sanitize_json(data), indent=1, allow_nan=False) + '\n')
    tmp.replace(path)


def resume_conditions(ctx, spec: dict) -> dict:
    """Conditions that must match when resuming a Q6 subtask so records from different specs or builds never mix."""
    machine = ctx.machine or {}
    return {
        'spec': spec,
        'scenes': scene_specs(ctx.settings),
        'study': ctx.settings['study'],
        'seed': ctx.settings['run']['seed'],
        'limits': ctx.limits(),
        'cpus': list(ctx.cpus),
        'swift_ray_commit': machine.get('swift_ray_commit'),
        'swift_build': machine.get('swift_build'),
        'bellhop': ctx.bellhop_meta,
        'host': machine.get('host'),
    }


def check_resume_conditions(records_dir: Path, ident: str, current: dict) -> str | None:
    """Return a mismatch reason if the recorded machine stamp disagrees with ``current``, else ``None``."""
    stamp = records_dir / f'{ident}.machine.json'
    if not stamp.is_file():
        return None
    try:
        prev = json.loads(stamp.read_text())
    except ValueError:
        return f'{stamp.name} is unreadable'
    recorded = prev.get('resume_conditions')
    if recorded is None:
        return None
    if recorded != _sanitize_json(current):
        diffs = [k for k in current if recorded.get(k) != _sanitize_json(current[k])]
        return f'existing {ident} records were produced under different {", ".join(diffs) or "conditions"}'
    return None


def finite_or_none(x):
    return x if isinstance(x, (int, float)) and math.isfinite(x) else None


# ----------------------------------------------------------------- official runs ----


def official_refs(ctx, items: list, *, label: str, log=print) -> dict:
    """Official single-frequency references of ``items`` under ``ctx.baseline`` (missing, stale or failed ones are
    run; current ones are kept). Returns the state counts after the run."""
    meta = ctx.bellhop_meta
    if not meta:
        raise RuntimeError('no official BELLHOP build metadata: run `make baseline` first')
    runs = baseline.ref_runs(ctx.settings, items, ctx.baseline)
    todo = [(d, w, f, k) for d, (w, f, k) in runs.items() if baseline.run_state(d, w, f, k, meta) != 'ok']
    log(f'[{label}] official references: {len(runs)} runs, {len(todo)} to run')
    progress, lock = ctx.progress, threading.Lock()
    if progress:
        progress.add_steps(label, len(todo))
    jobs = []
    for d, w, f, k in todo:
        shutil.rmtree(d, ignore_errors=True)
        baseline.write_inputs(w, d, f, k)
        jobs.append({'argv': [str(ctx.bellhop), STEM], 'cwd': d, 'log': d / 'run.log'})

    def done(index: int, result: dict) -> None:
        d, w, f, k = todo[index]
        rec = {key: result.get(key) for key in ('status', 'error', 'wall_s', 'user_s', 'system_s', 'peak_rss_bytes',
                                                'exit_code')}
        rec.update(frequency=f, batch=k, workload=w.wid, bellhop=meta)
        if rec['status'] == 'PASS' and (error := baseline.product_error(d, w)):
            rec.update(status='FAIL', error=error)
        (d / 'run.json').write_text(json.dumps(rec, indent=1) + '\n')
        if progress:
            with lock:
                progress.tick(label, str(d.relative_to(ctx.baseline)), ok=rec['status'] == 'PASS', keep_current=True)

    def beat(done_count, total):
        with lock:
            progress.beat(pool=(done_count, total))

    if jobs:
        workers = min(ctx.settings['baseline']['reference_workers'], len(ctx.cpus))
        procs.measure_pool(jobs, workers=workers, cpus=ctx.cpus, stop_on_failure=False, on_done=done,
                           on_progress=beat if progress else None, **ctx.limits())
        if progress:
            progress.current = None
    return baseline.summarize(ctx.settings, runs, meta)


def grid_ini(frequencies: list, formats: str = 'origin') -> str:
    freqs = ','.join(format(f, '.17g') for f in frequencies)
    return (f'[inputs]\nenv = {STEM}.env\n[acoustic]\nfrequencies-hz = {freqs}\n'
            f'[products]\noutput = out\noutput-format = {formats}\n')


def write_grid_inputs(d: Path, env: str, side: dict, frequencies: list, formats: str = 'origin') -> Path:
    shutil.rmtree(d, ignore_errors=True)
    scenes.write_env(d, STEM, env, side)
    ini = d / 'grid.ini'
    ini.write_text(grid_ini(frequencies, formats))
    return ini


def grid_argv(ctx, ini: Path, method: str, workers: int) -> list[str]:
    return [str(ctx.grid), '--config', str(ini), '--workers', str(workers), '--accumulation', 'binary32',
            *executor.GRID_FLAGS[method]]


def run_grid(ctx, d: Path, env: str, side: dict, frequencies: list, method: str, workers: int,
             formats: str = 'origin') -> dict:
    """One SWIFT Grid process with fresh inputs in ``d``."""
    ini = write_grid_inputs(d, env, side, frequencies, formats)
    return procs.measure(grid_argv(ctx, ini, method, workers), cwd=d, log=d / 'run.log', cpus=ctx.cpus[:workers],
                         on_poll=ctx.poll(), **ctx.limits())


def run_bellhop(ctx, d: Path, env: str, side: dict, product: str) -> dict:
    """One official BELLHOP process with fresh inputs in ``d``; ``product`` is the expected file suffix."""
    shutil.rmtree(d, ignore_errors=True)
    scenes.write_env(d, STEM, env, side)
    out = procs.measure([str(ctx.bellhop), STEM], cwd=d, log=d / 'run.log', cpus=ctx.cpus[:1], on_poll=ctx.poll(),
                        **ctx.limits())
    path = d / f'{STEM}{product}'
    if out['status'] == 'PASS' and (not path.is_file() or not path.stat().st_size):
        out.update(status='FAIL', error=f'missing or empty official product: {path}')
    return out


def drop_products(directory: Path) -> None:
    """Remove the bulky products below ``directory`` (inputs, logs and run records stay)."""
    executor._drop_outputs(directory)


def rotation(indices: list, block: int, warmups: int) -> list:
    """The timed batches in the order of one block (rotated across blocks like the official timing)."""
    shift = (block - warmups) % len(indices)
    return indices[shift:] + indices[:shift]


def aggregate(observations: dict) -> dict:
    """Totals of per-batch observations ``{k: measure result}`` in the format of the timing records."""
    out = {}
    for key, reduce in (('wall_s', sum), ('user_s', sum), ('system_s', sum), ('peak_rss_bytes', max),
                        ('rss_upper_bound_bytes', max)):
        values = [r[key] for r in observations.values() if r.get(key) is not None]
        out[key] = reduce(values) if values else None
    out['batch_indices'] = sorted(observations)
    out['batch_walls_s'] = [observations[k]['wall_s'] for k in out['batch_indices']]
    return out


def sum_runs(results: list[dict]) -> dict:
    """One observation from processes run one after another (wall, user and system add; RSS is the maximum)."""
    failed = next((r for r in results if r.get('status') != 'PASS'), None)
    out = {'status': 'FAIL' if failed else 'PASS', 'error': failed.get('error') if failed else None}
    for key, reduce in (('wall_s', sum), ('user_s', sum), ('system_s', sum), ('peak_rss_bytes', max)):
        values = [r[key] for r in results if r.get(key) is not None]
        out[key] = reduce(values) if values else None
    return out
