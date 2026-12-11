#!/usr/bin/env python3
"""Experiment driver for verification and performance benchmarks (Linux).

    run.py --config experiments/config.toml --profile verification plan
    run.py ... baseline [--task q2-grid-performance ...] [--rerun]   # official BELLHOP: references and timing
    run.py ... screen                    # s0-screening: SWIFT probes against the baseline references
    run.py ... run [--task q1-grid-consistency ...] [--resume] [--rebuild]
    run.py ... export [--task ...]
    run.py ... diagnose --id volatt-arrivals|wedge-arrivals|prefix-cache|range-budget   # standalone diagnostics (full profile)
    run.py ... q6 --id q6a [--resume] [--export-only] | q6 --plan [--id q6b]   # Q6 control and analysis subtasks

The official baseline (``<root>/latest/<profile>/baseline/``) depends only on the BELLHOP build and the inputs the
configuration produces; it is measured once and reused by every SWIFT run. Order: baseline -> screen -> run -> export.
SWIFT work and records of each profile live under <root>/latest/<profile>/{work,records}.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from swift_evidence import baseline, build, compare, config, export, procs, screen, workloads  # noqa: E402
from swift_evidence.progress import Progress  # noqa: E402
from swift_evidence.executor import (Context, finished_blocks, planned_records, read_records, replace_records,  # noqa: E402
                                     run_plan, unfinished_units)

RUN_ORDER = ('q1-grid-consistency', 'q3-batch-consistency', 'q2-grid-performance',
             'q4-batch-parameters', 'q5-batch-performance', 'q5b-speed-sensitivity', 'q5c-lossy-comparison')
Q4, Q5, Q5B, Q5C = ('q4-batch-parameters', 'q5-batch-performance', 'q5b-speed-sensitivity', 'q5c-lossy-comparison')
OFFICIAL_REF_TASKS = ('q1-grid-consistency', 'q3-batch-consistency', 'q2-grid-performance',
                      'q5-batch-performance', 'q5c-lossy-comparison')


def make_context(settings: dict, *, rebuild: bool = False, swift: bool = True, export_only: bool = False) -> Context:
    """Only the baseline command builds BELLHOP. Export reads build metadata without building either solver."""
    raw = settings['bellhop']
    bellhop = raw['build_workspace'] / 'bin/bellhop.exe'
    if not swift and not export_only:
        bellhop = build.build_bellhop(settings, rebuild=rebuild)
    meta = baseline.bellhop_meta(settings)
    if meta and build.bellhop_stale(raw, bellhop, raw['build_workspace'] / 'build-metadata.json'):
        meta = {}
    cpus, machine = procs.select_cpus()
    base = config.base_dir(settings)
    ctx = Context(settings, Path(), Path(), bellhop, Path(), cpus, base / 'work', base / 'records', machine=machine,
                  baseline=baseline.runs_root(settings), bellhop_meta=meta)
    machine['bellhop'] = meta
    if swift and not export_only:
        sw = build.build_swift(settings, rebuild=rebuild)
        ctx.grid, ctx.batch, ctx.snapshot = sw['grid'], sw['batch'], sw['snapshot']
        ctx.parity = compare.upstream(sw['snapshot'])
        ctx.batch_parity = compare.upstream_batch(sw['snapshot'])
        ctx.gates = compare.upstream_gates(ctx.parity, ctx.batch_parity)
    if swift:
        stamp = settings['run']['build_workspace'] / 'build-metadata.json'
        machine['swift_build'] = json.loads(stamp.read_text()) if stamp.is_file() else {}
        machine['swift_ray_commit'] = build._git_commit(settings['run']['upstream']) if export_only else sw['commit']
    return ctx


def write_metadata(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=1) + '\n')
    tmp.replace(path)


def task_metadata(ctx, name):
    path = ctx.records / f'{name}.machine.json'
    return json.loads(path.read_text()) if path.is_file() else {}


def recorded_q5_parameters(meta):
    """Read the effective selection, including runs made with the earlier configured presets."""
    if 'q4_recommendation' in meta:
        rec = dict(meta['q4_recommendation'])
        if 'prefix_continuous_cache_bytes' in rec and 'prefix_cache_bytes' not in rec:
            rec['prefix_cache_bytes'] = rec['prefix_continuous_cache_bytes']
        return rec
    spec = meta.get('conditions', {}).get('task', {})
    if ('prefix_cache_bytes' in spec or 'prefix_cache_mib' in spec) and 'sparse_stride' in spec:
        out = {'prefix_cache_bytes': spec.get('prefix_cache_bytes', spec['prefix_cache_mib'] << 20),
               'sparse_stride': spec['sparse_stride']}
        if 'prefix_scattered_cache_bytes' in spec:
            out['prefix_scattered_cache_bytes'] = spec['prefix_scattered_cache_bytes']
        return out
    return None


def recorded_q5b_parameters(meta):
    """Read the effective Q4-selected continuous Prefix budget and Sparse stride recorded for Q5b/Q5c."""
    if 'q4_recommendation' in meta:
        rec = dict(meta['q4_recommendation'])
        if 'prefix_continuous_cache_bytes' in rec and 'prefix_cache_bytes' not in rec:
            rec['prefix_cache_bytes'] = rec['prefix_continuous_cache_bytes']
        return rec
    spec = meta.get('conditions', {}).get('task', {})
    if 'prefix_cache_bytes' in spec and 'sparse_stride' in spec:
        return {'prefix_cache_bytes': spec['prefix_cache_bytes'], 'sparse_stride': spec['sparse_stride']}
    return None


recorded_q5c_parameters = recorded_q5b_parameters


def q5b_recommendation_slice(recommendation: dict) -> dict:
    """Only the continuous Prefix budget and universal Sparse stride enter Q5b/Q5c (not scattered Prefix)."""
    p_cont = recommendation.get('prefix_continuous_cache_bytes', recommendation.get('prefix_cache_bytes'))
    out = {}
    if p_cont is not None:
        out['prefix_continuous_cache_bytes'] = p_cont
        out['prefix_cache_bytes'] = p_cont
    if recommendation.get('sparse_stride') is not None:
        out['sparse_stride'] = recommendation['sparse_stride']
    return out


q5c_recommendation_slice = q5b_recommendation_slice


def run_conditions(ctx, name, q5_parameters=None):
    spec = ctx.settings['tasks'][name]
    controls = {'task': {k: v for k, v in spec.items()
                         if k not in ('official_timed_indices', 'official_timed_indices_by_track')},
                'study': ctx.settings['study'], 'seed': ctx.settings['run']['seed'], 'limits': ctx.limits(),
                'machine': {k: v for k, v in ctx.machine.items() if k != 'bellhop'}}
    if name == Q5:
        task = controls['task']
        for old_key in ('prefix_cache_mib', 'prefix_cache_bytes', 'prefix_scattered_cache_bytes', 'sparse_stride'):
            task.pop(old_key, None)
        if q5_parameters:
            p_cont = q5_parameters.get('prefix_continuous_cache_bytes', q5_parameters.get('prefix_cache_bytes'))
            if p_cont is not None:
                task['prefix_cache_mib'] = p_cont >> 20
            if q5_parameters.get('prefix_scattered_cache_bytes') is not None:
                task['prefix_scattered_cache_bytes'] = q5_parameters['prefix_scattered_cache_bytes']
            if q5_parameters.get('sparse_stride') is not None:
                task['sparse_stride'] = q5_parameters['sparse_stride']
    elif name in (Q5B, Q5C):
        task = controls['task']
        for old_key in ('prefix_cache_bytes', 'sparse_stride'):
            task.pop(old_key, None)
        if q5_parameters:
            p_cont = q5_parameters.get('prefix_continuous_cache_bytes', q5_parameters.get('prefix_cache_bytes'))
            if p_cont is not None:
                task['prefix_cache_bytes'] = p_cont
            if q5_parameters.get('sparse_stride') is not None:
                task['sparse_stride'] = q5_parameters['sparse_stride']
    if name in baseline.TIMED_TASKS:
        q2 = ctx.settings['tasks'].get(baseline.TIMED_TASKS[0], {})
        controls['anchor'] = {k: q2.get(k) for k in ('anchor_workers', 'anchor_repeats', 'anchor_warmups',
                                                      'parallel_frequency_count', 'scenes')}
        controls['anchor_scenes'] = {sid: ctx.settings['scenes']['perf'][sid] for sid in q2.get('scenes', [])}
    return controls


def current_swift_records(ctx, name, plan, *, resume=False, q5_parameters=None):
    meta = task_metadata(ctx, name)
    if meta.get('conditions') != run_conditions(ctx, name, q5_parameters):
        return []
    if resume and name in OFFICIAL_REF_TASKS and meta['machine'].get('bellhop') != ctx.bellhop_meta:
        return []
    records = planned_records(ctx, name, plan)
    if name == Q5:
        # Carry old blocks' selection source forward before resume replaces the task metadata.
        source = Q4 if 'q4_recommendation' in meta else 'configuration'
        for row in records:
            if row['kind'] == 'unit':
                row.setdefault('parameter_source', 'configuration' if row['method'] == 'prefix-0' else source)
    elif name in (Q5B, Q5C):
        for row in records:
            if row['kind'] == 'unit':
                row.setdefault('parameter_source',
                               'configuration' if row['method'] in ('prefix-0', 'prefix-tight', 'prefix-ample') else Q4)
    return records


def current_q4_recommendation(ctx):
    if Q4 not in ctx.settings['tasks']:
        return {}
    plan = workloads.expand(ctx.settings, Q4, None)
    records = current_swift_records(ctx, Q4, plan)
    classes = {w.wid: w.pattern_class for w, _ in plan}
    beams = {w.wid: w.beam for w, _ in plan}
    data, _, _ = export.batch_parameters(records, ctx.settings['tasks'][Q4], [w.wid for w, _ in plan],
                                         workload_classes=classes, workload_beams=beams)
    return data['global_recommendation']


def has_scattered_tracks(settings: dict, task_name: str = Q5) -> bool:
    task = settings.get('tasks', {}).get(task_name, {})
    for sid in task.get('scenes', []):
        spec = settings.get('scenes', {}).get('perf', {}).get(sid, {})
        if any(workloads.track_class(spec, t) == 'scattered' for t in task.get('tracks', []) if t in spec.get('tracks', {})):
            return True
    return False


def missing_q5_parameters(recommendation, settings: dict | None = None):
    required = ['prefix_cache_bytes', 'sparse_stride']
    if settings is not None and has_scattered_tracks(settings, Q5):
        required.insert(1, 'prefix_scattered_cache_bytes')
    return [key for key in required if key not in recommendation or recommendation[key] is None]


def missing_q5b_parameters(recommendation):
    return [key for key in ('prefix_cache_bytes', 'sparse_stride')
            if key not in recommendation or recommendation[key] is None]


missing_q5c_parameters = missing_q5b_parameters


def anchors_for(settings, names):
    return baseline.anchor_plan(settings) if set(names).intersection(baseline.TIMED_TASKS) else []


def anchor_name(task, phase):
    return f'{baseline.ANCHOR}-{task}-{phase}'


def anchor_baselines(settings, anchor):
    if not anchor:
        return []
    ids = {u.uid for _, units in anchor for u in units}
    return [(w, [u for u in units if u.uid in ids]) for w, units in baseline.timing_plan(settings, baseline.TIMED_TASKS[0])
            if any(u.uid in ids for u in units)]


def selected(settings: dict, tasks: list[str] | None) -> list[str]:
    names = [t for t in RUN_ORDER if t in settings['tasks']]
    if tasks:
        unknown = set(tasks) - set(names)
        if unknown:
            raise SystemExit(f'unknown task(s): {sorted(unknown)}')
        names = [t for t in names if t in tasks]
    return names


def _load_screen(ctx: Context) -> dict:
    path = ctx.work / screen.TASK / 'screen.json'
    if path.is_file():
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            print(f'ignoring unreadable screening record: {path}')
            return {'scenes': {}}
        machine = data.get('machine', {})
        same_swift = all(ctx.machine.get(k) and machine.get(k) == ctx.machine[k]
                         for k in ('swift_ray_commit', 'swift_build'))
        if (data.get('official_source') == 'baseline' and data.get('conditions') == screen.conditions(ctx.settings)
                and ctx.bellhop_meta and machine.get('bellhop') == ctx.bellhop_meta and same_swift):
            return data
        print('ignoring stale screening: build or probe conditions changed')
    return {'scenes': {}}


def progress_file(settings: dict, override: Path | None) -> Path:
    return override or config.base_dir(settings) / 'progress.json'


def cmd_plan(settings: dict, tasks: list[str] | None) -> int:
    ctx = make_context(settings, export_only=True)
    screen_data = _load_screen(ctx)
    meta = ctx.bellhop_meta
    bctx = baseline.baseline_context(ctx, settings)
    runs = baseline.ref_runs(settings)
    state = baseline.summarize(settings, runs, meta) if meta else {'missing': len(runs)}
    print(f'baseline references  runs {len(runs):5d}  ' + '  '.join(f'{k} {v}' for k, v in state.items()))
    for task in baseline.TIMED_TASKS:
        if task in settings['tasks']:
            plan = baseline.timing_plan(settings, task)
            info = workloads.describe(plan)
            _, missing = baseline.timing_records(bctx, task, plan)
            print(f'baseline {task:24s} units {info["units"]:4d}  executions {info["executions"]:5d}  not ready {len(missing)}')
    names = selected(settings, tasks)
    anchor = workloads.describe(anchors_for(settings, names))
    total = 2 * len(set(names).intersection(baseline.TIMED_TASKS)) * anchor['executions']
    print(f'{baseline.ANCHOR:24s} executions {total:6d} (before and after each selected timing task)')
    for name in names:
        plan = workloads.expand(settings, name, screen_data)
        info = workloads.describe(plan)
        note = ''
        if name in ('q1-grid-consistency', 'q3-batch-consistency') and not screen_data.get('scenes'):
            note = '  (no current screening record: run `screen` first)'
        if name == Q5:
            if Q4 in names:
                note = '  (select Prefix and Sparse after this Q4 run; upper-bound count incl. prefix-scattered)'
            else:
                recommendation = current_q4_recommendation(ctx)
                missing = missing_q5_parameters(recommendation, settings)
                if missing:
                    note = f'  (needs current Q4: {", ".join(missing)})'
                else:
                    plan = workloads.expand(settings, name, screen_data, q5_parameters=recommendation)
                    info = workloads.describe(plan)
                    p_cont = recommendation['prefix_cache_bytes'] >> 20
                    p_scat = recommendation.get('prefix_scattered_cache_bytes')
                    if p_scat is None:
                        scat_txt = ''
                    elif p_scat == recommendation['prefix_cache_bytes']:
                        scat_txt = f' / scattered {p_scat >> 20} MiB [dedup vs continuous]'
                    elif p_scat == 0:
                        scat_txt = ' / scattered 0 MiB [dedup vs prefix-0]'
                    else:
                        scat_txt = f' / scattered {p_scat >> 20} MiB'
                    note = f'  (Q4 selects {p_cont} MiB{scat_txt} / stride {recommendation["sparse_stride"]})'
        if name == Q5B:
            if Q4 in names:
                note = '  (select continuous Prefix and Sparse after this Q4 run; upper-bound count incl. prefix-q4)'
            else:
                recommendation = current_q4_recommendation(ctx)
                missing = missing_q5b_parameters(recommendation)
                if missing:
                    note = f'  (needs current Q4: {", ".join(missing)})'
                else:
                    q5b_rec = q5b_recommendation_slice(recommendation)
                    plan = workloads.expand(settings, name, screen_data, q5_parameters=q5b_rec)
                    info = workloads.describe(plan)
                    tight = settings['tasks'][Q5B]['tight_prefix_mib']
                    p_cont = q5b_rec['prefix_cache_bytes'] >> 20
                    if q5b_rec['prefix_cache_bytes'] == (tight << 20):
                        dedup_txt = f' [dedup vs tight {tight} MiB]'
                    elif q5b_rec['prefix_cache_bytes'] == 0:
                        dedup_txt = ' [dedup vs prefix-0]'
                    else:
                        dedup_txt = f' + tight {tight} MiB'
                    note = f'  (Q4 selects {p_cont} MiB{dedup_txt} / stride {q5b_rec["sparse_stride"]})'
        if name == Q5C:
            if Q4 in names:
                note = '  (select continuous Prefix and Sparse after this Q4 run; upper-bound count incl. prefix-q4)'
            else:
                recommendation = current_q4_recommendation(ctx)
                missing = missing_q5c_parameters(recommendation)
                if missing:
                    note = f'  (needs current Q4: {", ".join(missing)})'
                else:
                    q5c_rec = q5c_recommendation_slice(recommendation)
                    plan = workloads.expand(settings, name, screen_data, q5_parameters=q5c_rec)
                    info = workloads.describe(plan)
                    tight = settings['tasks'][Q5C]['tight_prefix_mib']
                    ample = settings['tasks'][Q5C]['ample_prefix_mib']
                    p_cont = q5c_rec['prefix_cache_bytes'] >> 20
                    if q5c_rec['prefix_cache_bytes'] == (tight << 20):
                        dedup_txt = f' [dedup vs tight {tight} MiB]'
                    elif q5c_rec['prefix_cache_bytes'] == (ample << 20):
                        dedup_txt = f' [dedup vs ample {ample} MiB]'
                    elif q5c_rec['prefix_cache_bytes'] == 0:
                        dedup_txt = ' [dedup vs prefix-0]'
                    else:
                        dedup_txt = f' + tight {tight} / ample {ample} MiB'
                    note = f'  (Q4 selects {p_cont} MiB{dedup_txt} / stride {q5c_rec["sparse_stride"]})'
        print(f'{name:24s} workloads {info["workloads"]:4d}  units {info["units"]:5d}  executions {info["executions"]:6d}{note}')
        total += info['executions']
    print(f'total SWIFT-side executions {total}')
    return 0


def cmd_baseline(settings: dict, tasks: list[str] | None, rerun: bool, rebuild: bool, progress_path: Path | None) -> int:
    allowed = set(baseline.TIMED_TASKS).intersection(settings['tasks'])
    if tasks and set(tasks) - allowed:
        raise SystemExit(f'baseline --task must select from {sorted(allowed)}')
    ctx = make_context(settings, rebuild=rebuild, swift=False)
    log = lambda m: print(m, flush=True)                         # noqa: E731
    progress = Progress(progress_file(settings, progress_path), settings['profile'], log=log)
    ctx.progress = progress
    timed = [t for t in baseline.TIMED_TASKS if t in settings['tasks'] and (not tasks or t in tasks)]
    bctx = baseline.baseline_context(ctx, settings)
    plans = {t: baseline.timing_plan(settings, t) for t in timed}
    for t in timed:
        baseline.prune_timing(bctx, t, plans[t], rerun=rerun)
        records = read_records(bctx, t)
        progress.add_task(t, plans[t], finished_blocks(records, plans[t]), records)
    state = baseline.run_refs(ctx, settings, rerun=rerun and not tasks, log=log)
    log(f'[baseline] references: ' + ', '.join(f'{k} {v}' for k, v in state.items()))
    failed = 0
    for t in timed:
        started = time.monotonic()
        failed += run_plan(bctx, t, plans[t], resume=True, log=log, unit_runner=baseline.run_official)['failed']
        log(f'[baseline] {t} finished in {time.monotonic() - started:.0f} s')
    write_metadata(baseline.root(settings) / 'machine.json',
                   {**ctx.machine, 'observed_utc': datetime.now(timezone.utc).isoformat()})
    progress._flush(force=True)
    log('finished: ' + progress.summary_line())
    return 1 if failed or state['failed'] else 0


def _required_refs(settings: dict, names: list[str], screen_data: dict | None) -> list:
    items = []
    for name in names:
        if name in OFFICIAL_REF_TASKS:
            items += [w for w, _ in workloads.expand(settings, name, screen_data) if w.official_comparable]
    if screen_data is None:
        items += [w for p in screen.probes(settings) for w in p['workloads'] if w.official_comparable]
    return items


def _refuse_without_baseline(ctx: Context, settings: dict, items: list, *, screening=False) -> bool:
    problems = baseline.require(settings, items, ctx.bellhop_meta, ctx.baseline, allow_failed=screening) if items else []
    for p in problems:
        print(f'baseline not ready: {p}; run `make baseline` first', flush=True)
    return bool(problems)


def cmd_screen(settings: dict, rebuild: bool, progress_path: Path | None) -> int:
    ctx = make_context(settings, rebuild=rebuild)
    if _refuse_without_baseline(ctx, settings, _required_refs(settings, [], None), screening=True):
        return 2
    ctx.progress = Progress(progress_file(settings, progress_path), settings['profile'], log=lambda m: print(m, flush=True))
    result = screen.screen(ctx, log=lambda m: print(m, flush=True))
    cells = [c for s0 in result['scenes'].values() for c in s0['combos'].values()]
    print('screening done: admitted cells '
          f'grid {sum(1 for c in cells if c.get("grid"))}/{len(cells)} '
          f'(range {sum(1 for c in cells if c.get("grid_range"))}/{len(cells)}), '
          f'batch {sum(1 for c in cells if c.get("batch"))}/{len(cells)}')
    return 0


def cmd_run(settings: dict, tasks: list[str] | None, resume: bool, rebuild: bool, progress_path: Path | None) -> int:
    ctx = make_context(settings, rebuild=rebuild)
    screen_data = _load_screen(ctx)
    names = selected(settings, tasks)
    recommendation = {}
    q4_consumers = (Q5, Q5B, Q5C)
    if any(t in names for t in q4_consumers) and Q4 not in names:
        recommendation = current_q4_recommendation(ctx)
        if Q5 in names and (missing := missing_q5_parameters(recommendation, settings)):
            print(f'Q5 needs current Q4 recommendations for {", ".join(missing)}; run this profile with TASK="{Q4} {Q5}"')
            return 2
        if Q5B in names and (missing := missing_q5b_parameters(recommendation)):
            print(f'Q5b needs current Q4 recommendations for {", ".join(missing)}; run this profile with TASK="{Q4} {Q5B}"')
            return 2
        if Q5C in names and (missing := missing_q5c_parameters(recommendation)):
            print(f'Q5c needs current Q4 recommendations for {", ".join(missing)}; run this profile with TASK="{Q4} {Q5C}"')
            return 2
    if set(names).intersection(('q1-grid-consistency', 'q3-batch-consistency')) and not screen_data.get('scenes'):
        print('Q1/Q3 need current screening; prepare the profile baseline and run make screen')
        return 2
    if _refuse_without_baseline(ctx, settings, _required_refs(settings, names, screen_data)):
        return 2
    plans = {name: workloads.expand(settings, name, screen_data) for name in names}
    anchor = anchors_for(settings, names)
    bctx = baseline.baseline_context(ctx, settings)
    timed = [t for t in names if t in baseline.TIMED_TASKS]
    needed = {t: baseline.timing_plan(settings, t) for t in timed}
    if anchor and baseline.TIMED_TASKS[0] not in needed:
        needed[baseline.TIMED_TASKS[0]] = anchor_baselines(settings, anchor)
    for task, plan in needed.items():
        _, missing = baseline.timing_records(bctx, task, plan)
        if missing:
            print(f'baseline timing not ready: {task}, {len(missing)} units, e.g. {missing[0]}; run make baseline TASK={task}')
            return 2
    log = lambda m: print(m, flush=True)                         # noqa: E731
    progress = Progress(progress_file(settings, progress_path), settings['profile'], log=log)
    ctx.progress = progress
    actx = replace(ctx, work=ctx.work / baseline.ANCHOR)

    def run_anchor(task, phase, session):
        name = anchor_name(task, phase)
        return run_plan(actx, name, anchor, resume=False, append=True, measurement_session=session, log=log,
                        unit_runner=partial(baseline.run_official, source=baseline.ANCHOR))['failed']

    previous = {name: current_swift_records(ctx, name, plan, resume=True) if resume and name not in q4_consumers else []
                for name, plan in plans.items()}
    for name, plan in plans.items():
        if anchor and name in timed:
            progress.add_task(anchor_name(name, 'before'), anchor)
        records = previous[name]
        progress.add_task(name, plan, finished_blocks(records, plan), records)
        if anchor and name in timed:
            progress.add_task(anchor_name(name, 'after'), anchor)
    failed = 0
    for name, plan in plans.items():
        records = previous[name]
        effective_rec = recommendation
        if name == Q5:
            if missing := missing_q5_parameters(recommendation, settings):
                print(f'Q5 cannot start: current Q4 lacks {", ".join(missing)}. Check the Q4 records.', flush=True)
                return 2
            plan = workloads.expand(settings, Q5, screen_data, q5_parameters=recommendation)
            if resume:
                records = current_swift_records(ctx, Q5, plan, resume=True, q5_parameters=recommendation)
            progress.add_task(Q5, plan, finished_blocks(records, plan), records)
            p_cont = recommendation['prefix_cache_bytes'] >> 20
            p_scat = recommendation.get('prefix_scattered_cache_bytes')
            if p_scat is None:
                scat_msg = ''
            elif p_scat == recommendation['prefix_cache_bytes']:
                scat_msg = f', scattered Prefix {p_scat >> 20} MiB (deduplicated vs continuous)'
            elif p_scat == 0:
                scat_msg = ', scattered Prefix 0 MiB (deduplicated vs prefix-0)'
            else:
                scat_msg = f', scattered Prefix {p_scat >> 20} MiB'
            log(f'[Q5] {settings["profile"]} Q4 selected continuous Prefix {p_cont} MiB{scat_msg} '
                f'and Sparse stride {recommendation["sparse_stride"]}. Retained {len(records)} prior records.')
        elif name == Q5B:
            if missing := missing_q5b_parameters(recommendation):
                print(f'Q5b cannot start: current Q4 lacks {", ".join(missing)}. Check the Q4 records.', flush=True)
                return 2
            effective_rec = q5b_recommendation_slice(recommendation)
            plan = workloads.expand(settings, Q5B, screen_data, q5_parameters=effective_rec)
            if resume:
                records = current_swift_records(ctx, Q5B, plan, resume=True, q5_parameters=effective_rec)
            progress.add_task(Q5B, plan, finished_blocks(records, plan), records)
            tight = settings['tasks'][Q5B]['tight_prefix_mib']
            p_cont = effective_rec['prefix_cache_bytes'] >> 20
            if effective_rec['prefix_cache_bytes'] == (tight << 20):
                dedup_msg = f' (deduplicated vs tight {tight} MiB)'
            elif effective_rec['prefix_cache_bytes'] == 0:
                dedup_msg = ' (deduplicated vs prefix-0)'
            else:
                dedup_msg = f' + tight {tight} MiB'
            log(f'[Q5b] {settings["profile"]} Q4 selected continuous Prefix {p_cont} MiB{dedup_msg} '
                f'and Sparse stride {effective_rec["sparse_stride"]}. Retained {len(records)} prior records.')
        elif name == Q5C:
            if missing := missing_q5c_parameters(recommendation):
                print(f'Q5c cannot start: current Q4 lacks {", ".join(missing)}. Check the Q4 records.', flush=True)
                return 2
            effective_rec = q5c_recommendation_slice(recommendation)
            plan = workloads.expand(settings, Q5C, screen_data, q5_parameters=effective_rec)
            if resume:
                records = current_swift_records(ctx, Q5C, plan, resume=True, q5_parameters=effective_rec)
            progress.add_task(Q5C, plan, finished_blocks(records, plan), records)
            tight = settings['tasks'][Q5C]['tight_prefix_mib']
            ample = settings['tasks'][Q5C]['ample_prefix_mib']
            p_cont = effective_rec['prefix_cache_bytes'] >> 20
            if effective_rec['prefix_cache_bytes'] == (tight << 20):
                dedup_msg = f' (deduplicated vs tight {tight} MiB)'
            elif effective_rec['prefix_cache_bytes'] == (ample << 20):
                dedup_msg = f' (deduplicated vs ample {ample} MiB)'
            elif effective_rec['prefix_cache_bytes'] == 0:
                dedup_msg = ' (deduplicated vs prefix-0)'
            else:
                dedup_msg = f' + tight {tight} / ample {ample} MiB'
            log(f'[Q5c] {settings["profile"]} Q4 selected continuous Prefix {p_cont} MiB{dedup_msg} '
                f'and Sparse stride {effective_rec["sparse_stride"]}. Retained {len(records)} prior records.')
        print(f'[{name}] {workloads.describe(plan)}', flush=True)
        started = time.monotonic()
        replace_records(ctx, name, records)
        session = datetime.now(timezone.utc).isoformat()
        metadata = {'observed_utc': session, 'machine': ctx.machine, 'conditions': run_conditions(ctx, name, effective_rec)}
        if name in q4_consumers:
            metadata['q4_recommendation'] = effective_rec
        write_metadata(ctx.records / f'{name}.machine.json', metadata)
        if anchor and name in timed:
            (ctx.records / f'{baseline.ANCHOR}.jsonl').unlink(missing_ok=True)
            retained = {r.get('measurement_session') for r in records if r['kind'] == 'unit'}
            for phase in ('before', 'after'):
                key = anchor_name(name, phase)
                replace_records(ctx, key, [r for r in read_records(ctx, key) if r.get('measurement_session') in retained])
            failed += run_anchor(name, 'before', session)
        failed += run_plan(ctx, name, plan, resume=resume, log=log, measurement_session=session)['failed']
        if anchor and name in timed:
            failed += run_anchor(name, 'after', session)
        print(f'[{name}] finished in {time.monotonic() - started:.0f} s', flush=True)
        if name == Q4:
            recommendation = current_q4_recommendation(ctx)
            log(f'[Q4] global recommendation: {json.dumps(recommendation)}')
            if (Q5 in names or not (Q5B in names or Q5C in names)) and missing_q5_parameters(recommendation, settings):
                failed += 1
            elif Q5 not in names and (Q5B in names or Q5C in names) and missing_q5b_parameters(recommendation):
                failed += 1
    progress._flush(force=True)
    print('finished: ' + progress.summary_line(), flush=True)
    return 1 if failed else 0


def cmd_export(settings: dict, tasks: list[str] | None) -> int:
    base = config.base_dir(settings)
    results = base / 'results'
    ctx = make_context(settings, export_only=True)
    bctx = baseline.baseline_context(ctx, settings)
    requested = [t for t in (tasks or []) if t != baseline.ANCHOR]
    names = selected(settings, requested) if requested or not tasks else []
    screen_data = _load_screen(ctx)
    timed = [t for t in names if t in baseline.TIMED_TASKS]
    anchor_requested = bool(timed or (tasks and baseline.ANCHOR in tasks))
    anchor_tasks = [t for t in baseline.TIMED_TASKS if t in settings['tasks']] if anchor_requested else []
    if not tasks:
        for subdir in ('data', 'tables'):
            if (results / subdir).is_dir():
                shutil.rmtree(results / subdir)
    failed = False
    q4_recommendation = None
    baseline_machine = baseline.root(settings) / 'machine.json'
    if baseline_machine.is_file():
        write_metadata(results / 'data/baseline-machine.json', json.loads(baseline_machine.read_text()))
    else:
        (results / 'data/baseline-machine.json').unlink(missing_ok=True)
    for name in names:
        for old in (results / 'data' / f'{name}.json', results / 'tables' / f'{name}.csv'):
            old.unlink(missing_ok=True)
        if name == 'q4-batch-parameters':
            (results / 'tables/q4-recommendation.csv').unlink(missing_ok=True)
        provenance = task_metadata(ctx, name)
        measured_params = (recorded_q5_parameters(provenance) if name == Q5
                           else recorded_q5b_parameters(provenance) if name in (Q5B, Q5C) else None)
        plan = workloads.expand(settings, name, screen_data, q5_parameters=measured_params)
        records = current_swift_records(ctx, name, plan, q5_parameters=measured_params)
        unfinished = unfinished_units(records, plan)
        if not records:
            print(f'no current SWIFT records for {name}; run make run TASK={name}')
            failed = True
        official, missing = baseline.timing_records(bctx, name, baseline.timing_plan(settings, name)) if name in timed else ([], [])
        machine_path = ctx.records / f'{name}.machine.json'
        if name in timed and records and provenance.get('machine', {}).get('bellhop') != ctx.bellhop_meta:
            print(f'{name}: the official build differs from the build used for the numerical checks')
            missing = sorted(set(missing) | {r['uid'] for r in official})
            official = []
        try:
            if name in (Q5, Q5B, Q5C) and q4_recommendation is None:
                q4_recommendation = current_q4_recommendation(ctx)
            classes = {w.wid: w.pattern_class for w, _ in plan} if name == Q4 else None
            beams = {w.wid: w.beam for w, _ in plan} if name == Q4 else None
            data = export.export_task(name, records, results, official, spec=settings['tasks'][name],
                                      expected_workloads=[w.wid for w, _ in plan], missing_official=missing, missing_swift=unfinished,
                                      q4_recommendation=q4_recommendation, measured_params=measured_params,
                                      workload_classes=classes, workload_beams=beams)
            if name == Q4:
                q4_recommendation = data['global_recommendation']
            if name == Q5 and records and (missing_q5_parameters(q4_recommendation, settings)
                                           or False in data['parameter_check']['matches'].values()):
                print('Q5 measurements retained; current Q4 recommendations are missing or differ from the measured parameters')
                failed = True
            if name in (Q5B, Q5C) and records and (missing_q5b_parameters(q4_recommendation)
                                                   or False in data['parameter_check']['matches'].values()):
                print(f'{name} measurements retained; current Q4 recommendations are missing or differ from the measured parameters')
                failed = True
        except Exception as error:
            print(f'EXPORT FAILED for {name}: {type(error).__name__}: {error}')
            failed = True
            continue
        if records and provenance:
            write_metadata(results / 'data' / machine_path.name, provenance)
        elif not records:
            (results / 'data' / machine_path.name).unlink(missing_ok=True)
        if missing:
            print(f'{name}: missing complete official timing for {len(missing)} units; SWIFT measurements exported')
            failed = True
        if unfinished:
            print(f'{name}: {len(unfinished)} SWIFT units unfinished; measured blocks exported')
            failed = True
        print(f'exported {name}: {len(records)} SWIFT records')
    if anchor_tasks:
        anchor = baseline.anchor_plan(settings)
        ap = anchor_baselines(settings, anchor)
        source = baseline.TIMED_TASKS[0]
        refs, missing = baseline.timing_records(bctx, source, ap)
        rows = []
        expected = {u.uid: u for _, units in anchor for u in units}
        for t in anchor_tasks:
            provenance = task_metadata(ctx, t)
            measured_params = (recorded_q5_parameters(provenance) if t == Q5
                               else recorded_q5c_parameters(provenance) if t == Q5C else None)
            current = (provenance.get('conditions') == run_conditions(ctx, t, measured_params)
                       and provenance.get('machine', {}).get('bellhop') == ctx.bellhop_meta)
            for phase in ('before', 'after'):
                records = read_records(ctx, anchor_name(t, phase)) if current else []
                records = [r for r in records if (u := expected.get(r['uid'])) and r['block'] < u.warmups + u.repeats
                           and r['warmup'] == (r['block'] < u.warmups)]
                rows.extend(dict(r, phase=phase, anchor_task=t) for r in records)
                done = finished_blocks([r for r in records if r.get('measurement_session') == provenance.get('observed_utc')], anchor)
                if ((t in names or tasks and baseline.ANCHOR in tasks and current)
                        and any((u.uid, b) not in done for u in expected.values() for b in range(u.warmups + u.repeats))):
                    print(f'{t}: incomplete {phase} anchor')
                    failed = True
        export.export_task(baseline.ANCHOR, rows, results, refs, missing_official=missing)
        failed |= bool(missing) or (bool(expected) and not rows)
    screen_export = results / 'data/s0-screening.json'
    if screen_data.get('scenes'):
        write_metadata(screen_export, screen_data)
    else:
        screen_export.unlink(missing_ok=True)
    return 4 if failed else 0      # exit 4 when any task has missing data or failed checks


def cmd_diagnose(settings: dict, ident: str | None) -> int:
    from swift_evidence import diagnose
    if ident not in diagnose.IDS:
        raise SystemExit(f'diagnose needs --id from {diagnose.IDS}')
    ctx = make_context(settings)
    if not ctx.bellhop_meta:
        print('baseline not ready: the official build metadata is missing; run make baseline first')
        return 2
    return diagnose.run(ctx, ident, log=lambda m: print(m, flush=True))


def cmd_q6(settings: dict, ident: str | None, *, resume: bool, rebuild: bool, export_only: bool, show_plan: bool,
           progress_path: Path | None) -> int:
    """Q6 control and analysis subtasks (swift_evidence/q6): one subtask per call, run and export; ``--plan`` only counts."""
    from swift_evidence import q6
    q6.validate_all(settings)
    log = lambda m: print(m, flush=True)                         # noqa: E731
    if show_plan:
        for name in ([q6.common.resolve_id(ident)] if ident else q6.configured(settings)):
            print(f'{name:24s} {json.dumps(q6.describe(settings, name))}')
        return 0
    if not ident:
        raise SystemExit(f'q6 needs --id from {", ".join(q6.common.SHORT)}')
    name = q6.common.resolve_id(ident)
    solvers = name in q6.NEEDS_SOLVERS and not export_only
    ctx = make_context(settings, rebuild=rebuild) if solvers else make_context(settings, export_only=True)
    if solvers and not ctx.bellhop_meta:
        print('baseline not ready: the official build metadata is missing; run make baseline first')
        return 2
    if solvers:
        ctx.progress = Progress(progress_file(settings, progress_path), settings['profile'], log=log)
    status = q6.execute(ctx, name, resume=resume, export_only=export_only, log=log)
    if ctx.progress:
        ctx.progress._flush(force=True)
        log('finished: ' + ctx.progress.summary_line())
    return status


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True, type=Path)
    ap.add_argument('--profile', choices=config.PROFILES, default='full')
    ap.add_argument('command', choices=('plan', 'baseline', 'screen', 'run', 'export', 'diagnose', 'q6'))
    ap.add_argument('--id', help='diagnose: volatt-arrivals, wedge-arrivals, prefix-cache or range-budget; '
                                 'q6: q6a ... q6g, q6x (or the full subtask id)')
    ap.add_argument('--export-only', action='store_true', help='q6: export the current records without running')
    ap.add_argument('--plan', action='store_true', help='q6: print the planned executions and stop')
    ap.add_argument('--task', action='append', default=[])
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--rebuild', action='store_true')
    ap.add_argument('--rerun', action='store_true', help='baseline: force selected timing; without --task also force all references')
    ap.add_argument('--progress', type=Path, help='where to write progress.json / progress.txt (default: <root>/latest/<profile>/)')
    args = ap.parse_args()
    settings = config.load(args.config, args.profile)
    if args.command == 'plan':
        return cmd_plan(settings, args.task)
    if args.command == 'baseline':
        return cmd_baseline(settings, args.task, args.rerun, args.rebuild, args.progress)
    if args.command == 'screen':
        return cmd_screen(settings, args.rebuild, args.progress)
    if args.command == 'run':
        return cmd_run(settings, args.task, args.resume, args.rebuild, args.progress)
    if args.command == 'diagnose':
        return cmd_diagnose(settings, args.id)
    if args.command == 'q6':
        return cmd_q6(settings, args.id, resume=args.resume, rebuild=args.rebuild, export_only=args.export_only,
                      show_plan=args.plan, progress_path=args.progress)
    return cmd_export(settings, args.task)


if __name__ == '__main__':
    raise SystemExit(main())
