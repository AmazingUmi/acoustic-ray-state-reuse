"""Standalone diagnostics (volatt-arrivals, wedge-arrivals, prefix-cache, range-budget).

    volatt-arrivals  volatt A arrival counts: do the arrivals SWIFT lacks equal the official arrivals with a negative real delay?
    wedge-arrivals   wedge A in Batch: the arrivals of the probe cells that differ from the official, next to Grid's
    prefix-cache     Prefix cache cost: perf counters of Batch sessions at cache budgets below the working set
    range-budget     Grid reuse(range): projection budget and worker count against phase timings (Q2 parallel inputs)

Each diagnostic writes ``<root>/latest/<profile>/diagnostics/<id>/`` (summary.json, CSV tables, records); SWIFT runs
use ``work/`` below it, so the task records, work directories and exports of the formal run are not touched. Official
products are read from the baseline. Nothing here changes a gate, a record of Q1-Q5 or an export.
"""
from __future__ import annotations

import csv
import json
import math
import random
import shutil
import statistics
import subprocess
from dataclasses import replace
from pathlib import Path

from . import baseline, compare, config, executor, procs, screen, workloads
from .workloads import Unit, Workload

IDS = ('volatt-arrivals', 'wedge-arrivals', 'prefix-cache', 'range-budget')
VOLATT_SCENES = ('volatt-thorp', 'volatt-fg')
WEDGE_SCENE = 'wedge'
PREFIX_CACHE_WORKLOADS = ('deep-munk-sail-C-hat', 'shallow-waveguide-sail-C-hat')
PREFIX_CACHE_LEVELS_MIB = (0, 8, 16, 64, 1024)
PREFIX_CACHE_WORKERS = (8, 1)
PREFIX_CACHE_WARMUPS, PREFIX_CACHE_REPEATS = 1, 3
PERF_EVENTS = ('task-clock', 'page-faults', 'minor-faults', 'major-faults', 'cycles', 'instructions',
               'LLC-loads', 'LLC-load-misses', 'dTLB-loads', 'dTLB-load-misses', 'context-switches', 'cpu-migrations')
RANGE_BUDGET_WORKLOADS = ('parallel-deep-munk-C-hat', 'parallel-deep-munk-C-gaussian',
                          'parallel-shallow-waveguide-C-hat', 'parallel-shallow-waveguide-C-gaussian')
RANGE_BUDGET_SETTINGS = tuple([(8, gib) for gib in (1, 4, 12)] + [(workers, 4) for workers in (1, 2)])   # (workers, budget GiB)
RANGE_BUDGET_WARMUPS, RANGE_BUDGET_REPEATS = 1, 3
ARR_FIELDS = ('amplitude', 'phase_deg', 'delay_real_s', 'delay_imag_s', 'source_angle_deg', 'receiver_angle_deg',
              'top_bounces', 'bottom_bounces')


def root(settings: dict, ident: str) -> Path:
    return config.base_dir(settings) / 'diagnostics' / ident


# --------------------------------------------------------------- pure helpers ----


def write_arr(path: Path, header: dict, sources: list[list[list[list[float]]]]) -> None:
    """ASCII ARR in the layout ``bellhop_parity.parse_arr`` reads; ``repr`` keeps every parsed value exact."""
    lines = ["'2D'", repr(header['freq'])]
    for axis in ('sd', 'rd', 'rr'):
        lines += [str(len(header[axis])), ' '.join(repr(v) for v in header[axis])]
    for cells in sources:
        lines.append(str(max((len(c) for c in cells), default=0)))
        for rows in cells:
            lines.append(str(len(rows)))
            lines += [' '.join(repr(float(v)) for v in row) for row in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n')


def without_negative_delays(sources):
    return [[[r for r in rows if not r[2] < 0] for rows in cells] for cells in sources]


def negative_delay_cells(cells: list[dict]) -> dict:
    """Test the negative-delay hypothesis on per-cell counts: ``official``, ``swift``, ``official_negative``, ``swift_negative``."""
    mismatch = [c for c in cells if c['official'] != c['swift']]
    explained = [c for c in mismatch if c['official'] - c['swift'] == c['official_negative'] and c['swift_negative'] == 0]
    hidden = [c for c in cells if c['official'] == c['swift'] and c['official_negative']]
    return {'cells': len(cells), 'mismatch_cells': len(mismatch), 'explained_cells': len(explained),
            'unexplained_cells': len(mismatch) - len(explained),
            'equal_count_cells_with_official_negative': len(hidden),
            'official_arrivals': sum(c['official'] for c in cells), 'swift_arrivals': sum(c['swift'] for c in cells),
            'official_negative_arrivals': sum(c['official_negative'] for c in cells),
            'swift_negative_arrivals': sum(c['swift_negative'] for c in cells),
            'hypothesis_holds': bool(mismatch) and len(explained) == len(mismatch) and not hidden}


def pair_arrivals(reference: list[list[float]], other: list[list[float]], *, delay_rel: float = 1e-6,
                  angle_deg: float = 1e-3) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Greedy one-to-one pairing by bounce counts, launch angle and delay. Returns pairs and the unpaired indices."""
    free = set(range(len(other)))
    pairs, missing = [], []
    for i, r in enumerate(reference):
        best, score = None, math.inf
        for j in free:
            s = other[j]
            if (r[6], r[7]) != (s[6], s[7]):
                continue
            dt = abs(r[2] - s[2]) / max(abs(r[2]), 1e-30)
            da = abs(r[4] - s[4])
            if dt <= delay_rel and da <= angle_deg and dt + da < score:
                best, score = j, dt + da
        if best is None:
            missing.append(i)
        else:
            pairs.append((i, best))
            free.discard(best)
    return pairs, missing, sorted(free)


def parse_perf_csv(text: str) -> dict:
    """``perf stat -x ,`` output: event -> {value, unit, running_pct}; ``<not counted>`` gives None."""
    out = {}
    for line in text.splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        parts = line.split(',')
        if len(parts) < 3:
            continue
        name = parts[2].split(':')[0]
        try:
            value = float(parts[0])
        except ValueError:
            value = None
        try:
            pct = float(parts[4]) if len(parts) > 4 and parts[4] else None
        except ValueError:
            pct = None
        out[name] = {'value': value, 'unit': parts[1], 'running_pct': pct}
    return out


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=1) + '\n')
    tmp.replace(path)


# ------------------------------------------------------------------ running ----


def _run_swift(ctx, w: Workload, method: str, workers: int = 1, params: dict | None = None,
               argv_prefix: list[str] | None = None, fresh: bool = True, uid: str | None = None,
               argv_suffix: list[str] | None = None, strict: bool = True) -> tuple[Path, dict]:
    u = Unit(uid or f'{w.wid}:{method}:w{workers}', w.task, w.wid, method, workers, params=params or {})
    d = executor.swift_dir(ctx, w, u)
    if fresh:
        shutil.rmtree(d, ignore_errors=True)
        executor.write_swift_inputs(w, d)
    else:
        executor.clear_products(d)
    ini = d / ('grid.ini' if w.kind == 'grid' else 'batch.ini')
    argv = [*(argv_prefix or []), *executor.swift_argv(ctx, w, u, ini), *(argv_suffix or [])]
    out = procs.measure(argv, cwd=d, log=d / 'run.log', cpus=ctx.cpus[:workers], **ctx.limits())
    if out['status'] != 'PASS' and strict:
        raise RuntimeError(f'{u.uid}: {out["error"]}')
    return d, out


def _require_refs(ctx, w: Workload) -> None:
    status = baseline.ref_status(ctx.baseline, w, ctx.bellhop_meta)
    if not status['ok']:
        raise RuntimeError(f'official reference of {w.wid} not ready: {status["problem"]}')


def _batch_rows(data: dict, c: int) -> list[list[float]]:
    off = data['arrivals/offsets']
    rows = []
    for i in range(int(off[c]), int(off[c + 1])):
        rows.append([float(data['arrivals/amplitude'][i]), math.degrees(float(data['arrivals/phase_rad'][i])),
                     float(data['arrivals/delay_real_s'][i]), math.nan, float(data['arrivals/source_angle_deg'][i]),
                     float(data['arrivals/receiver_angle_deg'][i]), int(data['arrivals/top_bounces'][i]),
                     int(data['arrivals/bottom_bounces'][i])])
    return rows


def _find(values, x, tol):
    for i, v in enumerate(values):
        if abs(float(v) - x) <= tol:
            return i
    return None


def grid_cells(parity, official_files: list[Path], swift_files: list[Path], frequencies: list[int]):
    """(cell, official rows, SWIFT rows) of every frequency, source and receiver of a Grid ARR product."""
    for f, o, s in zip(frequencies, official_files, swift_files, strict=True):
        header, official = compare.parse_arr_multi(parity, o)
        _, swift = compare.parse_arr_multi(parity, s)
        nrr = len(header['rr'])
        for isrc, (oc, sc) in enumerate(zip(official, swift, strict=True)):
            for i, (a, b) in enumerate(zip(oc, sc, strict=True)):
                cell = {'frequency_hz': f, 'source': isrc, 'range_m': header['rr'][i % nrr],
                        'depth_m': header['rd'][i // nrr]}
                yield cell, a, b


def batch_cells(parity, data: dict, targets, frequencies, official_files: list[Path]):
    """(cell, official rows, Batch rows) of every frequency, element and target, located as ``compare_batch_arr``."""
    nf, ne = len(frequencies), int(data['axes/element_depth_m'].size)
    for jf, path in enumerate(official_files):
        header, sources = compare.parse_arr_multi(parity, path)
        for ie, cells in enumerate(sources):
            for w, (r, z) in enumerate(targets):
                iz = _find([compare.f32(v) for v in header['rd']], compare.f32(z), 0.0)
                ir = _find(header['rr'], r, 1e-3)
                cell = {'frequency_hz': frequencies[jf], 'source': ie, 'range_m': r, 'depth_m': z, 'target': w}
                yield cell, cells[iz * len(header['rr']) + ir], _batch_rows(data, (w * nf + jf) * ne + ie)


def _filtered_official(parity, official_files: list[Path], into: Path) -> list[Path]:
    """Copies of the official ARR files with the negative-real-delay arrivals removed (for the adjusted check)."""
    out = []
    for path in official_files:
        header, cells = compare.parse_arr_multi(parity, path)
        target = into / path.parent.name / path.name
        write_arr(target, header, without_negative_delays(cells))
        out.append(target)
    return out


# ---------------------------------------------------------- volatt-arrivals ----


def volatt_arrivals(ctx, log=print) -> dict:
    settings = ctx.settings
    parity, bp = ctx.parity, ctx.batch_parity
    out = root(settings, 'volatt-arrivals')
    plans = {name: {w.wid: w for w, _ in workloads.expand(settings, name, workloads.ADMIT_ALL)}
             for name in ('q1-grid-consistency', 'q3-batch-consistency')}
    summary, negatives, mismatches = {}, [], []
    for name, family in (('q1-grid-consistency', 'grid'), ('q3-batch-consistency', 'batch')):
        for sid in VOLATT_SCENES:
            for beam in ('gaussian', 'hat'):
                w = plans[name][f'{sid}-A-{beam}']
                _require_refs(ctx, w)
                official = baseline.ref_files(ctx.baseline, w)
                method = 'nonreuse' if family == 'grid' else 'prefix'
                log(f'[volatt-arrivals] {name} {w.wid}: {method}')
                d, run = _run_swift(ctx, w, method)
                if family == 'grid':
                    swift = compare.grid_arr_files(d, w.frequencies)
                    cells = grid_cells(parity, official, swift, w.frequencies)
                else:
                    data = compare.read_single_batch(bp, d / 'out.h5', 'A', (len(w.points), len(w.frequencies),
                                                                               len(w.elements_m)))
                    cells = batch_cells(parity, data, w.points, w.frequencies, official)
                counts = []
                for cell, a, b in cells:
                    peak = max((abs(r[0]) for r in a), default=0.0)
                    row = {**cell, 'official': len(a), 'swift': len(b),
                           'official_negative': sum(r[2] < 0 for r in a), 'swift_negative': sum(r[2] < 0 for r in b)}
                    counts.append(row)
                    if row['official'] != row['swift']:
                        mismatches.append({'task': name, 'workload': w.wid, **row})
                    for r in a:
                        if r[2] < 0:
                            negatives.append({'task': name, 'workload': w.wid, **cell,
                                              **dict(zip(ARR_FIELDS, r)), 'amplitude_over_cell_peak':
                                              abs(r[0]) / peak if peak else None})
                result = negative_delay_cells(counts)
                filtered = _filtered_official(parity, official, out / 'adjusted' / name / w.wid)
                if family == 'grid':
                    original = compare.compare_grid_arr(parity, official, swift, w.frequencies)
                    adjusted = compare.compare_grid_arr(parity, filtered, swift, w.frequencies)
                else:
                    original = compare.compare_batch_arr(parity, data, w.points, w.frequencies, official)
                    adjusted = compare.compare_batch_arr(parity, data, w.points, w.frequencies, filtered)
                strip = lambda c: {k: v for k, v in c.items() if k != 'frequencies'}      # noqa: E731
                result.update(original=strip(original), original_violations=compare.gate(family, 'A', original, ctx.gates),
                              adjusted=strip(adjusted), adjusted_violations=compare.gate(family, 'A', adjusted, ctx.gates),
                              swift_wall_s=run['wall_s'], frequencies_hz=w.frequencies, n_rays=w.n_rays)
                summary[f'{name}/{w.wid}'] = result
                log(f'[volatt-arrivals]   mismatch {result["mismatch_cells"]}, explained {result["explained_cells"]}, '
                    f'official negative {result["official_negative_arrivals"]}, adjusted violations '
                    f'{result["adjusted_violations"]}')
                shutil.rmtree(d, ignore_errors=True)
    shutil.rmtree(out / 'adjusted', ignore_errors=True)
    write_csv(out / 'mismatch_cells.csv', mismatches)
    write_csv(out / 'negative_delay_arrivals.csv', negatives)
    data = {'diagnostic': 'volatt-arrivals', 'workloads': summary, 'machine': ctx.machine}
    write_json(out / 'summary.json', data)
    return data


# ----------------------------------------------------------- wedge-arrivals ----


def wedge_arrivals(ctx, log=print) -> dict:
    settings = ctx.settings
    parity, bp = ctx.parity, ctx.batch_parity
    out = root(settings, 'wedge-arrivals')
    cells_out, summary = [], {}
    for probe in (p for p in screen.probes(settings) if p['kind'] == 'consistency' and p.get('sid') == WEDGE_SCENE
                  and p.get('key', '').startswith('A-')):
        bw, gw = probe['batch'], probe['grid']
        for w in (bw, gw):
            _require_refs(ctx, w)
        log(f'[wedge-arrivals] {probe["key"]}: Batch prefix and Grid nonreuse')
        bd, _ = _run_swift(ctx, bw, 'prefix')
        gd, _ = _run_swift(ctx, gw, 'nonreuse')
        data = compare.read_single_batch(bp, bd / 'out.h5', 'A', (len(bw.points), len(bw.frequencies), len(bw.elements_m)))
        grid_official = baseline.ref_files(ctx.baseline, gw)
        grid_swift = compare.grid_arr_files(gd, gw.frequencies)
        grid_parsed = {f: (compare.parse_arr_multi(parity, o), compare.parse_arr_multi(parity, s))
                       for f, o, s in zip(gw.frequencies, grid_official, grid_swift, strict=True)}
        found = []
        for cell, a, b in batch_cells(parity, data, bw.points, bw.frequencies, baseline.ref_files(ctx.baseline, bw)):
            if len(a) == len(b):
                continue
            (gh, go), (_, gs) = grid_parsed[cell['frequency_hz']]
            iz = _find([compare.f32(v) for v in gh['rd']], compare.f32(cell['depth_m']), 0.0)
            ir = _find(gh['rr'], cell['range_m'], 1e-3)
            on_grid = iz is not None and ir is not None
            k = iz * len(gh['rr']) + ir if on_grid else None
            g_off = go[cell['source']][k] if on_grid else []
            g_sw = gs[cell['source']][k] if on_grid else []
            pairs, missing, extra = pair_arrivals(a, b)
            gpairs, gmissing, gextra = pair_arrivals(a, g_sw) if on_grid else ([], [], [])
            key = f"{probe['key']} f{cell['frequency_hz']} e{cell['source']} t{cell['target']}"
            found.append({'cell': key, **cell, 'official': len(a), 'batch': len(b), 'on_grid_lattice': on_grid,
                          'grid_official': len(g_off), 'grid_swift': len(g_sw),
                          'grid_official_equals_probe_official': on_grid and sorted(g_off) == sorted(a),
                          'batch_missing': len(missing), 'batch_extra': len(extra),
                          'grid_missing': len(gmissing), 'grid_extra': len(gextra)})
            status_b = {i: 'missing-in-batch' for i in missing}
            status_g = {i: 'missing-in-grid' for i in gmissing}
            for who, rows, status in (('official', a, {i: status_b.get(i, 'paired') + '/' + status_g.get(i, 'paired' if on_grid else 'no-grid')
                                                       for i in range(len(a))}),
                                      ('batch', b, {j: 'extra' if j in extra else 'paired' for j in range(len(b))}),
                                      ('grid-swift', g_sw, {j: 'extra' if j in gextra else 'paired' for j in range(len(g_sw))}),
                                      ('grid-official', g_off, {})):
                for i, r in enumerate(rows):
                    cells_out.append({'cell': key, **cell, 'source_of_row': who, 'status': status.get(i, ''),
                                      **dict(zip(ARR_FIELDS, r))})
        summary[probe['key']] = {'mismatch_cells': found, 'frequencies_hz': bw.frequencies, 'n_rays': bw.n_rays,
                                 'targets': len(bw.points), 'elements_m': bw.elements_m}
        log(f'[wedge-arrivals]   {len(found)} cells differ in count')
        shutil.rmtree(bd, ignore_errors=True)
        shutil.rmtree(gd, ignore_errors=True)
    write_csv(out / 'arrivals.csv', cells_out)
    data = {'diagnostic': 'wedge-arrivals', 'probes': summary, 'machine': ctx.machine,
            'note': 'Batch amplitudes carry the output scaling 1/sqrt(r) exp(omega Im tau) and are not on the official '
                    'scale; Batch rows have no imaginary delay (NaN). Pairing uses bounces, launch angle and delay.'}
    write_json(out / 'summary.json', data)
    return data


# ------------------------------------------------------------- prefix-cache ----


def _system_facts() -> dict:
    facts = {}
    for key, argv in (('lscpu', ['lscpu']), ('perf_version', ['perf', '--version'])):
        try:
            facts[key] = subprocess.check_output(argv, text=True, env={'LC_ALL': 'C', 'PATH': '/usr/bin:/bin'})
        except (OSError, subprocess.CalledProcessError) as error:
            facts[key] = f'unavailable: {error}'
    facts['perf_event_paranoid'] = Path('/proc/sys/kernel/perf_event_paranoid').read_text().strip()
    return facts


def prefix_cache(ctx, log=print) -> dict:
    settings = ctx.settings
    out = root(settings, 'prefix-cache')
    facts = _system_facts()
    if int(facts['perf_event_paranoid']) > 2:
        raise RuntimeError(f'kernel.perf_event_paranoid is {facts["perf_event_paranoid"]}; perf stat needs <= 2')
    plan = {w.wid: w for w, _ in workloads.expand(settings, 'q4-batch-parameters', None)}
    seed = settings['run']['seed']
    records = []
    events = ','.join(PERF_EVENTS)
    for wid in PREFIX_CACHE_WORKLOADS:
        w = plan[wid]
        units = [(mib, workers) for workers in PREFIX_CACHE_WORKERS for mib in PREFIX_CACHE_LEVELS_MIB]
        for block in range(PREFIX_CACHE_WARMUPS + PREFIX_CACHE_REPEATS):
            order = list(units)
            random.Random(f'{seed}:prefix-cache:{wid}:{block}').shuffle(order)
            for mib, workers in order:
                params = {'prefix_cache_bytes': mib << 20}
                u = Unit(f'{wid}:prefix:{mib}MiB:w{workers}', w.task, wid, 'prefix', workers, params=params)
                d = executor.swift_dir(ctx, w, u)
                perf_out = d / 'perf.csv'
                prefix = ['perf', 'stat', '-x', ',', '-o', str(perf_out), '-e', events, '--']
                log(f'[prefix-cache] {wid} {mib} MiB W={workers} block {block}')
                d, run = _run_swift(ctx, w, 'prefix', workers, params, argv_prefix=prefix,
                                    fresh=not (d / 'batch.ini').is_file(), uid=u.uid)
                extra = executor._session_extra(run, d, ctx.batch_parity, w)
                counters = parse_perf_csv(perf_out.read_text())
                records.append({'workload': wid, 'level_mib': mib, 'workers': workers, 'block': block,
                                'warmup': block < PREFIX_CACHE_WARMUPS,
                                **{k: run.get(k) for k in ('wall_s', 'user_s', 'system_s', 'peak_rss_bytes',
                                                           *procs.TIME_COUNTERS)},
                                'first_batch_total_s': extra['first_batch_total_s'],
                                'followup_mean_s': statistics.fmean(extra['followup_s']),
                                'setup_s': extra['setup_s'], 'hot_cache': extra['hot_cache'], 'perf': counters})
                executor.clear_products(d)
                write_json(out / 'records.json', records)
    rows = []
    for wid in PREFIX_CACHE_WORKLOADS:
        for workers in PREFIX_CACHE_WORKERS:
            base = None
            for mib in PREFIX_CACHE_LEVELS_MIB:
                rs = [r for r in records if r['workload'] == wid and r['workers'] == workers
                      and r['level_mib'] == mib and not r['warmup']]
                pv = lambda e: median([r['perf'].get(e, {}).get('value') for r in rs])     # noqa: E731
                row = {'workload': wid, 'workers': workers, 'level_mib': mib, 'n': len(rs),
                       'wall_s': median([r['wall_s'] for r in rs]), 'user_s': median([r['user_s'] for r in rs]),
                       'system_s': median([r['system_s'] for r in rs]),
                       'followup_mean_s': median([r['followup_mean_s'] for r in rs]),
                       'first_batch_total_s': median([r['first_batch_total_s'] for r in rs]),
                       'peak_rss_bytes': max((r['peak_rss_bytes'] or 0 for r in rs), default=None),
                       'minor_faults_time': median([r.get('minor_faults') for r in rs]),
                       'hot_cache_hits': rs[0]['hot_cache']['hot_cache_hits'] if rs else None,
                       'hot_cache_evictions': rs[0]['hot_cache']['hot_cache_evictions'] if rs else None,
                       'projected_points': rs[0]['hot_cache']['projected_points'] if rs else None,
                       **{e: pv(e) for e in PERF_EVENTS},
                       'min_running_pct': min((c['running_pct'] for r in rs for c in r['perf'].values()
                                               if c['running_pct'] is not None), default=None)}
                if row['cycles'] and row['instructions']:
                    row['ipc'] = row['instructions'] / row['cycles']
                if base is None:
                    base = row
                for key in ('wall_s', 'user_s', 'system_s', 'page-faults', 'LLC-load-misses', 'dTLB-load-misses',
                            'instructions', 'cycles'):
                    if row.get(key) is not None and base.get(key) is not None:
                        row[f'{key}_minus_level0'] = row[key] - base[key]
                rows.append(row)
    write_csv(out / 'summary.csv', rows)
    data = {'diagnostic': 'prefix-cache', 'levels_mib': PREFIX_CACHE_LEVELS_MIB, 'workers': PREFIX_CACHE_WORKERS,
            'warmups': PREFIX_CACHE_WARMUPS, 'repeats': PREFIX_CACHE_REPEATS, 'events': PERF_EVENTS, 'rows': rows,
            'system': facts, 'machine': ctx.machine}
    write_json(out / 'summary.json', data)
    shutil.rmtree(out / 'work', ignore_errors=True)
    return data


# ------------------------------------------------------------- range-budget ----


def range_budget(ctx, log=print) -> dict:
    """reuse(range) of the Q2 parallel C workloads: projection budget at W=8 and W=1, 2, 8 at the default budget."""
    settings = ctx.settings
    out = root(settings, 'range-budget')
    plan = {w.wid: w for w, _ in workloads.expand(settings, 'q2-grid-performance', None)}
    seed = settings['run']['seed']
    records = []
    for wid in RANGE_BUDGET_WORKLOADS:
        w = plan[wid]
        for block in range(RANGE_BUDGET_WARMUPS + RANGE_BUDGET_REPEATS):
            order = list(RANGE_BUDGET_SETTINGS)
            random.Random(f'{seed}:range-budget:{wid}:{block}').shuffle(order)
            for workers, gib in order:
                uid = f'{wid}:reuse-range:{gib}GiB:w{workers}'
                d = executor.swift_dir(ctx, w, Unit(uid, w.task, wid, 'reuse-range', workers))
                log(f'[range-budget] {wid} budget {gib} GiB W={workers} block {block}')
                d, run = _run_swift(ctx, w, 'reuse-range', workers, uid=uid, fresh=not (d / 'grid.ini').is_file(),
                                    argv_suffix=['--range-projection-budget-gib', str(gib)], strict=False)
                phases = executor.read_prt_phases(d / 'out.prt') if run['status'] == 'PASS' else {}
                records.append({'workload': wid, 'workers': workers, 'budget_gib': gib, 'block': block,
                                'warmup': block < RANGE_BUDGET_WARMUPS, 'status': run['status'], 'error': run.get('error'),
                                **{k: run.get(k) for k in ('wall_s', 'user_s', 'system_s', 'peak_rss_bytes',
                                                           *procs.TIME_COUNTERS)}, 'phases': phases})
                executor.clear_products(d)
                write_json(out / 'records.json', records)
    rows = []
    for wid in RANGE_BUDGET_WORKLOADS:
        for workers, gib in RANGE_BUDGET_SETTINGS:
            rs = [r for r in records if r['workload'] == wid and r['workers'] == workers and r['budget_gib'] == gib
                  and not r['warmup']]
            ok = [r for r in rs if r['status'] == 'PASS']
            row = {'workload': wid, 'workers': workers, 'budget_gib': gib, 'n': len(ok), 'failed': len(rs) - len(ok),
                   'errors': sorted({r['error'] for r in rs if r['error']}),
                   'wall_s': median([r['wall_s'] for r in ok]), 'user_s': median([r['user_s'] for r in ok]),
                   'system_s': median([r['system_s'] for r in ok]),
                   'peak_rss_bytes': max((r['peak_rss_bytes'] or 0 for r in ok), default=None),
                   'voluntary_switches': median([r.get('voluntary_switches') for r in ok])}
            for key in executor.PRT_PHASES.values():
                row[key] = median([r['phases'].get(key) for r in ok])
            rows.append(row)
    write_csv(out / 'summary.csv', rows)
    data = {'diagnostic': 'range-budget', 'settings': RANGE_BUDGET_SETTINGS, 'warmups': RANGE_BUDGET_WARMUPS,
            'repeats': RANGE_BUDGET_REPEATS, 'rows': rows, 'machine': ctx.machine}
    write_json(out / 'summary.json', data)
    return data


def run(ctx, ident: str, log=print) -> int:
    if ident not in IDS:
        raise SystemExit(f'unknown diagnostic {ident}; choose from {IDS}')
    out = root(ctx.settings, ident)
    shutil.rmtree(out, ignore_errors=True)
    dctx = replace(ctx, work=out / 'work', records=out)
    {'volatt-arrivals': volatt_arrivals, 'wedge-arrivals': wedge_arrivals,
     'prefix-cache': prefix_cache, 'range-budget': range_budget}[ident](dctx, log=log)
    shutil.rmtree(out / 'work', ignore_errors=True)
    log(f'[{ident}] written to {out}')
    return 0
