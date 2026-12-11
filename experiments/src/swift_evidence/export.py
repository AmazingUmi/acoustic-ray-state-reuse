"""Aggregate the JSONL measurement records into data/*.json and tables/*.csv.

The unit of replication is one execution, summarized by median and IQR over blocks.
SWIFT_Ray and the official program are measured in separate sessions (the official timing is the baseline layer,
measured once), so a ratio to the official program is a ratio of medians, reported with both sides' quartiles and the
bounds q1/q3 .. q3/q1; it is not a within-block pairing. ``a0-anchor`` reports how far the official program, rerun
beside a SWIFT run, is from its baseline median (machine drift between the sessions).
Failed attempts are exported unchanged under ``failed_attempts``.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from itertools import accumulate
from pathlib import Path


def quartiles(values: list[float]) -> dict:
    if not values:
        return {'n': 0}
    v = sorted(values)
    q = statistics.quantiles(v, n=4, method='inclusive') if len(v) > 1 else [v[0]] * 3
    return {'n': len(v), 'median': statistics.median(v), 'q1': q[0], 'q3': q[2], 'min': v[0], 'max': v[-1]}


def measured(records: list[dict]) -> dict[str, dict[int, dict]]:
    """uid -> block -> record for passed, non-warm-up, non-reference executions."""
    out: dict[str, dict[int, dict]] = defaultdict(dict)
    latest = {(r['uid'], r['block']): r for r in records}
    for r in latest.values():
        if r['kind'] == 'unit' and r['status'] == 'PASS' and not r['warmup']:
            out[r['uid']][r['block']] = r
    return out


def median_ratio(num: dict[int, dict], den: dict[int, dict], key=lambda r: r['wall_s']) -> dict:
    """Ratio of the medians of two independently measured units, with both sides' quartiles and the bounds
    q1(num)/q3(den) .. q3(num)/q1(den)."""
    a, b = quartiles([key(r) for r in num.values()]), quartiles([key(r) for r in den.values()])
    return ratio_summary(a, b)


def ratio_summary(a, b):
    if not a.get('n') or not b.get('n') or not b['median'] > 0:
        return {'n': 0, 'median': None, 'low': None, 'high': None, 'num': a, 'den': b, 'paired': False}
    return {'median': a['median'] / b['median'], 'low': a['q1'] / b['q3'] if b['q3'] > 0 else None,
            'high': a['q3'] / b['q1'] if b['q1'] > 0 else None, 'num': a, 'den': b, 'paired': False}


def paired_ratio(num, den, key=lambda r: r['wall_s']):
    pairs = [key(num[b]) / key(den[b]) for b in sorted(num.keys() & den.keys())
             if num[b].get('measurement_session') and num[b]['measurement_session'] == den[b].get('measurement_session')
             and key(den[b]) > 0]
    return {**quartiles(pairs), 'paired': True}


def by_workload(records: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        out[r['wid']].append(r)
    return out


def failures(records: list[dict]) -> list[dict]:
    return [{k: r.get(k) for k in ('uid', 'wid', 'block', 'method', 'workers', 'error', 'wall_s')}
            for r in records if r['status'] != 'PASS']


def check_of(records: list[dict], uid: str) -> dict | None:
    for r in reversed(records):
        if r['uid'] == uid and r['block'] == 0:
            return r.get('check') if r['status'] == 'PASS' else None
    return None


def peer_check_of(records: list[dict], uid: str) -> dict | None:
    for r in reversed(records):
        if r['uid'] == uid and r['block'] == 0:
            return r.get('peer_check') if r['status'] == 'PASS' else None
    return None


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('')
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------ Q1 / Q3 tables ----


def consistency(task: str, records: list[dict], methods: tuple[str, ...]) -> tuple[dict, list[dict]]:
    rows = []
    has_pool = task == 'q1-grid-consistency' or any('pool' in r for r in records)
    for wid, recs in by_workload(records).items():
        latest = {r['method']: r for r in recs if r['block'] == 0}
        ref = latest.get('ref')
        grid_range = recs[0].get('grid_range', True)
        req_methods = tuple(m for m in methods if not (m == 'reuse-range' and grid_range is False))
        row: dict = {'workload': recs[0]['label'], 'mode': recs[0]['mode'], 'beam': recs[0]['beam'],
                     'frequencies': recs[0]['frequency_count'], 'n_rays': recs[0]['n_rays'],
                     # sum of the per-frequency official run times (baseline reference pool): a by-product, not a timing
                     'official_s': ref['wall_s'] if ref and ref['status'] == 'PASS' else None}
        if has_pool:
            row['pool'] = recs[0].get('pool', 'consistency')
        for m in methods:
            rec = latest.get(m)
            chk = (rec or {}).get('check') or {}
            s = chk.get('summary', {})
            skipped = m not in req_methods and rec is None
            row[f'{m}_s'] = rec['wall_s'] if rec and rec['status'] == 'PASS' else None
            row[f'{m}_rel_l2'] = s.get('rel_l2_max')
            row[f'{m}_equal_fraction'] = s.get('equal_fraction')
            row[f'{m}_bounce_mismatch'] = s.get('bounce_mismatch')
            row[f'{m}_count_mismatch_cells'] = s.get('count_mismatch_cells')
            row[f'{m}_delay_rel'] = s.get('delay_rel')
            row[f'{m}_angle_abs_deg'] = s.get('angle_abs_deg')
            row[f'{m}_pass'] = None if skipped else (chk.get('passed') if rec and rec['status'] == 'PASS' else False)
            row[f'{m}_violations'] = '; '.join(chk.get('violations', []))
        pair = next((r['pair'] for r in latest.values() if 'pair' in r), {})
        pair_covers = (not pair.get('methods')) or set(req_methods).issubset(pair['methods'])
        passed = bool(ref and ref['status'] == 'PASS' and all(row[f'{m}_pass'] for m in req_methods)
                      and pair.get('identical') is True and pair_covers)
        row['routes_checked'] = len(req_methods)
        row['both_bitwise_equal'] = passed
        row['all_routes_bitwise_equal'] = passed
        row['pair_check'] = pair.get('identical')
        row['pair_differences'] = ', '.join(pair.get('differences', []))
        rows.append(row)
    if any(r.get('pool') == 'perf-bitwise' for r in rows):
        at_rows = [r for r in rows if r.get('pool') != 'perf-bitwise']
        perf_rows = [r for r in rows if r.get('pool') == 'perf-bitwise']
        summary = {
            'workloads': len(at_rows),
            'passed': sum(r['both_bitwise_equal'] for r in at_rows),
            'pools': {
                'consistency': {'workloads': len(at_rows), 'passed': sum(r['both_bitwise_equal'] for r in at_rows)},
                'perf-bitwise': {'workloads': len(perf_rows), 'passed': sum(r['both_bitwise_equal'] for r in perf_rows)},
            },
            'total_workloads': len(rows),
            'total_passed': sum(r['both_bitwise_equal'] for r in rows),
            'failed_attempts': failures(records),
        }
    else:
        summary = {'workloads': len(rows), 'passed': sum(r['both_bitwise_equal'] for r in rows),
                   'failed_attempts': failures(records)}
    return {'summary': summary, 'rows': rows}, rows


# --------------------------------------------------------------------- Q2 ----


def grid_performance(records: list[dict]) -> tuple[dict, list[dict]]:
    out, rows = {}, []
    for wid, recs in by_workload(records).items():
        m = measured(recs)
        official = {r['workers']: m[r['uid']] for r in recs if r['kind'] == 'unit' and r['method'] == 'official'
                    and r['uid'] in m}
        units = {}
        comparisons = {(r['group'], r['workers'], r['method']): m[r['uid']] for r in recs if r['uid'] in m}
        for uid, blocks in m.items():
            any_r = next(iter(blocks.values()))
            ref = official.get(any_r['workers'])
            walls = [b['wall_s'] for b in blocks.values()]
            entry = {'method': any_r['method'], 'workers': any_r['workers'], 'group': any_r['group'],
                     'params': any_r['params'], 'wall_s': quartiles(walls),
                     'peak_rss_bytes': max((b.get('peak_rss_bytes') or 0) for b in blocks.values()),
                     'rss_upper_bound_bytes': max((b.get('rss_upper_bound_bytes') or 0) for b in blocks.values()),
                     'check': check_of(recs, uid)}
            phases = {}
            for key in dict.fromkeys(k for b in blocks.values() for k in (b.get('extra') or {}).get('phases', {})):
                values = [b['extra']['phases'][key] for b in blocks.values() if key in (b.get('extra') or {}).get('phases', {})]
                phases[key] = quartiles(values)
            if phases:
                outside = [b['wall_s'] - b['extra']['phases']['solver_and_product_s'] for b in blocks.values()
                           if 'solver_and_product_s' in (b.get('extra') or {}).get('phases', {})]
                phases['outside_solver_s'] = quartiles(outside)
                entry['phases'] = phases
            if ref is not None and any_r['method'] != 'official':
                entry['ratio_to_official_same_workers'] = median_ratio(blocks, ref)
            peer = {'reuse-serial': 'nonreuse', 'reuse-frequency': 'reuse-range'}.get(any_r['method'])
            den = comparisons.get((any_r['group'], any_r['workers'], peer))
            if den:
                entry['paired_ratio'] = {'denominator': peer, **paired_ratio(blocks, den)}
            units[uid] = entry
            rows.append({'workload': any_r['label'], 'method': any_r['method'], 'workers': any_r['workers'],
                         'group': any_r['group'], 'trace_workers': any_r['params'].get('trace_workers', ''),
                         'median_s': entry['wall_s'].get('median'), 'q1_s': entry['wall_s'].get('q1'),
                         'q3_s': entry['wall_s'].get('q3'), 'repeats': entry['wall_s'].get('n'),
                         'ratio_to_official': entry.get('ratio_to_official_same_workers', {}).get('median'),
                         'ratio_low': entry.get('ratio_to_official_same_workers', {}).get('low'),
                         'ratio_high': entry.get('ratio_to_official_same_workers', {}).get('high'),
                         'paired_denominator': entry.get('paired_ratio', {}).get('denominator'),
                         **{f'paired_ratio_{k}': entry.get('paired_ratio', {}).get(k) for k in ('median', 'q1', 'q3', 'n')},
                         'peak_rss_bytes': entry['peak_rss_bytes'],
                         'check_pass': (entry['check'] or {}).get('passed'),
                         **{f'phase_{k}': v.get('median') for k, v in entry.get('phases', {}).items()}})
        # self-scaling T(1)/T(W) of each method within the parallel group
        by_method = defaultdict(dict)
        for uid, e in units.items():
            if e['group'] == 'parallel':
                by_method[e['method']][e['workers']] = e['wall_s'].get('median')
        scaling = {method: {w: (t[1] / v if 1 in t and v else None) for w, v in sorted(t.items())}
                   for method, t in by_method.items()}
        paired_scaling = {}
        for method, times in by_method.items():
            if method != 'official' and 1 in times:
                one_worker = comparisons['parallel', 1, method]
                paired_scaling[method] = {w: paired_ratio(one_worker, comparisons['parallel', w, method]) for w in times}
        out[wid] = {'units': units, 'scaling_T1_over_TW': scaling, 'paired_scaling_T1_over_TW': paired_scaling}
    return {'workloads': out, 'official_source': 'baseline (separate session)',
            'failed_attempts': failures(records)}, rows


# ----------------------------------------------------------------- anchor ----


def anchor(records: list[dict], baseline_records: list[dict]) -> tuple[dict, list[dict]]:
    """Official units rerun beside a SWIFT run against their baseline medians (ratio > 1: slower now)."""
    then = measured(baseline_records)
    phases = defaultdict(list)
    for r in records:
        phases[(r.get('anchor_task'), r.get('measurement_session'), r.get('phase'))].append(r)
    rows = []
    for (task, session, phase), group in phases.items():
        for uid, blocks in sorted(measured(group).items()):
            r0 = next(iter(blocks.values()))
            a = quartiles([b['wall_s'] for b in blocks.values()])
            b = quartiles([b['wall_s'] for b in then.get(uid, {}).values()])
            ratio = ratio_summary(a, b)
            times = sorted(r['recorded_utc'] for r in blocks.values() if r.get('recorded_utc'))
            rows.append({'unit': uid, 'task': task, 'measurement_session': session, 'phase': phase,
                         'workload': r0['label'], 'workers': r0['workers'],
                         'anchor_median_s': a['median'], 'anchor_q1_s': a['q1'], 'anchor_q3_s': a['q3'],
                         'anchor_n': a['n'], 'baseline_median_s': b.get('median'), 'baseline_q1_s': b.get('q1'),
                         'baseline_q3_s': b.get('q3'), 'baseline_n': b['n'], 'ratio_to_baseline': ratio['median'],
                         'ratio_low': ratio['low'], 'ratio_high': ratio['high'], 'last_observation_utc': times[-1] if times else None})
    ratios = [r['ratio_to_baseline'] for r in rows if r['ratio_to_baseline']]
    summary = {'units': len(rows), 'max_abs_deviation': max((abs(x - 1) for x in ratios), default=None)}
    return {'summary': summary, 'rows': rows, 'failed_attempts': failures(records)}, rows


# --------------------------------------------------------------------- Q4 ----


def prefix_reuse_rate(cache: dict | None) -> float | None:
    """(hot_cache_hits + prefix_resumes) / (hot_cache_hits + prefix_resumes + hot_cache_misses); returns 0.0 when
    hot_cache_misses > 0 with zero hits/resumes (including 0 MiB OnDemandEventPrefix and lossy emptyZeroBudget),
    and None only when denom == 0 (e.g. sparse or 100%-ZeroReflFast workloads)."""
    if not cache:
        return None
    hits = (cache.get('hot_cache_hits') or 0) + (cache.get('prefix_resumes') or 0)
    misses = cache.get('hot_cache_misses') or 0
    denom = hits + misses
    return (hits / denom) if denom > 0 else None


def aggregate_hot_cache(blocks: dict[int, dict]) -> tuple[dict | None, dict]:
    """Aggregate per-block hot-cache snapshots: session max for peak/resident-byte fields, median for counters."""
    by_block = {b: r['extra']['hot_cache'] for b, r in blocks.items()
                if isinstance(r.get('extra'), dict) and r['extra'].get('hot_cache')}
    if not by_block:
        return None, {}
    max_keys = {'hot_cache_peak_bytes', 'prepared_event_prefix_bytes', 'prepared_event_capacity_entries'}
    keys = list(dict.fromkeys(k for v in by_block.values() for k in v))
    agg = {}
    for key in keys:
        values = [v[key] for v in by_block.values() if v.get(key) is not None]
        if values:
            agg[key] = max(values) if key in max_keys else statistics.median(values)
    return agg or None, by_block


def extra_telemetry(blocks: dict[int, dict]) -> dict:
    """Summarize setup/precompute timings, sparse checkpoint size, hot-cache telemetry and reuse rate."""
    extras = [r.get('extra') or {} for r in blocks.values()]
    cache, by_block = aggregate_hot_cache(blocks)
    setup_vals = [e['setup_s'] for e in extras if e.get('setup_s') is not None]
    pre_vals = [e['sparse_precompute_s'] for e in extras if e.get('sparse_precompute_s') is not None]
    ckpt_cnt = [e['sparse_checkpoint_count'] for e in extras if e.get('sparse_checkpoint_count') is not None]
    ckpt_bytes = [e['sparse_checkpoint_bytes'] for e in extras if e.get('sparse_checkpoint_bytes') is not None]
    return {
        'setup_s': quartiles(setup_vals),
        'sparse_precompute_s': quartiles(pre_vals),
        'sparse_checkpoint_count': max(ckpt_cnt) if ckpt_cnt else None,
        'sparse_checkpoint_bytes': max(ckpt_bytes) if ckpt_bytes else None,
        'hot_cache': cache,
        'hot_cache_by_block': by_block,
        'prefix_reuse_rate': prefix_reuse_rate(cache),
    }


def _infer_pattern_class(wid: str, recs: list[dict], workload_classes: dict[str, str] | None = None) -> str:
    if workload_classes and workload_classes.get(wid):
        return workload_classes[wid]
    for r in recs:
        if r.get('pattern_class'):
            return r['pattern_class']
        if r.get('track'):
            return 'scattered' if 'scattered' in r['track'] else 'continuous'
    return 'scattered' if 'scattered' in wid else 'continuous'


def _infer_beam(wid: str, recs: list[dict], workload_beams: dict[str, str] | None = None) -> str:
    if workload_beams and workload_beams.get(wid):
        return workload_beams[wid]
    for r in recs:
        if r.get('beam'):
            return r['beam']
    tail = wid.rsplit('-', 1)[-1]
    return tail if tail in ('hat', 'gaussian') else ''


def session_curves(recs: list[dict]) -> list[dict]:
    m = measured(recs)
    rows = []
    for uid, blocks in m.items():
        r0 = next(iter(blocks.values()))
        extras = [b.get('extra') or {} for b in blocks.values()]
        if not all(extras):
            continue
        follow = [statistics.fmean(e['followup_s']) for e in extras if e.get('followup_s')]
        tel = extra_telemetry(blocks)
        rows.append({
            'uid': uid, 'method': r0['method'], 'workers': r0['workers'], 'group': r0['group'],
            'level': (r0['params'].get('prefix_cache_bytes') if r0['method'] == 'prefix' else r0['params'].get('stride')),
            'first_batch_total_s': quartiles([e['first_batch_total_s'] for e in extras]),
            'followup_mean_s': quartiles(follow),
            'session_wall_s': quartiles([b['wall_s'] for b in blocks.values()]),
            'setup_s': tel['setup_s'],
            'sparse_precompute_s': tel['sparse_precompute_s'],
            'sparse_checkpoint_count': tel['sparse_checkpoint_count'],
            'sparse_checkpoint_bytes': tel['sparse_checkpoint_bytes'],
            'peak_rss_bytes': max(b['peak_rss_bytes'] or 0 for b in blocks.values()),
            'hot_cache': tel['hot_cache'], 'hot_cache_by_block': tel['hot_cache_by_block'],
            'prefix_reuse_rate': tel['prefix_reuse_rate'],
            'identical_to_default': (check_of(recs, uid) or {}).get('identical')})
    return rows


def recommend(levels: list[dict], method: str, tolerance: float = 1.05) -> dict | None:
    """Memory-lean level whose whole-session time is within ``tolerance`` of the best level.

    The session time is the first batch plus all follow-up batches of the measured sequence, so it weighs the
    set-up cost against the per-batch cost for that sequence length. (Requiring both the first batch and the
    follow-up batches to be near their own best can be impossible: a smaller Sparse stride precomputes more
    checkpoints, which is slower at the start and faster afterwards.) Prefix: the smallest budget; Sparse: the
    largest stride. ``trade_off`` marks a pick whose follow-up or first-batch time is more than ``tolerance`` above
    that quantity's own best, so the table shows what the choice costs.
    """
    rows = [r for r in levels if r['method'] == method and r['session_wall_s'].get('n') and r['followup_mean_s'].get('n')
            and r['identical_to_default'] is True]
    if not rows:
        return None
    best_session = min(r['session_wall_s']['median'] for r in rows)
    best_follow = min(r['followup_mean_s']['median'] for r in rows)
    best_first = min(r['first_batch_total_s']['median'] for r in rows)
    ok = [r for r in rows if r['session_wall_s']['median'] <= tolerance * best_session]
    pick = (min if method == 'prefix' else max)(ok, key=lambda r: r['level'])
    return {'level': pick['level'], 'session_s': pick['session_wall_s']['median'], 'best_session_s': best_session,
            'followup_mean_s': pick['followup_mean_s']['median'], 'best_followup_s': best_follow,
            'first_batch_s': pick['first_batch_total_s']['median'], 'best_first_batch_s': best_first,
            'trade_off': bool(pick['followup_mean_s']['median'] > tolerance * best_follow
                              or pick['first_batch_total_s']['median'] > tolerance * best_first),
            'peak_rss_bytes': pick['peak_rss_bytes']}


def pow2(x: float, up: bool) -> int:
    """Nearest power of two above/below ``x``; 0 stays 0 (a cache budget of zero is a valid level)."""
    if x <= 0:
        return 0
    e = math.ceil(math.log2(x)) if up else math.floor(math.log2(x))
    return 2 ** max(e, 0)


# A continuous Prefix pick of 0 (cache disabled) means the session does not need active retention at this size.
# The continuous recommendation that goes into Q5 still exercises the cache pool, so a global continuous pick of 0
# falls back to this budget (scattered Prefix keeps 0 honestly with no fallback).
PREFIX_FALLBACK_BYTES = 256 << 20


def global_prefix_budget(picks: list[int]) -> tuple[int, bool]:
    """Global continuous Prefix budget: the largest per-workload pick rounded up to a power of two, never 0
    (fallback flagged)."""
    budget = pow2(max(picks), up=True)
    return (budget, False) if budget > 0 else (PREFIX_FALLBACK_BYTES, True)


def batch_parameters(records: list[dict], spec: dict, expected_workloads: list[str], *,
                     workload_classes: dict[str, str] | None = None,
                     workload_beams: dict[str, str] | None = None) -> tuple[dict, list[dict], list[dict]]:
    grouped = by_workload(records)
    all_wids = list(dict.fromkeys([*expected_workloads, *grouped.keys()]))
    classes = {wid: _infer_pattern_class(wid, grouped.get(wid, []), workload_classes) for wid in all_wids}
    beams = {wid: _infer_beam(wid, grouped.get(wid, []), workload_beams) for wid in all_wids}
    out, rows, recs_out = {}, [], []
    main_by_wid: dict[str, list[dict]] = {}
    picks_by_class: dict[str, dict[str, list[int]]] = {
        'continuous': {'prefix': [], 'sparse': []},
        'scattered': {'prefix': [], 'sparse': []},
    }
    all_sparse_picks: list[int] = []
    expected_set = set(expected_workloads)
    for wid, recs in grouped.items():
        wclass = classes[wid]
        levels = session_curves(recs)
        main = [r for r in levels if r['workers'] == spec['workers'] and r['session_wall_s']['n'] == spec['repeats']]
        ref = next((r for r in reversed(recs) if r['kind'] == 'ref'), None)
        if not ref or ref['status'] != 'PASS':
            main = []
        main_by_wid[wid] = main
        rec = {m: recommend(main, m) for m in ('prefix', 'sparse')}
        unfinished = {}
        latest = {(r['uid'], r['block']): r for r in recs}
        for method, key, scale in (('prefix', 'prefix_budgets_mib', 1 << 20), ('sparse', 'sparse_strides', 1)):
            tested = {r['level'] for r in main if r['method'] == method}
            param = 'prefix_cache_bytes' if method == 'prefix' else 'stride'
            failed_levels = {r['params'][param] for r in latest.values() if r['method'] == method and r['workers'] == spec['workers']
                             and (r['status'] != 'PASS' or (r.get('check') or {}).get('violations'))}
            unfinished[method] = sorted({lv * scale for lv in spec[key]} - tested - failed_levels)
            if unfinished[method]:
                rec[method] = None
        if rec['prefix']:
            feasible = [r['level'] for r in main if r['method'] == 'prefix' and r['identical_to_default'] is True]
            rec['prefix']['at_highest_eligible_budget'] = rec['prefix']['level'] == max(feasible)
            rec['prefix']['highest_planned_bytes'] = max(spec['prefix_budgets_mib']) << 20
        if wid in expected_set:
            if rec['prefix']:
                picks_by_class.setdefault(wclass, {'prefix': [], 'sparse': []})['prefix'].append(rec['prefix']['level'])
            if rec['sparse']:
                picks_by_class.setdefault(wclass, {'prefix': [], 'sparse': []})['sparse'].append(rec['sparse']['level'])
                all_sparse_picks.append(rec['sparse']['level'])
        beam = recs[0].get('beam', '')
        out[wid] = {'pattern_class': wclass, 'beam': beam, 'levels': levels, 'recommendation': rec,
                    'unfinished_main_levels': unfinished}
        for r in levels:
            hc = r['hot_cache'] or {}
            rows.append({'workload': recs[0]['label'], 'pattern_class': wclass, 'beam': beam, 'method': r['method'],
                         'workers': r['workers'], 'level': r['level'],
                         'first_batch_s': r['first_batch_total_s'].get('median'),
                         'followup_mean_s': r['followup_mean_s'].get('median'),
                         'followup_q1_s': r['followup_mean_s'].get('q1'), 'followup_q3_s': r['followup_mean_s'].get('q3'),
                         'session_s': r['session_wall_s'].get('median'),
                         'setup_s': r['setup_s'].get('median'),
                         'sparse_precompute_s': r['sparse_precompute_s'].get('median'),
                         'peak_rss_bytes': r['peak_rss_bytes'],
                         'hot_cache_hits': hc.get('hot_cache_hits'),
                         'hot_cache_misses': hc.get('hot_cache_misses'),
                         'prefix_resumes': hc.get('prefix_resumes'),
                         'prefix_reuse_rate': r['prefix_reuse_rate'],
                         'hot_cache_peak_bytes': hc.get('hot_cache_peak_bytes'),
                         'hot_cache_evictions': hc.get('hot_cache_evictions'),
                         'prepared_event_prefix_bytes': hc.get('prepared_event_prefix_bytes'),
                         'sparse_checkpoint_count': r['sparse_checkpoint_count'],
                         'sparse_checkpoint_bytes': r['sparse_checkpoint_bytes'],
                         'sparse_windows': hc.get('sparse_windows'),
                         'sparse_replayed_points': hc.get('sparse_replayed_points'),
                         'sparse_reconstructed_points': hc.get('sparse_reconstructed_points'),
                         'identical_to_default': r['identical_to_default']})
    continuous_expected = [w for w in expected_workloads if classes[w] == 'continuous']
    scattered_expected = [w for w in expected_workloads if classes[w] == 'scattered']
    global_rec: dict = {}
    if continuous_expected and len(picks_by_class['continuous']['prefix']) == len(continuous_expected):
        budget, fb = global_prefix_budget(picks_by_class['continuous']['prefix'])
        global_rec['prefix_continuous_cache_bytes'] = budget
        global_rec['prefix_cache_bytes'] = budget
        global_rec['prefix_cache_fallback'] = fb
    if scattered_expected and len(picks_by_class['scattered']['prefix']) == len(scattered_expected):
        global_rec['prefix_scattered_cache_bytes'] = pow2(max(picks_by_class['scattered']['prefix']), up=True)
    if expected_workloads and len(all_sparse_picks) == len(expected_workloads):
        global_rec['sparse_stride'] = pow2(min(all_sparse_picks), up=False)
    if continuous_expected and len(picks_by_class['continuous']['sparse']) == len(continuous_expected):
        global_rec['sparse_continuous_stride'] = pow2(min(picks_by_class['continuous']['sparse']), up=False)
    if scattered_expected and len(picks_by_class['scattered']['sparse']) == len(scattered_expected):
        global_rec['sparse_scattered_stride'] = pow2(min(picks_by_class['scattered']['sparse']), up=False)
    for wid, recs in grouped.items():
        wclass = classes[wid]
        beam = recs[0].get('beam', '')
        rec = out[wid]['recommendation']
        main = main_by_wid[wid]
        for m in ('prefix', 'sparse'):
            v = rec[m]
            if not v:
                continue
            if m == 'prefix':
                applied = (global_rec.get('prefix_scattered_cache_bytes') if wclass == 'scattered'
                           else global_rec.get('prefix_continuous_cache_bytes'))
            else:
                applied = global_rec.get('sparse_stride')
            matched = next((r for r in main if r['method'] == m and r['level'] == applied
                            and r['identical_to_default'] is True), None)
            overhead = (100.0 * (matched['session_wall_s']['median'] / v['best_session_s'] - 1.0)
                        if matched is not None and v['best_session_s'] > 0 else None)
            v['selected_global_level'] = applied
            v['selected_setting_overhead_pct'] = overhead
            recs_out.append({'workload': recs[0]['label'], 'pattern_class': wclass, 'beam': beam, 'method': m, **v})
    beams_present = list(dict.fromkeys(b for b in beams.values() if b))
    by_beam: dict = {}
    for beam in beams_present:
        beam_wids = [w for w in expected_workloads if beams[w] == beam]
        b_cont = [w for w in beam_wids if classes[w] == 'continuous']
        b_scat = [w for w in beam_wids if classes[w] == 'scattered']
        p_cont_picks = [out[w]['recommendation']['prefix']['level'] for w in b_cont
                        if w in out and out[w]['recommendation']['prefix']]
        p_scat_picks = [out[w]['recommendation']['prefix']['level'] for w in b_scat
                        if w in out and out[w]['recommendation']['prefix']]
        s_all_picks = [out[w]['recommendation']['sparse']['level'] for w in beam_wids
                       if w in out and out[w]['recommendation']['sparse']]
        s_cont_picks = [out[w]['recommendation']['sparse']['level'] for w in b_cont
                        if w in out and out[w]['recommendation']['sparse']]
        s_scat_picks = [out[w]['recommendation']['sparse']['level'] for w in b_scat
                        if w in out and out[w]['recommendation']['sparse']]
        entry_b: dict = {'workloads': len(beam_wids)}
        if b_cont and len(p_cont_picks) == len(b_cont):
            b_bud, b_fb = global_prefix_budget(p_cont_picks)
            entry_b['prefix_continuous_cache_bytes'] = b_bud
            entry_b['prefix_cache_fallback'] = b_fb
        if b_scat and len(p_scat_picks) == len(b_scat):
            entry_b['prefix_scattered_cache_bytes'] = pow2(max(p_scat_picks), up=True)
        if beam_wids and len(s_all_picks) == len(beam_wids):
            entry_b['sparse_stride'] = pow2(min(s_all_picks), up=False)
        if b_cont and len(s_cont_picks) == len(b_cont):
            entry_b['sparse_continuous_stride'] = pow2(min(s_cont_picks), up=False)
        if b_scat and len(s_scat_picks) == len(b_scat):
            entry_b['sparse_scattered_stride'] = pow2(min(s_scat_picks), up=False)
        oh_p_cont = [out[w]['recommendation']['prefix']['selected_setting_overhead_pct']
                     for w in b_cont if w in out and out[w]['recommendation']['prefix']
                     and out[w]['recommendation']['prefix'].get('selected_setting_overhead_pct') is not None]
        oh_p_scat = [out[w]['recommendation']['prefix']['selected_setting_overhead_pct']
                     for w in b_scat if w in out and out[w]['recommendation']['prefix']
                     and out[w]['recommendation']['prefix'].get('selected_setting_overhead_pct') is not None]
        oh_sparse = [out[w]['recommendation']['sparse']['selected_setting_overhead_pct']
                     for w in beam_wids if w in out and out[w]['recommendation']['sparse']
                     and out[w]['recommendation']['sparse'].get('selected_setting_overhead_pct') is not None]
        entry_b['max_selected_setting_overhead_pct'] = {
            'prefix_continuous': max(oh_p_cont) if oh_p_cont else None,
            'prefix_scattered': max(oh_p_scat) if oh_p_scat else None,
            'sparse': max(oh_sparse) if oh_sparse else None,
        }
        by_beam[beam] = entry_b
    return {'workloads': out, 'global_recommendation': global_rec, 'by_beam': by_beam,
            'rule': 'smallest Prefix budget / largest Sparse stride whose whole-session time is within 5% of the best; '
            'continuous Prefix global: max of continuous picks rounded up to a power of two (0 falls back to 256 MiB, '
            'prefix_cache_fallback); scattered Prefix global: max of scattered picks rounded up (no 0 fallback); '
            'universal Sparse global: min of all picks rounded down to a power of two',
            'failed_attempts': failures(records)}, rows, recs_out


# --------------------------------------------------------------------- Q5 ----


def official_curve(row, count):
    """Interpolate only inside the measured trajectory, within one official timing block."""
    positions, values = row.get('batch_indices', []), row['batch_walls_s']
    if (len(positions) != len(values) or len(values) < 2 or positions != sorted(set(positions))
            or positions[0] != 0 or positions[-1] != count - 1):
        raise ValueError('official batch indices must cover both ends and match the timings')
    curve = [values[0]]
    for a, b, va, vb in zip(positions, positions[1:], values, values[1:]):
        curve.extend(va + (vb - va) * (k - a) / (b - a) for k in range(a + 1, b))
        curve.append(vb)
    return curve


def sequence_stats(curves, count):
    running = [list(accumulate(v)) for v in curves]
    return {'per_batch': [quartiles([v[k] for v in curves]) for k in range(count)],
            'followup_mean': quartiles([statistics.fmean(v[1:]) for v in curves]),
            'cumulative': [quartiles([v[k] for v in running]) for k in range(count)]}


def sustained_crossing(ratios, field):
    # The first batch from which the complete remaining suffix is at or above one.
    last = None
    for k in range(len(ratios) - 1, -1, -1):
        if ratios[k][field] is None or ratios[k][field] < 1:
            break
        last = k + 1
    return last


def parameter_source(records):
    sources = {r['parameter_source'] for r in records if r.get('parameter_source')}
    return 'mixed' if len(sources) > 1 else next(iter(sources), None)


def sparse_vs_prefix_breakeven(sparse_blocks: dict[int, dict], prefix_blocks: dict[int, dict],
                               batch_count: int) -> dict:
    """Break-even batch count B* where cumulative ``sparse`` catches up to ``prefix``, computed strictly over
    matched ``(measurement_session, block)`` pairs.

    B* = max(0, 1 + (T1_sparse - T1_prefix) / (Tsub_prefix - Tsub_sparse)) when Tsub_sparse < Tsub_prefix.
    Regimes: ``sparse_wins_from_batch1``, ``sparse_catches_up``, ``prefix_faster``, ``sparse_batch1_only``, or
    ``unresolved`` when matched blocks disagree on the sign of (Tsub_prefix - Tsub_sparse).
    """
    shared = sorted(b for b in sparse_blocks.keys() & prefix_blocks.keys()
                    if sparse_blocks[b].get('measurement_session')
                    and sparse_blocks[b]['measurement_session'] == prefix_blocks[b].get('measurement_session'))
    if not shared:
        return {'n': 0, 'matched_blocks_sparse_followup_faster': 0, 'breakeven_batch': None,
                'q1': None, 'q3': None, 'regime': None, 'extrapolated_beyond_batches': None}
    deltas = []
    for b in shared:
        es, ep = sparse_blocks[b]['extra'], prefix_blocks[b]['extra']
        t1_s, t1_p = es['first_batch_total_s'], ep['first_batch_total_s']
        tsub_s, tsub_p = statistics.fmean(es['followup_s']), statistics.fmean(ep['followup_s'])
        deltas.append((t1_s - t1_p, tsub_p - tsub_s))
    n = len(shared)
    k = sum(1 for _, dtsub in deltas if dtsub > 0)
    med_dt1 = statistics.median(dt1 for dt1, _ in deltas)
    if 0 < k < n:
        return {'n': n, 'matched_blocks_sparse_followup_faster': k, 'breakeven_batch': None,
                'q1': None, 'q3': None, 'regime': 'unresolved', 'extrapolated_beyond_batches': None}
    if k == n:
        per_block = [max(0.0, 1.0 + dt1 / dtsub) for dt1, dtsub in deltas]
        q = quartiles(per_block)
        b_star = q['median']
        regime = 'sparse_wins_from_batch1' if med_dt1 <= 0 else 'sparse_catches_up'
        return {'n': n, 'matched_blocks_sparse_followup_faster': k, 'breakeven_batch': b_star,
                'q1': q['q1'], 'q3': q['q3'], 'regime': regime,
                'extrapolated_beyond_batches': bool(b_star > batch_count)}
    regime = 'sparse_batch1_only' if med_dt1 < 0 else 'prefix_faster'
    return {'n': n, 'matched_blocks_sparse_followup_faster': 0, 'breakeven_batch': None,
            'q1': None, 'q3': None, 'regime': regime, 'extrapolated_beyond_batches': None}


def batch_performance(records: list[dict]) -> tuple[dict, list[dict]]:
    out, rows = {}, []
    for wid, recs in by_workload(records).items():
        m = measured(recs)
        groups = {(r['method'], r['workers']): m[r['uid']] for r in recs if r['uid'] in m}
        units = {}
        for uid, blocks in m.items():
            r0 = next(iter(blocks.values()))
            method, workers = r0['method'], r0['workers']
            if method == 'official':
                continue
            pclass = r0.get('pattern_class') or ('scattered' if 'scattered' in r0.get('track', '')
                                                 else ('continuous' if r0.get('track') else ''))
            comparable = r0.get('official_comparable', True)
            extras = [r['extra'] for r in blocks.values()]
            curves = [[e['first_batch_total_s'], *e['followup_s']] for e in extras]
            K = len(curves[0])
            if K < 2 or any(len(v) != K for v in curves):
                raise ValueError(f'{uid}: inconsistent SWIFT session lengths')
            off = list(groups.get(('official', workers), {}).values())
            positions = off[0]['batch_indices'] if off else []
            if any(r['batch_indices'] != positions for r in off):
                raise ValueError(f'{uid}: inconsistent official timing positions')
            sources = [('measured' if k in positions else 'interpolated') for k in range(K)] if off else ['missing'] * K
            official = sequence_stats([official_curve(r, K) for r in off], K)
            swift = sequence_stats(curves, K)
            first = ratio_summary(official['per_batch'][0], swift['per_batch'][0])
            follow = ratio_summary(official['followup_mean'], swift['followup_mean'])
            cumulative = [ratio_summary(o, s) for o, s in zip(official['cumulative'], swift['cumulative'])]
            last = cumulative[-1]
            tel = extra_telemetry(blocks)
            hc = tel['hot_cache'] or {}
            entry = {'method': method, 'workers': workers, 'pattern_class': pclass, 'official_comparable': comparable,
                     'params': r0['params'], 'blocks': len(blocks),
                     'parameter_source': parameter_source(blocks.values()),
                     'official_blocks': len(off), 'official_batch_indices': positions, 'official_batch_source': sources,
                     'official_curve_method': 'piecewise linear' if 'interpolated' in sources else ('measured' if off else None),
                     'swift_quartiles_s': swift, 'official_quartiles_s': official,
                     'setup_s': tel['setup_s'], 'sparse_precompute_s': tel['sparse_precompute_s'],
                     'sparse_checkpoint_count': tel['sparse_checkpoint_count'],
                     'sparse_checkpoint_bytes': tel['sparse_checkpoint_bytes'],
                     'hot_cache': tel['hot_cache'], 'prefix_reuse_rate': tel['prefix_reuse_rate'],
                     'first_batch_total_s': swift['per_batch'][0]['median'],
                     'followup_s': [q['median'] for q in swift['per_batch'][1:]],
                     'official_batch_s': [official['per_batch'][k]['median'] for k in positions],
                     'first_batch_speedup': first['median'], 'followup_speedup': follow['median'],
                     'cumulative_speedup': last['median'], 'cumulative_speedup_by_batch': cumulative,
                     'first_speedup_envelope': first, 'followup_speedup_envelope': follow,
                     'cumulative_batch_s': [q['median'] for q in swift['cumulative']],
                     'cumulative_official_s': [q.get('median') for q in official['cumulative']],
                     'breakeven_batch': sustained_crossing(cumulative, 'median'),
                     'breakeven_early': sustained_crossing(cumulative, 'high'),
                     'breakeven_late': sustained_crossing(cumulative, 'low'),
                     'peak_rss_bytes': max(r['peak_rss_bytes'] or 0 for r in blocks.values()), 'check': check_of(recs, uid)}
            # Compare the actual interior samples with the straight line through the two observed ends.
            residuals = {}
            for j, k in enumerate(positions[1:-1], start=1):
                ratios = []
                for r in off:
                    v = r['batch_walls_s']
                    chord = v[0] + (v[-1] - v[0]) * k / (K - 1)
                    ratios.append(v[j] / chord - 1)
                residuals[k] = quartiles(ratios)
            entry['official_interior_relative_residual'] = residuals
            end_change = quartiles([r['batch_walls_s'][-1] / r['batch_walls_s'][0] - 1 for r in off])
            entry['official_last_over_first_minus_one'] = end_change
            paired = {}
            paired_scattered = {}
            paired_over_p0 = {}
            b_star = None
            if method in ('prefix-0', 'prefix', 'prefix-scattered') and ('sparse', workers) in groups:
                sparse = groups['sparse', workers]
                cmp = {'session': paired_ratio(blocks, sparse),
                       'first': paired_ratio(blocks, sparse, lambda r: r['extra']['first_batch_total_s']),
                       'followup': paired_ratio(blocks, sparse, lambda r: statistics.fmean(r['extra']['followup_s']))}
                b_star = sparse_vs_prefix_breakeven(sparse, blocks, K)
                entry['sparse_vs_prefix_breakeven'] = b_star
                if method == 'prefix':
                    paired = cmp
                    entry['paired_prefix_over_sparse'] = paired
                elif method == 'prefix-scattered':
                    paired_scattered = cmp
                    entry['paired_prefix_scattered_over_sparse'] = paired_scattered
                else:
                    entry['paired_prefix0_over_sparse'] = cmp
            if method in ('prefix', 'prefix-scattered', 'sparse') and ('prefix-0', workers) in groups:
                p0 = groups['prefix-0', workers]
                paired_over_p0 = {
                    'session': paired_ratio(blocks, p0),
                    'first': paired_ratio(blocks, p0, lambda r: r['extra']['first_batch_total_s']),
                    'followup': paired_ratio(blocks, p0, lambda r: statistics.fmean(r['extra']['followup_s'])),
                }
                entry['paired_over_prefix0'] = paired_over_p0
            units[uid] = entry
            row = {'workload': r0['label'], 'pattern_class': pclass, 'official_comparable': comparable,
                   'method': method, 'workers': workers, 'blocks': len(blocks),
                   'prefix_cache_bytes': r0['params'].get('prefix_cache_bytes'), 'sparse_stride': r0['params'].get('stride'),
                   'parameter_source': entry['parameter_source'],
                   'official_blocks': len(off), 'official_batch_indices': ','.join(map(str, positions)),
                   'official_curve_includes_estimates': ('interpolated' in sources) if off else None,
                   'official_last_over_first_minus_one': end_change.get('median'),
                   'setup_s': tel['setup_s'].get('median'),
                   'sparse_precompute_s': tel['sparse_precompute_s'].get('median'),
                   'breakeven_batch': entry['breakeven_batch'], 'breakeven_early': entry['breakeven_early'],
                   'breakeven_late': entry['breakeven_late'], 'peak_rss_bytes': entry['peak_rss_bytes'],
                   'hot_cache_hits': hc.get('hot_cache_hits'),
                   'hot_cache_misses': hc.get('hot_cache_misses'),
                   'hot_cache_evictions': hc.get('hot_cache_evictions'),
                   'hot_cache_peak_bytes': hc.get('hot_cache_peak_bytes'),
                   'prefix_resumes': hc.get('prefix_resumes'),
                   'prefix_reuse_rate': tel['prefix_reuse_rate'],
                   'prepared_event_prefix_bytes': hc.get('prepared_event_prefix_bytes'),
                   'sparse_checkpoint_count': tel['sparse_checkpoint_count'],
                   'sparse_checkpoint_bytes': tel['sparse_checkpoint_bytes'],
                   'sparse_windows': hc.get('sparse_windows'),
                   'sparse_replayed_points': hc.get('sparse_replayed_points'),
                   'sparse_reconstructed_points': hc.get('sparse_reconstructed_points'),
                   'check_pass': (entry['check'] or {}).get('passed')}
            for key, q in (('T1', swift['per_batch'][0]), ('followup_mean', swift['followup_mean']),
                           ('cumulative', swift['cumulative'][-1]), ('official_batch1', official['per_batch'][0]),
                           ('official_followup_mean', official['followup_mean']), ('official_cumulative', official['cumulative'][-1])):
                row[key + '_s'] = q.get('median')
                row[key + '_q1_s'], row[key + '_q3_s'] = q.get('q1'), q.get('q3')
            for key, ratio in (('S_first', first), ('S_followup', follow), ('S_cumulative', last)):
                row[key], row[key + '_low'], row[key + '_high'] = ratio['median'], ratio['low'], ratio['high']
            for metric, q in paired.items():
                row.update({f'paired_prefix_over_sparse_{metric}_{k}': q.get(k) for k in ('n', 'median', 'q1', 'q3')})
            for metric, q in paired_scattered.items():
                row.update({f'paired_prefix_scattered_over_sparse_{metric}_{k}': q.get(k) for k in ('n', 'median', 'q1', 'q3')})
            for metric, q in paired_over_p0.items():
                row.update({f'paired_over_prefix0_{metric}_{k}': q.get(k) for k in ('n', 'median', 'q1', 'q3')})
            if b_star is not None:
                row.update(sparse_vs_prefix_breakeven_batch=b_star['breakeven_batch'],
                           sparse_vs_prefix_breakeven_q1=b_star['q1'],
                           sparse_vs_prefix_breakeven_q3=b_star['q3'],
                           sparse_vs_prefix_regime=b_star['regime'],
                           matched_blocks_sparse_followup_faster=b_star['matched_blocks_sparse_followup_faster'],
                           extrapolated_beyond_batches=b_star['extrapolated_beyond_batches'])
            rows.append(row)
        out[wid] = {'units': units}
    return {'workloads': out, 'official_source': 'baseline (separate session)',
            'failed_attempts': failures(records)}, rows


# -------------------------------------------------------------------- Q5b ----


def speed_sensitivity(records: list[dict], *, spec: dict, q4_recommendation: dict | None = None,
                      measured_params: dict | None = None) -> tuple[dict, list[dict]]:
    """Aggregate Q5b target-speed sensitivity records (including inline ``scattered-1d`` v -> inf endpoint and
    Layer-1 ``prefix-0``, all measured in the same session and randomized blocks)."""
    out, rows = {}, []
    q4 = q4_recommendation or {}
    mp = measured_params or {}
    tight_bytes = int(spec['tight_prefix_mib']) << 20
    p_cont_cfg = mp.get('prefix_continuous_cache_bytes', mp.get('prefix_cache_bytes'))
    dedup_tight = bool(p_cont_cfg is not None and p_cont_cfg == tight_bytes)
    dedup_p0 = bool(p_cont_cfg is not None and p_cont_cfg == 0)
    q4_cont = q4.get('prefix_continuous_cache_bytes', q4.get('prefix_cache_bytes'))
    q4_stride = q4.get('sparse_stride')
    scene_default = spec.get('scene', '')

    def _sort_key(item):
        _, recs = item
        r0 = recs[0]
        return (r0.get('mode', ''), r0.get('beam', ''),
                r0.get('speed_m_s') if r0.get('speed_m_s') is not None else math.inf)

    for wid, recs in sorted(by_workload(records).items(), key=_sort_key):
        m = measured(recs)
        groups = {(r['method'], r['workers']): m[r['uid']] for r in recs if r['uid'] in m}
        units = {}
        for uid, blocks in m.items():
            r0 = next(iter(blocks.values()))
            method, workers = r0['method'], r0['workers']
            extras = [r['extra'] for r in blocks.values()]
            curves = [[e['first_batch_total_s'], *e['followup_s']] for e in extras]
            K = len(curves[0])
            if K < 2 or any(len(v) != K for v in curves):
                raise ValueError(f'{uid}: inconsistent SWIFT session lengths')
            swift = sequence_stats(curves, K)
            tel = extra_telemetry(blocks)
            hc = tel['hot_cache'] or {}
            is_scattered = (r0.get('track') == 'scattered-1d' or r0.get('speed_m_s') is None)
            pclass = r0.get('pattern_class') or ('scattered' if is_scattered else 'speed-sweep')
            psrc = ('configuration' if method in ('prefix-0', 'prefix-tight')
                    else (parameter_source(blocks.values()) or 'q4-batch-parameters'))
            if method == 'prefix-q4':
                uses_q4 = (r0['params'].get('prefix_cache_bytes') == q4_cont) if q4_cont is not None else None
            elif method == 'prefix-tight':
                uses_q4 = ((r0['params'].get('prefix_cache_bytes') == q4_cont) if q4_cont is not None else None) if dedup_tight else None
            elif method == 'prefix-0':
                uses_q4 = ((r0['params'].get('prefix_cache_bytes') == q4_cont) if q4_cont is not None else None) if dedup_p0 else None
            elif method == 'sparse':
                uses_q4 = (r0['params'].get('stride') == q4_stride) if q4_stride is not None else None
            else:
                uses_q4 = None
            paired = {}
            paired_over_p0 = {}
            b_star = None
            if method in ('prefix-0', 'prefix-tight', 'prefix-q4') and ('sparse', workers) in groups:
                sparse = groups['sparse', workers]
                paired = {'session': paired_ratio(blocks, sparse),
                          'first': paired_ratio(blocks, sparse, lambda r: r['extra']['first_batch_total_s']),
                          'followup': paired_ratio(blocks, sparse, lambda r: statistics.fmean(r['extra']['followup_s']))}
                b_star = sparse_vs_prefix_breakeven(sparse, blocks, K)
            if method in ('prefix-tight', 'prefix-q4', 'sparse') and ('prefix-0', workers) in groups:
                p0 = groups['prefix-0', workers]
                paired_over_p0 = {
                    'session': paired_ratio(blocks, p0),
                    'first': paired_ratio(blocks, p0, lambda r: r['extra']['first_batch_total_s']),
                    'followup': paired_ratio(blocks, p0, lambda r: statistics.fmean(r['extra']['followup_s'])),
                }
            entry = {
                'scene': r0.get('scene') or scene_default, 'mode': r0['mode'], 'beam': r0['beam'],
                'pattern_class': pclass, 'speed_m_s': None if is_scattered else r0.get('speed_m_s'),
                'is_scattered_endpoint': is_scattered,
                'track': r0.get('track', ''), 'mean_range_m': r0.get('mean_range_m'),
                'range_span_m': r0.get('range_span_m'), 'bounce_count': r0.get('bounce_count'),
                'method': method, 'workers': workers, 'params': r0['params'], 'blocks': len(blocks),
                'parameter_source': psrc, 'uses_q4_recommendation': uses_q4,
                'swift_quartiles_s': swift, 'setup_s': tel['setup_s'], 'sparse_precompute_s': tel['sparse_precompute_s'],
                'sparse_checkpoint_count': tel['sparse_checkpoint_count'],
                'sparse_checkpoint_bytes': tel['sparse_checkpoint_bytes'],
                'hot_cache': tel['hot_cache'], 'prefix_reuse_rate': tel['prefix_reuse_rate'],
                'first_batch_total_s': swift['per_batch'][0]['median'],
                'followup_s': [q['median'] for q in swift['per_batch'][1:]],
                'cumulative_batch_s': [q['median'] for q in swift['cumulative']],
                'peak_rss_bytes': max(r['peak_rss_bytes'] or 0 for r in blocks.values()), 'check': check_of(recs, uid),
            }
            if paired:
                entry['paired_prefix_over_sparse'] = paired
            if paired_over_p0:
                entry['paired_over_prefix0'] = paired_over_p0
            if b_star is not None:
                entry['sparse_vs_prefix_breakeven'] = b_star
            units[uid] = entry
            row = {
                'workload': r0['label'], 'scene': entry['scene'], 'mode': r0['mode'], 'beam': r0['beam'],
                'pattern_class': pclass, 'speed_m_s': 'inf' if is_scattered else entry['speed_m_s'],
                'is_scattered_endpoint': is_scattered,
                'track': entry['track'], 'mean_range_m': entry['mean_range_m'],
                'range_span_m': entry['range_span_m'], 'bounce_count': entry['bounce_count'],
                'method': method, 'workers': workers, 'blocks': len(blocks),
                'prefix_cache_bytes': r0['params'].get('prefix_cache_bytes'),
                'sparse_stride': r0['params'].get('stride'),
                'parameter_source': psrc,
                'T1_s': swift['per_batch'][0].get('median'), 'T1_q1_s': swift['per_batch'][0].get('q1'),
                'T1_q3_s': swift['per_batch'][0].get('q3'),
                'followup_mean_s': swift['followup_mean'].get('median'),
                'followup_mean_q1_s': swift['followup_mean'].get('q1'),
                'followup_mean_q3_s': swift['followup_mean'].get('q3'),
                'cumulative_s': swift['cumulative'][-1].get('median'),
                'cumulative_q1_s': swift['cumulative'][-1].get('q1'),
                'cumulative_q3_s': swift['cumulative'][-1].get('q3'),
                'setup_s': tel['setup_s'].get('median'),
                'sparse_precompute_s': tel['sparse_precompute_s'].get('median'),
                'peak_rss_bytes': entry['peak_rss_bytes'],
                'hot_cache_hits': hc.get('hot_cache_hits'), 'hot_cache_misses': hc.get('hot_cache_misses'),
                'hot_cache_evictions': hc.get('hot_cache_evictions'), 'hot_cache_peak_bytes': hc.get('hot_cache_peak_bytes'),
                'prefix_resumes': hc.get('prefix_resumes'), 'prefix_reuse_rate': tel['prefix_reuse_rate'],
                'prepared_event_prefix_bytes': hc.get('prepared_event_prefix_bytes'),
                'sparse_checkpoint_count': tel['sparse_checkpoint_count'],
                'sparse_checkpoint_bytes': tel['sparse_checkpoint_bytes'],
                'sparse_windows': hc.get('sparse_windows'),
                'sparse_replayed_points': hc.get('sparse_replayed_points'),
                'sparse_reconstructed_points': hc.get('sparse_reconstructed_points'),
            }
            for metric, q in paired.items():
                row.update({f'paired_prefix_over_sparse_{metric}_{k}': q.get(k) for k in ('n', 'median', 'q1', 'q3')})
            for metric, q in paired_over_p0.items():
                row.update({f'paired_over_prefix0_{metric}_{k}': q.get(k) for k in ('n', 'median', 'q1', 'q3')})
            if b_star is not None:
                row.update(sparse_vs_prefix_breakeven_batch=b_star['breakeven_batch'],
                           sparse_vs_prefix_breakeven_q1=b_star['q1'],
                           sparse_vs_prefix_breakeven_q3=b_star['q3'],
                           sparse_vs_prefix_regime=b_star['regime'],
                           matched_blocks_sparse_followup_faster=b_star['matched_blocks_sparse_followup_faster'],
                           extrapolated_beyond_batches=b_star['extrapolated_beyond_batches'])
            row.update(check_pass=(entry['check'] or {}).get('passed'), uses_q4_recommendation=uses_q4)
            rows.append(row)
        out[wid] = {'units': units}

    p0_rows = [r for r in rows if r['method'] == 'prefix-0']
    tight_rows = [r for r in rows if r['method'] == 'prefix-tight']
    q4_prefix_rows = [r for r in rows if r['method'] == 'prefix-q4']
    sparse_rows = [r for r in rows if r['method'] == 'sparse']
    matches: dict = {
        'sparse_stride': (all(r['uses_q4_recommendation'] for r in sparse_rows)
                          if sparse_rows and q4_stride is not None else None),
    }
    if q4_prefix_rows:
        matches['prefix_cache_bytes'] = (all(r['uses_q4_recommendation'] for r in q4_prefix_rows)
                                         if q4_cont is not None else None)
    elif dedup_tight and tight_rows:
        matches['prefix_cache_bytes'] = (all(r['uses_q4_recommendation'] for r in tight_rows)
                                         if q4_cont is not None else None)
    elif dedup_p0 and p0_rows:
        matches['prefix_cache_bytes'] = (all(r['uses_q4_recommendation'] for r in p0_rows)
                                         if q4_cont is not None else None)
    else:
        matches['prefix_cache_bytes'] = False if (rows and q4_cont is not None) else None
    param_check = {
        'source': (parameter_source(q4_prefix_rows + sparse_rows)
                   or ('q4-batch-parameters' if ((dedup_tight and tight_rows) or (dedup_p0 and p0_rows)) else None)),
        'configured': {'tight_prefix_bytes': tight_bytes, 'prefix_cache_bytes': p_cont_cfg,
                       'sparse_stride': mp.get('sparse_stride')},
        'q4_recommendation': q4,
        'prefix_q4_same_as_tight': dedup_tight,
        'prefix_q4_same_as_prefix0': dedup_p0,
        'matches': matches,
    }
    payload = {'workloads': out, 'parameter_check': param_check, 'failed_attempts': failures(records)}
    return payload, rows


# -------------------------------------------------------------------- Q5c ----


def lossy_comparison(records: list[dict], *, spec: dict, q4_recommendation: dict | None = None,
                     measured_params: dict | None = None) -> tuple[dict, list[dict]]:
    """Aggregate Q5c lossless ('CVW') vs Thorp lossy ('CVWT') multi-batch comparison.

    Within-workload comparisons (``prefix-* / sparse``, ``prefix-* / prefix-0``, ``B*``) are strictly same-block
    ``paired = True``; cross-workload ``CVWT / CVW`` comparisons are independent same-session median ratios with
    opposite-quartile envelopes (``ratio_summary``, ``paired = False``).
    """
    out, rows = {}, []
    q4 = q4_recommendation or {}
    mp = measured_params or {}
    tight_bytes = int(spec['tight_prefix_mib']) << 20
    ample_bytes = int(spec['ample_prefix_mib']) << 20
    p_cont_cfg = mp.get('prefix_continuous_cache_bytes', mp.get('prefix_cache_bytes'))
    dedup_tight = bool(p_cont_cfg is not None and p_cont_cfg == tight_bytes)
    dedup_ample = bool(p_cont_cfg is not None and p_cont_cfg == ample_bytes)
    dedup_p0 = bool(p_cont_cfg is not None and p_cont_cfg == 0)
    q4_cont = q4.get('prefix_continuous_cache_bytes', q4.get('prefix_cache_bytes'))
    q4_stride = q4.get('sparse_stride')

    # Stats index for cross-workload CVWT / CVW ratios: (base_scene, track, mode, beam) -> medium -> (method, workers) -> stats
    pair_stats: dict[tuple, dict[str, dict[tuple[str, int], dict]]] = defaultdict(lambda: defaultdict(dict))
    row_by_key: dict[tuple, dict] = {}

    for wid, recs in by_workload(records).items():
        m = measured(recs)
        groups = {(r['method'], r['workers']): m[r['uid']] for r in recs if r['uid'] in m}
        units = {}
        r_any = recs[0]
        medium = r_any.get('medium') or ('CVWT' if '-lossy-' in wid else 'CVW')
        base_scene = r_any.get('base_scene') or wid.split(f"-{r_any.get('track', '')}-", 1)[0].removesuffix('-lossy')
        pair_key = (base_scene, r_any.get('track', ''), r_any['mode'], r_any['beam'])
        for uid, blocks in m.items():
            r0 = next(iter(blocks.values()))
            method, workers = r0['method'], r0['workers']
            if method == 'official':
                continue
            pclass = r0.get('pattern_class') or ('scattered' if 'scattered' in r0.get('track', '') else 'continuous')
            extras = [r['extra'] for r in blocks.values()]
            curves = [[e['first_batch_total_s'], *e['followup_s']] for e in extras]
            K = len(curves[0])
            if K < 2 or any(len(v) != K for v in curves):
                raise ValueError(f'{uid}: inconsistent SWIFT session lengths')
            off = list(groups.get(('official', workers), {}).values())
            positions = off[0]['batch_indices'] if off else []
            if any(r['batch_indices'] != positions for r in off):
                raise ValueError(f'{uid}: inconsistent official timing positions')
            sources = [('measured' if k in positions else 'interpolated') for k in range(K)] if off else ['missing'] * K
            official = sequence_stats([official_curve(r, K) for r in off], K)
            swift = sequence_stats(curves, K)
            first = ratio_summary(official['per_batch'][0], swift['per_batch'][0])
            follow = ratio_summary(official['followup_mean'], swift['followup_mean'])
            cumulative = [ratio_summary(o, s) for o, s in zip(official['cumulative'], swift['cumulative'])]
            last = cumulative[-1]
            tel = extra_telemetry(blocks)
            hc = tel['hot_cache'] or {}
            psrc = ('configuration' if method in ('prefix-0', 'prefix-tight', 'prefix-ample')
                    else (parameter_source(blocks.values()) or 'q4-batch-parameters'))
            if method == 'prefix-q4':
                uses_q4 = (r0['params'].get('prefix_cache_bytes') == q4_cont) if q4_cont is not None else None
            elif method == 'prefix-tight':
                uses_q4 = ((r0['params'].get('prefix_cache_bytes') == q4_cont) if q4_cont is not None else None) if dedup_tight else None
            elif method == 'prefix-ample':
                uses_q4 = ((r0['params'].get('prefix_cache_bytes') == q4_cont) if q4_cont is not None else None) if dedup_ample else None
            elif method == 'prefix-0':
                uses_q4 = ((r0['params'].get('prefix_cache_bytes') == q4_cont) if q4_cont is not None else None) if dedup_p0 else None
            elif method == 'sparse':
                uses_q4 = (r0['params'].get('stride') == q4_stride) if q4_stride is not None else None
            else:
                uses_q4 = None
            paired = {}
            paired_over_p0 = {}
            b_star = None
            if method in ('prefix-0', 'prefix-tight', 'prefix-ample', 'prefix-q4') and ('sparse', workers) in groups:
                sparse = groups['sparse', workers]
                paired = {'session': paired_ratio(blocks, sparse),
                          'first': paired_ratio(blocks, sparse, lambda r: r['extra']['first_batch_total_s']),
                          'followup': paired_ratio(blocks, sparse, lambda r: statistics.fmean(r['extra']['followup_s']))}
                b_star = sparse_vs_prefix_breakeven(sparse, blocks, K)
            if method in ('prefix-tight', 'prefix-ample', 'prefix-q4', 'sparse') and ('prefix-0', workers) in groups:
                p0 = groups['prefix-0', workers]
                paired_over_p0 = {
                    'session': paired_ratio(blocks, p0),
                    'first': paired_ratio(blocks, p0, lambda r: r['extra']['first_batch_total_s']),
                    'followup': paired_ratio(blocks, p0, lambda r: statistics.fmean(r['extra']['followup_s'])),
                }
            peak_rss = max(r['peak_rss_bytes'] or 0 for r in blocks.values())
            chk = check_of(recs, uid)
            pchk = peer_check_of(recs, uid)
            entry = {
                'scene': r0.get('scene') or wid.split(f"-{r0.get('track', '')}-", 1)[0],
                'base_scene': base_scene, 'medium': medium, 'track': r0.get('track', ''),
                'pattern_class': pclass, 'mode': r0['mode'], 'beam': r0['beam'],
                'method': method, 'workers': workers, 'params': r0['params'], 'blocks': len(blocks),
                'parameter_source': psrc, 'uses_q4_recommendation': uses_q4,
                'official_blocks': len(off), 'official_batch_indices': positions, 'official_batch_source': sources,
                'official_curve_method': 'piecewise linear' if 'interpolated' in sources else ('measured' if off else None),
                'swift_quartiles_s': swift, 'official_quartiles_s': official,
                'setup_s': tel['setup_s'], 'sparse_precompute_s': tel['sparse_precompute_s'],
                'sparse_checkpoint_count': tel['sparse_checkpoint_count'],
                'sparse_checkpoint_bytes': tel['sparse_checkpoint_bytes'],
                'hot_cache': tel['hot_cache'], 'prefix_reuse_rate': tel['prefix_reuse_rate'],
                'first_batch_total_s': swift['per_batch'][0]['median'],
                'followup_s': [q['median'] for q in swift['per_batch'][1:]],
                'official_batch_s': [official['per_batch'][k]['median'] for k in positions],
                'first_batch_speedup': first['median'], 'followup_speedup': follow['median'],
                'cumulative_speedup': last['median'], 'cumulative_speedup_by_batch': cumulative,
                'first_speedup_envelope': first, 'followup_speedup_envelope': follow,
                'cumulative_batch_s': [q['median'] for q in swift['cumulative']],
                'cumulative_official_s': [q.get('median') for q in official['cumulative']],
                'breakeven_batch': sustained_crossing(cumulative, 'median'),
                'breakeven_early': sustained_crossing(cumulative, 'high'),
                'breakeven_late': sustained_crossing(cumulative, 'low'),
                'peak_rss_bytes': peak_rss, 'check': chk, 'peer_check': pchk,
            }
            if paired:
                entry['paired_prefix_over_sparse'] = paired
            if paired_over_p0:
                entry['paired_over_prefix0'] = paired_over_p0
            if b_star is not None:
                entry['sparse_vs_prefix_breakeven'] = b_star
            units[uid] = entry
            pair_stats[pair_key][medium][method, workers] = {
                'session': swift['cumulative'][-1], 'first': swift['per_batch'][0],
                'followup': swift['followup_mean'], 'peak_rss_bytes': peak_rss,
            }
            if off and ('official', workers) not in pair_stats[pair_key][medium]:
                pair_stats[pair_key][medium]['official', workers] = {
                    'session': official['cumulative'][-1], 'first': official['per_batch'][0],
                    'followup': official['followup_mean'],
                    'peak_rss_bytes': max((r.get('peak_rss_bytes') or 0) for r in off),
                }
            row = {
                'workload': r0['label'], 'scene': entry['scene'], 'base_scene': base_scene, 'medium': medium,
                'track': entry['track'], 'pattern_class': pclass, 'mode': r0['mode'], 'beam': r0['beam'],
                'method': method, 'workers': workers, 'blocks': len(blocks),
                'prefix_cache_bytes': r0['params'].get('prefix_cache_bytes'),
                'sparse_stride': r0['params'].get('stride'),
                'parameter_source': psrc, 'official_blocks': len(off),
                'official_batch_indices': ','.join(map(str, positions)),
                'setup_s': tel['setup_s'].get('median'),
                'sparse_precompute_s': tel['sparse_precompute_s'].get('median'),
                'breakeven_batch': entry['breakeven_batch'], 'breakeven_early': entry['breakeven_early'],
                'breakeven_late': entry['breakeven_late'], 'peak_rss_bytes': peak_rss,
                'hot_cache_hits': hc.get('hot_cache_hits'), 'hot_cache_misses': hc.get('hot_cache_misses'),
                'hot_cache_evictions': hc.get('hot_cache_evictions'), 'hot_cache_peak_bytes': hc.get('hot_cache_peak_bytes'),
                'prefix_resumes': hc.get('prefix_resumes'), 'prefix_reuse_rate': tel['prefix_reuse_rate'],
                'prepared_event_prefix_bytes': hc.get('prepared_event_prefix_bytes'),
                'sparse_checkpoint_count': tel['sparse_checkpoint_count'],
                'sparse_checkpoint_bytes': tel['sparse_checkpoint_bytes'],
                'sparse_windows': hc.get('sparse_windows'),
                'sparse_replayed_points': hc.get('sparse_replayed_points'),
                'sparse_reconstructed_points': hc.get('sparse_reconstructed_points'),
                'check_pass': (chk or {}).get('passed'),
                'peer_check_pass': (pchk or {}).get('passed'),
                'peer_check_identical': (pchk or {}).get('identical'),
                'uses_q4_recommendation': uses_q4,
            }
            for key, q in (('T1', swift['per_batch'][0]), ('followup_mean', swift['followup_mean']),
                           ('cumulative', swift['cumulative'][-1]), ('official_batch1', official['per_batch'][0]),
                           ('official_followup_mean', official['followup_mean']), ('official_cumulative', official['cumulative'][-1])):
                row[key + '_s'] = q.get('median')
                row[key + '_q1_s'], row[key + '_q3_s'] = q.get('q1'), q.get('q3')
            for key, ratio in (('S_first', first), ('S_followup', follow), ('S_cumulative', last)):
                row[key], row[key + '_low'], row[key + '_high'] = ratio['median'], ratio['low'], ratio['high']
            for metric, q in paired.items():
                row.update({f'paired_prefix_over_sparse_{metric}_{k}': q.get(k) for k in ('n', 'median', 'q1', 'q3')})
            for metric, q in paired_over_p0.items():
                row.update({f'paired_over_prefix0_{metric}_{k}': q.get(k) for k in ('n', 'median', 'q1', 'q3')})
            if b_star is not None:
                row.update(sparse_vs_prefix_breakeven_batch=b_star['breakeven_batch'],
                           sparse_vs_prefix_breakeven_q1=b_star['q1'],
                           sparse_vs_prefix_breakeven_q3=b_star['q3'],
                           sparse_vs_prefix_regime=b_star['regime'],
                           matched_blocks_sparse_followup_faster=b_star['matched_blocks_sparse_followup_faster'],
                           extrapolated_beyond_batches=b_star['extrapolated_beyond_batches'])
            rows.append(row)
            row_by_key[(pair_key, medium, method, workers)] = row
        out[wid] = {'base_scene': base_scene, 'medium': medium, 'units': units}

    # Independent cross-workload CVWT / CVW ratios (paired: False; ratio_summary with opposite-quartile envelopes)
    lossy_vs_lossless: dict = {}
    for pair_key, media in sorted(pair_stats.items()):
        lossless_map = media.get('CVW', {})
        lossy_map = {k: v for mname, mp_m in media.items() if mname != 'CVW' for k, v in mp_m.items()}
        if not lossless_map or not lossy_map:
            continue
        lossy_medium = next(mname for mname in media if mname != 'CVW')
        pkey = '-'.join(pair_key)
        per_method: dict = {}
        for (method, workers) in sorted(lossless_map.keys() & lossy_map.keys()):
            lo, ly = lossless_map[method, workers], lossy_map[method, workers]
            comp = {
                'method': method, 'workers': workers, 'paired': False,
                'session': ratio_summary(ly['session'], lo['session']),
                'first': ratio_summary(ly['first'], lo['first']),
                'followup': ratio_summary(ly['followup'], lo['followup']),
                'peak_rss_ratio': (ly['peak_rss_bytes'] / lo['peak_rss_bytes']
                                   if lo['peak_rss_bytes'] > 0 else None),
            }
            per_method[f'{method}:w{workers}'] = comp
            target_row = row_by_key.get((pair_key, lossy_medium, method, workers))
            if target_row is not None:
                for metric in ('session', 'first', 'followup'):
                    for stat in ('median', 'low', 'high'):
                        target_row[f'lossy_over_lossless_{metric}_{stat}'] = comp[metric].get(stat)
                target_row['lossy_over_lossless_peak_rss_ratio'] = comp['peak_rss_ratio']
        lossy_vs_lossless[pkey] = {
            'base_scene': pair_key[0], 'track': pair_key[1], 'mode': pair_key[2], 'beam': pair_key[3],
            'lossless_medium': 'CVW', 'lossy_medium': lossy_medium, 'paired': False, 'methods': per_method,
        }

    p0_rows = [r for r in rows if r['method'] == 'prefix-0']
    tight_rows = [r for r in rows if r['method'] == 'prefix-tight']
    ample_rows = [r for r in rows if r['method'] == 'prefix-ample']
    q4_prefix_rows = [r for r in rows if r['method'] == 'prefix-q4']
    sparse_rows = [r for r in rows if r['method'] == 'sparse']
    matches: dict = {
        'sparse_stride': (all(r['uses_q4_recommendation'] for r in sparse_rows)
                          if sparse_rows and q4_stride is not None else None),
    }
    if q4_prefix_rows:
        matches['prefix_cache_bytes'] = (all(r['uses_q4_recommendation'] for r in q4_prefix_rows)
                                         if q4_cont is not None else None)
    elif dedup_tight and tight_rows:
        matches['prefix_cache_bytes'] = (all(r['uses_q4_recommendation'] for r in tight_rows)
                                         if q4_cont is not None else None)
    elif dedup_ample and ample_rows:
        matches['prefix_cache_bytes'] = (all(r['uses_q4_recommendation'] for r in ample_rows)
                                         if q4_cont is not None else None)
    elif dedup_p0 and p0_rows:
        matches['prefix_cache_bytes'] = (all(r['uses_q4_recommendation'] for r in p0_rows)
                                         if q4_cont is not None else None)
    else:
        matches['prefix_cache_bytes'] = False if (rows and q4_cont is not None) else None
    param_check = {
        'source': (parameter_source(q4_prefix_rows + sparse_rows)
                   or ('q4-batch-parameters' if ((dedup_tight and tight_rows) or (dedup_ample and ample_rows)
                                                 or (dedup_p0 and p0_rows)) else None)),
        'configured': {'tight_prefix_bytes': tight_bytes, 'ample_prefix_bytes': ample_bytes,
                       'prefix_cache_bytes': p_cont_cfg, 'sparse_stride': mp.get('sparse_stride')},
        'q4_recommendation': q4,
        'prefix_q4_same_as_tight': dedup_tight,
        'prefix_q4_same_as_ample': dedup_ample,
        'prefix_q4_same_as_prefix0': dedup_p0,
        'matches': matches,
    }
    payload = {'workloads': out, 'lossy_vs_lossless': lossy_vs_lossless, 'parameter_check': param_check,
               'official_source': 'baseline (separate session)', 'failed_attempts': failures(records)}
    return payload, rows


# ------------------------------------------------------------------- driver ----


def export_task(task: str, records: list[dict], results: Path, baseline_records: list[dict] | None = None, *,
                spec: dict | None = None, expected_workloads: list[str] | None = None,
                missing_official: list[str] | None = None, missing_swift: list[str] | None = None,
                q4_recommendation: dict | None = None, measured_params: dict | None = None,
                workload_classes: dict[str, str] | None = None,
                workload_beams: dict[str, str] | None = None) -> dict:
    """``records`` are the SWIFT records of the task; ``baseline_records`` the official timing of Q2/Q5/Q5c (or, for
    the anchor, the Q2 baseline timing it is compared with)."""
    data, tables = results / 'data', results / 'tables'
    data.mkdir(parents=True, exist_ok=True)
    official = baseline_records or []
    if task == 'a0-anchor':
        payload, rows = anchor(records, official)
        write_csv(tables / 'a0-anchor.csv', rows)
    elif task == 'q1-grid-consistency':
        payload, rows = consistency(task, records, ('nonreuse', 'reuse-serial', 'reuse-frequency', 'reuse-range'))
        write_csv(tables / 'q1-grid-consistency.csv', rows)
    elif task == 'q3-batch-consistency':
        payload, rows = consistency(task, records, ('prefix', 'sparse'))
        write_csv(tables / 'q3-batch-consistency.csv', rows)
    elif task == 'q2-grid-performance':
        payload, rows = grid_performance(records + official)
        write_csv(tables / 'q2-grid-performance.csv', rows)
    elif task == 'q4-batch-parameters':
        payload, rows, picks = batch_parameters(records, spec, expected_workloads, workload_classes=workload_classes,
                                                workload_beams=workload_beams)
        write_csv(tables / 'q4-batch-parameters.csv', rows)
        write_csv(tables / 'q4-recommendation.csv', picks)
    elif task == 'q5-batch-performance':
        payload, rows = batch_performance(records + official)
        q4 = q4_recommendation or {}
        mp = measured_params or {}
        has_scattered = any(r.get('pattern_class') == 'scattered' for r in rows)
        p_cont_cfg = mp.get('prefix_continuous_cache_bytes', mp.get('prefix_cache_bytes'))
        p_scat_cfg = mp.get('prefix_scattered_cache_bytes')
        p0_rows = [r for r in rows if r['method'] == 'prefix-0']
        prefix_rows = [r for r in rows if r['method'] == 'prefix']
        ps_rows = [r for r in rows if r['method'] == 'prefix-scattered']
        sparse_rows = [r for r in rows if r['method'] == 'sparse']
        dedup_cont = bool(has_scattered and p_cont_cfg is not None and p_scat_cfg is not None and p_scat_cfg == p_cont_cfg)
        dedup_p0 = bool(has_scattered and p_scat_cfg == 0 and bool(p0_rows))
        configured = {'prefix_cache_bytes': p_cont_cfg, 'sparse_stride': mp.get('sparse_stride')}
        if has_scattered or p_scat_cfg is not None:
            configured['prefix_scattered_cache_bytes'] = p_scat_cfg
        q4_cont = q4.get('prefix_continuous_cache_bytes', q4.get('prefix_cache_bytes'))
        q4_scat = q4.get('prefix_scattered_cache_bytes')
        q4_stride = q4.get('sparse_stride')
        for r in p0_rows:
            r['uses_q4_recommendation'] = ((r['prefix_cache_bytes'] == q4_scat)
                                           if (dedup_p0 and r.get('pattern_class') == 'scattered' and q4_scat is not None)
                                           else None)
        for r in prefix_rows:
            r['uses_q4_recommendation'] = (r['prefix_cache_bytes'] == q4_cont) if q4_cont is not None else None
        for r in ps_rows:
            r['uses_q4_recommendation'] = (r['prefix_cache_bytes'] == q4_scat) if q4_scat is not None else None
        for r in sparse_rows:
            r['uses_q4_recommendation'] = (r['sparse_stride'] == q4_stride) if q4_stride is not None else None
        matches: dict = {
            'prefix_cache_bytes': (all(r['uses_q4_recommendation'] for r in prefix_rows)
                                   if prefix_rows and q4_cont is not None else None),
            'sparse_stride': (all(r['uses_q4_recommendation'] for r in sparse_rows)
                              if sparse_rows and q4_stride is not None else None),
        }
        if has_scattered or ps_rows or q4_scat is not None:
            if ps_rows:
                matches['prefix_scattered_cache_bytes'] = (all(r['uses_q4_recommendation'] for r in ps_rows)
                                                           if q4_scat is not None else None)
            elif dedup_cont:
                scat_prefix_rows = [r for r in prefix_rows if r.get('pattern_class') == 'scattered']
                matches['prefix_scattered_cache_bytes'] = (
                    all(r['prefix_cache_bytes'] == q4_scat for r in scat_prefix_rows)
                    if scat_prefix_rows and q4_scat is not None else None)
            elif dedup_p0:
                scat_p0_rows = [r for r in p0_rows if r.get('pattern_class') == 'scattered']
                matches['prefix_scattered_cache_bytes'] = (
                    all(r['prefix_cache_bytes'] == q4_scat for r in scat_p0_rows)
                    if scat_p0_rows and q4_scat is not None else None)
            else:
                matches['prefix_scattered_cache_bytes'] = False if (has_scattered and q4_scat is not None) else None
        param_check = {'source': parameter_source(prefix_rows + ps_rows + sparse_rows), 'configured': configured,
                       'q4_recommendation': q4, 'matches': matches}
        if has_scattered or ps_rows or p_scat_cfg is not None or q4_scat is not None:
            param_check['prefix_scattered_same_as_continuous'] = dedup_cont
            param_check['prefix_scattered_same_as_prefix0'] = dedup_p0
        payload['parameter_check'] = param_check
        write_csv(tables / 'q5-batch-performance.csv', rows)
    elif task == 'q5b-speed-sensitivity':
        payload, rows = speed_sensitivity(records, spec=spec, q4_recommendation=q4_recommendation,
                                          measured_params=measured_params)
        write_csv(tables / 'q5b-speed-sensitivity.csv', rows)
    elif task == 'q5c-lossy-comparison':
        payload, rows = lossy_comparison(records + official, spec=spec, q4_recommendation=q4_recommendation,
                                         measured_params=measured_params)
        write_csv(tables / 'q5c-lossy-comparison.csv', rows)
    else:
        raise KeyError(task)
    for layer, rows in (('swift_side', records), ('baseline', official)):
        dates = sorted(r['recorded_utc'] for r in rows if r.get('recorded_utc'))
        payload[layer + '_observation_utc'] = [dates[0], dates[-1]] if dates else []
    payload['missing_official_units'] = missing_official or []
    if task != 'a0-anchor':
        payload['unfinished_swift_units'] = missing_swift or []
    payload['check_failures'] = [
        {k: r.get(k) for k in ('uid', 'block', 'check', 'peer_check', 'pair')} for r in records
        if ((r.get('check') or {}).get('violations')
            or (r.get('peer_check') or {}).get('violations')
            or r.get('pair', {}).get('identical') is False)]
    payload['task'] = task
    payload['records'] = len(records)
    payload['baseline_records'] = len(official)
    (data / f'{task}.json').write_text(json.dumps(payload, indent=1) + '\n')
    return payload
