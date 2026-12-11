"""q6x-reanalysis: derived tables from the current exports of this profile (``results/data``, ``results/tables``).

Nothing is executed and the exports are only read. Sections:

  speedup_anchor
             per Q5 unit at ``reference_workers``: S_first, S_followup, S_cumulative and the S_cumulative of
             ``prefix-0`` of the same workload; the Q2 serial official/nonreuse anchor (same-structure ratio).
  late       mean follow-up time (median and quartile envelope) of the batches from ``late_batches_from`` on,
             SWIFT and official, derived from exported per-batch quartiles.
  rule       retrospective strategy-selection analysis on deduplicated Q5, Q5b and Q5c workloads across their
             common strategies:
               - per-strategy defaults (overall and split by lossless CVW / lossy CVWT);
               - empirical two-feature rule ``(medium, pattern)`` with leave-one-scene-out validation;
               - a separate zero-parameter mechanistic post-tracing check (``CVW -> prefix``, ``CVWT`` choosing
                 ``sparse`` when ``sparse_checkpoint_bytes <= 2 * prefix_budget``), flagged when checkpoint sizes
                 separate the two waveguides 1:1.
  memory     per-(scene, medium) memory constants for G (prefix-0 RSS), Prefix (hot-cache peak, event-prefix
             capacity, and delta RSS over prefix-0) and Sparse checkpoints, per element and per frequency, combining
             Q5 (CVW) and Q5c (CVWT).
  win_tie_loss
             deduplicated win/tie/loss counts from the paired quartiles using a symmetric multiplicative tie band
             ``[1 / tie_band, tie_band]`` (win: q3 < 1 / tie_band, loss: q1 > tie_band).
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

from .. import config, export
from . import common

TASK = 'q6x-reanalysis'
SOURCES = ('q5-batch-performance', 'q5b-speed-sensitivity', 'q5c-lossy-comparison')


def validate(settings: dict, spec: dict) -> None:
    common.positive_int(spec, 'reference_workers', TASK)
    if type(spec.get('late_batches_from')) is not int or spec['late_batches_from'] < 1:
        raise ValueError(f'{TASK}: late_batches_from must be a positive integer')
    band = spec.get('tie_band', 1.0)
    if isinstance(band, bool) or not isinstance(band, (int, float)) or not math.isfinite(band) or band < 1.0:
        raise ValueError(f'{TASK}: tie_band must be a finite number >= 1.0')


def plan(settings: dict, spec: dict) -> dict:
    validate(settings, spec)
    return {'executions': 0, 'reads': [f'results/tables/{s}.csv' for s in SOURCES]
            + ['results/data/q5-batch-performance.json', 'results/tables/q2-grid-performance.csv']}


def run(ctx, spec: dict, *, resume: bool = False, log=print) -> int:
    validate(ctx.settings, spec)
    return 0


# ---------------------------------------------------------------- pure helpers ----


def num(value):
    if value in (None, '', 'None'):
        return None
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def read_rows(path: Path) -> list[dict]:
    if not path.is_file() or not path.stat().st_size:
        return []
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def strategy_name(row: dict) -> str | None:
    """'prefix-<MiB>' or 'sparse-<stride>' from the method and the parameter columns of an export row."""
    method = row.get('method', '')
    if method.startswith('prefix'):
        b = num(row.get('prefix_cache_bytes'))
        return None if b is None else f'prefix-{int(b) >> 20}'
    if method == 'sparse':
        s = num(row.get('sparse_stride'))
        return None if s is None else f'sparse-{int(s)}'
    return None


def scene_of(row: dict) -> str:
    return row.get('base_scene') or row.get('scene') or row.get('workload', '').split(' ')[0]


def raw_scene_of(row: dict) -> str:
    return row.get('scene') or row.get('workload', '').split(' ')[0]


def workload_table(sources: dict[str, list[dict]], workers: int, *, deduplicate: bool = True) -> tuple[dict, int]:
    """Build workload table across sources, optionally deduplicating identical ``(workload, medium)`` entries across
    Q5/Q5b/Q5c (canonical priority: Q5 -> Q5b -> Q5c). Returns ``(table, duplicates_dropped)``."""
    out: dict = {}
    seen_canonical: dict[tuple[str, str], tuple[str, str]] = {}
    duplicates = 0
    for task in SOURCES:
        rows = sources.get(task, [])
        # Group rows of this task by workload first so partial duplicates are handled atomically.
        by_wl: dict[str, list[dict]] = {}
        for row in rows:
            if int(num(row.get('workers')) or 0) != workers:
                continue
            by_wl.setdefault(row['workload'], []).append(row)
        for wl, wrows in by_wl.items():
            times: dict[str, float] = {}
            ckpt_bytes = None
            max_prefix_bytes = 0
            medium = None
            pattern_raw = None
            scene = None
            for row in wrows:
                name = strategy_name(row)
                t = num(row.get('cumulative_s'))
                if name is None or t is None or t <= 0:
                    continue
                times[name] = t
                if medium is None:
                    medium = row.get('medium') or 'CVW'
                if pattern_raw is None:
                    pattern_raw = row.get('pattern_class') or 'continuous'
                if scene is None:
                    scene = scene_of(row)
                if row.get('method') == 'sparse':
                    cb = num(row.get('sparse_checkpoint_bytes'))
                    if cb is not None and cb > 0:
                        ckpt_bytes = cb
                pb = num(row.get('prefix_cache_bytes'))
                if pb is not None and pb > max_prefix_bytes:
                    max_prefix_bytes = int(pb)
            if not times:
                continue
            canonical = (wl, medium or 'CVW')
            if deduplicate and canonical in seen_canonical:
                duplicates += 1
                continue
            key = (task, wl)
            seen_canonical[canonical] = key
            out[key] = {
                'task': task, 'workload': wl, 'scene': scene, 'medium': medium or 'CVW',
                'pattern_raw': pattern_raw or 'continuous',
                'pattern': 'scattered' if pattern_raw == 'scattered' else 'continuous',
                'checkpoint_bytes': ckpt_bytes, 'max_prefix_bytes': max_prefix_bytes,
                'times': times,
            }
    return out, duplicates


def common_strategies(table: dict) -> list[str]:
    sets = [set(e['times']) for e in table.values()]
    return sorted(set.intersection(*sets)) if sets else []


def common_prefix_budget_bytes(strategies: list[str]) -> int:
    budgets = []
    for s in strategies:
        if s.startswith('prefix-'):
            try:
                mib = int(s.split('-', 1)[1])
                if mib > 0:
                    budgets.append(mib << 20)
            except ValueError:
                pass
    return max(budgets) if budgets else (2048 << 20)


def group_static(entry: dict) -> tuple[str, str]:
    return ('lossless' if entry['medium'] == 'CVW' else 'lossy', entry['pattern'])


def _group_label(group: tuple[str, ...]) -> str:
    return '/'.join(group)


def all_default_scores(table: dict, strategies: list[str]) -> dict:
    """Worst-case and median regret of every common strategy as a single default, overall and by medium."""
    subsets = {
        'all': list(table.values()),
        'lossless': [e for e in table.values() if e['medium'] == 'CVW'],
        'lossy': [e for e in table.values() if e['medium'] != 'CVW'],
    }
    out = {}
    for s in strategies:
        entry = {}
        for label, sub in subsets.items():
            if not sub:
                continue
            r = [e['times'][s] / min(e['times'][x] for x in strategies) - 1.0 for e in sub]
            entry[label] = {'workloads': len(r), 'worst_regret': max(r), 'median_regret': statistics.median(r)}
        out[s] = entry
    return out


def mechanistic_post_trace_check(table: dict, strategies: list[str], budget_bytes: int) -> dict:
    """Zero-parameter mechanistic heuristic: ``CVW -> largest prefix``; ``CVWT -> sparse`` if
    ``sparse_checkpoint_bytes <= 2 * budget_bytes`` else ``largest prefix``.

    Explicitly records whether ``sparse_checkpoint_bytes <= 2 * budget_bytes`` maps 1:1 to scene identity in
    ``table`` (which holds on a two-waveguide dataset, preventing LOSO validation of the threshold).
    """
    prefix_s = max((s for s in strategies if s.startswith('prefix-') and s != 'prefix-0'), default=None)
    sparse_s = next((s for s in strategies if s.startswith('sparse-')), None)
    if not prefix_s or not sparse_s or not table:
        return {}
    threshold = 2.0 * budget_bytes
    regret_vals = []
    by_scene_bucket: dict[str, set[str]] = {}
    ckpt_values: set[int] = set()
    for e in table.values():
        cb = e.get('checkpoint_bytes')
        if cb is not None:
            ckpt_values.add(int(cb))
        bucket = 'unknown' if cb is None else ('compact' if cb <= threshold else 'large')
        by_scene_bucket.setdefault(e['scene'], set()).add(bucket)
        if e['medium'] == 'CVW':
            pick = prefix_s
        else:
            pick = sparse_s if bucket == 'compact' else prefix_s
        best = min(e['times'][x] for x in strategies)
        regret_vals.append(e['times'][pick] / best - 1.0)
    buckets_seen = {b for bs in by_scene_bucket.values() for b in bs if b != 'unknown'}
    one_to_one = (len(by_scene_bucket) > 0 and len(buckets_seen) == len(by_scene_bucket)
                  and all(len(bs) == 1 for bs in by_scene_bucket.values()))
    return {
        'rule': f'CVW -> {prefix_s}; lossy & sparse_checkpoint_bytes <= 2 * {budget_bytes >> 20} MiB -> {sparse_s}, else {prefix_s}',
        'threshold_bytes': int(threshold),
        'workloads': len(regret_vals),
        'worst_regret': max(regret_vals),
        'median_regret': statistics.median(regret_vals),
        'distinct_scenes': len(by_scene_bucket),
        'distinct_checkpoint_sizes': len(ckpt_values),
        'separates_scenes_one_to_one': one_to_one,
        'loso_validatable': not one_to_one and len(by_scene_bucket) > 2,
        'caveat': ('checkpoint_size separates the two scenes 1:1 (only 2 distinct checkpoint sizes), so this '
                   'threshold is diagnostic only and cannot be validated by leave-one-scene-out cross-validation'
                   if one_to_one else None),
    }


def regrets(table: dict, rule: dict, strategies: list[str], group_fn) -> list[float]:
    """T(rule) / min over the common strategies - 1 for every workload whose group the rule covers."""
    out = []
    for e in table.values():
        choice = rule.get(group_fn(e))
        if choice is None:
            continue
        best = min(e['times'][s] for s in strategies)
        out.append(e['times'][choice] / best - 1.0)
    return out


def best_rule(table: dict, strategies: list[str], group_fn=group_static) -> tuple[dict, dict]:
    """Per-group minimax rule: each group picks the strategy minimizing ``(worst_regret, median_regret, mean_regret)``
    within that group, avoiding arbitrary ties masked by another group's larger worst-case regret."""
    by_group: dict[tuple[str, ...], list[dict]] = {}
    for e in table.values():
        by_group.setdefault(group_fn(e), []).append(e)
    rule = {}
    for g in sorted(by_group):
        entries = by_group[g]
        best = None
        for s in strategies:
            gr = [e['times'][s] / min(e['times'][x] for x in strategies) - 1.0 for e in entries]
            score = (max(gr), statistics.median(gr), statistics.fmean(gr))
            if best is None or score < best[1]:
                best = (s, score)
        rule[g] = best[0]
    r = regrets(table, rule, strategies, group_fn)
    return rule, {'worst_regret': max(r), 'median_regret': statistics.median(r)}


def best_default(table: dict, strategies: list[str]) -> tuple[str, dict]:
    best = None
    for s in strategies:
        r = [e['times'][s] / min(e['times'][x] for x in strategies) - 1.0 for e in table.values()]
        score = (max(r), statistics.median(r))
        if best is None or score < best[1]:
            best = (s, score)
    return best[0], {'worst_regret': best[1][0], 'median_regret': best[1][1]}


def leave_one_scene_out(table: dict, strategies: list[str], group_fn=group_static, *,
                        rule_kind: str = 'static') -> list[dict]:
    out = []
    for scene in sorted({e['scene'] for e in table.values()}):
        train = {k: e for k, e in table.items() if e['scene'] != scene}
        test = {k: e for k, e in table.items() if e['scene'] == scene}
        if not train or not test:
            continue
        rule, _ = best_rule(train, strategies, group_fn)
        uncovered = sorted({group_fn(e) for e in test.values()} - set(rule))
        default, _ = best_default(train, strategies)
        rule = {**rule, **{g: default for g in uncovered}}               # groups absent from training: the default
        r = regrets(test, rule, strategies, group_fn)
        out.append({'rule_kind': rule_kind, 'held_out_scene': scene,
                    'rule': {_group_label(g): s for g, s in rule.items()},
                    'workloads': len(r), 'uncovered_groups': [_group_label(g) for g in uncovered],
                    'fallback_default': default if uncovered else None,
                    'worst_regret': max(r) if r else None, 'median_regret': statistics.median(r) if r else None})
    return out


def classify(q1, q3, band: float = 1.0) -> str | None:
    """Symmetric multiplicative tie band ``[1 / band, band]`` (``band >= 1.0``)."""
    if q1 is None or q3 is None:
        return None
    if band < 1.0:
        raise ValueError('tie_band must be >= 1.0')
    low, high = 1.0 / band, band
    return 'win' if q3 < low else ('loss' if q1 > high else 'tie')


def win_tie_loss(sources: dict[str, list[dict]], workers: int, band: float) -> list[dict]:
    """Deduplicated counts of paired comparisons: each method against prefix-0, and non-zero Prefix against Sparse.

    In Q5b/Q5c, ``prefix-0`` rows also carry ``paired_prefix_over_sparse_session_*`` which is the exact reciprocal
    of ``sparse``'s ``paired_over_prefix0_session_*``; skipping ``prefix-0`` on the ``vs sparse`` column avoids
    double-counting that pair.
    """
    counts: dict = {}
    for task, rows in sources.items():
        for row in rows:
            if int(num(row.get('workers')) or 0) != workers:
                continue
            method = row['method']
            checks = [(f'{method} vs prefix-0', 'paired_over_prefix0_session')]
            if method != 'prefix-0':
                checks.append((f'{method} vs sparse', 'paired_prefix_over_sparse_session'))
            for label, prefix in checks:
                c = classify(num(row.get(f'{prefix}_q1')), num(row.get(f'{prefix}_q3')), band)
                if c is None:
                    continue
                entry = counts.setdefault((task, label), {'task': task, 'comparison': label, 'win': 0, 'tie': 0,
                                                          'loss': 0})
                entry[c] += 1
    return sorted(counts.values(), key=lambda e: (e['task'], e['comparison']))


def speedup_anchor_rows(q5: list[dict], workers: int) -> list[dict]:
    by_workload = export.by_workload([dict(r, wid=r['workload']) for r in q5 if int(num(r.get('workers')) or 0) == workers])
    out = []
    for wid, rows in by_workload.items():
        p0 = next((r for r in rows if r['method'] == 'prefix-0'), {})
        s0 = num(p0.get('S_cumulative'))
        for r in rows:
            s = num(r.get('S_cumulative'))
            out.append({'workload': wid, 'method': r['method'], 'strategy': strategy_name(r),
                        'S_first': num(r.get('S_first')), 'S_followup': num(r.get('S_followup')),
                        'S_cumulative': s, 'S_cumulative_prefix0': s0,
                        'over_prefix0': s / s0 if s and s0 else None,
                        'T1_s': num(r.get('T1_s')), 'followup_mean_s': num(r.get('followup_mean_s')),
                        'cumulative_s': num(r.get('cumulative_s'))})
    return out


def q2_anchor(q2: list[dict]) -> dict:
    """Serial official / nonreuse medians: the same one-process-per-run structure for both programs."""
    ratios = []
    for wid, rows in export.by_workload([dict(r, wid=r['workload']) for r in q2 if r.get('group') == 'serial']).items():
        off = next((num(r['median_s']) for r in rows if r['method'] == 'official'), None)
        non = next((num(r['median_s']) for r in rows if r['method'] == 'nonreuse'), None)
        if off and non:
            ratios.append({'workload': wid, 'official_over_nonreuse': off / non})
    values = [r['official_over_nonreuse'] for r in ratios]
    return {'rows': ratios, 'min': min(values) if values else None, 'max': max(values) if values else None}


def _mean_quartile_slice(items: list[dict]) -> dict:
    """Average exported per-batch ``median``/``q1``/``q3`` across a slice of batches."""
    out = {}
    for k in ('median', 'q1', 'q3'):
        vals = [q.get(k) for q in items if q.get(k) is not None]
        out[k] = statistics.fmean(vals) if vals else None
    out['n'] = sum(1 for q in items if q.get('median') is not None)
    return out


def late_followup(q5_data: dict, start: int, workers: int) -> list[dict]:
    out = []
    for wid, w in q5_data.get('workloads', {}).items():
        for uid, u in w.get('units', {}).items():
            if u.get('workers') != workers:
                continue
            swift_pb = u['swift_quartiles_s']['per_batch']
            off_pb = u.get('official_quartiles_s', {}).get('per_batch', [])
            early = _mean_quartile_slice(swift_pb[1:start])
            early_off = _mean_quartile_slice(off_pb[1:start])
            early_ratio = (export.ratio_summary(early_off, early)
                           if early_off.get('median') and early.get('median') else {})
            late = _mean_quartile_slice(swift_pb[start:])
            late_off = _mean_quartile_slice(off_pb[start:])
            ratio = (export.ratio_summary(late_off, late)
                     if late_off.get('median') and late.get('median') else {})
            out.append({'workload': wid, 'method': u['method'], 'batches': len(swift_pb),
                        'late_batches_from': start,
                        'swift_followup_early_mean_s': early.get('median'),
                        'swift_followup_early_q1_s': early.get('q1'),
                        'swift_followup_early_q3_s': early.get('q3'),
                        'official_early_mean_s': early_off.get('median'),
                        'official_early_q1_s': early_off.get('q1'),
                        'official_early_q3_s': early_off.get('q3'),
                        'S_early': early_ratio.get('median'), 'S_early_low': early_ratio.get('low'),
                        'S_early_high': early_ratio.get('high'),
                        'swift_followup_late_mean_s': late.get('median'),
                        'swift_followup_late_q1_s': late.get('q1'),
                        'swift_followup_late_q3_s': late.get('q3'),
                        'official_late_mean_s': late_off.get('median'),
                        'official_late_q1_s': late_off.get('q1'),
                        'official_late_q3_s': late_off.get('q3'),
                        'S_late': ratio.get('median'), 'S_late_low': ratio.get('low'),
                        'S_late_high': ratio.get('high')})
    return out


def _elements_for_scene(settings: dict, scene_id: str, default: int = 2) -> int:
    perf = settings.get('scenes', {}).get('perf', {})
    if scene_id in perf and perf[scene_id].get('elements_m'):
        return len(perf[scene_id]['elements_m'])
    return default


def memory_rows(sources: dict[str, list[dict]], workers: int, settings: dict,
                frequencies: int) -> tuple[list[dict], dict]:
    """Per-(scene, medium) memory constants from Q5 (CVW) and Q5c (lossy CVWT), reporting hot-cache peak,
    event-prefix capacity, actual delta-RSS over prefix-0, and Sparse checkpoints per (element, frequency)."""
    out = []
    seen: set[tuple[str, str, str]] = set()
    for task in ('q5-batch-performance', 'q5c-lossy-comparison'):
        rows_w = [r for r in sources.get(task, []) if int(num(r.get('workers')) or 0) == workers]
        by_wl = export.by_workload([dict(r, wid=r['workload']) for r in rows_w])
        for wid, rows in by_wl.items():
            p0 = next((r for r in rows if r['method'] == 'prefix-0'), {})
            p0_rss = num(p0.get('peak_rss_bytes'))
            for r in rows:
                medium = r.get('medium') or 'CVW'
                method = r['method']
                canonical_method = 'prefix-ample' if method in ('prefix', 'prefix-ample') else method
                dedup_key = (wid, medium, canonical_method)
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)
                scene = raw_scene_of(r)
                base_scene = scene_of(r)
                elements = _elements_for_scene(settings, scene, _elements_for_scene(settings, base_scene))
                per = elements * frequencies
                rss = num(r.get('peak_rss_bytes'))
                delta_rss = (rss - p0_rss) if (rss is not None and p0_rss is not None) else None
                hc_b = num(r.get('hot_cache_peak_bytes'))
                ev_b = num(r.get('prepared_event_prefix_bytes'))
                ckpt_b = num(r.get('sparse_checkpoint_bytes'))
                out.append({
                    'source_task': task, 'workload': wid, 'scene': scene, 'base_scene': base_scene,
                    'medium': medium, 'method': method, 'elements': elements, 'frequencies': frequencies,
                    'peak_rss_bytes': rss, 'prefix0_peak_rss_bytes': p0_rss,
                    'delta_rss_over_prefix0_bytes': delta_rss,
                    'hot_cache_peak_bytes': hc_b, 'event_prefix_bytes': ev_b, 'checkpoint_bytes': ckpt_b,
                    'prefix0_rss_bytes_per_element': p0_rss / elements if p0_rss else None,
                    'hot_cache_bytes_per_element_frequency': hc_b / per if hc_b else None,
                    'event_prefix_bytes_per_element_frequency': ev_b / per if ev_b else None,
                    'delta_rss_bytes_per_element_frequency': (delta_rss / per if delta_rss and delta_rss > 0 else None),
                    'checkpoint_bytes_per_element_frequency': ckpt_b / per if ckpt_b else None,
                })

    def med(subset, key):
        v = [r[key] for r in subset if r.get(key) is not None and r[key] > 0]
        return statistics.median(v) if v else None

    by_sm: dict[tuple[str, str], list[dict]] = {}
    for r in out:
        by_sm.setdefault((r['base_scene'], r['medium']), []).append(r)

    per_scene_medium = {}
    for (bscene, medium), srows in sorted(by_sm.items()):
        p0_s = [r for r in srows if r['method'] == 'prefix-0']
        p_amp = [r for r in srows if r['method'] in ('prefix', 'prefix-ample')]
        sp_s = [r for r in srows if r['method'] == 'sparse']
        per_scene_medium[f'{bscene}/{medium}'] = {
            'base_scene': bscene, 'medium': medium,
            'elements': srows[0]['elements'], 'frequencies': frequencies,
            'prefix0_peak_rss_median_bytes': med(p0_s, 'peak_rss_bytes'),
            'prefix0_rss_per_element_median_bytes': med(p0_s, 'prefix0_rss_bytes_per_element'),
            'prefix_hot_cache_per_ef_median_bytes': med(p_amp, 'hot_cache_bytes_per_element_frequency'),
            'prefix_event_capacity_per_ef_median_bytes': med(p_amp, 'event_prefix_bytes_per_element_frequency'),
            'prefix_delta_rss_per_ef_median_bytes': med(p_amp, 'delta_rss_bytes_per_element_frequency'),
            'sparse_checkpoint_per_ef_median_bytes': med(sp_s, 'checkpoint_bytes_per_element_frequency'),
            'sparse_delta_rss_per_ef_median_bytes': med(sp_s, 'delta_rss_bytes_per_element_frequency'),
        }
    formula = {
        'frequencies': frequencies,
        'by_scene_medium': per_scene_medium,
        'form': 'M(scene, medium) ~ E * m_G(scene, medium) + E * F * m_state(scene, medium), reported per (scene, medium)',
    }
    return out, formula


# ---------------------------------------------------------------------- export ----


def export_results(ctx, spec: dict, *, log=print) -> int:
    validate(ctx.settings, spec)
    base = config.base_dir(ctx.settings) / 'results'
    sources = {t: read_rows(base / 'tables' / f'{t}.csv') for t in SOURCES}
    missing = [t for t, rows in sources.items() if not rows]
    q2 = read_rows(base / 'tables' / 'q2-grid-performance.csv')
    q5_path = base / 'data' / 'q5-batch-performance.json'
    q5_data = json.loads(q5_path.read_text()) if q5_path.is_file() else {}
    workers = spec['reference_workers']
    table, duplicates_dropped = workload_table(sources, workers, deduplicate=True)
    strategies = common_strategies(table)
    budget_bytes = common_prefix_budget_bytes(strategies)
    rule_st, rule_st_score = best_rule(table, strategies, group_static) if strategies else ({}, {})
    default, default_score = best_default(table, strategies) if strategies else (None, {})
    defaults = all_default_scores(table, strategies) if strategies else {}
    loso_st = leave_one_scene_out(table, strategies, group_static, rule_kind='static-2feature') if strategies else []
    mech = mechanistic_post_trace_check(table, strategies, budget_bytes) if strategies else {}
    q5_task = ctx.settings['tasks'].get('q5-batch-performance', {})
    memory, formula = memory_rows(sources, workers, ctx.settings, q5_task.get('frequency_count', 128))
    payload = {
        'task': TASK, 'spec': spec, 'missing_sources': missing,
        'speedup_anchor': {'rows': speedup_anchor_rows(sources['q5-batch-performance'], workers),
                           'q2_serial_anchor': q2_anchor(q2)},
        'late': {'note': 'aggregated from exported per-batch quartiles in q5-batch-performance.json; disjoint '
                         'calibration follow-up S_early covers groups 2-8 (0-based 1-7) and held-out S_late covers '
                         'groups 9-16 (0-based 8-15); official batches are linearly interpolated between timed '
                         'batches 0, 7, 15 (0, 4, 7, 11, 15 on patrol)',
                 'rows': late_followup(q5_data, spec['late_batches_from'], workers)},
        'rule': {
            'features': ['medium (lossless CVW / lossy)', 'pattern (continuous / scattered)'],
            'strategies': strategies, 'workloads': len(table), 'duplicates_dropped': duplicates_dropped,
            'workloads_by_task': {t: sum(1 for e in table.values() if e['task'] == t) for t in SOURCES},
            'rule': {_group_label(g): s for g, s in rule_st.items()}, 'rule_score': rule_st_score,
            'default': default, 'default_score': default_score, 'all_defaults': defaults,
            'leave_one_scene_out': loso_st,
            'mechanistic_post_trace_check': mech,
        },
        'memory': {'rows': memory, 'formula': formula},
        'win_tie_loss': win_tie_loss(sources, workers, spec.get('tie_band', 1.0)),
    }
    results = common.results_root(ctx.settings)
    common.write_json(results / 'data' / f'{TASK}.json', payload)
    export.write_csv(results / 'tables' / 'q6x-speedup-anchor.csv', payload['speedup_anchor']['rows'])
    export.write_csv(results / 'tables' / 'q6x-late.csv', payload['late']['rows'])
    export.write_csv(results / 'tables' / 'q6x-memory.csv', memory)
    export.write_csv(results / 'tables' / 'q6x-win-tie-loss.csv', payload['win_tie_loss'])
    export.write_csv(results / 'tables' / 'q6x-rule-loso.csv', loso_st)
    if missing:
        log(f'[{TASK}] missing exports: {", ".join(missing)}')
    return 4 if missing or not strategies else 0
