"""Pure-logic tests of the Q6 control and analysis subtasks (no solver runs)."""
import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

from support import CONFIG
from swift_evidence import baseline, config, executor, q6
from swift_evidence.q6 import arrivals, common, cost, fan, fields, oneshot, peer, reanalysis, seabed


def load(profile='full'):
    return config.load(CONFIG, profile)


def q6s(profile='full'):
    s = load(profile)
    return s, common.q6_settings(s)


class ConfigTests(unittest.TestCase):
    def test_every_configured_subtask_validates_in_both_profiles(self):
        for profile in config.PROFILES:
            s = load(profile)
            q6.validate_all(s)
            self.assertEqual(q6.configured(s), list(common.IDS))

    def test_rf_scenes_copy_their_base_and_override_listed_keys(self):
        s, qs = q6s()
        perf = qs['scenes']['perf']
        for sid, base in (('deep-munk-rf', 'deep-munk'), ('shallow-waveguide-rf', 'shallow-waveguide')):
            self.assertEqual(perf[sid]['ssp_opt'], 'CVM')
            self.assertEqual(perf[sid]['bottom'], [1600.0, 1.8, 0.275])
            self.assertEqual(perf[sid]['title'], sid)
            self.assertEqual(perf[sid]['tracks'], perf[base]['tracks'])
            self.assertEqual(perf[sid]['elements_m'], perf[base]['elements_m'])
        self.assertNotIn('deep-munk-rf', s['scenes']['perf'])              # the main settings stay unchanged

    def test_scene_errors(self):
        s = load()
        bad = copy.deepcopy(s)
        bad['q6']['scenes']['x'] = {'base': 'nope', 'title': 'x'}
        with self.assertRaises(ValueError):
            common.scene_specs(bad)
        bad = copy.deepcopy(s)
        bad['q6']['scenes']['deep-munk'] = {'base': 'deep-munk', 'title': 'y'}
        with self.assertRaises(ValueError):
            common.scene_specs(bad)
        bad = copy.deepcopy(s)
        bad['q6']['scenes']['z'] = {'base': 'deep-munk'}
        with self.assertRaises(ValueError):                                 # same title as its base
            common.scene_specs(bad)

    def test_generated_rf_environment_writes_the_db_per_metre_option(self):
        _, qs = q6s()
        from swift_evidence import workloads
        scene, _ = workloads.perf_scene(qs, 'shallow-waveguide-rf', session=True)
        text = scene.env_text(frequency=100, beams=11, mode='C', beam='hat')
        self.assertIn("'CVM'", text.splitlines()[3])
        self.assertIn('1600 0.0 1.8 0.275 0.0 /', text)

    def test_short_ids_and_missing_sections(self):
        self.assertEqual(common.resolve_id('q6c'), 'q6c-frequency-seabed')
        with self.assertRaises(KeyError):
            common.resolve_id('q7')
        s = load()
        s = dict(s, q6={})
        self.assertEqual(q6.configured(s), [])
        with self.assertRaises(KeyError):
            common.task_spec(s, 'q6a-field-rays')

    def test_existing_tasks_are_not_changed(self):
        s = load()
        self.assertNotIn('q6a-field-rays', s['tasks'])
        self.assertEqual(executor.DUAL_CHECK_TASKS[0], 'q5c-lossy-comparison')


class FieldTests(unittest.TestCase):
    def setUp(self):
        self.s, self.qs = q6s()
        self.spec = common.task_spec(self.s, fields.TASK)

    def test_field_workload_uses_the_q2_fan_and_dense_receivers(self):
        w = fields.field_workload(self.qs, self.spec, 'deep-munk')
        self.assertEqual((w.n_rays, len(w.ranges_km), len(w.depths_m)), (6001, 600, 499))
        self.assertIn(1000.0, w.depths_m)
        self.assertAlmostEqual(w.ranges_km[1] - w.ranges_km[0], 0.05)
        sw = fields.field_workload(self.qs, self.spec, 'shallow-waveguide')
        self.assertIn(50.0, sw.depths_m)
        self.assertEqual(sw.n_rays, 4001)

    def test_validation_checks_line_depth_and_ray_frequency(self):
        bad = copy.deepcopy(self.spec)
        bad['receivers']['deep-munk']['line_depth_m'] = 9999.0
        with self.assertRaises(ValueError):
            fields.validate(self.qs, bad)
        bad = copy.deepcopy(self.spec)
        bad['ray_frequency_hz'] = 0
        with self.assertRaises(ValueError):
            fields.validate(self.qs, bad)
        bad = copy.deepcopy(self.spec)
        bad['tl_floor_db'] = -1.0
        with self.assertRaises(ValueError):
            fields.validate(self.qs, bad)
        bad = copy.deepcopy(self.spec)
        bad['frequencies_hz'] = [100]
        with self.assertRaises(ValueError):
            fields.validate(self.qs, bad)

    def test_ray_environment(self):
        w = fields.ray_workload(self.qs, self.spec, 'deep-munk')
        text = baseline.expected_env(w, w.frequencies[0], None)
        lines = text.splitlines()
        self.assertIn("'RG'", lines)
        self.assertEqual(lines[lines.index("'RG'") + 1], '61')

    def test_tl_difference_counts_only_cells_above_the_floor(self):
        import numpy as np
        a = np.array([1.0, 1e-3, 1e-7, 0.0], complex)
        b = a * np.array([1.0, 10 ** (-0.5 / 20), 1.0, 1.0])
        out = fields.tl_difference(a, b, 100.0)
        self.assertEqual((out['cells'], out['counted']), (4, 2))
        self.assertAlmostEqual(out['max_db'], 0.5)

    def test_ray_comparison_and_arrays(self):
        rays = [(-10.0, 1, 2, [(0.0, 1000.0), (5.0, 1001.0)]), (10.0, 0, 1, [(0.0, 1000.0)])]
        self.assertTrue(fields.compare_rays(rays, list(rays))['bitwise'])
        moved = [rays[0], (10.0, 0, 1, [(0.0, 1000.5)])]
        out = fields.compare_rays(rays, moved)
        self.assertEqual((out['rays_not_bitwise'], out['max_point_diff_m'], out['point_count_mismatch']), (1, 0.5, 0))
        shorter = [rays[0], (10.0, 0, 1, [(0.0, 1000.0), (1.0, 1001.0)])]
        mismatch = fields.compare_rays(rays, shorter)
        self.assertEqual((mismatch['point_count_mismatch'], mismatch['max_point_diff_m']), (1, None))
        self.assertFalse(fields.compare_rays(rays, rays[:1])['ok'])
        arr = fields.ray_arrays(rays)
        self.assertEqual(arr['offsets'].tolist(), [0, 2, 3])
        self.assertEqual(arr['top_bounces'].tolist(), [1, 0])


def record(uid, method, block, *, session='s', **extra):
    return {'uid': uid, 'wid': uid.split(':')[0], 'method': method, 'block': block, 'kind': 'unit', 'status': 'PASS',
            'warmup': False, 'measurement_session': session, **extra}


class CostTests(unittest.TestCase):
    def setUp(self):
        self.s, self.qs = q6s('verification')
        self.spec = common.task_spec(self.s, cost.TASK)

    def test_plan_arms_and_two_source_references(self):
        p = cost.build_plan(self.qs, self.spec)
        w, units = p[0]
        self.assertEqual([u.method for u in units], list(cost.ARMS))
        self.assertEqual(units[-1].params, {'projection': 'prefix', 'prefix_cache_bytes': 0})
        runs = baseline.ref_runs(self.qs, cost.reference_items(p), common.root(self.s, cost.TASK) / 'refs')
        self.assertEqual(len(runs), len(w.frequencies) * len(p))
        env = baseline.expected_env(w, w.frequencies[0], 0).splitlines()
        self.assertIn('2', env)                                            # both elements as sources in one process

    def test_decomposition_telescopes_and_guards_partial_chain(self):
        walls = {'official': [10.0, 12.0], 'swift-pool': [5.0, 6.0], 'swift-group': [1.0, 1.2]}
        recs = []
        for method, (first, last) in walls.items():
            for b, scale in ((1, 1.0), (2, 1.1)):
                recs.append(record(f'w:{method}:w8', method, b, batch_indices=[0, 3],
                                   batch_walls_s=[first * scale, last * scale], batch_count=4))
        for b, scale in ((1, 1.0), (2, 1.05)):
            recs.append(record('w:prefix-0:w8', 'prefix-0', b, batch_count=4,
                               extra={'first_batch_total_s': 0.5 * scale, 'followup_s': [0.1, 0.1, 0.1]}))
        data, rows = cost.decompose(recs)
        entry = data['w']
        self.assertEqual(entry['batches'], 4)
        self.assertLess(entry['chain_identity_relative_error'], 1e-12)
        self.assertEqual(len(rows), 4)
        direct = next(r for r in rows if r['numerator'] == 'official' and r['denominator'] == 'prefix-0')
        official = (44.0 + 44.0 * 1.1) / 2                                 # interpolated 10, 10.67, 11.33, 12
        session = (0.8 + 0.825) / 2
        self.assertAlmostEqual(direct['S_cumulative'], official / session)
        self.assertEqual(direct['paired_n'], 2)
        # Missing an intermediate arm leaves chain_product unset rather than folding direct into it.
        partial = [r for r in recs if r['method'] != 'swift-pool']
        pdata, _ = cost.decompose(partial)
        self.assertIsNone(pdata['w']['chain_product'])
        self.assertIsNotNone(pdata['w']['direct'])


class SeabedTests(unittest.TestCase):
    def test_units_parameters_and_dual_check(self):
        s, qs = q6s()
        spec = common.task_spec(s, seabed.TASK)
        p = seabed.build_plan(qs, spec)
        self.assertEqual(len(p), 16)
        media = {w.scene.scene_id: w.medium for w, _ in p}
        self.assertEqual(media['deep-munk-rf'], 'CVM')
        self.assertEqual(media['deep-munk'], 'CVW')
        for w, units in p:
            self.assertEqual(w.task, seabed.TASK)
            self.assertTrue(executor.needs_dual_session_check(w))
            methods = {u.method: u.params for u in units}
            self.assertEqual(set(methods), {'ref', 'prefix-0', 'prefix-tight', 'prefix-ample', 'sparse'})
            self.assertEqual(methods['sparse'], {'stride': 16})
            self.assertEqual(methods['prefix-ample']['prefix_cache_bytes'], 2048 << 20)
        rf = next(w for w, _ in p if w.scene.scene_id == 'shallow-waveguide-rf')
        self.assertEqual(rf.base_scene, 'shallow-waveguide')

    def test_rf_scene_must_use_db_per_metre(self):
        s = load()
        bad = copy.deepcopy(s)
        bad['q6']['scenes']['deep-munk-rf']['ssp_opt'] = 'CVWT'
        with self.assertRaises(ValueError):
            seabed.validate(common.q6_settings(bad), common.task_spec(bad, seabed.TASK))


class OneshotTests(unittest.TestCase):
    def test_lattice_and_two_source_references(self):
        s, qs = q6s()
        spec = common.task_spec(s, oneshot.TASK)
        p = oneshot.build_plan(qs, spec)
        w, units = p[0]
        g = oneshot.oneshot_workload(w)
        self.assertEqual((g.kind, len(g.ranges_km), len(g.depths_m)), ('grid', 1024, 1))
        self.assertEqual(g.ranges_km, sorted(g.ranges_km))
        self.assertEqual(baseline.timed_batches(g), [None])
        env = baseline.expected_env(g, g.frequencies[0], None).splitlines()
        self.assertIn('2', env)                                            # both elements as sources
        self.assertEqual([u.method for u in units], list(oneshot.ARMS))
        self.assertEqual(units[-1].params['prefix_cache_bytes'], 2048 << 20)
        runs = baseline.ref_runs(qs, oneshot.reference_items(p), common.root(s, oneshot.TASK) / 'refs')
        self.assertEqual(len(runs), len(p) * len(w.frequencies) * 2)


class PeerTests(unittest.TestCase):
    def test_every_workload_takes_the_full_session_peer_check(self):
        s, qs = q6s()
        spec = common.task_spec(s, peer.TASK)
        p = peer.build_plan(qs, spec)
        self.assertEqual(len(p), 32)                                       # 2 scenes x 4 tracks x 2 modes x 2 beams
        self.assertEqual({w.beam for w, _ in p}, {'hat', 'gaussian'})
        for w, units in p:
            self.assertTrue(executor.needs_peer_session_check(w))
            self.assertEqual(baseline.batches_of(w), [])
            self.assertEqual([u.method for u in units], ['prefix-0', 'prefix', 'sparse'])
            self.assertTrue(all(u.warmups == 0 and u.repeats == 1 for u in units))
        totals, rows = peer.summary([], p)
        self.assertEqual((totals['units'], totals['identical_units']), (96, 0))


class FanTests(unittest.TestCase):
    def test_default_rule_matches_bellhop(self):
        self.assertEqual(fan.default_beam_count(30000.0, 5000.0, 100), 600)
        self.assertEqual(fan.default_beam_count(30000.0, 5000.0, 1000), 6000)
        self.assertEqual(fan.default_beam_count(30000.0, 5000.0, 10), 300)
        self.assertEqual(fan.default_beam_count(20000.0, 100.0, 1000), 6283)
        with self.assertRaises(ValueError):
            fan.default_beam_count(0.0, 100.0, 100)

    def test_adapted_workloads(self):
        s, qs = q6s()
        spec = common.task_spec(s, fan.TASK)
        w = fan.build_plan(qs, spec)[0][0]
        adapted = fan.adapted_workloads(w, spec)
        self.assertEqual(len(adapted), 128)
        self.assertEqual((adapted[0].n_rays, adapted[-1].n_rays), (600, 6000))
        self.assertEqual(len({baseline.run_dir(common.root(s, fan.TASK), x, x.frequencies[0]) for x in adapted}), 128)


class ArrivalTests(unittest.TestCase):
    def test_sign_scale_and_even_median(self):
        import numpy as np
        cells = [[[1.0, 30.0, 0.010, 0.0, 0, 0, 0, 0], [0.5, -60.0, 0.013, 0.0, 0, 0, 0, 0]],
                 [[2.0, 0.0, 0.020, -1e-5, 0, 0, 0, 0]]]
        table = arrivals.arrival_table(cells)
        freqs = [100, 400, 700, 1000]
        truth = (0.3 - 2.0j) * arrivals.synthesize(table, 2, freqs, +1)
        out = arrivals.calibrated_errors(table, 2, freqs, 1000, truth)
        self.assertEqual(out['sign'], 1)
        self.assertAlmostEqual(out['scale_real'], 0.3)
        self.assertAlmostEqual(out['scale_imag'], -2.0)
        self.assertLess(out['rel_l2_max'], 1e-12)
        # Even number of frequencies uses true median (average of middle two).
        perturbed = truth.copy()
        perturbed[0] *= 1.1
        perturbed[1] *= 1.2
        perturbed[2] *= 1.4
        out2 = arrivals.calibrated_errors(table, 2, freqs, 1000, perturbed)
        errs = sorted(out2['rel_l2_by_frequency'])
        self.assertAlmostEqual(out2['rel_l2_median'], 0.5 * (errs[1] + errs[2]))
        p = arrivals.synthesize(table, 2, [100], -1)
        expected = 2.0 * math.exp(2 * math.pi * 100 * -1e-5) * np.exp(-1j * 2 * math.pi * 100 * 0.020)
        self.assertAlmostEqual(complex(p[0, 1]), complex(expected))

    def test_reference_must_be_a_study_frequency(self):
        s, qs = q6s()
        spec = dict(common.task_spec(s, arrivals.TASK), reference_hz=999)
        with self.assertRaises(ValueError):
            arrivals.validate(qs, spec)


def row(task, workload, method, workers=8, *, prefix=None, stride=None, cum=None, medium='CVW', pattern='continuous',
        ckpt=None, **extra):
    return {'workload': workload, 'method': method, 'workers': str(workers),
            'prefix_cache_bytes': '' if prefix is None else str(prefix << 20),
            'sparse_stride': '' if stride is None else str(stride),
            'sparse_checkpoint_bytes': '' if ckpt is None else str(ckpt),
            'cumulative_s': str(cum), 'medium': medium, 'pattern_class': pattern, **extra}


class ReanalysisTests(unittest.TestCase):
    def sources(self):
        deep_ck = 13 << 30
        shallow_ck = 2 << 30
        q5 = []
        for scene, ck, t in (('deep', deep_ck, (2.0, 2.5, 5.0)), ('shallow', shallow_ck, (8.0, 1.0, 4.0))):
            q5 += [row('q5', f'{scene} sail C hat', 'prefix-0', prefix=0, cum=t[0]),
                   row('q5', f'{scene} sail C hat', 'prefix', prefix=2048, cum=t[1]),
                   row('q5', f'{scene} sail C hat', 'sparse', stride=16, cum=t[2], ckpt=ck),
                   row('q5', f'{scene} scattered-1d C hat', 'prefix-0', prefix=0, cum=5.0, pattern='scattered'),
                   row('q5', f'{scene} scattered-1d C hat', 'prefix', prefix=2048, cum=6.0, pattern='scattered'),
                   row('q5', f'{scene} scattered-1d C hat', 'sparse', stride=16, cum=4.0, pattern='scattered', ckpt=ck),
                   row('q5', f'{scene} sail C hat', 'prefix', 16, prefix=2048, cum=1.0)]
        q5c = [
            # Duplicate of Q5 lossless deep sail C hat: must be deduplicated.
            row('q5c', 'deep sail C hat', 'prefix-0', prefix=0, cum=2.1, medium='CVW', base_scene='deep'),
            row('q5c', 'deep sail C hat', 'prefix-ample', prefix=2048, cum=2.6, medium='CVW', base_scene='deep'),
            row('q5c', 'deep sail C hat', 'sparse', stride=16, cum=5.1, medium='CVW', base_scene='deep', ckpt=deep_ck),
            # Distinct lossy workloads: deep favors prefix-2048, shallow favors sparse-16.
            row('q5c', 'deep-lossy sail C hat', 'prefix-0', prefix=0, cum=6.0, medium='CVWT', base_scene='deep'),
            row('q5c', 'deep-lossy sail C hat', 'prefix-ample', prefix=2048, cum=3.0, medium='CVWT', base_scene='deep'),
            row('q5c', 'deep-lossy sail C hat', 'sparse', stride=16, cum=9.0, medium='CVWT', base_scene='deep', ckpt=deep_ck),
            row('q5c', 'shallow-lossy sail C hat', 'prefix-0', prefix=0, cum=20.0, medium='CVWT', base_scene='shallow'),
            row('q5c', 'shallow-lossy sail C hat', 'prefix-ample', prefix=2048, cum=12.0, medium='CVWT', base_scene='shallow'),
            row('q5c', 'shallow-lossy sail C hat', 'sparse', stride=16, cum=4.0, medium='CVWT', base_scene='shallow', ckpt=shallow_ck),
        ]
        return {'q5-batch-performance': q5, 'q5b-speed-sensitivity': [], 'q5c-lossy-comparison': q5c}

    def test_strategy_table_dedup_defaults_and_mechanistic_caveat(self):
        table, dropped = reanalysis.workload_table(self.sources(), 8, deduplicate=True)
        self.assertEqual((len(table), dropped), (6, 1))
        strategies = reanalysis.common_strategies(table)
        self.assertEqual(strategies, ['prefix-0', 'prefix-2048', 'sparse-16'])
        budget = reanalysis.common_prefix_budget_bytes(strategies)
        rule_st, score_st = reanalysis.best_rule(table, strategies, reanalysis.group_static)
        self.assertEqual(rule_st[('lossless', 'scattered')], 'sparse-16')
        self.assertGreater(score_st['worst_regret'], 0.5)
        loso = {r['held_out_scene']: r for r in reanalysis.leave_one_scene_out(table, strategies,
                                                                               reanalysis.group_static,
                                                                               rule_kind='static-2feature')}
        self.assertEqual(loso['deep']['uncovered_groups'], [])
        self.assertEqual(loso['shallow']['uncovered_groups'], [])
        defaults = reanalysis.all_default_scores(table, strategies)
        self.assertIn('lossless', defaults['prefix-2048'])
        self.assertIn('lossy', defaults['sparse-16'])
        mech = reanalysis.mechanistic_post_trace_check(table, strategies, budget)
        self.assertTrue(mech['separates_scenes_one_to_one'])
        self.assertFalse(mech['loso_validatable'])
        self.assertIsNotNone(mech['caveat'])
        self.assertAlmostEqual(mech['worst_regret'], 0.5)                  # lossless scattered-1d: 6.0 / 4.0 - 1

    def test_classification_symmetric_band_and_deduplicated_counts(self):
        self.assertEqual(reanalysis.classify(0.5, 0.9), 'win')
        self.assertEqual(reanalysis.classify(1.1, 1.3), 'loss')
        self.assertEqual(reanalysis.classify(0.9, 1.1), 'tie')
        self.assertIsNone(reanalysis.classify(None, 1.0))
        # Symmetric multiplicative band [1/1.05, 1.05]: 0.99 is a tie, not a win!
        self.assertEqual(reanalysis.classify(0.96, 0.99, 1.05), 'tie')
        self.assertEqual(reanalysis.classify(0.80, 0.94, 1.05), 'win')
        self.assertEqual(reanalysis.classify(1.06, 1.10, 1.05), 'loss')
        rows = {'q5c-lossy-comparison': [
            # prefix-0 vs sparse is the reciprocal of sparse vs prefix-0 and must not be double-counted.
            {'workload': 'a', 'method': 'prefix-0', 'workers': '8',
             'paired_prefix_over_sparse_session_q1': '1.2', 'paired_prefix_over_sparse_session_q3': '1.4'},
            {'workload': 'a', 'method': 'sparse', 'workers': '8',
             'paired_over_prefix0_session_q1': '0.7', 'paired_over_prefix0_session_q3': '0.8'},
            {'workload': 'a', 'method': 'prefix-ample', 'workers': '8',
             'paired_over_prefix0_session_q1': '0.2', 'paired_over_prefix0_session_q3': '0.3',
             'paired_prefix_over_sparse_session_q1': '0.4', 'paired_prefix_over_sparse_session_q3': '0.5'},
        ]}
        counts = {e['comparison']: e for e in reanalysis.win_tie_loss(rows, 8, 1.0)}
        self.assertNotIn('prefix-0 vs sparse', counts)
        self.assertEqual(counts['sparse vs prefix-0']['win'], 1)
        self.assertEqual(counts['prefix-ample vs sparse']['win'], 1)

    def test_speedup_anchor_rows_and_per_scene_memory(self):
        s = load()
        q5 = [row('q5', 'deep-munk sail C hat', 'prefix-0', prefix=0, cum=10.0, S_cumulative='100',
                  peak_rss_bytes='1000'),
              row('q5', 'deep-munk sail C hat', 'prefix', prefix=2048, cum=2.0, S_cumulative='500',
                  peak_rss_bytes='5000', hot_cache_peak_bytes='3840', prepared_event_prefix_bytes='2560')]
        q5c = [row('q5c', 'deep-munk-lossy sail C hat', 'prefix-0', prefix=0, cum=12.0, medium='CVWT',
                   scene='deep-munk-lossy', base_scene='deep-munk', peak_rss_bytes='2000'),
               row('q5c', 'deep-munk-lossy sail C hat', 'prefix-ample', prefix=2048, cum=4.0, medium='CVWT',
                   scene='deep-munk-lossy', base_scene='deep-munk', peak_rss_bytes='7120',
                   hot_cache_peak_bytes='5120', prepared_event_prefix_bytes='0')]
        anchor_rows = {r['method']: r for r in reanalysis.speedup_anchor_rows(q5, 8)}
        self.assertEqual(anchor_rows['prefix']['over_prefix0'], 5.0)
        mem, formula = reanalysis.memory_rows({'q5-batch-performance': q5, 'q5c-lossy-comparison': q5c}, 8, s, 128)
        by_sm = formula['by_scene_medium']
        self.assertEqual(by_sm['deep-munk/CVW']['prefix_hot_cache_per_ef_median_bytes'], 15.0)
        self.assertEqual(by_sm['deep-munk/CVW']['prefix_event_capacity_per_ef_median_bytes'], 10.0)
        self.assertEqual(by_sm['deep-munk/CVW']['prefix_delta_rss_per_ef_median_bytes'], 4000.0 / 256)
        self.assertEqual(by_sm['deep-munk/CVWT']['prefix_hot_cache_per_ef_median_bytes'], 20.0)
        anchor = reanalysis.q2_anchor([{'workload': 's', 'group': 'serial', 'method': 'official', 'median_s': '12'},
                                       {'workload': 's', 'group': 'serial', 'method': 'nonreuse', 'median_s': '10'}])
        self.assertAlmostEqual(anchor['max'], 1.2)

    def test_late_followup_with_quartiles(self):
        data = {'workloads': {'w': {'units': {'w:prefix:w8': {
            'workers': 8, 'method': 'prefix',
            'swift_quartiles_s': {'per_batch': [{'median': 5.0, 'q1': 4.9, 'q3': 5.1},
                                                {'median': 1.0, 'q1': 0.9, 'q3': 1.1},
                                                {'median': 2.0, 'q1': 1.8, 'q3': 2.2},
                                                {'median': 4.0, 'q1': 3.8, 'q3': 4.2}]},
            'official_quartiles_s': {'per_batch': [{'median': 40.0, 'q1': 39.0, 'q3': 41.0},
                                                   {'median': 30.0, 'q1': 29.0, 'q3': 31.0},
                                                   {'median': 40.0, 'q1': 39.0, 'q3': 41.0},
                                                   {'median': 40.0, 'q1': 39.0, 'q3': 41.0}]}}}}}}
        out = reanalysis.late_followup(data, 2, 8)[0]
        self.assertEqual((out['swift_followup_early_mean_s'], out['swift_followup_late_mean_s']), (1.0, 3.0))
        self.assertAlmostEqual(out['official_early_mean_s'], 30.0)
        self.assertAlmostEqual(out['S_early'], 30.0 / 1.0)
        self.assertAlmostEqual(out['S_early_low'], 29.0 / 1.1)
        self.assertAlmostEqual(out['S_early_high'], 31.0 / 0.9)
        self.assertAlmostEqual(out['S_late'], 40.0 / 3.0)
        self.assertAlmostEqual(out['S_late_low'], 39.0 / 3.2)
        self.assertAlmostEqual(out['S_late_high'], 41.0 / 2.8)


    def test_q6x_matches_q5_workers_and_batches_in_both_profiles(self):
        for profile in config.PROFILES:
            s = load(profile)
            spec = common.task_spec(s, reanalysis.TASK)
            w = spec['reference_workers']
            q5 = s['tasks']['q5-batch-performance']
            q5b = s['tasks']['q5b-speed-sensitivity']
            q5c = s['tasks']['q5c-lossy-comparison']
            self.assertIn(w, q5['workers'], profile)
            self.assertEqual(w, q5b['workers'], profile)
            self.assertEqual(w, q5c['workers'], profile)
            self.assertLess(spec['late_batches_from'], q5['batches'], profile)


class CommonTests(unittest.TestCase):
    def test_rotation_and_aggregation(self):
        self.assertEqual(common.rotation([0, 7, 15], 1, 1), [0, 7, 15])
        self.assertEqual(common.rotation([0, 7, 15], 2, 1), [7, 15, 0])
        agg = common.aggregate({7: {'wall_s': 2.0, 'peak_rss_bytes': 5}, 0: {'wall_s': 1.0, 'peak_rss_bytes': 9}})
        self.assertEqual((agg['wall_s'], agg['peak_rss_bytes'], agg['batch_indices'], agg['batch_walls_s']),
                         (3.0, 9, [0, 7], [1.0, 2.0]))
        s = common.sum_runs([{'status': 'PASS', 'wall_s': 1.0}, {'status': 'FAIL', 'error': 'x', 'wall_s': 2.0}])
        self.assertEqual((s['status'], s['error'], s['wall_s']), ('FAIL', 'x', 3.0))

    def test_write_json_sanitizes_nonfinite_floats(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'out.json'
            common.write_json(p, {'a': math.inf, 'b': [1.0, math.nan]})
            text = p.read_text()
            self.assertNotIn('Infinity', text)
            self.assertNotIn('NaN', text)
            self.assertEqual(json.loads(text), {'a': None, 'b': [1.0, None]})

    def test_grid_ini_and_directories(self):
        self.assertIn('frequencies-hz = 100,1000', common.grid_ini([100, 1000]))
        s = load('verification')
        self.assertTrue(str(common.root(s, 'q6b-cost-decomposition')).endswith('latest/verification/q6/q6b-cost-decomposition'))
        self.assertTrue(str(common.fields_dir(s, 'q6a-field-rays')).endswith('results/q6/fields/q6a'))
        with self.assertRaises(ValueError):
            common.check_indices([0, 2], 4, 't', 'k')


if __name__ == '__main__':
    unittest.main()
