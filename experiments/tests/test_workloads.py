import unittest

from support import CONFIG, OFFICIAL_TESTS
from swift_evidence import baseline, config, scenes, workloads


def admitted_screen(settings):
    return {'scenes': {sid: {'combos': {f'{m}-{b}': {'grid': True, 'batch': True}
                                         for m in config.MODES for b in config.BEAMS}}
                       for sid in settings['scenes']['consistency']}}


class PlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = config.load(CONFIG, 'full')
        cls.ver = config.load(CONFIG, 'verification')
        for s in (cls.full, cls.ver):
            s['bellhop']['tests_dir'] = OFFICIAL_TESTS

    def test_q2_full_matrix(self):
        plan = workloads.expand(self.full, 'q2-grid-performance', {})
        self.assertEqual(len(plan), 2 * 2 * 2 * 2)               # (serial, parallel) x scenes x modes x beams
        serial = [(w, u) for w, u in plan if w.wid.startswith('serial-')]
        parallel = [(w, u) for w, u in plan if w.wid.startswith('parallel-')]
        self.assertEqual({len(w.frequencies) for w, _ in serial}, {16})
        self.assertEqual({len(w.frequencies) for w, _ in parallel}, {128})
        # SWIFT side only. serial: ref + nonreuse + reuse-serial; parallel: ref + 8 workers x 2 methods + 2 trace controls
        self.assertEqual({len(u) for _, u in serial}, {3})
        self.assertEqual({len(u) for _, u in parallel}, {1 + 8 * 2 + 2})
        self.assertFalse(any(x.method == 'official' for _, us in plan for x in us))
        # the official units are the baseline's: W=1 for serial, every W for parallel, same uids as before
        timing = {w.wid: us for w, us in baseline.timing_plan(self.full, 'q2-grid-performance')}
        self.assertEqual([(u.uid, u.repeats) for u in timing['serial-deep-munk-C-hat']],
                         [('serial-deep-munk-C-hat:official:w1', 5)])
        self.assertEqual([u.workers for u in timing['parallel-deep-munk-C-hat']], [1, 2, 4, 6, 8, 10, 12, 16])
        units = parallel[0][1]
        self.assertEqual(sorted({u.workers for u in units if u.group == 'parallel'}), [1, 2, 4, 6, 8, 10, 12, 16])
        control = [u for u in units if u.group == 'trace-control']
        self.assertTrue(all(u.params == {'trace_workers': 1} and u.workers == 8 for u in control))

    def test_n_is_shared_by_all_frequencies_and_methods(self):
        for w, units in workloads.expand(self.full, 'q2-grid-performance', {}):
            self.assertEqual(w.n_rays % 2, 1)
            self.assertLessEqual(w.n_rays, 8001)
        # the serial and the parallel workload of one scene/mode/beam use the same N
        by = {}
        for w, _ in workloads.expand(self.full, 'q2-grid-performance', {}):
            by.setdefault(w.wid.split('-', 1)[1], set()).add(w.n_rays)
        self.assertTrue(all(len(v) == 1 for v in by.values()))

    def test_q4_levels(self):
        plan = workloads.expand(self.full, 'q4-batch-parameters', {})
        self.assertEqual(len(plan), 2 * 5 * 2 * 2)               # scenes x 5 tracks x modes x (hat, gaussian)
        by_key = {(w.track, w.beam): (w, units) for w, units in plan if w.scene.scene_id == 'deep-munk' and w.mode == 'C'}
        # hat sail and scattered-1d get W=8 (12 prefix + 10 sparse) + W=1 (3 prefix + 3 sparse)
        for track in ('sail', 'scattered-1d'):
            _, units = by_key[track, 'hat']
            prefix = [u for u in units if u.method == 'prefix']
            sparse = [u for u in units if u.method == 'sparse']
            self.assertEqual(len([u for u in prefix if u.workers == 8]), 12)
            self.assertEqual(len([u for u in sparse if u.workers == 8]), 10)
            self.assertEqual(len([u for u in prefix if u.workers == 1]), 3)
            self.assertEqual(len([u for u in sparse if u.workers == 1]), 3)
            self.assertEqual(units[0].method, 'ref')
            self.assertEqual(units[0].params['prefix_cache_bytes'], 8 << 20)
            # gaussian gets W=8 only (check_beams = ["hat"])
            _, gunits = by_key[track, 'gaussian']
            self.assertEqual([u for u in gunits if u.workers == 1], [])
            self.assertEqual(len([u for u in gunits if u.method == 'prefix']), 12)
            self.assertEqual(len([u for u in gunits if u.method == 'sparse']), 10)
        # dive, patrol, scattered-2d get W=8 only for both beams
        for track in ('dive', 'patrol', 'scattered-2d'):
            for beam in ('hat', 'gaussian'):
                _, units = by_key[track, beam]
                self.assertEqual([u for u in units if u.workers == 1], [])
                self.assertEqual(len([u for u in units if u.method == 'prefix']), 12)
                self.assertEqual(len([u for u in units if u.method == 'sparse']), 10)

    def test_q5_matrix(self):
        plan = workloads.expand(self.full, 'q5-batch-performance', {})
        self.assertEqual(len(plan), 2 * 5 * 2 * 2)               # scenes x 5 tracks x modes x beams
        by_wid = {w.wid: (w, units) for w, units in plan}
        # continuous track: official-comparable, prefix-0 + prefix + sparse
        w, units = by_wid['deep-munk-sail-C-hat']
        self.assertEqual((w.batch_count, w.batch_points, w.official_batches, w.official_timed_indices), (16, 64, 2, [0, 7, 15]))
        self.assertEqual((w.pattern_class, w.official_comparable), ('continuous', True))
        self.assertEqual(len(w.points), 1024)
        self.assertEqual(sorted((u.method, u.workers) for u in units if u.method != 'ref'),
                         sorted([(m, wk) for wk in (8, 16) for m in ('prefix-0', 'prefix', 'sparse')]))
        # patrol gets 5-point leg-aware official timed indices in full, default [0, 1, 3] in verification
        wp, _ = by_wid['deep-munk-patrol-C-hat']
        self.assertEqual(wp.official_timed_indices, [0, 4, 7, 11, 15])
        ver_by_wid = {w_.wid: w_ for w_, _ in workloads.expand(self.ver, 'q5-batch-performance', {})}
        self.assertEqual(ver_by_wid['deep-munk-patrol-C-hat'].official_timed_indices, [0, 1, 3])
        # scattered-1d: official-comparable + prefix-0 + prefix + prefix-scattered + sparse in upper-bound plan
        ws1, us1 = by_wid['deep-munk-scattered-1d-C-hat']
        self.assertEqual((ws1.pattern_class, ws1.official_comparable), ('scattered', True))
        self.assertEqual(us1[0].method, 'ref')
        self.assertEqual(sorted((u.method, u.workers) for u in us1 if u.method != 'ref'),
                         sorted([(m, wk) for wk in (8, 16) for m in ('prefix-0', 'prefix', 'prefix-scattered', 'sparse')]))
        # scattered-2d: NOT official-comparable (no ref unit, not in baseline timing plan)
        ws2, us2 = by_wid['deep-munk-scattered-2d-C-hat']
        self.assertEqual((ws2.pattern_class, ws2.official_comparable, ws2.official_batches, ws2.official_timed_indices),
                         ('scattered', False, 0, []))
        self.assertFalse(any(u.method == 'ref' for u in us2))
        timing = {x.wid: us for x, us in baseline.timing_plan(self.full, 'q5-batch-performance')}
        self.assertEqual([(u.method, u.workers, u.repeats) for u in timing[w.wid]], [('official', 8, 5), ('official', 16, 5)])
        self.assertIn('deep-munk-patrol-C-hat', timing)
        self.assertIn('deep-munk-scattered-1d-C-hat', timing)
        self.assertNotIn('deep-munk-scattered-2d-C-hat', timing)
        # Dual deduplication: prefix-scattered dropped when equal to p_cont OR equal to 0 (prefix-0); kept when distinct non-zero
        q5_spec = self.full['tasks']['q5-batch-performance']
        dedup_cont = workloads.q5_units(ws1, q5_spec, {'prefix_cache_bytes': 2048 << 20,
                                                       'prefix_scattered_cache_bytes': 2048 << 20, 'sparse_stride': 64})
        self.assertFalse(any(u.method == 'prefix-scattered' for u in dedup_cont))
        dedup_p0 = workloads.q5_units(ws1, q5_spec, {'prefix_cache_bytes': 256 << 20,
                                                     'prefix_scattered_cache_bytes': 0, 'sparse_stride': 64})
        self.assertFalse(any(u.method == 'prefix-scattered' for u in dedup_p0))
        self.assertEqual(len([u for u in dedup_p0 if u.method == 'prefix-0']), 2)
        distinct_units = workloads.q5_units(ws1, q5_spec, {'prefix_cache_bytes': 256 << 20,
                                                           'prefix_scattered_cache_bytes': 8 << 20, 'sparse_stride': 64})
        ps = [u for u in distinct_units if u.method == 'prefix-scattered']
        self.assertEqual(len(ps), 2)
        self.assertTrue(all(u.params == {'projection': 'prefix', 'prefix_cache_bytes': 8 << 20} for u in ps))

    def test_q5b_speed_sensitivity_matrix_and_deduplication(self):
        plan_full = workloads.expand(self.full, 'q5b-speed-sensitivity', {})
        plan_ver = workloads.expand(self.ver, 'q5b-speed-sensitivity', {})
        self.assertEqual(len(plan_full), (5 + 1) * 2 * 1)     # (5 speeds + scattered-1d) x 2 modes x hat
        self.assertEqual(len(plan_ver), (2 + 1) * 2 * 1)      # (2 speeds + scattered-1d) x 2 modes x hat
        w, upper_units = plan_full[0]
        self.assertEqual((w.batch_count, w.batch_points, w.n_rays, w.official_comparable), (16, 64, 4001, False))
        self.assertEqual([u.method for u in upper_units], ['prefix-0', 'prefix-tight', 'prefix-q4', 'sparse'])
        self.assertTrue(all(u.workers == 8 and u.repeats == 5 for u in upper_units))
        spec = self.full['tasks']['q5b-speed-sensitivity']
        # Distinct Q4 continuous budget (2048 MiB != 256 MiB and != 0): keeps prefix-q4
        u_distinct = workloads.q5b_units(w, spec, {'prefix_cache_bytes': 2048 << 20, 'sparse_stride': 64})
        self.assertEqual([u.method for u in u_distinct], ['prefix-0', 'prefix-tight', 'prefix-q4', 'sparse'])
        self.assertEqual(u_distinct[0].params['prefix_cache_bytes'], 0)
        self.assertEqual(u_distinct[1].params['prefix_cache_bytes'], 256 << 20)
        self.assertEqual(u_distinct[2].params['prefix_cache_bytes'], 2048 << 20)
        self.assertEqual(u_distinct[3].params['stride'], 64)
        # Equal Q4 continuous budget (256 MiB == tight) or 0 (== prefix-0): deduplicates prefix-q4
        u_dedup = workloads.q5b_units(w, spec, {'prefix_cache_bytes': 256 << 20, 'sparse_stride': 64})
        self.assertEqual([u.method for u in u_dedup], ['prefix-0', 'prefix-tight', 'sparse'])
        u_dedup0 = workloads.q5b_units(w, spec, {'prefix_cache_bytes': 0, 'sparse_stride': 64})
        self.assertEqual([u.method for u in u_dedup0], ['prefix-0', 'prefix-tight', 'sparse'])

    def test_q5c_lossy_comparison_matrix_and_deduplication(self):
        plan_full = workloads.expand(self.full, 'q5c-lossy-comparison', {})
        plan_ver = workloads.expand(self.ver, 'q5c-lossy-comparison', {})
        self.assertEqual((len(plan_full), len(plan_ver)), (16, 16))
        w, upper_units = plan_full[0]
        self.assertEqual((w.batch_count, w.batch_points, w.official_comparable, w.official_batches, w.official_timed_indices),
                         (16, 64, True, 2, [0, 7, 15]))
        self.assertEqual([u.method for u in upper_units], ['ref', 'prefix-0', 'prefix-tight', 'prefix-ample', 'prefix-q4', 'sparse'])
        spec = self.full['tasks']['q5c-lossy-comparison']
        # Q4 picks 256 MiB: deduplicates prefix-q4 against tight, STILL preserves prefix-ample (2048 MiB)!
        u_tight = workloads.q5c_units(w, spec, {'prefix_cache_bytes': 256 << 20, 'sparse_stride': 64})
        self.assertEqual([u.method for u in u_tight], ['ref', 'prefix-0', 'prefix-tight', 'prefix-ample', 'sparse'])
        # Q4 picks 2048 MiB: deduplicates prefix-q4 against ample
        u_ample = workloads.q5c_units(w, spec, {'prefix_cache_bytes': 2048 << 20, 'sparse_stride': 64})
        self.assertEqual([u.method for u in u_ample], ['ref', 'prefix-0', 'prefix-tight', 'prefix-ample', 'sparse'])
        # Q4 picks 1024 MiB (outside {0, 256, 2048}): keeps prefix-q4
        u_other = workloads.q5c_units(w, spec, {'prefix_cache_bytes': 1024 << 20, 'sparse_stride': 64})
        self.assertEqual([u.method for u in u_other], ['ref', 'prefix-0', 'prefix-tight', 'prefix-ample', 'prefix-q4', 'sparse'])
        # Baseline timing plan covers all 16 workloads at W=8, repeats=5
        tp = baseline.timing_plan(self.full, 'q5c-lossy-comparison')
        self.assertEqual(len(tp), 16)
        self.assertTrue(all(len(us) == 1 and us[0].workers == 8 and us[0].repeats == 5 for _, us in tp))

    def test_anchor_covers_serial_and_physical_cores_in_each_scene(self):
        plan = baseline.anchor_plan(self.full)
        self.assertEqual(sorted(w.wid for w, _ in plan), ['parallel-deep-munk-C-hat', 'parallel-shallow-waveguide-C-hat'])
        for w, units in plan:
            self.assertEqual([(u.uid, u.warmups, u.repeats) for u in units], [(f'{w.wid}:official:w{n}', 1, 3) for n in (1, 8)])

    @unittest.skipUnless(OFFICIAL_TESTS.is_dir(), 'official tests tree not available')
    def test_the_baseline_catalog_is_independent_of_the_screening_and_shares_frequencies(self):
        runs = baseline.ref_runs(self.full)
        names = {str(d.relative_to(baseline.runs_root(self.full))) for d in runs}
        # s0 probes (100, 1000 Hz) and Q1 (F=8) use the same lattice: the band edges are one run each
        self.assertIn('lattice/munk-C-hat/f00100', names)
        q1 = {d for d in names if d.startswith('lattice/munk-C-hat/')}
        self.assertEqual(len(q1), 8)
        # every candidate cell, admitted or not, and every official-comparable Q5 reference batch + s0 probes
        self.assertIn('lattice-thinned/block-A-gaussian/f00160', names)
        self.assertIn('session/deep-munk-dive-A-gaussian/b001/f01000', names)
        self.assertNotIn('session/deep-munk-dive-A-gaussian/b002/f01000', names)
        self.assertIn('session/deep-munk-patrol-C-hat/b001/f01000', names)
        self.assertIn('session/deep-munk-scattered-1d-C-hat/b001/f01000', names)
        self.assertFalse(any('scattered-2d' in name for name in names))
        self.assertFalse(any('speed-' in name for name in names))
        self.assertIn('session-probe/deep-munk-sail-C-hat/b000/f00100', names)
        self.assertIn('session-probe/deep-munk-patrol-C-hat/b000/f00100', names)
        self.assertIn('session-probe/deep-munk-scattered-1d-C-hat/b000/f00100', names)
        # Q5c lossy refs and s0 lossy probes exist (hat only, no lossy grid or gaussian probes)
        self.assertIn('session/shallow-waveguide-lossy-sail-C-hat/b001/f01000', names)
        self.assertIn('session/deep-munk-lossy-scattered-1d-A-hat/b000/f00100', names)
        self.assertIn('session-probe/shallow-waveguide-lossy-sail-C-hat/b000/f00100', names)
        self.assertFalse(any(name.startswith('perf/') and '-lossy-' in name for name in names))
        self.assertFalse(any('-lossy-' in name and '-gaussian' in name for name in names))
        # Q1 perf-bitwise shares 100/1000 Hz with Q2 under layout='perf' and adds 6 intermediate frequencies per cell
        self.assertIn('perf/deep-munk-C-hat/f00229', names)

    def test_verification_is_smaller(self):
        full = workloads.describe(workloads.expand(self.full, 'q5-batch-performance', {}))
        ver = workloads.describe(workloads.expand(self.ver, 'q5-batch-performance', {}))
        self.assertLess(ver['executions'], full['executions'])

    @unittest.skipUnless(OFFICIAL_TESTS.is_dir(), 'official tests tree not available')
    def test_q1_q3_follow_the_screening_record(self):
        screen = admitted_screen(self.full)
        q1 = workloads.expand(self.full, 'q1-grid-consistency', screen)
        self.assertGreater(len(q1), 20)
        at_q1 = [(w, u) for w, u in q1 if w.pool == 'consistency']
        perf_q1 = [(w, u) for w, u in q1 if w.pool == 'perf-bitwise']
        self.assertEqual(len(perf_q1), 8)
        w, units = at_q1[0]
        self.assertEqual(len(w.frequencies), 8)
        self.assertEqual([(u.method, u.workers) for u in units],
                         [('ref', 1), ('nonreuse', 1), ('reuse-serial', 1), ('reuse-frequency', 8), ('reuse-range', 8)])
        # grid_range=False keeps the cell in Q1 with 3 routes (never evicts non-uniform scenes)
        screen['scenes']['munk']['combos']['C-hat']['grid_range'] = False
        q1_r = {w_.wid: u_ for w_, u_ in workloads.expand(self.full, 'q1-grid-consistency', screen)}
        self.assertEqual([u.method for u in q1_r['munk-C-hat']], ['ref', 'nonreuse', 'reuse-serial', 'reuse-frequency'])
        q3 = workloads.expand(self.full, 'q3-batch-consistency', screen)
        w3, u3 = q3[0]
        self.assertEqual(len(w3.frequencies), 16)
        self.assertEqual([u.method for u in u3], ['ref', 'prefix', 'sparse'])
        self.assertEqual(len(w3.points), len(w3.ranges_km) * len(w3.depths_m))
        self.assertLessEqual(len(w3.ranges_km), 20)
        # a cell the screening rejected disappears
        screen['scenes']['munk']['combos']['A-hat']['grid'] = False
        ids = {w.wid for w, _ in workloads.expand(self.full, 'q1-grid-consistency', screen)}
        self.assertNotIn('munk-A-hat', ids)
        self.assertIn('munk-C-hat', ids)

    def test_tracks_are_exact_and_inside_the_scene(self):
        for sid in ('deep-munk', 'shallow-waveguide'):
            scene, spec = workloads.perf_scene(self.full, sid, session=True)
            t = spec['tracks']
            for batches in (8, 16):                           # Q4 and Q5 lengths: one step, the shorter is a prefix
                sail = workloads.make_track(spec, 'sail', 64, batches)
                dive = workloads.make_track(spec, 'dive', 64, batches)
                self.assertEqual(len(sail), 64 * batches)
                self.assertEqual(sail[1][0] - sail[0][0], t['sail']['step_m'])
                self.assertEqual(sail[0][0], t['sail']['start_range_m'])
                self.assertLessEqual(sail[-1][0], t['sail']['end_range_m'])
                self.assertLess(sail[-1][0], 1000 * scene.params['box_range_km'])
                self.assertEqual(dive[1][1] - dive[0][1], t['dive']['step_m'])
                self.assertLessEqual(dive[-1][1], t['dive']['end_depth_m'])
                self.assertLess(dive[-1][1], spec['water_depth_m'])
                self.assertEqual(len({p[1] for p in sail}), 1)
                self.assertEqual(len({p[0] for p in dive}), 1)
            self.assertEqual(workloads.make_track(spec, 'sail', 64, 8), workloads.make_track(spec, 'sail', 64, 16)[:512])

    def test_the_session_scene_is_sized_for_its_tracks_and_leaves_the_grid_scene_alone(self):
        grid, spec = workloads.perf_scene(self.full, 'deep-munk')
        session, _ = workloads.perf_scene(self.full, 'deep-munk', session=True)
        self.assertEqual(grid.params['box_range_km'], spec['box_range_km'])
        self.assertEqual(session.params['box_range_km'], spec['session_box_range_km'])
        self.assertGreater(session.params['box_range_km'] * 1000, spec['tracks']['sail']['end_range_m'])
        self.assertNotIn('session_box_range_km', session.params)
        shallow_grid, _ = workloads.perf_scene(self.full, 'shallow-waveguide')
        shallow_session, _ = workloads.perf_scene(self.full, 'shallow-waveguide', session=True)
        self.assertEqual(shallow_grid.params['box_range_km'], shallow_session.params['box_range_km'])
        plan = workloads.expand(self.full, 'q5-batch-performance', {})
        deep = next(w for w, _ in plan if w.scene.scene_id == 'deep-munk')
        self.assertEqual(deep.scene.params['box_range_km'], spec['session_box_range_km'])
        self.assertEqual(deep.n_rays, workloads.n_rays_for(self.full, 1000.0 * spec['session_ray_range_km'], deep.scene.c0()))

    def test_a_track_that_leaves_its_window_is_refused(self):
        _, spec = workloads.perf_scene(self.full, 'shallow-waveguide', session=True)
        too_long = {**spec, 'tracks': {**spec['tracks'], 'sail': {**spec['tracks']['sail'], 'step_m': 100},
                                       'dive': {**spec['tracks']['dive'], 'step_m': 1.0}}}
        with self.assertRaises(scenes.SceneError):
            workloads.make_track(too_long, 'sail', 64, 16)
        with self.assertRaises(scenes.SceneError):
            workloads.make_track(too_long, 'dive', 64, 16)
        # without step_m the window is divided evenly (the earlier behaviour)
        even = {**spec, 'tracks': {k: {a: b for a, b in v.items() if a != 'step_m'} for k, v in spec['tracks'].items()}}
        sail = workloads.make_track(even, 'sail', 64, 16)
        self.assertEqual(sail[1][0] - sail[0][0], (20000 - 5000) // 1024)

if __name__ == '__main__':
    unittest.main()
