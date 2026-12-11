"""Audit of the Q2/Q4/Q5 workloads as configured: geometry, binary32 exactness, ray counts, official receiver layouts.

These are the checks that catch a track that leaves its scene or an inconsistent ray count before
running numerical benchmarks. Whether a target is actually illuminated (a shadow zone gives an empty
official field) requires running the reference model during screening.
"""
import unittest

from support import CONFIG
from swift_evidence import baseline, config, executor, scenes, screen, workloads


class WorkloadAudit(unittest.TestCase):
    def test_every_session_workload_is_well_formed_in_both_profiles(self):
        for profile in ('full', 'verification'):
            settings = config.load(CONFIG, profile)
            ray_counts: dict[str, set] = {}
            tracks: dict[tuple, list] = {}
            for task in ('q4-batch-parameters', 'q5-batch-performance'):
                for w, _ in workloads.expand(settings, task, {}):
                    tag = f'{profile} {task[:2]} {w.wid}'
                    p = w.points
                    box_r = 1000 * w.scene.params['box_range_km']
                    water = w.scene.params['water_depth_m']
                    with self.subTest(tag):
                        self.assertEqual(len(p), w.batch_points * w.batch_count)
                        self.assertTrue(all(0 < r < box_r for r, _ in p), 'ranges inside the range box')
                        self.assertTrue(all(0 < z < water for _, z in p), 'depths inside the water column')
                        self.assertTrue(all(scenes.f32(z) == z for _, z in p), 'depths exact in binary32')
                        self.assertTrue(all(0 < z < water for z in w.elements_m), 'elements inside the water')
                        if w.track == 'sail':
                            self.assertEqual(w.pattern_class, 'continuous')
                            self.assertTrue(w.official_comparable)
                            self.assertTrue(all(float(r).is_integer() for r, _ in p), 'integer metres')
                            self.assertEqual(len({z for _, z in p}), 1)
                            self.assertTrue(all(b[0] > a[0] for a, b in zip(p, p[1:])))
                        elif w.track == 'dive':
                            self.assertEqual(w.pattern_class, 'continuous')
                            self.assertTrue(w.official_comparable)
                            self.assertTrue(all(float(r).is_integer() for r, _ in p), 'integer metres')
                            self.assertEqual(len({r for r, _ in p}), 1)
                            self.assertTrue(all(b[1] > a[1] for a, b in zip(p, p[1:])))
                        elif w.track == 'patrol':
                            self.assertEqual(w.pattern_class, 'continuous')
                            self.assertTrue(w.official_comparable)
                            self.assertEqual(len({z for _, z in p}), 1)
                            # km <-> m binary64 round-trip error <= 1e-9 m (far below 1e-6 m SHD / 1e-3 m ARR gates)
                            self.assertTrue(all(abs((r / 1000.0) * 1000.0 - r) <= 1e-9 for r, _ in p))
                            # Exercises both forward advances and reversals across the 3-leg trajectory
                            diffs = [b[0] - a[0] for a, b in zip(p, p[1:])]
                            self.assertTrue(any(d > 0 for d in diffs) and any(d < 0 for d in diffs))
                        elif w.track == 'scattered-1d':
                            self.assertEqual(w.pattern_class, 'scattered')
                            self.assertTrue(w.official_comparable)
                            self.assertTrue(all(float(r).is_integer() for r, _ in p), 'integer metres')
                            self.assertEqual(len({z for _, z in p}), 1)
                        elif w.track == 'scattered-2d':
                            self.assertEqual(w.pattern_class, 'scattered')
                            self.assertFalse(w.official_comparable)
                            self.assertTrue(all(float(r).is_integer() for r, _ in p), 'integer metres')
                            self.assertGreater(len({r for r, _ in p}), 1)
                            self.assertGreater(len({z for _, z in p}), 1)
                            self.assertEqual((w.official_batches, w.official_timed_indices), (0, []))
                        else:
                            self.fail(f'unhandled track {w.track}')
                        if w.official_comparable:
                            official_indices = set(range(w.official_batches)) | set(w.official_timed_indices)
                            for k in range(w.batch_count):
                                rr, rd = executor.lattice_of(w, k)
                                self.assertTrue(all(b > a for a, b in zip(rr, rr[1:])))
                                self.assertTrue(all(b > a for a, b in zip(rd, rd[1:])))
                                if w.track in ('sail', 'dive', 'scattered-1d'):
                                    self.assertEqual(len(rr) * len(rd), w.batch_points)
                                elif w.track == 'patrol':
                                    self.assertLessEqual(len(rr) * len(rd), w.batch_points)
                                    if profile == 'full' and task == 'q5-batch-performance' and k in official_indices:
                                        self.assertEqual(len(rr) * len(rd), w.batch_points,
                                                         f'full Q5 official patrol batch {k} must have exact 64/64 ranges')
                        else:
                            # Placeholder .env axes for SWIFT remain valid strictly increasing arrays.
                            rr, rd = executor.lattice_of(w, 0)
                            self.assertTrue(all(b > a for a, b in zip(rr, rr[1:])))
                            self.assertTrue(all(b > a for a, b in zip(rd, rd[1:])))
                            self.assertEqual(baseline.batches_of(w), [])
                            self.assertEqual(baseline.timed_batches(w), [])
                        spec = settings['scenes']['perf'][w.scene.scene_id]
                        expect = workloads.n_rays_for(settings, 1000.0 * workloads.session_ray_range_km(spec), w.scene.c0())
                        self.assertEqual(w.n_rays, expect)
                        self.assertEqual(w.n_rays % 2, 1)
                        self.assertLessEqual(w.n_rays, settings['study']['ray_count_cap'])
                        self.assertEqual(w.frequencies, sorted(set(w.frequencies)))
                    ray_counts.setdefault(w.scene.scene_id, set()).add(w.n_rays)
                    tracks[(task, w.wid)] = p
            for sid, counts in ray_counts.items():
                self.assertEqual(len(counts), 1, f'{profile}: {sid} uses one ray count for every workload')
            for (task, wid), p in tracks.items():
                if task.startswith('q4') and '-patrol-' not in wid:
                    self.assertEqual(tracks[('q5-batch-performance', wid)][:len(p)], p, f'{profile}: Q4 {wid} is the start of Q5')

    def test_the_screening_probe_fits_the_session_scene_and_the_grid_receivers_the_grid_scene(self):
        for profile in ('full', 'verification'):
            settings = config.load(CONFIG, profile)
            perf_probes = [p for p in screen.probes(settings) if p['kind'] == 'perf']
            # 2 lossless perf scenes x 4 combos = 8, plus 2 lossy perf scenes x 2 modes x hat = 4 -> 12 total
            self.assertEqual(len(perf_probes), 12)
            lossy_probes = [p for p in perf_probes if p['sid'].endswith('-lossy')]
            self.assertEqual(len(lossy_probes), 4)
            self.assertTrue(all(p['grid'] is None and sorted(p['sessions']) == ['sail', 'scattered-1d']
                                for p in lossy_probes))
            for sid, spec in settings['scenes']['perf'].items():
                session, _ = workloads.perf_scene(settings, sid, session=True)
                box_r = 1000 * session.params['box_range_km']
                for track, bp, bc, _, _, _ in screen.PROBE_SESSION_TRACKS:
                    if track not in spec.get('tracks', {}):
                        continue
                    probe = workloads.make_track(spec, track, bp, bc)
                    self.assertEqual(len(probe), bp * bc)
                    self.assertTrue(all(0 < r < box_r for r, _ in probe))
                if 'patrol' in spec.get('tracks', {}):
                    # patrol probe (8x2 = 16 pts) must genuinely sample both loiter excursions and transit
                    patrol_cfg = spec['tracks']['patrol']
                    patrol_pts = [r for r, _ in workloads.make_track(spec, 'patrol', 8, 2)]
                    self.assertLess(min(patrol_pts[:5]), patrol_cfg['r_a_m'] - 0.8 * patrol_cfg['amplitude_m'])
                    self.assertGreater(max(patrol_pts[:5]), patrol_cfg['r_a_m'] + 0.8 * patrol_cfg['amplitude_m'])
                    self.assertLess(min(patrol_pts[10:]), patrol_cfg['r_b_m'] - 0.8 * patrol_cfg['amplitude_m'])
                    self.assertGreater(max(patrol_pts[10:]), patrol_cfg['r_b_m'] + 0.8 * patrol_cfg['amplitude_m'])
                if spec.get('screen_grid', True):
                    grid, _ = workloads.perf_scene(settings, sid)
                    for mode in ('C', 'A'):
                        rr, rd = workloads.perf_receivers(spec, mode)
                        self.assertLess(max(rr), grid.params['box_range_km'])
                        self.assertTrue(0 <= min(rd) and max(rd) <= grid.params['water_depth_m'])
            # Verify scattered-2d range windows align exactly with sail/scattered-1d on both lossless perf scenes
            for sid, (exp_lo, exp_hi) in (('deep-munk', (20000, 40000)), ('shallow-waveguide', (5000, 20000))):
                tracks = settings['scenes']['perf'][sid]['tracks']
                for tname in ('sail', 'scattered-1d', 'scattered-2d'):
                    self.assertEqual((tracks[tname]['start_range_m'], tracks[tname]['end_range_m']), (exp_lo, exp_hi))

    def test_q5b_speed_sensitivity_invariants_and_zero_baseline_impact(self):
        for profile in ('full', 'verification'):
            settings = config.load(CONFIG, profile)
            q5b_spec = settings['tasks']['q5b-speed-sensitivity']
            plan = workloads.expand(settings, 'q5b-speed-sensitivity', {})
            n_tracks = len(q5b_spec['speeds_m_s']) + (1 if q5b_spec.get('include_scattered_1d') else 0)
            self.assertEqual(len(plan), n_tracks * len(q5b_spec['modes']) * len(q5b_spec['beams']))
            r_mid = 0.5 * (q5b_spec['start_range_m'] + q5b_spec['end_range_m'])
            for w, units in plan:
                p = w.points
                rs = [r for r, _ in p]
                box_r = 1000.0 * w.scene.params['box_range_km']
                water = w.scene.params['water_depth_m']
                with self.subTest(f'{profile} {w.wid}'):
                    self.assertFalse(w.official_comparable)
                    self.assertEqual(len(p), w.batch_points * w.batch_count)
                    self.assertTrue(all(q5b_spec['start_range_m'] <= r <= q5b_spec['end_range_m'] for r in rs))
                    self.assertTrue(all(0 < r < box_r for r in rs))
                    self.assertTrue(all(0 < z < water and scenes.f32(z) == z for _, z in p))
                    if w.track == 'scattered-1d':
                        self.assertEqual(w.pattern_class, 'scattered')
                        self.assertIsNone(w.speed_m_s)
                        self.assertIsNone(w.bounce_count)
                        self.assertAlmostEqual(w.mean_range_m, sum(rs) / len(rs), places=9)
                        self.assertAlmostEqual(w.range_span_m, round(max(rs) - min(rs), 6), places=9)
                    else:
                        self.assertEqual(w.pattern_class, 'speed-sweep')
                        self.assertAlmostEqual(sum(rs) / len(rs), r_mid, places=9)
                        self.assertAlmostEqual(w.mean_range_m, r_mid, places=9)
                        self.assertTrue(all(abs(rs[j] + rs[-1 - j] - 2.0 * r_mid) <= 1e-9 for j in range(len(rs))))
                        self.assertTrue(all(abs(b - a) <= w.speed_m_s * w.dt_s + 1e-9 for a, b in zip(rs, rs[1:])))
                    self.assertEqual((baseline.batches_of(w), baseline.timed_batches(w)), ([], []))
                    self.assertFalse(any(u.method == 'ref' for u in units))
                    # Placeholder .env axes for SWIFT remain valid strictly increasing arrays.
                    rr, rd = executor.lattice_of(w, 0)
                    self.assertTrue(all(b > a for a, b in zip(rr, rr[1:])))
                    self.assertTrue(all(b > a for a, b in zip(rd, rd[1:])))
            self.assertNotIn('q5b-speed-sensitivity', baseline.TIMED_TASKS)

    def test_q5c_lossy_comparison_invariants_and_baseline_sharing(self):
        self.assertIn('q5c-lossy-comparison', baseline.TIMED_TASKS)
        for profile in ('full', 'verification'):
            settings = config.load(CONFIG, profile)
            plan = workloads.expand(settings, 'q5c-lossy-comparison', {})
            self.assertEqual(len(plan), 16)
            by_wid = {w.wid: w for w, _ in plan}
            q5_by_wid = {w.wid: w for w, _ in workloads.expand(settings, 'q5-batch-performance', {})}
            for base_sid, lossy_sid in settings['tasks']['q5c-lossy-comparison']['scene_pairs']:
                for track in ('sail', 'scattered-1d'):
                    for mode in ('C', 'A'):
                        lo = by_wid[f'{base_sid}-{track}-{mode}-hat']
                        ly = by_wid[f'{lossy_sid}-{track}-{mode}-hat']
                        self.assertEqual((lo.medium, ly.medium, lo.base_scene, ly.base_scene),
                                         ('CVW', 'CVWT', base_sid, base_sid))
                        self.assertEqual(lo.points, ly.points)
                        self.assertEqual(lo.n_rays, ly.n_rays)
                        self.assertEqual(lo.elements_m, ly.elements_m)
                        # Lossless Q5c env is byte-for-byte identical to Q5 (shares baseline/runs/)
                        self.assertEqual(baseline.expected_env(lo, lo.frequencies[0], 0),
                                         baseline.expected_env(q5_by_wid[lo.wid], lo.frequencies[0], 0))
                        # Lossy Q5c env differs from lossless ONLY in title and 'CVWT'
                        env_lo = baseline.expected_env(lo, lo.frequencies[0], 0)
                        env_ly = baseline.expected_env(ly, ly.frequencies[0], 0)
                        self.assertIn("'CVWT'", env_ly)
                        self.assertEqual(env_ly.replace(f"'{lossy_sid}'", f"'{base_sid}'").replace("'CVWT'", "'CVW'"),
                                         env_lo)


if __name__ == '__main__':
    unittest.main()
