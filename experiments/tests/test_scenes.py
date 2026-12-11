import unittest

from support import CONFIG, OFFICIAL_TESTS, SAMPLE_ENV
from swift_evidence import config, scenes


class ParseTests(unittest.TestCase):
    def setUp(self):
        self.doc = scenes.parse_env(SAMPLE_ENV)

    def test_blocks(self):
        self.assertEqual(self.doc.sources.expand(), [30.0, 70.0])
        self.assertEqual(self.doc.depths.expand(), [10.0, 30.0, 50.0, 70.0, 90.0])
        self.assertEqual(self.doc.ranges.expand(), [0.5, 1.0, 1.5, 2.0])

    def test_render_changes_only_the_declared_records(self):
        text = scenes.render(self.doc, frequency=457.0, beams=1001, mode='A', beam_letter='B')
        lines = text.splitlines()
        self.assertEqual(lines[1], '457')
        self.assertIn("'AB'", lines)
        self.assertIn('1001', lines)
        # untouched records survive verbatim, including their comments
        self.assertIn(" 5.0 110.0 2.2          ! STEP (m), ZBOX (m), RBOX (km)", lines)
        again = scenes.parse_env(text)
        self.assertEqual(again.ranges.expand(), self.doc.ranges.expand())

    def test_receiver_override_and_thinning(self):
        text = scenes.render(self.doc, frequency=100.0, beams=301, mode='C', beam_letter='G',
                             ranges_km=[0.5, 1.25, 2.0], depths_m=[10.0, 90.0], sources_m=[50.0])
        again = scenes.parse_env(text)
        self.assertEqual(again.ranges.expand(), [0.5, 1.25, 2.0])
        self.assertEqual(again.depths.expand(), [10.0, 90.0])
        self.assertEqual(again.sources.expand(), [50.0])
        self.assertEqual(scenes.thinned(list(range(10)), 4), [0, 3, 6, 9])
        self.assertEqual(scenes.thinned([1, 2], 5), [1, 2])
        axis = [0.5 + 0.005 * i for i in range(1001)]
        picked = scenes.thinned(axis, 200)
        self.assertLessEqual(len(picked), 200)
        self.assertEqual(len({round(b - a, 9) for a, b in zip(picked, picked[1:])}), 1)

    def test_run_string_tail_is_kept(self):
        env = SAMPLE_ENV.replace("'CG'  ", "'CG R'")
        doc = scenes.parse_env(env)
        self.assertIn("'AB R'", scenes.render(doc, frequency=1.0, beams=3, mode='A', beam_letter='B'))

    def test_missing_run_block_is_reported(self):
        with self.assertRaises(scenes.SceneError):
            scenes.parse_env("'x'\n100\n")

    def test_lone_value_list(self):
        env = SAMPLE_ENV.replace(" 4                      ! NR\n 0.5 2.0 /              ! R(1:NR) (km)",
                                 " 1\n 1.5 /")
        self.assertEqual(scenes.parse_env(env).ranges.expand(), [1.5])


class GeneratedTests(unittest.TestCase):
    def params(self):
        return {'title': 'g', 'profile': 'munk', 'water_depth_m': 5000.0, 'bottom': [1600.0, 1.8, 0.8],
                'sources_m': [1000.0], 'ranges_km': [30.0], 'depths_m': [1000.0], 'angle_min_deg': -25.0,
                'angle_max_deg': 25.0, 'step_m': 20.0, 'box_depth_m': 5500.0, 'box_range_km': 32.0, 'c0': 1500.0}

    def test_generated_text_parses_back(self):
        scene = scenes.generated_scene('deep', self.params())
        text = scene.env_text(frequency=500.0, beams=2001, mode='C', beam='gaussian',
                              ranges_km=[1.0, 2.0, 3.0], depths_m=[0.0, 5000.0])
        doc = scenes.parse_env(text)
        self.assertEqual(doc.ranges.expand(), [1.0, 2.0, 3.0])
        self.assertEqual(doc.sources.expand(), [1000.0])
        self.assertIn("'CVW'", text.splitlines())
        self.assertIn("'CB'", text)
        self.assertIn('2001', text.splitlines())
        # Thorp lossy option ('CVWT') changes ONLY the SSP option line
        lossy = scenes.generated_scene('deep-lossy', {**self.params(), 'ssp_opt': 'CVWT'})
        lossy_text = lossy.env_text(frequency=500.0, beams=2001, mode='C', beam='gaussian',
                                    ranges_km=[1.0, 2.0, 3.0], depths_m=[0.0, 5000.0])
        self.assertEqual(lossy_text.replace("'CVWT'", "'CVW'"), text)
        self.assertEqual(scenes.parse_env(lossy_text).ranges.expand(), [1.0, 2.0, 3.0])

    def test_missing_parameter(self):
        p = self.params()
        del p['step_m']
        with self.assertRaises(scenes.SceneError):
            scenes.generated_scene('x', p)


class TrackTests(unittest.TestCase):
    def test_sail_is_equal_depth_equal_step(self):
        pts = scenes.sail_points(1000, 25, 8, 45.0)
        self.assertEqual([p[0] for p in pts], [1000 + 25 * j for j in range(8)])
        self.assertEqual({p[1] for p in pts}, {45.0})

    def test_dive_is_equal_range_exact_depths(self):
        pts = scenes.dive_points(1500, 5.0, 0.0625, 64)
        self.assertEqual({p[0] for p in pts}, {1500})
        self.assertEqual(len({round(b[1] - a[1], 12) for a, b in zip(pts, pts[1:])}), 1)
        self.assertTrue(all(scenes.f32(p[1]) == p[1] for p in pts))
        with self.assertRaises(scenes.SceneError):
            scenes.dive_points(1500, 5.0, 0.1, 4)

    def test_batches_partition(self):
        pts = scenes.sail_points(100, 1, 10, 5.0)
        parts = scenes.batches(pts, 4)
        self.assertEqual([len(p) for p in parts], [4, 4, 2])

    def test_patrol_has_loiter_transit_loiter_and_validates_inputs(self):
        pts = scenes.patrol_points(8000.0, 12000.0, 350.0, 16, 20.0, cycles=2)
        self.assertEqual(len(pts), 16)
        self.assertEqual({z for _, z in pts}, {20.0})
        rs = [r for r, _ in pts]
        self.assertLess(min(rs[:5]), 8000.0 - 250.0)
        self.assertGreater(max(rs[:5]), 8000.0 + 250.0)
        self.assertEqual((rs[5], rs[9]), (8000.0, 12000.0))
        self.assertLess(min(rs[10:]), 12000.0 - 250.0)
        self.assertGreater(max(rs[10:]), 12000.0 + 250.0)
        with self.assertRaises(scenes.SceneError):
            scenes.patrol_points(100.0, 200.0, 150.0, 16, 20.0)
        with self.assertRaises(scenes.SceneError):
            scenes.patrol_points(8000.0, 12000.0, 350.0, 2, 20.0)

    def test_scattered_1d_and_2d_are_deterministic_unique_and_prefix_stable(self):
        p8 = scenes.scattered_1d_points(5000, 20000, 8, 2, 20.0, seed=20260929)
        p16 = scenes.scattered_1d_points(5000, 20000, 8, 4, 20.0, seed=20260929)
        self.assertEqual(p16[:len(p8)], p8)
        self.assertEqual({z for _, z in p16}, {20.0})
        for batch in scenes.batches(p16, 8):
            self.assertEqual(len({r for r, _ in batch}), 8)
            self.assertTrue(all(5000 <= r <= 20000 and isinstance(r, int) for r, _ in batch))
        with self.assertRaises(scenes.SceneError):
            scenes.scattered_1d_points(100, 105, 10, 1, 20.0)
        q2d_short = scenes.scattered_2d_points(2000, 20000, 5.0, 95.0, 16, seed=20260929)
        q2d_long = scenes.scattered_2d_points(2000, 20000, 5.0, 95.0, 32, seed=20260929)
        self.assertEqual(q2d_long[:16], q2d_short)
        self.assertTrue(all(2000 <= r <= 20000 and 5.0 <= z <= 95.0 and scenes.f32(z) == z for r, z in q2d_long))
        self.assertGreater(len({z for _, z in q2d_long}), 1)
        with self.assertRaises(scenes.SceneError):
            scenes.scattered_2d_points(2000, 20000, 95.0, 5.0, 8)

    def test_centered_bounce_symmetry_mean_bounces_and_validation(self):
        expected = {
            2: (0, 2046.0, 11477.0, 13523.0),
            5: (0, 5115.0, 9942.5, 15057.5),
            10: (0, 10230.0, 7385.0, 17615.0),
            20: (2, 14980.0, 5010.0, 19990.0),
            40: (2, 15000.0, 5000.0, 20000.0),
        }
        for v, (exp_bounces, exp_span, exp_min, exp_max) in expected.items():
            pts = scenes.centered_bounce_points(5000.0, 20000.0, float(v), 1.0, 1024, 20.0)
            stats = scenes.centered_bounce_stats(pts, 5000.0, 20000.0, float(v), 1.0)
            rs = [r for r, _ in pts]
            self.assertEqual(len(pts), 1024)
            self.assertEqual({z for _, z in pts}, {20.0})
            self.assertAlmostEqual(stats['mean_range_m'], 12500.0, places=9)
            self.assertTrue(all(abs(rs[j] + rs[1023 - j] - 25000.0) <= 1e-9 for j in range(1024)))
            self.assertTrue(all(5000.0 <= r <= 20000.0 for r in rs))
            self.assertTrue(all(abs(b - a) <= v + 1e-9 for a, b in zip(rs, rs[1:])))
            self.assertEqual((stats['bounce_count'], stats['range_span_m'], min(rs), max(rs)),
                             (exp_bounces, exp_span, exp_min, exp_max))
            nz = [b - a for a, b in zip(rs, rs[1:]) if b != a]
            self.assertEqual(sum(1 for a, b in zip(nz, nz[1:]) if a * b < 0), exp_bounces)
        # Specific wall-bounce geometry: v=20 mirror pairs & v=40 exact boundary contacts
        p20 = [r for r, _ in scenes.centered_bounce_points(5000.0, 20000.0, 20.0, 1.0, 1024, 20.0)]
        self.assertEqual((p20[136], p20[137], p20[886], p20[887]), (5010.0, 5010.0, 19990.0, 19990.0))
        p40 = [r for r, _ in scenes.centered_bounce_points(5000.0, 20000.0, 40.0, 1.0, 1024, 20.0)]
        self.assertEqual((p40[324], p40[699]), (5000.0, 20000.0))
        with self.assertRaises(scenes.SceneError):
            scenes.centered_bounce_points(20000.0, 5000.0, 10.0, 1.0, 16, 20.0)
        with self.assertRaises(scenes.SceneError):
            scenes.centered_bounce_points(5000.0, 20000.0, 0.0, 1.0, 16, 20.0)


@unittest.skipUnless(OFFICIAL_TESTS.is_dir(), 'official tests tree not available')
class OfficialFileTests(unittest.TestCase):
    CANDIDATES = ['Munk/MunkB_Coh.env', 'Dickins/DickinsB.env', 'wedge/wedgeB.env', 'PekerisRD/PekerisRDB.env',
                  'calib/calibB.env', 'sduct/sductB.env', 'VolAtt/free_ThorpB.env', 'block/blockB_gb.env']

    def test_candidates_parse_and_render(self):
        parsed = 0
        for rel in self.CANDIDATES:
            path = OFFICIAL_TESTS / rel
            if not path.is_file():
                continue
            scene = scenes.official_scene(rel, OFFICIAL_TESTS, rel)
            self.assertGreater(len(scene.ranges_km()), 0)
            self.assertGreater(len(scene.depths_m()), 0)
            self.assertGreater(len(scene.source_depths()), 0)
            text = scene.env_text(frequency=640.0, beams=777, mode='C', beam='hat')
            again = scenes.parse_env(text)
            self.assertEqual(again.ranges.expand(), scene.ranges_km())
            self.assertEqual(again.depths.expand(), scene.depths_m())
            self.assertEqual([scenes.f32(z) for z in again.sources.expand()], scene.source_depths())
            self.assertEqual(text.splitlines()[1].strip(), '640')
            parsed += 1
        self.assertGreater(parsed, 3)


@unittest.skipUnless(OFFICIAL_TESTS.is_dir(), 'official tests tree not available')
class ConfiguredPoolTests(unittest.TestCase):
    def test_every_configured_scene_parses_on_the_available_toolbox(self):
        settings = config.load(CONFIG, 'full')
        failures = {}
        for sid, spec in settings['scenes']['consistency'].items():
            try:
                scene = scenes.official_scene(sid, OFFICIAL_TESTS, spec['source'], max_ranges=spec.get('max_ranges'),
                                              max_depths=spec.get('max_depths'), max_range_km=spec.get('max_range_km'))
                rr, rd = scenes.lattice(scene)
                text = scene.env_text(frequency=500.0, beams=1001, mode='A', beam='gaussian', ranges_km=rr, depths_m=rd)
                again = scenes.parse_env(text)
                assert again.ranges.expand() == rr and again.depths.expand() == rd
            except Exception as error:                       # collected so one run reports every scene
                failures[sid] = f'{type(error).__name__}: {error}'
        self.assertEqual(failures, {})


if __name__ == '__main__':
    unittest.main()
