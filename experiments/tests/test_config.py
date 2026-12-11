import tempfile
import unittest
from pathlib import Path

from support import CONFIG
from swift_evidence import config


class FrequencyTests(unittest.TestCase):
    def test_sets_match_the_design(self):
        self.assertEqual(config.frequency_set(8, 100, 1000), [100, 229, 357, 486, 614, 743, 871, 1000])
        self.assertEqual(config.frequency_set(16, 100, 1000), list(range(100, 1001, 60)))
        f = config.frequency_set(128, 100, 1000)
        self.assertEqual((f[0], f[-1], len(f), len(set(f))), (100, 1000, 128, 128))
        self.assertEqual({b - a for a, b in zip(f, f[1:])}, {7, 8})

    def test_single_and_invalid(self):
        self.assertEqual(config.frequency_set(1, 100, 1000), [100])
        with self.assertRaises(ValueError):
            config.frequency_set(0, 100, 1000)


class RayCountTests(unittest.TestCase):
    def test_rule_is_odd_floored_and_capped(self):
        # 0.3 * 50 km * 1000 Hz / 1500 m/s = 10000 -> capped at the largest odd value
        self.assertEqual(config.ray_count(50e3, 1500.0, 1000.0, cap=8001), 8001)
        self.assertEqual(config.ray_count(10e3, 1500.0, 1000.0, cap=8001), 2001)     # 2000 -> 2001
        self.assertEqual(config.ray_count(100.0, 1500.0, 100.0, cap=8001), 301)     # floor 300 -> 301
        self.assertEqual(config.ray_count(50e3, 1500.0, 1000.0, cap=8000), 7999)
        with self.assertRaises(ValueError):
            config.ray_count(0, 1500.0, 1000.0, cap=8001)


class LoadTests(unittest.TestCase):
    def test_both_profiles_load(self):
        full = config.load(CONFIG, 'full')
        ver = config.load(CONFIG, 'verification')
        self.assertEqual(set(config.TASKS) - set(full['tasks']), set())
        self.assertEqual(full['tasks']['q5-batch-performance']['frequency_count'], 128)
        self.assertEqual(ver['tasks']['q5-batch-performance']['frequency_count'], 8)
        self.assertEqual(ver['baseline']['reference_workers'], 8)
        self.assertEqual(ver['tasks']['q2-grid-performance']['anchor_workers'], [1, 4])
        self.assertEqual(ver['tasks']['q2-grid-performance']['workers'], [1, 2, 4])
        self.assertTrue(full['root'].is_absolute())

    def test_profile_override_is_shallow_per_key(self):
        ver = config.load(CONFIG, 'verification')
        full = config.load(CONFIG, 'full')
        q1_full, q1_ver = full['tasks']['q1-grid-consistency'], ver['tasks']['q1-grid-consistency']
        self.assertEqual((q1_full['parallel_workers'], q1_full['perf_scenes']), (8, ['deep-munk', 'shallow-waveguide']))
        self.assertEqual((q1_ver['parallel_workers'], q1_ver['perf_scenes']), (2, ['shallow-waveguide']))
        self.assertEqual(full['tasks']['q2-grid-performance']['parallel_repeats'], 5)
        q4 = ver['tasks']['q4-batch-parameters']
        self.assertEqual(q4['sparse_strides'], [8, 64])
        self.assertEqual(q4['default_prefix_mib'], 8)      # inherited
        self.assertEqual(q4['check_tracks'], [])
        self.assertEqual(q4['check_beams'], [])
        self.assertEqual(q4['beams'], ['hat', 'gaussian'])
        self.assertEqual(q4['tracks'], ['sail', 'dive', 'patrol', 'scattered-1d', 'scattered-2d'])
        self.assertEqual(full['tasks']['q4-batch-parameters']['check_tracks'], ['sail', 'scattered-1d'])
        self.assertEqual(full['tasks']['q4-batch-parameters']['check_beams'], ['hat'])
        self.assertEqual(full['tasks']['q4-batch-parameters']['beams'], ['hat', 'gaussian'])
        self.assertEqual(len(full['tasks']['q4-batch-parameters']['prefix_budgets_mib']), 12)
        q5_full, q5_ver = full['tasks']['q5-batch-performance'], ver['tasks']['q5-batch-performance']
        self.assertEqual(q5_full['tracks'], ['sail', 'dive', 'patrol', 'scattered-1d', 'scattered-2d'])
        self.assertEqual(q5_full['repeats'], 5)
        self.assertEqual(q5_full['official_timed_indices_by_track'], {'patrol': [0, 4, 7, 11, 15]})
        self.assertNotIn('official_timed_indices_by_track', q5_ver)
        q5b_full, q5b_ver = full['tasks']['q5b-speed-sensitivity'], ver['tasks']['q5b-speed-sensitivity']
        self.assertEqual(q5b_full['speeds_m_s'], [2, 5, 10, 20, 40])
        self.assertEqual(q5b_full['tight_prefix_mib'], 256)
        self.assertTrue(q5b_full['include_scattered_1d'])
        self.assertEqual(q5b_full['repeats'], 5)
        self.assertEqual(q5b_ver['speeds_m_s'], [5, 40])
        self.assertTrue(q5b_ver['include_scattered_1d'])
        self.assertEqual(q5b_ver['workers'], 4)
        q5c_full, q5c_ver = full['tasks']['q5c-lossy-comparison'], ver['tasks']['q5c-lossy-comparison']
        self.assertEqual(q5c_full['scene_pairs'],
                         [['shallow-waveguide', 'shallow-waveguide-lossy'], ['deep-munk', 'deep-munk-lossy']])
        self.assertEqual((q5c_full['tight_prefix_mib'], q5c_full['ample_prefix_mib'], q5c_full['repeats']), (256, 2048, 5))
        self.assertEqual((q5c_ver['frequency_count'], q5c_ver['workers'], q5c_ver['repeats']), (8, 4, 2))

    def test_validation_rejects_bad_check_tracks_and_track_metadata(self):
        base = CONFIG.read_text()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'bad.toml'
            p.write_text(base.replace('check_tracks = ["sail", "scattered-1d"]', 'check_tracks = ["sail", "bogus"]'))
            with self.assertRaisesRegex(ValueError, 'check_tracks'):
                config.load(p, 'full')
            p.write_text(base.replace('check_beams = ["hat"]', 'check_beams = ["bogus"]'))
            with self.assertRaisesRegex(ValueError, 'check_beams'):
                config.load(p, 'full')
            p.write_text(base.replace('class = "scattered"', 'class = "invalid"', 1))
            with self.assertRaisesRegex(ValueError, 'class must be one of'):
                config.load(p, 'full')
            p.write_text(base.replace('official_comparable = false', 'official_comparable = "no"', 1))
            with self.assertRaisesRegex(ValueError, 'official_comparable'):
                config.load(p, 'full')
            for old, new, pat in (
                ('ssp_opt = "CVWT"', 'ssp_opt = ""', 'ssp_opt'),
                ('screen_grid = false', 'screen_grid = "no"', 'screen_grid'),
                ('screen_beams = ["hat"]', 'screen_beams = ["bogus"]', 'screen_beams'),
                ('parallel_workers = 8', 'parallel_workers = 0', 'parallel_workers'),
                ('perf_scenes = ["deep-munk", "shallow-waveguide"]', 'perf_scenes = ["nope"]', 'perf_scenes'),
                ('official_timed_indices_by_track = { patrol = [0, 4, 7, 11, 15] }',
                 'official_timed_indices_by_track = { bogus = [0, 7, 15] }', 'unknown tracks'),
                ('official_timed_indices_by_track = { patrol = [0, 4, 7, 11, 15] }',
                 'official_timed_indices_by_track = { patrol = [0, 4, 14] }', 'batches - 1'),
                ('speeds_m_s = [2, 5, 10, 20, 40]', 'speeds_m_s = []', 'speeds_m_s'),
                ('speeds_m_s = [2, 5, 10, 20, 40]', 'speeds_m_s = [5, 5]', 'speeds_m_s'),
                ('speeds_m_s = [2, 5, 10, 20, 40]', 'speeds_m_s = [-2, 5]', 'speeds_m_s'),
                ('include_scattered_1d = true', 'include_scattered_1d = "yes"', 'include_scattered_1d'),
                ('dt_s = 1.0', 'dt_s = 0.0', 'dt_s'),
                ('end_range_m = 20000\ndepth_m = 20.0\nworkers = 8', 'end_range_m = 25000\ndepth_m = 20.0\nworkers = 8', 'start_range_m'),
                ('depth_m = 20.0\nworkers = 8', 'depth_m = 100.0\nworkers = 8', 'depth_m'),
                ('tight_prefix_mib = 256               # tight window budget', 'tight_prefix_mib = -1                # tight window budget', 'tight_prefix_mib'),
                ('scene = "shallow-waveguide"', 'scene = "nonexistent"', 'unknown perf scene'),
                ('ample_prefix_mib = 2048              # guaranteed', 'ample_prefix_mib = 256               # guaranteed', 'ample_prefix_mib'),
                ('["shallow-waveguide", "shallow-waveguide-lossy"]', '["shallow-waveguide", "deep-munk"]', 'lossy ssp_opt'),
                ('["shallow-waveguide", "shallow-waveguide-lossy"]', '["shallow-waveguide-lossy", "deep-munk-lossy"]', 'ssp_opt = "CVW"'),
            ):
                p.write_text(base.replace(old, new, 1))
                with self.assertRaisesRegex(ValueError, pat):
                    config.load(p, 'full')


if __name__ == '__main__':
    unittest.main()
