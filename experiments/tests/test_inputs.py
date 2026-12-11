"""The files the executor writes for BELLHOP and the SWIFT_Ray programs (no process is started)."""
import tempfile
import unittest
from pathlib import Path

from support import CONFIG, OFFICIAL_TESTS
from swift_evidence import baseline, config, executor, scenes, workloads


def context(tmp: Path, settings) -> executor.Context:
    return executor.Context(settings, Path('/bin/swift_ray_grid'), Path('/bin/swift_ray_batch'),
                            Path('/bin/bellhop.exe'), Path('/snap'), list(range(16)), tmp / 'work', tmp / 'rec')


class InputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = config.load(CONFIG, 'full')
        cls.settings['bellhop']['tests_dir'] = OFFICIAL_TESTS

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ctx = context(Path(self.tmp.name), self.settings)

    def tearDown(self):
        self.tmp.cleanup()

    def workload(self, task, wid):
        for w, units in workloads.expand(self.settings, task, {}):
            if w.wid == wid:
                return w, units
        raise KeyError(wid)

    def test_official_references_write_one_env_per_frequency_and_share_frequencies(self):
        w, units = self.workload('q2-grid-performance', 'serial-shallow-waveguide-C-hat')
        root = Path(self.tmp.name) / 'runs'
        for f in w.frequencies:
            baseline.write_inputs(w, baseline.run_dir(root, w, f), f, None)
        files = baseline.ref_files(root, w)
        self.assertEqual(len(files), 16)
        self.assertEqual(files[0], root / 'perf/shallow-waveguide-C-hat/f00100/case.shd')
        for f in (100, 1000):
            env = (baseline.run_dir(root, w, f) / 'case.env').read_text().splitlines()
            self.assertEqual(env[1].strip(), str(f))
            self.assertIn("'CG'", env)
            self.assertIn(str(w.n_rays), env)
            self.assertTrue(baseline.inputs_match(baseline.run_dir(root, w, f), w, f, None))
        # the serial (F=16) and the parallel (F=128) workload share the runs of their common frequencies
        p, _ = self.workload('q2-grid-performance', 'parallel-shallow-waveguide-C-hat')
        self.assertEqual(baseline.run_dir(root, p, 1000), baseline.run_dir(root, w, 1000))
        self.assertTrue(baseline.inputs_match(baseline.run_dir(root, w, 1000), p, 1000, None))
        self.assertFalse(baseline.inputs_match(baseline.run_dir(root, w, 1000), p, 993, None))

    def test_grid_swift_command_lines(self):
        w, units = self.workload('q2-grid-performance', 'parallel-deep-munk-A-gaussian')
        by = {u.uid.split(':', 1)[1]: u for u in units}
        d = Path(self.tmp.name) / 'g'
        ini = executor.write_swift_inputs(w, d)
        text = ini.read_text()
        self.assertIn('output-format = origin', text)
        self.assertEqual(text.count(',') + 1, 128)
        argv = executor.swift_argv(self.ctx, w, by['reuse-range:w6'], ini)
        self.assertEqual(argv[:2], ['/bin/swift_ray_grid', '--config'])
        self.assertIn('--workers', argv); self.assertEqual(argv[argv.index('--workers') + 1], '6')
        self.assertEqual(argv[argv.index('--reuse-parallelism') + 1], 'range')
        self.assertEqual(argv[argv.index('--accumulation') + 1], 'binary32')
        self.assertNotIn('--trace-workers', argv)
        control = executor.swift_argv(self.ctx, w, by['reuse-frequency:w8:trace1'], ini)
        self.assertEqual(control[control.index('--trace-workers') + 1], '1')
        self.assertEqual(executor.swift_argv(self.ctx, w, by['reuse-frequency:w16'], ini)[argv.index('--workers') + 1], '16')

    def test_batch_session_inputs(self):
        w, pending = self.workload('q5-batch-performance', 'shallow-waveguide-dive-C-hat')
        parameters = {'prefix_cache_bytes': 32 << 20, 'sparse_stride': 128}
        units = workloads.q5_units(w, self.settings['tasks'][w.task], parameters)
        d = Path(self.tmp.name) / 'b'
        ini = executor.write_swift_inputs(w, d)
        text = ini.read_text()
        self.assertIn('array-depths = 30,70', text)
        self.assertIn('mode = C', text)
        track = (d / 'track.csv').read_text().splitlines()
        self.assertEqual(len(track), 1 + 1024)
        self.assertEqual(track[0], 'range_m,depth_m,time_s')
        prefix0 = next(u for u in units if u.method == 'prefix-0' and u.workers == 8)
        prefix = next(u for u in units if u.method == 'prefix' and u.workers == 8)
        sparse = next(u for u in units if u.method == 'sparse' and u.workers == 16)
        pending_prefix = next(u for u in pending if u.method == 'prefix')
        with self.assertRaisesRegex(ValueError, 'selected by Q4'):
            executor.swift_argv(self.ctx, w, pending_prefix, ini)
        a0 = executor.swift_argv(self.ctx, w, prefix0, ini)
        self.assertEqual(a0[a0.index('--projection-mode') + 1], 'prefix')
        self.assertEqual(a0[a0.index('--prefix-cache-bytes') + 1], '0')
        a = executor.swift_argv(self.ctx, w, prefix, ini)
        self.assertEqual(a[a.index('--projection-mode') + 1], 'prefix')
        self.assertEqual(a[a.index('--prefix-cache-bytes') + 1], str(32 << 20))
        self.assertEqual(a[a.index('--target-batch-size') + 1], '64')
        self.assertNotIn('--projection-checkpoint-stride', a)
        b = executor.swift_argv(self.ctx, w, sparse, ini)
        self.assertEqual(b[b.index('--projection-checkpoint-stride') + 1], '128')
        self.assertNotIn('--prefix-cache-bytes', b)
        # prefix-scattered with distinct non-zero budget explicitly passes --projection-mode prefix --prefix-cache-bytes
        ws, _ = self.workload('q5-batch-performance', 'shallow-waveguide-scattered-1d-C-hat')
        sunits = workloads.q5_units(ws, self.settings['tasks'][ws.task],
                                    {'prefix_cache_bytes': 256 << 20, 'prefix_scattered_cache_bytes': 8 << 20, 'sparse_stride': 64})
        ps = next(u for u in sunits if u.method == 'prefix-scattered' and u.workers == 8)
        c = executor.swift_argv(self.ctx, ws, ps, ini)
        self.assertEqual(c[c.index('--projection-mode') + 1], 'prefix')
        self.assertEqual(c[c.index('--prefix-cache-bytes') + 1], str(8 << 20))
        self.assertNotIn('--projection-checkpoint-stride', c)
        # q5b-speed-sensitivity CLI flags & missing-parameter guard
        w5b, pending5b = self.workload('q5b-speed-sensitivity', 'shallow-waveguide-speed-20-C-hat')
        with self.assertRaisesRegex(ValueError, 'selected by Q4'):
            executor.swift_argv(self.ctx, w5b, next(u for u in pending5b if u.method == 'prefix-q4'), ini)
        with self.assertRaisesRegex(ValueError, 'selected by Q4'):
            executor.swift_argv(self.ctx, w5b, next(u for u in pending5b if u.method == 'sparse'), ini)
        u5b = workloads.q5b_units(w5b, self.settings['tasks'][w5b.task],
                                  {'prefix_cache_bytes': 2048 << 20, 'sparse_stride': 64})
        a_p0 = executor.swift_argv(self.ctx, w5b, u5b[0], ini)
        a_tight = executor.swift_argv(self.ctx, w5b, u5b[1], ini)
        a_q4 = executor.swift_argv(self.ctx, w5b, u5b[2], ini)
        a_sp = executor.swift_argv(self.ctx, w5b, u5b[3], ini)
        self.assertEqual(a_p0[a_p0.index('--prefix-cache-bytes') + 1], '0')
        self.assertEqual(a_tight[a_tight.index('--prefix-cache-bytes') + 1], str(256 << 20))
        self.assertEqual(a_q4[a_q4.index('--prefix-cache-bytes') + 1], str(2048 << 20))
        self.assertEqual(a_sp[a_sp.index('--projection-checkpoint-stride') + 1], '64')
        self.assertNotIn('--profile-cache-locks', a_p0 + a_tight + a_q4 + a_sp)
        # q5c-lossy-comparison writes 'CVWT' for lossy scene and guards Q4 parameters
        w5c, pending5c = self.workload('q5c-lossy-comparison', 'shallow-waveguide-lossy-sail-C-hat')
        d5c = Path(self.tmp.name) / 'q5c'
        ini5c = executor.write_swift_inputs(w5c, d5c)
        self.assertIn("'CVWT'", (d5c / 'case.env').read_text().splitlines())
        with self.assertRaisesRegex(ValueError, 'selected by Q4'):
            executor.swift_argv(self.ctx, w5c, next(u for u in pending5c if u.method == 'prefix-q4'), ini5c)
        u5c = workloads.q5c_units(w5c, self.settings['tasks'][w5c.task],
                                  {'prefix_cache_bytes': 1024 << 20, 'sparse_stride': 64})
        by5c = {u.method: executor.swift_argv(self.ctx, w5c, u, ini5c) for u in u5c if u.method != 'ref'}
        self.assertEqual(by5c['prefix-0'][by5c['prefix-0'].index('--prefix-cache-bytes') + 1], '0')
        self.assertEqual(by5c['prefix-tight'][by5c['prefix-tight'].index('--prefix-cache-bytes') + 1], str(256 << 20))
        self.assertEqual(by5c['prefix-ample'][by5c['prefix-ample'].index('--prefix-cache-bytes') + 1], str(2048 << 20))
        self.assertEqual(by5c['prefix-q4'][by5c['prefix-q4'].index('--prefix-cache-bytes') + 1], str(1024 << 20))
        self.assertEqual(by5c['sparse'][by5c['sparse'].index('--projection-checkpoint-stride') + 1], '64')
        self.assertNotIn('--profile-cache-locks', [x for argv in by5c.values() for x in argv])
        # non-unit dt_s formats time_s as i * dt_s while dt_s == 1.0 keeps integer i
        from dataclasses import replace
        t_default = executor.input_texts(w5b)['track.csv'].splitlines()
        self.assertTrue(t_default[1].endswith(',0') and t_default[2].endswith(',1'))
        t_half = executor.input_texts(replace(w5b, dt_s=0.5))['track.csv'].splitlines()
        self.assertTrue(t_half[1].endswith(',0') and t_half[2].endswith(',0.5'))

    def test_official_batch_lattices_hold_exactly_the_batch_targets(self):
        for wid, shape in (('shallow-waveguide-sail-C-hat', (64, 1)), ('shallow-waveguide-dive-C-hat', (1, 64)),
                           ('shallow-waveguide-patrol-C-hat', (64, 1)),
                           ('shallow-waveguide-scattered-1d-C-hat', (64, 1))):
            w, _ = self.workload('q5-batch-performance', wid)
            rr, rd = baseline.lattice_of(w, 0)
            self.assertEqual((len(rr), len(rd)), shape)
            self.assertTrue(all(b > a for a, b in zip(rr, rr[1:])))
            self.assertTrue(all(b > a for a, b in zip(rd, rd[1:])))
            pts = w.targets_of(0)
            if shape[0] == 64:
                got_r = sorted({1000.0 * r for r in rr})
                exp_r = sorted({r for r, _ in pts})
                self.assertEqual(len(got_r), len(exp_r))
                for a, b in zip(got_r, exp_r):
                    self.assertAlmostEqual(a, b, delta=1e-9)
            else:
                self.assertEqual([1000.0 * rr[0]], [pts[0][0]])
            self.assertEqual(sorted(rd), sorted({z for _, z in pts}))
        # scattered-2d still produces valid strictly increasing placeholder .env axes for SWIFT while skipping official
        w2, _ = self.workload('q5-batch-performance', 'shallow-waveguide-scattered-2d-C-hat')
        d2 = Path(self.tmp.name) / 's2d'
        executor.write_swift_inputs(w2, d2)
        env2 = scenes.parse_env((d2 / 'case.env').read_text())
        self.assertTrue(all(b > a for a, b in zip(env2.ranges.expand(), env2.ranges.expand()[1:])))
        self.assertTrue(all(b > a for a, b in zip(env2.depths.expand(), env2.depths.expand()[1:])))
        self.assertEqual((baseline.batches_of(w2), baseline.timed_batches(w2)), ([], []))
        root = Path(self.tmp.name) / 'runs'
        w, _ = self.workload('q5-batch-performance', 'shallow-waveguide-sail-A-gaussian')
        d = baseline.run_dir(root, w, w.frequencies[0], 2)
        self.assertEqual(d, root / 'session/shallow-waveguide-sail-A-gaussian/b002/f00100')
        baseline.write_inputs(w, d, w.frequencies[0], 2)
        env = scenes.parse_env((d / 'case.env').read_text())
        self.assertEqual(len(env.ranges.expand()), 64)
        self.assertEqual(env.sources.expand(), [30.0, 70.0])
        self.assertEqual(baseline.batches_of(w), [0, 1])
        self.assertEqual(baseline.timed_batches(w), [0, 7, 15])
        self.assertEqual(len(baseline.ref_files(root, w, 1)), 128)

    @unittest.skipUnless(OFFICIAL_TESTS.is_dir(), 'official tests tree not available')
    def test_q3_workload_trajectory_matches_official_lattice(self):
        screen = {'scenes': {sid: {'combos': {'C-hat': {'batch': True}}} for sid in self.settings['scenes']['consistency']}}
        plan = workloads.expand(self.settings, 'q3-batch-consistency', screen)
        w, units = next(p for p in plan if p[0].wid == 'pekeris-C-hat')
        d = Path(self.tmp.name) / 'q3'
        executor.write_swift_inputs(w, d)
        official = baseline.write_inputs(w, d / 'ref', 100, None)
        env = scenes.parse_env(official.read_text())
        ranges_m = [1000.0 * r for r in env.ranges.expand()]
        rows = [line.split(',') for line in (d / 'track.csv').read_text().splitlines()[1:]]
        self.assertEqual(sorted({float(r[0]) for r in rows}), sorted(ranges_m))
        self.assertEqual(len(rows), len(env.ranges.expand()) * len(env.depths.expand()))
        self.assertNotIn('--target-batch-size', executor.swift_argv(self.ctx, w, units[1], d / 'batch.ini'))


if __name__ == '__main__':
    unittest.main()
