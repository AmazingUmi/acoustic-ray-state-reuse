import math
from unittest.mock import patch
import tempfile
import unittest
from pathlib import Path

from support import CONFIG, SWIFT_RAY
import run as driver
from swift_evidence import baseline, build, compare, config, executor, export, procs, workloads


class ProcsTests(unittest.TestCase):
    def test_physical_cores_first_then_siblings(self):
        topo = "# CPU,Core,Socket\n0,0,0\n1,1,0\n2,2,0\n3,3,0\n4,0,0\n5,1,0\n6,2,0\n7,3,0\n"
        self.assertEqual(procs.physical_first_cpus(topo, set(range(8))), [0, 1, 2, 3, 4, 5, 6, 7])
        interleaved = "0,0,0\n1,0,0\n2,1,0\n3,1,0\n"
        self.assertEqual(procs.physical_first_cpus(interleaved, {0, 1, 2, 3}), [0, 2, 1, 3])
        self.assertEqual(procs.physical_first_cpus(interleaved, {1, 3}), [1, 3])
        with self.assertRaises(ValueError):
            procs.physical_first_cpus(interleaved, set())

    def test_pin_argv_uses_taskset_and_gnu_time(self):
        cmd = procs.pin_argv([0, 2, 4], Path('/tmp/m.tsv'), ['/bin/solver', '--flag'])
        self.assertEqual(cmd[:7], ['taskset', '-c', '0,2,4', '/usr/bin/time', '-f', procs.TIME_FORMAT, '-o'])
        self.assertEqual(cmd[7:], ['/tmp/m.tsv', '--', '/bin/solver', '--flag'])
        with self.assertRaises(ValueError):
            procs.pin_argv([], Path('/tmp/m.tsv'), ['/bin/solver'])


class BellhopStaleTests(unittest.TestCase):
    RAW = {'upstream': Path('/src/at_2026_10_27/at'), 'fc': 'gfortran', 'fflags': ['-O2']}

    @patch('swift_evidence.build.subprocess.check_output', return_value='GNU Fortran 12')
    def test_rebuild_when_missing_or_built_from_another_toolbox(self, _version):
        import json
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            binary, meta = work / 'bellhop.exe', work / 'build-metadata.json'
            self.assertTrue(build.bellhop_stale(self.RAW, binary, meta))                 # nothing built
            binary.write_text('x')
            self.assertTrue(build.bellhop_stale(self.RAW, binary, meta))                 # no metadata
            meta.write_text(json.dumps({'upstream': '/src/at_2026_10_27/at', 'compiler': 'gfortran', 'flags': ['-O2']}))
            self.assertTrue(build.bellhop_stale(self.RAW, binary, meta))
            meta.write_text(json.dumps({**json.loads(meta.read_text()), 'compiler_version': 'GNU Fortran 12'}))
            self.assertFalse(build.bellhop_stale(self.RAW, binary, meta))
            self.assertTrue(build.bellhop_stale(dict(self.RAW, upstream=Path('/src/at_2027/at')), binary, meta))
            self.assertTrue(build.bellhop_stale(dict(self.RAW, fflags=['-O3']), binary, meta))


class SourceCommitTests(unittest.TestCase):
    def test_marker_names_the_commit_of_a_plain_source_copy(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            self.assertEqual(build._git_commit(path), 'unavailable')
            (path / '.source-commit').write_text('727a373abc+dirty\n')
            self.assertEqual(build._git_commit(path), '727a373abc+dirty')


class CompareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parity = compare.upstream(SWIFT_RAY)

    GOOD = {'ok': True, 'rel_l2_max': 0.0, 'scaled_max': 0.0, 'zero_mismatch': 0, 'nonzero': 3, 'axes_equal': True}
    ARR = {'ok': True, 'rel_l2_max': 0.0, 'delay_rel': 0.0, 'angle_abs_deg': 0.0, 'count_mismatch_cells': 0,
           'bounce_mismatch': 0, 'n_official': 10, 'n_swift': 10}

    def test_gate_reports_each_violation(self):
        self.assertEqual(compare.gate('grid', 'C', self.GOOD), [])
        bad = dict(self.GOOD, rel_l2_max=1e-5, zero_mismatch=2, axes_equal=False)
        self.assertEqual(len(compare.gate('grid', 'C', bad)), 3)
        self.assertEqual(len(compare.gate('batch', 'C', dict(self.GOOD, scaled_max=1e-6))), 1)
        self.assertEqual(compare.gate('batch', 'A', self.ARR), [])
        self.assertTrue(compare.gate('batch', 'A', dict(self.ARR, n_official=0)))
        self.assertTrue(compare.gate('grid', 'A', dict(self.ARR, count_mismatch_cells=1)))
        self.assertTrue(compare.gate('grid', 'C', {'ok': False, 'why': 'shape'}))

    def test_multi_source_arr_is_parsed(self):
        row = '0.5 10.0 0.001 0.0 -5.0 5.0 0 1'
        text = f"'2D'\n100.0\n2\n30.0 70.0\n1\n10.0\n2\n500.0 1000.0\n1\n1\n{row}\n0\n1\n1\n{row}\n1\n{row}\n"
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'a.arr'
            path.write_text(text)
            header, sources = compare.parse_arr_multi(self.parity, path)
        self.assertEqual(header['sd'], [30.0, 70.0])
        self.assertEqual([[len(cell) for cell in src] for src in sources], [[1, 0], [1, 1]])

    def test_axes_and_grid_file_order(self):
        import numpy as np
        from types import SimpleNamespace
        p = np.ones((1, 1, 1), dtype=np.complex64)
        x = np.array([0.0])
        reader = SimpleNamespace(read_shd_frequencies=lambda path: ([100], x, x, x, p[None]),
                                 read_shd=lambda path: (200, x, x, x, p))
        self.assertFalse(compare.compare_grid_tl(reader, [Path('o')], Path('s'), [200])['ok'])
        reader.rel_l2 = lambda a, b: 0.0
        result = compare.compare_grid_tl(reader, [Path('o')], Path('s'), [100])
        self.assertTrue(compare.gate('grid', 'C', result))
        self.assertEqual(compare.grid_arr_files(Path('d'), [100]), [Path('d/out.arr')])
        self.assertEqual(compare.grid_arr_files(Path('d'), list(range(1002)))[1000], Path('d/out_f1000_1000Hz.arr'))
        data = {'axes/frequency_hz': [100], 'axes/target_range_m': [1000], 'axes/target_depth_m': [50]}
        self.assertIsNone(compare.batch_axes_error(data, [(1000, 50)], [100], ['o']))
        for targets, freqs, files in [([(1000, 50)], [100], []), ([(1000, 50)], [200], ['o']),
                                      ([(50, 1000)], [100], ['o'])]:
            self.assertIsNotNone(compare.batch_axes_error(data, targets, freqs, files))

    def test_single_batch_contract_checks_completion_and_validity(self):
        import h5py
        import numpy as np
        bp = compare.upstream_batch(SWIFT_RAY)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'out.h5'
            with h5py.File(path, 'w') as h:
                h.attrs['format'], h.attrs['write_state'] = 'swift_ray.results', 'incomplete'
                prod = h.create_group('products/p000000')
                prod.attrs['run_mode'] = 'C'
                field = prod.create_group('field')
                for k in ('valid', 'transfer_real', 'transfer_imag'):
                    field[k] = np.ones((1, 1, 1))
            with self.assertRaisesRegex(ValueError, 'write_state'):
                compare.read_single_batch(bp, path, 'C', (1, 1, 1))
            with h5py.File(path, 'r+') as h:
                h.attrs['write_state'] = 'complete'
                h['products/p000000/field/valid'][...] = 0
            with self.assertRaisesRegex(ValueError, 'field/valid'):
                compare.read_single_batch(bp, path, 'C', (1, 1, 1))

    def test_empty_second_arrival_batch_is_a_check_violation(self):
        import numpy as np
        w = workloads.expand(config.load(CONFIG, 'verification'), 'q5-batch-performance', {})[0][0]
        w.mode = 'A'
        ctx = _ctx(config.load(CONFIG, 'verification'), Path('/unused'))
        with patch.object(compare, 'read_session_batch', return_value={'axes/element_depth_m': np.array(w.elements_m)}), \
                patch.object(compare, 'compare_batch_arr', side_effect=[self.ARR, dict(self.ARR, n_official=0, n_swift=0)]):
            result = executor.check_unit(ctx, w, None, Path('/unused'))
        self.assertFalse(result['passed'])
        self.assertIn('batch 1', result['violations'][0])

    def test_arr_header_depths_match_binary32_targets(self):
        import numpy as np
        row = '2.0 90.0 0.5 0.0 -10.0 10.0 1 0'
        # nine significant digits, as BELLHOP prints REAL*4 depths: 6.6 is stored as 6.59999990
        text = f"'2D'\n 100.0\n 1\n 50.0000000\n 2\n 6.59999990 12.3999996\n 1\n 400.00000000000000\n 1\n 1\n {row}\n 0\n"
        z = compare.f32(6.6)
        self.assertNotEqual(z, 6.6)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'a.arr'
            path.write_text(text)
            amp = 2.0
            data = {'arrivals/offsets': np.array([0, 1]), 'arrivals/amplitude': np.array([amp]),
                    'arrivals/phase_rad': np.array([np.radians(90.0)]), 'arrivals/delay_real_s': np.array([0.5]),
                    'arrivals/source_angle_deg': np.array([-10.0]), 'arrivals/receiver_angle_deg': np.array([10.0]),
                    'arrivals/top_bounces': np.array([1]), 'arrivals/bottom_bounces': np.array([0]),
                    'axes/element_depth_m': np.array([50.0]), 'axes/frequency_hz': np.array([100.0]),
                    'axes/target_range_m': np.array([400.0]), 'axes/target_depth_m': np.array([z])}
            out = compare.compare_batch_arr(self.parity, data, [(400.0, z)], [100], [path])
        self.assertTrue(out['ok'])
        self.assertEqual((out['count_mismatch_cells'], out['bounce_mismatch']), (0, 0))
        self.assertLess(out['rel_l2_max'], 1e-6)

    def test_official_output_rounding_is_not_read_as_a_batch_error(self):
        # A Batch record whose phase is exactly the one the official file holds: the official prints
        # SNGL(RadDeg)*Phase, which for |Phase| ~ 100 rad is off from the exact phase by ~1e-5 rad.
        import numpy as np
        true_phase = compare.f32(100.0)                                     # Arr%Phase, unwrapped, REAL*4
        printed_deg = compare.f32(compare.RAD_DEG_F32 * true_phase)         # what the ASCII file shows
        wrapped = true_phase - 2.0 * math.pi * 16                           # how Batch stores it, in (-pi, pi]
        row = f'2.0 {printed_deg!r} 0.5 0.0 -10.0 10.0 1 0'
        text = f"'2D'\n 100.0\n 1\n 50.0000000\n 1\n 10.0000000\n 1\n 400.00000000000000\n 1\n 1\n {row}\n"
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'a.arr'
            path.write_text(text)
            data = {'arrivals/offsets': np.array([0, 1]), 'arrivals/amplitude': np.array([2.0]),
                    'arrivals/phase_rad': np.array([wrapped]), 'arrivals/delay_real_s': np.array([0.5]),
                    'arrivals/source_angle_deg': np.array([-10.0]), 'arrivals/receiver_angle_deg': np.array([10.0]),
                    'arrivals/top_bounces': np.array([1]), 'arrivals/bottom_bounces': np.array([0]),
                    'axes/element_depth_m': np.array([50.0]), 'axes/frequency_hz': np.array([100.0]),
                    'axes/target_range_m': np.array([400.0]), 'axes/target_depth_m': np.array([10.0])}
            out = compare.compare_batch_arr(self.parity, data, [(400.0, 10.0)], [100], [path])
        self.assertLess(out['rel_l2'], 1e-9)                                # same record: equal in the official domain
        self.assertGreater(out['rel_l2_binary64'], 1e-6)                    # the raw view shows the official rounding
        # a real phase error is still caught: shift Batch's phase by 1e-5 rad
        data['arrivals/phase_rad'] = np.array([wrapped + 1e-5])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'a.arr'
            path.write_text(text)
            shifted = compare.compare_batch_arr(self.parity, data, [(400.0, 10.0)], [100], [path])
        self.assertGreater(shifted['rel_l2'], 5e-6)

    def test_zero_range_arrivals_use_the_1e5_normalization(self):
        # At r = 0 BELLHOP, Grid and Batch scale the AddArr amplitude by 1e5 instead of 1/sqrt(r); the comparison
        # must evaluate those cells (no division by sqrt(0)) and still catch a wrong amplitude.
        import numpy as np
        a32 = compare.f32(2.5e-7)                                           # Arr%A, REAL*4
        shown = compare.f32(compare.f32(1.0e5) * a32)                       # SNGL(1e5) * A, what the ASCII file shows
        row = f'{shown!r} 90.0 0.5 0.0 -10.0 10.0 1 2'
        text = f"'2D'\n 100.0\n 1\n 50.0000000\n 1\n 10.0000000\n 1\n 0.00000000000000\n 1\n 1\n {row}\n"

        def run(amplitude):
            data = {'arrivals/offsets': np.array([0, 1]), 'arrivals/amplitude': np.array([amplitude]),
                    'arrivals/phase_rad': np.array([np.radians(90.0)]), 'arrivals/delay_real_s': np.array([0.5]),
                    'arrivals/source_angle_deg': np.array([-10.0]), 'arrivals/receiver_angle_deg': np.array([10.0]),
                    'arrivals/top_bounces': np.array([1]), 'arrivals/bottom_bounces': np.array([2]),
                    'axes/element_depth_m': np.array([50.0]), 'axes/frequency_hz': np.array([100.0]),
                    'axes/target_range_m': np.array([0.0]), 'axes/target_depth_m': np.array([10.0])}
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / 'a.arr'
                path.write_text(text)
                return compare.compare_batch_arr(self.parity, data, [(0.0, 10.0)], [100], [path])

        out = run(1.0e5 * a32)                                              # Batch: binary64 factor 1e5 times A32
        self.assertTrue(out['ok'])
        self.assertEqual((out['count_mismatch_cells'], out['bounce_mismatch']), (0, 0))
        self.assertEqual((out['n_official'], out['n_swift']), (1, 1))
        self.assertLess(out['rel_l2_max'], 1e-6)
        self.assertGreater(run(1.01e5 * a32)['rel_l2'], 1e-3)               # a 1% amplitude error is caught

    def test_combine_takes_the_worst_case(self):
        a = dict(self.GOOD, rel_l2_max=1e-9, cells=10, equal_fraction=1.0)
        b = dict(self.GOOD, rel_l2_max=3e-9, cells=20, equal_fraction=0.5)
        c = executor.combine([a, b])
        self.assertEqual((c['rel_l2_max'], c['cells'], c['equal_fraction']), (3e-9, 30, 0.5))
        self.assertFalse(executor.combine([a, {'ok': False, 'why': 'x'}])['ok'])


class FakeContext(executor.Context):
    pass


class FailureIsolationTests(unittest.TestCase):
    def test_a_comparison_that_cannot_run_becomes_a_violation(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = config.load(CONFIG, 'verification')
            w, units = next(pu for pu in workloads.expand(settings, 'q2-grid-performance', {})
                            if pu[0].wid == 'serial-deep-munk-C-hat')
            base = Path(tmp)
            ctx = executor.Context(settings, Path(), Path(), Path(), Path(), list(range(16)), base / 'work', base / 'rec')
            u = next(x for x in units if x.method == 'nonreuse')
            real = (executor.procs.measure, executor.check_unit, executor.write_swift_inputs, executor.swift_argv)
            executor.procs.measure = lambda *a, **k: {'status': 'PASS', 'wall_s': 1.0}
            executor.check_unit = lambda *a, **k: (_ for _ in ()).throw(KeyError('6.6 not on the receiver axis'))
            executor.write_swift_inputs = lambda w_, d: (d.mkdir(parents=True, exist_ok=True), d / 'grid.ini')[1]
            executor.swift_argv = lambda *a, **k: ['true']
            try:
                rec = executor.run_unit(ctx, w, u, 0)
            finally:
                executor.procs.measure, executor.check_unit, executor.write_swift_inputs, executor.swift_argv = real
            self.assertEqual(rec['status'], 'PASS')
            self.assertFalse(rec['check']['passed'])
            self.assertIn('check could not run: KeyError', rec['check']['violations'][0])


def _ctx(settings, base: Path, meta=None) -> executor.Context:
    return executor.Context(settings, Path(), Path(), Path('/bin/bellhop.exe'), Path(), list(range(16)), base / 'work',
                            base / 'rec', baseline=base / 'runs', bellhop_meta=meta or {'compiler': 'gfortran'})


def _store(w, base: Path, meta, *, status='PASS', wall=1.0):
    """Write what a finished baseline reference run leaves behind (inputs, product, run.json)."""
    import json
    for k in baseline.batches_of(w):
        for f in w.frequencies:
            d = baseline.run_dir(base / 'runs', w, f, k)
            baseline.write_inputs(w, d, f, k)
            baseline.product(d, w).write_text('x')
            (d / 'run.json').write_text(json.dumps({'status': status, 'wall_s': wall, 'bellhop': meta,
                                                    'error': None if status == 'PASS' else 'boom'}))


class StaleInputTests(unittest.TestCase):
    def test_screening_from_another_build_or_probe_design_cannot_admit_consistency_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = config.load(CONFIG, 'verification')
            ctx = _ctx(settings, Path(tmp))
            ctx.machine.update(swift_ray_commit='current', swift_build={'cxx': 'g++'}, bellhop=ctx.bellhop_meta)
            path = ctx.work / driver.screen.TASK / 'screen.json'
            cells = {'one': {'combos': {}}}
            record = {'scenes': cells, 'official_source': 'baseline', 'machine': ctx.machine,
                      'conditions': driver.screen.conditions(settings)}
            driver.write_metadata(path, record)
            self.assertEqual(driver._load_screen(ctx)['scenes'], cells)
            for bad in ({'machine': dict(ctx.machine, swift_ray_commit='old')}, {'conditions': {}},
                        {'machine': dict(ctx.machine, bellhop={'compiler': 'old'})}):
                driver.write_metadata(path, {**record, **bad})
                self.assertFalse(driver._load_screen(ctx)['scenes'])
            with patch.object(driver, 'make_context', return_value=ctx):
                self.assertEqual(driver.cmd_run(settings, ['q1-grid-consistency'], False, False, None), 2)

    def test_block_zero_rewrites_the_inputs_of_an_earlier_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = config.load(CONFIG, 'verification')
            parameters = {'prefix_cache_bytes': 32 << 20, 'sparse_stride': 128}
            w, units = next(pu for pu in workloads.expand(settings, 'q5-batch-performance', {}, q5_parameters=parameters)
                            if pu[0].wid == 'shallow-waveguide-sail-C-hat')
            base = Path(tmp)
            ctx = _ctx(settings, base)
            stale = ctx.dir(w, 'prefix_w4')
            stale.mkdir(parents=True)
            (stale / 'track.csv').write_text('range_m,depth_m,time_s\n15000,200,0\n')
            (stale / 'batch.ini').write_text('[inputs]\n')
            rec = executor.run_ref(ctx, w, next(u for u in units if u.method == 'ref'))
            self.assertTrue(stale.exists())  # reference checks leave valid neighbouring units intact
            self.assertEqual(rec['status'], 'FAIL')                     # no baseline yet
            self.assertIn('make baseline', rec['error'])
            # the next measurement of that method writes the inputs of THIS workload
            with patch.object(executor.procs, 'measure', return_value={'status': 'FAIL', 'error': 'test'}):
                executor.run_unit(ctx, w, next(u for u in units if u.method == 'prefix' and u.workers == 4), 0)
            self.assertNotIn('15000,200', (stale / 'track.csv').read_text())
            self.assertIn(f'{w.points[0][0]},', (stale / 'track.csv').read_text())


class BaselineStateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.settings = config.load(CONFIG, 'verification')
        self.meta = {'compiler': 'gfortran', 'flags': ['-O2']}
        self.plan = workloads.expand(self.settings, 'q5-batch-performance', {})
        self.w, self.units = next(pu for pu in self.plan if pu[0].wid == 'shallow-waveguide-dive-A-hat')

    def tearDown(self):
        self.tmp.cleanup()

    def test_reference_state_follows_inputs_and_build(self):
        w, root = self.w, self.base / 'runs'
        self.assertFalse(baseline.ref_status(root, w, self.meta)['ok'])
        _store(w, self.base, self.meta, wall=2.0)
        st = baseline.ref_status(root, w, self.meta)
        self.assertTrue(st['ok'])
        self.assertAlmostEqual(st['wall_s'], 2.0 * len(w.frequencies) * w.official_batches)
        rec = baseline.ref_record(_ctx(self.settings, self.base, self.meta), w, self.units[0])
        self.assertEqual((rec['status'], rec['kind'], rec['source']), ('PASS', 'ref', 'baseline'))
        # another BELLHOP build makes every run stale
        self.assertEqual(baseline.ref_status(root, w, {**self.meta, 'flags': ['-O3']})['problem']['state'], 'stale')
        # an edited input makes that run stale
        d = baseline.run_dir(root, w, w.frequencies[-1], 1)
        (d / 'case.env').write_text((d / 'case.env').read_text().replace("'A", "'C", 1))
        self.assertEqual(baseline.run_state(d, w, w.frequencies[-1], 1, self.meta), 'stale')
        self.assertEqual(baseline.require(self.settings, [w], self.meta, root), ['1 official reference runs stale'])
        self.assertEqual(baseline.require(self.settings, [w], {}, root)[0][:5], 'no of')

    def test_a_failed_official_run_is_reported_with_its_error(self):
        _store(self.w, self.base, self.meta, status='FAIL')
        st = baseline.ref_status(self.base / 'runs', self.w, self.meta)
        self.assertEqual((st['ok'], st['problem']['state'], st['problem']['error']), (False, 'failed', 'boom'))
        self.assertTrue(baseline.require(self.settings, [self.w], self.meta, self.base / 'runs'))
        self.assertEqual(baseline.require(self.settings, [self.w], self.meta, self.base / 'runs', allow_failed=True), [])

    def test_missing_fresh_product_or_changed_timing_design_invalidates_the_observation(self):
        from dataclasses import replace
        w = replace(self.w, frequencies=[100, 1000])
        u = baseline.timing_units(w, self.settings['tasks'][w.task])[0]
        ctx = _ctx(self.settings, self.base)
        def produce(jobs, **kwargs):
            for j in jobs:
                baseline.product(j['cwd'], w).write_bytes(b'ok')
            return {'wall_s': 1.0, 'status': 'PASS'}
        with patch.object(procs, 'measure_pool', side_effect=produce):
            self.assertEqual(baseline.run_official(ctx, w, u, 0)['status'], 'PASS')
        self.assertTrue(baseline.timing_dir_valid(ctx, w, u))
        for changed in (replace(u, repeats=u.repeats + 1), replace(u, warmups=0)):
            self.assertFalse(baseline.timing_dir_valid(ctx, w, changed))
        self.assertFalse(baseline.timing_dir_valid(ctx, replace(w, frequencies=[100]), u))
        self.assertFalse(baseline.timing_dir_valid(ctx, replace(w, official_timed_indices=[0, 3]), u))
        self.assertFalse(baseline.timing_dir_valid(replace(ctx, cpus=ctx.cpus[::-1]), w, u))
        with patch.object(procs, 'measure_pool', return_value={'wall_s': 0.01, 'status': 'PASS'}):
            self.assertEqual(baseline.run_official(ctx, w, u, 1)['status'], 'FAIL')
        (baseline.unit_dir(ctx, w, u) / 'b099').mkdir()
        self.assertFalse(baseline.timing_dir_valid(ctx, w, u))

    def test_timed_units_run_only_the_timed_batches_reuse_their_inputs_and_are_pruned_when_stale(self):
        settings = config.load(CONFIG, 'full')
        w, _ = next(pu for pu in workloads.expand(settings, 'q5-batch-performance', {})
                    if pu[0].wid == 'shallow-waveguide-sail-C-hat')
        self.assertEqual((w.official_batches, w.official_timed_indices), (2, [0, 7, 15]))
        units = baseline.timing_units(w, settings['tasks']['q5-batch-performance'])
        u = next(x for x in units if x.workers == 8)
        bctx = baseline.baseline_context(_ctx(settings, self.base, self.meta), settings)
        bctx = executor.Context(**{**bctx.__dict__, 'work': self.base / 'timing', 'records': self.base / 'records'})
        seen = []
        real = procs.measure_pool
        def pool(jobs, **k):
            for j in jobs:
                baseline.product(j['cwd'], w).write_text('new')
            seen.append(sorted({j['cwd'].parent.name for j in jobs}))
            return {'status': 'PASS', 'error': None, 'wall_s': 1.0}
        baseline.procs.measure_pool = pool
        try:
            rec = baseline.run_official(bctx, w, u, 1)
            self.assertTrue(baseline.timing_dir_valid(bctx, w, u))
            env = baseline.job_dir(baseline.unit_dir(bctx, w, u), w.frequencies[0], 0) / 'case.env'
            mtime = env.stat().st_mtime_ns
            baseline.run_official(bctx, w, u, 2)
            self.assertEqual(env.stat().st_mtime_ns, mtime)                  # valid inputs are not rewritten
        finally:
            baseline.procs.measure_pool = real
        self.assertEqual(seen, [[s] for s in ('b000', 'b007', 'b015', 'b007', 'b015', 'b000')])
        self.assertEqual((rec['batches'], rec['batch_walls_s'], rec['method'], rec['source']), (3, [1.0] * 3, 'official', 'baseline'))
        executor.write_records(bctx, 'q5-batch-performance', rec)
        plan = [(w, units)]
        self.assertEqual(baseline.prune_timing(bctx, 'q5-batch-performance', plan, rerun=False), [units[1].uid])
        self.assertEqual(len(executor.read_records(bctx, 'q5-batch-performance')), 1)   # the valid unit's record stays
        bctx.bellhop_meta = {**self.meta, 'flags': ['-O3']}                            # a new BELLHOP build
        self.assertEqual(len(baseline.prune_timing(bctx, 'q5-batch-performance', plan, rerun=False)), 2)
        self.assertEqual(executor.read_records(bctx, 'q5-batch-performance'), [])


class SessionOutputTests(unittest.TestCase):
    def test_products_and_session_directories_are_cleared_but_inputs_and_logs_stay(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for name in ('case.env', 'case.bty', 'batch.ini', 'track.csv', 'run.log', 'out_batches.json', 'out.prt'):
                (d / name).write_text('x')
            (d / '.swift-batch-abc').mkdir()
            (d / '.swift-batch-abc' / 'out.batch-000000.h5').write_text('x')
            executor.clear_products(d)
            self.assertEqual(sorted(p.name for p in d.iterdir()),
                             ['batch.ini', 'case.bty', 'case.env', 'run.log', 'track.csv'])

    def test_session_batches_are_located_through_the_upstream_index(self):
        class FakeBatchParity:
            calls = []
            @staticmethod
            def session_shards(meta):
                return [Path(meta['run_id']) / b['file'].split('/')[-1] for b in meta['batches']]
            @staticmethod
            def read_batch(path, *, session=None, shard=None):
                FakeBatchParity.calls.append((path.relative_to(path.parents[1]).as_posix(), shard['index']))
                return {'k': shard['index']}
        import json
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            meta = {'schema': 2, 'run_id': '.swift-batch-7', 'batches': [
                {'index': i, 'file': f'.swift-batch-7/out.batch-{i:06d}.h5'} for i in range(3)]}
            (d / 'out_batches.json').write_text(json.dumps(meta))
            self.assertEqual(compare.read_session_batch(FakeBatchParity, d, 2), {'k': 2})
        self.assertEqual(FakeBatchParity.calls, [('.swift-batch-7/out.batch-000002.h5', 2)])

    def test_streaming_validate_and_sessions_equal_check_shards_without_merging(self):
        import json
        import numpy as np

        def make_shard(n_pts, val, *, empty_arr=False, bad_const=False, with_phase=True):
            out = {
                'axes/waypoint_index': np.arange(n_pts, dtype=np.uint64),
                'axes/target_range_m': np.full(n_pts, 1000.0, dtype=np.float64),
                'axes/target_depth_m': np.full(n_pts, 20.0, dtype=np.float64),
                'axes/time_s': np.arange(n_pts, dtype=np.float64),
                'axes/frequency_hz': np.array([100.0, 200.0], dtype=np.float64),
                'axes/element_index': np.array([0], dtype=np.uint64),
                'axes/element_depth_m': np.array([30.0 if not bad_const else 40.0], dtype=np.float64),
                'arrivals/offsets': np.zeros(n_pts * 2 + 1, dtype=np.uint64) if empty_arr else np.arange(n_pts * 2 + 1, dtype=np.uint64),
                'arrivals/amplitude': np.empty(0, dtype=np.float64) if empty_arr else np.full(n_pts * 2, val, dtype=np.float64),
            }
            if with_phase and not empty_arr:
                out['arrivals/native/phase_deg'] = np.zeros(n_pts * 2, dtype=np.float64)
            return out

        class StreamingBP:
            def __init__(self, shards_by_dir):
                self.shards_by_dir = shards_by_dir
                self.merged_called = False
            def session_shards(self, meta):
                return [Path(b['file']) for b in meta['batches']]
            def read_batch(self, path, *, session=None, shard=None):
                return self.shards_by_dir[path.parent.name][shard['index']]
            def read_batch_session(self, path):
                self.merged_called = True
                raise AssertionError('streaming comparison must not call read_batch_session')
            def bitwise_equal(self, a, b):
                return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a.view(np.uint8), b.view(np.uint8))
            def arrays_equal(self, a, b):
                if set(a) != set(b):
                    return ['keys differ']
                return [k for k in sorted(a) if not self.bitwise_equal(a[k], b[k])]

        meta = {'schema': 1, 'mode': 'A', 'batch_size': 2, 'batch_count': 2, 'point_count': 4,
                'frequency_count': 2, 'element_count': 1,
                'batches': [{'index': 0, 'first_point': 0, 'points': 2, 'file': 'b0.h5'},
                            {'index': 1, 'first_point': 2, 'points': 2, 'file': 'b1.h5'}]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('ref', 'same', 'diff', 'bad'):
                (root / name).mkdir()
                (root / name / 'out_batches.json').write_text(json.dumps(meta))
            bp = StreamingBP({
                'ref': [make_shard(2, 1.0, empty_arr=True), make_shard(2, 2.0)],
                'same': [make_shard(2, 1.0, empty_arr=True), make_shard(2, 2.0)],
                'diff': [make_shard(2, 1.0, empty_arr=True), make_shard(2, 3.0)],
                'bad': [make_shard(2, 1.0), make_shard(2, 2.0, bad_const=True)],
            })
            compare.validate_session(bp, root / 'ref')
            self.assertEqual(compare.sessions_equal(bp, root / 'ref', root / 'same'), [])
            self.assertEqual(compare.sessions_equal(bp, root / 'ref', root / 'diff'), ['batch 1: arrivals/amplitude'])
            with self.assertRaisesRegex(ValueError, 'element_depth_m'):
                compare.validate_session(bp, root / 'bad')
            self.assertFalse(bp.merged_called)

    def test_gates_are_read_from_the_upstream_tools(self):
        class P:
            GATE_TL_REL_L2 = GATE_ARR_REL_L2 = GATE_ARR_DELAY_REL = 1e-7
        class B:
            EXACT_GATES = {'C': (1e-8, 1e-8)}
            GATE_A_REL_L2, GATE_A_DELAY_REL, GATE_A_ANGLE_DEG = 5e-7, 2e-8, 1e-6
        self.assertEqual(compare.upstream_gates(P, B), compare.GATES)

    def test_session_extra_extracts_checkpoint_and_event_prefix_telemetry(self):
        import json
        class FakeBP:
            @staticmethod
            def session_shards(meta):
                return [b['file'] for b in meta['batches']]
        settings = config.load(CONFIG, 'verification')
        w = next(w for w, _ in workloads.expand(settings, 'q5-batch-performance', {}) if w.track == 'sail')
        b0 = {'index': 0, 'file': 'b0.h5', 'query_seconds': 0.5, 'write_seconds': 0.1, 'peak_rss_bytes': 1000,
              'hot_cache_hits': 10, 'hot_cache_misses': 5, 'hot_cache_evictions': 0, 'hot_cache_bytes': 100,
              'hot_cache_peak_bytes': 200, 'prefix_resumes': 2, 'projected_points': 50, 'sparse_windows': 0,
              'sparse_replayed_points': 0, 'sparse_reconstructed_points': 0,
              'prepared_event_capacity_entries': 64, 'prepared_event_prefix_bytes': 4096}
        meta = {'schema': 2, 'batch_count': w.batch_count, 'batch_size': w.batch_points, 'point_count': len(w.points),
                'frequency_count': len(w.frequencies), 'element_count': len(w.elements_m), 'mode': w.mode,
                'setup_seconds': 0.2, 'sparse_precompute_seconds': 0.3,
                'sparse_checkpoint_count': 42, 'sparse_checkpoint_bytes': 2016,
                'batches': [dict(b0, index=i) for i in range(w.batch_count)]}
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / 'out_batches.json').write_text(json.dumps(meta))
            extra = executor._session_extra({'wall_s': 5.0}, d, FakeBP, w)
        self.assertEqual((extra['sparse_checkpoint_count'], extra['sparse_checkpoint_bytes']), (42, 2016))
        self.assertEqual(extra['hot_cache']['prepared_event_prefix_bytes'], 4096)
        self.assertAlmostEqual(export.prefix_reuse_rate(extra['hot_cache']), 12 / 17)
        self.assertIsNone(export.prefix_reuse_rate({'hot_cache_hits': 0, 'prefix_resumes': 0, 'hot_cache_misses': 0}))

    def test_scattered_2d_peer_session_verification_failure_propagation_and_resume(self):
        settings = config.load(CONFIG, 'verification')
        q5 = settings['tasks']['q5-batch-performance']
        q5.update(scenes=['shallow-waveguide'], tracks=['scattered-2d'], modes=['C'], beams=['hat'],
                  workers=[2], warmups=0, repeats=1)
        params = {'prefix_cache_bytes': 64 << 20, 'prefix_scattered_cache_bytes': 8 << 20, 'sparse_stride': 64}
        plan = workloads.expand(settings, 'q5-batch-performance', {}, q5_parameters=params)
        w, units = plan[0]
        self.assertFalse(w.official_comparable)
        self.assertEqual(sorted(u.method for u in units), ['prefix', 'prefix-0', 'prefix-scattered', 'sparse'])

        class FakeBP:
            def __init__(self, payloads):
                self.payloads = payloads
            def read_batch_session(self, path):
                return self.payloads[path.parent.name]
            def arrays_equal(self, a, b):
                return [] if a == b else ['field/transfer_real differs']

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # 1) All 4 sessions match bitwise: check passes, shards cleared, resume skips block 0.
            payloads = {'prefix-0_w2': {'x': 1}, 'prefix_w2': {'x': 1}, 'prefix-scattered_w2': {'x': 1}, 'sparse_w2': {'x': 1}}
            ctx = _ctx(settings, base)
            ctx.batch_parity = FakeBP(payloads)

            def fake_run(c, wl, u, b):
                d = executor.swift_dir(c, wl, u)
                executor.write_swift_inputs(wl, d)
                (d / 'out_batches.json').write_text('{}')
                return executor._record(wl, u, b, {'status': 'PASS', 'wall_s': 2.0, 'peak_rss_bytes': 100},
                                        {'first_batch_total_s': 1.0, 'followup_s': [0.5] * (wl.batch_count - 1)})

            with patch.object(executor, 'run_unit', side_effect=fake_run):
                res = executor.run_plan(ctx, 'q5-batch-performance', plan, resume=False, log=lambda m: None)
            self.assertEqual(res['failed'], 0)
            recs = executor.read_records(ctx, 'q5-batch-performance')
            self.assertEqual(len(recs), 4)
            self.assertTrue(all(r['check']['passed'] and r['check']['identical'] for r in recs))
            for u in units:
                self.assertFalse((executor.swift_dir(ctx, w, u) / 'out_batches.json').exists())
            self.assertEqual(len(executor.finished_blocks(recs, plan)), 4)

            # 2) prefix-scattered differs: both prefix-scattered and sparse record violations; group not finished on resume.
            payloads['prefix-scattered_w2'] = {'x': 2}
            with patch.object(executor, 'run_unit', side_effect=fake_run):
                res2 = executor.run_plan(ctx, 'q5-batch-performance', plan, resume=False, log=lambda m: None)
            self.assertEqual(res2['failed'], 2)
            recs2 = {r['method']: r for r in executor.read_records(ctx, 'q5-batch-performance')}
            self.assertTrue(recs2['prefix']['check']['passed'])
            self.assertTrue(recs2['prefix-0']['check']['passed'])
            self.assertFalse(recs2['prefix-scattered']['check']['passed'])
            self.assertFalse(recs2['sparse']['check']['passed'])
            self.assertEqual(executor.finished_blocks(list(recs2.values()), plan), set())

            # 3) sparse fails on block 0: peer units must mark check failed (never silently passing).
            def sparse_fails(c, wl, u, b):
                if u.method == 'sparse':
                    return executor._record(wl, u, b, {'status': 'FAIL', 'error': 'boom'})
                return fake_run(c, wl, u, b)

            with patch.object(executor, 'run_unit', side_effect=sparse_fails):
                res3 = executor.run_plan(ctx, 'q5-batch-performance', plan, resume=False, log=lambda m: None)
            self.assertEqual(res3['failed'], 4)
            recs3 = {r['method']: r for r in executor.read_records(ctx, 'q5-batch-performance')}
            self.assertFalse(recs3['prefix-0']['check']['passed'])
            self.assertFalse(recs3['prefix']['check']['passed'])
            self.assertIn('sparse reference unit failed', recs3['prefix']['check']['violations'][0])
            self.assertFalse(recs3['prefix-scattered']['check']['passed'])
            self.assertEqual(executor.finished_blocks(list(recs3.values()), plan), set())

    def test_q1_four_route_bitwise_check_and_pool_split_export(self):
        from types import SimpleNamespace
        settings = config.load(CONFIG, 'verification')
        w = next(x for x in workloads.q1_workloads(settings, settings['tasks']['q1-grid-consistency'], workloads.ADMIT_ALL)
                 if x.pool == 'perf-bitwise' and x.mode == 'C')
        self.assertEqual(w.pool, 'perf-bitwise')
        units = workloads.q1_units(w, settings['tasks']['q1-grid-consistency'])
        timed = [u for u in units if u.method != 'ref']
        self.assertEqual([u.method for u in timed], ['nonreuse', 'reuse-serial', 'reuse-frequency', 'reuse-range'])
        with tempfile.TemporaryDirectory() as tmp:
            ctx = _ctx(settings, Path(tmp))
            data_by_dir = {f'{u.method}_w{u.workers}': {'field/value_real': [1.0], 'field/value_imag': [2.0]} for u in timed}
            for u in timed:
                d = executor.swift_dir(ctx, w, u)
                d.mkdir(parents=True, exist_ok=True)
                (d / 'out.h5').write_text('stub')
            ctx.parity = SimpleNamespace(
                _hdf5_arrays=lambda p: data_by_dir[p.parent.name],
                arrays_equal=lambda a, b: [] if a == b else ['field/value_real differs'],
            )
            with patch.object(compare, 'check_product_header', return_value=None):
                ok_pair = executor.check_pair(ctx, w, timed)
                self.assertTrue(ok_pair['identical'])
                self.assertEqual(ok_pair['methods'], ['nonreuse', 'reuse-serial', 'reuse-frequency', 'reuse-range'])
                # Mutate ONLY reuse-range: must be caught and tagged by route name
                data_by_dir['reuse-range_w2'] = {'field/value_real': [9.0], 'field/value_imag': [2.0]}
                bad_pair = executor.check_pair(ctx, w, timed)
                self.assertFalse(bad_pair['identical'])
                self.assertIn('reuse-range:', bad_pair['differences'][0])
        # Export separates pool='consistency' from pool='perf-bitwise' and handles 3-route grid_range=False cleanly
        def mk_q1(wid, pool, grid_range, methods, identical=True):
            recs = [{'uid': f'{wid}:ref', 'wid': wid, 'label': wid, 'method': 'ref', 'workers': 1, 'block': 0,
                     'mode': 'C', 'beam': 'hat', 'frequency_count': 8, 'n_rays': 301, 'kind': 'ref',
                     'status': 'PASS', 'wall_s': 1.0, 'pool': pool, 'grid_range': grid_range}]
            for i, m in enumerate(methods):
                r = {'uid': f'{wid}:{m}:w1', 'wid': wid, 'label': wid, 'method': m, 'workers': 1, 'block': 0,
                     'mode': 'C', 'beam': 'hat', 'frequency_count': 8, 'n_rays': 301, 'kind': 'unit',
                     'status': 'PASS', 'wall_s': 0.5, 'pool': pool, 'grid_range': grid_range,
                     'check': {'passed': True, 'violations': [], 'summary': {'rel_l2_max': 0.0}}}
                if i == len(methods) - 1:
                    r['pair'] = {'methods': list(methods), 'identical': identical, 'differences': [] if identical else ['diff']}
                recs.append(r)
            return recs
        all_recs = (
            mk_q1('at-4', 'consistency', True, ('nonreuse', 'reuse-serial', 'reuse-frequency', 'reuse-range'))
            + mk_q1('at-3', 'consistency', False, ('nonreuse', 'reuse-serial', 'reuse-frequency'))
            + mk_q1('perf-1', 'perf-bitwise', True, ('nonreuse', 'reuse-serial', 'reuse-frequency', 'reuse-range'))
        )
        payload, rows = export.consistency('q1-grid-consistency', all_recs,
                                           ('nonreuse', 'reuse-serial', 'reuse-frequency', 'reuse-range'))
        self.assertEqual((payload['summary']['workloads'], payload['summary']['passed']), (2, 2))
        self.assertEqual(payload['summary']['pools'],
                         {'consistency': {'workloads': 2, 'passed': 2}, 'perf-bitwise': {'workloads': 1, 'passed': 1}})
        by_w = {r['workload']: r for r in rows}
        self.assertEqual((by_w['at-4']['routes_checked'], by_w['at-3']['routes_checked']), (4, 3))
        self.assertIsNone(by_w['at-3']['reuse-range_pass'])
        self.assertTrue(all(r['all_routes_bitwise_equal'] for r in rows))

    def test_s0_screening_grid_range_and_lossy_batch_only_probes(self):
        from swift_evidence import screen as s0
        settings = config.load(CONFIG, 'verification')
        settings['scenes']['consistency'] = {'munk': settings['scenes']['consistency']['munk']}
        settings['scenes']['perf'] = {'shallow-waveguide-lossy': settings['scenes']['perf']['shallow-waveguide-lossy']}
        settings['tasks']['s0-screening'] = {'modes': ['C'], 'beams': ['hat']}
        with tempfile.TemporaryDirectory() as tmp:
            ctx = _ctx(settings, Path(tmp))
            # Mock probes: 1 AT consistency cell (reuse-range fails while other 3 pass) + 1 lossy perf cell (grid=None)
            at_scene = workloads.perf_scene(settings, 'shallow-waveguide-lossy')[0]
            w_g = workloads.Workload('s0-munk-C-hat-grid', 's0-screening', 'grid', at_scene, 'C', 'hat', [100, 1000], 301)
            w_b = workloads.Workload('s0-munk-C-hat-batch', 's0-screening', 'batch', at_scene, 'C', 'hat', [100, 1000], 301)
            lossy_cells = [c for c in s0.probes(settings) if c['kind'] == 'perf']
            self.assertEqual(len(lossy_cells), 1)
            self.assertIsNone(lossy_cells[0]['grid'])
            fake_cells = [{'kind': 'consistency', 'sid': 'munk', 'source': 'Munk/MunkB_Coh.env', 'key': 'C-hat',
                           'scene': at_scene, 'n_rays': 301, 'grid': w_g, 'batch': w_b, 'workloads': [w_g, w_b]}] + lossy_cells

            def fake_probe(c, w, methods, workers=1):
                res = {m: {'ok': not (w.wid == w_g.wid and m == 'reuse-range'), 'reason': 'non-uniform' if (w.wid == w_g.wid and m == 'reuse-range') else '', 'wall_s': 0.2, 'summary': {}} for m in methods}
                return {'official': True, 'official_wall_s': 0.4, 'official_reason': '', 'methods': res}

            with patch.object(s0, 'probes', return_value=fake_cells), patch.object(s0, '_probe', side_effect=fake_probe):
                out = s0.screen(ctx, log=lambda m: None)
            munk_c = out['scenes']['munk']['combos']['C-hat']
            self.assertTrue(munk_c['grid'])
            self.assertFalse(munk_c['grid_range'])
            self.assertTrue(munk_c['batch'])
            lossy_c = out['perf']['shallow-waveguide-lossy']['combos']['C-hat']
            self.assertTrue(lossy_c['passed'])
            self.assertEqual(lossy_c['grid_methods'], {})
            self.assertEqual(lossy_c['batch_methods'], {'prefix': True, 'sparse': True})
            self.assertEqual(lossy_c['scattered_batch_methods'], {'prefix': True, 'sparse': True})


class RunPlanTests(unittest.TestCase):
    """Block ordering, resume and the handling of a failing unit, with the process layer replaced."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.settings = config.load(CONFIG, 'verification')
        self.ctx = executor.Context(self.settings, Path(), Path(), Path(), Path(), list(range(16)), base / 'work',
                                    base / 'records')
        self.calls = []
        self.real = (executor.run_ref, executor.run_unit)

        def fake_ref(ctx, w, u):
            self.calls.append(('ref', w.wid))
            return executor._record(w, u, 0, {'status': 'PASS', 'wall_s': 1.0})

        def fake_unit(ctx, w, u, block):
            self.calls.append((u.uid, block))
            status = 'FAIL' if u.method == 'reuse-range' and block == 1 else 'PASS'
            return executor._record(w, u, block, {'status': status, 'wall_s': 1.0, 'error': None if status == 'PASS' else 'boom'},
                                    check={'passed': True, 'identical': True, 'violations': []} if block == 0 else None)
        executor.run_ref, executor.run_unit = fake_ref, fake_unit

    def tearDown(self):
        executor.run_ref, executor.run_unit = self.real
        self.tmp.cleanup()

    def plan(self):
        full = workloads.expand(self.settings, 'q2-grid-performance', {})
        return [p for p in full if p[0].wid == 'serial-deep-munk-C-hat']

    def test_refs_first_blocks_cover_all_units_and_failures_stop_the_unit(self):
        plan = self.plan()
        result = executor.run_plan(self.ctx, 'q2-grid-performance', plan, resume=False, log=lambda m: None)
        self.assertEqual(self.calls[0][0], 'ref')
        units = {u.uid: u for u in plan[0][1] if u.method != 'ref'}
        self.assertEqual(len(units), 2)
        per_unit = {}
        for uid, block in (c for c in self.calls if c[0] != 'ref'):
            per_unit.setdefault(uid, []).append(block)
        expected = units[next(iter(units))].warmups + units[next(iter(units))].repeats
        for uid, u in units.items():
            blocks = sorted(per_unit[uid])
            if u.method == 'reuse-range':
                self.assertEqual(blocks, [0, 1])               # stopped after the failure in block 1
            else:
                self.assertEqual(blocks, list(range(expected)))
        self.assertEqual(result['failed'], 0 if not any(u.method == 'reuse-range' for u in units.values()) else 1)

    def test_resume_skips_passed_records(self):
        plan = self.plan()
        executor.run_plan(self.ctx, 'q2-grid-performance', plan, resume=False, log=lambda m: None)
        first = len(self.calls)
        self.calls.clear()
        executor.run_plan(self.ctx, 'q2-grid-performance', plan, resume=True, log=lambda m: None)
        self.assertLess(len(self.calls), first)
        self.assertEqual([c for c in self.calls if c[0] == 'ref'], [])

    def test_failed_reference_skips_units_and_q4_resume_recreates_reference(self):
        task = 'q4-batch-parameters'
        w, units = workloads.expand(self.settings, task, {})[0]
        plan = [(w, units[:2])]
        with patch.object(executor, 'run_ref', side_effect=lambda c, w, u: executor._record(w, u, 0, {'status': 'FAIL'})):
            self.assertEqual(executor.run_plan(self.ctx, task, plan, resume=False)['failed'], 1)
        self.assertEqual(self.calls, [])
        executor.write_records(self.ctx, task, executor._record(w, units[0], 0, {'status': 'PASS'}))
        executor.write_records(self.ctx, task, executor._record(w, units[1], 0, {'status': 'PASS'},
                               check={'identical': False, 'violations': ['missing reference shard']}))
        executor.run_plan(self.ctx, task, plan, resume=True)
        self.assertEqual(self.calls[:2], [('ref', w.wid), (units[1].uid, 0)])


class Q5SelectionTests(unittest.TestCase):
    """Exercise the driver and its ordinary records with deterministic solver costs."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.settings = config.load(CONFIG, 'verification')
        self.settings['root'] = Path(self.tmp.name)
        self.ctx = _ctx(self.settings, config.base_dir(self.settings))
        self.ctx.machine['bellhop'] = self.ctx.bellhop_meta
        shared = dict(scenes=['deep-munk'], tracks=['sail'], modes=['C'], beams=['hat'], warmups=0, repeats=1)
        self.settings['tasks'][driver.Q4].update(shared, workers=2, check_workers=[], prefix_budgets_mib=[8, 32], sparse_strides=[8, 128])
        self.settings['tasks'][driver.Q5].update(shared, workers=[2])
        self.settings['tasks']['q2-grid-performance']['anchor_workers'] = []
        self.budget, self.stride = 32 << 20, 128
        self.commands = []
        self.reject_sparse = False
        self.enterContext(patch.object(driver, 'make_context', return_value=self.ctx))
        self.enterContext(patch.object(baseline, 'require', return_value=[]))
        self.enterContext(patch.object(baseline, 'timing_records', side_effect=self.official_timing))
        self.enterContext(patch.object(executor, 'run_ref', side_effect=self.reference))
        self.enterContext(patch.object(executor, 'run_unit', side_effect=self.unit))

    def reference(self, ctx, w, u):
        if w.task == driver.Q4:
            executor.write_swift_inputs(w, ctx.dir(w, 'ref'))
        return executor._record(w, u, 0, {'status': 'PASS', 'wall_s': 1})

    def official_timing(self, ctx, task, plan):
        records = []
        for w, units in plan:
            positions = baseline.timed_batches(w)
            for u in units:
                out = {'status': 'PASS', 'wall_s': len(positions), 'batch_indices': positions,
                       'batch_walls_s': [1] * len(positions)}
                records.extend(executor._record(w, u, b, out) for b in range(u.warmups + u.repeats))
        return records, []

    def unit(self, ctx, w, u, block):
        ini = executor.write_swift_inputs(w, executor.swift_dir(ctx, w, u))
        if w.task == driver.Q5:
            self.commands.append(executor.swift_argv(ctx, w, u, ini))
        best = u.params.get('prefix_cache_bytes') == self.budget or u.params.get('stride') == self.stride
        cost = 2 if best else 8
        ok = not (self.reject_sparse and u.method == 'sparse' and w.task == driver.Q4)
        return executor._record(w, u, block, {'status': 'PASS', 'wall_s': cost, 'peak_rss_bytes': 1024},
                                {'first_batch_total_s': cost / 2, 'followup_s': [cost / (2 * (w.batch_count - 1))] * (w.batch_count - 1)},
                                {'passed': ok, 'identical': ok, 'violations': [] if ok else ['differs from default']})

    def execute(self, names, resume=False):
        return driver.cmd_run(self.settings, names, resume, False, None)

    def assert_solver_selection(self):
        self.assertEqual(len(self.commands), 3)      # prefix-0, prefix, sparse
        prefix_vals = sorted(a[a.index('--prefix-cache-bytes') + 1] for a in self.commands if '--prefix-cache-bytes' in a)
        self.assertEqual(prefix_vals, sorted(['0', str(self.budget)]))
        self.assertEqual([a[a.index('--projection-checkpoint-stride') + 1]
                          for a in self.commands if '--projection-checkpoint-stride' in a], [str(self.stride)])

    def test_continuous_selection_standalone_resume_and_changed_recommendation(self):
        self.assertEqual(self.execute([driver.Q5, driver.Q4]), 0)
        self.assert_solver_selection()
        self.assertEqual(driver.cmd_export(self.settings, [driver.Q5]), 0)
        self.commands.clear()
        self.assertEqual(self.execute([driver.Q5], resume=True), 0)
        self.assertEqual(self.commands, [])
        self.budget, self.stride = 8 << 20, 8
        self.assertEqual(self.execute([driver.Q4]), 0)
        # Export preserves what Q5 actually ran while reporting the new Q4 choices.
        self.assertEqual(driver.cmd_export(self.settings, [driver.Q5]), 4)
        import json
        path = config.base_dir(self.settings) / 'results/data' / f'{driver.Q5}.json'
        check = json.loads(path.read_text())['parameter_check']
        self.assertEqual(check['source'], driver.Q4)
        self.assertEqual(check['configured'], {'prefix_cache_bytes': 32 << 20, 'sparse_stride': 128})
        self.assertEqual(check['matches'], {'prefix_cache_bytes': False, 'sparse_stride': False})
        self.assertEqual(self.execute([driver.Q5], resume=True), 0)
        self.assert_solver_selection()
        self.commands.clear()
        self.stride = 128
        self.assertEqual(self.execute([driver.Q4]), 0)
        self.assertEqual(self.execute([driver.Q5], resume=True), 0)
        self.assert_solver_selection()              # changing only the stride restarts both methods
        saved = executor.read_records(self.ctx, driver.Q5)
        self.settings['tasks'][driver.Q4]['repeats'] += 1
        self.assertEqual(self.execute([driver.Q5]), 2)
        self.assertEqual(executor.read_records(self.ctx, driver.Q5), saved)

    def test_missing_or_partial_current_q4_blocks_q5_even_with_old_export(self):
        old = config.base_dir(self.settings) / 'results/data' / f'{driver.Q4}.json'
        driver.write_metadata(old, {'global_recommendation': {'prefix_cache_bytes': self.budget, 'sparse_stride': self.stride}})
        self.assertEqual(self.execute([driver.Q5]), 2)
        self.reject_sparse = True
        self.assertEqual(self.execute([driver.Q4, driver.Q5]), 2)
        self.assertEqual(self.commands, [])
        self.assertFalse((self.ctx.records / f'{driver.Q5}.jsonl').exists())

    def test_resume_keeps_matching_legacy_blocks_and_their_selection_source(self):
        import csv
        self.assertEqual(self.execute([driver.Q4, driver.Q5]), 0)
        task = driver.Q5
        meta = driver.task_metadata(self.ctx, task)
        params = meta.pop('q4_recommendation')
        driver.write_metadata(self.ctx.records / f'{task}.machine.json', meta)
        legacy = [r for r in executor.read_records(self.ctx, task) if r['method'] != 'sparse']
        executor.replace_records(self.ctx, task, legacy)
        self.commands.clear()

        self.assertEqual(self.execute([task], resume=True), 0)
        self.assertEqual(len(self.commands), 1)
        argv = self.commands[0]
        self.assertEqual(argv[argv.index('--projection-checkpoint-stride') + 1], str(self.stride))
        plan = workloads.expand(self.settings, task, None, q5_parameters=params)
        records = driver.current_swift_records(self.ctx, task, plan, q5_parameters=params)
        results = config.base_dir(self.settings) / 'results'
        payload = export.export_task(task, records, results, q4_recommendation=params, measured_params=params)
        self.assertEqual(payload['parameter_check']['source'], 'mixed')
        self.assertTrue(all(payload['parameter_check']['matches'].values()))
        wid = plan[0][0].wid
        prefix = next(u for u in payload['workloads'][wid]['units'].values() if u['method'] == 'prefix')
        self.assertEqual(prefix['paired_prefix_over_sparse']['session']['n'], 0)
        with (results / 'tables' / f'{task}.csv').open() as stream:
            self.assertEqual({r['method']: r['parameter_source'] for r in csv.DictReader(stream)},
                             {'prefix-0': 'configuration', 'prefix': 'configuration', 'sparse': driver.Q4})

    def test_class_aware_q4_to_q5_distinct_zero_scattered_and_deduplication(self):
        import csv
        import json
        shared = dict(scenes=['deep-munk'], tracks=['sail', 'scattered-1d', 'scattered-2d'],
                      modes=['C'], beams=['hat'], warmups=0, repeats=1)
        self.settings['tasks'][driver.Q4].update(shared, workers=2, check_workers=[], check_tracks=[], check_beams=[],
                                                 prefix_budgets_mib=[0, 8, 32], sparse_strides=[8, 128])
        self.settings['tasks'][driver.Q5].update(shared, workers=[2])
        self.budget_cont, self.budget_scat, self.stride = 32 << 20, 0, 128

        def class_unit(ctx, w, u, block):
            ini = executor.write_swift_inputs(w, executor.swift_dir(ctx, w, u))
            if w.task == driver.Q5:
                self.commands.append((w.wid, u.method, executor.swift_argv(ctx, w, u, ini)))
            target_budget = self.budget_scat if w.pattern_class == 'scattered' else self.budget_cont
            best = (u.params.get('prefix_cache_bytes') == target_budget or u.params.get('stride') == self.stride)
            cost = 2 if best else (4 if u.method == 'prefix-0' else 8)
            return executor._record(w, u, block, {'status': 'PASS', 'wall_s': cost, 'peak_rss_bytes': 1024},
                                    {'first_batch_total_s': cost / 2,
                                     'followup_s': [cost / (2 * (w.batch_count - 1))] * (w.batch_count - 1)},
                                    {'passed': True, 'identical': True, 'violations': []})

        with patch.object(executor, 'run_unit', side_effect=class_unit):
            # 1) Scattered picks 0 MiB -> NO fallback to 256 MiB AND deduplicates prefix-scattered against prefix-0!
            self.assertEqual(self.execute([driver.Q4, driver.Q5]), 0)
            self.assertEqual(driver.cmd_export(self.settings, [driver.Q4, driver.Q5]), 0)
            q4 = json.loads((config.base_dir(self.settings) / 'results/data/q4-batch-parameters.json').read_text())
            self.assertEqual(q4['global_recommendation']['prefix_continuous_cache_bytes'], 32 << 20)
            self.assertEqual(q4['global_recommendation']['prefix_cache_bytes'], 32 << 20)
            self.assertEqual(q4['global_recommendation']['prefix_scattered_cache_bytes'], 0)
            self.assertEqual(q4['global_recommendation']['sparse_stride'], 128)
            self.assertFalse(any(m == 'prefix-scattered' for _, m, _ in self.commands))
            self.assertEqual(len([m for _, m, _ in self.commands if m == 'prefix-0']), 3)
            q5 = json.loads((config.base_dir(self.settings) / 'results/data/q5-batch-performance.json').read_text())
            self.assertFalse(q5['parameter_check']['prefix_scattered_same_as_continuous'])
            self.assertTrue(q5['parameter_check']['prefix_scattered_same_as_prefix0'])
            self.assertEqual(q5['parameter_check']['source'], driver.Q4)
            self.assertTrue(all(q5['parameter_check']['matches'].values()))
            self.assertEqual(q5['missing_official_units'], [])  # scattered-2d does NOT trigger missing official
            # Layer-1 -> Layer-2 paired_over_prefix0 and prefix-0 B* exported in JSON and CSV
            u_sail = q5['workloads']['deep-munk-sail-C-hat']['units']
            self.assertIn('paired_over_prefix0', u_sail['deep-munk-sail-C-hat:prefix:w2'])
            self.assertIn('paired_over_prefix0', u_sail['deep-munk-sail-C-hat:sparse:w2'])
            self.assertIn('sparse_vs_prefix_breakeven', u_sail['deep-munk-sail-C-hat:prefix-0:w2'])
            with (config.base_dir(self.settings) / 'results/tables/q5-batch-performance.csv').open() as f:
                csv_rows = list(csv.DictReader(f))
            self.assertTrue(any(r['method'] == 'prefix' and r['paired_over_prefix0_session_median'] for r in csv_rows))

            # 2) Distinct non-zero scattered budget (8 MiB != 32 MiB and != 0) -> emits prefix-scattered!
            self.commands.clear()
            self.budget_scat = 8 << 20
            self.assertEqual(self.execute([driver.Q4], resume=False), 0)
            self.assertEqual(self.execute([driver.Q5], resume=True), 0)
            self.assertEqual(driver.cmd_export(self.settings, [driver.Q5]), 0)
            ps_cmds = [argv for _, m, argv in self.commands if m == 'prefix-scattered']
            self.assertEqual(len(ps_cmds), 2)          # scattered-1d and scattered-2d
            self.assertTrue(all(a[a.index('--prefix-cache-bytes') + 1] == str(8 << 20) for a in ps_cmds))
            q5_dist = json.loads((config.base_dir(self.settings) / 'results/data/q5-batch-performance.json').read_text())
            self.assertFalse(q5_dist['parameter_check']['prefix_scattered_same_as_continuous'])
            self.assertFalse(q5_dist['parameter_check']['prefix_scattered_same_as_prefix0'])
            self.assertTrue(all(q5_dist['parameter_check']['matches'].values()))

            # 3) Equal budgets (continuous 32 MiB == scattered 32 MiB -> deduplicates prefix-scattered against prefix!)
            self.commands.clear()
            self.budget_scat = 32 << 20
            self.assertEqual(self.execute([driver.Q4], resume=False), 0)
            self.assertEqual(self.execute([driver.Q5], resume=True), 0)
            self.assertEqual(driver.cmd_export(self.settings, [driver.Q5]), 0)
            self.assertEqual(len(self.commands), 9)   # 3 workloads x (prefix-0, prefix, sparse) only
            self.assertFalse(any(m == 'prefix-scattered' for _, m, _ in self.commands))
            q5_dedup = json.loads((config.base_dir(self.settings) / 'results/data/q5-batch-performance.json').read_text())
            self.assertTrue(q5_dedup['parameter_check']['prefix_scattered_same_as_continuous'])
            self.assertFalse(q5_dedup['parameter_check']['prefix_scattered_same_as_prefix0'])
            self.assertTrue(all(q5_dedup['parameter_check']['matches'].values()))


class ExportTests(unittest.TestCase):
    def rec(self, uid, wid, method, block, wall, workers=1, group='parallel', extra=None, warmup=False, status='PASS', params=None):
        r = {'task': 't', 'uid': uid, 'wid': wid, 'label': wid, 'method': method, 'workers': workers, 'group': group,
             'params': params or {}, 'block': block, 'warmup': warmup, 'frequency_count': 8, 'n_rays': 101,
             'mode': 'C', 'beam': 'hat', 'track': '', 'kind': 'unit', 'status': status, 'wall_s': wall,
             'peak_rss_bytes': 1000}
        if extra:
            r['extra'] = extra
        return r

    def test_ratio_to_the_official_program_is_a_ratio_of_medians(self):
        official = [self.rec('w:official:w1', 'w', 'official', b, 9.0 + b, warmup=b == 0) for b in range(4)]   # 10, 11, 12
        swift = [self.rec('w:reuse-range:w1', 'w', 'reuse-range', b, 5.0 + b, warmup=b == 0) for b in range(4)]  # 6, 7, 8
        payload, rows = export.grid_performance(swift + official)
        r = payload['workloads']['w']['units']['w:reuse-range:w1']['ratio_to_official_same_workers']
        self.assertAlmostEqual(r['median'], 7.0 / 11.0)
        self.assertAlmostEqual(r['low'], 6.5 / 11.5)                 # q1(SWIFT) / q3(official)
        self.assertAlmostEqual(r['high'], 7.5 / 10.5)
        self.assertFalse(r['paired'])
        self.assertEqual(r['num']['n'], 3)
        self.assertEqual(payload['official_source'], 'baseline (separate session)')
        self.assertEqual(len(rows), 2)

    def test_anchor_compares_with_the_baseline_median(self):
        then = [self.rec('w:official:w8', 'w', 'official', b, 10.0 + b, workers=8, warmup=b == 0) for b in range(4)]
        now = [self.rec('w:official:w8', 'w', 'official', b, 12.0 * b, workers=8, warmup=b == 0) for b in range(2)]
        payload, rows = export.anchor(now, then)
        self.assertAlmostEqual(rows[0]['ratio_to_baseline'], 12.0 / 12.0)
        self.assertEqual((rows[0]['anchor_n'], rows[0]['baseline_n']), (1, 3))
        self.assertAlmostEqual(payload['summary']['max_abs_deviation'], 0.0)
        before = [dict(r, anchor_task='q2', phase='before', measurement_session='first') for r in now]
        retry = [dict(r, measurement_session='resume', wall_s=r['wall_s'] * 2) for r in before]
        _, rows = export.anchor(before + retry, then)
        self.assertEqual([(r['measurement_session'], r['ratio_to_baseline']) for r in rows],
                         [('first', 1.0), ('resume', 2.0)])

    def test_recommendation_prefers_lean_levels_within_session_tolerance(self):
        def level(method, lv, first, follow, rss, session=None, identical=True):
            q = lambda x: {'n': 3, 'median': x}                         # noqa: E731
            return {'method': method, 'level': lv, 'first_batch_total_s': q(first), 'followup_mean_s': q(follow),
                    'session_wall_s': q(session if session is not None else first + 7 * follow),
                    'peak_rss_bytes': rss, 'identical_to_default': identical}
        levels = [level('prefix', 0, 10, 5.0, 1), level('prefix', 8, 10, 4.0, 2), level('prefix', 64, 10, 2.02, 3),
                  level('prefix', 512, 10, 2.0, 4), level('prefix', 4096, 10, 1.99, 9, identical=False),
                  level('sparse', 8, 10, 3.0, 1), level('sparse', 64, 10, 2.05, 1), level('sparse', 256, 10, 2.5, 1)]
        self.assertEqual(export.recommend(levels, 'prefix')['level'], 64)       # 4096 excluded (not identical)
        self.assertIsNone(export.recommend([level('prefix', 8, 1, 1, 1, identical=None)], 'prefix'))
        self.assertEqual(export.recommend(levels, 'sparse')['level'], 64)
        self.assertEqual(export.pow2(48, up=True), 64)
        self.assertEqual(export.pow2(48, up=False), 32)
        self.assertEqual(export.pow2(0, up=True), 0)                           # no cache is a valid level
        self.assertEqual(export.global_prefix_budget([0, 0]), (256 << 20, True))   # but never the global recommendation
        self.assertEqual(export.global_prefix_budget([0, 8 << 20]), (8 << 20, False))
        self.assertEqual(export.global_prefix_budget([3 << 20, 0]), (4 << 20, False))

    def test_a_first_batch_follow_up_trade_off_still_gives_a_recommendation(self):
        # Sparse: a small stride precomputes more (slow start, fast follow-ups), a large one the reverse; no level is
        # within 5% of both bests, which used to leave the candidate list empty.
        q = lambda x: {'n': 3, 'median': x}                             # noqa: E731
        def level(stride, first, follow):
            return {'method': 'sparse', 'level': stride, 'first_batch_total_s': q(first), 'followup_mean_s': q(follow),
                    'session_wall_s': q(first + 7 * follow), 'peak_rss_bytes': 1, 'identical_to_default': True}
        levels = [level(8, 3.8, 0.0458), level(64, 3.06, 0.066)]
        pick = export.recommend(levels, 'sparse')
        self.assertEqual(pick['level'], 64)                  # session 3.52 vs 3.62: both within 5%, leaner wins
        self.assertTrue(pick['trade_off'])                   # but its follow-ups are 44% above the best
        levels = [level(8, 5.0, 0.01), level(64, 3.0, 0.10)]
        self.assertEqual(export.recommend(levels, 'sparse')['level'], 64)        # sessions 5.07 vs 3.70: 64 is the best
        levels = [level(8, 3.0, 0.01), level(64, 3.0, 0.10)]
        self.assertEqual(export.recommend(levels, 'sparse')['level'], 8)         # sessions 3.07 vs 3.70: only 8 is within 5%
        self.assertEqual(export.recommend([], 'sparse'), None)

    def test_q5_speedups_and_breakeven(self):
        def session(method, first, follow):
            extra = {'first_batch_total_s': first, 'followup_s': follow, 'batch_s': [first] + follow}
            return [self.rec(f'w:{method}:w8', 'w', method, b, first + sum(follow), workers=8, group='main', extra=extra)
                    for b in (1, 2)]
        official = [dict(self.rec('w:official:w8', 'w', 'official', b, 40.0, workers=8, group='main'),
                         batch_indices=[0, 1, 2, 3], batch_walls_s=[10.0, 10.0, 10.0, 10.0]) for b in (1, 2)]
        payload, rows = export.batch_performance(official + session('prefix', 20.0, [1.0, 1.0, 1.0]))
        entry = payload['workloads']['w']['units']['w:prefix:w8']
        self.assertAlmostEqual(entry['first_batch_speedup'], 0.5)
        self.assertAlmostEqual(entry['followup_speedup'], 10.0)
        self.assertEqual(entry['breakeven_batch'], 3)          # 20,21,22 vs 10,20,30 -> ahead from the third batch
        self.assertAlmostEqual(entry['cumulative_speedup'], 40.0 / 23.0)

    def test_q5_interpolates_between_real_positions_and_keeps_unreferenced_swift_data(self):
        extra = {'first_batch_total_s': 20.0, 'followup_s': [1.0, 1.0, 1.0], 'batch_s': [20.0, 1.0, 1.0, 1.0]}
        sessions = [self.rec('w:prefix:w8', 'w', 'prefix', b, 23.0, workers=8, group='main', extra=extra) for b in (1, 2)]
        official = [dict(self.rec('w:official:w8', 'w', 'official', 1, 37, workers=8, group='main'),
                         batch_indices=[0, 1, 3], batch_walls_s=[10, 12, 16])]
        payload, _ = export.batch_performance(official + sessions)
        e = payload['workloads']['w']['units']['w:prefix:w8']
        self.assertEqual(e['cumulative_official_s'], [10, 22, 36, 52])
        self.assertEqual(e['official_batch_s'], [10, 12, 16])
        self.assertEqual(e['official_batch_source'], ['measured', 'measured', 'interpolated', 'measured'])
        self.assertEqual(e['breakeven_batch'], 2)
        payload, rows = export.batch_performance(sessions)
        self.assertEqual((rows[0]['T1_s'], rows[0]['followup_mean_s'], rows[0]['official_blocks']), (20, 1, 0))
        self.assertIsNone(rows[0]['S_first'])
        self.assertIsNone(rows[0]['breakeven_batch'])

    def test_q5_sums_within_sessions_before_quartiles_and_speedup(self):
        swift = []
        for b, (first, second) in enumerate([(1, 8), (4, 3), (9, 1)]):
            swift.append(self.rec('w:p', 'w', 'prefix', b, first + second, extra={
                'first_batch_total_s': first, 'followup_s': [second], 'batch_s': [first, second]}))
        official = [dict(self.rec('w:o', 'w', 'official', b, 2 * t), batch_indices=[0, 1],
                         batch_walls_s=[t, t]) for b, t in enumerate([4, 5, 6])]
        payload, rows = export.batch_performance(swift + official)
        self.assertEqual(rows[0]['cumulative_s'], 9)  # median of 9, 7, 10
        self.assertAlmostEqual(rows[0]['S_cumulative'], 10 / 9)
        self.assertAlmostEqual(rows[0]['S_cumulative_low'], 9 / 9.5)
        self.assertEqual(payload['workloads']['w']['units']['w:p']['breakeven_late'], None)

    def test_consistency_table_marks_failures(self):
        ref = dict(self.rec('w:ref', 'w', 'ref', 0, 3.0), kind='ref')
        ok = dict(self.rec('w:nonreuse:w1', 'w', 'nonreuse', 0, 2.0, group='main'),
                  check={'passed': True, 'violations': [], 'summary': {'rel_l2_max': 0.0, 'equal_fraction': 1.0}})
        bad = dict(self.rec('w:reuse-serial:w1', 'w', 'reuse-serial', 0, 2.5, group='main'),
                   check={'passed': False, 'violations': ['rel_l2 above 1e-07'],
                          'summary': {'rel_l2_max': 1e-5, 'equal_fraction': 0.9}})
        payload, rows = export.consistency('t', [ref, ok, bad], ('nonreuse', 'reuse-serial'))
        self.assertEqual(payload['summary'], {'workloads': 1, 'passed': 0, 'failed_attempts': []})
        self.assertEqual(rows[0]['official_s'], 3.0)
        self.assertFalse(rows[0]['both_bitwise_equal'])
        good = dict(ok, method='reuse-serial', uid=bad['uid'], pair={'identical': True})
        payload, rows = export.consistency('t', [dict(ref, status='FAIL'), bad, ok, ref, good], ('nonreuse', 'reuse-serial'))
        self.assertEqual(payload['summary']['passed'], 1)
        self.assertEqual(len(payload['summary']['failed_attempts']), 1)
        for incomplete in ([ref], [ref, ok], [ref, ok, dict(good, pair={})]):
            self.assertFalse(export.consistency('t', incomplete, ('nonreuse', 'reuse-serial'))[1][0]['both_bitwise_equal'])

    def test_paired_ratios_use_only_shared_blocks_from_the_same_invocation(self):
        a = {1: {'wall_s': 1, 'measurement_session': 'a'}, 2: {'wall_s': 10, 'measurement_session': 'a'}}
        b = {1: {'wall_s': 2, 'measurement_session': 'a'}, 2: {'wall_s': 1, 'measurement_session': 'b'}}
        self.assertEqual(export.paired_ratio(a, b)['n'], 1)
        self.assertEqual(export.paired_ratio(a, b)['median'], 0.5)
        self.assertEqual(export.paired_ratio({0: {'wall_s': 1}}, {0: {'wall_s': 1}})['n'], 0)

    def test_secondary_workers_cannot_supply_q4_recommendation(self):
        ref = dict(self.rec('w:ref', 'w', 'ref', 0, 1), kind='ref')
        extra = {'first_batch_total_s': 1, 'followup_s': [1], 'batch_s': [1, 1]}
        params = {'prefix_cache_bytes': 8 << 20}
        low = dict(self.rec('w:p:w1', 'w', 'prefix', 0, 2, params=params, extra=extra),
                   check={'identical': True, 'passed': True})
        data = [dict(low, block=i, extra={**extra, 'hot_cache': {'hot_cache_peak_bytes': p, 'hot_cache_evictions': e}})
                for i, (p, e) in enumerate([(16, 2), (8, 4)])]
        curve = export.session_curves(data)[0]
        self.assertEqual(curve['hot_cache'], {'hot_cache_peak_bytes': 16, 'hot_cache_evictions': 3})
        self.assertEqual(curve['hot_cache_by_block'][1]['hot_cache_peak_bytes'], 8)
        bad = self.rec('w:p:w8', 'w', 'prefix', 0, 1, workers=8, params=params, status='FAIL')
        spec = {'workers': 8, 'repeats': 1, 'prefix_budgets_mib': [8], 'sparse_strides': [64]}
        payload, _, _ = export.batch_parameters([ref, low, bad], spec, ['w'])
        self.assertEqual(payload['global_recommendation'], {})

    def test_driver_exports_swift_and_reports_missing_q5_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = config.load(CONFIG, 'verification')
            settings['root'] = Path(tmp)
            task = 'q5-batch-performance'
            spec = settings['tasks'][task]
            spec.update(scenes=['deep-munk'], tracks=['sail'], modes=['C'], beams=['hat'], workers=[2])
            ctx = _ctx(settings, config.base_dir(settings))
            # An earlier Q5 has only its configured values in the task conditions.
            parameters = {'prefix_cache_bytes': 32 << 20, 'sparse_stride': 128}
            w, units = workloads.expand(settings, task, {}, q5_parameters=parameters)[0]
            u = next(u for u in units if u.method == 'prefix')
            executor.write_swift_inputs(w, executor.swift_dir(ctx, w, u))
            extra = {'first_batch_total_s': 2, 'followup_s': [1, 1, 1], 'batch_s': [1, 1, 1, 1]}
            for block in range(u.warmups + u.repeats):
                executor.write_records(ctx, task, executor._record(w, u, block, {'status': 'PASS', 'wall_s': 5,
                                       'peak_rss_bytes': 100}, extra, {'passed': True, 'violations': []} if block == 0 else None))
            driver.write_metadata(ctx.records / f'{task}.machine.json',
                                  {'machine': ctx.machine, 'conditions': driver.run_conditions(ctx, task, parameters)})
            with patch.object(driver, 'make_context', return_value=ctx):
                self.assertNotEqual(driver.cmd_export(settings, [task]), 0)
            import json
            data = json.loads((config.base_dir(settings) / 'results/data' / f'{task}.json').read_text())
            self.assertEqual(len(data['missing_official_units']), 1)
            self.assertEqual(data['parameter_check']['source'], 'configuration')
            self.assertEqual(data['parameter_check']['configured'], parameters)
            self.assertIsNone(data['parameter_check']['matches']['prefix_cache_bytes'])
            e = data['workloads'][w.wid]['units'][u.uid]
            self.assertEqual(e['first_batch_total_s'], 2)
            self.assertIsNone(e['first_batch_speedup'])

    def test_q4_class_aware_recommendations_and_overhead(self):
        def rec(wid, pclass, beam, method, level, wall, workers=8, block=1, identical=True):
            param = {'prefix_cache_bytes': level} if method == 'prefix' else {'stride': level}
            return {'task': 'q4-batch-parameters', 'uid': f'{wid}:{method}:{level}:w{workers}', 'wid': wid,
                    'label': wid, 'method': method, 'workers': workers, 'group': f'{method}-w{workers}',
                    'params': param, 'block': block, 'warmup': False, 'frequency_count': 8, 'n_rays': 101,
                    'mode': 'C', 'beam': beam, 'track': 'sail' if pclass == 'continuous' else 'scattered-1d',
                    'pattern_class': pclass, 'official_comparable': True, 'kind': 'unit', 'status': 'PASS',
                    'wall_s': wall, 'peak_rss_bytes': 1000,
                    'extra': {'first_batch_total_s': wall * 0.4, 'followup_s': [wall * 0.1] * 6, 'setup_s': 0.1,
                              'sparse_precompute_s': 0.2 if method == 'sparse' else 0.0,
                              'sparse_checkpoint_count': 10 if method == 'sparse' else 0,
                              'sparse_checkpoint_bytes': 480 if method == 'sparse' else 0,
                              'hot_cache': {'hot_cache_hits': 10, 'hot_cache_misses': 0, 'hot_cache_evictions': 0,
                                            'hot_cache_peak_bytes': 512, 'prefix_resumes': 5,
                                            'prepared_event_prefix_bytes': 256}},
                    'check': {'identical': identical, 'passed': identical, 'violations': [] if identical else ['diff']}}

        def ref(wid, pclass, beam):
            return {'task': 'q4-batch-parameters', 'uid': f'{wid}:ref', 'wid': wid, 'label': wid, 'method': 'ref',
                    'workers': 8, 'group': 'main', 'params': {}, 'block': 0, 'warmup': False, 'frequency_count': 8,
                    'n_rays': 101, 'mode': 'C', 'beam': beam, 'track': '', 'pattern_class': pclass,
                    'official_comparable': True, 'kind': 'ref', 'status': 'PASS', 'wall_s': 1.0, 'peak_rss_bytes': 1000}

        spec = {'workers': 8, 'repeats': 1, 'prefix_budgets_mib': [0, 128, 2048], 'sparse_strides': [32, 64, 128]}
        # Continuous hat & gaussian both pick 0 MiB (fallback -> 256 MiB!) and stride 128; scattered hat picks 0 MiB & stride 64.
        rows = [
            ref('w-cont-hat', 'continuous', 'hat'), ref('w-scat-hat', 'scattered', 'hat'),
            ref('w-cont-gau', 'continuous', 'gaussian'),
            rec('w-cont-hat', 'continuous', 'hat', 'prefix', 0, 10.0),
            rec('w-cont-hat', 'continuous', 'hat', 'prefix', 128 << 20, 10.2),
            rec('w-cont-hat', 'continuous', 'hat', 'prefix', 2048 << 20, 10.1),
            rec('w-cont-hat', 'continuous', 'hat', 'sparse', 32, 12.0),
            rec('w-cont-hat', 'continuous', 'hat', 'sparse', 64, 11.0),
            rec('w-cont-hat', 'continuous', 'hat', 'sparse', 128, 10.0),
            rec('w-scat-hat', 'scattered', 'hat', 'prefix', 0, 10.0),
            rec('w-scat-hat', 'scattered', 'hat', 'prefix', 128 << 20, 15.0),
            rec('w-scat-hat', 'scattered', 'hat', 'prefix', 2048 << 20, 10.4),
            rec('w-scat-hat', 'scattered', 'hat', 'sparse', 32, 10.1),
            rec('w-scat-hat', 'scattered', 'hat', 'sparse', 64, 10.0),
            rec('w-scat-hat', 'scattered', 'hat', 'sparse', 128, 13.0),
            rec('w-cont-gau', 'continuous', 'gaussian', 'prefix', 0, 10.0),
            rec('w-cont-gau', 'continuous', 'gaussian', 'prefix', 128 << 20, 10.2),
            rec('w-cont-gau', 'continuous', 'gaussian', 'prefix', 2048 << 20, 10.1),
            rec('w-cont-gau', 'continuous', 'gaussian', 'sparse', 32, 10.5),
            rec('w-cont-gau', 'continuous', 'gaussian', 'sparse', 64, 10.2),
            rec('w-cont-gau', 'continuous', 'gaussian', 'sparse', 128, 10.0),
        ]
        # Give block=0 check records as well (check_of looks for block == 0)
        rows += [dict(r, block=0, warmup=True) for r in rows if r['kind'] == 'unit']
        payload, csv_rows, picks = export.batch_parameters(
            rows, spec, ['w-cont-hat', 'w-scat-hat', 'w-cont-gau'],
            workload_classes={'w-cont-hat': 'continuous', 'w-scat-hat': 'scattered', 'w-cont-gau': 'continuous'})
        g = payload['global_recommendation']
        self.assertEqual(g['prefix_continuous_cache_bytes'], 256 << 20)
        self.assertEqual(g['prefix_cache_bytes'], 256 << 20)
        self.assertTrue(g['prefix_cache_fallback'])
        self.assertEqual(g['prefix_scattered_cache_bytes'], 0)
        self.assertEqual((g['sparse_stride'], g['sparse_continuous_stride'], g['sparse_scattered_stride']), (64, 128, 64))
        wcont_sparse = payload['workloads']['w-cont-hat']['recommendation']['sparse']
        self.assertEqual(wcont_sparse['selected_global_level'], 64)
        self.assertAlmostEqual(wcont_sparse['selected_setting_overhead_pct'], 10.0)
        wscat_prefix = payload['workloads']['w-scat-hat']['recommendation']['prefix']
        self.assertEqual(wscat_prefix['selected_global_level'], 0)
        self.assertAlmostEqual(wscat_prefix['selected_setting_overhead_pct'], 0.0)
        self.assertEqual(len(picks), 6)
        self.assertEqual(csv_rows[0]['prefix_reuse_rate'], 1.0)
        self.assertEqual(csv_rows[0]['prepared_event_prefix_bytes'], 256)
        # by_beam diagnostics report independent beam picks and worst joint-setting overhead per beam
        self.assertEqual(set(payload['by_beam']), {'hat', 'gaussian'})
        self.assertEqual(payload['by_beam']['gaussian']['sparse_stride'], 128)
        self.assertAlmostEqual(payload['by_beam']['gaussian']['max_selected_setting_overhead_pct']['sparse'], 2.0)
        self.assertAlmostEqual(payload['by_beam']['hat']['max_selected_setting_overhead_pct']['sparse'], 10.0)
        # Partial Q4: an unstarted expected gaussian workload must withhold premature by_beam['gaussian'] picks
        partial, _, _ = export.batch_parameters(
            rows, spec, ['w-cont-hat', 'w-scat-hat', 'w-cont-gau', 'w-unstarted-gaussian'],
            workload_classes={'w-cont-hat': 'continuous', 'w-scat-hat': 'scattered',
                              'w-cont-gau': 'continuous', 'w-unstarted-gaussian': 'continuous'},
            workload_beams={'w-cont-hat': 'hat', 'w-scat-hat': 'hat',
                            'w-cont-gau': 'gaussian', 'w-unstarted-gaussian': 'gaussian'})
        self.assertEqual(partial['by_beam']['gaussian']['workloads'], 2)
        self.assertNotIn('prefix_continuous_cache_bytes', partial['by_beam']['gaussian'])
        self.assertNotIn('sparse_stride', partial['by_beam']['gaussian'])
        self.assertEqual(partial['by_beam']['hat']['sparse_stride'], 64)

    def test_sparse_vs_prefix_breakeven_regimes_and_matched_sessions(self):
        def mk(t1, tsub, sess='s1'):
            return {'measurement_session': sess, 'extra': {'first_batch_total_s': t1, 'followup_s': [tsub] * 15}}
        # 1) sparse_catches_up in-session: T1_s=20, T1_p=10 (+10), Tsub_p=3, Tsub_s=1 (+2) -> B* = 1 + 10/2 = 6.0
        r1 = export.sparse_vs_prefix_breakeven({1: mk(20, 1), 2: mk(22, 1)}, {1: mk(10, 3), 2: mk(10, 3)}, 16)
        self.assertEqual((r1['regime'], r1['n'], r1['matched_blocks_sparse_followup_faster'], r1['extrapolated_beyond_batches']),
                         ('sparse_catches_up', 2, 2, False))
        self.assertAlmostEqual(r1['breakeven_batch'], 6.5)
        self.assertAlmostEqual(r1['q1'], 6.25)
        self.assertAlmostEqual(r1['q3'], 6.75)
        # 2) sparse_catches_up extrapolated beyond K=16
        r2 = export.sparse_vs_prefix_breakeven({1: mk(50, 1)}, {1: mk(10, 3)}, 16)
        self.assertEqual((r2['regime'], r2['extrapolated_beyond_batches']), ('sparse_catches_up', True))
        self.assertAlmostEqual(r2['breakeven_batch'], 21.0)
        # 3) sparse_wins_from_batch1 (including negative clamp to 0.0)
        r3 = export.sparse_vs_prefix_breakeven({1: mk(8, 1)}, {1: mk(10, 3)}, 16)
        self.assertEqual((r3['regime'], r3['breakeven_batch'], r3['extrapolated_beyond_batches']),
                         ('sparse_wins_from_batch1', 0.0, False))
        r3b = export.sparse_vs_prefix_breakeven({1: mk(9, 1)}, {1: mk(10, 3)}, 16)
        self.assertEqual(r3b['regime'], 'sparse_wins_from_batch1')
        self.assertAlmostEqual(r3b['breakeven_batch'], 0.5)
        # 4) prefix_faster
        r4 = export.sparse_vs_prefix_breakeven({1: mk(15, 3)}, {1: mk(10, 2)}, 16)
        self.assertEqual((r4['regime'], r4['breakeven_batch'], r4['matched_blocks_sparse_followup_faster']),
                         ('prefix_faster', None, 0))
        # 5) sparse_batch1_only
        r5 = export.sparse_vs_prefix_breakeven({1: mk(8, 3)}, {1: mk(10, 2)}, 16)
        self.assertEqual((r5['regime'], r5['breakeven_batch']), ('sparse_batch1_only', None))
        # 6) unresolved (mixed sign across matched blocks)
        r6 = export.sparse_vs_prefix_breakeven({1: mk(15, 1), 2: mk(15, 4)}, {1: mk(10, 3), 2: mk(10, 2)}, 16)
        self.assertEqual((r6['regime'], r6['breakeven_batch'], r6['q1'], r6['matched_blocks_sparse_followup_faster']),
                         ('unresolved', None, None, 1))
        # 7) unmatched sessions excluded
        r7 = export.sparse_vs_prefix_breakeven({1: mk(20, 1, 's1')}, {1: mk(10, 3, 's2')}, 16)
        self.assertEqual((r7['n'], r7['regime']), (0, None))
        # 8) paired per-block median always stays inside [q1, q3] even when unpaired medians would diverge
        sp = {1: mk(10, 1.9), 2: mk(12, 2.9), 3: mk(20, 1.0)}
        pr = {1: mk(9, 2.0), 2: mk(11, 3.0), 3: mk(19, 4.0)}
        r8 = export.sparse_vs_prefix_breakeven(sp, pr, 16)
        self.assertEqual((r8['regime'], r8['n'], r8['matched_blocks_sparse_followup_faster']), ('sparse_catches_up', 3, 3))
        self.assertAlmostEqual(r8['breakeven_batch'], 11.0)
        self.assertLessEqual(r8['q1'], r8['breakeven_batch'])
        self.assertLessEqual(r8['breakeven_batch'], r8['q3'])


class Q5bSpeedSensitivityTests(unittest.TestCase):
    """End-to-end driver, deduplication, inline scattered-1d v->inf closure, and peer-session verification for Q5b."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.settings = config.load(CONFIG, 'verification')
        self.settings['root'] = Path(self.tmp.name)
        self.ctx = _ctx(self.settings, config.base_dir(self.settings))
        self.ctx.machine['bellhop'] = self.ctx.bellhop_meta
        shared = dict(scenes=['shallow-waveguide'], tracks=['sail', 'scattered-1d'],
                      modes=['C'], beams=['hat'], warmups=0, repeats=2)
        self.settings['tasks'][driver.Q4].update(shared, workers=4, check_workers=[], check_tracks=[], check_beams=[],
                                                 prefix_budgets_mib=[8, 64, 256], sparse_strides=[8, 64])
        self.settings['tasks'][driver.Q5B].update(modes=['C'], beams=['hat'], speeds_m_s=[5, 40],
                                                  include_scattered_1d=True, workers=4, tight_prefix_mib=256,
                                                  warmups=0, repeats=2)
        self.settings['tasks']['q2-grid-performance']['anchor_workers'] = []
        self.budget_cont, self.budget_scat, self.stride = 64 << 20, 8 << 20, 64
        self.commands = []
        self.enterContext(patch.object(driver, 'make_context', return_value=self.ctx))
        self.enterContext(patch.object(baseline, 'require', return_value=[]))
        self.enterContext(patch.object(executor, 'run_ref', side_effect=self.reference))
        self.enterContext(patch.object(executor, 'run_unit', side_effect=self.unit))

    def reference(self, ctx, w, u):
        if w.task == driver.Q4:
            executor.write_swift_inputs(w, ctx.dir(w, 'ref'))
        return executor._record(w, u, 0, {'status': 'PASS', 'wall_s': 1.0})

    def unit(self, ctx, w, u, block):
        ini = executor.write_swift_inputs(w, executor.swift_dir(ctx, w, u))
        if w.task == driver.Q5B:
            self.commands.append((w.wid, u.method, executor.swift_argv(ctx, w, u, ini)))
        if w.task == driver.Q4:
            target = self.budget_scat if w.pattern_class == 'scattered' else self.budget_cont
            best = u.params.get('prefix_cache_bytes') == target or u.params.get('stride') == self.stride
            cost = 2.0 if best else 8.0
            first, fsub = cost * 0.4, cost * 0.2
        elif u.method == 'sparse':
            first, fsub = 12.0, 1.0
        elif u.method == 'prefix-0':
            first, fsub = 5.0, 5.0
        else:
            first, fsub = 4.0, (4.0 if w.speed_m_s == 40.0 or w.track == 'scattered-1d' else 0.5)
        n_follow = w.batch_count - 1
        wall = first + n_follow * fsub
        extra = {'setup_s': 0.5, 'sparse_precompute_s': 1.0 if u.method == 'sparse' else 0.0,
                 'sparse_checkpoint_count': 20 if u.method == 'sparse' else 0,
                 'sparse_checkpoint_bytes': 960 if u.method == 'sparse' else 0,
                 'first_batch_total_s': first, 'followup_s': [fsub] * n_follow,
                 'hot_cache': {'hot_cache_hits': 0 if u.method == 'prefix-0' else 10,
                               'hot_cache_misses': 10 if u.method == 'prefix-0' else 2,
                               'hot_cache_evictions': 3 if w.speed_m_s == 40.0 and u.method != 'prefix-0' else 0,
                               'hot_cache_peak_bytes': 0 if u.method == 'prefix-0' else 1024,
                               'prefix_resumes': 0 if u.method == 'prefix-0' else 4,
                               'prepared_event_prefix_bytes': 0 if u.method == 'prefix-0' else 512}}
        return executor._record(w, u, block, {'status': 'PASS', 'wall_s': wall, 'peak_rss_bytes': 2048},
                                extra, {'passed': True, 'identical': True, 'violations': []} if block == 0 else None)

    def test_q5b_standalone_inline_scattered_and_deduplication(self):
        import csv
        import json

        # 1) Missing Q4 blocks Q5b with exit 2
        self.assertEqual(driver.cmd_run(self.settings, [driver.Q5B], False, False, None), 2)

        # 2) Run Q4 + Q5b: 3 workloads (speed-5, speed-40, inline scattered-1d) x 4 methods x 2 blocks = 24
        self.assertEqual(driver.cmd_run(self.settings, [driver.Q4, driver.Q5B], False, False, None), 0)
        self.assertEqual(driver.cmd_export(self.settings, [driver.Q5B]), 0)
        self.assertEqual(len(self.commands), 3 * 4 * 2)
        data_path = config.base_dir(self.settings) / 'results/data/q5b-speed-sensitivity.json'
        csv_path = config.base_dir(self.settings) / 'results/tables/q5b-speed-sensitivity.csv'
        q5b = json.loads(data_path.read_text(),
                         parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f'bad JSON constant {c}')))
        self.assertFalse(q5b['parameter_check']['prefix_q4_same_as_tight'])
        self.assertFalse(q5b['parameter_check']['prefix_q4_same_as_prefix0'])
        self.assertTrue(all(q5b['parameter_check']['matches'].values()))
        # Check inline scattered-1d endpoint has same-session prefix-0, prefix-tight, prefix-q4, sparse + realized stats
        scat_w = next(w for w, _ in workloads.expand(self.settings, driver.Q5B, {}) if w.track == 'scattered-1d')
        scat_rs = [r for r, _ in scat_w.points]
        exp_mean, exp_span = sum(scat_rs) / len(scat_rs), round(max(scat_rs) - min(scat_rs), 6)
        w_scat = q5b['workloads']['shallow-waveguide-scattered-1d-C-hat']['units']
        self.assertEqual({u['method'] for u in w_scat.values()}, {'prefix-0', 'prefix-tight', 'prefix-q4', 'sparse'})
        for m in ('prefix-0', 'prefix-tight', 'prefix-q4'):
            u = w_scat[f'shallow-waveguide-scattered-1d-C-hat:{m}:w4']
            self.assertIsNone(u['speed_m_s'])
            self.assertTrue(u['is_scattered_endpoint'])
            self.assertAlmostEqual(u['mean_range_m'], exp_mean, places=9)
            self.assertAlmostEqual(u['range_span_m'], exp_span, places=9)
            b = u['sparse_vs_prefix_breakeven']
            self.assertEqual((b['regime'], b['n']), ('sparse_catches_up', 2))
            self.assertLessEqual(b['q1'], b['breakeven_batch'])
            self.assertLessEqual(b['breakeven_batch'], b['q3'])
        self.assertEqual(w_scat['shallow-waveguide-scattered-1d-C-hat:prefix-0:w4']['prefix_reuse_rate'], 0.0)
        self.assertIn('paired_over_prefix0', w_scat['shallow-waveguide-scattered-1d-C-hat:prefix-tight:w4'])
        self.assertIn('paired_over_prefix0', w_scat['shallow-waveguide-scattered-1d-C-hat:sparse:w4'])
        with csv_path.open() as f:
            rows = list(csv.DictReader(f))
        by_m = {(r['speed_m_s'], r['method']): r for r in rows}
        self.assertEqual(by_m['40.0', 'prefix-0']['parameter_source'], 'configuration')
        self.assertEqual(by_m['40.0', 'prefix-tight']['parameter_source'], 'configuration')
        self.assertEqual(by_m['40.0', 'prefix-q4']['parameter_source'], driver.Q4)
        self.assertEqual(by_m['inf', 'prefix-tight']['is_scattered_endpoint'], 'True')
        self.assertAlmostEqual(float(by_m['inf', 'prefix-tight']['mean_range_m']), exp_mean, places=9)
        self.assertTrue(by_m['inf', 'sparse']['paired_over_prefix0_session_median'])

        # 3) Changing ONLY scattered Prefix budget in Q4 does NOT invalidate Q5b on resume!
        self.commands.clear()
        self.budget_scat = 64 << 20
        self.assertEqual(driver.cmd_run(self.settings, [driver.Q4], False, False, None), 0)
        self.assertEqual(driver.cmd_run(self.settings, [driver.Q5B], True, False, None), 0)
        self.assertEqual(self.commands, [])
        self.assertEqual(driver.cmd_export(self.settings, [driver.Q5B]), 0)

        # 4) Continuous budget == tight_prefix_mib (256 MiB): Q5b restarts on resume, deduplicates prefix-q4!
        self.commands.clear()
        self.budget_cont = 256 << 20
        self.assertEqual(driver.cmd_run(self.settings, [driver.Q4], False, False, None), 0)
        self.assertEqual(driver.cmd_export(self.settings, [driver.Q5B]), 4)
        self.assertEqual(driver.cmd_run(self.settings, [driver.Q5B], True, False, None), 0)
        self.assertEqual(driver.cmd_export(self.settings, [driver.Q5B]), 0)
        self.assertEqual(len(self.commands), 3 * 3 * 2)      # 3 workloads x (prefix-0, prefix-tight, sparse) x 2 blocks
        self.assertFalse(any(m == 'prefix-q4' for _, m, _ in self.commands))
        q5b_dedup = json.loads(data_path.read_text())
        self.assertTrue(q5b_dedup['parameter_check']['prefix_q4_same_as_tight'])
        self.assertTrue(all(q5b_dedup['parameter_check']['matches'].values()))

    def test_q5b_block0_peer_session_check_and_sparse_failure_propagation(self):
        params = {'prefix_cache_bytes': 64 << 20, 'sparse_stride': 64}
        plan = workloads.expand(self.settings, driver.Q5B, {}, q5_parameters=params)[:1]
        w, units = plan[0]

        class FakeBP:
            def __init__(self, payloads):
                self.payloads = payloads
            def read_batch_session(self, path):
                return self.payloads[path.parent.name]
            def arrays_equal(self, a, b):
                return [] if a == b else ['field/transfer_real differs']

        with tempfile.TemporaryDirectory() as tmp:
            ctx = _ctx(self.settings, Path(tmp))
            ctx.batch_parity = FakeBP({'prefix-0_w4': {'v': 1}, 'prefix-tight_w4': {'v': 1},
                                       'prefix-q4_w4': {'v': 1}, 'sparse_w4': {'v': 1}})

            def fake_run(c, wl, u, b):
                d = executor.swift_dir(c, wl, u)
                executor.write_swift_inputs(wl, d)
                (d / 'out_batches.json').write_text('{}')
                return executor._record(wl, u, b, {'status': 'PASS', 'wall_s': 2.0, 'peak_rss_bytes': 100},
                                        {'first_batch_total_s': 1.0, 'followup_s': [0.5] * (wl.batch_count - 1)})

            with patch.object(executor, 'run_unit', side_effect=fake_run):
                res = executor.run_plan(ctx, driver.Q5B, plan, resume=False, log=lambda m: None)
            self.assertEqual(res['failed'], 0)
            recs = [r for r in executor.read_records(ctx, driver.Q5B) if r['block'] == 0]
            self.assertEqual(len(recs), 4)
            self.assertTrue(all(r['check']['passed'] and r['check']['identical'] for r in recs))
            for u in units:
                self.assertFalse((executor.swift_dir(ctx, w, u) / 'out_batches.json').exists())

            def sparse_fails(c, wl, u, b):
                if u.method == 'sparse':
                    return executor._record(wl, u, b, {'status': 'FAIL', 'error': 'oom'})
                return fake_run(c, wl, u, b)

            with patch.object(executor, 'run_unit', side_effect=sparse_fails):
                res_fail = executor.run_plan(ctx, driver.Q5B, plan, resume=False, log=lambda m: None)
            self.assertGreaterEqual(res_fail['failed'], 4)
            by_m = {r['method']: r for r in executor.read_records(ctx, driver.Q5B) if r['block'] == 0}
            self.assertFalse(by_m['prefix-0']['check']['passed'])
            self.assertFalse(by_m['prefix-tight']['check']['passed'])
            self.assertFalse(by_m['prefix-q4']['check']['passed'])


class Q5cLossyComparisonTests(unittest.TestCase):
    """End-to-end driver, ample-budget guard, dual block-0 checks, independent CVWT/CVW ratios, and a0-anchor for Q5c."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.settings = config.load(CONFIG, 'verification')
        self.settings['root'] = Path(self.tmp.name)
        self.ctx = _ctx(self.settings, config.base_dir(self.settings))
        self.ctx.machine['bellhop'] = self.ctx.bellhop_meta
        shared_q4 = dict(scenes=['shallow-waveguide'], tracks=['sail', 'scattered-1d'],
                         modes=['C'], beams=['hat'], warmups=0, repeats=1)
        self.settings['tasks'][driver.Q4].update(shared_q4, workers=4, check_workers=[], check_tracks=[], check_beams=[],
                                                 prefix_budgets_mib=[256, 1024, 2048], sparse_strides=[8, 64])
        self.settings['tasks'][driver.Q5C].update(
            scene_pairs=[['shallow-waveguide', 'shallow-waveguide-lossy']],
            tracks=['sail'], modes=['C'], beams=['hat'],
            workers=4, tight_prefix_mib=256, ample_prefix_mib=2048, warmups=0, repeats=2,
        )
        self.settings['tasks']['q2-grid-performance'].update(anchor_workers=[1], anchor_warmups=0, anchor_repeats=1)
        self.budget_cont, self.stride = 1024 << 20, 64
        self.commands = []
        self.peer_mismatch = False
        self.official_fail = False
        self.enterContext(patch.object(driver, 'make_context', return_value=self.ctx))
        self.enterContext(patch.object(baseline, 'require', return_value=[]))
        self.enterContext(patch.object(baseline, 'timing_records', side_effect=self.official_timing))
        self.enterContext(patch.object(baseline, 'run_official', side_effect=self.fake_anchor_official))
        self.enterContext(patch.object(executor, 'run_ref', side_effect=self.reference))
        self.enterContext(patch.object(executor, 'run_unit', side_effect=self.unit))

    def reference(self, ctx, w, u):
        if w.task == driver.Q4:
            executor.write_swift_inputs(w, ctx.dir(w, 'ref'))
        return executor._record(w, u, 0, {'status': 'PASS', 'wall_s': 1.0})

    def fake_anchor_official(self, ctx, w, u, block, *, source='baseline'):
        rec = executor._record(w, u, block, {'status': 'PASS', 'wall_s': 2.0})
        rec['source'] = source
        return rec

    def official_timing(self, ctx, task, plan):
        records = []
        for w, units in plan:
            positions = baseline.timed_batches(w)
            scale = 2.0 if w.medium == 'CVWT' else 1.0
            for u in units:
                if positions == [None]:
                    out = {'status': 'PASS', 'wall_s': 2.0}
                else:
                    out = {'status': 'PASS', 'wall_s': len(positions) * 10.0 * scale,
                           'batch_indices': positions, 'batch_walls_s': [10.0 * scale] * len(positions)}
                records.extend(executor._record(w, u, b, out) for b in range(u.warmups + u.repeats))
        return records, []

    def unit(self, ctx, w, u, block):
        d = executor.swift_dir(ctx, w, u)
        ini = executor.write_swift_inputs(w, d)
        if w.task == driver.Q5C:
            self.commands.append((w.wid, u.method, executor.swift_argv(ctx, w, u, ini)))
            if block == 0:
                (d / 'out_batches.json').write_text('{}')
        if w.task == driver.Q4:
            best = u.params.get('prefix_cache_bytes') == self.budget_cont or u.params.get('stride') == self.stride
            cost = 2.0 if best else 8.0
            first, fsub = cost * 0.4, cost * 0.2
        else:
            lossy_mul = 3.0 if w.medium == 'CVWT' else 1.0
            if u.method == 'sparse':
                first, fsub = 10.0 * (1.2 if w.medium == 'CVWT' else 1.0), 1.0 * (1.2 if w.medium == 'CVWT' else 1.0)
            elif u.method == 'prefix-0':
                first, fsub = 5.0 * lossy_mul, 4.0 * lossy_mul
            else:
                first, fsub = 4.0 * lossy_mul, 2.0 * lossy_mul
        n_follow = w.batch_count - 1
        wall = first + n_follow * fsub
        extra = {'setup_s': 0.5, 'sparse_precompute_s': 1.0 if u.method == 'sparse' else 0.0,
                 'sparse_checkpoint_count': 20 if u.method == 'sparse' else 0,
                 'sparse_checkpoint_bytes': 960 if u.method == 'sparse' else 0,
                 'first_batch_total_s': first, 'followup_s': [fsub] * n_follow,
                 'hot_cache': {'hot_cache_hits': 0 if u.method == 'prefix-0' else 10,
                               'hot_cache_misses': 10 if u.method == 'prefix-0' else 2,
                               'hot_cache_evictions': 0, 'hot_cache_peak_bytes': 0 if u.method == 'prefix-0' else 1024,
                               'prefix_resumes': 0 if u.method == 'prefix-0' else 4}}
        chk = None
        if block == 0:
            off_bad = self.official_fail and w.task == driver.Q5C and u.method == 'prefix-tight'
            chk = {'against': 'official', 'passed': not off_bad, 'identical': not off_bad,
                   'violations': ['rel_l2 above gate'] if off_bad else []}
        rss = 4096 if w.medium == 'CVWT' else 2048
        return executor._record(w, u, block, {'status': 'PASS', 'wall_s': wall, 'peak_rss_bytes': rss}, extra, chk)

    def test_q5c_ample_guard_dual_block0_check_independent_ratios_and_anchor(self):
        import csv
        import json

        class FakeBP:
            def __init__(self, test_case):
                self.tc = test_case
            def read_batch_session(self, path):
                if self.tc.peer_mismatch and path.parent.name.startswith('prefix-ample'):
                    return {'v': 999}
                return {'v': 1}
            def arrays_equal(self, a, b):
                return [] if a == b else ['batch 15 transfer_real differs']

        self.ctx.batch_parity = FakeBP(self)
        # 1) Missing Q4 blocks Q5c with exit 2
        self.assertEqual(driver.cmd_run(self.settings, [driver.Q5C], False, False, None), 2)

        # 2) Q4 selects 1024 MiB (outside {0, 256, 2048}) -> Q5c runs all 5 SWIFT methods + before/after anchors
        self.assertEqual(driver.cmd_run(self.settings, [driver.Q4, driver.Q5C], False, False, None), 0)
        self.assertEqual(len(self.commands), 2 * 5 * 2)      # 2 media x 5 methods x 2 blocks
        self.assertEqual(driver.cmd_export(self.settings, [driver.Q5C]), 0)
        data_path = config.base_dir(self.settings) / 'results/data/q5c-lossy-comparison.json'
        csv_path = config.base_dir(self.settings) / 'results/tables/q5c-lossy-comparison.csv'
        q5c = json.loads(data_path.read_text())
        self.assertFalse(q5c['parameter_check']['prefix_q4_same_as_tight'])
        self.assertFalse(q5c['parameter_check']['prefix_q4_same_as_ample'])
        self.assertTrue(all(q5c['parameter_check']['matches'].values()))
        self.assertEqual(q5c['check_failures'], [])
        # Cross-workload CVWT / CVW is independent (paired: False), while within-workload ratios are paired: True
        lvl = q5c['lossy_vs_lossless']['shallow-waveguide-sail-C-hat']
        self.assertFalse(lvl['paired'])
        self.assertFalse(lvl['methods']['prefix-0:w4']['paired'])
        self.assertFalse(lvl['methods']['prefix-0:w4']['session']['paired'])
        self.assertAlmostEqual(lvl['methods']['prefix-0:w4']['session']['median'], 3.0)
        self.assertAlmostEqual(lvl['methods']['prefix-0:w4']['peak_rss_ratio'], 2.0)
        self.assertIn('official:w4', lvl['methods'])
        ly_unit = q5c['workloads']['shallow-waveguide-lossy-sail-C-hat']['units']['shallow-waveguide-lossy-sail-C-hat:prefix-tight:w4']
        self.assertTrue(ly_unit['paired_prefix_over_sparse']['session']['paired'])
        self.assertTrue(ly_unit['paired_over_prefix0']['session']['paired'])
        self.assertTrue(ly_unit['check']['passed'])
        self.assertTrue(ly_unit['peer_check']['passed'] and ly_unit['peer_check']['identical'])
        with csv_path.open() as f:
            csv_rows = list(csv.DictReader(f))
        ly_csv = next(r for r in csv_rows if r['medium'] == 'CVWT' and r['method'] == 'prefix-0')
        self.assertAlmostEqual(float(ly_csv['lossy_over_lossless_session_median']), 3.0)
        self.assertEqual((ly_csv['check_pass'], ly_csv['peer_check_pass'], ly_csv['peer_check_identical']), ('True', 'True', 'True'))
        # Anchor export includes q5c-lossy-comparison before & after
        anchor = json.loads((config.base_dir(self.settings) / 'results/data/a0-anchor.json').read_text())
        self.assertEqual({(r['task'], r['phase']) for r in anchor['rows']},
                         {(driver.Q5C, 'before'), (driver.Q5C, 'after')})

        # 3) Q4 selects 256 MiB (== tight): deduplicates prefix-q4, STILL preserves prefix-ample (2048 MiB)!
        self.commands.clear()
        self.budget_cont = 256 << 20
        self.assertEqual(driver.cmd_run(self.settings, [driver.Q4], False, False, None), 0)
        self.assertEqual(driver.cmd_run(self.settings, [driver.Q5C], True, False, None), 0)
        self.assertEqual(driver.cmd_export(self.settings, [driver.Q5C]), 0)
        self.assertEqual({m for _, m, _ in self.commands}, {'prefix-0', 'prefix-tight', 'prefix-ample', 'sparse'})
        q5c_t = json.loads(data_path.read_text())
        self.assertTrue(q5c_t['parameter_check']['prefix_q4_same_as_tight'])
        self.assertFalse(q5c_t['parameter_check']['prefix_q4_same_as_ample'])
        self.assertTrue(all(q5c_t['parameter_check']['matches'].values()))

        # 4) Q4 selects 2048 MiB (== ample): deduplicates prefix-q4 against ample
        self.commands.clear()
        self.budget_cont = 2048 << 20
        self.assertEqual(driver.cmd_run(self.settings, [driver.Q4], False, False, None), 0)
        self.assertEqual(driver.cmd_run(self.settings, [driver.Q5C], True, False, None), 0)
        self.assertEqual(driver.cmd_export(self.settings, [driver.Q5C]), 0)
        q5c_a = json.loads(data_path.read_text())
        self.assertTrue(q5c_a['parameter_check']['prefix_q4_same_as_ample'])
        self.assertTrue(all(q5c_a['parameter_check']['matches'].values()))

        # 5) Dual check isolation: peer_check fails on batch 15 while official [0, 1] parity passes -> NOT masked!
        self.peer_mismatch = True
        self.assertEqual(driver.cmd_run(self.settings, [driver.Q5C], False, False, None), 1)
        recs = executor.read_records(self.ctx, driver.Q5C)
        plan = workloads.expand(self.settings, driver.Q5C, {}, q5_parameters={'prefix_cache_bytes': 2048 << 20, 'sparse_stride': 64})
        # Block-0 group must NOT be considered finished when peer_check fails
        done = executor.finished_blocks(recs, plan)
        self.assertFalse(any(b == 0 for _, b in done))
        driver.cmd_export(self.settings, [driver.Q5C])
        q5c_bad = json.loads(data_path.read_text())
        self.assertTrue(any((f.get('peer_check') or {}).get('violations') for f in q5c_bad['check_failures']))
        # Official parity on prefix-ample stayed passed (check and peer_check never overwrite each other)
        amp_b0 = next(r for r in recs if r['method'] == 'prefix-ample' and r['block'] == 0)
        self.assertTrue(amp_b0['check']['passed'])
        self.assertFalse(amp_b0['peer_check']['passed'])


if __name__ == '__main__':
    unittest.main()
