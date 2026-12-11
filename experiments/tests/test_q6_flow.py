"""Q6 run-and-export flow with fake processes and readers: no solver runs, only the orchestration is exercised."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from support import CONFIG
from swift_evidence import baseline, compare, config, executor, procs, q6
from swift_evidence.q6 import common, cost

PASS = {'status': 'PASS', 'error': None, 'wall_s': 0.25, 'user_s': 0.2, 'system_s': 0.0, 'peak_rss_bytes': 1 << 20,
        'exit_code': 0}
NRZ, NRR = 2, 3


class FakeParity:
    """The upstream readers, returning fixed small arrays."""

    def __init__(self, frequencies):
        self.frequencies = list(frequencies)

    def _hdf5_arrays(self, path):
        return {'field/value_real': [0.0]}

    def arrays_equal(self, a, b):
        return []

    def read_shd_frequencies(self, path):
        import numpy as np
        p = np.full((len(self.frequencies), 1, NRZ, NRR), 0.01 + 0.0j, np.complex64)
        return (np.array(self.frequencies, float), np.array([1000.0], np.float32), np.array([10.0, 20.0], np.float32),
                np.array([100.0, 200.0, 300.0]), p)

    def read_shd(self, path):
        f, sz, rz, rr, p = self.read_shd_frequencies(path)
        return f[0], sz, rz, rr, p[0]

    def parse_ray(self, path):
        return [], [(-5.0, 1, 2, [(0.0, 1000.0), (10.0, 1001.0)]), (5.0, 0, 1, [(0.0, 1000.0)])]

    def parse_arr(self, path):
        header = {'freq': 1000.0, 'sd': [1000.0], 'rd': [10.0, 20.0], 'rr': [100.0, 200.0, 300.0]}
        return header, [[[1.0, 0.0, 0.01 * (c + 1), 0.0, 0, 0, 0, 0]] for c in range(NRZ * NRR)]


def fake_measure(argv, *, cwd, log, cpus, **kwargs):
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text('fake\n')
    if argv[0].endswith('bellhop.exe') and (cwd / f'{argv[1]}.env').is_file():
        (cwd / f'{argv[1]}.ray').write_text('fake\n')                   # the product of a ray-mode env
    return dict(PASS)


def fake_pool(jobs, *, workers, cpus, **kwargs):
    return {'status': 'PASS', 'wall_s': 0.5, 'jobs': len(jobs), 'workers': workers, 'peak_rss_bytes': 1,
            'rss_upper_bound_bytes': 1, 'user_s': 0.0, 'system_s': 0.0, 'error': None, 'runs': []}


def fake_unit(ctx, w, u, block):
    executor.write_swift_inputs(w, executor.swift_dir(ctx, w, u))
    follow = w.batch_count - 1
    scale = {'prefix-0': 2.0, 'sparse': 1.5}.get(u.method, 1.0)
    extra = {'setup_s': 0.1, 'sparse_precompute_s': 0.0, 'sparse_checkpoint_count': 0, 'sparse_checkpoint_bytes': 0,
             'first_batch_total_s': 1.0 * scale, 'followup_s': [0.1 * scale] * follow,
             'hot_cache': {'hot_cache_hits': 1, 'hot_cache_misses': 1, 'hot_cache_evictions': 0,
                           'hot_cache_peak_bytes': 64, 'prefix_resumes': 1}}
    check = None
    if block == 0 and not executor.needs_peer_session_check(w):
        check = {'against': 'official', 'passed': True, 'violations': []}
    return executor._record(w, u, block, {**PASS, 'wall_s': 1.0 * scale + 0.1 * scale * follow}, extra, check)


def fake_ref(ctx, w, u):
    return executor._record(w, u, 0, {'status': 'PASS', 'wall_s': 1.0})


def fake_peer(ctx, w, items, *, field='check'):
    for _, rec in items:
        rec[field] = {'against': 'sparse-session', 'passed': True, 'identical': True, 'violations': []}


def fake_compare_grid_tl(parity, official_files, swift_shd, frequencies):
    return {'ok': True, 'rel_l2_max': 1e-9, 'max_abs': 0.0, 'scaled_max': 0.0, 'cells': 6, 'equal_fraction': 1.0,
            'zero_mismatch': 0, 'nonzero': len(frequencies), 'axes_equal': True,
            'frequencies': [{'frequency_hz': float(f), 'rel_l2': 1e-9 * (i + 1)} for i, f in enumerate(frequencies)]}


class Q6FlowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.settings = config.load(CONFIG, 'verification')
        self.settings['root'] = Path(self.tmp.name)
        freqs = config.study_frequencies(self.settings, 8)
        self.ctx = executor.Context(self.settings, Path('/bin/grid'), Path('/bin/batch'), Path('/bin/bellhop.exe'),
                                    Path(), list(range(16)), Path(self.tmp.name) / 'work', Path(self.tmp.name) / 'rec',
                                    parity=FakeParity(freqs), bellhop_meta={'compiler': 'gfortran'},
                                    gates=compare.GATES)
        refs = {'ok': 1, 'failed': 0, 'stale': 0, 'missing': 0}
        for target, name, value in ((procs, 'measure', fake_measure), (procs, 'measure_pool', fake_pool),
                                    (executor, 'run_unit', fake_unit), (executor, 'run_ref', fake_ref),
                                    (executor, 'verify_peer_sessions', fake_peer)):
            self.enterContext(patch.object(target, name, side_effect=value))
        self.enterContext(patch.object(common, 'official_refs', return_value=refs))
        self.enterContext(patch.object(baseline, 'product_error', return_value=None))
        self.enterContext(patch.object(baseline, 'ref_files', side_effect=lambda base, w, k=None: [Path('x')] * len(w.frequencies)))
        self.enterContext(patch.object(compare, 'compare_grid_tl', side_effect=fake_compare_grid_tl))
        self.enterContext(patch.object(compare, 'compare_grid_arr', return_value={'ok': True, 'rel_l2_max': 0.0}))
        self.enterContext(patch.object(baseline, 'ref_status',
                                       return_value={'ok': True, 'wall_s': 0.0, 'problem': None}))
        self.enterContext(patch.object(compare, 'gate', return_value=[]))

    def data(self, ident):
        return json.loads((common.results_root(self.settings) / 'data' / f'{ident}.json').read_text())

    def csv_rows(self, ident):
        with (common.results_root(self.settings) / 'tables' / f'{ident}.csv').open(newline='') as f:
            return list(csv.DictReader(f))

    def run_one(self, short, **kwargs):
        status = q6.execute(self.ctx, short, log=lambda m: None, **kwargs)
        ident = common.resolve_id(short)
        if status in (0, 4):
            self.assertTrue((common.results_root(self.settings) / 'data' / f'{ident}.machine.json').is_file())
            return status, self.data(ident)
        return status, None

    def test_q6a_fields_rays_and_rel_l2_csv(self):
        status, data = self.run_one('q6a')
        self.assertEqual(status, 0, data)
        kinds = sorted(r['kind'] for r in data['rows'])
        self.assertEqual(kinds, ['field', 'field', 'rays', 'rays'])
        out = common.fields_dir(self.settings, 'q6a-field-rays')
        self.assertTrue((out / 'deep-munk-100Hz.npz').is_file() and (out / 'deep-munk-1000Hz.npz').is_file()
                        and (out / 'shallow-waveguide-rays.npz').is_file())
        field_rows = [r for r in self.csv_rows('q6a-field-rays') if r['kind'] == 'field']
        self.assertEqual(len(field_rows), 4)
        for r in field_rows:
            expected = 1e-9 if r['frequency_hz'] == '100' else 2e-9
            self.assertAlmostEqual(float(r['rel_l2']), expected)
            self.assertAlmostEqual(float(r['rel_l2_max']), 1e-9)
        # Re-export repopulates results/q6/fields/q6a/ from records/fields/.
        for f in out.glob('*.npz'):
            f.unlink()
        status2, _ = self.run_one('q6a', export_only=True)
        self.assertEqual(status2, 0)
        self.assertTrue((out / 'deep-munk-100Hz.npz').is_file())

    def test_q6b_chain(self):
        status, data = self.run_one('q6b')
        self.assertEqual(status, 0, data)
        for entry in data['workloads'].values():
            self.assertEqual(set(entry['arms']), set(cost.ARMS))
            self.assertEqual(len(entry['ratios']), 4)
            self.assertLess(entry['chain_identity_relative_error'], 1e-12)

    def test_q6c_seabed_metadata_and_rf_labels(self):
        status, data = self.run_one('q6c')
        self.assertEqual(status, 0, data)
        self.assertEqual(data['missing_official_units'], [])
        self.assertEqual(set(data['media'].values()), {'CVW', 'CVM'})
        self.assertIn('same invocation', data['official_source'])
        self.assertNotIn('lossy_vs_lossless', data)
        self.assertTrue(data['rf_vs_const_r'])
        self.assertEqual(data['parameter_check']['configured']['sparse_stride'], 16)
        csv_cols = set(self.csv_rows('q6c-frequency-seabed')[0])
        self.assertFalse(any(c.startswith('lossy_over_lossless_') for c in csv_cols))
        self.assertTrue(any(c.startswith('rf_over_const_r_') for c in csv_cols))

    def test_q6d_q6e_q6f(self):
        for short in ('q6d', 'q6e', 'q6f'):
            status, data = self.run_one(short)
            self.assertEqual(status, 0, (short, data))
        self.assertEqual(self.data('q6e-session-peer')['totals']['identical_units'], 96)
        self.assertIn('prefix/official-oneshot', next(iter(self.data('q6d-oneshot-bound')['workloads'].values()))['ratios'])

    def test_q6g_synthesis_breakdown_and_resume(self):
        status, data = self.run_one('q6g')
        self.assertEqual(status, 0, data)
        for entry in data['workloads'].values():
            self.assertTrue(entry['accuracy']['passed'])
            self.assertIn('rel_l2_max', entry['accuracy']['synthesis'])
            self.assertIn('arrivals_components_s', entry)
            self.assertIn('arrivals_solver_plus_synthesis_over_coherent', entry)
        csv_row = self.csv_rows('q6g-arrival-synthesis')[0]
        for col in ('arrivals_process_s', 'arrivals_parse_s', 'arrivals_synthesis_s', 'rel_l2_at_reference'):
            self.assertIn(col, csv_row)
            self.assertNotEqual(csv_row[col], '')
        # Resuming with identical conditions succeeds.
        status_r, _ = self.run_one('q6g', resume=True)
        self.assertEqual(status_r, 0)

    def test_resume_rejects_changed_spec_and_empty_export_returns_1(self):
        for short in ('q6a', 'q6b', 'q6c', 'q6d', 'q6e', 'q6f', 'q6g'):
            status, _ = self.run_one(short, export_only=True)
            self.assertEqual(status, 1, short)
        status, _ = self.run_one('q6b')
        self.assertEqual(status, 0)
        self.ctx.settings['q6']['q6b-cost-decomposition']['verification']['repeats'] = 3
        status_bad, _ = self.run_one('q6b', resume=True)
        self.assertEqual(status_bad, 2)

    def test_q6x_reports_missing_exports(self):
        status, data = self.run_one('q6x')
        self.assertEqual(status, 4)
        self.assertEqual(len(data['missing_sources']), 3)


if __name__ == '__main__':
    unittest.main()
