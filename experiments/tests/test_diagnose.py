import math
import tempfile
import unittest
from pathlib import Path

from support import CONFIG, SWIFT_RAY
from swift_evidence import compare, config, diagnose, executor, export, procs


class TimeRecordTests(unittest.TestCase):
    def test_counters_are_read_when_present_and_optional_otherwise(self):
        full = procs.parse_time_record('1.50\t0.25\t2048\t0\t1200\t3\t40\t7\n')
        self.assertEqual(full, {'user_s': 1.5, 'system_s': 0.25, 'peak_rss_bytes': 2048 * 1024, 'minor_faults': 1200,
                                'major_faults': 3, 'involuntary_switches': 40, 'voluntary_switches': 7})
        old = procs.parse_time_record('Command exited with non-zero status 1\n1.0\t0.0\t10\t1\n')
        self.assertEqual(old, {'user_s': 1.0, 'system_s': 0.0, 'peak_rss_bytes': 10240})
        self.assertEqual(procs.parse_time_record(''), {})
        self.assertEqual(procs.parse_time_record('1\t2\t3\n'), {})
        self.assertEqual(procs.TIME_FORMAT.count('\t') + 1, 4 + len(procs.TIME_COUNTERS))


class PerfCsvTests(unittest.TestCase):
    def test_events_values_and_uncounted(self):
        text = ('# started on Mon Nov 23\n\n'
                '12.5,msec,task-clock:u,12500000,100.00,0.9,CPUs utilized\n'
                '57,,page-faults:u,12500000,100.00,4.5,K/sec\n'
                '<not counted>,,LLC-load-misses:u,0,0.00,,\n'
                '283,,dTLB-load-misses:u,12000000,96.00,,\n')
        out = diagnose.parse_perf_csv(text)
        self.assertEqual(out['task-clock'], {'value': 12.5, 'unit': 'msec', 'running_pct': 100.0})
        self.assertEqual(out['page-faults']['value'], 57.0)
        self.assertIsNone(out['LLC-load-misses']['value'])
        self.assertEqual(out['dTLB-load-misses']['running_pct'], 96.0)


class NegativeDelayTests(unittest.TestCase):
    def cell(self, official, swift, neg, swift_neg=0):
        return {'official': official, 'swift': swift, 'official_negative': neg, 'swift_negative': swift_neg}

    def test_hypothesis_holds_only_when_every_mismatch_is_explained(self):
        cells = [self.cell(3, 3, 0), self.cell(5, 3, 2), self.cell(2, 1, 1)]
        out = diagnose.negative_delay_cells(cells)
        self.assertTrue(out['hypothesis_holds'])
        self.assertEqual((out['mismatch_cells'], out['explained_cells'], out['official_negative_arrivals']), (2, 2, 3))
        self.assertFalse(diagnose.negative_delay_cells(cells + [self.cell(4, 2, 1)])['hypothesis_holds'])
        hidden = diagnose.negative_delay_cells(cells + [self.cell(2, 2, 1)])
        self.assertFalse(hidden['hypothesis_holds'])
        self.assertEqual(hidden['equal_count_cells_with_official_negative'], 1)
        self.assertFalse(diagnose.negative_delay_cells([self.cell(1, 1, 0)])['hypothesis_holds'])

    def test_negative_rows_are_removed(self):
        sources = [[[[1, 0, -1e-3, 0, 5, 5, 0, 0], [1, 0, 2.0, 0, 6, 6, 0, 1]], []]]
        self.assertEqual(diagnose.without_negative_delays(sources), [[[[1, 0, 2.0, 0, 6, 6, 0, 1]], []]])


class PairingTests(unittest.TestCase):
    def test_pairs_by_bounces_angle_and_delay(self):
        ref = [[1, 0, 10.0, 0, 5.0, 5, 0, 1], [1, 0, 12.0, 0, 7.0, 7, 1, 1], [1, 0, -0.1, 0, 30.0, 30, 0, 0]]
        other = [[1, 0, 12.0000001, 0, 7.0, 7, 1, 1], [1, 0, 10.0, 0, 5.0, 5, 0, 1], [1, 0, 10.0, 0, 5.0, 5, 0, 2]]
        pairs, missing, extra = diagnose.pair_arrivals(ref, other)
        self.assertEqual(sorted(pairs), [(0, 1), (1, 0)])
        self.assertEqual((missing, extra), ([2], [2]))


class ArrRoundTripTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parity = compare.upstream(SWIFT_RAY)

    def test_written_arr_parses_to_the_same_values(self):
        header = {'freq': 229.0, 'sd': [30.0, 70.0], 'rd': [10.0, 90.123456789], 'rr': [500.0, 2000.0]}
        row = [0.001234567, -12.5, 1.3333333, -0.0001, 3.25, -4.5, 1.0, 2.0]
        cells = [[[row], [], [row, [*row[:2], -0.25, *row[3:]]], []], [[], [], [], [row]]]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'case.arr'
            diagnose.write_arr(path, header, cells)
            back_header, back = compare.parse_arr_multi(self.parity, path)
        self.assertEqual({k: back_header[k] for k in header}, header)
        self.assertEqual(back, cells)
        self.assertTrue(all(math.isfinite(v) for c in back for rows in c for r in rows for v in r))


class PhaseTests(unittest.TestCase):
    PRT = ('frequency count = 128\nTrace passes = 1\neffective reuse worker count = 8\n'
           'Range worker launch seconds = 0.0112\nRange projection batch frequency capacity = 10\n'
           'Range projection batch count = 13\nRange projection batch frequency counts = 10 10 8\n'
           'Trace seconds = 0.31\nProject seconds = 5.86\nInfluence seconds = 9.33\nScale seconds = 0.007\n'
           'Solver wall seconds = 15.76\nwriter seconds = 0.019\nTotal solver and product seconds = 15.82\n'
           'Trace seconds = 99\nProject seconds = nan\n')

    def test_prt_phases_take_the_first_finite_value_of_known_names(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'out.prt'
            self.assertEqual(executor.read_prt_phases(path), {})
            path.write_text(self.PRT)
            phases = executor.read_prt_phases(path)
        self.assertEqual(phases['trace_s'], 0.31)
        self.assertEqual(phases['project_s'], 5.86)
        self.assertEqual(phases['range_batch_count'], 13.0)
        self.assertEqual(phases['solver_and_product_s'], 15.82)
        self.assertNotIn('frequency count', phases)
        self.assertEqual(set(phases) - set(executor.PRT_PHASES.values()), set())

    def test_q2_export_reports_phase_medians_and_time_outside_the_solver(self):
        def rec(block, wall, project):
            return {'task': 't', 'uid': 'w:reuse-range:w8', 'wid': 'w', 'label': 'w', 'method': 'reuse-range',
                    'workers': 8, 'group': 'parallel', 'params': {}, 'block': block, 'warmup': block == 0,
                    'kind': 'unit', 'status': 'PASS', 'wall_s': wall, 'peak_rss_bytes': 1,
                    'extra': {'phases': {'project_s': project, 'solver_and_product_s': wall - 0.5}}}
        payload, rows = export.grid_performance([rec(0, 9.0, 1.0), rec(1, 10.0, 2.0), rec(2, 12.0, 3.0), rec(3, 11.0, 4.0)])
        phases = payload['workloads']['w']['units']['w:reuse-range:w8']['phases']
        self.assertEqual(phases['project_s']['median'], 3.0)
        self.assertAlmostEqual(phases['outside_solver_s']['median'], 0.5)
        self.assertEqual(rows[0]['phase_project_s'], 3.0)


if __name__ == '__main__':
    unittest.main()
