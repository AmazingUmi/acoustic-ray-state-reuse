import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from support import CONFIG
from swift_evidence import baseline, config, executor, procs, workloads
from swift_evidence.progress import Progress, eta_text, human


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


def plan(task='q2-grid-performance', only=None):
    settings = config.load(CONFIG, 'verification')
    full = workloads.expand(settings, task, {})
    # the official units are timed by the baseline layer; the progress page treats them like any other unit
    if task in baseline.TIMED_TASKS:
        full = [(w, us + baseline.timing_units(w, settings['tasks'][task])) for w, us in full]
    return settings, [p for p in full if only is None or p[0].wid == only]


def rec(status='PASS', wall=10.0, **extra):
    return {'status': status, 'wall_s': wall, **extra}


class HumanTests(unittest.TestCase):
    def test_formats(self):
        self.assertEqual(human(None), '?')
        self.assertEqual(human(42), '42 s')
        self.assertEqual(human(125), '2 min 05 s')
        self.assertEqual(human(3 * 3600 + 7 * 60), '3 h 07 min')


class EtaTextTests(unittest.TestCase):
    def test_exact_lower_bound_and_unknown(self):
        self.assertEqual(eta_text({'seconds': 90.0, 'unknown_executions': 0}), '≈ 1 min 30 s')
        self.assertEqual(eta_text({'seconds': 90.0, 'unknown_executions': 3}), '≥ 1 min 30 s')
        self.assertEqual(eta_text({'seconds': 0.0, 'unknown_executions': 3}), '?')


class EtaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.clock = Clock()
        self.settings, self.plan = plan(only='serial-deep-munk-C-hat')
        self.logs = []
        self.p = Progress(Path(self.tmp.name) / 'progress.json', 'verification', log=self.logs.append, clock=self.clock)
        self.p.add_task('q2-grid-performance', self.plan)

    def tearDown(self):
        self.tmp.cleanup()

    def units(self):
        return self.plan[0][1]

    def test_totals_count_every_planned_execution(self):
        total = sum((u.warmups + u.repeats) if u.timed else 1 for u in self.units())
        self.assertEqual(self.p.counts()['total'], total)
        self.assertEqual(self.p.counts()['done'], 0)
        e = self.p.eta()
        self.assertEqual((e['seconds'], e['unknown_executions']), (0.0, total))     # nothing known yet

    def test_prediction_falls_back_from_unit_to_kind_to_task(self):
        w, units = self.plan[0]
        nonreuse = next(u for u in units if u.method == 'nonreuse')
        official = next(u for u in units if u.method == 'official')
        reuse = next(u for u in units if u.method == 'reuse-serial')
        self.p.begin('q2-grid-performance', w, official, 0)
        self.p.finish('q2-grid-performance', w, official, 0, rec(wall=100.0))
        # same kind elsewhere is not available, so another method falls back on the task mean
        unit = next(x for x in self.p.tasks['q2-grid-performance']['units'] if x['uid'] == nonreuse.uid)
        self.assertEqual(self.p.predict('q2-grid-performance', unit), 100.0)
        self.p.begin('q2-grid-performance', w, nonreuse, 0)
        self.p.finish('q2-grid-performance', w, nonreuse, 0, rec(wall=20.0))
        self.p.begin('q2-grid-performance', w, nonreuse, 1)
        self.p.finish('q2-grid-performance', w, nonreuse, 1, rec(wall=30.0))
        self.assertEqual(self.p.predict('q2-grid-performance', unit), 25.0)          # own median
        other = next(x for x in self.p.tasks['q2-grid-performance']['units'] if x['uid'] == reuse.uid)
        self.assertEqual(self.p.predict('q2-grid-performance', other), (100 + 20 + 30) / 3)
        e = self.p.eta()
        self.assertEqual(e['unknown_executions'], 0)
        remaining = self.p.counts()['total'] - self.p.counts()['done']
        self.assertGreater(e['seconds'], 0)
        self.assertLess(e['seconds'], remaining * 100.0 + 1)

    def test_failed_unit_stops_counting_its_future_executions(self):
        w, units = self.plan[0]
        u = next(u for u in units if u.method == 'official')
        before = self.p.counts()['total']
        self.p.begin('q2-grid-performance', w, u, 0)
        self.p.finish('q2-grid-performance', w, u, 0, rec('FAIL', 5.0, error='boom'))
        c = self.p.counts()
        self.assertEqual(c['failed'], 1)
        self.assertEqual(c['total'], before - (u.warmups + u.repeats))
        self.assertEqual(c['done'], 0)
        self.assertIn('boom', self.p.render())

    def test_check_violations_are_counted_separately(self):
        w, units = self.plan[0]
        u = next(u for u in units if u.method == 'nonreuse')
        self.p.begin('q2-grid-performance', w, u, 0)
        self.p.finish('q2-grid-performance', w, u, 0, rec(check={'violations': ['rel_l2 above 1e-07']}))
        self.assertEqual(self.p.counts()['check_violations'], 1)
        self.assertIn('CHECK VIOLATIONS', self.p.summary_line())

    def test_resume_counts_finished_blocks_and_uses_old_walls(self):
        w, units = self.plan[0]
        u = next(u for u in units if u.method == 'nonreuse')
        old = [{'uid': u.uid, 'method': u.method, 'workers': u.workers, 'mode': 'C', 'status': 'PASS', 'wall_s': 7.0}]
        q = Progress(Path(self.tmp.name) / 'p2.json', 'verification', log=lambda m: None, clock=self.clock)
        q.add_task('q2-grid-performance', self.plan, {(u.uid, 0), (u.uid, 1)}, old)
        self.assertEqual(q.counts()['done'], 2)
        unit = next(x for x in q.tasks['q2-grid-performance']['units'] if x['uid'] == u.uid)
        self.assertEqual(q.predict('q2-grid-performance', unit), 7.0)

    def test_files_are_written_and_heartbeat_is_throttled(self):
        w, units = self.plan[0]
        u = next(u for u in units if u.method == 'nonreuse')
        self.p.begin('q2-grid-performance', w, u, 0)
        path = Path(self.tmp.name) / 'progress.json'
        first = json.loads(path.read_text())
        self.assertEqual(first['current']['uid'], u.uid)
        self.clock.t += 3
        self.p.beat(rss_bytes=2 ** 31, pool=(5, 16))
        self.assertEqual(json.loads(path.read_text())['updated'], first['updated'])    # < 10 s: not rewritten
        self.clock.t += 30
        self.p.beat(rss_bytes=2 ** 31, pool=(9, 16))
        data = json.loads(path.read_text())
        self.assertEqual(data['current']['pool'], [9, 16])
        text = path.with_suffix('.txt').read_text()
        self.assertIn('9/16 runs', text)
        self.assertIn('2.00 GiB', text)
        self.assertFalse(list(Path(self.tmp.name).glob('*.tmp')))

    def test_long_execution_logs_a_heartbeat_line(self):
        w, units = self.plan[0]
        u = next(u for u in units if u.method == 'nonreuse')
        self.p.begin('q2-grid-performance', w, u, 0)
        self.clock.t += 301
        self.p.beat(rss_bytes=1)
        self.assertTrue(any('running q2-grid-performance' in line for line in self.logs))

    def test_step_tasks(self):
        q = Progress(Path(self.tmp.name) / 'p3.json', 'verification', log=lambda m: None, clock=self.clock)
        q.add_steps('s0-screening', 4)
        q.note('s0-screening', 'munk C hat')
        self.clock.t += 60
        q.tick('s0-screening', 'munk C hat')
        self.assertEqual(q.counts(), {'total': 4, 'done': 1, 'failed': 0, 'check_violations': 0})
        self.assertAlmostEqual(q.eta()['seconds'], 180.0)
        self.assertIn('1/4', q.render())


class RunPlanProgressTests(unittest.TestCase):
    def test_every_execution_is_reported_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings, p = plan(only='serial-deep-munk-C-hat')
            base = Path(tmp)
            ctx = executor.Context(settings, Path(), Path(), Path(), Path(), list(range(16)), base / 'work', base / 'rec')
            prog = Progress(base / 'progress.json', 'verification', log=lambda m: None)
            prog.add_task('q2-grid-performance', p)
            ctx.progress = prog
            real = (executor.run_ref, executor.run_unit)
            executor.run_ref = lambda c, w, u: executor._record(w, u, 0, {'status': 'PASS', 'wall_s': 1.0})
            executor.run_unit = lambda c, w, u, b: executor._record(w, u, b, {'status': 'PASS', 'wall_s': 2.0})
            try:
                executor.run_plan(ctx, 'q2-grid-performance', p, resume=False, log=lambda m: None)
            finally:
                executor.run_ref, executor.run_unit = real
            c = prog.counts()
            self.assertEqual((c['done'], c['failed']), (c['total'], 0))
            self.assertEqual(prog.eta()['seconds'], 0.0)
            self.assertIn('done', prog.render())


class PoolHeartbeatTests(unittest.TestCase):
    def test_pool_reports_while_runs_are_in_flight(self):
        real = procs.measure
        procs.measure = lambda argv, **kw: (time.sleep(0.35), {'status': 'PASS', 'wall_s': 0.35, 'peak_rss_bytes': 5,
                                                              'user_s': 0.1, 'system_s': 0.0, 'error': None})[1]
        seen = []
        try:
            jobs = [{'argv': ['x'], 'cwd': Path('.'), 'log': Path('l')} for _ in range(4)]
            out = procs.measure_pool(jobs, workers=2, cpus=[0, 1], timeout_s=5, rss_limit=1 << 30,
                                     on_progress=lambda d, t: seen.append((d, t)), heartbeat_s=0.1)
        finally:
            procs.measure = real
        self.assertEqual(out['status'], 'PASS')
        self.assertEqual(seen[0], (0, 4))
        self.assertEqual(seen[-1], (4, 4))
        self.assertGreater(len(seen), 4)                       # beats between job completions
        self.assertEqual([d for d, _ in seen], sorted(d for d, _ in seen))


if __name__ == '__main__':
    unittest.main()
