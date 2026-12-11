"""Progress of a detached run: counts, a cost-aware ETA, a heartbeat for long executions.

Executions differ in cost by orders of magnitude (a 128-frequency official run at one worker against a
three-frequency probe), so a plain rate would be useless. The ETA sums a predicted wall time for every
execution that is still to come: the median of the same unit's finished executions, else of finished
executions of the same kind (task, method, workers, mode), else the mean of the task, else nothing.
Units with no prediction are counted and reported as such instead of being guessed.

``progress.json`` (machine readable) and ``progress.txt`` (human-readable summary) are replaced
atomically after every execution and, at most every ``write_every_s``, during a running execution.
"""
from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path


def human(seconds: float | None) -> str:
    if seconds is None:
        return '?'
    s = int(round(seconds))
    if s < 60:
        return f'{s} s'
    if s < 3600:
        return f'{s // 60} min {s % 60:02d} s'
    h, rem = divmod(s, 3600)
    return f'{h} h {rem // 60:02d} min'


def eta_text(e: dict) -> str:
    """'≈ x' when every remaining execution has a prediction, '≥ x' when some have none, '?' when none has."""
    if e['unknown_executions'] and not e['seconds']:
        return '?'
    return ('≥ ' if e['unknown_executions'] else '≈ ') + human(e['seconds'])


def gib(n: int | None) -> str:
    return '?' if not n else f'{n / 2**30:.2f} GiB'


class Progress:
    def __init__(self, path: Path, profile: str, *, log=print, clock=time.time, write_every_s: float = 10.0,
                 log_every_s: float = 300.0):
        self.path, self.profile, self.log, self.clock = Path(path), profile, log, clock
        self.write_every_s, self.log_every_s = write_every_s, log_every_s
        self.started = clock()
        self.tasks: dict[str, dict] = {}
        self.order: list[str] = []
        self.walls: dict[str, list[float]] = {}          # uid -> finished wall times
        self.kind_walls: dict[tuple, list[float]] = {}   # (task, method, workers, mode) -> wall times
        self.current: dict | None = None
        self.last: dict | None = None
        self._written = self._logged = 0.0

    # ------------------------------------------------------------------ setup ----

    def add_task(self, task: str, plan: list, finished: set[tuple[str, int]] | None = None,
                 walls: list[dict] | None = None) -> None:
        """``plan`` is [(workload, [units])]; ``finished`` holds (uid, block) already passed (resume);
        ``walls`` are earlier records, used only to predict costs."""
        units = []
        for w, us in plan:
            for u in us:
                blocks = (u.warmups + u.repeats) if u.timed else 1
                units.append({'uid': u.uid, 'wid': w.wid, 'method': u.method, 'workers': u.workers, 'mode': w.mode,
                              'blocks': blocks, 'done': sum(1 for b in range(blocks) if (u.uid, b) in (finished or ())),
                              'failed': 0})
        if task not in self.tasks:
            self.order.append(task)
        self.tasks[task] = {'units': units, 'failed': 0, 'violations': 0, 'workloads': len(plan)}
        for r in walls or []:
            if r.get('status') == 'PASS' and r.get('wall_s'):
                self._remember(task, r['uid'], r['method'], r['workers'], r.get('mode'), r['wall_s'])

    def add_steps(self, task: str, total: int) -> None:
        """A task made of unequal steps without a unit plan (screening): counts only."""
        self.tasks[task] = {'steps': total, 'steps_done': 0, 'failed': 0, 'violations': 0, 'units': [], 'workloads': 0}
        self.order.append(task)

    def skip_workload(self, task: str, wid: str) -> None:
        for u in self.tasks[task]['units']:
            if u['wid'] == wid:
                u['blocks'] = u['done']
        self._flush(force=True)

    def _remember(self, task, uid, method, workers, mode, wall):
        self.walls.setdefault(uid, []).append(wall)
        self.kind_walls.setdefault((task, method, workers, mode), []).append(wall)

    # --------------------------------------------------------------- updates ----

    def begin(self, task: str, w, u, block: int) -> None:
        self.current = {'task': task, 'workload': w.wid, 'label': getattr(w, 'label', w.wid), 'uid': u.uid,
                        'method': u.method, 'workers': u.workers, 'block': block,
                        'blocks': (u.warmups + u.repeats) if u.timed else 1, 'warmup': block < u.warmups,
                        'started': self.clock(), 'rss_bytes': None, 'pool': None}
        self._flush(force=True)

    def note(self, task: str, label: str) -> None:
        """Current step of a step-counted task (screening): there is no unit/block structure to show."""
        self.current = {'task': task, 'label': label, 'generic': True, 'started': self.clock(), 'rss_bytes': None, 'pool': None}
        self._flush(force=True)

    def beat(self, *, rss_bytes: int | None = None, pool: tuple[int, int] | None = None) -> None:
        """Called from the measuring loops (many times a second); output is throttled."""
        if self.current is None:
            return
        if rss_bytes is not None:
            self.current['rss_bytes'] = max(rss_bytes, self.current['rss_bytes'] or 0)
        if pool is not None:
            self.current['pool'] = list(pool)
        now = self.clock()
        if now - self._logged >= self.log_every_s:
            self._logged = now
            self.log('  ' + self._now_line(now))
        self._flush()

    def finish(self, task: str, w, u, block: int, rec: dict) -> None:
        t = self.tasks[task]
        for unit in t['units']:
            if unit['uid'] == u.uid:
                if rec['status'] == 'PASS':
                    unit['done'] += 1
                else:
                    unit['failed'] += 1
                    unit['blocks'] = unit['done']        # abandoned after a failure: those executions will not happen
                break
        if rec['status'] != 'PASS':
            t['failed'] += 1
        elif (rec.get('check') or {}).get('violations') or rec.get('pair', {}).get('identical') is False:
            t['violations'] += 1                           # ran, but disagrees with the reference
        if rec.get('wall_s') and rec['status'] == 'PASS':
            self._remember(task, u.uid, u.method, u.workers, w.mode, rec['wall_s'])
        self.last = {'task': task, 'uid': u.uid, 'block': block, 'status': rec['status'], 'wall_s': rec.get('wall_s'),
                     'error': rec.get('error')}
        self.current = None
        self._logged = self.clock()
        self._flush(force=True)
        self.log('  ' + self.summary_line())

    def tick(self, task: str, label: str, ok: bool = True, *, keep_current: bool = False) -> None:
        t = self.tasks[task]
        t['steps_done'] += 1
        t['failed'] += (not ok)
        if not keep_current:
            self.current = None
        self.last = {'task': task, 'uid': label, 'status': 'PASS' if ok else 'FAIL'}
        self._flush(force=True)
        self.log(f'  [{task}] {t["steps_done"]}/{t["steps"]} {label}')

    # ----------------------------------------------------------------- numbers ----

    def counts(self, task: str | None = None) -> dict:
        names = [task] if task else self.order
        total = done = failed = 0
        for n in names:
            t = self.tasks[n]
            if 'steps' in t:
                total += t['steps']; done += t['steps_done']
            else:
                total += sum(u['blocks'] for u in t['units']); done += sum(u['done'] for u in t['units'])
            failed += t['failed']
        violations = sum(self.tasks[n]['violations'] for n in names)
        return {'total': total, 'done': done, 'failed': failed, 'check_violations': violations}

    def predict(self, task: str, unit: dict) -> float | None:
        own = self.walls.get(unit['uid'])
        if own:
            return statistics.median(own)
        kind = self.kind_walls.get((task, unit['method'], unit['workers'], unit['mode']))
        if kind:
            return statistics.median(kind)
        task_all = [x for k, v in self.kind_walls.items() if k[0] == task for x in v]
        return statistics.fmean(task_all) if task_all else None

    def eta(self, task: str | None = None) -> dict:
        """Predicted remaining seconds, and how many remaining executions have no prediction."""
        seconds, unknown = 0.0, 0
        for n in ([task] if task else self.order):
            t = self.tasks[n]
            if 'steps' in t:
                left = t['steps'] - t['steps_done']
                per = self.elapsed() / t['steps_done'] if t['steps_done'] else None
                if per is None:
                    unknown += left
                else:
                    seconds += per * left
                continue
            for u in t['units']:
                left = u['blocks'] - u['done']
                if left <= 0:
                    continue
                guess = self.predict(n, u)
                if guess is None:
                    unknown += left
                else:
                    seconds += guess * left
        return {'seconds': seconds, 'unknown_executions': unknown}

    def elapsed(self) -> float:
        return self.clock() - self.started

    # -------------------------------------------------------------- rendering ----

    def _now_line(self, now: float) -> str:
        c = self.current
        if c is None:
            return 'idle'
        run = now - c['started']
        if c.get('generic'):
            return f"running {c['task']} › {c['label']} for {human(run)}"
        pool = f", {c['pool'][0]}/{c['pool'][1]} runs" if c.get('pool') else ''
        return (f"running {c['task']} › {c['label']} › {c['uid'].split(':', 1)[-1]} block {c['block'] + 1}/{c['blocks']}"
                f"{' (warm-up)' if c['warmup'] else ''} for {human(run)}, RSS {gib(c['rss_bytes'])}{pool}")

    def summary_line(self) -> str:
        c, e = self.counts(), self.eta()
        pct = 100.0 * c['done'] / c['total'] if c['total'] else 100.0
        tail = f" ({e['unknown_executions']} executions without a cost estimate yet)" if e['unknown_executions'] else ''
        bad = f", {c['check_violations']} CHECK VIOLATIONS" if c['check_violations'] else ''
        return (f"{c['done']}/{c['total']} executions ({pct:.0f}%), {c['failed']} failed{bad}, elapsed {human(self.elapsed())}, "
                f"ETA {eta_text(e)}{tail}")

    def render(self) -> str:
        now = self.clock()
        lines = [f"profile: {self.profile}   started {time.strftime('%Y-%m-%d %H:%M', time.localtime(self.started))}"
                 f"   updated {time.strftime('%H:%M:%S', time.localtime(now))}",
                 'overall: ' + self.summary_line()]
        e = self.eta()
        if e['seconds'] and not e['unknown_executions']:
            lines.append('expected end: ' + time.strftime('%Y-%m-%d %H:%M', time.localtime(now + e['seconds'])))
        for n in self.order:
            c, te = self.counts(n), self.eta(n)
            mark = '  done' if c['done'] >= c['total'] else ''
            lines.append(f"  {n:24s} {c['done']:5d}/{c['total']:<5d} failed {c['failed']:<3d} check-violations {c['check_violations']:<3d} "
                         f"ETA {eta_text(te) if c['done'] < c['total'] else '-'}{mark}")
        lines.append('now: ' + self._now_line(now))
        if self.last:
            l = self.last
            wall = f" in {human(l['wall_s'])}" if l.get('wall_s') else ''
            err = f" ({l['error']})" if l.get('error') else ''
            lines.append(f"last: {l['uid']} block {l.get('block', '-')} {l['status']}{wall}{err}")
        return '\n'.join(lines) + '\n'

    def _flush(self, force: bool = False) -> None:
        now = self.clock()
        if not force and now - self._written < self.write_every_s:
            return
        self._written = now
        data = {'profile': self.profile, 'started': self.started, 'updated': now, 'elapsed_s': self.elapsed(),
                'overall': {**self.counts(), **self.eta()},
                'tasks': {n: {**self.counts(n), **self.eta(n)} for n in self.order},
                'current': self.current, 'last': self.last}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for target, body in ((self.path, json.dumps(data, indent=1) + '\n'),
                             (self.path.with_suffix('.txt'), self.render())):
            tmp = target.with_name(target.name + '.tmp')
            tmp.write_text(body)
            os.replace(tmp, target)
