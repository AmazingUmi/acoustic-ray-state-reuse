"""Q6 control and analysis experiments.

Each subtask module offers ``validate(settings, spec)``, ``plan(settings, spec) -> dict``,
``run(ctx, spec, *, resume, log) -> failures`` and ``export_results(ctx, spec, *, log) -> status`` (0 complete,
4 exported with gaps or failed checks, 1 nothing to export). ``execute`` runs one subtask and exports it.
"""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timezone

from . import arrivals, common, cost, fan, fields, oneshot, peer, reanalysis, seabed

MODULES = {
    'q6a-field-rays': fields,
    'q6b-cost-decomposition': cost,
    'q6c-frequency-seabed': seabed,
    'q6d-oneshot-bound': oneshot,
    'q6e-session-peer': peer,
    'q6f-adapted-fan': fan,
    'q6g-arrival-synthesis': arrivals,
    'q6x-reanalysis': reanalysis,
}
assert tuple(MODULES) == common.IDS
NEEDS_SOLVERS = tuple(i for i in common.IDS if i != 'q6x-reanalysis')


def configured(settings: dict) -> list[str]:
    return [i for i in common.IDS if i in settings.get('q6', {})]


def validate_all(settings: dict) -> None:
    """Validate the scene table and every configured subtask (also run by the unit tests)."""
    q = common.q6_settings(settings)
    for ident in configured(settings):
        MODULES[ident].validate(q, common.task_spec(settings, ident))


def describe(settings: dict, ident: str) -> dict:
    ident = common.resolve_id(ident)
    return MODULES[ident].plan(common.q6_settings(settings), common.task_spec(settings, ident))


def execute(ctx, ident: str, *, resume: bool = False, export_only: bool = False, log=print) -> int:
    """Run (unless ``export_only``) and export one subtask; returns 0, 1 (run failures) or the export status."""
    ident = common.resolve_id(ident)
    module = MODULES[ident]
    spec = common.task_spec(ctx.settings, ident)
    qctx = common.subcontext(replace(ctx, settings=common.q6_settings(ctx.settings)), ident)
    module.validate(qctx.settings, spec)
    failed = 0
    if not export_only:
        conditions = common.resume_conditions(ctx, spec)
        if resume:
            mismatch = common.check_resume_conditions(qctx.records, ident, conditions)
            if mismatch:
                log(f'[{ident}] cannot resume: {mismatch}; rerun without resume')
                return 2
        started = datetime.now(timezone.utc).isoformat()
        qctx.records.mkdir(parents=True, exist_ok=True)
        common.write_json(qctx.records / f'{ident}.machine.json',
                          {'observed_utc': started, 'machine': ctx.machine, 'spec': spec,
                           'scenes': common.scene_specs(ctx.settings), 'study': ctx.settings['study'],
                           'seed': ctx.settings['run']['seed'], 'limits': ctx.limits(),
                           'resume_conditions': conditions})
        failed = module.run(qctx, spec, resume=resume, log=log)
        log(f'[{ident}] run finished with {failed} failures')
    status = module.export_results(qctx, spec, log=log)
    machine = qctx.records / f'{ident}.machine.json'
    if machine.is_file():
        common.write_json(common.results_root(ctx.settings) / 'data' / f'{ident}.machine.json',
                          json.loads(machine.read_text()))
    log(f'[{ident}] exported to {common.results_root(ctx.settings)} (status {status})')
    return 1 if failed else status
