#!/usr/bin/env python3
"""Numerical-consistency suite for ``swift_ray_batch`` (independent of ``swift_ray_grid``).

Three questions, answered by three sub-commands:

``parity``       Is Batch the field the official BELLHOP computes?
                 Batch traces a fan from every array element and gathers the response at the
                 waypoints; that is the field of a source placed at the element depth. The same
                 environment is therefore run through the official ``bellhop.exe`` once per
                 (element, frequency) with the source at the element depth and a rectilinear
                 receiver lattice that contains every waypoint, and the waypoint values are read
                 back from its SHD / ARR and compared with the Batch HDF5 product.
                 * C        complex field, relative L2 and worst pointwise error;
                 * I        amplitude sqrt(I) against the official (square-rooted) SHD value;
                 * S        Batch weights each ray with the Lloyd factor of the *target* as the source
                            and the ray's receive angle; the official program weights with the
                            source depth and launch angle. The two agree ray by ray when the medium
                            is range independent and the target depth equals the element depth
                            (Snell's invariant gives |receive angle| = |launch angle| at equal depth),
                            so S is compared only for those (target, element) pairs;
                 * A        hat / hat-rc / Gaussian: arrivals against the official ARR (counts,
                            bounces, delay, complex coefficient, angles). Cerveny beams: the
                            official program has no ARR for them, so the Batch arrivals are
                            summed back to a field and compared with the official C field.
                 Every case runs with ``--accumulation binary32`` (Batch rounds where the official
                 program does: C and I then equal the official value for value); the sound-channel and
                 S cases also run with the default binary64 accumulator, whose distance to the official
                 result is the official's own binary32 accumulation noise. See GATES.
``consistency``  Do the execution choices leave the answer alone? Prefix/sparse projection,
                 filtered/full-scan candidates, worker counts and the prefix-cache budget must
                 give bit-identical arrays. With ``--baseline REV`` the arrays must also be
                 bit-identical to a binary built from that commit (git worktree, removed after).
``list``         Print the case names.

The reference tree is never modified: build ``bellhop.exe`` from a separate
Acoustics Toolbox source copy with ``gfortran -O2 -ffp-contract=off``. Gate
values are measured, see GATES below.

    python3 tests/batch/tools/batch_parity.py parity --out build/parity/batch/parity
    python3 tests/batch/tools/batch_parity.py consistency --out build/parity/batch/consistency
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from dataclasses import dataclass
from math import gcd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "grid" / "tools"))  # official-BELLHOP harness
from bellhop_parity import Env, arrays_equal, bitwise_equal, parse_arr, read_shd, rel_l2, run_bellhop  # noqa: E402
from bellhop_parity_cases import BEAMS, environments  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BELLHOP = ROOT / "build/parity/at/Bellhop/bellhop.exe"
DEFAULT_BATCH = ROOT / "build/bin/swift_ray_batch"
TIMEOUT = int(os.environ.get("PARITY_TIMEOUT", "600"))

BEAM_ORDER = ("hat", "hat-rc", "gaussian", "cc-m", "cc-f", "cc-w", "rc-m", "rc-f", "rc-w")
NATIVE_ARR_BEAMS = ("hat", "hat-rc", "gaussian")   # official BELLHOP writes ARR for these only
MODES = "CISA"
ARRIVAL_COLUMNS = ("amplitude", "phase_rad", "delay_real_s", "source_angle_deg",
                   "receiver_angle_deg", "top_bounces", "bottom_bounces")

# ----------------------------------------------------------------------- gates ----
# Two accumulation modes of swift_ray_batch are compared with the official program.
#
# binary32 (`--accumulation binary32`): Batch rounds every contribution, the running sum, the I/S square
# root and the scale to binary32 exactly where the official program does (COMPLEX U, SNGL). C and I then
# agree with the official SHD value for value; the gate only allows a last-bit flip of a libm function on
# another platform. S is not bitwise: it weights the rays with a binary32 Lloyd factor at launch in the
# official program and with a binary64 factor at the target in Batch.
#
# binary64 (default): the gather sums in a double accumulator. The distance to the official result is then
# the official's own binary32 accumulation noise: measured against `swift_ray_grid --accumulation
# binary64` (the same forward solve in a double accumulator) the official differs by the same amount as
# Batch does, while Batch and that Grid run differ only by the rounding of Grid's binary32 output
# (2e-8..3e-8). Ray-centred Cerveny images cancel against each other and have 2-3x more noise.
#
# Gates are about twice the largest value measured over this matrix (-O2 -ffp-contract=off).
# A missing or extra beam contribution, a wrong
# phase, window, image or weight moves these numbers by orders of magnitude.
EXACT_GATES = {
    # key: (relative L2, max |dP| / max |P_ref|)           measured maximum (rel L2 / scaled)
    "C": (1.0e-8, 1.0e-8),      # complex field                     0 / 0
    "I": (1.0e-8, 1.0e-8),      # amplitude sqrt(I)                 0 / 0
    "S": (2.0e-6, 3.0e-6),      # Lloyd-weighted amplitude          1.0e-6 / 1.3e-6
}
NOISE_GATES = {
    "C": (5.0e-7, 1.0e-6),      # hat, hat-rc, gaussian, cc         2.8e-7 / 3.9e-7
    "I": (5.0e-7, 1.0e-6),      #                                   2.4e-7 / 3.3e-7
    "S": (2.0e-6, 3.0e-6),      #                                   1.1e-6 / 1.4e-6
}
NOISE_GATES_RC = {             # rc-m/f/w
    "C": (1.5e-6, 2.0e-6),      #                                   1.0e-6 / 1.4e-6
    "I": (1.5e-6, 2.0e-6),      #                                   5.5e-7 / 8.4e-7
}
# S against the physical reference. Batch's S weights each ray with the Lloyd factor of the *target* (the real
# source of the reciprocal problem) and the ray's receive angle there. The reference is the official program
# with the source really placed at the target and the receiver at the element depths (1001 rays), which needs
# no reciprocity argument. The official forward S (Lloyd weight at the element, a different physical problem)
# is run as the control and must stay far from the reference.
# (env, beam): relative-L2 gate of Batch vs the reference                    measured
S_PHYSICAL_GATES = {
    ("iso", "hat"): 1.0e-3,        # 4.2e-4
    ("iso", "gaussian"): 5.0e-3,   # 2.7e-3
    ("flat", "hat"): 4.0e-3,       # 1.9e-3
    ("channel", "hat"): 8.0e-2,    # 4.1e-2 (centre-ray receive angle off the target depth)
    ("channel", "gaussian"): 3.2e-2,  # 1.6e-2
}
S_PHYSICAL_BEAMS = 1001
S_PHYSICAL_CONTROL_RATIO = 0.35   # Batch error must be below this fraction of the element-weight error (0.01..0.21)
# Native ARR is compared in both modes. The official ARR file holds REAL*4 amplitude and phase (9 printed digits)
# after its own output step (SNGL(factor)*A, SNGL(RadDeg)*Phase), Batch keeps the binary32 AddArr record in
# binary64; compare_arrivals repeats the official output step on Batch's record (official_arr_text_fields), so
# the coefficient L2 is 0.0 when the records are identical. Without that step the same data read 2.5e-7 on this
# matrix and 7e-7 on 20 km shallow-water paths with ~60 reflections (the phase rounding grows with |Phase|).
GATE_A_REL_L2 = 5.0e-7          # effective complex coefficients                       0.0 (raw binary64: 2.5e-7)
GATE_A_DELAY_REL = 2.0e-8       # ARR delay, relative                                  4.8e-9
GATE_A_ANGLE_DEG = 1.0e-6       # ARR launch / receive angle                           5e-8 (file print digits)

# ----------------------------------------------------------------------- cases ----


@dataclass(frozen=True)
class Layout:
    name: str
    depths: tuple          # array element depths [m]: binary32-exact, the official source depth is REAL*4
    freqs: tuple           # Hz
    point: bool            # one target-point (True) or a trajectory CSV (False)


L_E2F2 = Layout("e2f2", (30.0, 70.0), (80.0, 125.0), False)
L_PT1 = Layout("pt1", (50.0,), (100.0,), True)
L_E3 = Layout("e3", (20.0, 50.0, 80.0), (100.0,), False)
L_F2 = Layout("f2", (50.0,), (80.0, 125.0), False)
L_ELLIPSE = Layout("neg", (-500.0, 0.0), (10.0, 20.0), False)
L_WEDGE = Layout("r0", (100.0,), (25.0, 100.0), False)

# (range m, depth m, time s); ranges on a 250 m lattice so the official receiver grid is regular (the
# ray-centred beams need that) and depths binary32-exact (the official receiver depth is REAL*4).
TARGETS = {
    "wide": [(750, 20, 0), (1250, 45, 10), (2000, 70, 20), (2750, 35, 30), (3250, 80, 40)],
    "kink": [(750, 20, 0), (1250, 45, 10), (2000, 35, 20), (2750, 50, 30), (3250, 60, 40)],
    # S: target depths equal to the element depths of L_E2F2 (see compare_field)
    "lloyd": [(750, 30, 0), (1250, 70, 10), (2000, 30, 20), (2750, 70, 30), (3250, 30, 40)],
    # S against the physical reference: target depths differ from the element depths
    "lloyd_mixed": [(750, 45, 0), (1250, 60, 10), (2000, 20, 20), (2750, 85, 30), (3250, 45, 40)],
    # Acoustics Toolbox Ellipse: symmetric about z = 0 (-11000..11000 m), targets span negative/zero/positive depths
    "ellipse": [(7500, -4000, 0), (10000, -2500, 10), (15000, -6000, 20), (20000, 0, 30), (22500, 4000, 40)],
    # ASA benchmark wedge (wedgeB): r = 0 targets (backscattered arrivals, zero C pressure) plus r > 0 targets
    "wedge": [(0, 50, 0), (0, 100, 10), (0, 150, 20), (500, 50, 30), (1000, 100, 40)],
}
TARGET_SET = {"channel": "wide", "flat": "wide", "atten_c": "wide", "kink": "kink", "iso": "wide",
              "ellipse": "ellipse", "wedge": "wedge"}
RANGE_STEP_M = 250       # official receiver lattice pitch (the lattice is also padded, see receiver_lattice)
RANGE_PAD = 2            # lattice ranges added on each side of the waypoints, not compared
RBOX_KM = 5.0            # the receiver lattice and its padding stay inside the simulation box
ENV_RBOX_KM = {"ellipse": 35.11, "wedge": 3.9}


@dataclass(frozen=True)
class Case:
    env: str
    layout: "Layout"
    mode: str
    beam: str
    acc: str = "binary32"    # swift_ray_batch --accumulation
    mixed: bool = False      # S against the physical reference (target-as-source), see run_s_physical

    @property
    def name(self) -> str:
        return f"{self.env}_{self.layout.name}_{self.mode}_{self.beam}" + ("_acc64" if self.acc == "binary64" and not self.mixed else "") + ("_physical" if self.mixed else "")

    def targets(self):
        pts = TARGETS[("lloyd_mixed" if self.mixed else "lloyd") if self.mode == "S" else TARGET_SET[self.env]]
        return pts[1:2] if self.layout.point else pts

    def rbox_km(self) -> float:
        return ENV_RBOX_KM.get(self.env, RBOX_KM)


def build_cases():
    cases = []
    # full matrix: nine beams x C/I (and A for the geometric beams, the only ones with arrivals), two elements, two
    # frequencies, trajectory; a sound channel
    # (q changes sign along rays) and piecewise-linear bathymetry with corners
    for env in ("channel", "kink"):
        for mode in "CIA":
            for beam in BEAM_ORDER:
                cases.append(Case(env, L_E2F2, mode, beam))
    # S: isovelocity duct, target depth = element depth (not exact in a sound channel or over a slope)
    for beam in BEAM_ORDER:
        cases.append(Case("iso", L_E2F2, "S", beam))
    # layouts on a plain duct: single point target, three elements, two frequencies
    for layout in (L_PT1, L_E3, L_F2):
        for mode in "CIA":
            for beam in ("hat", "hat-rc", "gaussian", "cc-m", "rc-w"):
                cases.append(Case("flat", layout, mode, beam))
    # volume attenuation (complex delay folded into the arrival amplitude)
    for mode in "CA":
        for beam in ("hat", "hat-rc", "gaussian", "cc-f", "rc-m"):
            cases.append(Case("atten_c", L_E2F2, mode, beam))
    # negative depths (Acoustics Toolbox Ellipse) and zero-range targets (ASA benchmark wedge)
    for env, layout in (("ellipse", L_ELLIPSE), ("wedge", L_WEDGE)):
        for mode in "CA":
            for beam in ("hat", "gaussian"):
                cases.append(Case(env, layout, mode, beam))
    cases += [Case(env, L_E2F2, "S", beam, "binary64", mixed=True) for env, beam in S_PHYSICAL_GATES]
    # the default binary64 accumulator on the sound channel and the S duct (distance = official noise)
    cases += [Case(c.env, c.layout, c.mode, c.beam, "binary64") for c in cases if c.env in ("channel", "iso") and not c.mixed]
    # As in BELLHOP and Grid, Cerveny beams have no arrival product (Batch refuses it).
    return [c for c in cases if c.mode != "A" or c.beam in NATIVE_ARR_BEAMS]


# ------------------------------------------------------------ official inputs ----


def _ellipse_boundaries() -> tuple[str, str]:
    """Acoustics Toolbox Ellipse .ati/.bty (from Ellipse/make_bdry.m, curvilinear 'C')."""
    a, b, h, gam, npts, eps = 20177.67, 10044.32, 17500.0, 40.0, 1000, 1.0e-7
    rs, zs = [0.0], [5000.0]
    for _ in range(1, npts):
        rn, delta = rs[-1] + gam, 100.0
        while abs(delta) > eps:
            root = math.sqrt(1.0 - (rn - h) ** 2 / a ** 2)
            fofr = (b * root - zs[-1]) ** 2 + (rn - rs[-1]) ** 2 - gam ** 2
            fprim = b / 2.0 / root + rn
            delta = -fofr / fprim
            rn += delta
        rs.append(rn)
        zs.append(b * math.sqrt(1.0 - (rn - h) ** 2 / a ** 2))
    ati = f"'C'\n{npts}\n" + "".join(f"{r / 1000.0:.6f} {-z:.6f}\n" for r, z in zip(rs, zs))
    bty = f"'C'\n{npts}\n" + "".join(f"{r / 1000.0:.6f} {z:.6f}\n" for r, z in zip(rs, zs))
    return ati, bty


_ELLIPSE_BOUNDARIES: tuple[str, str] | None = None


def get_env(name: str) -> Env:
    """Named environments of the official parity matrix plus iso, ellipse and wedge."""
    global _ELLIPSE_BOUNDARIES
    if name == "ellipse":
        if _ELLIPSE_BOUNDARIES is None:
            _ELLIPSE_BOUNDARIES = _ellipse_boundaries()
        ati, bty = _ELLIPSE_BOUNDARIES
        return Env(
            title="ellipse", freq=10.0, ssp_opt="CVF *",
            ssp=[(-11000.0, 1500.0), (11000.0, 1500.0)], depth=11000.0,
            bot_opt="V*", sd=[0.0], rd=[-6000.0, 4000.0], rr_km=[2.5, 27.5],
            nbeams=361, angles=(-80.0, 80.0), step=0.0, zbox=11110.0, rbox=35.11,
            sidecars={".ati": ati, ".bty": bty},
        )
    if name == "wedge":
        return Env(
            title="wedge", freq=25.0, ssp_opt="CVW",
            ssp=[(0.0, 1500.0), (200.0, 1500.0)], depth=200.0,
            bot_opt="A~", bot=(1700.0, 0.0, 1.5, 0.5, 0.0),
            sd=[100.0], rd=[50.0, 100.0, 150.0], rr_km=[0.0, 0.5, 1.0],
            nbeams=781, angles=(-89.0, 89.0), step=0.0, zbox=201.0, rbox=3.9,
            sidecars={".bty": "'L'\n2\n  0 200\n  4   0\n"},
        )
    envs = environments()
    if name == "iso":
        import copy
        e = copy.deepcopy(envs["flat"])
        e.title, e.ssp = "iso", [(0.0, 1500.0), (100.0, 1500.0)]
        return e
    return envs[name]


def env_for(case: Case, element_depth: float, freq: float, rd, rr_km, official_mode: str | None = None) -> Env:
    import copy
    e = copy.deepcopy(get_env(case.env))
    char, cerv = BEAMS[case.beam]
    e.run = f"{official_mode or case.mode}{char}"
    e.cerv = cerv
    e.sd, e.freq = [element_depth], freq
    e.rd, e.rr_km = list(rd), list(rr_km)
    e.rbox = case.rbox_km()
    return e


def official_mode(case: Case) -> str:
    return case.mode


def receiver_lattice(targets, *, rbox_km: float = RBOX_KM):
    """Official receiver axes: unique depths and a regular range lattice containing every target.

    The official ray-centred and Cerveny kernels treat the first and last receiver range specially
    (they need a neighbour on each side), so positive-range lattices are padded by RANGE_PAD ranges
    per side; zero-range targets start the lattice at r = 0 (negative ranges are invalid) and pad on
    the right. Batch evaluates any target position on its own.
    """
    depths = sorted({float(z) for _, z, _ in targets})
    ranges = sorted({int(r) for r, _, _ in targets})
    step = 0
    for a, b in zip(ranges, ranges[1:]):
        step = gcd(step, b - a)
    step = step or RANGE_STEP_M
    first = 0 if ranges[0] == 0 else ranges[0] - RANGE_PAD * step
    last = ranges[-1] + RANGE_PAD * step
    assert (first == 0 if ranges[0] == 0 else first > 0) and last <= 1000 * rbox_km, "targets too close to the box edge"
    return depths, [r / 1000.0 for r in range(first, last + 1, step)]


def write_env(wd: Path, name: str, env: Env):
    wd.mkdir(parents=True, exist_ok=True)
    (wd / f"{name}.env").write_text(env.text(name))
    for ext, body in env.sidecars.items():
        (wd / f"{name}{ext}").write_text(body)


def run_official(case: Case, out: Path, bellhop: Path):
    """Run the official program for every (element, frequency); return {(ie, if): files}."""
    depths, rr_km = receiver_lattice(case.targets(), rbox_km=case.rbox_km())
    results = {}
    for ie, zs in enumerate(case.layout.depths):
        for jf, freq in enumerate(case.layout.freqs):
            wd = out / case.name / f"official_e{ie}_f{jf}"
            if wd.exists():
                shutil.rmtree(wd)
            write_env(wd, "o", env_for(case, zs, freq, depths, rr_km, official_mode(case)))
            r = run_bellhop(bellhop, wd, "o")
            if r["returncode"] != 0:
                raise RuntimeError(f"bellhop failed for {case.name} e{ie} f{jf}: {r['stderr'][-200:]}")
            results[(ie, jf)] = wd
    return results, depths, [1000.0 * r for r in rr_km]


# ------------------------------------------------------------------ batch run ----


def write_batch_inputs(case: Case, wd: Path):
    wd.mkdir(parents=True, exist_ok=True)
    depths, rr_km = receiver_lattice(case.targets(), rbox_km=case.rbox_km())
    e = env_for(case, case.layout.depths[0], case.layout.freqs[0], depths, rr_km, case.mode)
    write_env(wd, "batch", e)
    ini = ["[inputs]", "env = batch.env", "array-depths = " + ",".join(f"{z:g}" for z in case.layout.depths)]
    if case.layout.point:
        r, z, t = case.targets()[0]
        ini.append(f"target-point = {r},{z},{t}")
    else:
        (wd / "traj.csv").write_text("range_m,depth_m,time_s\n" + "".join(f"{r},{z},{t}\n" for r, z, t in case.targets()))
        ini.append("target-trajectory = traj.csv")
    ini += ["[acoustic]", f"mode = {case.mode}", f"beam-mode = {case.beam}",
            "frequencies-hz = " + ",".join(f"{f:g}" for f in case.layout.freqs)]
    (wd / "batch.ini").write_text("\n".join(ini) + "\n")


def run_batch(binary: Path, wd: Path, tag: str, extra=()):
    """Run swift_ray_batch on the inputs in ``wd``; the product is ``wd/<tag>.h5`` (a ``--target-batch-size``
    session writes ``<tag>_batches.json`` and its listed shards; the returned ``.h5`` path then identifies
    the session for ``read_batch_session``)."""
    base = (wd / "batch.ini").read_text()
    ini = wd / f"{tag}.ini"
    ini.write_text(base + f"[products]\noutput = {tag}\n")
    r = subprocess.run([str(binary), "--config", ini.name, *extra], cwd=wd, capture_output=True, text=True,
                       timeout=TIMEOUT)
    if r.returncode != 0:
        raise RuntimeError(f"swift_ray_batch {' '.join(extra)} failed in {wd}: {(r.stderr or r.stdout)[-400:]}")
    return wd / f"{tag}.h5"


def read_batch(path: Path, *, session=None, shard=None):
    import h5py
    out = {}

    def attribute_text(obj, name):
        value = obj.attrs.get(name)
        return value.decode("utf-8") if isinstance(value, bytes) else value

    with h5py.File(path, "r") as f:
        prod = f["products/p000000"]
        if shard is not None:
            def check_attribute(obj, name, expected):
                if attribute_text(obj, name) != expected:
                    raise ValueError(f"{path}: {name} differs from batch index")

            check_attribute(f, "format", "swift_ray.results")
            check_attribute(f, "write_state", "complete")
            check_attribute(prod, "run_mode", session["mode"])
            check_attribute(prod, "batch_index", str(shard["index"]))
            check_attribute(prod, "batch_first_point", str(shard["first_point"]))
            if session["schema"] == 2:
                check_attribute(f["meta"], "run_id", session["run_id"])
                check_attribute(prod, "batch_point_count", str(shard["points"]))
        for group in ("axes", "field", "arrivals", "numerics"):
            if group not in prod:
                continue

            def visit(name, obj, group=group):
                if isinstance(obj, h5py.Dataset) and obj.dtype.kind in "fiu":
                    out[f"{group}/{name}"] = obj[...]
            prod[group].visititems(visit)
        if shard is not None:
            shape = (shard["points"], session["frequency_count"], session["element_count"])
            if session["mode"] == "C":
                error = batch_coherent_session_error(out, shape)
            else:
                # The retired frequency-local Cerveny representation predates
                # schema 2 and never wrote a native phase column.
                legacy = (session["schema"] == 1 and
                          attribute_text(prod, "arrival_model") == "frequency_local_beam_contribution_v1")
                error = batch_arrival_error(out, shape, native_phase=not legacy)
            if error:
                raise ValueError(f"{path}: {error}")
    return out


def session_shards(meta):
    """Check coverage in index order and return the relative shard paths."""
    if not isinstance(meta, dict) or type(meta.get("schema")) is not int or meta["schema"] not in (1, 2):
        raise ValueError("unsupported batch index schema")
    if meta.get("mode") not in ("C", "A"):
        raise ValueError("batch index mode must be C or A")
    for key in ("batch_size", "batch_count", "point_count", "frequency_count", "element_count"):
        if type(meta.get(key)) is not int or meta[key] <= 0:
            raise ValueError(f"batch index {key} must be a positive integer")
    size, count, points = (meta[key] for key in ("batch_size", "batch_count", "point_count"))
    batches = meta.get("batches")
    if not isinstance(batches, list) or len(batches) != count or count != 1 + (points - 1) // size:
        raise ValueError("batch index shard count does not match trajectory coverage")
    run_id = meta.get("run_id")
    if meta["schema"] == 2 and (not isinstance(run_id, str) or not run_id or
                                 Path(run_id).name != run_id or run_id == ".."):
        raise ValueError("invalid batch index run_id")

    paths = []
    for index, row in enumerate(batches):
        first = index * size
        expected = {"index": index, "first_point": first, "points": min(size, points - first)}
        if not isinstance(row, dict) or any(type(row.get(key)) is not int or row[key] != value
                                            for key, value in expected.items()):
            raise ValueError(f"batch index shard {index} does not match trajectory coverage or order")
        name = row.get("file")
        if not isinstance(name, str) or not name or "\0" in name:
            raise ValueError(f"invalid file in batch index at shard {index}")
        path = Path(name)
        expected_parts = (run_id, path.name) if meta["schema"] == 2 else (path.name,)
        if path.parts != expected_parts or path.name in ("", "..") or path.as_posix() != name:
            raise ValueError(f"unsafe file path in batch index at shard {index}")
        paths.append(path)
    if len(set(paths)) != len(paths):
        raise ValueError("batch index lists duplicate shard paths")
    return paths


def read_batch_session(path: Path):
    """Validate and merge files from a schema 1 or 2 ``--target-batch-size`` index.

    Per-waypoint arrays concatenate along the waypoint axis; the ragged ARR ``offsets`` are rebased; arrays
    that do not depend on the waypoints (elements, frequencies, launch fan) must agree in every batch and
    are returned once; ``waypoint_index`` restarts in each batch and is rebuilt."""
    import numpy as np
    meta = json.loads(path.with_name(path.name[:-3] + "_batches.json").read_text(encoding="utf-8"))
    parts = []
    for relative, shard in zip(session_shards(meta), meta["batches"]):
        file = path.parent / relative
        part = read_batch(file, session=meta, shard=shard)
        for axis, length in (("waypoint_index", shard["points"]), ("target_range_m", shard["points"]),
                             ("target_depth_m", shard["points"]), ("time_s", shard["points"]),
                             ("frequency_hz", meta["frequency_count"]),
                             ("element_index", meta["element_count"]), ("element_depth_m", meta["element_count"])):
            key = f"axes/{axis}"
            if key not in part or part[key].shape != (length,):
                raise ValueError(f"{file}: {key} shape differs from batch index")
        parts.append(part)
    if meta["mode"] == "A":
        phase_key = "arrivals/native/phase_deg"
        phase_dtype = next((p[phase_key].dtype for p in parts if phase_key in p), None)
        if phase_dtype is not None:
            for part in parts:
                if phase_key not in part and part["arrivals/offsets"][-1] == 0:
                    part[phase_key] = np.empty(0, dtype=phase_dtype)
    if any(part.keys() != parts[0].keys() for part in parts[1:]):
        raise ValueError("dataset sets differ between batches")
    merged = {}
    for key in parts[0]:
        arrays = [p[key] for p in parts]
        if any(a.dtype.str != arrays[0].dtype.str for a in arrays[1:]):
            raise ValueError(f"{key} dtype differs between batches")
        name = key.rsplit("/", 1)[-1]
        if name == "waypoint_index":
            if any(not bitwise_equal(a, np.arange(a.size, dtype=a.dtype)) for a in arrays):
                raise ValueError(f"{key} must enumerate each batch from zero")
            merged[key] = np.arange(sum(a.shape[0] for a in arrays), dtype=arrays[0].dtype)
        elif name == "offsets":
            shift, rows = 0, []
            for a in arrays:
                rows.append(np.asarray(a[:-1] + shift, dtype=arrays[0].dtype))
                shift += int(a[-1])
            merged[key] = np.concatenate(
                rows + [np.array([shift], dtype=arrays[0].dtype)],
                dtype=arrays[0].dtype,
            )
        elif key.startswith("numerics/") or name in ("element_depth_m", "element_index", "frequency_hz"):
            if any(not bitwise_equal(arrays[0], a) for a in arrays[1:]):
                raise ValueError(f"{key} differs between batches")
            merged[key] = arrays[0]
        else:
            merged[key] = np.concatenate(arrays, axis=0, dtype=arrays[0].dtype)
    return merged


def batch_field(data, mode):
    import numpy as np
    if mode == "C":
        return data["field/transfer_real"] + 1j * data["field/transfer_imag"]
    return np.sqrt(data["field/normalized_intensity"])


# ------------------------------------------------------------------- compare ----


def batch_product_error(case: Case, data) -> str | None:
    """Check the complete product domain before selecting cells for numerical parity."""
    import numpy as np

    ranges, depths, times = zip(*case.targets())
    freqs, elements = case.layout.freqs, case.layout.depths
    shape = (len(ranges), len(freqs), len(elements))
    axes = {
        "waypoint_index": range(shape[0]),
        "frequency_hz": freqs,
        "element_index": range(shape[2]),
        "element_depth_m": elements,
        "target_range_m": ranges,
        "target_depth_m": depths,
        "time_s": times,
    }
    for name, expected in axes.items():
        key = f"axes/{name}"
        if not np.array_equal(data.get(key), expected):
            return f"{key} differs from the requested axis"

    if case.mode == "A":
        return batch_arrival_error(data, shape)

    return batch_field_error(data, shape, case.mode)


def batch_field_error(data, shape, mode):
    import numpy as np
    valid = data.get("field/valid")
    if valid is None or valid.shape != shape or not np.all(valid == 1):
        return f"field/valid must have shape {shape} and contain only 1"
    columns = ("transfer_real", "transfer_imag") if mode == "C" else ("normalized_intensity",)
    for name in columns:
        key = f"field/{name}"
        values = data.get(key)
        if values is None or values.shape != shape or not np.all(np.isfinite(values)):
            return f"{key} must have shape {shape} and contain finite values"
    if mode in "IS" and np.any(data["field/normalized_intensity"] < 0):
        return "field/normalized_intensity contains negative values"
    return None


def batch_coherent_session_error(data, shape):
    import numpy as np
    if error := batch_field_error(data, shape, "C"):
        return error
    phase, tl = data.get("field/phase_rad"), data.get("field/tl_db")
    if phase is None or phase.shape != shape or not np.all(np.isfinite(phase)):
        return f"field/phase_rad must have shape {shape} and contain finite values"
    if tl is None or tl.shape != shape:
        return f"field/tl_db must have shape {shape}"
    # Match computeTransmissionLossDb: exact zero (or a magnitude outside
    # binary64) is represented by +Inf. Every other TL must be finite.
    with np.errstate(over="ignore"):
        magnitude = np.hypot(data["field/transfer_real"], data["field/transfer_imag"])
    infinite_tl = (magnitude == 0.0) | np.isinf(magnitude)
    if not np.all(np.where(infinite_tl, np.isposinf(tl), np.isfinite(tl))):
        return "field/tl_db must be +Inf for zero or overflowing magnitude and finite otherwise"
    return None


def batch_arrival_error(data, shape, *, native_phase=True):
    import numpy as np
    valid = data.get("arrivals/valid")
    if valid is None or valid.shape != shape or not np.all(valid == 1):
        return f"arrivals/valid must have shape {shape} and contain only 1"
    count, offsets = data.get("arrivals/count"), data.get("arrivals/offsets")
    if count is None or count.shape != shape or count.dtype != np.uint64:
        return f"arrivals/count must be uint64 with shape {shape}"
    offset_shape = (math.prod(shape) + 1,)
    if offsets is None or offsets.shape != offset_shape or offsets.dtype != np.uint64:
        return f"arrivals/offsets must be uint64 with shape {offset_shape}"
    if offsets[0] != 0 or np.any(offsets[1:] < offsets[:-1]):
        return "arrivals/offsets must start at zero and be nondecreasing"
    if not np.array_equal(np.diff(offsets), count.ravel()):
        return "arrivals/count does not match differences of arrivals/offsets"

    record_count = int(offsets[-1])
    records = (record_count,)
    columns = ARRIVAL_COLUMNS
    # The native Batch ARR writer omits this column only for empty products.
    if (native_phase and record_count) or "arrivals/native/phase_deg" in data:
        columns += ("native/phase_deg",)
    for name in columns:
        key = f"arrivals/{name}"
        values = data.get(key)
        if values is None or values.shape != records or values.dtype.kind not in "fiu":
            return f"{key} must be numeric with record shape {records} from arrivals/offsets"
        if not np.all(np.isfinite(values)):
            return f"non-finite {key}"
    return None


def _locate(values, x, tol):
    for i, v in enumerate(values):
        if abs(float(v) - x) <= tol:
            return i
    raise KeyError(f"{x} not in receiver axis")


def waypoint_cells(case: Case, rz, rr):
    return [(_locate(rz, z, 0.0), _locate(rr, r, 1e-6)) for r, z, _ in case.targets()]


def compare_field(case: Case, data, official, rz_axis, rr_axis):
    """C, I, S: Batch [W,F,E] against the official SHD values."""
    import numpy as np
    if error := batch_product_error(case, data):
        return dict(ok=False, why=error)
    cells = waypoint_cells(case, rz_axis, rr_axis)
    b = batch_field(data, case.mode)
    shape = b.shape
    ref = np.empty(shape, np.complex128)
    for (ie, jf), wd in official.items():
        _, _, rz, rr, p = read_shd(wd / "o.shd")
        if tuple(rz) != tuple(rz_axis) or len(rr) != len(rr_axis):
            return dict(ok=False, why="official receiver axes changed")
        for w, (iz, ir) in enumerate(cells):
            ref[w, jf, ie] = p[0, iz, ir]
    if case.mode in "IS":
        ref = np.abs(ref)
        b = np.abs(b)
    mask = np.ones(shape, bool)
    if case.mode == "S":
        z = np.array([t[1] for t in case.targets()], float)[:, None, None]
        mask = z == np.array(case.layout.depths, float)[None, None, :]
        mask = np.broadcast_to(mask, shape)
    ref, b = ref[mask], b[mask]
    diff = np.abs(b - ref)
    refmax = float(np.max(np.abs(ref)))
    zero_mismatch = int(np.sum((ref == 0) != (b == 0)))
    return dict(ok=True, rel_l2=rel_l2(b, ref), scaled_max=float(np.max(diff)) / refmax if refmax else math.inf,
                zero_mismatch=zero_mismatch, points=int(ref.size), ref_max=refmax,
                nonzero=int(np.count_nonzero(ref)), equal_fraction=float(np.mean(b == ref)))


RAD_DEG_F32 = struct.unpack("<f", struct.pack("<f", 180.0 / math.pi))[0]    # SNGL(RadDeg) of ArrMod.f90


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def official_arr_text_fields(amplitude: float, phase_rad: float, range_m: float, official_phase_deg: float,
                             omega: float, official_im_tau: float):
    """Batch's binary64 ARR record -> the REAL*4 amplitude and phase (degrees) that BELLHOP's ASCII ARR holds.

    Batch stores the exact binary32 AddArr record (A, Phase, delay) and applies its output scaling in
    binary64: amplitude = (1/sqrt(r)) * A32 * exp(omega*Im tau), phase wrapped to (-pi, pi]. The official
    WriteArrivalsASCII instead prints SNGL(factor)*A and SNGL(RadDeg)*Phase, both products rounded to binary32;
    SNGL(RadDeg) is 1.2e-8 (relative) above 180/pi and the degree value is rounded again, so the printed phase
    carries an error of up to ~7e-8*|Phase| rad (2e-6 rad rms at |Phase| ~ 100) that Batch's record does not
    have. Comparing the raw values reads that official rounding as a Batch error that grows with the number of
    reflections. This function repeats the official output step on Batch's record so both sides are compared
    where the official file is exact. The wrapped phase is unwrapped with the integer turn count of the official
    value (the two phases differ by far less than pi, so the count is unambiguous).
    """
    fold = math.exp(omega * f32(official_im_tau)) if official_im_tau != 0.0 else 1.0
    if range_m == 0.0:
        a32 = f32(amplitude / fold / 1.0e5)                               # Arr%A as stored by AddArr (r = 0 -> factor 1e5)
        shown_a = f32(f32(1.0e5) * a32)                                   # SNGL(factor) * A
    else:
        a32 = f32(amplitude / fold * math.sqrt(range_m))                  # Arr%A as stored by AddArr
        shown_a = f32(f32(1.0 / math.sqrt(range_m)) * a32)                # SNGL(factor) * A
    turns = round((math.radians(official_phase_deg) - phase_rad) / (2.0 * math.pi))
    phase32 = f32(phase_rad + 2.0 * math.pi * turns)                      # Arr%Phase
    return shown_a, f32(RAD_DEG_F32 * phase32)                            # SNGL(RadDeg) * Phase


def compare_arrivals(case: Case, data, official, rz_axis, rr_axis):
    """Native-beam ARR: counts, bounces, delay, effective complex coefficient and angles per cell.

    ``rel_l2`` compares in the official file's own REAL*4 domain (official_arr_text_fields), where an
    unchanged Batch record reproduces the official coefficient exactly. ``rel_l2_binary64`` is the same
    coefficient taken straight from Batch's binary64 record; it is reported for information (it differs from
    the official file by the official's phase rounding) and is not gated.
    """
    import numpy as np
    if error := batch_product_error(case, data):
        return dict(ok=False, why=error)
    cells = waypoint_cells(case, rz_axis, rr_axis)
    nf, ne = len(case.layout.freqs), len(case.layout.depths)
    off = data["arrivals/offsets"].astype(np.int64)
    cols = {k: data[f"arrivals/{k}"] for k in ARRIVAL_COLUMNS}
    ca, cb, cb64 = [], [], []
    count_mismatch = bounce_mismatch = n_ref = n_batch = 0
    zero_range_cells = n_zero_ref = n_zero_batch = 0
    delay_rel = angle_abs = 0.0
    for (ie, jf), wd in official.items():
        hdr, rows = parse_arr(wd / "o.arr")
        omega = 2 * math.pi * case.layout.freqs[jf]
        for w, (iz, ir) in enumerate(cells):
            ref = rows[iz * len(rr_axis) + ir]
            c = (w * nf + jf) * ne + ie
            s = slice(off[c], off[c + 1])
            n_ref += len(ref)
            n_batch += s.stop - s.start
            if float(rr_axis[ir]) == 0.0:
                zero_range_cells += 1
                n_zero_ref += len(ref)
                n_zero_batch += int(s.stop - s.start)
            if len(ref) != s.stop - s.start:
                count_mismatch += 1
                continue
            mine = sorted(range(s.start, s.stop), key=lambda i: (cols["delay_real_s"][i], cols["source_angle_deg"][i]))
            ref = sorted(ref, key=lambda r: (r[2], r[4]))
            for r, i in zip(ref, mine):
                amp = f32(r[0]) * math.exp(omega * f32(r[3])) if r[3] != 0.0 else f32(r[0])
                deg = f32(r[1])
                ca.append(amp * complex(math.cos(math.radians(deg)), math.sin(math.radians(deg))))
                shown_a, shown_deg = official_arr_text_fields(
                    float(cols["amplitude"][i]), float(cols["phase_rad"][i]), float(rr_axis[ir]), deg, omega, r[3])
                shown_a = shown_a * math.exp(omega * f32(r[3])) if r[3] != 0.0 else shown_a
                cb.append(shown_a * complex(math.cos(math.radians(shown_deg)), math.sin(math.radians(shown_deg))))
                cb64.append(cols["amplitude"][i] * complex(math.cos(cols["phase_rad"][i]), math.sin(cols["phase_rad"][i])))
                delay_rel = max(delay_rel, abs(r[2] - cols["delay_real_s"][i]) / max(abs(r[2]), 1e-30))
                angle_abs = max(angle_abs, abs(r[4] - cols["source_angle_deg"][i]),
                                abs(r[5] - cols["receiver_angle_deg"][i]))
                bounce_mismatch += int(r[6] != cols["top_bounces"][i] or r[7] != cols["bottom_bounces"][i])
    return dict(ok=True, rel_l2=rel_l2(np.array(cb), np.array(ca)) if ca else 0.0,
                rel_l2_binary64=rel_l2(np.array(cb64), np.array(ca)) if ca else 0.0,
                count_mismatch_cells=count_mismatch,
                bounce_mismatch=bounce_mismatch, delay_rel=delay_rel, angle_abs_deg=angle_abs,
                n_official=n_ref, n_batch=n_batch,
                zero_range_cells=zero_range_cells,
                n_zero_range_official=n_zero_ref, n_zero_range_batch=n_zero_batch)


def gate_parity(mode: str, beam: str, c: dict, acc: str = "binary32") -> list[str]:
    if not c.get("ok", False):
        return [f"comparison not ok: {c.get('why')}"]
    bad = []
    if mode == "A" and beam in NATIVE_ARR_BEAMS:
        if c["count_mismatch_cells"]:
            bad.append(f"{c['count_mismatch_cells']} cells with a different arrival count")
        if c["bounce_mismatch"]:
            bad.append(f"{c['bounce_mismatch']} arrivals with different bounce counts")
        for key, gate in (("rel_l2", GATE_A_REL_L2), ("delay_rel", GATE_A_DELAY_REL),
                          ("angle_abs_deg", GATE_A_ANGLE_DEG)):
            if not c[key] <= gate:
                bad.append(f"ARR {key} {c[key]:.3e} > {gate:.1e}")
        if c["n_official"] == 0:
            bad.append("the official ARR is empty: the case compares nothing")
        if c.get("zero_range_cells", 0) > 0 and c.get("n_zero_range_official", 0) == 0:
            bad.append("the official ARR has no arrivals at r = 0: zero-range ARR compares nothing")
        return bad
    key = mode
    if acc == "binary32":
        l2, scaled = EXACT_GATES[key]
    elif beam.startswith("rc-") and key in NOISE_GATES_RC:
        l2, scaled = NOISE_GATES_RC[key]
    else:
        l2, scaled = NOISE_GATES[key]
    if not c["rel_l2"] <= l2:
        bad.append(f"rel_l2 {c['rel_l2']:.3e} > {l2:.1e}")
    if not c["scaled_max"] <= scaled:
        bad.append(f"max |dP|/max|P| {c['scaled_max']:.3e} > {scaled:.1e}")
    if c["zero_mismatch"]:
        bad.append(f"{c['zero_mismatch']} points are zero in only one of the two fields")
    if c["nonzero"] == 0:
        bad.append("the official field is identically zero: the case compares nothing")
    return bad


def run_s_physical(case: Case, out: Path, bellhop: Path, batch: Path):
    """Batch S against the official program with the source at the target (S has no forward equivalent)."""
    import numpy as np
    n, tg, els, freqs = S_PHYSICAL_BEAMS, case.targets(), case.layout.depths, case.layout.freqs
    wd = out / case.name / "batch"
    if wd.exists():
        shutil.rmtree(wd)
    write_batch_inputs(case, wd)
    data = read_batch(run_batch(batch, wd, "out", ("--beam-count", str(n))))
    if error := batch_product_error(case, data):
        return dict(ok=False, why=error)
    bat = batch_field(data, case.mode)
    fwd, phys = np.zeros_like(bat), np.zeros_like(bat)
    depths, rr_km = receiver_lattice(tg)
    for ie, ze in enumerate(els):               # control: element-as-source (Lloyd weight at the element)
        for jf, f in enumerate(freqs):
            e = env_for(case, ze, f, depths, rr_km, "S")
            e.nbeams = n
            dd = out / case.name / f"forward_e{ie}_f{jf}"
            write_env(dd, "o", e)
            run_bellhop(bellhop, dd, "o")
            _, _, rz, rr, p = read_shd(dd / "o.shd")
            for w, (r, z, _) in enumerate(tg):
                fwd[w, jf, ie] = abs(p[0, list(rz).index(z), list(rr).index(r)])
    for w, (r, z, _) in enumerate(tg):          # reference: source at the target, receivers at the elements
        for jf, f in enumerate(freqs):
            e = env_for(case, z, f, list(els), [r / 1000.0, (r + RANGE_STEP_M) / 1000.0], "S")
            e.nbeams = n
            dd = out / case.name / f"target_w{w}_f{jf}"
            write_env(dd, "o", e)
            run_bellhop(bellhop, dd, "o")
            phys[w, jf, :] = np.abs(read_shd(dd / "o.shd")[4][0, :, 0])
    rl = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))  # noqa: E731
    return dict(ok=True, rel_l2=rl(bat, phys), control_rel_l2=rl(fwd, phys), batch_vs_forward=rl(bat, fwd),
                points=int(bat.size), nonzero=int(np.count_nonzero(phys)), zero_mismatch=0, scaled_max=0.0)


def gate_s_physical(case: Case, c: dict) -> list[str]:
    if not c.get("ok", False):
        return [f"comparison not ok: {c.get('why')}"]
    bad = []
    gate = S_PHYSICAL_GATES[(case.env, case.beam)]
    if not c["rel_l2"] <= gate:
        bad.append(f"Batch S vs the target-as-source reference {c['rel_l2']:.3e} > {gate:.1e}")
    if not c["rel_l2"] <= S_PHYSICAL_CONTROL_RATIO * c["control_rel_l2"]:
        bad.append(f"Batch S is not clearly closer to the reference ({c['rel_l2']:.3e}) than the element-weight "
                   f"S ({c['control_rel_l2']:.3e})")
    if c["nonzero"] == 0:
        bad.append("the reference field is identically zero: the case compares nothing")
    return bad


def run_parity_case(case: Case, out: Path, bellhop: Path, batch: Path):
    res = dict(name=case.name, env=case.env, layout=case.layout.name, mode=case.mode, beam=case.beam)
    t0 = time.monotonic()
    try:
        if case.mixed:
            res["cmp"] = run_s_physical(case, out, bellhop, batch)
            res["bad"] = gate_s_physical(case, res["cmp"])
            res["status"] = "pass" if not res["bad"] else "FAIL"
            res["seconds"] = round(time.monotonic() - t0, 2)
            return res
        official, rz, rr = run_official(case, out, bellhop)
        wd = out / case.name / "batch"
        if wd.exists():
            shutil.rmtree(wd)
        write_batch_inputs(case, wd)
        data = read_batch(run_batch(batch, wd, "out", ("--accumulation", case.acc)))
        if case.mode == "A" and case.beam in NATIVE_ARR_BEAMS:
            res["cmp"] = compare_arrivals(case, data, official, rz, rr)
        else:
            res["cmp"] = compare_field(case, data, official, rz, rr)
        res["bad"] = gate_parity(case.mode, case.beam, res["cmp"], case.acc)
        res["status"] = "pass" if not res["bad"] else "FAIL"
    except Exception as exc:  # report, never hide
        res.update(status="error", bad=[repr(exc)], cmp={})
    res["seconds"] = round(time.monotonic() - t0, 2)
    return res


# --------------------------------------------------------------- consistency ----

# Execution variants that must reproduce the reference bit for bit:
# sparse rejects an explicit prefix-cache budget, as does prefix with Cartesian hat + full-scan; native
# hat-rc ARR rejects an explicit --gather-mode.
REFERENCE = ("reference", ["--workers", "1"])


def variants(case: Case):
    native_hat_rc_arr = case.beam == "hat-rc" and case.mode == "A"
    out = [REFERENCE]
    if not native_hat_rc_arr:
        out.append(("full-scan", ["--workers", "1", "--gather-mode", "full-scan"]))
    out.append(("workers3", ["--workers", "3"]))
    out.append(("trace2-gather3", ["--workers", "1", "--trace-workers", "2", "--gather-workers", "3"]))
    if not native_hat_rc_arr:
        out.append(("sparse7-full-scan-w2", ["--workers", "2", "--projection-mode", "sparse",
                                            "--projection-checkpoint-stride", "7", "--gather-mode", "full-scan"]))
    out.append(("sparse3-w3", ["--workers", "3", "--projection-mode", "sparse", "--projection-checkpoint-stride", "3"]))
    out.append(("sparse1", ["--workers", "1", "--projection-mode", "sparse", "--projection-checkpoint-stride", "1"]))
    out.append(("cache0", ["--workers", "1", "--prefix-cache-bytes", "0"]))
    out.append(("cache8K", ["--workers", "2", "--prefix-cache-bytes", "8192"]))
    out.append(("cache64K", ["--workers", "2", "--prefix-cache-bytes", "65536"]))
    out.append(("cache64M", ["--workers", "2", "--prefix-cache-bytes", "67108864"]))
    # Batch sessions: the same targets answered batch by batch from retained geometry and state.
    if not case.layout.point and case.mode in "CA":
        out.append(("batches2", ["--workers", "1", "--target-batch-size", "2"]))
        out.append(("batches2-sparse3-w3", ["--workers", "3", "--projection-mode", "sparse",
                                            "--projection-checkpoint-stride", "3", "--target-batch-size", "2"]))
        out.append(("batches1-cache0", ["--workers", "2", "--prefix-cache-bytes", "0", "--target-batch-size", "1"]))
        out.append(("batches1-cache64K", ["--workers", "2", "--prefix-cache-bytes", "65536", "--target-batch-size", "1"]))
    return out


def variants32(case: Case):
    """The same bit-identity requirement under `--accumulation binary32`, where the order of the float
    additions matters; the first entry is that group's reference."""
    native_hat_rc_arr = case.beam == "hat-rc" and case.mode == "A"
    acc = ["--accumulation", "binary32"]
    out = [("acc32", ["--workers", "1", *acc]), ("acc32-workers3", ["--workers", "3", *acc]),
           ("acc32-sparse3-w3", ["--workers", "3", "--projection-mode", "sparse",
                                 "--projection-checkpoint-stride", "3", *acc])]
    if not native_hat_rc_arr:
        out.append(("acc32-full-scan-w2", ["--workers", "2", "--gather-mode", "full-scan", *acc]))
    if not case.layout.point and case.mode in "CA":
        out.append(("acc32-batches2", ["--workers", "1", "--target-batch-size", "2", *acc]))
        out.append(("acc32-batches2-sparse3-w3", ["--workers", "3", "--projection-mode", "sparse",
                                                  "--projection-checkpoint-stride", "3", "--target-batch-size", "2", *acc]))
    return out


def consistency_cases(cases):
    """The execution variants are independent of the environment family, so a subset keeps the run short:
    every beam and mode in the sound channel (two elements, two frequencies), the S duct, bathymetry in
    C/A, the single-element single-point path, plus negative-depth ellipse and zero-range wedge."""
    return [c for c in cases if c.acc == "binary32" and (
        c.env in ("channel", "iso", "ellipse", "wedge") or c.layout.name == "pt1"
        or (c.env == "kink" and c.mode in "CA"))]


def run_consistency_case(case: Case, out: Path, batch: Path, baseline: Path | None):
    res = dict(name=case.name, mode=case.mode, beam=case.beam, variants=0, bad=[])
    t0 = time.monotonic()
    try:
        wd = out / case.name
        if wd.exists():
            shutil.rmtree(wd)
        write_batch_inputs(case, wd)
        refs = {}
        ref = None
        for tag, extra in variants(case) + variants32(case):
            group = tag.startswith("acc32")
            data = (read_batch_session if "--target-batch-size" in extra else read_batch)(
                run_batch(batch, wd, tag.replace("-", "_"), extra))
            res["variants"] += 1
            if group not in refs:
                refs[group] = data
                if not group:
                    ref = data
                if int(data.get("arrivals/offsets", [0, 0])[-1]) == 0 and case.mode == "A":
                    res["bad"].append("reference has no arrivals: nothing is compared")
                continue
            res["bad"] += [f"{tag}: {k}" for k in arrays_equal(refs[group], data)]
        if baseline is not None:
            old = read_batch(run_batch(baseline, wd, "baseline", REFERENCE[1]))
            res["variants"] += 1
            res["bad"] += [f"baseline: {k}" for k in arrays_equal(ref, old)]
        res["status"] = "pass" if not res["bad"] else "FAIL"
    except Exception as exc:
        res.update(status="error", bad=[repr(exc)])
    res["seconds"] = round(time.monotonic() - t0, 2)
    return res


class BaselineBinary:
    """Build swift_ray_batch from ``rev`` in a throw-away git worktree; nothing survives the ``with``."""

    def __init__(self, rev: str, cxx: str, jobs: int):
        self.rev, self.cxx, self.jobs = rev, cxx, jobs

    def __enter__(self) -> Path:
        (ROOT / "build").mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="batch-baseline-", dir=ROOT / "build"))
        self.tree = self.tmp / "tree"
        subprocess.run(["git", "worktree", "add", "--detach", str(self.tree), self.rev], cwd=ROOT, check=True,
                       capture_output=True, text=True)
        try:
            solver_dir = self.tree / "solver" if (self.tree / "solver" / "Makefile").is_file() else self.tree
            r = subprocess.run(["make", f"CXX={self.cxx}", f"-j{self.jobs}", "build/bin/swift_ray_batch"], cwd=solver_dir,
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"baseline build of {self.rev} failed:\n{(r.stdout + r.stderr)[-1500:]}")
            binary = self.tmp / "swift_ray_batch"
            shutil.copy2(solver_dir / "build/bin/swift_ray_batch", binary)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return binary

    def __exit__(self, *exc):
        subprocess.run(["git", "worktree", "remove", "--force", str(self.tree)], cwd=ROOT, capture_output=True)
        subprocess.run(["git", "worktree", "prune"], cwd=ROOT, capture_output=True)
        shutil.rmtree(self.tmp, ignore_errors=True)


# ----------------------------------------------------------------------- main ----


def _summary(r):
    c = r.get("cmp", {})
    shown = [f"{k}={c[k]:.2e}" for k in ("rel_l2", "scaled_max", "delay_rel", "control_rel_l2") if k in c and isinstance(c[k], float)]
    return " ".join(shown)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "parity", "consistency"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--select", default=".", help="regex on case names")
    ap.add_argument("--bellhop", type=Path, default=DEFAULT_BELLHOP)
    ap.add_argument("--batch", type=Path, default=DEFAULT_BATCH)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--baseline", metavar="REV", help="consistency: also require bit-identity with REV's binary")
    ap.add_argument("--cxx", default=os.environ.get("CXX", "g++"), help="compiler for the baseline build")
    ap.add_argument("--verbose", action="store_true", help="print every case, not only failures")
    a = ap.parse_args(argv)
    cases = [c for c in build_cases() if re.search(a.select, c.name)]
    if a.cmd == "list":
        for c in cases:
            print(c.name)
        return 0
    if a.out is None:
        ap.error("--out required")
    a.out, a.batch, a.bellhop = a.out.resolve(), a.batch.resolve(), a.bellhop.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.batch.exists():
        sys.exit(f"{a.batch} not found: build it with `make build-solver` (or `make -C solver`)")
    t0 = time.monotonic()
    if a.cmd == "parity":
        if not a.bellhop.exists():
            sys.exit(f"{a.bellhop} not found: pass --bellhop /path/to/bellhop.exe (built from Acoustics Toolbox with gfortran -O2 -ffp-contract=off)")
        with cf.ThreadPoolExecutor(a.jobs) as pool:
            results = list(pool.map(lambda c: run_parity_case(c, a.out, a.bellhop, a.batch), cases))
    else:
        cases = consistency_cases(cases)
        with (BaselineBinary(a.baseline, a.cxx, a.jobs) if a.baseline else nullcontext(None)) as old, \
                cf.ThreadPoolExecutor(a.jobs) as pool:
            results = list(pool.map(lambda c: run_consistency_case(c, a.out, a.batch, old), cases))
    (a.out / "results.json").write_text(json.dumps(results, indent=1, default=float))
    failures = [r for r in results if r["status"] in ("FAIL", "error")]
    for r in results:
        if a.verbose or r["status"] in ("FAIL", "error"):
            print(f"{r['status']:7s} {r['name']:40s} {_summary(r)} {'; '.join(r['bad'])[:300]}")
    passed = sum(r["status"] == "pass" for r in results)
    what = "parity gates" if a.cmd == "parity" else "bitwise-consistency checks"
    print(f"{passed}/{len(results)} cases pass the {what}; {len(failures)} failed "
          f"({time.monotonic() - t0:.1f} s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
