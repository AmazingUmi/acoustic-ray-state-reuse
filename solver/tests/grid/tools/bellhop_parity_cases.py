"""Case matrix for bellhop_parity.py: every beam x mode on several small environments.

Environments (all 2-D, f=100 Hz unless noted):
  flat    C-linear down-refracting duct, flat absorbing half-space bottom
  grad_v  same, plus bottom attenuation off, rigid top  (reflection-dominated)
  slope   piecewise-linear 'L' bathymetry (wedge-like), gradient SSP
  curve   'C' curvilinear bathymetry
  atten   C-linear / N2-linear SSP with depth-varying volume attenuation
Sources: point (' ') and line ('X').
"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace

from pathlib import Path

from bellhop_parity import Env, OfficialEnv

OFFICIAL = Path(os.environ.get("ACOUSTICS_TOOLBOX_TESTS_DIR", ""))

BEAMS = {  # name -> (run char 2, cerveny extra lines or None)
    "hat": ("G", None),
    "hat-rc": ("g", None),
    "gaussian": ("B", None),
}
for _k, _w in (("m", "M"), ("f", "F"), ("w", "W")):
    BEAMS[f"cc-{_k}"] = ("C", f"'{_w}S' 1.0 25.0|3 5 'P'")
    BEAMS[f"rc-{_k}"] = ("R", f"'{_w}S' 1.0 25.0|3 5 'P'")

GRAD = [(0.0, 1500.0), (50.0, 1490.0), (100.0, 1480.0)]
GRAD_UP = [(0.0, 1480.0), (50.0, 1490.0), (100.0, 1500.0)]


@dataclass
class Case:
    name: str
    group: str
    mode: str
    beam: str
    env: Env


def _bty(kind: str, pts) -> str:
    return f"'{kind}'\n{len(pts)}\n" + "".join(f"{r:.17g} {z:.17g}\n" for r, z in pts)


def environments():
    base = dict(freq=100.0, depth=100.0, sd=[50.0], rd=[10.0, 30.0, 50.0, 70.0, 90.0],
                rr_km=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0], nbeams=121, angles=(-70.0, 70.0), zbox=150.0, rbox=3.5)
    envs = {}
    envs["flat"] = Env(title="flat", ssp=GRAD, **base)
    envs["flat_up"] = Env(title="flat_up", ssp=GRAD_UP, **base)
    e = Env(title="slope", ssp=GRAD, bot_opt="A~", **base)
    e.depth = 100.0
    e.sidecars = {".bty": _bty("L", [(0.0, 100.0), (1.5, 70.0), (3.5, 30.0)])}
    envs["slope"] = e
    e = Env(title="curve", ssp=GRAD, bot_opt="A~", **base)
    e.sidecars = {".bty": _bty("C", [(0.0, 100.0), (1.0, 85.0), (2.0, 90.0), (3.0, 60.0), (3.6, 55.0)])}
    envs["curve"] = e
    e = Env(title="atten_c", ssp=[(0.0, 1500.0, 0.0, 1.0, 0.05, 0.0), (50.0, 1490.0, 0.0, 1.0, 0.2, 0.0),
                                  (100.0, 1480.0, 0.0, 1.0, 0.5, 0.0)], **base)
    envs["atten_c"] = e
    e = Env(title="atten_n", ssp_opt="NVW",
            ssp=[(0.0, 1500.0, 0.0, 1.0, 0.05, 0.0), (50.0, 1490.0, 0.0, 1.0, 0.2, 0.0),
                 (100.0, 1480.0, 0.0, 1.0, 0.5, 0.0)], **base)
    envs["atten_n"] = e
    e = Env(title="atten_n_const", ssp_opt="NVW",
            ssp=[(0.0, 1500.0, 0.0, 1.0, 0.2, 0.0), (100.0, 1480.0, 0.0, 1.0, 0.2, 0.0)], **base)
    envs["atten_n_const"] = e
    # Sound channel: q changes sign several times along a ray (hat-rc caustic phase accumulates
    # over every step, not only at receiver crossings).
    envs["channel"] = Env(title="channel", ssp=[(0.0, 1514.0), (30.0, 1493.0), (65.0, 1486.0), (100.0, 1499.0)], **base)
    # Bathymetry with corners: a ray striking a corner makes the eigenray miss function jump.
    e = Env(title="kink", ssp=GRAD, bot_opt="A~", **base)
    e.sidecars = {".bty": _bty("L", [(0.0, 100.0), (1.0, 70.0), (2.0, 40.0), (3.5, 90.0)])}
    envs["kink"] = e
    return envs


def _with_run(env: Env, mode: str, beam: str, src: str = " ") -> Env:
    import copy
    e = copy.deepcopy(env)
    ch, cerv = BEAMS[beam]
    e.run = f"{mode}{ch}" + ("" if src == " " else f" {src}")
    e.cerv = cerv
    return e


def build_cases():
    cases = []
    envs = environments()
    tl_envs = ("flat", "flat_up", "slope", "curve", "atten_c", "atten_n", "atten_n_const")
    for gname in tl_envs:
        for mode in "CIS":
            for beam in BEAMS:
                if mode == "S" and gname in ("slope", "curve"):
                    pass  # S needs only a vacuum surface; keep
                e = _with_run(envs[gname], mode, beam)
                cases.append(Case(f"tl_{gname}_{mode}_{beam}", gname, mode, beam, e))
    # line sources
    for gname in ("flat", "slope"):
        for mode in "CI":
            for beam in ("hat", "gaussian", "hat-rc", "cc-m", "rc-w"):
                e = _with_run(envs[gname], mode, beam, "X")
                cases.append(Case(f"tl_{gname}_{mode}_{beam}_line", gname, mode, beam, e))
    # arrivals, eigenrays (G/g/B only)
    for gname in ("flat", "slope", "curve", "atten_c", "atten_n"):
        for mode in "AE":
            for beam in ("hat", "hat-rc", "gaussian"):
                e = _with_run(envs[gname], mode, beam)
                if mode == "E":
                    e.nbeams = 401
                cases.append(Case(f"{mode.lower()}_{gname}_{beam}", gname, mode, beam, e))
    layout_env = replace(envs["flat"], rd=[20.0, 50.0, 80.0], rr_km=[0.5, 1.0, 1.5])
    multi_source = replace(_with_run(layout_env, "A", "hat"), sd=[40.0, 60.0])
    paired = replace(_with_run(layout_env, "E", "hat"), run="EG  I", nbeams=401)
    cases += [Case("a_flat_multi_source_hat", "flat", "A", "hat", multi_source),
              Case("e_flat_paired_hat", "flat", "E", "hat", paired)]
    for mode in "CIS":
        for beam in ("hat", "hat-rc", "gaussian"):
            cases.append(Case(f"tl_channel_{mode}_{beam}", "channel", mode, beam, _with_run(envs["channel"], mode, beam)))
    for beam in ("hat", "hat-rc", "gaussian"):
        cases.append(Case(f"a_channel_{beam}", "channel", "A", beam, _with_run(envs["channel"], "A", beam)))
    # E on the kinked bottom is run for hat-rc and Gaussian only: BELLHOP's hat fan filter also reports
    # rays whose beam straddles a corner jump, where no ray reaches the receiver exactly, so the
    # "every BELLHOP hat ray has an eigenray nearby" direction does not hold there by construction.
    for gname, beams in (("channel", ("hat-rc", "gaussian")), ("kink", ("hat-rc", "gaussian"))):
        for beam in beams:
            e = _with_run(envs[gname], "E", beam)
            e.nbeams = 501
            cases.append(Case(f"e_{gname}_{beam}", gname, "E", beam, e))
    # rays
    for gname in envs:
        e = _with_run(envs[gname], "R", "hat")
        e.run = "R"
        e.nbeams = 61
        cases.append(Case(f"r_{gname}", gname, "R", "hat", e))
    # Long-range shallow waveguide with Thorp volume attenuation ('CVWT'):
    # exercises reduced-step complex travel-time associativity and C-linear
    # imaginary sound-speed slope rounding at 13.483 km (equally spaced for
    # Grid range-reuse compatibility).
    atten_thorp = Env(
        title="atten_thorp", ssp_opt="CVWT", ssp=GRAD, freq=100.0, depth=100.0,
        sd=[30.0], rd=[20.0], rr_km=[9.483, 11.483, 13.483, 15.483, 17.483],
        run="CG", nbeams=4001, angles=(-70.0, 70.0), step=10.0, zbox=110.0,
        rbox=22.0, bot=(1600.0, 0.0, 1.8, 0.8, 0.0),
    )
    cases.append(Case("tl_atten_thorp_C_hat", "atten_thorp", "C", "hat", atten_thorp))
    return cases + ssp_cases() + official_cases()


def munk_env(ssp_opt: str, run: str, **kw) -> Env:
    import math
    zs = [float(z) for z in range(0, 5001, 250)]
    pts = []
    for z in zs:
        eta = 2.0 * (z - 1300.0) / 1300.0
        pts.append((z, round(1500.0 * (1.0 + 0.00737 * (eta + math.exp(-eta) - 1.0)), 6)))
    e = Env(title=f"munk_{ssp_opt}", freq=50.0, ssp_opt=ssp_opt, ssp=pts, depth=5000.0,
            sd=[1000.0], rd=[500.0, 1500.0, 2500.0, 3500.0, 4500.0], rr_km=[10.0, 20.0, 30.0, 40.0],
            run=run, nbeams=161, angles=(-25.0, 25.0), step=0.0, zbox=5500.0, rbox=45.0,
            bot=(1600.0, 0.0, 1.8, 0.8, 0.0))
    for k, v in kw.items():
        setattr(e, k, v)
    return e


def ssp_cases():
    out = []
    for t in ("C", "N", "P", "S"):
        for mode, beam, run in (("R", "hat", "R"), ("C", "hat", "CG"), ("C", "gaussian", "CB"),
                                ("A", "hat", "AG"), ("E", "hat", "EG")):
            e = munk_env(f"{t}VW", run)
            if mode == "E":
                e.nbeams = 641
                e.rd, e.rr_km, e.sd = [1500.0], [40.0], [1000.0]
            out.append(Case(f"ssp_{t}_{mode}_{beam}", f"ssp_{t}", mode, beam, e))
        # steep/boundary-heavy rays with a fixed step
        e = munk_env(f"{t}VW", "R", angles=(-89.0, 89.0), nbeams=91, step=7.3, rbox=12.0)
        out.append(Case(f"ssp_{t}_R_steep", f"ssp_{t}", "R", "hat", e))
    return out


def official_cases():
    """Official Acoustics Toolbox test inputs, byte-for-byte (regression + known-gap cases)."""
    out = []

    def add(name, rel, mode, beam, **kw):
        out.append(Case(f"off_{name}", "official", mode, beam, OfficialEnv(OFFICIAL / rel, **kw)))
    add("dickins_flat_B", "Dickins/DickinsFlatB.env", "C", "gaussian")
    add("dickins_B", "Dickins/DickinsB.env", "C", "gaussian")
    add("dickins_B_ray", "Dickins/DickinsBray.env", "R", "hat")
    add("dickins_flat_ray", "Dickins/DickinsFlatBray.env", "R", "hat")
    add("wedge_B", "wedge/wedgeB.env", "C", "hat")
    add("wedge_flat_B", "wedge/wedge_flatB.env", "C", "hat")
    add("pekeris_RDB", "PekerisRD/PekerisRDB.env", "C", "hat")
    add("calib_B", "calib/calibB.env", "C", "hat")
    add("munk_coh", "Munk/MunkB_Coh.env", "C", "hat-rc", run="Cg")
    add("munk_arr", "Munk/MunkB_Arr.env", "A", "hat")
    add("munk_ray", "Munk/MunkB_ray.env", "R", "hat")
    add("munk_eigen", "Munk/MunkB_eigenray.env", "E", "hat")
    add("volatt_free", "VolAtt/freeB.env", "C", "hat")
    add("block_gb", "block/blockB_gb.env", "C", "gaussian")
    add("block_ray", "block/blockB_ray.env", "R", "hat")
    add("calibBgrad", "calib/calibBgrad.env", "C", "hat")
    add("sduct_B", "sduct/sductB.env", "C", "hat")
    add("lower_half_B", "halfspace/lower_halfB.env", "C", "hat")
    add("step_B", "step/step.env", "C", "gaussian")                       # grazing a wall corner: reversed normal slowness
    add("calib_arr", "calib/calibBarr.env", "A", "hat")
    add("calib_cerveny", "calib/calibB_Cerveny.env", "C", "cc-m")
    add("gulf_cerveny", "Gulf/GulfB_ri_Cerveny.env", "C", "rc-m")        # Cerveny line with 4 values, image line with 2
    add("paraxial_point", "free/freePoint_ParaxialB.env", "C", "cc-m")
    add("paraxial_line", "free/freeLine_ParaxialB.env", "C", "cc-m")
    add("arctic_paraxial", "arctic/arcticB_paraxial.env", "C", "rc-m")
    add("munk_gbt", "Munk/MunkB_gbt.env", "C", "rc-m")
    # Non-canonical official inputs, rewritten to the form SWIFT_Ray accepts; the SAME rewritten file
    # goes to both programs. Ellipse: run string 'RB RR' -> 'R' (the beam letter and trailing letters
    # mean nothing for a ray trace). MunkRot: 'CG   3' -> 'CG' (sixth letter is a 3-D flag, ignored by
    # 2-D BELLHOP) and the unused iSingle value on the NBEAMS line is dropped.
    add("ellipse_R", "Ellipse/Ellipse.env", "R", "hat", run="R")
    add("munkrot_C", "MunkRot/MunkRot.env", "C", "hat", run="CG", nbeams=2001)
    return out


_SKIP_DIRS = {"3DAtlantic", "Bellhop3DTests", "Noise", "BeamPattern", "TabRefCoef", "ParaBot", "MunkTS", "SBCX", "terrain"}


def sweep_cases():
    """Every official 2-D BELLHOP env (mode/beam exactly as written in the file)."""
    out = []
    for env in sorted(OFFICIAL.glob("*/*.env")):
        if env.parent.name in _SKIP_DIRS:
            continue
        text = env.read_text(errors="replace")
        head = text.splitlines()[:1]
        import re as _re
        m = None
        for line in text.splitlines():
            m = _re.match(r"^\s*'([RCISAEa][^']*)'", line)
            if m and ("R/C/I/S" in line or "Run type" in line or "Ray/Coh" in line or True):
                last = m
        # Kraken/Scooter/RAM style inputs are not BELLHOP envs
        if "KRAKEN" in text.upper().split("\n")[0] or env.stem.endswith(("K", "S")) and False:
            continue
        out.append(Case(f"sw_{env.parent.name}_{env.stem}", "sweep", "?", "?", OfficialEnv(env)))
    return out
