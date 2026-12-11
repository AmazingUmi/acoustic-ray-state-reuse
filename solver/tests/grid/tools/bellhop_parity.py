#!/usr/bin/env python3
"""Official-BELLHOP numerical parity harness (SWIFT_Ray grid vs Fortran BELLHOP).

Runs the SAME env/sidecar bytes through ``bellhop.exe`` (official Acoustics
Toolbox, built ``gfortran -O2 -ffp-contract=off``) and ``swift_ray_grid``
(origin output), reads the SHD / ARR / RAY products back and reports

* TL (C/I/S): relative L2 of the complex float32 field, exact-equal fraction;
* ARR (A):    count equality, relative L2 of effective complex coefficient
              (BELLHOP complex delay folded into amplitude), delay/angle error,
              bounce-count equality;
* RAY (R):    bit-for-bit equality of every ray point;
* RAY (E):    SWIFT finds eigenrays by root finding while BELLHOP writes the launch-fan
              rays whose beam covers a receiver, so the files are compared by geometry
              and coverage (see compare_eigenray), not byte for byte.

Cases are generated from compact builders so every combination of mode x beam x
environment is reproducible from this file alone (no external fixtures).

    python3 tests/grid/tools/bellhop_parity.py run   --out build/parity/run1 [--select REGEX]
    python3 tests/grid/tools/bellhop_parity.py list
    python3 tests/grid/tools/bellhop_parity.py check --out build/parity/run1   # apply gates to the saved report
    python3 tests/grid/tools/bellhop_parity.py compare --out build/parity/run1 --gate   # read the products again

This tool never edits the reference tree. ``--bellhop`` must point to an
executable built from a separate Acoustics Toolbox release (compiled with
``gfortran -O2 -ffp-contract=off``).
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
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests/tools"))
from scientific_arrays import bitwise_equal  # noqa: E402

DEFAULT_BELLHOP = ROOT / "build/parity/at/Bellhop/bellhop.exe"
DEFAULT_SWIFT = ROOT / "build/bin/swift_ray_grid"
TIMEOUT = int(os.environ.get("PARITY_TIMEOUT", "3600"))

# ---------------------------------------------------------------- readers ----


def _rec(data: bytes, lrec: int, i: int) -> bytes:
    return data[i * lrec:(i + 1) * lrec]


def read_shd_frequencies(path: Path):
    """Return (f, Sz, Rz, Rr, P[f, source, rz, rr]) from a rectilinear 2D SHD."""
    import numpy as np
    data = path.read_bytes()
    lrec = 4 * struct.unpack("<i", data[:4])[0]
    nfreq, ntheta, nsx, nsy, nsz, nrz, nrr = struct.unpack("<7i", _rec(data, lrec, 2)[:28])
    if (ntheta, nsx, nsy) != (1, 1, 1) or min(nfreq, nsz, nrz, nrr) < 1:
        raise ValueError(f"unsupported SHD dimensions in {path}")
    freq = np.frombuffer(_rec(data, lrec, 3), "<f8", nfreq)
    sz = np.frombuffer(_rec(data, lrec, 7), "<f4", nsz)
    rz = np.frombuffer(_rec(data, lrec, 8), "<f4", nrz)
    rr = np.frombuffer(_rec(data, lrec, 9), "<f8", nrr)
    p = np.stack([
        np.frombuffer(_rec(data, lrec, 10 + index), "<c8", nrr)
        for index in range(nfreq * nsz * nrz)
    ]).reshape(nfreq, nsz, nrz, nrr)
    return freq, sz, rz, rr, p


def read_shd(path: Path):
    """Return (freq, Sz, Rz, Rr, P[source, rz, rr]) from a single-frequency SHD."""
    freq, sz, rz, rr, p = read_shd_frequencies(path)
    if freq.size != 1:
        raise ValueError("only single-frequency SHD supported by read_shd")
    return freq.item(), sz, rz, rr, p[0]


def parse_arr(path: Path, *, paired=False):
    """ASCII ARR header and cells in source, depth-lane, range order."""
    tokens = iter(path.read_text().split())

    def take():
        token = next(tokens, None)
        if token is None:
            raise ValueError(f"{path}: incomplete ARR file")
        return token

    def axis():
        length = int(take())
        if length < 1:
            raise ValueError(f"{path}: empty ARR axis")
        return [float(take()) for _ in range(length)]

    if take() != "'2D'":
        raise ValueError(f"{path}: expected a 2D ARR header")
    freq = float(take())
    sd, rd, rr = axis(), axis(), axis()
    if paired and len(rd) != len(rr):
        raise ValueError(f"{path}: paired ARR depth and range axes have different sizes")
    out = []
    if not all(math.isfinite(value) for value in [freq, *sd, *rd, *rr]):
        raise ValueError(f"{path}: non-finite ARR axis")
    n_cells = len(rr) * (1 if paired else len(rd))
    for source in range(len(sd)):
        declared_max = int(take())
        actual_max = 0
        for cell in range(n_cells):
            n = int(take())
            if n < 0:
                raise ValueError(f"{path}: negative ARR count in source {source}, cell {cell}")
            actual_max = max(actual_max, n)
            rows = []
            for record in range(n):
                row = [float(take()) for _ in range(8)]
                if not all(map(math.isfinite, row)):
                    raise ValueError(f"{path}: non-finite ARR record {record} in source {source}, cell {cell}")
                rows.append(row)
            out.append(rows)
        if actual_max != declared_max:
            raise ValueError(f"{path}: incorrect ARR maximum count in source {source}")
    if next(tokens, None) is not None:
        raise ValueError(f"{path}: ARR trailing tokens")
    return dict(freq=freq, sd=sd, rd=rd, rr=rr), out


def parse_ray(path: Path):
    """Ray file -> (header lines, [(alpha, ntop, nbot, [(r, z), ...])])."""
    lines = path.read_text().splitlines()
    head = lines[:7]
    rays, i = [], 7
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        alpha = float(lines[i].split()[0])
        n, nt, nb = (int(x) for x in lines[i + 1].split()[:3])
        pts = [tuple(float(x) for x in lines[i + 2 + k].split()[:2]) for k in range(n)]
        if not math.isfinite(alpha):
            raise ValueError(f"{path}: non-finite launch angle in ray {len(rays)}")
        for k, point in enumerate(pts):
            if len(point) != 2 or not all(map(math.isfinite, point)):
                raise ValueError(f"{path}: incomplete or non-finite ray point {k} in ray {len(rays)}")
        rays.append((alpha, nt, nb, pts))
        i += 2 + n
    return head, rays


# ---------------------------------------------------------------- env builder ----


@dataclass
class Env:
    """Compact BELLHOP 2-D environment description."""
    title: str = "parity"
    freq: float = 100.0
    ssp_opt: str = "CVW"          # SSP type, top option, attenuation unit, ...
    ssp: list = field(default_factory=lambda: [(0.0, 1500.0), (100.0, 1500.0)])
    depth: float = 100.0
    bot_opt: str = "A"             # 'A' halfspace, 'A~' + .bty, 'R', 'V', ...
    bot: tuple = (1700.0, 0.0, 1.5, 0.5, 0.0)   # (cp, cs, rho, apR, apI)
    sd: list = field(default_factory=lambda: [50.0])
    rd: list = field(default_factory=lambda: [10.0, 50.0, 90.0])
    rr_km: list = field(default_factory=lambda: [0.5, 1.0, 2.0, 3.0])
    run: str = "CG"                # run-type string
    nbeams: int = 101
    nbeams_extra: str = ""
    angles: tuple = (-60.0, 60.0)
    step: float = 0.0
    zbox: float = 150.0
    rbox: float = 5.0
    cerv: str | None = None        # "MS 1.0 25.0" + NImage/IBWin line
    sidecars: dict = field(default_factory=dict)   # name -> text (e.g. ".bty")

    def text(self, name: str) -> str:
        def vec(v):
            return " ".join(f"{x:.12g}" for x in v) + " /"

        rng = vec
        lines = [f"'{self.title}'", f"{self.freq:.17g}", "1", f"'{self.ssp_opt}'"]
        lines.append(f"0 0.0 {self.depth:.17g}")
        for row in self.ssp:
            z, c = row[0], row[1]
            rest = row[2:]
            lines.append(f"{z:.17g} {c:.17g}" + ("".join(f" {x:.17g}" for x in rest)) + " /")
        lines.append(f"'{self.bot_opt}' 0.0")
        if self.bot_opt[:1] in "AG":
            cp, cs, rho, ar, ai = self.bot
            lines.append(f"{self.depth:.17g} {cp:.17g} {cs:.17g} {rho:.17g} {ar:.17g} {ai:.17g} /")
        lines.append(str(len(self.sd)))
        lines.append(rng(self.sd) if len(self.sd) > 2 else vec(self.sd))
        lines.append(str(len(self.rd)))
        lines.append(rng(self.rd) if len(self.rd) > 2 else vec(self.rd))
        lines.append(str(len(self.rr_km)))
        lines.append(rng(self.rr_km) if len(self.rr_km) > 2 else vec(self.rr_km))
        lines.append(f"'{self.run}'")
        lines.append(f"{self.nbeams}{self.nbeams_extra}")
        lines.append(f"{self.angles[0]:.12g} {self.angles[1]:.12g} /")
        lines.append(f"{self.step:.17g} {self.zbox:.17g} {self.rbox:.17g}")
        if self.cerv:
            lines.extend(self.cerv.split("|"))
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- run helpers ----


def _clean_env(src: Path, workdir: Path, name: str, env_text: str, sidecars: dict):
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / f"{name}.env").write_text(env_text)
    for ext, body in sidecars.items():
        (workdir / f"{name}{ext}").write_text(body)


def run_bellhop(exe: Path, workdir: Path, name: str) -> dict:
    r = subprocess.run([str(exe), name], cwd=workdir, capture_output=True, text=True, timeout=TIMEOUT)
    return dict(returncode=r.returncode, stdout=r.stdout[-2000:], stderr=r.stderr[-2000:])


def run_swift(exe: Path, workdir: Path, name: str, extra=(), *, hdf5=False) -> dict:
    ini = workdir / f"{name}.ini"
    out = workdir / "swift"
    out.mkdir(exist_ok=True)
    formats = "origin,hdf5" if hdf5 else "origin"
    ini.write_text(f"[inputs]\nenv = {name}.env\n[products]\noutput = swift/{name}\noutput-format = {formats}\n")
    extra = [*extra, *os.environ.get("PARITY_SWIFT_ARGS", "").split()]
    r = subprocess.run([str(exe), "--config", str(ini), "--workers", "1", *extra], cwd=workdir,
                       capture_output=True, text=True, timeout=TIMEOUT)
    return dict(returncode=r.returncode, stdout=r.stdout[-2000:], stderr=(r.stderr.strip().splitlines() or [""])[-1][:600])


# ---------------------------------------------------------------- compare ----


def rel_l2(a, b):
    import numpy as np
    a = np.asarray(a, np.complex128)
    b = np.asarray(b, np.complex128)
    den = float(np.linalg.norm(b))
    num = float(np.linalg.norm(a - b))
    return num / den if den > 0 else (0.0 if num == 0 else math.inf)


def compare_tl(wd: Path, name: str):
    import numpy as np
    f0, sz0, rz0, rr0, p0 = read_shd(wd / f"{name}.shd")
    f1, sz1, rz1, rr1, p1 = read_shd(wd / "swift" / f"{name}.shd")
    if p0.shape != p1.shape:
        return dict(ok=False, why=f"shape {p0.shape} vs {p1.shape}")
    eq = float(np.mean(p0 == p1))
    return dict(ok=True, rel_l2=rel_l2(p1, p0), equal_fraction=eq,
                max_abs=float(np.max(np.abs(p1 - p0))), ref_max=float(np.max(np.abs(p0))),
                axes_equal=bool(f0 == f1 and np.array_equal(rz0, rz1) and np.array_equal(rr0, rr1)
                                and np.array_equal(sz0, sz1)))


def compare_arr(wd: Path, name: str, *, paired=False, hdf5=False):
    ha, a = parse_arr(wd / f"{name}.arr", paired=paired)
    hb, b = parse_arr(wd / "swift" / f"{name}.arr", paired=paired)
    f32 = lambda v: [struct.unpack("<f", struct.pack("<f", x))[0] for x in v]  # noqa: E731
    same = (ha["freq"] == hb["freq"] and all(f32(ha[k]) == f32(hb[k]) for k in ("sd", "rd", "rr")))
    if not same:
        return dict(ok=False, why="ARR headers differ", bellhop=ha, swift=hb)
    result = compare_arr_cells(a, b, ha["freq"])
    if hdf5:
        hdf5_cells = read_arr_hdf5(wd / "swift" / f"{name}.h5", hb, paired)
        result["hdf5"] = compare_arr_cells(b, hdf5_cells, hb["freq"], ordered=True)
    return result


def compare_arr_cells(a, b, freq, *, ordered=False):
    if len(a) != len(b):
        return dict(ok=False, why=f"ARR cell count {len(a)} vs {len(b)}")
    omega = 2 * math.pi * freq
    cnt_mismatch = sum(1 for x, y in zip(a, b) if len(x) != len(y))
    na = sum(len(x) for x in a)
    nb = sum(len(y) for y in b)
    if cnt_mismatch:
        return dict(ok=False, why=f"{cnt_mismatch} cells with different arrival counts",
                    count_mismatch_cells=cnt_mismatch, n_bellhop=na, n_swift=nb)
    # Effective coefficients with BELLHOP complex delay folded into amplitude.
    ca, cb, dt, ang, bnc = [], [], 0.0, 0.0, 0
    def by_delay(row):
        return row[2], row[4]

    for x, y in zip(a, b):
        if not ordered:
            x = sorted(x, key=by_delay)
            y = sorted(y, key=by_delay)
        for r, s in zip(x, y):
            ph = math.radians(r[1])
            amp = r[0] * math.exp(omega * r[3]) if r[3] != 0.0 else r[0]
            ca.append(amp * complex(math.cos(ph), math.sin(ph)))
            ph2 = math.radians(s[1])
            amp2 = s[0] * math.exp(omega * s[3]) if s[3] != 0.0 else s[0]
            cb.append(amp2 * complex(math.cos(ph2), math.sin(ph2)))
            dt = max(dt, abs(r[2] - s[2]) / max(abs(r[2]), 1e-30))
            ang = max(ang, abs(r[4] - s[4]), abs(r[5] - s[5]))
            bnc += int(r[6] != s[6] or r[7] != s[7])
    return dict(ok=True, rel_l2=rel_l2(cb, ca), count_mismatch_cells=cnt_mismatch,
                n_bellhop=na, n_swift=nb, max_delay_rel_err=dt, max_angle_err=ang, bounce_mismatch=bnc)


def read_arr_hdf5(path: Path, header, paired):
    """Read HDF5 cells in the same order as the corresponding 2D ASCII ARR."""
    import numpy as np
    from swift_results import read_hdf5

    products = read_hdf5(path)["products"]
    if len(products) != 1 or products[0]["metadata"].get("product_kind") != "grid_arr":
        raise ValueError(f"{path}: expected one Grid ARR product")
    data = products[0]["datasets"]
    axes = {"source_index": range(len(header["sd"])), "source_depth_m": header["sd"],
            "frequency_hz": [header["freq"]]}
    shape = (len(header["sd"]), 1, len(header["rr"]))
    cell_axes = ["source", "frequency", "receiver"]
    if paired:
        axes.update(receiver_index=range(len(header["rr"])),
                    receiver_range_m=header["rr"], receiver_depth_m=header["rd"])
    else:
        axes.update(range_m=header["rr"], depth_m=header["rd"])
        shape += (len(header["rd"]),)
        cell_axes = ["source", "frequency", "range", "depth"]
    for label, values in axes.items():
        if not np.array_equal(data[f"axes/{label}"]["values"], values):
            raise ValueError(f"{path}: ARR axis {label} differs from Origin")

    for label in ("count", "valid"):
        dataset = data[f"arrivals/{label}"]
        if dataset["values"].shape != shape or dataset["axis_names"] != cell_axes:
            raise ValueError(f"{path}: ARR {label} has the wrong cell layout")
    if not (data["arrivals/valid"]["values"] == 1).all():
        raise ValueError(f"{path}: ARR contains invalid cells")
    offsets = data["arrivals/offsets"]["values"]
    fields = ("amplitude", "phase_rad", "delay_real_s", "source_angle_deg",
              "receiver_angle_deg", "top_bounces", "bottom_bounces", "raw_amplitude")
    columns = []
    for label in fields:
        values = data[f"arrivals/{label}"]["values"]
        if values.shape != (int(offsets[-1]),) or not np.isfinite(values).all():
            raise ValueError(f"{path}: incomplete or non-finite ARR column {label}")
        columns.append(values)
    amp, phase, delay, src, rcv, top, bottom, _ = columns
    # Compare the HDF5 values at the precision and scale used by the origin ARR writer.
    ranges = np.asarray(header["rr"])
    if products[0]["metadata"].get("source_geometry") == "line":
        scale = np.full_like(ranges, 4 * math.sqrt(math.pi))
    else:
        scale = np.divide(1.0, np.sqrt(ranges), out=np.full_like(ranges, 1.0e5), where=ranges != 0)
    correction = scale.astype(np.float32) / scale
    if not paired:
        correction = correction[:, None]
    repeat_counts = data["arrivals/count"]["values"].ravel().astype(np.intp)
    amp_origin = (amp * np.repeat(np.broadcast_to(correction, shape).ravel(), repeat_counts)).astype(np.float32)
    phase_origin = (phase * float(np.float32(180.0 / math.pi))).astype(np.float32)
    rows = np.column_stack((amp_origin, phase_origin, delay, np.zeros_like(delay), src, rcv, top, bottom))
    # BELLHOP ASCII ARR iterates depth before range, while the HDF5 grid axis order is range, depth.
    order = np.arange(math.prod(shape)).reshape(shape)
    if not paired:
        order = order.swapaxes(-1, -2)
    return [rows[int(offsets[i]):int(offsets[i + 1])] for i in order.flat]


def compare_ray(wd: Path, name: str):
    ha, ra = parse_ray(wd / f"{name}.ray")
    hb, rb = parse_ray(wd / "swift" / f"{name}.ray")
    if len(ra) != len(rb):
        return dict(ok=False, why=f"ray count {len(ra)} vs {len(rb)}", rays=len(ra))
    bad, maxd, first = 0, 0.0, None
    for k, (x, y) in enumerate(zip(ra, rb)):
        same = (x[0] == y[0] and x[1:3] == y[1:3] and len(x[3]) == len(y[3]) and x[3] == y[3])
        if not same:
            bad += 1
            if first is None:
                first = k
            if len(x[3]) == len(y[3]):
                for p, q in zip(x[3], y[3]):
                    maxd = max(maxd, abs(p[0] - q[0]), abs(p[1] - q[1]))
    return dict(ok=True, rays=len(ra), rays_not_bitwise=bad, max_point_diff=maxd, first_bad=first,
                bitwise=bad == 0)


def _axis(count_line: str, values_line: str) -> list[float]:
    """Expand a BELLHOP axis: `n` and `v1 v2 ... /` (two values with n > 2 mean a linear sweep)."""
    n = int(count_line.split("!")[0].split()[0])
    vals = [float(v) for v in values_line.split("!")[0].replace("/", " ").replace(",", " ").split()]
    if len(vals) >= n:
        return vals[:n]
    lo, hi = vals[0], vals[-1]
    return [lo + (hi - lo) * i / (n - 1) for i in range(n)] if n > 1 else [lo]


def receiver_grid(env_text: str):
    """Read depth and range axes (metres) and the layout from the run-type block."""
    lines = env_text.splitlines()
    num = r"[-+0-9.eEdD]+"
    idx = None
    for i in range(len(lines) - 3):
        if (re.match(r"^\s*'[RCISAEa][^']*'", lines[i]) and re.match(r"^\s*\d+", lines[i + 1])
                and re.match(rf"^\s*{num}\s+{num}", lines[i + 2]) and re.match(rf"^\s*{num}\s+{num}\s+{num}", lines[i + 3])):
            idx = i
    if idx is None:
        raise ValueError("cannot locate the run-type block")
    depths = _axis(lines[idx - 4], lines[idx - 3])
    ranges = [1000.0 * r for r in _axis(lines[idx - 2], lines[idx - 1])]
    run_type = lines[idx].split("'", 2)[1]
    paired = run_type[4:5] == "I"
    if paired and len(depths) != len(ranges):
        raise ValueError("paired receiver depth and range axes have different sizes")
    if not all(map(math.isfinite, [*depths, *ranges])):
        raise ValueError("non-finite receiver axis")
    return depths, ranges, paired


def receiver_axes(env_text: str):
    return receiver_grid(env_text)[:2]


def crossing_depth(left, right, receiver_range):
    r0, z0 = left
    r1, z1 = right
    if r0 == r1 or not min(r0, r1) <= receiver_range <= max(r0, r1):
        return None
    depth = z0 + (z1 - z0) * ((receiver_range - r0) / (r1 - r0))
    if not math.isfinite(depth):
        raise ValueError("non-finite interpolated eigenray depth")
    return depth


def compare_eigenray(wd: Path, name: str, env_text: str, beam: str, *, hdf5=False):
    """Check SWIFT's eigenray file against the geometry and against BELLHOP's fan-filter rays.

    * every SWIFT ray ends on a segment that crosses a receiver range, within `miss` metres of a receiver depth;
    * (hat, Gaussian) every SWIFT eigenray is covered by a BELLHOP ray within two fan spacings in launch angle;
    * (hat) every BELLHOP ray lies within two fan spacings of an eigenray. Gaussian beams are wide and the
      ray-centered hat omits steep eigenrays that BELLHOP's own fan filter never reports (they are checked
      geometrically instead), so these directions are skipped for them.
    """
    _, ra = parse_ray(wd / f"{name}.ray")
    header, rb = parse_ray(wd / "swift" / f"{name}.ray")
    depths, ranges, paired = receiver_grid(env_text)
    miss, crossed = 0.0, 0
    for _, _, _, pts in rb:
        if len(pts) < 2:
            raise ValueError("eigenray prefix has fewer than two points")
        misses = []
        for r, rr in enumerate(ranges):
            z = crossing_depth(pts[-2], pts[-1], rr)
            if z is not None:
                valid_depths = (depths[r],) if paired else depths
                misses.append(min(abs(z - d) for d in valid_depths))
        if not misses:
            continue
        crossed += 1
        miss = max(miss, min(misses))
    official = sorted(x[0] for x in ra)
    swift = sorted(x[0] for x in rb)
    gaps = [b - a for a, b in zip(official, official[1:]) if b - a > 1e-9]
    spacing = min(gaps) if gaps else None
    near = lambda angles, a: min((abs(x - a) for x in angles), default=math.inf)  # noqa: E731
    swift_to_official = max((near(official, a) for a in swift), default=0.0)
    official_to_swift = max((near(swift, a) for a in official), default=0.0)
    result = dict(ok=True, n_official=len(official), n_swift=len(swift), uncrossed=len(rb) - crossed,
                  max_miss=miss, spacing=spacing, beam=beam,
                  swift_to_official=None if spacing is None else swift_to_official / spacing,
                  official_to_swift=None if spacing is None else official_to_swift / spacing)
    if hdf5:
        sources = int(header[2].split()[2])
        top, bottom = map(float, header[4:6])
        if not all(map(math.isfinite, (top, bottom))):
            raise ValueError("non-finite Origin ray boundary depth")
        result["hdf5"] = check_eigenray_hdf5(wd / "swift" / f"{name}.h5", depths, ranges, paired, sources,
                                             rb, top, bottom)
    return result


def check_eigenray_hdf5(path: Path, depths, ranges, paired, sources, origin_rays, top, bottom):
    import numpy as np
    from swift_results import read_hdf5

    products = read_hdf5(path)["products"]
    if len(products) != sources:
        raise ValueError(f"{path}: expected one eigenray product per source")
    origin = iter(origin_rays)
    hits, max_miss = 0, 0.0
    for source, product in enumerate(products):
        if product["metadata"].get("product_kind") != "eigenrays":
            raise ValueError(f"{path}: expected an eigenray product")
        data = product["datasets"]

        def vector(name, dtype):
            values = data[name]["values"]
            if values.ndim != 1 or values.dtype != np.dtype(dtype) or not np.isfinite(values).all():
                raise ValueError(f"{path}: invalid eigenray column {name}")
            return values

        offsets = vector("rays/point_offsets", "<u8")
        r, z = (vector(f"rays/{name}", "<f8") for name in ("r_m", "z_m"))
        angles = vector("rays/launch_angle_rad", "<f8")
        n_rays = len(angles)
        if (offsets.shape != (n_rays + 1,) or offsets[0] != 0 or offsets[-1] != len(r)
                or len(r) != len(z) or (offsets[1:] <= offsets[:-1]).any()):
            raise ValueError(f"{path}: invalid eigenray point offsets")
        for name, expected in (("ray_index", np.arange(n_rays)), ("source_index", np.full(n_rays, source)),
                               ("frequency_index", np.zeros(n_rays, dtype=np.uint64))):
            if not np.array_equal(vector(f"rays/{name}", "<u8"), expected):
                raise ValueError(f"{path}: invalid eigenray {name}")
        hit_columns = [vector(f"eigenrays/{name}", "<u8") for name in (
            "ray_index", "receiver_range_index", "receiver_depth_index", "prefix_point_count")]
        n_hits = len(hit_columns[0])
        if any(len(column) != n_hits for column in hit_columns):
            raise ValueError(f"{path}: eigenray hit columns have different lengths")

        for ray_id, ri, di, prefix_count in zip(*(column.tolist() for column in hit_columns)):
            label = f"{path}: eigenray hit {hits}"
            if ray_id >= n_rays or ri >= len(ranges) or di >= (1 if paired else len(depths)):
                raise ValueError(f"{label} has an invalid ray or receiver index")
            begin, ray_end = int(offsets[ray_id]), int(offsets[ray_id + 1])
            end = begin + prefix_count
            if prefix_count < 2 or end > ray_end:
                raise ValueError(f"{label} has an invalid prefix point count")
            z_hit = crossing_depth((r[end - 2], z[end - 2]), (r[end - 1], z[end - 1]), ranges[ri])
            if z_hit is None:
                raise ValueError(f"{label} prefix does not cross indexed receiver range")
            miss = abs(z_hit - depths[ri if paired else di])
            if miss > GATE_EIGENRAY_MISS_M:
                raise ValueError(f"{label} misses indexed receiver depth by {miss:.3e} m")

            origin_ray = next(origin, None)
            if origin_ray is None:
                raise ValueError(f"{label} has no corresponding Origin ray")
            angle, _, _, points = origin_ray
            points_hdf5 = np.column_stack((r[begin:end], z[begin:end]))
            if (not math.isclose(math.degrees(angles[ray_id]), angle, rel_tol=1e-15)
                    or not origin_prefix_matches(points_hdf5, points, top, bottom)):
                raise ValueError(f"{label} prefix differs from corresponding Origin ray")
            hits += 1
            max_miss = max(max_miss, miss)
    if hits != len(origin_rays):
        raise ValueError(f"{path}: HDF5 hit count {hits} differs from Origin ray count {len(origin_rays)}")
    return dict(hits=hits, max_miss=max_miss)


def origin_prefix_matches(prefix, origin, top, bottom):
    import numpy as np

    # Mirror prepareRayPrefix in src/grid/ray_prefix_writer.cpp.
    stride = max(len(prefix) // 500_000, 1)
    if stride > 1:
        indices = np.arange(1, len(prefix) + 1)
        depth = prefix[:, 1]
        near_boundary = np.minimum(bottom - depth, depth - top) < 0.2
        retain = (indices % stride == 0) | near_boundary
        retain[[0, -1]] = True
        prefix = prefix[retain]
    return np.array_equal(prefix, origin)


# ----------------------------------------------------------------- gates ----
# Acceptance gates (never relaxed to fit a result): binary32-level agreement.
GATE_TL_REL_L2 = 1.0e-7
GATE_ARR_REL_L2 = 1.0e-7
GATE_ARR_DELAY_REL = 1.0e-7
# Eigenray gates: the traced ray may overshoot a reflection by up to 1e-3 of a step, which moves the
# crossing depth by about 1e-3 m; coverage is in fan spacings of launch angle.
GATE_EIGENRAY_MISS_M = 1.0e-2
GATE_EIGENRAY_COVER_SPACINGS = 2.0


def gate_result(res: dict) -> list[str]:
    """Return the list of gate violations for one case result (empty = pass)."""
    if res["status"] != "compared":
        detail = res.get("error") or res.get("swift", {}).get("stderr", "")[-160:]
        return [f"status {res['status']}: {detail}"]
    c, mode, bad = res["cmp"], res["mode"], []
    if c.get("ok") is not True:
        return [f"comparison not ok: {c.get('why')}"]
    if mode in "CIS":
        if c["axes_equal"] is not True:
            bad.append("frequency, receiver or source axes differ")
        if not 0 <= c["rel_l2"] <= GATE_TL_REL_L2:
            bad.append(f"TL rel_l2 {c['rel_l2']:.3e} > {GATE_TL_REL_L2:.0e}")
    elif mode == "A":
        if c["count_mismatch_cells"]:
            bad.append(f"{c['count_mismatch_cells']} cells with different arrival counts")
        if c["n_bellhop"] != c["n_swift"] or c["n_bellhop"] < 0:
            bad.append("inconsistent ARR totals")
        if c["bounce_mismatch"]:
            bad.append(f"{c['bounce_mismatch']} arrivals with different bounce counts")
        if not 0 <= c["rel_l2"] <= GATE_ARR_REL_L2:
            bad.append(f"ARR rel_l2 {c['rel_l2']:.3e} > {GATE_ARR_REL_L2:.0e}")
        if not 0 <= c["max_delay_rel_err"] <= GATE_ARR_DELAY_REL:
            bad.append(f"ARR delay rel err {c['max_delay_rel_err']:.3e}")
        if not math.isfinite(c["max_angle_err"]):
            bad.append("non-finite ARR angle error")
        if "hdf5" in c:
            bad.extend(f"HDF5 ARR: {reason}" for reason in gate_result(dict(res, cmp=c["hdf5"])))
    elif mode == "E":
        if c["uncrossed"]:
            bad.append(f"{c['uncrossed']} eigenrays do not cross a receiver range on their last segment")
        if not 0 <= c["max_miss"] <= GATE_EIGENRAY_MISS_M:
            bad.append(f"eigenray miss {c['max_miss']:.3e} m > {GATE_EIGENRAY_MISS_M:g} m")
        if c["n_swift"] == 0 and c["n_official"] > 0:
            bad.append("BELLHOP reports rays but SWIFT found no eigenray")
        if "hdf5" in c:
            hdf5 = c["hdf5"]
            if hdf5["hits"] != c["n_swift"] or not 0 <= hdf5["max_miss"] <= GATE_EIGENRAY_MISS_M:
                bad.append("HDF5 E hits or maximum miss do not satisfy the geometry gate")
        if c["spacing"] is not None:
            if c["beam"] in ("hat", "gaussian") and not 0 <= c["swift_to_official"] <= GATE_EIGENRAY_COVER_SPACINGS:
                bad.append(f"an eigenray lies {c['swift_to_official']:.2f} spacings from any BELLHOP ray")
            if c["beam"] == "hat" and not 0 <= c["official_to_swift"] <= GATE_EIGENRAY_COVER_SPACINGS:
                bad.append(f"a BELLHOP ray lies {c['official_to_swift']:.2f} spacings from any eigenray")
    else:
        if c.get("bitwise") is not True or c["rays_not_bitwise"] != 0:
            bad.append(f"{c.get('rays_not_bitwise')} rays not bitwise equal ({c.get('why', '')})")
    return bad


# ---------------------------------------------------------------- cases ----



class OfficialEnv:
    """An env file taken verbatim from the official test tree (optionally retargeted)."""

    def __init__(self, path: Path, run: str | None = None, cerv: str | None = None, nbeams: int | None = None):
        self.path, self.run, self.cerv, self.nbeams = Path(path), run, cerv, nbeams
        self.sidecars = {}
        for f in self.path.parent.glob(self.path.stem + ".*"):
            if f.suffix not in (".env", ".shd", ".arr", ".ray", ".prt", ".flp", ".m"):
                self.sidecars[f.suffix] = f.read_text()

    def text(self, name: str) -> str:
        t = self.path.read_text()
        if self.run is None and self.nbeams is None:
            return t
        lines = t.splitlines()
        num = r"[-+0-9.eEdD]+"
        idx = None
        for i in range(len(lines) - 3):
            if (re.match(r"^\s*'[RCISAEa][^']*'", lines[i]) and re.match(r"^\s*\d+", lines[i + 1])
                    and re.match(rf"^\s*{num}\s+{num}", lines[i + 2]) and re.match(rf"^\s*{num}\s+{num}\s+{num}", lines[i + 3])):
                idx = i
        if idx is None:
            raise ValueError(f"{self.path}: cannot locate run-type block")
        if self.run is not None:
            lines[idx] = f"'{self.run}'"
        if self.nbeams is not None:
            lines[idx + 1] = f"{self.nbeams}"
        head = lines[:idx + 4]
        if self.cerv:
            head += self.cerv.split("|")
        return "\n".join(head) + "\n"


def compare_case(case, out: Path, *, hdf5=False, res=None):
    wd = out / case.name
    if res is None:
        res = dict(name=case.name, mode=case.mode, beam=case.beam, env=case.group)
    mode = case.mode
    if mode == "?":
        for ext, kind in ((".shd", "C"), (".arr", "A"), (".ray", "R")):
            if (wd / (case.name + ext)).exists():
                mode = res["mode"] = kind
                break
    try:
        if mode in "CIS":
            res["cmp"] = compare_tl(wd, case.name)
        elif mode == "A":
            _, _, paired = receiver_grid((wd / f"{case.name}.env").read_text())
            res["cmp"] = compare_arr(wd, case.name, paired=paired, hdf5=hdf5)
        elif mode == "E":
            res["cmp"] = compare_eigenray(wd, case.name, (wd / f"{case.name}.env").read_text(), case.beam, hdf5=hdf5)
        else:
            res["cmp"] = compare_ray(wd, case.name)
        res["status"] = "compared"
    except Exception as exc:  # report, never hide
        res["status"] = "compare-error"
        res["error"] = repr(exc)
    return res


def run_case(case, out: Path, bellhop: Path, swift: Path, *, hdf5=False):
    wd = out / case.name
    if wd.exists():
        shutil.rmtree(wd)
    _clean_env(None, wd, case.name, case.env.text(case.name), dict(case.env.sidecars))
    res = dict(name=case.name, mode=case.mode, beam=case.beam, env=case.group)
    res["bellhop"] = run_bellhop(bellhop, wd, case.name)
    res["swift"] = run_swift(swift, wd, case.name, hdf5=hdf5 and case.mode in "AE")
    if res["bellhop"]["returncode"] != 0:
        res["status"] = "bellhop-fail"
        return res
    if not any((wd / (case.name + ext)).exists() for ext in (".shd", ".arr", ".ray")):
        res["status"] = "bellhop-no-output"   # not a BELLHOP-run input (e.g. Kraken file)
        return res
    if res["swift"]["returncode"] != 0:
        res["status"] = "swift-reject"
        return res
    return compare_case(case, out, hdf5=hdf5, res=res)


# ------------------------------------------------------ reuse == nonreuse ----

REUSE_STRATEGIES = (("serial", ["--execution-mode", "reuse", "--reuse-parallelism", "serial"]),
                    ("frequency", ["--execution-mode", "reuse", "--reuse-parallelism", "frequency", "--reuse-workers", "2"]),
                    ("range", ["--execution-mode", "reuse", "--reuse-parallelism", "range", "--reuse-workers", "2"]))


def _hdf5_arrays(path: Path):
    """Return every numeric dataset of the first product as {path: ndarray}."""
    import h5py
    out = {}
    with h5py.File(path, "r") as f:
        prod = f["products/p000000"]

        def visit(name, obj):
            if isinstance(obj, h5py.Dataset) and obj.dtype.kind in "fiu" and not name.startswith("diagnostics"):
                out[name] = obj[...]
        prod.visititems(visit)
    return out


def arrays_equal(a: dict, b: dict):
    bad = []
    if set(a) != set(b):
        bad.append(f"dataset sets differ: {sorted(set(a) ^ set(b))[:4]}")
    bad.extend(k for k in sorted(set(a) & set(b)) if not bitwise_equal(a[k], b[k]))
    return bad


def run_reuse_equality(case, out: Path, swift: Path, freqs=(80.0, 100.0, 125.0)) -> dict:
    """Solve the same multi-frequency case non-reuse and with every reuse strategy; arrays must be bit-identical."""
    wd = out / ("reuse_" + case.name)
    if wd.exists():
        shutil.rmtree(wd)
    _clean_env(None, wd, case.name, case.env.text(case.name), dict(case.env.sidecars))
    res = dict(name="reuse_" + case.name, mode=case.mode, beam=case.beam, env=case.group, strategies={})
    ref = None
    for label, extra in (("nonreuse", []), *REUSE_STRATEGIES):
        ini = wd / f"{label}.ini"
        ini.write_text(f"[inputs]\nenv = {case.name}.env\n[acoustic]\nfrequencies-hz = {','.join(map(str, freqs))}\n"
                       f"[products]\noutput = {label}\noutput-format = hdf5\n")
        r = subprocess.run([str(swift), "--config", str(ini), "--workers", "2", *extra], cwd=wd,
                           capture_output=True, text=True, timeout=TIMEOUT)
        if r.returncode != 0:
            res["strategies"][label] = dict(status="reject", why=(r.stderr.strip().splitlines() or [""])[-1][:200])
            continue
        arrays = _hdf5_arrays(wd / f"{label}.h5")
        if label == "nonreuse":
            ref = arrays
            res["strategies"][label] = dict(status="ok", datasets=len(arrays))
            continue
        bad = arrays_equal(ref, arrays) if ref is not None else ["nonreuse reference missing"]
        res["strategies"][label] = dict(status="DIFFERENT", why=", ".join(bad)) if bad else dict(status="equal")
    return res


def reuse_gate(res: dict) -> list[str]:
    bad = []
    for label, r in res["strategies"].items():
        if label != "nonreuse" and r["status"] not in ("equal",):
            bad.append(f"{label}: {r['status']} {r.get('why', '')}")
    if res["strategies"].get("nonreuse", {}).get("status") != "ok":
        bad.append("nonreuse reference failed: " + res["strategies"].get("nonreuse", {}).get("why", ""))
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "run", "compare", "check", "reuse"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--select", default=".")
    ap.add_argument("--bellhop", type=Path, default=DEFAULT_BELLHOP)
    ap.add_argument("--swift", type=Path, default=DEFAULT_SWIFT)
    ap.add_argument("--gate", action="store_true", help="run, compare: apply the gates afterwards")
    ap.add_argument("--hdf5", action="store_true", help="run, compare: also check SWIFT HDF5 E and A products")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args(argv)
    a.bellhop, a.swift = a.bellhop.resolve(), a.swift.resolve()
    a.out = a.out.resolve() if a.out else None
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bellhop_parity_cases import build_cases
    cases = [c for c in build_cases() if re.search(a.select, c.name)]
    if a.select.startswith("^sw_"):
        from bellhop_parity_cases import sweep_cases
        cases = [c for c in sweep_cases() if re.search(a.select, c.name)]
    if a.cmd == "list":
        for c in cases:
            print(c.name)
        return 0
    if a.cmd in ("run", "compare"):
        if a.out is None:
            ap.error("--out required")
        if not cases:
            ap.error("no matching cases")
        a.out.mkdir(parents=True, exist_ok=True)
        results = []
        with cf.ThreadPoolExecutor(a.jobs) as pool:
            if a.cmd == "run":
                futs = [pool.submit(run_case, c, a.out, a.bellhop, a.swift, hdf5=a.hdf5) for c in cases]
            else:
                futs = [pool.submit(compare_case, c, a.out, hdf5=a.hdf5) for c in cases]
            for f in cf.as_completed(futs):
                r = f.result()
                results.append(r)
                cmp = r.get("cmp", {})
                print(f"{r['name']:48s} {r['status']:13s} "
                      f"{cmp.get('rel_l2', cmp.get('max_miss', ''))!s:24.24s} {cmp.get('rays_not_bitwise', '')}", flush=True)
        results.sort(key=lambda r: r["name"])
        (a.out / "results.json").write_text(json.dumps(results, indent=1))
        if a.gate:
            return main(["check", "--out", str(a.out), "--select", a.select])
        return 0
    if a.cmd == "reuse":
        a.out.mkdir(parents=True, exist_ok=True)
        results, failures = [], 0
        with cf.ThreadPoolExecutor(a.jobs) as pool:
            futs = [pool.submit(run_reuse_equality, c, a.out, a.swift) for c in cases if c.mode in "CISA"]
            for f in cf.as_completed(futs):
                r = f.result()
                results.append(r)
                bad = reuse_gate(r)
                failures += bool(bad)
                print(f"{r['name']:44s} " + ("EQUAL" if not bad else "FAIL " + "; ".join(bad)), flush=True)
        (a.out / "reuse_results.json").write_text(json.dumps(sorted(results, key=lambda r: r["name"]), indent=1))
        print(f"{len(results) - failures}/{len(results)} reuse comparisons are bitwise equal")
        return 1 if failures else 0
    if a.cmd == "check":
        results = json.loads((a.out / "results.json").read_text())
        failures = 0
        for r in results:
            if not re.search(a.select, r["name"]):
                continue
            bad = gate_result(r)
            if bad:
                failures += 1
                print(f"FAIL {r['name']}: " + "; ".join(bad))
        print(f"{len(results) - failures}/{len(results)} cases pass the parity gates")
        return 1 if failures else 0
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.exit(main())
