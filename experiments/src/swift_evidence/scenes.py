"""Scenes: Acoustics Toolbox environments rewritten for the fixed experiment settings.

A consistency scene is an official ``tests/`` environment taken verbatim except for the frequency,
the beam count, the run string and (optionally) a thinned receiver lattice. The same rewritten file is
given to BELLHOP, ``swift_ray_grid`` and ``swift_ray_batch``. Performance scenes are generated.

BELLHOP environment records (one per line, ``!`` starts a comment) that matter here::

    'title'
    frequency
    ...                         medium / SSP / bottom records
    NSD   / source depths /     count record, then a value record ending in '/' when interpolated
    NRD   / receiver depths /
    NR    / receiver ranges (km) /
    'RUN'                       run string: mode, beam letter, ...
    NBEAMS
    alpha1 alphaN /
    step  zbox  rbox
"""
from __future__ import annotations

import math
import random
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

NUMBER = r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][-+]?\d+)?'
IGNORED_SIDECARS = {'.env', '.shd', '.arr', '.ray', '.prt', '.flp', '.m', '.h5', '.log', '.ini'}


class SceneError(ValueError):
    """The environment cannot be rewritten as requested; screening reports the reason."""


def f32(x: float) -> float:
    """Nearest binary32 value (BELLHOP stores receiver depths as REAL*4)."""
    return struct.unpack('<f', struct.pack('<f', x))[0]


@dataclass
class Record:
    line: int          # index into the original line list
    text: str          # content without comment, stripped


@dataclass
class ListBlock:
    count_record: int  # index into records
    value_records: list[int]
    count: int
    values: list[float]
    interpolated: bool     # the value list ended with '/'

    def expand(self) -> list[float]:
        if self.interpolated and len(self.values) < self.count:
            if len(self.values) == 1:
                return [self.values[0]] * self.count
            a, b = self.values[0], self.values[-1]
            if self.count == 1:
                return [a]
            return [a + (b - a) * i / (self.count - 1) for i in range(self.count)]
        return list(self.values[:self.count])


@dataclass
class EnvDoc:
    lines: list[str]
    records: list[Record]
    run_record: int
    sources: ListBlock
    depths: ListBlock
    ranges: ListBlock         # kilometres
    ssp: list[tuple[float, float]] = field(default_factory=list)


def _records(lines: list[str]) -> list[Record]:
    out = []
    for i, line in enumerate(lines):
        text = line.split('!', 1)[0].strip()
        if text:
            out.append(Record(i, text))
    return out


def _take_list(records: list[Record], end: int) -> ListBlock:
    """Parse the count record and value records that end just before ``records[end]``."""
    value_idx: list[int] = []
    for j in range(end - 1, -1, -1):
        text = records[j].text
        lone_integer = re.fullmatch(r'\d+', text) is not None
        if lone_integer and value_idx:
            n = int(text)
            values = [float(t.replace('d', 'e').replace('D', 'e'))
                      for k in reversed(value_idx) for t in records[k].text.replace('/', ' ').split()]
            slash = '/' in records[value_idx[0]].text
            if (slash and 1 <= len(values) <= n) or (not slash and len(values) == n):
                return ListBlock(j, list(reversed(value_idx)), n, values, slash)
        value_idx.append(j)
        if len(value_idx) > 400:
            break
    raise SceneError('cannot locate a count/value list before the run record')


def parse_env(text: str) -> EnvDoc:
    lines = text.splitlines()
    records = _records(lines)
    run = None
    for i in range(len(records) - 3):
        if (re.match(r"^'[RCISAEa][^']*'", records[i].text) and re.match(r'^\d+', records[i + 1].text)
                and re.match(rf'^{NUMBER}\s+{NUMBER}', records[i + 2].text)
                and re.match(rf'^{NUMBER}\s+{NUMBER}\s+{NUMBER}', records[i + 3].text)):
            run = i
    if run is None:
        raise SceneError('cannot locate the run-type block')
    ranges = _take_list(records, run)
    depths = _take_list(records, ranges.count_record)
    sources = _take_list(records, depths.count_record)
    return EnvDoc(lines, records, run, sources, depths, ranges, _ssp_table(records, sources.count_record))


def _ssp_table(records: list[Record], stop: int) -> list[tuple[float, float]]:
    """(z, c) rows of the first medium, read from the records just after the SSP header; best effort."""
    table = []
    for rec in records[3:stop]:
        parts = rec.text.replace('/', ' ').split()
        if len(parts) >= 2 and all(re.fullmatch(NUMBER, p) for p in parts[:2]):
            table.append((float(parts[0].replace('d', 'e')), float(parts[1].replace('d', 'e'))))
    return table


def sound_speed_at(doc: EnvDoc, depth_m: float) -> float:
    """Linear interpolation of the first SSP rows; 1500 m/s when the table cannot be read."""
    rows = [r for r in doc.ssp if r[1] > 100.0]
    if len(rows) < 1:
        return 1500.0
    rows.sort()
    if depth_m <= rows[0][0]:
        return rows[0][1]
    for (z0, c0), (z1, c1) in zip(rows, rows[1:]):
        if depth_m <= z1 and z1 > z0:
            return c0 + (c1 - c0) * (depth_m - z0) / (z1 - z0)
    return rows[-1][1]


def _list_lines(values: list[float]) -> list[str]:
    return [str(len(values)), ' '.join(format(v, '.17g') for v in values) + ' /']


def thinned(values: list[float], keep: int) -> list[float]:
    """At most ``keep`` values by constant-stride decimation from the first one, so an equally spaced axis
    stays equally spaced (``reuse + range`` in Grid needs a regular range grid)."""
    if keep < 1:
        raise SceneError('receiver thinning needs keep >= 1')
    if len(values) <= keep:
        return list(values)
    if keep == 1:
        return [values[0]]
    stride = -(-(len(values) - 1) // (keep - 1))
    return list(values[::stride])


def render(doc: EnvDoc, *, frequency: float, beams: int, mode: str, beam_letter: str,
           ranges_km: list[float] | None = None, depths_m: list[float] | None = None,
           sources_m: list[float] | None = None, title: str | None = None,
           box_range_km: float | None = None) -> str:
    """The environment with the frequency, beam count, run string and optional receiver axes replaced.

    ``box_range_km`` replaces the third value (RBOX) of the step/box record, for scenes truncated in range."""
    lines = list(doc.lines)
    edits: list[tuple[int, int, list[str]]] = []          # (first line, last line inclusive, new lines)
    rec = doc.records
    if title is not None:
        edits.append((rec[0].line, rec[0].line, [f"'{title}'"]))
    edits.append((rec[1].line, rec[1].line, [format(frequency, '.17g')]))
    run_text = rec[doc.run_record].text
    old = re.match(r"^'([^']*)'", run_text).group(1)
    tail = old[2:] if len(old) > 2 else ''
    edits.append((rec[doc.run_record].line, rec[doc.run_record].line, [f"'{mode}{beam_letter}{tail}'"]))
    edits.append((rec[doc.run_record + 1].line, rec[doc.run_record + 1].line, [str(beams)]))
    if box_range_km is not None:
        step, zbox = rec[doc.run_record + 3].text.split()[:2]
        edits.append((rec[doc.run_record + 3].line, rec[doc.run_record + 3].line,
                      [f'{step} {zbox} {format(box_range_km, ".17g")}']))
    for block, new in ((doc.ranges, ranges_km), (doc.depths, depths_m), (doc.sources, sources_m)):
        if new is not None:
            edits.append((rec[block.count_record].line, rec[block.value_records[-1]].line, _list_lines(new)))
    for first, last, new in sorted(edits, key=lambda e: -e[0]):
        lines[first:last + 1] = new
    return '\n'.join(lines) + '\n'


def sidecars(env_path: Path) -> dict[str, bytes]:
    """Files named like the environment (``stem.bty``, ``stem.ssp`` ...), keyed by suffix."""
    out = {}
    for path in env_path.parent.glob(env_path.stem + '.*'):
        if path.suffix not in IGNORED_SIDECARS:
            out[path.suffix] = path.read_bytes()
    return out


@dataclass
class Scene:
    """A rewritable scene. ``doc`` is None for generated scenes (``generator`` builds the text)."""
    scene_id: str
    kind: str                                   # 'official' | 'generated'
    doc: EnvDoc | None = None
    side: dict[str, bytes] = field(default_factory=dict)
    params: dict = field(default_factory=dict)

    # ---- geometry used by the ray-count rule and the Batch layout ----
    def source_depths(self) -> list[float]:
        return [f32(z) for z in self.doc.sources.expand()] if self.doc else [f32(z) for z in self.params['sources_m']]

    def ranges_km(self) -> list[float]:
        return self.doc.ranges.expand() if self.doc else self.params['ranges_km']

    def depths_m(self) -> list[float]:
        return self.doc.depths.expand() if self.doc else self.params['depths_m']

    def range_limit_km(self) -> float | None:
        return self.params.get('max_range_km') if self.doc else None

    def r_max_m(self) -> float:
        limit = self.range_limit_km()
        ranges = [r for r in self.ranges_km() if limit is None or r <= limit + 1e-12]
        return 1000.0 * max(ranges)

    def c0(self) -> float:
        if self.doc is None:
            return float(self.params.get('c0', 1500.0))
        return sound_speed_at(self.doc, self.source_depths()[0])

    def env_text(self, *, frequency: float, beams: int, mode: str, beam: str,
                 ranges_km=None, depths_m=None, sources_m=None, title: str | None = None) -> str:
        from .config import BEAMS
        letter = BEAMS[beam]
        if self.doc is not None:
            limit = self.range_limit_km()
            return render(self.doc, frequency=frequency, beams=beams, mode=mode, beam_letter=letter,
                          ranges_km=ranges_km, depths_m=depths_m, sources_m=sources_m, title=title,
                          box_range_km=None if limit is None else round(1.05 * limit, 6))
        return generated_env(self.params, frequency=frequency, beams=beams, mode=mode, beam_letter=letter,
                             ranges_km=ranges_km or self.ranges_km(), depths_m=depths_m or self.depths_m(),
                             sources_m=sources_m or self.params['sources_m'])


def official_scene(scene_id: str, tests_dir: Path, source: str, *, max_ranges: int | None = None,
                   max_depths: int | None = None, max_range_km: float | None = None) -> Scene:
    path = tests_dir / source
    if not path.is_file():
        raise SceneError(f'missing official environment {path}')
    doc = parse_env(path.read_text(errors='replace'))
    scene = Scene(scene_id, 'official', doc, sidecars(path), {'source': source,
                  'max_ranges': max_ranges, 'max_depths': max_depths,
                                                   'max_range_km': max_range_km})
    return scene


def lattice(scene: Scene) -> tuple[list[float], list[float]]:
    """Receiver (ranges_km, depths_m) after the scene's thinning limits."""
    rr, rd = scene.ranges_km(), scene.depths_m()
    if scene.range_limit_km() is not None:
        rr = [r for r in rr if r <= scene.range_limit_km() + 1e-12]
    if scene.params.get('max_ranges'):
        rr = thinned(rr, scene.params['max_ranges'])
    if scene.params.get('max_depths'):
        rd = thinned(rd, scene.params['max_depths'])
    return rr, rd


def generated_env(p: dict, *, frequency: float, beams: int, mode: str, beam_letter: str,
                  ranges_km: list[float], depths_m: list[float], sources_m: list[float]) -> str:
    """Environment text for generated (performance) scenes.

    ``p['ssp']`` is a list of (z, c); ``p['bottom']`` is 'cp rho alpha' of an acousto-elastic half-space.
    ``p.get('ssp_opt', 'CVW')`` sets the top option string: default 'CVW' is lossless C-linear water column
    (no attenuation columns in the SSP table), while 'CVWT' enables Thorp volume attenuation
    (``waterColumnLossless = false`` in SWIFT_Ray) alongside a half-space bottom 'A'.
    """
    depth = p['water_depth_m']
    ssp_opt = p.get('ssp_opt', 'CVW')
    lines = [f"'{p['title']}'", format(frequency, '.17g'), '1', f"'{ssp_opt}'", f'0 0.0 {depth:g}']
    lines += [f'{z:g} {c:.6f} /' for z, c in p['ssp']]
    cp, rho, alpha = p['bottom']
    lines += ["'A' 0.0", f'{depth:g} {cp:g} 0.0 {rho:g} {alpha:g} 0.0 /']
    lines += _list_lines([f32(z) for z in sources_m])
    lines += _list_lines([f32(z) for z in depths_m])
    lines += _list_lines(ranges_km)
    lines += [f"'{mode}{beam_letter}'", str(beams), f"{p['angle_min_deg']:g} {p['angle_max_deg']:g} /",
              f"{p['step_m']:g} {p['box_depth_m']:g} {p['box_range_km']:g}"]
    return '\n'.join(lines) + '\n'


def munk_ssp(depth_m: float = 5000.0, step: float = 250.0) -> list[tuple[float, float]]:
    import math
    rows = []
    z = 0.0
    while z <= depth_m + 1e-9:
        eta = 2.0 * (z - 1300.0) / 1300.0
        rows.append((z, 1500.0 * (1.0 + 0.00737 * (eta + math.exp(-eta) - 1.0))))
        z += step
    return rows


def generated_scene(scene_id: str, params: dict) -> Scene:
    p = dict(params)
    if p.get('profile') == 'munk':
        p['ssp'] = munk_ssp(p['water_depth_m'])
    elif 'ssp' not in p:
        raise SceneError(f'scene {scene_id}: generated scenes need an ssp table or profile = "munk"')
    p['ssp'] = [tuple(row) for row in p['ssp']]
    for key in ('title', 'water_depth_m', 'bottom', 'sources_m', 'ranges_km', 'depths_m', 'angle_min_deg',
                'angle_max_deg', 'step_m', 'box_depth_m', 'box_range_km'):
        if key not in p:
            raise SceneError(f'scene {scene_id}: missing {key}')
    return Scene(scene_id, 'generated', None, {}, p)


def write_env(directory: Path, stem: str, text: str, side: dict[str, bytes]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{stem}.env'
    path.write_text(text)
    for suffix, body in side.items():
        (directory / f'{stem}{suffix}').write_bytes(body)
    return path


# ------------------------------------------------------------------ target tracks ----


def sail_points(first_range_m: int, step_m: int, count: int, depth_m: float) -> list[tuple[int, float]]:
    """Equal-depth, equally spaced ranges (a target under way); integer metres keep the official and
    Batch coordinates identical in binary64."""
    if step_m < 1 or first_range_m < 1:
        raise SceneError('sail track needs a positive integer start and step in metres')
    return [(first_range_m + j * step_m, f32(depth_m)) for j in range(count)]


def dive_points(range_m: int, first_depth_m: float, step_m: float, count: int) -> list[tuple[int, float]]:
    """Equal-range, equally spaced depths (a target diving); the step must be a binary32-exact value
    so that every depth is exactly representable (a multiple of 1/16 m is)."""
    if f32(step_m) != step_m or f32(first_depth_m) != first_depth_m:
        raise SceneError('dive track needs binary32-exact start depth and step')
    return [(range_m, f32(first_depth_m + j * step_m)) for j in range(count)]


def patrol_points(r_a_m: float, r_b_m: float, amplitude_m: float, count: int, depth_m: float, *,
                  cycles: int = 2) -> list[tuple[float, float]]:
    """Constant-depth 3-leg continuous trajectory (loiter A -> linear transit -> loiter B)."""
    if count < 3 or cycles < 1 or amplitude_m < 0 or min(r_a_m, r_b_m) - amplitude_m <= 0:
        raise SceneError('patrol track needs count >= 3, cycles >= 1, amplitude >= 0 and positive ranges')
    leg1 = max(1, count // 3)
    leg2 = max(1, count // 3)
    leg3 = count - leg1 - leg2
    raw: list[float] = []
    for i in range(leg1):
        phase = 2.0 * cycles * math.pi * i / max(1, leg1)
        raw.append(round(r_a_m + amplitude_m * math.sin(phase), 3))
    for i in range(leg2):
        frac = i / max(1, leg2 - 1)
        raw.append(round(r_a_m + (r_b_m - r_a_m) * frac, 3))
    for i in range(leg3):
        phase = 2.0 * cycles * math.pi * i / max(1, leg3)
        raw.append(round(r_b_m + amplitude_m * math.sin(phase), 3))
    z = f32(depth_m)
    return [(r, z) for r in raw]


def scattered_1d_points(start_range_m: int, end_range_m: int, batch_points: int, batch_count: int, depth_m: float, *,
                        seed: int = 20260929) -> list[tuple[int, float]]:
    """Constant-depth non-continuous queries: per-batch unique integer ranges drawn without replacement across
    ``[start_range_m, end_range_m]``."""
    if start_range_m < 1 or end_range_m < start_range_m or batch_points < 1 or batch_count < 1:
        raise SceneError('scattered-1d track needs positive range bounds, batch_points and batch_count')
    if end_range_m - start_range_m + 1 < batch_points:
        raise SceneError('scattered-1d range window is smaller than batch_points')
    rng = random.Random(seed)
    z = f32(depth_m)
    out: list[tuple[int, float]] = []
    for _ in range(batch_count):
        chosen = rng.sample(range(start_range_m, end_range_m + 1), batch_points)
        out.extend((r, z) for r in chosen)
    return out


def scattered_2d_points(start_range_m: int, end_range_m: int, start_depth_m: float, end_depth_m: float, count: int, *,
                        seed: int = 20260929) -> list[tuple[int, float]]:
    """General 2D random multi-target queries across range and depth, with binary32-rounded depths."""
    if start_range_m < 1 or end_range_m < start_range_m or not (0 < start_depth_m < end_depth_m) or count < 1:
        raise SceneError('scattered-2d track needs positive range/depth bounds and count >= 1')
    rng = random.Random(seed)
    return [(rng.randint(start_range_m, end_range_m), f32(rng.uniform(start_depth_m, end_depth_m)))
            for _ in range(count)]


def centered_bounce_points(start_range_m: float, end_range_m: float, speed_m_s: float, dt_s: float, count: int,
                           depth_m: float) -> list[tuple[float, float]]:
    """Constant-depth symmetric centered-bounce trajectory on ``[start_range_m, end_range_m]``.

    Expands symmetrically around ``r_mid = (start_range_m + end_range_m) / 2`` with ``d_j = (j - (count - 1) / 2) * v * dt``
    and odd specular folding at the interval walls, guaranteeing exact ``r_j + r_{count - 1 - j} == 2 * r_mid`` and
    exact mean range ``r_mid`` for every speed and length.
    """
    if not (0 < start_range_m < end_range_m) or not (speed_m_s > 0 and dt_s > 0) or count < 2:
        raise SceneError('centered-bounce track needs 0 < start < end, speed > 0, dt > 0 and count >= 2')
    mid = 0.5 * (start_range_m + end_range_m)
    half = 0.5 * (end_range_m - start_range_m)
    period = 4.0 * half
    z = f32(depth_m)
    out: list[tuple[float, float]] = []
    for j in range(count):
        d = (j - 0.5 * (count - 1)) * speed_m_s * dt_s
        u = (d + half) % period
        offset = (u - half) if u <= 2.0 * half else (3.0 * half - u)
        out.append((round(mid + offset, 6), z))
    return out


def centered_bounce_stats(points: list[tuple[float, float]], start_range_m: float, end_range_m: float,
                          speed_m_s: float, dt_s: float) -> dict:
    """Summary geometry of a centered-bounce trajectory: mean range, observed range span, and wall bounce count
    (exact number of odd multiples of half-width ``L`` strictly inside ``(d_0, d_{T-1})``)."""
    rs = [r for r, _ in points]
    half = 0.5 * (end_range_m - start_range_m)
    d_max = 0.5 * (len(points) - 1) * speed_m_s * dt_s
    # Odd multiples (2k + 1) * L strictly inside (-d_max, +d_max): each positive odd multiple pairs with its negative.
    pos_bounces = 0
    k = 1
    while k * half < d_max - 1e-12:
        pos_bounces += 1
        k += 2
    return {'mean_range_m': sum(rs) / len(rs), 'range_span_m': round(max(rs) - min(rs), 6),
            'bounce_count': 2 * pos_bounces}


def batches(points: list, batch_size: int) -> list[list]:
    return [points[i:i + batch_size] for i in range(0, len(points), batch_size)]
