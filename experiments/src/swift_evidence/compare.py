"""Numerical comparison of SWIFT_Ray products with the official BELLHOP output.

Reuses the readers of the upstream parity tools (``bellhop_parity.py`` for SHD/ARR, ``batch_parity.py`` for the
Batch HDF5 files and the ``--target-batch-size`` session index), imported from the SWIFT_Ray source snapshot, and
their gate constants (``upstream_gates``); adds multi-source ARR parsing and the Batch lattice pairing.

Gates (read from the upstream tools at run time; ``GATES`` holds the same values for the unit tests):
  Grid  C : relative L2 <= 1e-7
  Grid  A : equal arrival counts and bounce counts, relative L2 <= 1e-7, delay <= 1e-7 (relative)
  Batch C : relative L2 <= 1e-8 and max |dP| / max |P| <= 1e-8, no zero in only one field (binary32 accumulation)
  Batch A : equal counts and bounces, relative L2 <= 5e-7, delay <= 2e-8, angle <= 1e-6 deg
            (the amplitude/phase error is taken after the official ASCII output rounding, see official_arr_text_fields)
"""
from __future__ import annotations

import importlib
import math
import struct
import sys
from pathlib import Path

GATES = {
    'grid': {'C': {'rel_l2': 1e-7}, 'A': {'rel_l2': 1e-7, 'delay_rel': 1e-7}},
    'batch': {'C': {'rel_l2': 1e-8, 'scaled_max': 1e-8},
              'A': {'rel_l2': 5e-7, 'delay_rel': 2e-8, 'angle_abs_deg': 1e-6}},
}


def _import(snapshot: Path, name: str):
    for entry in (snapshot / 'tests/grid/tools', snapshot / 'tests/batch/tools'):
        if str(entry) not in sys.path:
            sys.path.insert(0, str(entry))
    return importlib.import_module(name)


def upstream(snapshot: Path):
    """Import the upstream ``bellhop_parity`` module from a SWIFT_Ray source snapshot."""
    return _import(snapshot, 'bellhop_parity')


def upstream_batch(snapshot: Path):
    """Import the upstream ``batch_parity`` module (Batch readers, session index, gates) from the snapshot."""
    return _import(snapshot, 'batch_parity')


def upstream_gates(parity, batch_parity) -> dict:
    """The gates of the upstream parity tools, in the shape of ``GATES``."""
    c_l2, c_scaled = batch_parity.EXACT_GATES['C']
    return {'grid': {'C': {'rel_l2': parity.GATE_TL_REL_L2},
                     'A': {'rel_l2': parity.GATE_ARR_REL_L2, 'delay_rel': parity.GATE_ARR_DELAY_REL}},
            'batch': {'C': {'rel_l2': c_l2, 'scaled_max': c_scaled},
                      'A': {'rel_l2': batch_parity.GATE_A_REL_L2, 'delay_rel': batch_parity.GATE_A_DELAY_REL,
                            'angle_abs_deg': batch_parity.GATE_A_ANGLE_DEG}}}


def _np():
    import numpy as np
    return np


# ------------------------------------------------------------------ ARR ----


def parse_arr_multi(parity, path: Path):
    """Group the upstream reader's validated ASCII ARR cells by source."""
    header, cells = parity.parse_arr(path)
    per_source = len(header['rd']) * len(header['rr'])
    return header, [cells[i:i + per_source] for i in range(0, len(cells), per_source)]


def _effective(row, omega):
    """BELLHOP's complex-delay-folded coefficient A exp(i phi) exp(omega Im tau)."""
    amp = row[0] * math.exp(omega * row[3]) if row[3] != 0.0 else row[0]
    ph = math.radians(row[1])
    return amp * complex(math.cos(ph), math.sin(ph))


def _rel_l2(parity, a, b):
    np = _np()
    return parity.rel_l2(np.array(a), np.array(b)) if len(a) else 0.0


def compare_arr_files(parity, official: Path, swift: Path, *, frequency: float) -> dict:
    """Per-cell arrival comparison of two single-frequency ASCII ARR files (any number of sources)."""
    ha, a = parse_arr_multi(parity, official)
    hb, b = parse_arr_multi(parity, swift)
    f32 = lambda v: [struct.unpack('<f', struct.pack('<f', x))[0] for x in v]      # noqa: E731
    if not (ha['freq'] == hb['freq'] == frequency and all(f32(ha[k]) == f32(hb[k]) for k in ('sd', 'rd', 'rr'))):
        return {'ok': False, 'why': 'ARR headers differ'}
    omega = 2 * math.pi * ha['freq']
    ca, cb = [], []
    count_mismatch = bounce = n_a = n_b = 0
    delay = angle = 0.0
    for sa, sb in zip(a, b):
        for x, y in zip(sa, sb):
            n_a += len(x); n_b += len(y)
            if len(x) != len(y):
                count_mismatch += 1
                continue
            x = sorted(x, key=lambda r: (r[2], r[4]))
            y = sorted(y, key=lambda r: (r[2], r[4]))
            for r, s in zip(x, y):
                ca.append(_effective(r, omega)); cb.append(_effective(s, omega))
                delay = max(delay, abs(r[2] - s[2]) / max(abs(r[2]), 1e-30))
                angle = max(angle, abs(r[4] - s[4]), abs(r[5] - s[5]))
                bounce += int(r[6] != s[6] or r[7] != s[7])
    return {'ok': True, 'rel_l2': _rel_l2(parity, cb, ca), 'count_mismatch_cells': count_mismatch,
            'bounce_mismatch': bounce, 'delay_rel': delay, 'angle_abs_deg': angle,
            'n_official': n_a, 'n_swift': n_b}


# ------------------------------------------------------------------ Grid ----


def compare_grid_tl(parity, official_files: list[Path], swift_shd: Path, frequencies: list[int]) -> dict:
    """One official single-frequency SHD per frequency against the multi-frequency SWIFT SHD."""
    np = _np()
    freq, sz, rz, rr, p = parity.read_shd_frequencies(swift_shd)
    if not np.array_equal(freq, frequencies) or p.shape[0] != len(official_files):
        return {'ok': False, 'why': 'SWIFT SHD frequency axis or official file count differs from the requested frequencies'}
    rows = []
    for k, path in enumerate(official_files):
        f0, sz0, rz0, rr0, p0 = parity.read_shd(path)
        if p0.shape != p[k].shape:
            return {'ok': False, 'why': f'shape {p0.shape} vs {p[k].shape} at frequency {k}'}
        diff = np.abs(p[k] - p0)
        peak = float(np.max(np.abs(p0)))
        rows.append({'frequency_hz': float(f0), 'cells': int(p0.size), 'equal_cells': int(np.count_nonzero(p[k] == p0)),
                     'rel_l2': parity.rel_l2(p[k], p0), 'max_abs': float(np.max(diff)), 'ref_max': peak,
                     'scaled_max': float(np.max(diff)) / peak if peak else (0.0 if not np.max(diff) else math.inf),
                     'zero_mismatch': int(np.count_nonzero((p[k] == 0) != (p0 == 0))),
                     'axes_equal': bool(f0 == freq[k] and np.array_equal(rz0, rz) and np.array_equal(rr0, rr)
                                        and np.array_equal(sz0, sz))})
    return {'ok': True, 'frequencies': rows, **_summarize_tl(rows)}


def grid_arr_files(directory: Path, frequencies: list[int]) -> list[Path]:
    if len(frequencies) == 1:
        return [directory / 'out.arr']
    return [directory / f'out_f{i:03d}_{f}Hz.arr' for i, f in enumerate(frequencies)]


def compare_grid_arr(parity, official_files: list[Path], swift_files: list[Path], frequencies: list[int]) -> dict:
    if len(official_files) != len(swift_files) or len(frequencies) != len(swift_files):
        return {'ok': False, 'why': f'{len(swift_files)} SWIFT ARR files, {len(official_files)} official files'}
    rows = [compare_arr_files(parity, o, s, frequency=f) for o, s, f in zip(official_files, swift_files, frequencies, strict=True)]
    bad = [r for r in rows if not r.get('ok')]
    if bad:
        return {'ok': False, 'why': bad[0].get('why', 'ARR comparison failed')}
    return {'ok': True, 'frequencies': rows, **_summarize_arr(rows)}


def _summarize_tl(rows):
    cells = sum(r['cells'] for r in rows)
    return {'rel_l2_max': max(r['rel_l2'] for r in rows), 'scaled_max': max(r['scaled_max'] for r in rows),
            'equal_fraction': sum(r['equal_cells'] for r in rows) / cells if cells else 0.0,
            'zero_mismatch': sum(r['zero_mismatch'] for r in rows), 'cells': cells,
            'nonzero': sum(1 for r in rows if r['ref_max'] > 0),
            'axes_equal': all(r['axes_equal'] for r in rows)}


def _summarize_arr(rows):
    return {'rel_l2_max': max(r['rel_l2'] for r in rows), 'delay_rel': max(r['delay_rel'] for r in rows),
            'angle_abs_deg': max(r['angle_abs_deg'] for r in rows),
            'count_mismatch_cells': sum(r['count_mismatch_cells'] for r in rows),
            'bounce_mismatch': sum(r['bounce_mismatch'] for r in rows),
            'n_official': sum(r['n_official'] for r in rows), 'n_swift': sum(r['n_swift'] for r in rows)}


# ------------------------------------------------------------------ Batch ----


def session_files(batch_parity, directory: Path, stem: str = 'out') -> tuple[dict, list[Path]]:
    """Index and shard paths of a ``--target-batch-size`` session (schema 1 or 2), validated by the upstream reader."""
    import json
    meta = json.loads((directory / f'{stem}_batches.json').read_text())
    return meta, [directory / rel for rel in batch_parity.session_shards(meta)]


def read_session_batch(batch_parity, directory: Path, k: int, stem: str = 'out') -> dict:
    """Arrays of batch ``k`` of a session, read and checked against the index by the upstream reader."""
    meta, files = session_files(batch_parity, directory, stem)
    return batch_parity.read_batch(files[k], session=meta, shard=meta['batches'][k])


def read_session(batch_parity, directory: Path, stem: str = 'out') -> dict:
    """The whole session merged into the arrays of one run (upstream ``read_batch_session``)."""
    return batch_parity.read_batch_session(directory / f'{stem}.h5')


def _supports_streaming_session(batch_parity) -> bool:
    return all(hasattr(batch_parity, attr) for attr in ('session_shards', 'read_batch', 'bitwise_equal'))


def _validate_session_part(batch_parity, meta: dict, shard: dict, path: Path, part: dict, state: dict) -> None:
    """Validate one shard with the exact invariants of upstream ``read_batch_session``, without keeping all shards."""
    np = _np()
    for axis, length in (('waypoint_index', shard['points']), ('target_range_m', shard['points']),
                         ('target_depth_m', shard['points']), ('time_s', shard['points']),
                         ('frequency_hz', meta['frequency_count']),
                         ('element_index', meta['element_count']), ('element_depth_m', meta['element_count'])):
        key = f'axes/{axis}'
        if key not in part or part[key].shape != (length,):
            raise ValueError(f'{path}: {key} shape differs from batch index')
    wp = part['axes/waypoint_index']
    if not batch_parity.bitwise_equal(wp, np.arange(wp.size, dtype=wp.dtype)):
        raise ValueError('axes/waypoint_index must enumerate each batch from zero')

    phase_key = 'arrivals/native/phase_deg'
    empty_arr = meta['mode'] == 'A' and int(part['arrivals/offsets'][-1]) == 0
    core_keys = set(part.keys()) - ({phase_key} if meta['mode'] == 'A' else set())
    if phase_key in part:
        if state['phase_dtype'] is None:
            state['phase_dtype'] = part[phase_key].dtype.str
        elif part[phase_key].dtype.str != state['phase_dtype']:
            raise ValueError(f'{phase_key} dtype differs between batches')
    elif meta['mode'] == 'A' and not empty_arr and state['phase_dtype'] is not None:
        raise ValueError('dataset sets differ between batches')
    if meta['mode'] == 'A' and not empty_arr:
        if state['non_empty_has_phase'] is None:
            state['non_empty_has_phase'] = phase_key in part
        elif state['non_empty_has_phase'] != (phase_key in part):
            raise ValueError('dataset sets differ between batches')

    if state['core_keys'] is None:
        state['core_keys'] = core_keys
        state['dtypes'] = {k: part[k].dtype.str for k in core_keys}
        state['constants'] = {
            k: part[k].copy() for k in core_keys
            if k.startswith('numerics/') or k.rsplit('/', 1)[-1] in ('element_depth_m', 'element_index', 'frequency_hz')
        }
    else:
        if core_keys != state['core_keys']:
            raise ValueError('dataset sets differ between batches')
        for k in core_keys:
            if part[k].dtype.str != state['dtypes'][k]:
                raise ValueError(f'{k} dtype differs between batches')
        for k, ref_arr in state['constants'].items():
            if not batch_parity.bitwise_equal(ref_arr, part[k]):
                raise ValueError(f'{k} differs between batches')


def _new_session_state() -> dict:
    return {'core_keys': None, 'dtypes': {}, 'constants': {}, 'phase_dtype': None, 'non_empty_has_phase': None}


def validate_session(batch_parity, directory: Path, stem: str = 'out') -> None:
    """Validate every shard of a ``--target-batch-size`` session in streaming fashion (O(1) shards in RAM)."""
    if not _supports_streaming_session(batch_parity):
        read_session(batch_parity, directory, stem)
        return
    meta, files = session_files(batch_parity, directory, stem)
    state = _new_session_state()
    for path, shard in zip(files, meta['batches'], strict=True):
        part = batch_parity.read_batch(path, session=meta, shard=shard)
        _validate_session_part(batch_parity, meta, shard, path, part, state)
        del part


def sessions_equal(batch_parity, ref_dir: Path, peer_dir: Path, stem: str = 'out') -> list[str]:
    """Compare two ``--target-batch-size`` sessions shard-by-shard bitwise (O(1) shards in RAM).

    Equivalent to ``batch_parity.arrays_equal(read_session(ref), read_session(peer))`` while avoiding
    loading two full multi-GiB arrival sessions simultaneously into memory.
    """
    if not _supports_streaming_session(batch_parity):
        return batch_parity.arrays_equal(read_session(batch_parity, ref_dir, stem),
                                         read_session(batch_parity, peer_dir, stem))
    meta_a, files_a = session_files(batch_parity, ref_dir, stem)
    meta_b, files_b = session_files(batch_parity, peer_dir, stem)
    for key in ('mode', 'batch_size', 'batch_count', 'point_count', 'frequency_count', 'element_count'):
        if meta_a.get(key) != meta_b.get(key):
            return [f'session {key} differs: {meta_a.get(key)} vs {meta_b.get(key)}']
    state_a, state_b = _new_session_state(), _new_session_state()
    diffs: list[str] = []
    for k, (fa, sa, fb, sb) in enumerate(zip(files_a, meta_a['batches'], files_b, meta_b['batches'], strict=True)):
        part_a = batch_parity.read_batch(fa, session=meta_a, shard=sa)
        _validate_session_part(batch_parity, meta_a, sa, fa, part_a, state_a)
        part_b = batch_parity.read_batch(fb, session=meta_b, shard=sb)
        _validate_session_part(batch_parity, meta_b, sb, fb, part_b, state_b)
        d = batch_parity.arrays_equal(part_a, part_b)
        del part_a, part_b
        if d:
            diffs.extend(f'batch {k}: {msg}' for msg in d)
            if len(diffs) >= 10:
                break
    return diffs


def check_product_header(path: Path, mode: str) -> None:
    import h5py
    with h5py.File(path, 'r') as f:
        for obj, key, expected in ((f, 'format', 'swift_ray.results'), (f, 'write_state', 'complete'),
                                   (f['products/p000000'], 'run_mode', mode)):
            value = obj.attrs.get(key)
            if value not in (expected, expected.encode()):
                raise ValueError(f'{path}: {key} is {value!r}, expected {expected}')


def read_single_batch(bp, path: Path, mode: str, shape: tuple[int, int, int]) -> dict:
    check_product_header(path, mode)
    data = bp.read_batch(path)
    error = bp.batch_field_error(data, shape, mode) if mode == 'C' else bp.batch_arrival_error(data, shape)
    if error:
        raise ValueError(f'{path}: {error}')
    return data


def f32(x: float) -> float:
    """Nearest binary32 value. BELLHOP keeps receiver depths as REAL*4 and the ARR header prints them with nine
    significant digits, so a parsed header depth equals the binary32 target only after this rounding."""
    return struct.unpack('<f', struct.pack('<f', x))[0]


RAD_DEG_F32 = f32(180.0 / math.pi)       # SNGL(RadDeg) of BELLHOP's ArrMod.f90


def official_arr_text_fields(amplitude: float, phase_rad: float, range_m: float, official_phase_deg: float,
                             omega: float, official_im_tau: float) -> tuple[float, float]:
    """Batch's binary64 ARR record -> the REAL*4 amplitude and phase (degrees) the official ASCII ARR holds.

    Batch keeps the exact binary32 ``AddArr`` record (A, Phase, delay) and applies its output scaling in binary64:
    amplitude = factor A32 exp(omega Im tau), phase wrapped to (-pi, pi], with factor = 1/sqrt(r) and, at r = 0,
    factor = 1e5 (BELLHOP's WriteArrivals convention, which Batch and Grid follow). The official WriteArrivalsASCII prints
    SNGL(factor)*A and SNGL(RadDeg)*Phase, both products rounded to binary32; SNGL(RadDeg) is 1.2e-8 (relative)
    above 180/pi and the degree value is rounded again, so the printed phase carries up to ~7e-8 |Phase| rad of
    error (2e-6 rad rms at |Phase| ~ 100, about 60 reflections) that Batch's record does not have. Comparing the
    raw values reads that rounding of the official file as a Batch error that grows with the number of reflections;
    this repeats the official output step on Batch's record so both sides are compared where the file is exact.
    The wrapped phase is unwrapped with the integer turn count of the official value (they differ by far less
    than pi). Same function as ``official_arr_text_fields`` in SWIFT_Ray tests/batch/tools/batch_parity.py.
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


def _locate(values, x, tol):
    for i, v in enumerate(values):
        if abs(float(v) - x) <= tol:
            return i
    raise KeyError(f'{x} not on the receiver axis')


def batch_axes_error(data, targets, frequencies, official_files):
    np = _np()
    if len(official_files) != len(frequencies) or not targets:
        return 'official file count differs from the frequency count, or the batch has no targets'
    ranges, depths = zip(*targets)
    for name, expected in (('frequency_hz', frequencies), ('target_range_m', ranges), ('target_depth_m', depths)):
        if not np.array_equal(data.get('axes/' + name), expected):
            return f'axes/{name} differs from requested coordinates'
    return None


def compare_batch_tl(parity, data: dict, targets: list[tuple[float, float]], frequencies: list[float],
                     official_files: list[Path]) -> dict:
    """``data['field/transfer_*']`` is [W,F,E]; official file k holds all elements as sources:
    P[source, rz, rr] of frequency k. ``targets`` are (range_m, depth_m)."""
    np = _np()
    if error := batch_axes_error(data, targets, frequencies, official_files):
        return {'ok': False, 'why': error}
    b = data['field/transfer_real'] + 1j * data['field/transfer_imag']
    if b.shape[:2] != (len(targets), len(frequencies)):
        return {'ok': False, 'why': f'Batch shape {b.shape} != ({len(targets)}, {len(frequencies)}, E)'}
    ref = np.empty(b.shape, np.complex128)
    for k, path in enumerate(official_files):
        freq, sz, rz, rr, p = parity.read_shd(path)
        if (freq != frequencies[k] or p.shape[0] != b.shape[2]
                or not np.array_equal(sz, np.float32(data['axes/element_depth_m']))):
            return {'ok': False, 'why': 'official frequency or source depths differ from Batch axes'}
        for w, (r, z) in enumerate(targets):
            iz, ir = _locate(rz, z, 0.0), _locate(rr, r, 1e-6)
            ref[w, k, :] = p[:, iz, ir]
    diff = np.abs(b - ref)
    peak = float(np.max(np.abs(ref)))
    return {'ok': True, 'rel_l2': parity.rel_l2(b, ref), 'scaled_max': float(np.max(diff)) / peak if peak else math.inf,
            'zero_mismatch': int(np.count_nonzero((ref == 0) != (b == 0))), 'cells': int(ref.size),
            'nonzero': int(np.count_nonzero(ref)), 'equal_fraction': float(np.mean(b == ref)),
            'rel_l2_max': parity.rel_l2(b, ref)}


def compare_batch_arr(parity, data: dict, targets: list[tuple[float, float]], frequencies: list[float],
                      official_files: list[Path]) -> dict:
    """Native-beam ARR of Batch against the official ASCII ARR.

    ``rel_l2`` (gated, also ``rel_l2_max``) compares in the official file's own REAL*4 output domain
    (``official_arr_text_fields``); ``rel_l2_binary64`` takes the coefficient straight from Batch's binary64 record,
    differs from the file by the official's phase rounding, and is reported without a gate.
    """
    np = _np()
    if error := batch_axes_error(data, targets, frequencies, official_files):
        return {'ok': False, 'why': error}
    off = data['arrivals/offsets'].astype(np.int64)
    cols = {k: data[f'arrivals/{k}'] for k in ('amplitude', 'phase_rad', 'delay_real_s', 'source_angle_deg',
                                              'receiver_angle_deg', 'top_bounces', 'bottom_bounces')}
    nf = len(frequencies)
    ne = int(data['axes/element_depth_m'].size)
    ca, cb, cb64 = [], [], []
    count_mismatch = bounce = n_a = n_b = 0
    delay = angle = 0.0
    for jf, path in enumerate(official_files):
        header, sources = parse_arr_multi(parity, path)
        if header['freq'] != frequencies[jf] or not np.array_equal(np.float32(header['sd']),
                                                                  np.float32(data['axes/element_depth_m'])):
            return {'ok': False, 'why': 'official frequency or source depths differ from Batch axes'}
        omega = 2 * math.pi * header['freq']
        for ie, cells in enumerate(sources):
            for w, (r, z) in enumerate(targets):
                iz, ir = _locate([f32(v) for v in header['rd']], f32(z), 0.0), _locate(header['rr'], r, 1e-3)
                ref = cells[iz * len(header['rr']) + ir]
                c = (w * nf + jf) * ne + ie
                s = slice(int(off[c]), int(off[c + 1]))
                n_a += len(ref); n_b += s.stop - s.start
                if len(ref) != s.stop - s.start:
                    count_mismatch += 1
                    continue
                mine = sorted(range(s.start, s.stop), key=lambda i: (cols['delay_real_s'][i], cols['source_angle_deg'][i]))
                ref = sorted(ref, key=lambda row: (row[2], row[4]))
                range_m = float(header['rr'][ir])
                for row, i in zip(ref, mine):
                    deg = f32(row[1])
                    fold = math.exp(omega * f32(row[3])) if row[3] != 0.0 else 1.0
                    ca.append(f32(row[0]) * fold * complex(math.cos(math.radians(deg)), math.sin(math.radians(deg))))
                    shown_a, shown_deg = official_arr_text_fields(
                        float(cols['amplitude'][i]), float(cols['phase_rad'][i]), range_m, deg, omega, row[3])
                    cb.append(shown_a * fold * complex(math.cos(math.radians(shown_deg)), math.sin(math.radians(shown_deg))))
                    cb64.append(cols['amplitude'][i] * complex(math.cos(cols['phase_rad'][i]), math.sin(cols['phase_rad'][i])))
                    delay = max(delay, abs(row[2] - cols['delay_real_s'][i]) / max(abs(row[2]), 1e-30))
                    angle = max(angle, abs(row[4] - cols['source_angle_deg'][i]), abs(row[5] - cols['receiver_angle_deg'][i]))
                    bounce += int(row[6] != cols['top_bounces'][i] or row[7] != cols['bottom_bounces'][i])
    l2 = _rel_l2(parity, cb, ca)
    return {'ok': True, 'rel_l2': l2, 'rel_l2_max': l2, 'rel_l2_binary64': _rel_l2(parity, cb64, ca),
            'count_mismatch_cells': count_mismatch, 'bounce_mismatch': bounce, 'delay_rel': delay,
            'angle_abs_deg': angle, 'n_official': n_a, 'n_swift': n_b}


# ------------------------------------------------------------------ gates ----


def gate(program: str, mode: str, c: dict, gates: dict | None = None) -> list[str]:
    """Violations of the upstream gates (empty list = pass)."""
    if not c.get('ok'):
        return [f"comparison not ok: {c.get('why')}"]
    limits = (gates or GATES)[program][mode]
    bad = []
    if mode == 'C':
        if not c['rel_l2_max'] <= limits['rel_l2']:
            bad.append(f"rel_l2 above {limits['rel_l2']:.0e}")
        if 'scaled_max' in limits and not c['scaled_max'] <= limits['scaled_max']:
            bad.append(f"max|dP|/max|P| above {limits['scaled_max']:.0e}")
        if program == 'grid' and not c.get('axes_equal', False):
            bad.append('frequency, source or receiver axes differ')
        if c['zero_mismatch']:
            bad.append(f"{c['zero_mismatch']} zero-pattern mismatches")
        if c['nonzero'] == 0:
            bad.append('the official field is identically zero: nothing is compared')
    else:
        if c['count_mismatch_cells']:
            bad.append(f"{c['count_mismatch_cells']} cells with different arrival counts")
        if c['bounce_mismatch']:
            bad.append(f"{c['bounce_mismatch']} arrivals with different bounce counts")
        if not c['rel_l2_max'] <= limits['rel_l2']:
            bad.append(f"ARR rel_l2 above {limits['rel_l2']:.0e}")
        if not c['delay_rel'] <= limits['delay_rel']:
            bad.append(f"ARR delay error above {limits['delay_rel']:.0e}")
        if 'angle_abs_deg' in limits and not c['angle_abs_deg'] <= limits['angle_abs_deg']:
            bad.append(f"ARR angle error above {limits['angle_abs_deg']:.0e} deg")
        if c['n_official'] == 0:
            bad.append('the official ARR is empty: nothing is compared')
    return bad
