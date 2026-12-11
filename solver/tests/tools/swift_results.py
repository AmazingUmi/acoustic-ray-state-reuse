"""Reader for SWIFT HDF5 v1 result containers.

Arrays retain the documented file axis order, including singleton dimensions.
Indices and ARR offsets remain zero based.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import h5py
import numpy as np


def _text(value):
    return value.decode('utf-8') if isinstance(value, (bytes, np.bytes_)) else str(value)


def _attributes(node):
    return {key: _text(value) for key, value in node.attrs.items()}


def read_hdf5(path):
    """Return products with values, axis names, units and normalization intact."""
    result = {'products': []}
    with h5py.File(path, 'r') as handle:
        result['metadata'] = _attributes(handle)
        if result['metadata'].get('format') != 'swift_ray.results':
            raise ValueError('Not a SWIFT result container')
        version = result['metadata'].get('schema_version', '')
        if version not in ('1.0.0', '1.1.0'):
            raise ValueError('Unsupported SWIFT schema version')
        if result['metadata'].get('write_state') != 'complete':
            raise ValueError('Incomplete SWIFT result')
        result['run_id'] = _attributes(handle['meta']).get('run_id', '')
        result['inputs'] = {'schema': 'legacy.basename.v1', 'files': {}, 'roles': {}}
        if version == '1.1.0':
            inputs = handle['inputs']
            if _text(inputs.attrs.get('schema', '')) != 'swift.inputs.v2':
                raise ValueError('Missing structured input schema')
            result['inputs']['schema'] = 'swift.inputs.v2'
            for identity, group in inputs['files'].items():
                attributes = _attributes(group)
                canonical = attributes['path']
                if not Path(canonical).is_absolute() or identity != 'f_' + hashlib.sha256(canonical.encode('utf-8')).hexdigest():
                    raise ValueError('Input identity/path mismatch')
                snapshot = group['snapshot']
                if snapshot.dtype != np.dtype('uint8') or snapshot.ndim != 1:
                    raise ValueError('Input snapshot must be uint8 bytes')
                raw = snapshot[...].tobytes()
                size = group.attrs['size_bytes']
                if not isinstance(size, (int, np.integer)) or int(size) != len(raw) or attributes['sha256'] != hashlib.sha256(raw).hexdigest():
                    raise ValueError('Input snapshot/size/hash mismatch')
                result['inputs']['files'][identity] = dict(path=canonical, sha256=attributes['sha256'], size_bytes=int(size), snapshot=raw)
            for role, group in inputs['roles'].items():
                if role not in ('environment', 'array', 'trajectory', 'configuration', 'environment_dependency'):
                    raise ValueError('Unknown input role')
                identities = list(group.keys())
                if not identities or any(identity not in result['inputs']['files'] or len(group[identity]) or len(group[identity].attrs) for identity in identities):
                    raise ValueError('Invalid input role reference')
                result['inputs']['roles'][role] = identities
            referenced = {identity for identities in result['inputs']['roles'].values() for identity in identities}
            if not result['inputs']['files'] or referenced != set(result['inputs']['files']):
                raise ValueError('Missing input file role')
        else:
            result['inputs']['attributes'] = _attributes(handle['inputs'])
            if 'snapshots' in handle['inputs']:
                result['inputs']['snapshots'] = {name: dataset[...].tobytes() for name, dataset in handle['inputs/snapshots'].items()}
        for name in sorted(handle['products']):
            group = handle['products'][name]
            product = {'name': name, 'metadata': _attributes(group), 'datasets': {}, 'groups': {}}
            model = product['metadata'].get('arrival_model')
            if model is not None and model != 'native_geometric_v1':
                raise ValueError(f'Unsupported ARR model: {model}')

            def collect(relative, node):
                if isinstance(node, h5py.Dataset):
                    attributes = _attributes(node)
                    for required in ('axis_names', 'units', 'normalization'):
                        if required not in attributes:
                            raise ValueError(f'Missing {required}: {node.name}')
                    axes = attributes['axis_names'].split(',')
                    if len(axes) != node.ndim:
                        raise ValueError(f'Axis rank mismatch: {node.name}')
                    product['datasets'][relative] = {'values': node[...], **attributes, 'axis_names': axes}
                else:
                    product['groups'][relative] = _attributes(node)

            group.visititems(collect)
            data = product['datasets']
            canonical = False
            if ('arrivals/count' in data or
                    product['metadata'].get('product_kind') in ('grid_arr', 'trajectory_arr')):
                arrival_metadata = product['groups'].get('arrivals', {})
                model = arrival_metadata.get('model')
                if model is not None and model != 'native_geometric_v1':
                    raise ValueError(f'Unsupported ARR model: {model}')
                parameterization = arrival_metadata.get('parameterization')
                canonical = parameterization == 'real_amplitude_phase_delay_v1'
                if parameterization is not None and not canonical:
                    raise ValueError(f'Unsupported ARR parameterization: {parameterization}')
                if parameterization is None and 'arrivals/delay_imag_s' not in data:
                    raise ValueError('ARR parameterization is missing for real-only columns. Missing ARR column: arrivals/delay_imag_s')
                for key in ('arrivals/count', 'arrivals/offsets'):
                    if key not in data:
                        raise ValueError(f'Missing ARR dataset: {key}')
                count = data['arrivals/count']['values']
                offsets = data['arrivals/offsets']['values']
                if count.dtype != np.dtype('uint64') or offsets.dtype != np.dtype('uint64'):
                    raise ValueError('ARR count/offsets must be uint64')
                if offsets.shape != (count.size + 1,) or offsets[0] != 0:
                    raise ValueError('ARR offsets shape/start mismatch')
                if np.any(offsets[1:] < offsets[:-1]) or not np.array_equal(np.diff(offsets), count.ravel(order='C')):
                    raise ValueError('ARR offsets/count mismatch')
                columns = ('amplitude', 'phase_rad', 'delay_real_s', 'source_angle_deg',
                           'receiver_angle_deg', 'top_bounces', 'bottom_bounces')
                complex_columns = ('arrivals/delay_imag_s', 'arrivals/coefficient_real', 'arrivals/coefficient_imag')
                if canonical and any(key in data for key in complex_columns):
                    raise ValueError('Canonical ARR must not contain complex delay or coefficient columns')
                if not canonical:
                    columns += ('delay_imag_s',)
                optional_columns = ('raw_amplitude', 'native/phase_deg', 'coefficient_real', 'coefficient_imag')
                columns += tuple(column for column in optional_columns if f'arrivals/{column}' in data)
                expected_shape = (int(offsets[-1]),)
                for column in columns:
                    key = f'arrivals/{column}'
                    if key not in data:
                        raise ValueError(f'Missing ARR column: {key}')
                    if data[key]['values'].shape != expected_shape:
                        raise ValueError(f'ARR column shape mismatch for {key}, expected {expected_shape}')
                    if data[key]['axis_names'] != ['arrival']:
                        raise ValueError(f'ARR column axis mismatch for {key}, expected arrival')
                if canonical:
                    for column in ('amplitude', 'phase_rad', 'delay_real_s', 'source_angle_deg',
                                   'receiver_angle_deg'):
                        values = data[f'arrivals/{column}']['values']
                        if not np.isfinite(values).all():
                            raise ValueError(f'Nonfinite canonical ARR column: {column}')
                    if np.any(data['arrivals/amplitude']['values'] < 0) or np.any(data['arrivals/delay_real_s']['values'] < 0):
                        raise ValueError('Canonical ARR amplitude and delay must be nonnegative')
                    if arrival_metadata.get('time_domain_compatible') != 'true' or arrival_metadata.get('time_domain_model') != 'carrier_exact_linear_envelope_v1':
                        raise ValueError('Canonical ARR time-domain model is missing or unsupported')
            if product['metadata'].get('field_representation') == 'normalized_intensity':
                intensity = data['field/normalized_intensity']['values']
                if not np.isfinite(intensity).all() or np.any(intensity < 0):
                    raise ValueError('Normalized intensity must be finite and nonnegative')
                if intensity.shape != data['field/tl_db']['values'].shape:
                    raise ValueError('Intensity/TL shape mismatch')
                if any(key in data for key in ('field/transfer_real', 'field/transfer_imag', 'field/phase_rad')):
                    raise ValueError('Intensity product cannot contain transfer/phase')
            for real_name in (name for name in data if name.endswith('_real')):
                imag_name = real_name.replace('_real', '_imag')
                if real_name in data:
                    if imag_name not in data or data[imag_name]['values'].shape != data[real_name]['values'].shape:
                        raise ValueError('Complex dataset shape mismatch')
            result['products'].append(product)
    return result
