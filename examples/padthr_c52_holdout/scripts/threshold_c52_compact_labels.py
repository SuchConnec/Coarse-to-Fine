"""Export and open self-contained lossless C52/F16 training labels."""

import argparse
import json
from pathlib import Path

import numpy as np

import threshold_active_gp_predict as gp


SCHEMA = 'padthr-c52-compact-labels-v1'
MANIFEST = 'dataset.json'
IMPULSE = 'impulse_Ns_or_Nms'
MOTION = ('reference_local_q', 'reference_local_v', 'raw_local_q', 'raw_local_v')
CLOCKS = dict(end_s=gp.END_S, native_coarse_step_s=gp.NATIVE_STEP_S,
              nominal_step_s=gp.NOMINAL_STEP_S, physical_sample_step_s=gp.PHYSICAL_STEP_S,
              force_event_bin_s=gp.VALIDATION_FORCE_STEP_S)
LAYOUT_KEYS = ('node_ids', 'force_node_ids', 'dof', 'durations_s', 'interval_start_s', 'time_s')
FLOAT = np.dtype('<f8')


def _rows(manifest):
    if manifest['coarse_elements'] != 52:
        raise ValueError('Expected a C52 training campaign')
    rows = sorted(manifest['train'], key=lambda row: row['angle_deg'])
    splits = [np.asarray([row['angle_deg'] for row in rows], float),
              np.asarray(manifest['holdout_angles_deg'], float),
              np.asarray(manifest['development_angles_deg'], float)]
    angles = np.concatenate(splits)
    if (len(rows) < 4 or not np.isfinite(angles).all() or len(set(angles)) != len(angles)
            or len({row['fine_sha256'] for row in rows}) != len(rows)
            or any(row['role'] not in ('seed', 'active', 'train') for row in rows)):
        raise ValueError('Invalid or overlapping full-angle dataset roles')
    return rows


def _identity(row):
    return {key: row[key] for key in ('angle_deg', 'role', 'fine_sha256')}


def _check_report(report, row, end_s):
    if (report['acceptance'] != 'accepted' or report['coarse_elements'] != 52
            or report['tilt_deg'] != row['angle_deg'] or report['source_fine_t01_sha256'] != row['fine_sha256']
            or not report['motion_pass'] or not all(report['replay_checks'].values())
            or not np.isclose(report['native_dt_s'], gp.NATIVE_STEP_S, atol=1e-14, rtol=0.)
            or not np.isclose(report['nominal_update_s'], gp.NOMINAL_STEP_S, atol=1e-14, rtol=0.)):
        raise ValueError(f"Invalid accepted-case report for {row['angle_deg']:g} degrees")
    if end_s != gp.END_S and (report.get('end_s') != end_s or report.get('phase_mode') != 'multi'
                              or report.get('wide_angle_placement') is not True
                              or 'front_touch' not in report.get('window_s', {})):
        raise ValueError(f"Invalid wide-angle protocol for {row['angle_deg']:g} degrees")


def _load_npz(path, fields):
    with np.load(path, allow_pickle=False) as package:
        return {field: package[field] for field in fields}


def _float_array(value, shape, name):
    if value.dtype != FLOAT or value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f'{name} must be a finite float64 array of shape {shape}')


def _check_layout(layout, end_s):
    starts, durations, clock = (layout[key] for key in ('interval_start_s', 'durations_s', 'time_s'))
    edges, physical_clock, _ = gp.time_axes(end_s)
    starts_expected = edges[:-1]
    durations_expected = np.full_like(starts_expected, gp.NOMINAL_STEP_S)
    durations_expected[0] -= .5 * gp.NATIVE_STEP_S
    for values, expected, label in ((starts, starts_expected, 'nominal starts'),
                                    (durations, durations_expected, 'effective durations'),
                                    (clock, physical_clock, 'physical sample time')):
        _float_array(values, expected.shape, label)
        np.testing.assert_allclose(values, expected, atol=1e-14, rtol=0., err_msg=label)
    nodes, force_ids, dof = (layout[key] for key in ('node_ids', 'force_node_ids', 'dof'))
    if (nodes.shape != (56,) or nodes.dtype.kind not in 'iu' or not np.all(np.diff(nodes) > 0)
            or nodes[0] < 1 or force_ids.shape != (115,) or force_ids.dtype.kind not in 'iu'
            or force_ids[-1] <= nodes[-1]):
        raise ValueError('Invalid C52 indexed free nodes or force channels')
    np.testing.assert_array_equal(force_ids[:-3], np.repeat(nodes, 2))
    np.testing.assert_array_equal(force_ids[-3:], np.full(3, force_ids[-1]))
    np.testing.assert_array_equal(dof, np.tile(['X', 'Y'], 57).tolist() + ['ZZ'])


def _check_labels(labels, layout):
    _float_array(labels[IMPULSE], (len(layout['interval_start_s']), 115), IMPULSE)
    for field in MOTION:
        _float_array(labels[field], (len(layout['time_s']), 56, 2), field)


def _file_entry(root, path):
    return dict(path=path.relative_to(root).as_posix(), sha256=gp._sha(path))


def _verified_file(root, record):
    relative = Path(record['path'])
    if relative.is_absolute() or relative.anchor or '..' in relative.parts:
        raise ValueError(f'Expected a compact dataset path relative to {root}: {relative}')
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file() or gp._sha(path) != record['sha256']:
        raise ValueError(f'Compact dataset path or checksum mismatch: {relative}')
    return path


def _export_case(root, folder, row, layout, end_s):
    # The solver-side helpers are needed only when packaging the original campaign.
    import threshold_replay as replay

    coarse = Path(row['coarse_path']).resolve(strict=True)
    report_source = Path(row['report']).resolve(strict=True)
    if report_source != coarse / 'case_score.json':
        raise ValueError(f'Unexpected source case report: {report_source}')
    report_bytes = report_source.read_bytes()
    _check_report(json.loads(report_bytes), row, end_s)
    nominal_path = coarse / 'data' / 'nominal_2us.npz'
    physical_path = coarse / 'data' / 'physical_20us.npz'
    nominal = _load_npz(nominal_path, (IMPULSE, 'force_N_or_Nm', 'node_ids', 'dof',
                                      'durations_s', 'interval_start_s'))
    physical = _load_npz(physical_path, ('node_ids', 'time_s', *MOTION))
    current = dict(node_ids=physical['node_ids'], force_node_ids=nominal['node_ids'],
                   dof=nominal['dof'], durations_s=nominal['durations_s'],
                   interval_start_s=nominal['interval_start_s'], time_s=physical['time_s'])
    _check_layout(current, end_s)
    if layout is not None:
        for field in LAYOUT_KEYS:
            np.testing.assert_array_equal(current[field], layout[field], err_msg=field)
    labels = {IMPULSE: nominal[IMPULSE], **{field: physical[field] for field in MOTION}}
    _check_labels(labels, current)
    np.testing.assert_array_equal(nominal['force_N_or_Nm'], labels[IMPULSE] / current['durations_s'][:, None])

    prep_path = coarse / 'target' / 'prep_receipt.json'
    prep_bytes = prep_path.read_bytes()
    prep = json.loads(prep_bytes)
    if prep['source_history_sha256'] != row['fine_sha256']:
        raise ValueError(f'Fine archive binding mismatch: {prep_path}')
    geometry_path = Path(row['raw_path']).resolve(strict=True) / 'model.npz'
    geometry = replay.source_model(geometry_path.parent)
    free_ids = np.setdiff1d(np.arange(int(geometry['master'])), geometry['top']) + 1
    fine_ids = np.asarray(prep['fine_shared_node_ids_one_based'], dtype=np.int64)
    np.testing.assert_array_equal(free_ids, current['node_ids'])
    if (geometry['initial_m'].shape != (85, 2) or geometry['quad'].shape != (52, 4)
            or float(geometry['tilt_deg']) != row['angle_deg'] or fine_ids.shape != (85,)
            or len(set(fine_ids)) != 85 or fine_ids.min() < 1
            or int(geometry['master']) + 1 != current['force_node_ids'][-1]):
        raise ValueError(f'Invalid source C52/F16 material-point geometry: {geometry_path}')
    lumped_mass = replay.BASE.cell_mass(geometry)
    if not np.isfinite(lumped_mass).all() or not (lumped_mass > 0.).all():
        raise ValueError(f'Invalid source nodal masses: {geometry_path}')
    with np.load(coarse / 'oracle_free' / 'applied_load.npz', allow_pickle=False) as applied:
        inertia = float(applied['plate_Izz_kg_m2'])
    if not np.isfinite(inertia) or inertia <= 0.:
        raise ValueError('Invalid native rigid-plate inertia')

    folder.mkdir(parents=True)
    data_path = folder / 'labels.npz'
    np.savez_compressed(data_path, **labels)
    mesh_path = folder / 'geometry.npz'
    np.savez_compressed(mesh_path, **geometry, fine_node_ids_one_based=fine_ids,
                        coarse_lumped_mass_kg=lumped_mass, plate_Izz_kg_m2=inertia)
    report_path = folder / 'case_score.json'
    report_path.write_bytes(report_bytes)
    target_path = folder / 'target_receipt.json'
    target_path.write_bytes(prep_bytes)
    metadata_path = folder / 'metadata.json'
    gp._write_json(metadata_path, dict(schema=SCHEMA, **_identity(row),
                   source=dict(nominal=_file_entry(nominal_path.parent, nominal_path),
                               physical=_file_entry(physical_path.parent, physical_path),
                               data_directory=str(nominal_path.parent),
                               raw_geometry_path=str(geometry_path), raw_geometry_sha256=gp._sha(geometry_path)),
                   files={key: _file_entry(root, path) for key, path in
                          dict(labels=data_path, geometry=mesh_path, report=report_path, target=target_path).items()}))
    return {**_identity(row), 'metadata': _file_entry(root, metadata_path)}, current


def export_dataset(source_manifest, destination):
    """Publish a shared training manifest after packaging every accepted case."""
    source = Path(source_manifest).resolve(strict=True)
    source_data = source.read_bytes()
    manifest = json.loads(source_data)
    rows = _rows(manifest)
    end_s = manifest.get('end_s', gp.END_S)
    gp.time_axes(end_s)
    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=False)
    packed = []
    layout = None
    for index, row in enumerate(rows, 1):
        entry, layout = _export_case(root, root / 'cases' / f'case_{index:03d}', row, layout, end_s)
        packed.append(entry)
        print(f"Packed C52 training angle {row['angle_deg']:g} degrees", flush=True)
    layout_path = root / 'layout.npz'
    np.savez_compressed(layout_path, **layout)
    manifest_path = root / MANIFEST
    gp._write_json(manifest_path, dict(
        schema=SCHEMA, coarse_elements=52, clocks=dict(CLOCKS, end_s=end_s), label_dtype=FLOAT.str,
        layout=_file_entry(root, layout_path), train=packed,
        holdout_angles_deg=manifest['holdout_angles_deg'],
        development_angles_deg=manifest['development_angles_deg'],
        source_manifest=dict(path=str(source), sha256=gp._sha(source)),
        labels=dict(
            nominal='Global 2 us interval impulse in N s or N m s; force is impulse/effective duration.',
            reference='F16 plate-frame XY q in m and v in m/s on a shared 20 us physical clock.',
            sampling='Sample native position at T01 time and native velocity at T01 time minus half its actual integration step.',
            replay='Sample Hermite position at the coarse native tick and the derivative at its preceding half step.',
            diagnostics='Raw C52 plate-frame q and v are retained for leave-one-angle baseline scores.',
            geometry='Geometry indices are zero-based. Force and fine material point ID arrays are one-based.')))
    return manifest_path


def load_training(compact_manifest, phase_mode=gp.PHASE_MODES[0], *, root=None):
    """Return existing predictor objects using only verified compact-directory files."""
    if phase_mode not in gp.PHASE_MODES:
        raise ValueError(f'Unexpected C52 phase mode: {phase_mode}')
    if isinstance(compact_manifest, dict):
        if root is None:
            raise ValueError('Provide the compact dataset directory with a parsed manifest')
        manifest = compact_manifest
        root = Path(root).resolve(strict=True)
    else:
        path = Path(compact_manifest).resolve(strict=True)
        manifest = json.loads(path.read_bytes())
        root = path.parent
    clocks = manifest.get('clocks', {})
    end_s = clocks.get('end_s', gp.END_S)
    if (manifest.get('schema') != SCHEMA or clocks != dict(CLOCKS, end_s=end_s)
            or manifest.get('label_dtype') != FLOAT.str):
        raise ValueError('Unsupported compact C52 dataset schema, clocks or dtype')
    if end_s != gp.END_S and phase_mode != 'multi_regime':
        raise ValueError('Wide-angle C52 training requires multi_regime phase alignment')
    rows = _rows(manifest)
    layout = _load_npz(_verified_file(root, manifest['layout']), LAYOUT_KEYS)
    _check_layout(layout, end_s)
    training = []
    for row in rows:
        metadata_path = _verified_file(root, row['metadata'])
        metadata = json.loads(metadata_path.read_bytes())
        if metadata['schema'] != SCHEMA or _identity(metadata) != _identity(row):
            raise ValueError(f'Compact training membership mismatch: {metadata_path}')
        files = metadata['files']
        report_path = _verified_file(root, files['report'])
        report = json.loads(report_path.read_bytes())
        _check_report(report, row, end_s)
        target = json.loads(_verified_file(root, files['target']).read_bytes())
        if target['source_history_sha256'] != row['fine_sha256']:
            raise ValueError(f'Compact target archive binding mismatch: {metadata_path}')
        _verified_file(root, files['geometry'])
        data_path = _verified_file(root, files['labels'])
        labels = _load_npz(data_path, (IMPULSE, *MOTION))
        _check_labels(labels, layout)
        cumulative = np.empty((len(layout['interval_start_s'])+1, len(layout['dof'])))
        cumulative[0] = 0.
        np.cumsum(labels[IMPULSE], axis=0, out=cumulative[1:])
        spline = gp.CubicHermiteSpline(layout['time_s'], labels['reference_local_q'],
                                      labels['reference_local_v'], extrapolate=False)
        if phase_mode == 'multi_regime':
            events = gp.contact_knots(report['fine_events'], end_s=end_s)
            windows = events.windows_s
        else:
            events, windows = gp._event_times(report), report['window_s']
        provenance = dict(**_identity(row), fine_t01_sha256=row['fine_sha256'],
                          report=str(report_path), report_sha256=files['report']['sha256'],
                          compact_labels=str(data_path), compact_labels_sha256=files['labels']['sha256'],
                          compact_metadata=str(metadata_path), compact_metadata_sha256=row['metadata']['sha256'])
        training.append(gp.TrainingCase(row['angle_deg'], events, windows, cumulative, spline,
                                        spline.derivative(), labels['raw_local_q'], labels['raw_local_v'],
                                        provenance))
    return training, {key: layout[key] for key in ('node_ids', 'force_node_ids', 'dof', 'durations_s')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_manifest', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    print(export_dataset(args.source_manifest, args.destination))
