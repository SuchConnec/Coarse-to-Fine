"""Publish and read audited EJS01 GP training packets."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

import campaign_labels as campaign
import drive_scale_gp as phase
import drive_scale_labels as labels
from ejs_output import f_output_path
import gp_reference_feedback as feedback
import oracle_probe as probe
import oracle_replay as oracle
import run_star as run
from fit_c144_campaign_gp import NOMINAL_DEFINITION, effective_masses, mesh_signature
from run_drive_scale_campaign import verify_gate_score
from run_peak_speed_labels import verify_pilot_source
from run_peak_speed_pilot import configure


SCHEMA = 'ejs01-c144-compact-speed-labels-v1'
SPLITS = ('train', 'dev', 'holdout')
BLOCK = 4096
ARRAYS = ('nominal_impulse', 'reference_q', 'reference_v_minus')
ARTIFACTS = ('metadata.json', 'clocks.npz', *(f'{name}.npy' for name in ARRAYS))


def relocated_fingerprint(record, relocation):
    if relocation is None:
        return record
    original, archived = relocation
    recorded_path = Path(record['path'])
    if '..' in recorded_path.parts or not recorded_path.is_relative_to(original):
        raise ValueError(f'Fingerprint is outside the original pilot case: {recorded_path}')
    return {**record, 'path': str(archived / recorded_path.relative_to(original))}


def check_file(path, expected, relocation=None):
    expected_at_source = relocated_fingerprint(expected, relocation)
    if labels.fingerprint(path) != expected_at_source:
        raise ValueError(f'Source fingerprint mismatch: {path}')
    return expected


def source_records(coarse, fine, source, clock, split, *, original_pilot_case=None):
    relocation = None
    if original_pilot_case is not None:
        original = Path(original_pilot_case)
        archived = source.parent
        if (not original.is_absolute() or '..' in original.parts or original.name != archived.name
                or (coarse, fine, source) != tuple(archived / name for name in ('C144', 'F3', 'truth_replay'))):
            raise ValueError('Relocation requires one original pilot case and its matching archived C144, F3 and truth_replay directories')
        relocation = original, archived
    pilot_path = source / 'pilot_receipt.json'
    pilot = labels.load_json(pilot_path)
    drive_scale = clock['drive_scale']
    if (pilot['schema'] != 'ejs01-fixed-travel-speed-oracle-pilot-v1'
            or pilot['status'] != 'accepted_pilot' or pilot['fixed_travel_drive_scale'] != drive_scale
            or pilot['peak_speed_rad_s'] != clock['peak_speed_rad_s']
            or pilot.get('split', 'train') != split
            or pilot['phase_time_s'] != clock['phase_time_s'].tolist()
            or pilot['drive_stop_s'] != clock['drive_stop_s']
            or pilot['score_end_s'] != clock['score_end_s']
            or pilot['exact_hold_score_end_s'] != clock['hold_score_end_s']
            or pilot['native_end_s'] != clock['run_end_s']):
        raise ValueError('Expected the qualified drive condition and its exact case clock')

    verified = {'pilot': labels.fingerprint(pilot_path)}
    if relocation is not None:
        verified['source_relocation'] = {'original_pilot_case': str(original), 'archived_pilot_case': str(archived)}
    verified['label_receipt'] = check_file(source / 'receipt.json', pilot['target_and_replay'], relocation)
    receipt = labels.load_json(source / 'receipt.json')
    if (receipt['schema'] != 'ejs01-campaign-verified-labels-v1'
            or receipt['status'] != 'verified_training_labels' or receipt['drive_scale'] != drive_scale
            or receipt['split'] != split
            or receipt['nominal_definition'] != NOMINAL_DEFINITION or receipt['nominal_start_s'] != 0.
            or receipt['calibrated_offset_cycles'] != -1
            or receipt['phase_summary']['command_phase_time_s'] != pilot['phase_time_s']
            or receipt['physical_horizon_s'] != pilot['score_end_s']
            or (receipt['coarse_dt_s'], receipt['fine_dt_s'], receipt['nominal_period_s'])
            != (run.DT, campaign.FINE_STEP_S, labels.PERIOD * run.DT)):
        raise ValueError('Verified nominal source does not match the calibrated clock and intervals')

    verified['label_sources'] = check_file(source / 'source.json', receipt['source'], relocation)
    recorded_sources = labels.load_json(source / 'source.json')
    if recorded_sources['split'] != split or recorded_sources['drive_scale'] != drive_scale:
        raise ValueError('Label and source split or drive scale bindings disagree')
    models, natives = {}, {}
    for key, grid, folder in (('coarse', 'C144', coarse), ('fine', 'F3', fine)):
        verified[f'{key}_receipt'] = check_file(folder / 'receipt.json', pilot[f'{key}_native_receipt'], relocation)
        pilot_sources = {name: relocated_fingerprint(item, relocation)
                         for name, item in pilot['pilot_sources'][key].items()}
        if (verified[f'{key}_receipt'] != recorded_sources[key]['receipt.json']
                or verify_pilot_source(folder, grid, clock) != pilot_sources):
            raise ValueError(f'Native source is not the one bound to this label set: {folder}')
        native = labels.load_json(folder / 'receipt.json')
        if (native.get('grid', grid) != grid or native['status'] != 'solved'
                or not native['physical_checks'] or not all(native['physical_checks'].values())
                or any(recorded_sources[key][name]['sha256'] != digest
                       for name, digest in native['source_hashes'].items())):
            raise ValueError(f'Native qualification or source hashes differ: {folder}')
        check_file(folder / 'mesh.npz', recorded_sources[key]['mesh.npz'], relocation)
        with np.load(folder / 'mesh.npz', allow_pickle=False) as archive:
            models[key] = dict(archive)
        natives[key] = native
        verified[key] = recorded_sources[key]

    for key, name in (('nominal', 'nominal_2us.npy'), ('projected_target', 'projected_target.npy'),
                      ('calibration', 'calibration.json')):
        verified[key] = check_file(source / name, receipt[key], relocation)
    replay = source / 'corrected_stock'
    verified['native_inverse_history'] = receipt['inverse_history']
    verified['replay'] = {
        name: check_file(replay / name, receipt['independent_native_replay'][name], relocation)
        for name in ('receipt.json', 'applied_receipt.json', 'target_replay_check.json', 'comparison.json')
    }
    if (verified['replay']['comparison.json'] != pilot['comparison']
            or not labels.load_json(replay / 'applied_receipt.json')['impulse_check_passed']):
        raise ValueError('Native truth replay proof disagrees with the qualification receipt')
    verify_gate_score(source)
    return pilot, receipt, verified, models, natives


def channel_layout(coarse, fine, natives, receipt):
    campaign.validate_pair(coarse, fine, natives['coarse'], natives['fine'])
    rubber, output, axes = probe.dofs(coarse)
    candidates = fine['rubber_nodes']
    distance, index = cKDTree(fine['coords_m'][candidates]).query(coarse['coords_m'][rubber])
    coarse_to_fine = dict(zip(rubber, candidates[index]))
    coarse_to_fine[output] = fine['master_nodes'][1]
    native_columns = [dict(node_id=node + 1, axis=axis, unit='N m' if axis == 'ZZ' else 'N')
                      for node, axis in axes]
    if receipt['nominal_columns'] != native_columns:
        raise ValueError('The verified load order disagrees with the native X/Y/ZZ axes')

    channels = []
    for column, (node, axis) in enumerate(axes):
        rotation = axis == 'ZZ'
        origin = 0. if rotation else float(coarse['coords_m'][node, ('X', 'Y').index(axis)])
        channels.append(dict(column=column, coarse_node_id=node + 1,
                             fine_node_id=int(coarse_to_fine[node] + 1), axis=axis,
                             frame='global', reference_origin=origin,
                             reference_q_unit='rad' if rotation else 'm',
                             reference_v_minus_unit='rad/s' if rotation else 'm/s',
                             nominal_impulse_unit='N m s' if rotation else 'N s',
                             effective_mass_unit='kg m^2' if rotation else 'kg',
                             reference_to_force_column=column))
    mass = effective_masses(coarse, natives['coarse']['output_actual_inertia_z_kg_m2'])
    return channels, mass, float(distance.max())


def clocks_for(pilot):
    dt = pilot['coarse_native_dt_s']
    last_step = round(pilot['native_end_s'] / dt)
    nominal_ticks = np.arange(0, last_step + 1, labels.PERIOD)
    intervals = np.minimum(nominal_ticks + labels.PERIOD, last_step + 1)
    feedback_clock = np.arange(last_step + 1) * dt
    return dict(nominal_start_s=nominal_ticks * dt, nominal_end_s=intervals * dt,
                nominal_effective_dt_s=(intervals - nominal_ticks) * dt,
                reference_q_time_s=np.arange(last_step + 2) * dt,
                feedback_time_s=feedback_clock, reference_v_minus_time_s=feedback_clock - .5 * dt)


def scoring_windows(pilot, comparison):
    swap = pilot['events']['fine']['reverse_flank_dominance_s']
    if swap is None:
        raise ValueError('The accepted run lacks the flank swap used for scoring')
    start, stop = pilot['phase_time_s'][2], pilot['phase_time_s'][4]
    windows = dict(full=(0., pilot['score_end_s']), around_flank_swap=(swap - .005, swap + .01),
                   reversal=(start, stop), hold=(pilot['drive_stop_s'], pilot['exact_hold_score_end_s']))
    result = {}
    for name, bounds in windows.items():
        actual = {
            lane: {channel: record['window_s'] for channel, record in scores.items()}
            for lane, scores in comparison['metrics'][name].items()
        }
        if any(not bounds[0] <= interval[0] < interval[1] <= bounds[1]
               for channels in actual.values() for interval in channels.values()):
            raise ValueError(f'Truth replay score clock exceeds the declared {name} window')
        result[name] = dict(available=True, physical_time_s=bounds, comparison_channel_bounds_s=actual)
    return result


def save_arrays(folder, source, clocks, width, receipt):
    nominal_rows = len(clocks['nominal_start_s'])
    q_rows, v_rows = len(clocks['reference_q_time_s']), len(clocks['feedback_time_s'])
    nominal_shape = (nominal_rows, width)
    nominal = np.load(source / 'nominal_2us.npy', mmap_mode='r', allow_pickle=False)
    q = np.load(source / 'projected_target.npy', mmap_mode='r', allow_pickle=False)
    if nominal.shape != nominal_shape or list(nominal_shape) != receipt['nominal_shape'] or nominal.dtype != '<f4':
        raise ValueError('Unexpected C144 nominal load shape or type')
    if q.shape != (q_rows, width) or q.dtype != '<f8' or np.any(q[0]) or np.any(nominal[0]):
        raise ValueError('Unexpected C144 reference layout or initially loaded state')

    impulse = np.lib.format.open_memmap(folder / 'nominal_impulse.npy', mode='w+',
                                        dtype='<f8', shape=nominal_shape)
    widths = clocks['nominal_effective_dt_s']
    for start in range(0, nominal_rows, BLOCK):
        span = slice(start, start + BLOCK)
        impulse[span] = nominal[span] * widths[span, None]
    impulse.flush()
    del impulse

    shutil.copyfile(source / 'projected_target.npy', folder / 'reference_q.npy')
    velocity = np.lib.format.open_memmap(folder / 'reference_v_minus.npy', mode='w+',
                                         dtype='<f8', shape=(v_rows, width))
    velocity[0] = 0.
    dt = receipt['coarse_dt_s']
    for start in range(1, v_rows, BLOCK):
        stop = min(v_rows, start + BLOCK)
        velocity[start:stop] = (q[start:stop] - q[start - 1:stop - 1]) / dt
    velocity.flush()
    del velocity
    np.savez(folder / 'clocks.npz', **clocks)
    readback = {name: np.load(folder / f'{name}.npy', mmap_mode='r', allow_pickle=False) for name in ARRAYS}
    audit_values(readback, clocks, dt, nominal=nominal)
    if run.digest(folder / 'reference_q.npy') != receipt['projected_target']['sha256']:
        raise ValueError('Compact reference does not reproduce the verified projected target')
    return {name: list(value.shape) for name, value in readback.items()}


def audit_values(arrays, clocks, dt, *, nominal=None):
    q, v, impulse = (arrays[name] for name in ('reference_q', 'reference_v_minus', 'nominal_impulse'))
    time = clocks['feedback_time_s']
    widths = clocks['nominal_effective_dt_s']
    if any(value.dtype != '<f8' or value.ndim != 1 or not np.isfinite(value).all() for value in clocks.values()):
        raise ValueError('Compact clocks must have finite float64 time axes')
    if (not np.array_equal(clocks['reference_q_time_s'][:len(time)], time)
            or not np.allclose(np.diff(clocks['reference_q_time_s']), dt, atol=1e-15, rtol=0.)
            or not np.array_equal(clocks['reference_v_minus_time_s'], time - .5 * dt)
            or not np.allclose(clocks['nominal_end_s'] - clocks['nominal_start_s'], widths, atol=1e-15, rtol=0.)
            or not np.array_equal(clocks['nominal_end_s'][:-1], clocks['nominal_start_s'][1:])
            or np.any(widths <= 0.) or len(widths) != len(impulse)
            or len(q) != len(time) + 1 or len(v) != len(time)
            or np.any(q[0]) or np.any(v[0]) or np.any(impulse[0])):
        raise ValueError('Compact clocks disagree with the calibrated intervals or old half step')
    for name, values in arrays.items():
        if values.dtype != '<f8':
            raise ValueError(f'Expected float64 compact array: {name}')
        for start in range(0, len(values), BLOCK):
            if not np.isfinite(values[start:start + BLOCK]).all():
                raise ValueError(f'Compact array is not finite: {name}')
    for start in range(1, len(v), BLOCK):
        stop = min(len(v), start + BLOCK)
        if not np.array_equal(v[start:stop], (q[start:stop] - q[start - 1:stop - 1]) / dt):
            raise ValueError('Compact old half-step velocity differs from the projected displacement update')
    if nominal is not None:
        for start in range(0, len(impulse), BLOCK):
            span = slice(start, start + BLOCK)
            restored = (impulse[span] / widths[span, None]).astype(nominal.dtype)
            if not np.array_equal(restored, nominal[span]):
                raise ValueError('Compact impulses do not round-trip the verified interval-mean force')


def load_compact(folder, *, verify_hash=True):
    """Read a published packet without accessing any retained native data."""
    folder = Path(folder)
    receipt = labels.load_json(folder / 'receipt.json')
    if (receipt['schema'] != SCHEMA or receipt['status'] != 'accepted' or receipt['split'] not in SPLITS
            or set(receipt['artifacts']) != set(ARTIFACTS)):
        raise ValueError(f'Invalid compact packet receipt: {folder}')
    metadata = labels.load_json(folder / 'metadata.json')
    if (any(metadata[key] != receipt[key] for key in ('schema', 'case_id', 'split', 'peak_speed_rad_s'))
            or metadata.get('drive_scale', 1.) != receipt.get('drive_scale', 1.)
            or metadata['parameters']['drive_scale'] != receipt.get('drive_scale', 1.)):
        raise ValueError(f'Compact case identity mismatch: {folder}')
    for name, entry in receipt['artifacts'].items():
        path = folder / name
        if path.stat().st_size != entry['bytes'] or (verify_hash and run.digest(path) != entry['sha256']):
            raise ValueError(f'Compact artifact fingerprint mismatch: {path}')
    arrays = {name: np.load(folder / f'{name}.npy', mmap_mode='r', allow_pickle=False) for name in ARRAYS}
    with np.load(folder / 'clocks.npz', allow_pickle=False) as archive:
        clocks = dict(archive)
    channels = metadata['channels']
    if (any(entry['column'] != i or entry['reference_to_force_column'] != i for i, entry in enumerate(channels))
            or len(metadata['effective_masses']) != len(channels)
            or any(value.ndim != 2 or list(value.shape) != metadata['array_shapes'][name]
                   or value.shape[1] != len(channels) for name, value in arrays.items())):
        raise ValueError(f'Compact arrays disagree with their channel layout: {folder}')
    audit_values(arrays, clocks, metadata['clock_conventions']['coarse_label_dt_s'])
    return metadata, clocks, arrays


def export(coarse, fine, source, output, case_id, split, peak_speed, *, drive_scale=1., original_pilot_case=None):
    if output.exists():
        raise FileExistsError(output)
    if any(output == folder or folder in output.parents or output in folder.parents
           for folder in (coarse, fine, source)):
        raise ValueError('Use a separate compact output folder')
    case_clock = configure(peak_speed, drive_scale)
    pilot, source_receipt, provenance, models, natives = source_records(
        coarse, fine, source, case_clock, split, original_pilot_case=original_pilot_case)
    channels, mass, mapping_error = channel_layout(models['coarse'], models['fine'], natives, source_receipt)
    clocks = clocks_for(pilot)
    windows = scoring_windows(pilot, labels.load_json(source / 'corrected_stock' / 'comparison.json'))
    identity = dict(schema=SCHEMA, case_id=case_id, split=split, peak_speed_rad_s=peak_speed)
    if drive_scale != 1.:
        identity['drive_scale'] = drive_scale
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.compact-', dir=output.parent) as scratch:
        stage = Path(scratch) / 'packet'
        stage.mkdir()
        shapes = save_arrays(stage, source, clocks, len(channels), source_receipt)
        binding = labels.load_json(coarse / 'speed_pilot.json')
        parameters = dict(command_peak_rad_s=peak_speed, command_peak_absolute_rad=binding['command_peak_absolute_rad'],
                          drive_scale=drive_scale, material='NBR80', material_sha256=binding['material_source_sha256'],
                          drive_phase_time_s=pilot['phase_time_s'], drive_stop_s=pilot['drive_stop_s'])
        if drive_scale != 1.:
            parameters['command_requested_peak_absolute_rad'] = case_clock['command_peak_absolute_rad']
        events = pilot['events']
        ordered_events = {grid: sorted((key for key in values if values[key] is not None), key=values.get)
                          for grid, values in events.items()}
        phase.phase_anchors([events['fine'][key] for key in phase.EVENTS])
        oracle.write_json(stage / 'metadata.json', dict(
            **identity, specification='GP shared training data v1 (2026-11-30)',
            generator=labels.fingerprint(Path(__file__)), array_shapes=shapes, channels=channels,
            parameters=parameters,
            model=dict(case='EJS01', coarse='C144', fine='F3', coarse_model_sha256=mesh_signature(models['coarse']),
                       fine_model_sha256=mesh_signature(models['fine']), material_map_max_error_m=mapping_error),
            effective_masses=mass.tolist(), pd_gains=dict(kp=float(feedback.GAINS[0]), kp_unit='s^-2',
                                                       kd=float(feedback.GAINS[1]), kd_unit='s^-1'),
            event_times_s=events, event_order=ordered_events, score_windows=windows,
            clock_conventions=dict(coarse_label_dt_s=run.DT, fine_requested_dt_s=pilot['fine_native_dt_s'],
                                   coarse_native_actual_dt_s=natives['coarse']['actual_dt_s'],
                                   fine_native_actual_dt_s=natives['fine']['actual_dt_s'],
                                   nominal_period_s=pilot['nominal_period_s'], feedback_period_s=run.DT,
                                   observation_end_s=pilot['score_end_s'], native_end_s=pilot['native_end_s'],
                                   start_force='Native initial CLOAD knot is zero. Effective width follows the calibrated discrete mean.',
                                   end_force='Final interval uses the verified native terminal knot convention.',
                                   nominal_definition=NOMINAL_DEFINITION,
                                   nominal_transport='Cumulative interval impulse; drive clock for output torque and contact phase for XY.',
                                   deployment_nominal_hold='Linear interpolation on the 2 us knot clock.',
                                   reference_interpolation='Linear between projected displacement samples.',
                                   reference_v_minus='Backward displacement difference over 1 us, initialized to zero at t=-0.5 us.',
                                   reference_terminal_support='One displacement sample beyond the feedback horizon for interpolation.',
                                   feedback_clock='Native coarse displacement update, with velocity on the prior half step.'),
            acceptance=dict(native_inverse_audit=source_receipt['inverse_audit'], native_truth_replay='passed',
                            projected_reference_sha256_verified=True, reconstructed_interval_force=True),
            provenance=provenance,
        ))
        artifacts = {}
        for name in ARTIFACTS:
            item = labels.fingerprint(stage / name)
            artifacts[name] = {key: item[key] for key in ('bytes', 'sha256')}
        oracle.write_json(stage / 'receipt.json', dict(**identity, status='accepted', artifacts=artifacts))
        load_compact(stage, verify_hash=False)
        stage.rename(output)
    print(f'{case_id} ({split}): compact packet accepted in {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coarse', type=Path, required=True)
    parser.add_argument('--fine', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--original-pilot-case', type=Path,
                        help='Original absolute case directory recorded in verified receipts for a relocated raw pilot')
    parser.add_argument('--output', type=f_output_path, required=True)
    parser.add_argument('--case-id', required=True)
    parser.add_argument('--split', choices=SPLITS, required=True)
    parser.add_argument('--peak-speed', type=float, required=True)
    parser.add_argument('--drive-scale', type=float, default=1.)
    args = parser.parse_args()
    export(args.coarse.resolve(), args.fine.resolve(), args.labels.resolve(), args.output.resolve(),
           args.case_id, args.split, args.peak_speed, drive_scale=args.drive_scale,
           original_pilot_case=args.original_pilot_case)


if __name__ == '__main__':
    main()
