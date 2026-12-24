"""Generate and audit one full PADTHR angle on a requested nested coarse mesh."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

import certify_threshold as certification
import threshold_active_fine as fine_workflow
import threshold_active_mesh as mesh
import threshold_f16_target as target
import threshold_pd_replay as pd
import threshold_replay as replay
import threshold_tilt_gp_score as scoring


NOMINAL_STEPS = 5
# The archived C104 raw baseline already exceeds these two limits. They
# remain hard requirements for the fine solution and corrected trajectory.
RAW_BASELINE_DIAGNOSTICS = {'energy_residual_below_2pct', 'fore_node_gap_above_minus_5um'}


class PhysicalGateError(RuntimeError):
    """Completed data failed a declared physical or replay gate."""


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def stage_seed(source, destination):
    history = f'{replay.CASE}T01'
    receipt = read_json(source/'receipt.json')
    if receipt['status'] != 'reference_run_completed' or not receipt.get('t01_sha256'):
        raise ValueError(f'Unverified fine seed {source}')
    if not destination.exists():
        partial = destination.with_name(f'{destination.name}.copying')
        partial.mkdir(parents=True, exist_ok=False)
        for name in (history, 'model.npz', 'receipt.json', 'audit.json', 'engine.log', 'starter.log',
                     *(f'{replay.CASE}_{run:04}.{ext}' for run in (0, 1) for ext in ('rad', 'out'))):
            shutil.copy2(source/name, partial/name)
        if replay.sha(partial/history) != receipt['t01_sha256']:
            raise ValueError(f'Fine seed history hash failed at {partial}')
        replay.BASE.write_json(partial/'copy_receipt.json', dict(source=str(source.resolve()),
                                                                    history_sha256=receipt['t01_sha256']))
        partial.rename(destination)
    cached = read_json(destination/'copy_receipt.json')
    if cached['history_sha256'] != receipt['t01_sha256']:
        raise ValueError(f'Previous fine seed at {destination} does not match {source}')
    return destination


def completed(folder):
    receipt = read_json(folder/'receipt.json')
    listing = folder/f'{replay.CASE}_0001.out'
    if receipt['status'] != 'native_completed' or 'NORMAL TERMINATION' not in listing.read_text(errors='replace'):
        raise RuntimeError(f'Incomplete or failed native trajectory at {folder}')
    if (receipt['dt_s'], receipt['end_s'], receipt['elements'], receipt['tilt_deg']) != (
            replay.DT, replay.END, len(replay.SMALL['quad']), float(replay.SMALL['tilt_deg'])):
        raise ValueError(f'Trajectory configuration has changed: {folder}')


def nominal_bins(force):
    """Return the held loads, physical starts, effective durations and impulses."""
    if replay.STEPS % NOMINAL_STEPS or not np.isclose(NOMINAL_STEPS*replay.DT, 2e-6, rtol=0., atol=1e-14):
        raise ValueError('Fixed 2 us bins must contain exactly five native steps and tile the full horizon')
    if force.shape != (replay.STEPS+1, len(replay.DOFS)) or not np.isfinite(force).all():
        raise ValueError('Expected finite native inverse loads including the final guard row')
    weights = np.full(replay.STEPS, replay.DT)
    weights[0] *= .5
    starts = np.arange(0, replay.STEPS, NOMINAL_STEPS)
    durations = np.add.reduceat(weights, starts)
    original = np.add.reduceat(force[:replay.STEPS]*weights[:, None], starts, axis=0)
    held = replay.hold_loads(force, NOMINAL_STEPS)
    np.testing.assert_allclose(held[starts]*durations[:, None], original, rtol=1e-13, atol=1e-19)
    return held, starts, durations, original


def compact_forward(folder, inverse, data):
    force, inertia = replay.extract(inverse)
    held, starts, durations, original = nominal_bins(force)
    time = np.arange(len(held))*replay.DT
    knots, knot_time = pd.compact_knots(held, time, NOMINAL_STEPS)
    replay.start(folder, replay.SMALL, 'active_sampling_true_force_free',
                 lambda path: replay.write_loading(path, knots, knot_time, False), timeout=1200.)
    ids, directions = map(np.array, zip(*replay.DOFS))
    np.savez_compressed(folder/'applied_load.npz', loads=held, time_s=time,
                        node_ids=ids.astype(int)+1, dof=directions,
                        hold_steps=NOMINAL_STEPS, hold_interval_s=NOMINAL_STEPS*replay.DT,
                        inverse_run=str(inverse.resolve()), plate_Izz_kg_m2=inertia)
    np.savez_compressed(data/'nominal_2us.npz', force_N_or_Nm=held[starts], impulse_Ns_or_Nms=original,
                        node_ids=ids.astype(int)+1, dof=directions,
                        interval_start_s=time[starts], durations_s=durations)
    replay.BASE.write_json(folder/'audit.json', replay.audit_forward(folder, loads=held))


def motion(folder, clock, fine=False):
    model = replay.source_model(folder)
    nodes = replay.shared_material_nodes(model)
    time, global_history, groups = (replay.BASE.history(folder/f'{replay.CASE}T01', preload=True) if fine
                                    else replay.read_history(folder, preload=True))
    series = groups[4]
    if series['codes'][:4] != [1, 2, 4, 5]:
        raise ValueError(f'Unexpected native motion fields at {folder}')
    lookup = {int(node): col for col, node in enumerate(series['entity_ids'])}
    cols = [lookup[int(node)+1] for node in nodes]
    velocity_time = time-.5*global_history[:, 6]
    if not np.all(np.diff(velocity_time) > 0):
        raise ValueError(f'Nonmonotonic half-step velocity time at {folder}')
    q = certification.sample_block(time, series['data'][..., :2], clock, cols)
    v = certification.sample_block(velocity_time, series['data'][..., 2:4], clock, cols)
    x = q+model['initial_m'][nodes]
    local_q, local_v = target.local_state(x, v)
    if not all(np.isfinite(a).all() for a in (q, v, local_q, local_v)):
        raise ValueError(f'Nonfinite shared-node motion in {folder}')
    impulses, _, _ = replay.force_packets(time, groups)
    impulse = np.stack([np.interp(clock, time, a) for a in impulses.reshape(len(time), 4).T], axis=1)
    return dict(local_q=local_q, local_v=local_v, global_q=q[:, replay.FREE],
                global_v=v[:, replay.FREE], impulse=impulse.reshape(len(clock), 2, 2),
                position_m=x, interpolated_v_m_s=v)


def assess(data, fine, raw_path, free_path, *, phase_mode='legacy'):
    clock = np.arange(round(replay.END/scoring.SCORE_DT)+1)*scoring.SCORE_DT
    fine_state = motion(fine, clock, fine=True)
    windows, events = scoring.event_windows(fine_state, clock, mode=phase_mode)
    if 'front_touch' not in windows:
        raise PhysicalGateError('Fine trajectory does not contain sustained forefoot contact')
    if phase_mode == 'legacy' and 'shared_support' not in windows:
        raise PhysicalGateError('Fine trajectory does not contain the required shared-support window')
    if phase_mode == 'multi':
        events['source'] = 'Native F16 training reference impulse sampled on the physical scoring clock'
    runs = {name: motion(path, clock) for name, path in (('raw', raw_path), ('oracle_free', free_path))}
    rows = {}
    motion_pass = True
    joint_pass = True
    for name, bounds in windows.items():
        choose = scoring.mask(clock, bounds)
        scores = {}
        for key, run in runs.items():
            payload = {field: certification.rms_metrics(run[field][choose], fine_state[field][choose],
                                                        clock[choose])['rms_error']
                       for field in ('local_q', 'local_v', 'global_q', 'global_v')}
            forces = certification.force_metrics(run, fine_state, clock, *bounds, scoring.FORCE_DT)
            scores[key] = dict(**payload, heel_fy=forces['heel']['vertical_rms_error_n'],
                               forefoot_fy=forces['forefoot']['vertical_rms_error_n'])
        raw, oracle = scores['raw'], scores['oracle_free']
        kinematic = all(oracle[field] < raw[field] for field in ('local_q', 'local_v'))
        combined = kinematic and all(oracle[field] <= raw[field] for field in ('heel_fy', 'forefoot_fy'))
        motion_pass &= kinematic
        joint_pass &= combined
        rows[name] = dict(**scores, motion_improved=kinematic, joint_improved=combined)

    report = dict(window_s=windows, fine_events=events, score=rows, motion_pass=motion_pass,
                  joint_load_transfer_pass=joint_pass)
    if phase_mode == 'legacy':
        front = events['sustained_forefoot_intervals_s'][0]
        rear_restart = events['sustained_heel_intervals_s'][1][0]
        shared_start, shared_stop = windows['shared_support']
        native_fy = fine_state['impulse'][:, :, 1]
        j = np.column_stack([np.interp([shared_start, shared_stop], clock, v) for v in native_fy.T])
        report['acquisition_features'] = dict(forefoot_start_s=front[0], rear_resupport_s=rear_restart,
            shared_duration_s=shared_stop-shared_start, shared_forefoot_impulse_Ns=float(j[1, 1]-j[0, 1]),
            shared_local_velocity_rms_m_s=float(np.sqrt(np.mean(
                np.sum(fine_state['local_v'][scoring.mask(clock, windows['shared_support'])]**2, axis=2)))))
    else:
        report['phase_mode'] = phase_mode
        front = events['sustained_forefoot_intervals_s'][0]
        impulse = fine_state['impulse'][:, 1, 1]
        j = np.interp(windows['front_touch'], clock, impulse)
        report['acquisition_features'] = dict(forefoot_start_s=front[0],
            front_touch_forefoot_impulse_Ns=float(j[1]-j[0]),
            front_touch_local_velocity_rms_m_s=float(np.sqrt(np.mean(np.sum(
                fine_state['local_v'][scoring.mask(clock, windows['front_touch'])]**2, axis=2)))),
            whole_local_velocity_rms_m_s=float(np.sqrt(np.mean(np.sum(fine_state['local_v']**2, axis=2)))))
    np.savez_compressed(data/'physical_20us.npz', time_s=clock, node_ids=replay.FREE+1,
                        **{f'{lane}_{field}': values for lane, block in dict(reference=fine_state, **runs).items()
                           for field, values in block.items()})
    return report


def case(folder, fine, angle, count, *, raw=None, phase_mode='legacy', end_s=mesh.END, wide_angle=False):
    if phase_mode not in ('legacy', 'multi'):
        raise ValueError(f'Unknown contact phase mode: {phase_mode}')
    mesh.configure(angle, count, end=end_s, wide_angle=wide_angle)
    fine_receipt = None
    if wide_angle or end_s != mesh.END:
        # Target reconstruction will stream and hash this history before inversion.
        fine_receipt = fine_workflow.fine_native_check(fine, angle, end_s=end_s, wide_angle=wide_angle,
                                                       phase_mode=phase_mode, hash_history=False)
    folder.mkdir(parents=True, exist_ok=True)
    raw = folder/'coarse_raw' if raw is None else raw
    data, prepared, inverse, forward = (folder/name for name in ('data', 'target', 'inverse', 'oracle_free'))
    data.mkdir(exist_ok=False)
    if not raw.exists():
        mesh.run_raw(raw, angle, count, end=end_s, wide_angle=wide_angle)
    completed(raw)
    zero = np.zeros((replay.STEPS, len(replay.DOFS)))
    raw_audit = replay.audit_forward(raw, loads=zero)
    replay.BASE.write_json(folder/'raw_audit.json', raw_audit)
    failed_raw = [key for key, ok in raw_audit['checks'].items()
                  if not ok and key not in RAW_BASELINE_DIAGNOSTICS]
    if failed_raw:
        raise PhysicalGateError(f'Raw coarse trajectory failed: {failed_raw}')
    target.prepare(fine, prepared)
    fine_sha256 = read_json(prepared/'prep_receipt.json')['source_history_sha256']
    if fine_receipt is not None and fine_sha256 != fine_receipt['t01_sha256']:
        raise ValueError(f'Fine reference history no longer matches its receipt: {fine}')
    target.inverse(prepared, inverse)
    completed(inverse)
    compact_forward(forward, inverse, data)
    completed(forward)
    audit = read_json(forward/'audit.json')
    report = assess(data, fine, raw, forward, phase_mode=phase_mode)
    failed_replay = [key for key, ok in audit['checks'].items() if not ok]
    report.update(tilt_deg=angle, coarse_elements=count, coarse_grid=list(replay.SMALL['grid'].shape),
                  free_points=len(replay.FREE), native_dt_s=replay.DT, nominal_update_s=NOMINAL_STEPS*replay.DT,
                  source_fine=str(fine.resolve()),
                  source_fine_t01_sha256=fine_sha256,
                  raw_source=str(raw.resolve()), raw_checks=raw_audit['checks'],
                  raw_baseline_diagnostic_failures=sorted(
                      key for key in RAW_BASELINE_DIAGNOSTICS if not raw_audit['checks'][key]),
                  replay_checks=audit['checks'], replay_failed_checks=failed_replay,
                  acceptance='accepted' if not failed_replay and report['motion_pass'] else 'rejected')
    if wide_angle or end_s != mesh.END or phase_mode != 'legacy':
        report.update(end_s=end_s, wide_angle_placement=wide_angle,
                      nominal_bin_count=replay.STEPS//NOMINAL_STEPS,
                      nominal_first_effective_duration_s=(NOMINAL_STEPS-.5)*replay.DT)
    replay.BASE.write_json(folder/'case_score.json', report)
    if report['acceptance'] != 'accepted':
        raise PhysicalGateError(f'True-force replay failed: checks={failed_replay}, motion={report["motion_pass"]}')
    return report


if __name__ == '__main__':
    import os
    import traceback

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--fine-source', type=Path, required=True)
    parser.add_argument('--fine-copy', type=Path)
    parser.add_argument('--angle', type=float, required=True)
    parser.add_argument('--elements', type=int, choices=(52, 104), required=True)
    parser.add_argument('--reuse-raw', type=Path)
    parser.add_argument('--phase-mode', choices=('legacy', 'multi'), default='legacy')
    parser.add_argument('--end', type=float, default=mesh.END)
    parser.add_argument('--wide-angle', action='store_true')
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    status = args.folder/'case_status.json'
    def record(state, **fields):
        path = status.with_suffix('.tmp')
        replay.BASE.write_json(path, dict(state=state, pid=os.getpid(), **fields))
        path.replace(status)
    try:
        record('running')
        fine = (stage_seed(args.fine_source, args.fine_copy) if args.fine_copy is not None else args.fine_source)
        case(args.folder, fine, args.angle, args.elements, raw=args.reuse_raw, phase_mode=args.phase_mode,
             end_s=args.end, wide_angle=args.wide_angle)
        record('accepted')
    except PhysicalGateError as error:
        record('physics_rejected', error=str(error))
        raise
    except Exception as error:
        record('failed', error=str(error), traceback=traceback.format_exc())
        raise
