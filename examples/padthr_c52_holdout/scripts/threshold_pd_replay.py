"""Paired 18-degree nominal-force replay with a native small kick and reference PD."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

import threshold_replay as replay


DT = 4e-7
SOURCE = Path(__file__).with_name('threshold_pd_userwi.c')
DLL = 'threshold_pd_userwi.dll'


def compact_knots(values, native_times, hold_steps):
    """Keep both ends of each constant block and the explicit end guard."""
    held = values[:-1].reshape(-1, hold_steps, values.shape[1])
    if not np.array_equal(held, np.broadcast_to(held[:, :1], held.shape)):
        raise ValueError('Expected a constant nominal force in each 2 us block')
    starts = np.arange(0, len(values)-1, hold_steps)
    knots = np.r_[np.column_stack((starts, starts+hold_steps-1)).ravel(), len(values)-1]
    # The only linearly interpolated transition is between adjacent native ticks.
    if hold_steps <= 1 or not np.all(np.diff(knots) > 0):
        raise ValueError('Expected more than one native step per nominal force block')
    return values[knots], native_times[knots]


def target_frames(reference, kick):
    model = replay.source_model(reference)
    factor = (model['grid'].shape[1]-1)//4
    shared = np.r_[model['grid'][:, ::factor, ::factor].ravel(), int(model['master'])]
    if not np.array_equal(model['initial_m'][shared], replay.SMALL['initial_m']):
        raise ValueError('Reference and coarse material points do not coincide')
    _, _, histories = replay.read_history(reference)
    data = histories[4]
    if data['codes'][:4] != [1, 2, 4, 5]:
        raise ValueError('Unexpected reference displacement/velocity channel order')
    tail = slice(kick, replay.STEPS+1)
    columns = {int(id): j for j, id in enumerate(data['entity_ids'])}
    gather = [columns[int(id)+1] for id in shared[replay.FREE]]
    frames = data['data'][tail][:, gather, :4].astype('<f8')
    frames[..., :2] += replay.SMALL['initial_m'][replay.FREE]
    return frames


def prepared_target_frames(path, reference, kick):
    receipt = json.loads(path.with_name('prep_receipt.json').read_text(encoding='utf-8'))
    if Path(receipt['source_reference']).resolve() != reference.resolve():
        raise ValueError('Prepared feedback target belongs to a different reference')
    frames = np.load(path, mmap_mode='r', allow_pickle=False)
    expected = (replay.STEPS+2, len(replay.SMALL['initial_m']), 4)
    if frames.dtype != np.dtype('<f8') or frames.shape != expected:
        raise ValueError('Expected prepared XY position and half-step velocity on the native replay clock')
    np.testing.assert_allclose(frames[0, :, :2], replay.SMALL['initial_m'], rtol=0., atol=1e-10)
    return np.ascontiguousarray(frames[kick:replay.STEPS+1][:, replay.FREE, :])


def smoke_target(kick):
    t = np.arange(kick, replay.STEPS+1) * DT
    frames = np.zeros((len(t), len(replay.FREE), 4), dtype='<f8')
    frames[..., :2] = replay.SMALL['initial_m'][replay.FREE]
    frames[..., 1] -= (replay.BASE.SPEED * t + .5 * replay.BASE.GRAVITY * t*t)[:, None]
    frames[..., 3] -= (replay.BASE.SPEED + replay.BASE.GRAVITY * (t-.5*DT))[:, None]
    return frames


def write_decks(folder, values, times):
    starter = folder / f'{replay.CASE}_0000.rad'
    replay.write_loading(starter, values, times, False)
    with starter.open('r+b') as stream:
        stream.seek(-5, 2)
        if stream.read() != b'/END\n':
            raise ValueError('Unexpected starter terminator')
        stream.seek(-5, 2)
        stream.write(b'/USERWI\n/END\n')
    (folder / f'{replay.CASE}_0001.rad').write_text(replay.engine(), encoding='ascii', newline='\n')
    np.savez_compressed(folder/'model.npz', **replay.SMALL)


def starter_restart(folder):
    gcc = shutil.which('gcc')
    if not gcc:
        raise FileNotFoundError('MinGW-w64 GCC')
    subprocess.run([gcc, '-std=c11', '-O2', '-Wall', '-Wextra', '-Wno-unused-parameter', '-Werror',
                    '-shared', str(SOURCE), '-o', str(folder/DLL)], cwd=folder, check=True, timeout=120)
    replay.BASE.execute(folder, 'starter_win64.exe',
                        ['-i', f'{replay.CASE}_0000.rad', '-np', '1', '-dylib', DLL], 'starter.log', timeout=2000)
    with (folder/f'{replay.CASE}_0000.out').open('rb') as stream:
        stream.seek(max(0, (folder/f'{replay.CASE}_0000.out').stat().st_size - 100000))
        if b'0 ERROR(S)' not in stream.read():
            raise RuntimeError('Starter did not accept the native feedback deck')


def audit_callback(folder, config, target, nominal_values, nominal_times):
    kick = config['kick_cycle']
    stop = replay.STEPS + 1
    trace = np.fromfile(folder/'pd_applied.f64', dtype='<f8').reshape(-1, 6 + 2*len(replay.FREE))
    np.testing.assert_array_equal(trace[:, 0], np.arange(kick, stop))
    t, _, histories = replay.read_history(folder)
    np.testing.assert_allclose(trace[:, 1], t[kick:stop], rtol=0., atol=5e-12)
    data = histories[4]
    lookup = {int(id): j for j, id in enumerate(data['entity_ids'])}
    state = data['data'][kick:stop][:, [lookup[i+1] for i in replay.FREE], :4].astype(float)
    state[..., :2] += replay.SMALL['initial_m'][replay.FREE]
    deltas = state - target
    q_rms, v_rms = [np.sqrt(np.mean((deltas[..., sl]**2).sum(axis=-1), axis=1))
                    for sl in (slice(0, 2), slice(2, 4))]
    np.testing.assert_allclose(trace[:, 2], q_rms, rtol=0., atol=1e-8)
    velocity_phase_difference = np.abs(trace[:, 3] - v_rms)
    mismatches = np.flatnonzero(velocity_phase_difference > 2e-7)
    if config['target_reference'] == 'analytic pre-contact ballistic smoke' and len(mismatches):
        raise ValueError('Ballistic smoke velocity did not match the callback phase')
    pulse_id = config['kick_external_id'] - 1
    pulse_col = int(2*np.flatnonzero(replay.FREE == pulse_id)[0] + config['kick_axis_zero_based'])
    actual = trace[:, 6:]
    actual_mass = trace[0, 4] * DT / config['kick_dv_m_s']
    np.testing.assert_allclose(actual_mass, replay.BASE.cell_mass(replay.SMALL)[pulse_id], rtol=1e-6, atol=0.)
    if not config['feedback_enabled']:
        np.testing.assert_array_equal(actual[1:], 0.)
    np.testing.assert_allclose(actual[0, pulse_col], trace[0, 4], rtol=0, atol=0)
    np.testing.assert_array_equal(np.delete(actual[0], pulse_col), 0.)
    # Reuse the original audits with the actually applied USERWI contributions.
    values = nominal_values.copy()
    values[kick:stop, :actual.shape[1]] += actual
    np.savez_compressed(folder/'applied_load.npz', loads=values, time_s=nominal_times,
                        nominal_hold_steps=5, nominal_hold_interval_s=2e-6,
                        feedback_update_every_native_steps=config['feedback_update_every_native_steps'],
                        node_ids=np.array([node+1 for node, _ in replay.DOFS]),
                        dof=np.array([axis for _, axis in replay.DOFS]))
    feedback = actual[1:-1].reshape(-1, len(replay.FREE), 2)
    report = dict(matched_callback_samples=len(trace), max_callback_displacement_rms_difference_m=float(np.max(abs(trace[:,2]-q_rms))),
                  strict_velocity_channel_phase_matches=not len(mismatches),
                  velocity_phase_tolerance_m_s=2e-7, velocity_phase_mismatch_count=len(mismatches),
                  velocity_phase_mismatch_times_s=trace[mismatches, 1].tolist(),
                  max_callback_half_step_velocity_rms_difference_m_s=float(velocity_phase_difference.max()),
                  kick_node_mass_kg=float(actual_mass), kick_force_n=float(trace[0, 4]),
                  kick_impulse_n_s=float(trace[0,4]*DT), user_work_j=float(trace[-1,5]),
                  max_abs_feedback_component_n=float(np.max(abs(feedback))),
                  feedback_net_impulse_xy_n_s=(DT*feedback.sum(axis=(0, 1))).tolist(),
                  feedback_max_abs_dof_impulse_n_s=float(DT*np.max(abs(feedback.sum(axis=0)))))
    for name, start, end in (('first_25us_after_pulse', 0., 25e-6), ('next_200us', 25e-6, 225e-6)):
        choose = ((trace[:, 1]-trace[0, 1]) >= start-1e-12) & ((trace[:, 1]-trace[0, 1]) <= end+1e-12)
        if np.any(choose):
            report[name] = dict(q_rms_m=float(np.sqrt(np.mean(q_rms[choose]**2))),
                                v_rms_m_s=float(np.sqrt(np.mean(v_rms[choose]**2))))
    return report


def run(args):
    replay.configure_case(18., .0005 if args.smoke else .074, DT)
    prepared = args.prepared_trajectory.resolve() if args.prepared_trajectory is not None else None
    if prepared is not None and (args.smoke or args.inverse is None):
        raise ValueError('A prepared feedback target requires its completed inverse probe')
    root = replay.RUNS / args.name
    if not args.resume:
        root.mkdir(parents=True, exist_ok=False)
    kick = round((.0001 if args.smoke else args.kick_ms/1e3)/DT)
    times = np.arange(replay.STEPS+1)*DT
    if not 0 < kick < replay.STEPS-2 or not np.isfinite(args.kick_dv) or args.kick_dv == 0.:
        raise ValueError('Choose a finite nonzero kick and a native pulse time inside the scoring window')
    kick_external = int(replay.SMALL['grid'][1, 2, 8])+1
    if args.smoke:
        values = np.zeros((len(times), len(replay.DOFS)))
        target = smoke_target(kick)
        nominal_source = None
    else:
        if args.inverse is None:
            with np.load(args.nominal, allow_pickle=False) as data:
                values = data['loads']
                np.testing.assert_array_equal(data['time_s'], times)
                np.testing.assert_array_equal(data['node_ids'], [node+1 for node, _ in replay.DOFS])
                np.testing.assert_array_equal(data['dof'], [axis for _, axis in replay.DOFS])
                if data['hold_steps'] != 5:
                    raise ValueError('Expected the 2 us nominal correction tape')
            nominal_source = str(args.nominal.resolve())
        else:
            probe = json.loads((args.inverse/'receipt.json').read_text(encoding='utf-8'))
            if probe.get('status') != 'native_completed' or probe.get('stage') != 'inverse_probe':
                raise ValueError('Expected a completed stock inverse probe')
            with np.load(args.inverse/'target.npz', allow_pickle=False) as probe_target:
                if Path(str(probe_target['target_source'])).resolve() != args.reference.resolve():
                    raise ValueError('Inverse probe and PD teacher use different reference trajectories')
                inverse_prepared = (Path(str(probe_target['prepared_trajectory'])).resolve()
                                    if 'prepared_trajectory' in probe_target else None)
                if inverse_prepared != prepared:
                    raise ValueError('Inverse probe and PD teacher use different prepared motions')
            extracted_values, _ = replay.extract(args.inverse)
            values = replay.hold_loads(extracted_values, 5)
            nominal_source = str(args.inverse.resolve())
        if args.resume:
            target = np.fromfile(root/'nominal_kick/target_free_xy.f64', dtype='<f8').reshape(-1, len(replay.FREE), 4)
        elif prepared is not None:
            target = prepared_target_frames(prepared, args.reference, kick)
        else:
            target = target_frames(args.reference, kick)
    if values.shape != (len(times), len(replay.DOFS)) or not np.isfinite(values).all() or not np.isfinite(target).all():
        raise ValueError('Unexpected nominal tape or target shape/data')
    nominal_digest = hashlib.sha256(np.ascontiguousarray(values, dtype='<f8')).hexdigest()

    control = root/'nominal_kick'
    pd = root/'pd_kick'
    if not args.resume:
        control.mkdir()
        write_decks(control, *compact_knots(values, times, hold_steps=5))
        target.tofile(control/'target_free_xy.f64')
        starter_restart(control)
        pd.mkdir()
        for name in (f'{replay.CASE}_0000.rad', f'{replay.CASE}_0001.rad', f'{replay.CASE}_0000_0001.rst',
                     DLL, 'target_free_xy.f64', 'model.npz'):
            shutil.copyfile(control/name, pd/name)

    receipts = {}
    for folder, enabled in ((control, False), (pd, True)):
        kp, kd = (args.kp, args.kd) if enabled else (0., 0.)
        config = dict(kick_cycle=kick, end_cycle=replay.STEPS, kick_external_id=kick_external,
                      kick_axis_zero_based=1, feedback_update_every_native_steps=2,
                      feedback_enabled=enabled, kp_s_minus_2=kp, kd_s_minus_1=kd, kick_dv_m_s=args.kick_dv,
                      nominal_source=nominal_source, nominal_f64_loads_sha256=nominal_digest,
                      target_reference='analytic pre-contact ballistic smoke' if args.smoke else str(args.reference.resolve()))
        if prepared is not None:
            config.update(prepared_trajectory=str(prepared),
                          target_free_xy_sha256=hashlib.sha256(target).hexdigest())
        cfg_text = (f'{kick} {replay.STEPS} {kick_external} 1 2 {int(enabled)} {kp} {kd} {args.kick_dv}\n'
                    + ' '.join(str(i+1) for i in replay.FREE)+'\n')
        cfg = folder/'threshold_pd.cfg'
        receipt_file = folder/'receipt.json'
        engine_listing = folder/f'{replay.CASE}_0001.out'
        receipt = dict(status='running', elements=len(replay.SMALL['quad']), dt_s=DT, end_s=replay.END,
                       tilt_deg=18., callback_config=config)
        completed_output = args.resume and engine_listing.is_file()
        if completed_output:
            previous = json.loads(receipt_file.read_text(encoding='utf-8'))
            if (cfg.read_text(encoding='ascii') != cfg_text or previous['callback_config'] != config
                    or 'NORMAL TERMINATION' not in engine_listing.read_text(errors='replace')):
                raise ValueError('Resume requires an unchanged, normally completed Engine branch')
            receipt.update(engine_wall_s=previous['engine_wall_s'],
                           original_postcheck_error=previous.get('error'))
        else:
            cfg.write_text(cfg_text, encoding='ascii')
        replay.BASE.write_json(receipt_file, receipt)
        try:
            if not completed_output:
                receipt['engine_wall_s'] = replay.BASE.execute(folder, 'engine_win64.exe',
                        ['-i', f'{replay.CASE}_0001.rad', '-norst', '-dylib', DLL], 'engine.log', timeout=2000)
            if 'NORMAL TERMINATION' not in engine_listing.read_text(errors='replace'):
                raise RuntimeError('Native Engine did not terminate normally')
            receipt['callback_audit'] = audit_callback(folder, config, target, values, times)
            if not args.smoke:
                replay.BASE.write_json(folder/'audit.json', replay.audit_forward(folder))
            receipt['status'] = 'native_completed'
        except BaseException as error:
            receipt.update(status='failed', error=str(error))
            raise
        finally:
            replay.BASE.write_json(receipt_file, receipt)
        receipts[folder.name] = receipt
        print(folder.name, receipt['callback_audit'], flush=True)
    observed = [r['callback_audit']['kick_impulse_n_s'] for r in receipts.values()]
    np.testing.assert_array_equal(observed, np.full(2, observed[0]))
    replay.BASE.write_json(root/'paired_receipt.json', receipts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--smoke', action='store_true', help='Run the native callback on a pre-contact ballistic window')
    parser.add_argument('--resume', action='store_true', help='Finalize completed branches and run the missing branch of the prepared pair')
    parser.add_argument('--nominal', type=Path, default=replay.RUNS/'threshold_replay_tilt18_F2_hold2us_free01/applied_load.npz')
    parser.add_argument('--inverse', type=Path, help='Build the same 2 us tape directly from a completed inverse probe')
    parser.add_argument('--reference', type=Path, default=replay.RUNS/'threshold_replay_tilt18_F2_dt040_74ms_01')
    parser.add_argument('--prepared-trajectory', type=Path,
                        help='Prepared native-clock XY position and half-step velocity used by the inverse probe')
    parser.add_argument('--kick-ms', type=float, default=59.6)
    parser.add_argument('--kick-dv', type=float, default=.010)
    parser.add_argument('--kp', type=float, default=1e8)
    parser.add_argument('--kd', type=float, default=2e4)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
