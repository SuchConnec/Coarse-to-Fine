"""Advance PADTHR with online nominal GP and optional feedback."""

import argparse
import re
from pathlib import Path
import shutil
import subprocess

import numpy as np

import threshold_gp_replay as fixed
import threshold_replay as replay


ROOT = replay.RUNS / 'threshold_autonomous_gp_tilt18_F16_01'
DLL = 'threshold_autonomous_gp_userwi.dll'
MODEL = 'nominal_gp.bin'
STRIDE = 5
DT = fixed.DT
LANES = ('nominal_gp', 'nominal_gp_feedback')
FEEDBACK_MODES = {'global': 1, 'plate': 2, 'plate-balanced': 3}
STARTER = 'starter_groups'
NOMINAL_MODEL_DIR = 'model_w01_tolerance'
# Rotation changes the solver's lumped-mass arithmetic at the roundoff level.
PULSE_FORCE_ATOL_N = 1e-10


def prepare(root, *, starter_dll=None):
    folder = root / STARTER
    folder.mkdir(parents=True, exist_ok=False)
    base = replay.threshold.build_starter(replay.SMALL)
    histories = ['/TH/NODE/20', 'Master angular velocity', replay.BASE.fields('VRZ'),
                 replay.BASE.fields(replay.MASTER+1, 0), '/TH/RBODY/21',
                 'Native moment from body slaves', replay.BASE.fields('MZ'), replay.BASE.fields(1)]
    groups = [line for node in replay.INDEPENDENT for line in replay.BASE.group(
        2000 + int(node), f'Independent moving node {node+1}', [node])]
    deck = base[:base.rfind('/END')] + '\n'.join([*histories, *groups, '/USERWI', '/END', ''])
    if any(line.startswith(('/CLOAD', '/IMP')) for line in deck.splitlines()):
        raise ValueError('Autonomous deck must have no nominal load curves or imposed motion')
    (folder/f'{replay.CASE}_0000.rad').write_text(deck, encoding='ascii', newline='\n')
    (folder/f'{replay.CASE}_0001.rad').write_text(replay.engine(), encoding='ascii', newline='\n')
    np.savez_compressed(folder/'model.npz', **replay.SMALL)
    if starter_dll is None:
        starter_dll = fixed.PAIR/'nominal_kick'/fixed.ANCHOR_DLL
    shutil.copyfile(starter_dll, folder/fixed.ANCHOR_DLL)
    wall = replay.BASE.execute(folder, 'starter_win64.exe',
                              ['-i', f'{replay.CASE}_0000.rad', '-np', '1', '-dylib', fixed.ANCHOR_DLL],
                              'starter.log', timeout=300)
    listing = (folder/f'{replay.CASE}_0000.out').read_text(errors='replace')
    if re.findall(r'(\d+) ERROR\(S\)', listing)[-1:] != ['0']:
        raise ValueError('Starter rejected the clean USERWI deck')
    inertia = re.search(r'NEW INERTIA xx yy zz\s+\S+\s+\S+\s+(\S+)', listing)
    if inertia is None or not np.isfinite(float(inertia[1])) or float(inertia[1]) <= 0.:
        raise ValueError('Missing native plate inertia')
    restart = folder/f'{replay.CASE}_0000_0001.rst'
    replay.BASE.write_json(folder/'receipt.json', dict(status='native_prepared', starter_wall_s=wall,
                           tilt_deg=float(replay.SMALL['tilt_deg']),
                           starter_sha256=replay.sha(folder/f'{replay.CASE}_0000.rad'),
                           restart_sha256=replay.sha(restart), plate_Izz_kg_m2=float(inertia[1]),
                           native_load_curves=0, imposed_motion_cards=0))


def nominal_trace(folder, *, preload=False):
    count = len(replay.DOFS)
    path = folder/'nominal_applied.f64'
    shape = (replay.STEPS+1, 3+count)
    if path.stat().st_size != np.prod(shape)*8:
        raise ValueError('Unexpected nominal-force audit dimensions')
    trace = (np.fromfile(path, dtype='<f8').reshape(shape) if preload
             else np.memmap(path, mode='r', dtype='<f8', shape=shape))
    np.testing.assert_array_equal(trace[:, 0], np.arange(replay.STEPS+1))
    np.testing.assert_allclose(trace[:, 1], trace[:, 0]*DT, rtol=0., atol=5e-12)
    if not np.isfinite(trace).all():
        raise ValueError('Non-finite applied nominal force')
    return trace


def archive_applied(folder, config, live):
    nominal = nominal_trace(folder)
    pulse = fixed.callback_trace(folder, config)
    original = fixed.callback_trace(fixed.PAIR/'nominal_kick', config)
    np.testing.assert_allclose(pulse[0, 4], original[0, 4], rtol=0., atol=PULSE_FORCE_ATOL_N)
    np.testing.assert_array_equal(pulse[1:, 4], 0.)
    if not live:
        np.testing.assert_array_equal(pulse[1:, 6:], 0.)
    forces = nominal[:, 3:].copy()
    update = forces[0:replay.STEPS:STRIDE]
    deltas = forces[:-1].reshape(len(update), STRIDE, len(replay.DOFS)) - update[:, None]
    hold_error = float(np.max(np.abs(deltas)))
    if hold_error > 1e-10:
        raise ValueError('Applied nominal force changed inside a 2 us interval')
    del deltas
    first, last = config['kick_cycle'], config['end_cycle']
    forces[first:last+1, :2*len(replay.FREE)] += pulse[:, 6:]
    if live:
        updates = pulse[1::config['feedback_update_every_native_steps'], 6:]
        if not np.any(updates):
            raise ValueError('Expected nonzero applied feedback')
        np.testing.assert_allclose(updates, pulse[2::config['feedback_update_every_native_steps'], 6:],
                                   rtol=0., atol=1e-10)
    np.savez_compressed(folder/'applied_load.npz', loads=forces, time_s=np.arange(replay.STEPS+1)*DT,
                        nominal_hold_steps=STRIDE, nominal_hold_interval_s=DT*STRIDE,
                        node_ids=[node+1 for node, _ in replay.DOFS], dof=[axis for _, axis in replay.DOFS])
    return dict(nominal_prediction_count=len(update), nominal_hold_error_N_or_Nm=hold_error,
                nominal_callback_work_J=float(nominal[-1, 2]), pulse_feedback_callback_work_J=float(pulse[-1, 5]),
                pulse_impulse_Ns=float(pulse[0, 4]*DT), maximum_nominal_torque_Nm=float(np.max(np.abs(forces[:, -1])))), forces[:, -1].copy()


def angular_audit(folder, inertia, torque):
    _, _, histories = replay.read_history(folder)
    count = replay.STEPS + 1
    omega = replay.BASE.channels(histories[20], [12], [replay.MASTER+1])[:count, 0, 0]
    slave = replay.BASE.channels(histories[21], [6], [1])[:count, 0, 0]
    dt = np.full(replay.STEPS, DT)
    dt[0] *= .5
    impulse = np.r_[0., np.cumsum(torque[:-1]*dt)]
    budget = inertia*(omega-omega[0]) - (slave-slave[0]) - impulse
    return dict(plate_Izz_kg_m2=inertia, maximum_angular_impulse_residual_Nms=float(np.max(np.abs(budget))),
                maximum_torque_impulse_Nms=float(np.max(np.abs(impulse))))


def run_lane(root, lane, resume, nominal_model, phase, starter=None,
             feedback_mode='global', diagnostic_oracle_phase=False):
    folder = root / lane
    starter = starter or root / STARTER
    training = fixed.read_json(nominal_model/'nominal_training.json')
    phase_receipt = fixed.read_json(phase/'training.json')
    init = fixed.read_json(starter/'receipt.json')
    live = lane == LANES[1]
    expected_frame = 'global' if feedback_mode == 'global' else 'plate'
    phase_uses_fine = bool(phase_receipt.get('uses_heldout_fine_reference', False))
    if phase_uses_fine != diagnostic_oracle_phase or (diagnostic_oracle_phase and not live):
        raise ValueError('A held-out fine phase is allowed only in an explicit feedback diagnostic')
    if live and phase_receipt.get('coordinate_frame', 'global') != expected_frame:
        raise ValueError('Feedback phase coordinates do not match the requested feedback mode')
    config = fixed.original_config()
    tilt = float(replay.SMALL['tilt_deg'])
    if (float(init.get('tilt_deg', 18.)) != tilt
            or float(training.get('predicted_angle_deg', 18.)) != tilt
            or float(phase_receipt.get('predicted_angle_deg', 18.)) != tilt):
        raise ValueError('The restart, nominal model, and phase model must target the same tilt')
    if 'training_angles_deg' in training:
        training_angles = training['training_angles_deg']
        if (tilt in training_angles
                or replay.sha(nominal_model/'nominal_training.json') != phase_receipt.get('nominal_training_sha256')
                or (not diagnostic_oracle_phase and training_angles != phase_receipt.get('training_angles_deg'))):
            raise ValueError('The nominal prediction and feedback phase must bind to the frozen model')
    model_sha = replay.sha(nominal_model/MODEL)
    if model_sha != training['model_sha256'] or init['native_load_curves'] != 0:
        raise ValueError('Nominal model or truth-free restart does not match its receipt')
    slopes = phase_receipt['slope_coefficients_kp_kd'] if live else [0., 0.]
    phase_sha = phase_receipt['phase_anchor']['sha256'] if live else None
    source = Path(__file__).with_name('threshold_autonomous_gp_userwi.c')
    receipt = dict(status='running', method=lane, elements=len(replay.SMALL['quad']), tilt_deg=tilt,
                   dt_s=DT, end_s=fixed.END, restart_sha256=init['restart_sha256'],
                   nominal_source='online_wendland_gp_posterior', nominal_model_sha256=model_sha,
                   nominal_model_training=str((nominal_model/'nominal_training.json').resolve()),
                   fine_states_or_true_nominal_loads_read_by_engine=phase_uses_fine,
                   diagnostic_oracle_phase=diagnostic_oracle_phase,
                   feedback_mode=feedback_mode if live else None,
                   feedback_phase_training=str((phase/'training.json').resolve()) if live else None,
                   nominal_update_s=STRIDE*DT, feedback_update_s=2*DT if live else None,
                   feedback_phase_sha256=phase_sha, slopes=slopes, kick_time_s=config['kick_cycle']*DT,
                   callback_source_sha256=replay.sha(source))
    if resume:
        previous = fixed.read_json(folder/'receipt.json')
        if any(previous.get(key) != receipt[key] for key in ('method', 'restart_sha256', 'nominal_model_sha256',
                                                           'feedback_phase_sha256', 'callback_source_sha256')):
            raise ValueError('Resume requires the same staged model and callback')
        if 'NORMAL TERMINATION' not in (folder/f'{replay.CASE}_0001.out').read_text(errors='replace'):
            raise ValueError('Resume requires a normally completed Engine run')
        receipt['engine_wall_s'] = previous['engine_wall_s']
    else:
        folder.mkdir(parents=True, exist_ok=False)
        for name in (f'{replay.CASE}_0000.rad', f'{replay.CASE}_0001.rad',
                     f'{replay.CASE}_0000_0001.rst', 'model.npz'):
            shutil.copyfile(starter/name, folder/name)
        shutil.copyfile(nominal_model/MODEL, folder/MODEL)
        if live:
            if replay.sha(phase/fixed.PHASE_FILE) != phase_sha:
                raise ValueError('Frozen feedback phase table changed')
            shutil.copyfile(phase/fixed.PHASE_FILE, folder/fixed.PHASE_FILE)
        mode = FEEDBACK_MODES[feedback_mode] if live else 0
        fixed.write_config(folder, config, config['kick_dv_m_s'], mode, *slopes)
        with (folder/'threshold_pd.cfg').open('a', encoding='ascii', newline='\n') as stream:
            stream.write(f'{replay.MASTER+1}\n')
            if mode in (2, 3):
                nodes = replay.SMALL['grid']
                stream.write(f'{nodes[0,-1,0]+1} {nodes[1,-1,-1]+1}\n')
        gcc = shutil.which('gcc')
        if not gcc:
            raise FileNotFoundError('MinGW-w64 GCC')
        subprocess.run([gcc, '-std=c11', '-O2', '-Wall', '-Wextra', '-Wno-unused-parameter',
                        '-Werror', '-shared', str(source), '-o', str(folder/DLL)], cwd=folder,
                       check=True, timeout=120)
    path = folder/'receipt.json'
    try:
        replay.BASE.write_json(path, receipt)
        if not resume:
            receipt['engine_wall_s'] = fixed.execute_engine(folder, DLL)
        receipt['callback_audit'], torque = archive_applied(folder, config, live)
        receipt['torque_audit'] = angular_audit(folder, init['plate_Izz_kg_m2'], torque)
        physical = replay.audit_forward(folder)
        replay.BASE.write_json(folder/'audit.json', physical)
        if physical['cload_cards'] != 0 or physical['imposed_motion_cards'] != 0:
            raise ValueError('Native load cards or imposed motion in autonomous run')
        receipt['physical_checks_passed'] = all(physical['checks'].values())
        receipt['status'] = 'native_completed'
    except BaseException as error:
        receipt.update(status='failed', error=str(error))
        raise
    finally:
        replay.BASE.write_json(path, receipt)
    print(lane, receipt['callback_audit'], receipt['torque_audit'], flush=True)


def compare_lanes(root, nominal_model):
    folders = [root/lane for lane in LANES]
    receipts = [fixed.read_json(folder/'receipt.json') for folder in folders]
    if any(receipt['status'] != 'native_completed' for receipt in receipts):
        raise ValueError('Need both completed native solves')
    for key in ('restart_sha256', 'nominal_model_sha256', 'kick_time_s'):
        if receipts[0][key] != receipts[1][key]:
            raise ValueError(f'Paired inputs differ for {key}')
    config = fixed.original_config()
    through_pulse = config['kick_cycle'] + 1
    histories = [replay.read_history(folder)[2] for folder in folders]
    for group in (3, 4, 5, 20, 21):
        left, right = (history[group]['data'][:through_pulse] for history in histories)
        np.testing.assert_array_equal(left, right)
    traces = [nominal_trace(folder) for folder in folders]
    maximum = max(float(np.max(np.abs(traces[0][start:start+4096, 3:] - traces[1][start:start+4096, 3:])))
                  for start in range(0, replay.STEPS+1, 4096))
    if maximum > 1e-10:
        raise ValueError('The two solves received different nominal predictions')
    original = fixed.callback_trace(fixed.PAIR/'nominal_kick', config)
    for folder in folders:
        np.testing.assert_allclose(fixed.callback_trace(folder, config)[0, 6:], original[0, 6:],
                                   rtol=0., atol=PULSE_FORCE_ATOL_N)
    prediction_error = verify_kernel_prediction(nominal_model/MODEL, traces[0])
    replay.BASE.write_json(root/'paired_receipt.json', dict(lanes=dict(zip(LANES, receipts)),
                           identical_motion_and_native_contact_through_pulse=True,
                           max_applied_nominal_force_difference_N_or_Nm=maximum,
                           max_applied_vs_python_gp_prediction_N_or_Nm=prediction_error,
                           pulse_force_comparison_to_18deg_absolute_tolerance_N=PULSE_FORCE_ATOL_N))


def verify_kernel_prediction(path, trace):
    from threshold_nominal_gp_train import HEADER, MAGIC, SECTION, predict
    from train_w01_autonomous_gp import Segment

    maximum = 0.
    previous_stop = 0
    with path.open('rb') as stream:
        magic, components, native_steps, bins, dt, sections = HEADER.unpack(stream.read(HEADER.size))
        if (magic, components, native_steps, bins, dt) != (MAGIC, len(replay.DOFS), STRIDE,
                                                           replay.STEPS//STRIDE, STRIDE*DT):
            raise ValueError('Unexpected GP model header')
        for _ in range(sections):
            start, stop, first, stride, count = SECTION.unpack(stream.read(SECTION.size))
            if start != previous_stop or not start < stop <= bins:
                raise ValueError('Non-contiguous GP model sections')
            centers = first + stride*np.arange(count)
            coefficients = np.fromfile(stream, dtype='<f8', count=count*components).reshape(count, components)
            indices = np.arange(start, stop)
            expected = predict(Segment(start, stop, stride, centers, coefficients), indices)
            actual = trace[indices*STRIDE, 3:]
            maximum = max(maximum, float(np.max(np.abs(expected-actual))))
            previous_stop = stop
        if previous_stop != bins or stream.read(1) or maximum > 1e-9:
            raise ValueError(f'Native nominal force differs from the GP posterior: max error {maximum:g}')
    return maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lane', choices=('prepare', *LANES, 'compare'))
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--tilt-deg', type=float, default=18.)
    parser.add_argument('--nominal-model-dir', type=Path)
    parser.add_argument('--phase-model', type=Path, default=fixed.ROOT/'model')
    parser.add_argument('--starter-dir', type=Path, help='Use this matching prepared native restart')
    parser.add_argument('--feedback-mode', choices=FEEDBACK_MODES, default='global')
    parser.add_argument('--diagnostic-oracle-phase', action='store_true',
                        help='Allow an explicitly marked diagnostic phase derived from the held fine mesh')
    parser.add_argument('--resume', action='store_true', help='Re-audit a normally completed Engine run')
    args = parser.parse_args()
    replay.configure_case(args.tilt_deg, fixed.END, DT)
    root = args.root.resolve()
    nominal_model = args.nominal_model_dir or root/NOMINAL_MODEL_DIR
    if args.lane == 'prepare':
        prepare(root)
    elif args.lane == 'compare':
        compare_lanes(root, nominal_model)
    else:
        run_lane(root, args.lane, args.resume, nominal_model, args.phase_model, args.starter_dir,
                 args.feedback_mode, args.diagnostic_oracle_phase)


if __name__ == '__main__':
    main()
