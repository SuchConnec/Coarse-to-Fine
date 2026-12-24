"""Run the unperturbed nominal anchor and native GP feedback controls for PADTHR."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

import threshold_replay as replay


DT, END = 4e-7, .074
PAIR = replay.RUNS / 'threshold_pd_tilt18_F16_pair01'
ROOT = replay.RUNS / 'threshold_gp_tilt18_F16_01'
ANCHOR_DLL = 'threshold_pd_userwi.dll'
FEEDBACK_DLL = 'threshold_gp_userwi.dll'
PHASE_FILE = 'phase_anchor_xy.f64'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def original_config():
    baseline = {key: read_json(PAIR / f'{key}_kick' / 'receipt.json') for key in ('nominal', 'pd')}
    for receipt in baseline.values():
        if receipt['status'] != 'native_completed' or receipt['dt_s'] != DT or receipt['end_s'] != END:
            raise ValueError('Need the completed baseline pair on this native clock')
    nominal, pd = [baseline[key]['callback_config'] for key in ('nominal', 'pd')]
    for key in ('kick_cycle', 'kick_external_id', 'kick_axis_zero_based', 'kick_dv_m_s',
                'end_cycle', 'feedback_update_every_native_steps', 'nominal_f64_loads_sha256'):
        if nominal[key] != pd[key]:
            raise ValueError(f'Mismatched baseline {key}')
    return pd


def write_config(folder, config, pulse_dv, mode, slope_q, slope_v):
    controls = (config['kick_cycle'], config['end_cycle'], config['kick_external_id'],
                config['kick_axis_zero_based'], config['feedback_update_every_native_steps'],
                mode, slope_q, slope_v, pulse_dv)
    ids = ' '.join(str(node + 1) for node in replay.FREE)
    (folder / 'threshold_pd.cfg').write_text(' '.join(map(str, controls)) + '\n' + ids + '\n',
                                            encoding='ascii', newline='\n')


def stage_restart(folder):
    baseline = PAIR / 'nominal_kick'
    folder.mkdir(parents=True, exist_ok=False)
    for name in (f'{replay.CASE}_0000.rad', f'{replay.CASE}_0001.rad',
                 f'{replay.CASE}_0000_0001.rst', 'model.npz'):
        shutil.copyfile(baseline / name, folder / name)


def execute_engine(folder, dll):
    seconds = replay.BASE.execute(folder, 'engine_win64.exe',
                                   ['-i', f'{replay.CASE}_0001.rad', '-norst', '-dylib', dll],
                                   'engine.log', timeout=2000)
    if 'NORMAL TERMINATION' not in (folder / f'{replay.CASE}_0001.out').read_text(errors='replace'):
        raise RuntimeError('The native Engine did not terminate normally')
    return seconds


def callback_trace(folder, config):
    first, last = config['kick_cycle'], config['end_cycle']
    trace = np.memmap(folder / 'pd_applied.f64', mode='r', dtype='<f8',
                      shape=(last-first+1, 6+2*len(replay.FREE)))
    np.testing.assert_array_equal(trace[:, 0], np.arange(first, last+1))
    np.testing.assert_allclose(trace[:, 1], trace[:, 0]*DT, rtol=0., atol=5e-12)
    return trace


def archive_applied_load(folder, config, trace):
    source = PAIR / 'nominal_kick'
    original_trace = callback_trace(source, config)
    pulse, end = config['kick_cycle'], config['end_cycle']
    with np.load(source / 'applied_load.npz', allow_pickle=False) as data:
        nominal = data['loads']
        times = data['time_s']
        ids, dof = data['node_ids'], data['dof']
        np.testing.assert_array_equal(times, np.arange(end+1)*DT)
        np.testing.assert_array_equal(ids, [node+1 for node, _ in replay.DOFS])
        np.testing.assert_array_equal(dof, [axis for _, axis in replay.DOFS])
        if int(data['nominal_hold_steps']) != 5:
            raise ValueError('Expected a 2 us nominal force table')
    columns = 2*len(replay.FREE)
    if np.any(original_trace[1:, 6:]):
        raise ValueError('Non-pulse force in the baseline nominal callback')
    nominal[pulse, :columns] -= original_trace[0, 6:]
    digest = hashlib.sha256(np.ascontiguousarray(nominal, dtype='<f8')).hexdigest()
    if digest != config['nominal_f64_loads_sha256']:
        raise ValueError('Recovered force table differs from the baseline nominal force')
    nominal[pulse:end+1, :columns] += trace[:, 6:]
    np.savez_compressed(folder / 'applied_load.npz', loads=nominal, time_s=times, node_ids=ids, dof=dof,
                        nominal_hold_steps=5, nominal_hold_interval_s=2e-6,
                        feedback_update_every_native_steps=config['feedback_update_every_native_steps'])


def anchor(folder, config, resume):
    receipt_file = folder / 'receipt.json'
    receipt = dict(status='running', method='unperturbed_nominal', nominal_source=str(PAIR/'nominal_kick'),
                   nominal_f64_loads_sha256=config['nominal_f64_loads_sha256'],
                   end_s=END, dt_s=DT, kick_dv_m_s=0.)
    if resume:
        previous = read_json(receipt_file)
        receipt['engine_wall_s'] = previous['engine_wall_s']
    else:
        stage_restart(folder)
        shutil.copyfile(PAIR / 'nominal_kick' / ANCHOR_DLL, folder / ANCHOR_DLL)
        write_config(folder, config, 0., 0, 0., 0.)
        # The stock nominal callback reads a diagnostic tape even with pulse and feedback zero.
        # Supply zero diagnostics so the anchor requires no fine state file.
        rows = config['end_cycle'] - config['kick_cycle'] + 1
        with (folder / 'target_free_xy.f64').open('wb') as stream:
            stream.truncate(rows*len(replay.FREE)*4*8)
    try:
        replay.BASE.write_json(receipt_file, receipt)
        if not resume:
            receipt['engine_wall_s'] = execute_engine(folder, ANCHOR_DLL)
        trace = callback_trace(folder, config)
        np.testing.assert_array_equal(trace[:, 6:], 0.)
        archive_applied_load(folder, config, trace)
        audit = replay.audit_forward(folder)
        replay.BASE.write_json(folder/'audit.json', audit)
        if not all(audit['checks'].values()):
            raise ValueError('The unperturbed anchor failed a native physical check')
        receipt['status'] = 'native_completed'
    except BaseException as error:
        receipt.update(status='failed', error=str(error))
        raise
    finally:
        replay.BASE.write_json(receipt_file, receipt)
    print(folder.name, receipt, flush=True)


def verify_landing_start(folder, config):
    pulse = config['kick_cycle']
    time, _, groups = replay.read_history(folder)
    original_time, _, original = replay.read_history(PAIR/'nominal_kick')
    np.testing.assert_array_equal(time[:pulse+1], original_time[:pulse+1])
    for index in (3, 4, 5):  # RWALL, pad and plate motion, TYPE24.
        np.testing.assert_array_equal(groups[index]['entity_ids'], original[index]['entity_ids'])
        np.testing.assert_array_equal(groups[index]['data'][:pulse+1], original[index]['data'][:pulse+1])
    return groups[4]


def audit_feedback(folder, config, trace, phase, slopes, live):
    original = callback_trace(PAIR/'nominal_kick', config)
    np.testing.assert_array_equal(trace[0, 4:], original[0, 4:])
    np.testing.assert_array_equal(trace[1:, 4], 0.)
    state = verify_landing_start(folder, config)
    start, stop = config['kick_cycle'] + 1, config['end_cycle'] + 1
    stride = config['feedback_update_every_native_steps']
    lookup = {int(node): i for i, node in enumerate(state['entity_ids'])}
    cols = [lookup[int(node)+1] for node in replay.FREE]
    if state['codes'][:4] != [1, 2, 4, 5]:
        raise ValueError('Unexpected native state history order')
    past = state['data'][start:stop:stride][:, cols, :4].astype(float)
    past[..., :2] += replay.SMALL['initial_m'][replay.FREE]
    phase_update = phase[::stride]
    delta = past - phase_update[..., :4]
    rms = np.sqrt(np.mean(np.sum(delta.reshape(len(delta), len(replay.FREE), 2, 2)**2,
                                 axis=3), axis=1))
    np.testing.assert_allclose(trace[1::stride, 2], rms[:, 0], rtol=0., atol=1e-8)
    mismatch = np.abs(trace[1::stride, 3] - rms[:, 1]) > 2e-7

    acc = phase_update[..., 4:].copy()
    if live:
        acc += slopes[0]*delta[..., :2] + slopes[1]*delta[..., 2:4]
    masses = replay.BASE.cell_mass(replay.SMALL)[replay.FREE]
    expected = acc * masses[None, :, None]
    applied = trace[1:, 6:].reshape(-1, len(replay.FREE), 2)
    updates = applied[::stride]
    repeated = updates[np.arange(len(applied))//stride]
    np.testing.assert_allclose(repeated, applied, rtol=0., atol=1e-10)
    error = updates - expected
    if live:
        # The engine sees full-precision state. At wall impulses some archived velocity
        # records are at a different phase, as measured in the direct-PD baseline.
        np.testing.assert_allclose(updates[~mismatch], expected[~mismatch], rtol=0., atol=2e-3)
    else:
        np.testing.assert_allclose(updates, expected, rtol=1e-6, atol=1e-10)
    return dict(pulse_impulse_Ns=float(trace[0, 4]*DT),
                identical_native_state_and_contact_through_pulse=True,
                update_clock_s=DT*stride, feedback_update_count=len(updates),
                max_held_force_difference_N=float(np.max(np.abs(applied-repeated))),
                archived_velocity_phase_threshold_m_s=2e-7,
                archived_velocity_phase_mismatch_updates=int(mismatch.sum()),
                max_force_difference_from_archived_state_N=float(np.max(np.abs(error))),
                max_force_difference_without_velocity_phase_mismatch_N=float(np.max(np.abs(error[~mismatch]))),
                callback_work_J=float(trace[-1, 5]))


def feedback(folder, root, config, live, resume, retry):
    model = root / 'model'
    training_path = model / 'training.json'
    training = read_json(training_path)
    slopes = training['slope_coefficients_kp_kd']
    phase_src = model / PHASE_FILE
    phase_digest = replay.sha(phase_src)
    expected_shape = [config['end_cycle']-config['kick_cycle'], len(replay.FREE), 6]
    if (training['phase_anchor']['sha256'] != phase_digest
            or training['phase_anchor']['shape'] != expected_shape
            or phase_src.stat().st_size != np.prod(expected_shape)*8
            or training['nominal_f64_loads_sha256'] != config['nominal_f64_loads_sha256']
            or Path(training['training_pair']['unperturbed_nominal_anchor']).resolve() != root/'anchor'):
        raise ValueError('The phase model does not match the frozen clock, force table, or anchor')
    if not np.all(np.isfinite(slopes)) or min(-np.asarray(slopes)) <= 0.:
        raise ValueError('Expected negative fitted position and velocity slopes')
    config_for_run = {**config, 'feedback_enabled': live, 'training': str(training_path.resolve()),
                      'fitted_slopes': slopes, 'phase_file_sha256': phase_digest,
                      'reads_fine_state_at_runtime': False}
    source = Path(__file__).with_name('threshold_gp_userwi.c')
    receipt = dict(status='running', method='gp_feedback' if live else 'phase_bias_only',
                   elements=len(replay.SMALL['quad']), dt_s=DT, end_s=END, tilt_deg=18.,
                   callback_config=config_for_run, callback_source_sha256=replay.sha(source))
    if resume:
        previous = read_json(folder/'receipt.json')
        if (previous['callback_config'] != config_for_run or replay.sha(folder/PHASE_FILE) != phase_digest
                or 'NORMAL TERMINATION' not in (folder/f'{replay.CASE}_0001.out').read_text(errors='replace')):
            raise ValueError('Resume requires an unchanged, normally completed Engine run')
        receipt['engine_wall_s'] = previous['engine_wall_s']
    else:
        if retry:
            previous = read_json(folder/'receipt.json')
            if (previous['status'] != 'failed' or previous['callback_config'] != config_for_run
                    or replay.sha(folder/PHASE_FILE) != phase_digest
                    or 'NORMAL TERMINATION' in (folder/f'{replay.CASE}_0001.out').read_text(errors='replace')):
                raise ValueError('Retry requires the same staged files and a failed Engine run')
            failed = folder/'failed_attempt'
            failed.mkdir(exist_ok=False)
            for name in ('receipt.json', 'engine.log', f'{replay.CASE}_0001.out',
                         f'{replay.CASE}T01', 'pd_applied.f64', FEEDBACK_DLL):
                if (folder/name).exists():
                    (folder/name).rename(failed/name)
        else:
            stage_restart(folder)
            shutil.copyfile(phase_src, folder/PHASE_FILE)
            write_config(folder, config, config['kick_dv_m_s'], int(live), *slopes)
        gcc = shutil.which('gcc')
        if not gcc:
            raise FileNotFoundError('MinGW-w64 GCC')
        subprocess.run([gcc, '-std=c11', '-O2', '-Wall', '-Wextra',
                        '-Wno-unused-parameter', '-Werror', '-shared', str(source),
                        '-o', str(folder/FEEDBACK_DLL)], cwd=folder, check=True, timeout=120)
    try:
        replay.BASE.write_json(folder/'receipt.json', receipt)
        if not resume:
            receipt['engine_wall_s'] = execute_engine(folder, FEEDBACK_DLL)
        trace = callback_trace(folder, config)
        phase = np.memmap(folder/PHASE_FILE, mode='r', dtype='<f8',
                          shape=(config['end_cycle']-config['kick_cycle'], len(replay.FREE), 6))
        receipt['callback_audit'] = audit_feedback(folder, config, trace, phase, slopes, live)
        archive_applied_load(folder, config, trace)
        physical = replay.audit_forward(folder)
        replay.BASE.write_json(folder/'audit.json', physical)
        receipt['physical_checks_passed'] = all(physical['checks'].values())
        receipt['status'] = 'native_completed'
    except BaseException as error:
        receipt.update(status='failed', error=str(error))
        raise
    finally:
        replay.BASE.write_json(folder/'receipt.json', receipt)
    print(folder.name, receipt['callback_audit'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lane', choices=('anchor', 'gp_kick', 'bias_kick'))
    parser.add_argument('--root', type=Path, default=ROOT)
    run_modes = parser.add_mutually_exclusive_group()
    run_modes.add_argument('--resume', action='store_true', help='Re-audit a normally completed Engine run')
    run_modes.add_argument('--retry', action='store_true', help='Retry a failed staged feedback solve')
    args = parser.parse_args()
    replay.configure_case(18., END, DT)
    root = args.root.resolve()
    config = original_config()
    folder = root / args.lane
    if args.lane == 'anchor':
        if args.retry:
            parser.error('--retry is for the feedback branches')
        anchor(folder, config, args.resume)
    else:
        feedback(folder, root, config, args.lane == 'gp_kick', args.resume, args.retry)


if __name__ == '__main__':
    main()
