"""Freeze C52 GP predictions and run the two entire-angle native holdouts."""

import argparse
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
from scipy.interpolate import CubicHermiteSpline

import threshold_active_campaign as campaign
import threshold_active_mesh as mesh
import threshold_autonomous_gp_replay as native
import threshold_f16_target as target
import threshold_gp_replay as common
import threshold_replay as replay


HERE = Path(__file__).resolve().parent
SOURCE = HERE/'threshold_autonomous_gp_userwi.c'
DLL = 'threshold_active_c52_userwi.dll'
ANGLES = (18.25, 19.75)
SLOPES = (-1.e8, -2.e4)


def compile_callback(folder):
    gcc = shutil.which('gcc')
    if not gcc:
        raise FileNotFoundError('MinGW-w64 GCC is needed for the native C52 feedback callback')
    path = folder/DLL
    subprocess.run([gcc, '-std=c11', '-O2', '-Wall', '-Wextra', '-Wno-unused-parameter', '-Werror',
                    '-DFREE_NODES=56', '-DPAD_ACTIVE_TAPE', '-shared', str(SOURCE), '-o', str(path)],
                   cwd=folder, check=True, timeout=120)
    return path


def config():
    return dict(kick_cycle=1, end_cycle=replay.STEPS, kick_external_id=int(replay.FREE[0])+1,
                kick_axis_zero_based=1, feedback_update_every_native_steps=2)


def write_phase(path, time, q, v):
    expected = (len(time), len(replay.FREE), 2)
    if q.shape != expected or v.shape != expected:
        raise ValueError('Predicted plate-frame reference has the wrong shape')
    if not np.isfinite(q).all() or not np.isfinite(v).all() or np.max(np.abs(q[0])) > 1.e-9:
        raise ValueError('Invalid predicted plate-frame reference or initial displacement')
    initial = replay.SMALL['initial_m'][None]
    phi, _ = target.rotation_state(initial, np.zeros_like(initial))
    relative = initial[:, replay.FREE] - initial[:, replay.MASTER, None]
    offset = target.rotated(relative, -phi)[0]
    spline = CubicHermiteSpline(time, q, v, axis=0, extrapolate=False)
    with path.open('wb') as stream:
        for first in range(2, replay.STEPS+1, 4096):
            ticks = np.arange(first, min(first+4096, replay.STEPS+1))*replay.DT
            anchor = np.zeros((len(ticks), len(replay.FREE), 6), dtype='<f8')
            anchor[..., :2] = offset + spline(ticks)
            anchor[..., 2:4] = spline(ticks-.5*replay.DT, nu=1)
            if not np.isfinite(anchor).all():
                raise ValueError('Reference does not cover the native position and half-step velocity clocks')
            anchor.tofile(stream)


def prepare_predictions(folder, prediction):
    with np.load(prediction, allow_pickle=False) as pred:
        np.testing.assert_equal(float(pred['angle_deg']), float(replay.SMALL['tilt_deg']))
        np.testing.assert_array_equal(pred['node_ids'], replay.FREE+1)
        np.testing.assert_array_equal(pred['force_node_ids'], [node+1 for node, _ in replay.DOFS])
        np.testing.assert_array_equal(pred['dof'], [axis for _, axis in replay.DOFS])
        np.testing.assert_allclose(pred['interval_start_s'], np.arange(replay.STEPS//5)*2.e-6,
                                   atol=1.e-13, rtol=0.)
        np.testing.assert_allclose(pred['time_s'], np.arange(3701)*20.e-6, atol=1.e-13, rtol=0.)
        forces = np.ascontiguousarray(pred['force_N_or_Nm'], dtype='<f8')
        write_phase(folder/common.PHASE_FILE, pred['time_s'], pred['local_q'], pred['local_v'])
    if forces.shape != (replay.STEPS//5, len(replay.DOFS)) or not np.isfinite(forces).all():
        raise ValueError('Expected finite C52 nominal predictions at all 2 us bins')
    forces.tofile(folder/'nominal_bins.f64')
    return forces


def audit_lane(folder, controls, forces, live):
    nominal = native.nominal_trace(folder)
    pd = common.callback_trace(folder, controls)
    applied = nominal[:, 3:].copy()
    peak_delta = 0.
    for first in range(0, len(applied), 2048):
        stop = min(first+2048, len(applied))
        bins = np.minimum(np.arange(first, stop)//5, len(forces)-1)
        peak_delta = max(peak_delta, float(np.max(np.abs(applied[first:stop] - forces[bins]))))
    if peak_delta > 1.e-10:
        raise RuntimeError(f'Native nominal input differs from the frozen GP by {peak_delta:g}')
    np.testing.assert_array_equal(pd[:, 4], 0.)
    np.testing.assert_array_equal(pd[0, 6:], 0.)
    feedback = pd[1:, 6:]
    if live:
        if not np.any(feedback):
            raise RuntimeError('The active PD lane applied zero feedback')
        paired = 2*(len(feedback)//2)
        np.testing.assert_allclose(feedback[:paired:2], feedback[1:paired:2], atol=1.e-10, rtol=0.)
        applied[2:, :len(replay.FREE)*2] += feedback
    else:
        np.testing.assert_array_equal(feedback, 0.)
    physical = replay.audit_forward(folder, loads=applied)
    campaign.save(folder/'audit.json', physical)
    return dict(max_native_nominal_delta=peak_delta,
                max_abs_feedback_N=float(np.max(np.abs(feedback))),
                nominal_work_J=float(nominal[-1, 2]), feedback_work_J=float(pd[-1, 5]),
                nominal_prediction_bins=len(forces), feedback_update_cycles=2 if live else None,
                physical_checks_passed=all(physical['checks'].values()))


def replay_lane(root, lane, dll, forces, *, phase_source=None):
    live = lane in ('reference_pd', 'intercept_pd')
    folder = root/lane
    folder.mkdir()
    starter = root/native.STARTER
    for filename in (f'{replay.CASE}_0000.rad', f'{replay.CASE}_0001.rad',
                     f'{replay.CASE}_0000_0001.rst', 'model.npz'):
        shutil.copy2(starter/filename, folder/filename)
    shutil.copy2(dll, folder/DLL)
    shutil.copy2(root/'nominal_bins.f64', folder/'nominal_bins.f64')
    controls = config()
    if live:
        phase_source = root/common.PHASE_FILE if phase_source is None else phase_source
        shutil.copy2(phase_source, folder/common.PHASE_FILE)
    common.write_config(folder, controls, 0., 2 if live else 0, *(SLOPES if live else (0., 0.)))
    with (folder/'threshold_pd.cfg').open('a', encoding='ascii', newline='\n') as stream:
        stream.write(f'{replay.MASTER+1}\n')
        if live:
            stream.write(' '.join(str(n+1) for n in replay.SMALL['top'][[0, -1]])+'\n')
    receipt = dict(status='running', method=lane, elements=len(replay.SMALL['quad']),
                   tilt_deg=float(replay.SMALL['tilt_deg']), dt_s=replay.DT, end_s=replay.END,
                   nominal_update_s=5*replay.DT, feedback_update_s=2*replay.DT if live else None,
                   starter_wall_s=campaign.read_json(starter/'receipt.json')['starter_wall_s'],
                   starter_sha256=replay.sha(folder/f'{replay.CASE}_0000.rad'),
                   restart_sha256=replay.sha(folder/f'{replay.CASE}_0000_0001.rst'),
                   nominal_sha256=replay.sha(folder/'nominal_bins.f64'), callback_sha256=replay.sha(dll),
                   phase_sha256=replay.sha(folder/common.PHASE_FILE) if live else None,
                   proportional_damping_gains=tuple(-v for v in SLOPES) if live else None,
                   artificial_pulse=False, uses_holdout_fine=False)
    try:
        campaign.save(folder/'receipt.json', receipt)
        receipt['engine_wall_s'] = common.execute_engine(folder, DLL)
        receipt.update(audit_lane(folder, controls, forces, live), status='native_completed')
    except BaseException as error:
        receipt.update(status='failed', error=str(error))
        raise
    finally:
        campaign.save(folder/'receipt.json', receipt)
    return receipt


def compare_native(folder, nominal, feedback):
    for field in ('restart_sha256', 'starter_sha256', 'nominal_sha256', 'callback_sha256'):
        if nominal[field] != feedback[field]:
            raise ValueError(f'Mismatched native branch identity in {field}')
    a, b = [native.nominal_trace(folder/name) for name in ('nominal', 'reference_pd')]
    maximum = max(float(np.max(np.abs(a[i:i+2048, 3:]-b[i:i+2048, 3:])))
                  for i in range(0, len(a), 2048))
    if maximum > 1.e-10:
        raise ValueError(f'Nominal input differed in the native branches by {maximum:g}')
    return maximum


def run_angle(folder, model, angle, dll, training):
    mesh.configure(angle, 52)
    folder.mkdir()
    prediction = model/campaign.angle_tag(angle)/'prediction.npz'
    model_receipt = model/'model_receipt.json'
    force = prepare_predictions(folder, prediction)
    lock = dict(angle_deg=angle, training_angles_deg=training, uses_holdout_fine=False,
                prediction_path=str(prediction), prediction_sha256=replay.sha(prediction),
                model_receipt_path=str(model_receipt), model_receipt_sha256=replay.sha(model_receipt),
                nominal_sha256=replay.sha(folder/'nominal_bins.f64'),
                phase_sha256=replay.sha(folder/common.PHASE_FILE), frozen_at=datetime.now().astimezone().isoformat())
    campaign.save(folder/'prediction_lock.json', lock)
    mesh.run_raw(folder/'raw', angle, 52)
    raw_audit = replay.audit_forward(folder/'raw', loads=np.zeros((replay.STEPS, len(replay.DOFS))))
    campaign.save(folder/'raw'/'audit.json', raw_audit)
    native.prepare(folder, starter_dll=dll)
    nominal = replay_lane(folder, 'nominal', dll, force)
    feedback = replay_lane(folder, 'reference_pd', dll, force)
    maximum = compare_native(folder, nominal, feedback)
    campaign.save(folder/'rollout_receipt.json', dict(
        angle_deg=angle, elements=52, prediction_lock_sha256=replay.sha(folder/'prediction_lock.json'),
        identical_nominal_trace=True, max_nominal_trace_difference=maximum,
        lanes={name: str(folder/name) for name in ('raw', 'nominal', 'reference_pd')},
        completed_at=datetime.now().astimezone().isoformat()))


def run_smoke(root):
    root.mkdir(parents=True, exist_ok=False)
    dll = compile_callback(root)
    replay.configure_case(18.25, .0005, mesh.DT, coarse_model=mesh.mesh(18.25, 52))
    force = np.zeros((replay.STEPS//5, len(replay.DOFS)))
    force.tofile(root/'nominal_bins.f64')
    time = np.arange(26)*20.e-6
    q = np.zeros((len(time), len(replay.FREE), 2))
    q[:, -1, 0] = 2.e-6*(time/time[-1])**2
    v = np.zeros_like(q)
    v[:, -1, 0] = 4.e-6*time/time[-1]**2
    write_phase(root/common.PHASE_FILE, time, q, v)
    native.prepare(root, starter_dll=dll)
    nominal = replay_lane(root, 'nominal', dll, force)
    feedback = replay_lane(root, 'reference_pd', dll, force)
    print(f'Native C52 nominal trace delta {compare_native(root, nominal, feedback):g}; '
          f'applied feedback peak {feedback["max_abs_feedback_N"]:g} N', flush=True)


def summarize(root, angles, failures):
    results = []
    for held in angles:
        path = root/campaign.angle_tag(held)/'final_score.json'
        if not path.exists():
            continue
        score = campaign.read_json(path)
        results.append(dict(angle_deg=held, score_path=str(path), windows_s=score['windows_s'],
                            scores=score['scores'], comparisons=score['comparisons'],
                            timing_s=score['timing_s']))
    campaign.save(root/'comparison.json', dict(results=results, failed=failures))


def finish_serial(root, deferred, fine_threads):
    from threshold_active_holdout_score import score_holdout

    p = root/'serial_status.json'
    original = root/'status.json'
    if p.exists():
        raise FileExistsError(f'Preserving the existing serial schedule at {p}')
    angle = None

    def record(state, **fields):
        campaign.save(p, dict(state=state, angle_deg=angle, deferred_angle_deg=deferred,
                              updated=datetime.now().astimezone().isoformat(), **fields))

    record('waiting_for_running_reference')
    try:
        while campaign.read_json(original)['state'] == 'generating_f16_and_scoring':
            time.sleep(20)
        previous = campaign.read_json(original)
        if previous['state'] not in ('finished', 'finished_with_failures') or previous.get('angle_deg') is not None:
            raise RuntimeError(f'The original scoring coordinator did not finish normally: {previous}')
        failures = {}
        for angle in ANGLES:
            tag = campaign.angle_tag(angle)
            older = root/'references'/tag
            case_folder = root/tag
            if (case_folder/'final_score.json').exists():
                continue
            receipt = campaign.read_json(older/'receipt.json')
            error = receipt.get('error', '')
            if receipt['status'] != 'reference_run_failed' or not (
                    error.startswith('TimeoutExpired(') or
                    (angle == deferred and error.startswith('CalledProcessError('))):
                failures[angle] = error or f'Prior scorer did not validate {angle} degrees'
                continue
            new_fine = root/'references'/f'{tag}_serial'
            record('generating_f16_and_scoring', fine_path=str(new_fine))
            try:
                score_holdout(case_folder, new_fine, angle, threads=fine_threads, timeout_s=28800.)
            except Exception as failure:
                failures[angle] = str(failure)
                campaign.save(case_folder/'serial_score_failure.json',
                              dict(error=str(failure), traceback=traceback.format_exc()))
        summarize(root, ANGLES, failures)
        angle = None
        record('finished_with_failures' if failures else 'finished', failures=failures)
    except BaseException as error:
        record('failed', error=str(error), traceback=traceback.format_exc())
        raise


def run(root, dataset, fine_threads):
    from threshold_active_gp_predict import train_predict

    status_path = root/'status.json'
    if status_path.exists():
        raise FileExistsError(f'Preserving an existing holdout experiment at {root}')
    root.mkdir(parents=True, exist_ok=True)
    angle = None

    def status(state, **fields):
        campaign.save(status_path, dict(state=state, angle_deg=angle, updated=datetime.now().astimezone().isoformat(),
                                        holdout_angles_deg=ANGLES, **fields))

    try:
        manifest = campaign.read_json(dataset)
        training = sorted(m['angle_deg'] for m in manifest['train'])
        if len(set(training)) != 10 or set(training).intersection(ANGLES) or manifest['coarse_elements'] != 52:
            raise ValueError('The C52 model requires exactly the ten accepted training angles')
        if sorted(manifest['holdout_angles_deg']) != list(ANGLES):
            raise ValueError('The experiment angles must be the untouched holdout roster')
        status('training_and_freezing')
        model = root/'model'
        train_predict(dataset, model, ANGLES)
        dll = compile_callback(root)
        ready, failures = [], {}
        for angle in ANGLES:
            status('native_coarse_rollouts')
            try:
                run_angle(root/campaign.angle_tag(angle), model, angle, dll, training)
            except (RuntimeError, subprocess.CalledProcessError) as error:
                failures[angle] = str(error)
                campaign.save(root/campaign.angle_tag(angle)/'rollout_failure.json',
                              dict(error=str(error), traceback=traceback.format_exc()))
            else:
                ready.append(angle)
        angle = None
        status('generating_f16_and_scoring', failed_coarse_rollouts=failures)
        reference_root = root/'references'
        reference_root.mkdir()
        workers = []
        for held in ready:
            tag = campaign.angle_tag(held)
            log = root/tag/'scoring.log'
            with log.open('wb') as stream:
                workers.append(subprocess.Popen(
                    [sys.executable, '-B', str(HERE/'threshold_active_holdout_score.py'), str(root/tag),
                     '--fine-folder', str(reference_root/tag), '--angle', str(held),
                     '--threads', str(fine_threads)], cwd=root, stdout=stream, stderr=subprocess.STDOUT))
        status('generating_f16_and_scoring', scoring_pids=dict(zip(ready, [w.pid for w in workers])),
               failed_coarse_rollouts=failures)
        results = {held: worker.wait() for held, worker in zip(ready, workers)}
        failures.update({held: f'Final-score worker exited {code}' for held, code in results.items() if code})
        summarize(root, ready, failures)
        status('finished_with_failures' if failures else 'finished', scoring_return_codes=results,
               failures=failures)
    except BaseException as error:
        status('failed', error=str(error), traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--fine-threads', type=int, default=6)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--deferred-angle', type=float, choices=ANGLES,
                        help='Complete a resource-deferred reference after the current scorer exits')
    args = parser.parse_args()
    if args.smoke:
        run_smoke(args.folder.resolve())
    elif args.deferred_angle is not None:
        finish_serial(args.folder.resolve(strict=True), args.deferred_angle, args.fine_threads)
    else:
        if args.dataset is None or args.fine_threads < 1:
            parser.error('Provide the frozen C52 training dataset and a positive thread count')
        run(args.folder.resolve(), args.dataset.resolve(), args.fine_threads)
