"""Refit the two C52 feedback representations from an isolated compact corpus."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np

import threshold_active_campaign as archive
import threshold_active_gp_predict as gp
import threshold_active_holdout as deployment
from threshold_active_case import completed, motion
from threshold_active_fine import fine_native_check
from threshold_active_holdout_score import score_motion
from threshold_active_mesh import configure
from threshold_c52_compact_labels import export_dataset, load_training
from threshold_c52_intercept_gp import export_intercept
import threshold_f16_target as target
import threshold_replay as replay
from threshold_tilt_gp_score import SCORE_DT


ANGLES = deployment.ANGLES
LANES = ('reference_pd', 'intercept_pd')
WATCHED_FIELDS = ('local_q_um', 'local_v_mm_s')
PAD_ROOT = Path('F:/Coarse-to-Fine/PADTHR-C2F')
ORIGINAL_TRAIN = PAD_ROOT/'tilt_active_20261127_r01'/'dataset.json'
ORIGINAL_HOLDOUT = PAD_ROOT/'c52_gp_angle_holdout_20261129_r01'


def run_fit(root):
    """Allow fitting and intercept export to read only this experiment on F:."""
    def audit(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        filename = Path(os.fsdecode(args[0])).absolute()
        if filename.drive.casefold() == 'f:' and not filename.resolve().is_relative_to(root):
            raise PermissionError(f'Compact-only refit blocked access to {filename}')

    sys.addaudithook(audit)
    compact = root/'training'/'dataset.json'
    model = root/'model'
    model_receipt = gp.train_predict(compact, model, ANGLES)
    training, _ = load_training(compact)
    for angle in ANGLES:
        configure(angle, 52)
        initial = replay.SMALL['initial_m'][None]
        phi, _ = target.rotation_state(initial, np.zeros_like(initial))
        offset = target.rotated(initial[:, replay.FREE]-initial[:, replay.MASTER, None], -phi)[0]
        folder = model/archive.angle_tag(angle)
        result = export_intercept(training, model, angle, folder/'intercept_anchor_xy.f64', offset)
        archive.save(folder/'intercept_receipt.json', result)
    archive.save(root/'fit_receipt.json', dict(only_experiment_path_on_f=True,
        training_manifest_sha256=replay.sha(compact), model_sha256=replay.sha(model/'model_receipt.json'),
        training_angles_deg=[row.angle for row in training], query_angles_deg=ANGLES,
        explicit_hyperparameters=model_receipt['reference_model'],
        method='Independent target-clock local intercept assembly per donor with matched GP weights'))


def check_frozen_model(root):
    """Verify compact re-fit output against the original held-angle predictions."""
    previous = ORIGINAL_HOLDOUT/'model'
    current = root/'model'
    fields_checked = {}
    previous_receipt = archive.read_json(previous/'model_receipt.json')
    current_receipt = archive.read_json(current/'model_receipt.json')
    for field in ('event_length_deg', 'nominal_model', 'reference_model'):
        if previous_receipt[field] != current_receipt[field]:
            raise ValueError(f'Compact refit changed selected configuration in {field}')
    for angle in ANGLES:
        name = archive.angle_tag(angle)
        with (np.load(previous/name/'prediction.npz', allow_pickle=False) as old,
              np.load(current/name/'prediction.npz', allow_pickle=False) as new):
            if set(old.files) != set(new.files):
                raise ValueError(f'Unexpected prediction fields at {angle:g} degrees')
            for field in old.files:
                np.testing.assert_array_equal(old[field], new[field], err_msg=f'{angle}, {field}')
            fields_checked[str(angle)] = sorted(old.files)
    archive.save(root/'refit_parity.json', dict(all_prediction_arrays_exact=True, fields=fields_checked))


def run_angle(root, angle):
    configure(angle, 52)
    tag = archive.angle_tag(angle)
    old = ORIGINAL_HOLDOUT/tag
    ref = root/'model'/tag
    folder = root/'holdouts'/tag
    folder.mkdir(parents=True)
    force = deployment.prepare_predictions(folder, ref/'prediction.npz')
    # Verify the no-feedback baseline may be reused before scoring either new branch.
    old_nominal = archive.read_json(old/'nominal'/'receipt.json')
    if old_nominal['nominal_sha256'] != replay.sha(folder/'nominal_bins.f64'):
        raise ValueError('The old no-feedback run received a different nominal tape')
    deployment.native.prepare(folder, starter_dll=root/deployment.DLL)
    receipts = {name: deployment.replay_lane(folder, name, root/deployment.DLL, force,
                    phase_source=ref/'intercept_anchor_xy.f64' if name == 'intercept_pd' else None)
                for name in LANES}
    for field in ('starter_sha256', 'restart_sha256', 'nominal_sha256', 'callback_sha256',
                  'proportional_damping_gains'):
        if receipts[LANES[0]][field] != receipts[LANES[1]][field]:
            raise ValueError(f'Controlled pair changed {field}')
    traces = [deployment.native.nominal_trace(folder/name) for name in LANES]
    nominal_delta = max(float(np.max(np.abs(traces[0][i:i+2048, 3:]-traces[1][i:i+2048, 3:])))
                        for i in range(0, replay.STEPS+1, 2048))
    if nominal_delta > 1e-10:
        raise ValueError(f'Actual nominal force differs between the two lanes: {nominal_delta:g}')
    del traces
    archive.save(folder/'pair_receipt.json', dict(nominal_force_max_difference=nominal_delta,
        model_receipt_sha256=replay.sha(root/'model'/'model_receipt.json'),
        explicit_prediction_sha256=replay.sha(ref/'prediction.npz'),
        intercept_receipt_sha256=replay.sha(ref/'intercept_receipt.json'),
        coarse_receipts=receipts, uses_holdout_fine=False))

    # Resolve and verify the successful scoring reference only after both native lanes finish.
    previous = archive.read_json(old/'final_score.json')
    fine = Path(previous['fine_path'])
    if phase_reference := fine_native_check(fine, angle):
        if phase_reference['t01_sha256'] != previous['fine_t01_sha256']:
            raise ValueError('Held-out F16 history differs from the published scoring reference')
    paths = {**{name: old/name for name in ('raw', 'nominal')}, **{name: folder/name for name in LANES}}
    for directory in paths.values():
        completed(directory)
    clock = np.arange(round(replay.END/SCORE_DT)+1)*SCORE_DT
    observed = {name: motion(directory, clock) for name, directory in paths.items()}
    report = score_motion(motion(fine, clock, fine=True), observed, clock)
    report.update(held_angle_deg=angle, fine_path=str(fine), fine_t01_sha256=previous['fine_t01_sha256'],
                  lanes={name: str(path) for name, path in paths.items()},
                  physical_checks_passed={name: receipts[name]['physical_checks_passed'] for name in LANES},
                  engine_wall_s={name: receipts[name]['engine_wall_s'] for name in LANES})
    report['motion_improved_vs_nominal'] = {
        name: all(report['scores'][window][name][quantity] < report['scores'][window]['nominal'][quantity]
                  for window in ('front_touch', 'shared_support') for quantity in WATCHED_FIELDS)
        for name in LANES}
    report['native_score_delta'] = {window: {
        key: values['intercept_pd'][key]-values['reference_pd'][key] for key in values['reference_pd']}
        for window, values in report['scores'].items()}
    report['explicit_refit_score_delta'] = {window: {
        key: values['reference_pd'][key]-previous['scores'][window]['reference_pd'][key]
        for key in values['reference_pd']}
        for window, values in report['scores'].items()}
    archive.save(folder/'final_score.json', report)


def run(root):
    if root.drive.casefold() != 'f:':
        raise ValueError('The verified PADTHR training and comparison belong on drive F:')
    status = root/'status.json'
    if status.exists():
        raise FileExistsError(status)
    state = 'exporting_compact_training'
    try:
        archive.save(status, dict(state=state))
        packed = export_dataset(ORIGINAL_TRAIN, root/'training')
        state = 'refitting_both_models'
        archive.save(status, dict(state=state, training_manifest=str(packed)))

        def worker(*options):
            with (root/f'{options[0]}_{options[-1]}.log').open('wb') as log:
                subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), str(root), *options],
                               cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)

        worker('--fit-only')
        check_frozen_model(root)
        deployment.compile_callback(root)
        state = 'running_held_angle_native_pairs'
        archive.save(status, dict(state=state, angles_deg=ANGLES))
        with ThreadPoolExecutor(max_workers=len(ANGLES)) as pool:
            executions = [pool.submit(worker, '--angle', str(a)) for a in ANGLES]
            for execution in executions:
                execution.result()
        reports = [archive.read_json(root/'holdouts'/archive.angle_tag(a)/'final_score.json') for a in ANGLES]
        passed = all(all(r['physical_checks_passed'].values()) and all(r['motion_improved_vs_nominal'].values())
                     for r in reports)
        archive.save(root/'comparison.json', dict(training_manifest=str(packed), fit_isolated=True,
            all_original_prediction_arrays_exact=True, passed=passed, results=reports))
        archive.save(status, dict(state='finished' if passed else 'finished_with_validation_findings',
                                  training_manifest=str(packed), results=len(reports)))
    except BaseException as error:
        archive.save(status, dict(state='failed', stage=state, error=str(error), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument('--fit-only', action='store_true')
    variant.add_argument('--angle', type=float, choices=ANGLES)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if args.fit_only:
        run_fit(root)
    elif args.angle is not None:
        run_angle(root, args.angle)
    else:
        run(root)
