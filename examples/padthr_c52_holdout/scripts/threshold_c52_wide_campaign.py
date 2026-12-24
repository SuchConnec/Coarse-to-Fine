"""Generate the 0–30 degree, 100 ms PADTHR training grid after five pilot pairs."""

import argparse
from pathlib import Path
import shutil
import subprocess
import traceback

from threshold_active_campaign import angle_tag, now, read_json, save
from threshold_active_case import PhysicalGateError, case
from threshold_active_fine import FinePhysicalGateError, run_fine
from threshold_c52_compact_labels import export_dataset, load_training
from threshold_replay import sha


HERE = Path(__file__).resolve().parent
END_S = .100
PILOT = (0., 2., 14., 16., 30.)
GRID = tuple(float(value) for value in range(0, 31, 2))
HOLDOUT = (1., 9., 15., 23., 29.)
LOW_SCOUT = (0., .5, 1., 1.5, 2.)
ENGINE_TIMEOUT_S = 8 * 3600
MIN_FREE_BYTES = 32 * 1024**3


def scout_check(folder):
    plan = read_json(folder/'plan.json')
    report = read_json(folder/'contact_windows.json')
    status = read_json(folder/'status.json')
    if (status['state'] != 'finished' or plan['end_s'] != END_S or plan['coarse_elements'] != 52
            or not plan.get('wide_angle_placement')
            or report['failed'] or tuple(row['angle_deg'] for row in report['cases']) != LOW_SCOUT
            or any('front_touch' not in row['windows_s'] for row in report['cases'])):
        raise ValueError('Expected five completed, 100 ms low-angle C52 scouts with a forefoot-touch window')
    return sha(folder/'contact_windows.json')


def run_reference(folder, angle, threads):
    def generate(destination):
        return run_fine(destination, angle, threads, timeout_s=ENGINE_TIMEOUT_S,
                        end_s=END_S, wide_angle=True, phase_mode='multi')

    try:
        return folder, generate(folder)
    except subprocess.CalledProcessError as error:
        # Retain the first attempt. A fresh exclusive Engine retry recovered a
        # previous unexplained Windows process exit during precontact.
        if error.returncode not in (-1, 15) or 'engine_win64' not in Path(error.cmd[0]).name.casefold():
            raise
        retry = folder.with_name(folder.name+'_retry')
        return retry, generate(retry)


def run(root, scout, threads):
    if root.drive.casefold() != 'f:' or threads < 1:
        raise ValueError('Use a new directory on F: and a positive F16 thread count')
    scout_hash = scout_check(scout)
    root.mkdir(parents=True, exist_ok=True)
    if any(path.name not in ('run.stdout.log', 'run.stderr.log') for path in root.iterdir()):
        raise FileExistsError(f'Preserving previous campaign artifacts at {root}')
    snapshot = root/'source'
    snapshot.mkdir()
    sources = sorted({Path(__file__).name, 'run.py', 'threshold.py', 'certify_threshold.py',
                      'threshold_replay.py', 'threshold_f16_target.py', 'threshold_pd_replay.py',
                      'threshold_tilt_gp_score.py', 'threshold_contact_phases.py',
                      'threshold_c52_compact_labels.py'}
                     | {path.name for path in HERE.glob('threshold_active_*.py')})
    for name in sources:
        shutil.copy2(HERE/name, snapshot/name)
    hashes = {name: sha(snapshot/name) for name in sources}
    save(root/'plan.json', dict(end_s=END_S, coarse_elements=52, fine_elements=26624,
                                geometry='minimum pad-to-native-ground vertical clearance of 0.5 mm',
                                pilot_angles_deg=PILOT, training_grid_deg=GRID, holdout_angles_deg=HOLDOUT,
                                low_angle_scout=str(scout), low_angle_scout_sha256=scout_hash,
                                fine_threads=threads, fine_timeout_s=ENGINE_TIMEOUT_S,
                                nominal_update_s=2e-6, native_coarse_step_s=.4e-6,
                                physical_score_step_s=20e-6, source_sha256=hashes))
    accepted = []
    rejected = {}
    pending = [*PILOT, *(angle for angle in GRID if angle not in PILOT)]
    manifest = root/'dataset.json'

    def status(state, **fields):
        save(root/'status.json', dict(state=state, updated=now().isoformat(),
                                     accepted_angles_deg=[row['angle_deg'] for row in accepted],
                                     failed_angles=rejected, pending_angles_deg=pending, **fields))

    def publish(destination):
        packed = export_dataset(manifest, root/destination)
        training, _ = load_training(packed, phase_mode='multi_regime')
        if [row.angle for row in training] != sorted(row['angle_deg'] for row in accepted):
            raise ValueError('Compact training roster did not match accepted 100 ms cases')
        return str(packed)

    try:
        status('preparing_pilot')
        for angle in tuple(pending):
            if angle not in PILOT and rejected:
                status('pilot_gate_failed')
                return
            if shutil.disk_usage(root).free < MIN_FREE_BYTES:
                status('insufficient_storage')
                return
            if any(sha(HERE/name) != digest for name, digest in hashes.items()):
                raise ValueError('A frozen generation source changed')
            tag = angle_tag(angle)
            coarse = root/'cases'/tag
            reference = root/'references'/tag
            status('generating_f16', angle_deg=angle)
            try:
                reference, fine = run_reference(reference, angle, threads)
                status('running_true_force_replay', angle_deg=angle, fine_path=str(reference))
                report = case(coarse, reference, angle, 52, end_s=END_S, wide_angle=True,
                              phase_mode='multi')
            except (FinePhysicalGateError, PhysicalGateError,
                    subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                rejected[angle] = dict(error=str(error), coarse_path=str(coarse), fine_path=str(reference))
            else:
                accepted.append(dict(angle_deg=angle, role='train', coarse_path=str(coarse),
                                     fine_path=str(reference), raw_path=report['raw_source'],
                                     fine_sha256=fine['t01_sha256'], report=str(coarse/'case_score.json')))
                save(manifest, dict(end_s=END_S, coarse_elements=52, train=accepted,
                                    holdout_angles_deg=HOLDOUT, development_angles_deg=[]))
            pending.remove(angle)
            if angle == PILOT[-1]:
                if rejected:
                    status('pilot_gate_failed')
                    return
                status('validating_pilot_training')
                pilot_training = publish('pilot_training')
                save(root/'pilot_receipt.json', dict(passed=True, angles_deg=PILOT,
                                                    compact_training_manifest=pilot_training))
            status('case_recorded', angle_deg=angle)
        status('publishing_compact_training')
        compact = publish('compact_training')
        status('finished_with_rejected_cases' if rejected else 'finished', compact_training_manifest=compact)
    except BaseException as error:
        status('failed', error=str(error), traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--low-scout', type=Path, required=True)
    parser.add_argument('--fine-threads', type=int, default=8)
    args = parser.parse_args()
    run(args.root.resolve(), args.low_scout.resolve(strict=True), args.fine_threads)
