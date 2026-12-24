"""Time an actual held-angle 100 ms PADTHR GP + PD replay after data publication."""

import argparse
from pathlib import Path
import time
import traceback

import numpy as np

import threshold_active_gp_predict as gp
import threshold_active_holdout as deployment
import threshold_active_mesh as mesh
import threshold_gp_replay as common
import threshold_replay as replay
from threshold_active_campaign import now, read_json, save
from threshold_active_case import completed
from threshold_active_phase_alignment import PhaseCoverageError, compatible_donors
from threshold_c52_compact_labels import load_training


END_S = .100
PHASE_MODE = 'multi_regime'


def wait_for_dataset(campaign):
    deadline = time.monotonic()+14*24*3600
    while time.monotonic() < deadline:
        state = read_json(campaign/'status.json')
        if state['state'] in ('finished', 'finished_with_rejected_cases'):
            return Path(state['compact_training_manifest']).resolve(strict=True)
        if state['state'] in ('failed', 'pilot_gate_failed', 'insufficient_storage'):
            raise RuntimeError(f"Training campaign stopped at {state['state']}: {campaign/'status.json'}")
        time.sleep(30.)
    raise TimeoutError(f'No published 100 ms compact dataset after 14 days: {campaign}')


def prepare_inputs(folder, prediction):
    force_ids, directions = map(np.asarray, zip(*replay.DOFS))
    nominal_edges, physical_clock, _ = gp.time_axes(replay.END)
    np.testing.assert_array_equal(prediction['node_ids'], replay.FREE+1)
    np.testing.assert_array_equal(prediction['force_node_ids'], force_ids+1)
    np.testing.assert_array_equal(prediction['dof'], directions)
    np.testing.assert_array_equal(prediction['interval_start_s'], nominal_edges[:-1])
    np.testing.assert_array_equal(prediction['time_s'], physical_clock)
    loads = np.ascontiguousarray(prediction['force_N_or_Nm'], dtype='<f8')
    if loads.shape != (replay.STEPS//5, len(replay.DOFS)) or not np.isfinite(loads).all():
        raise ValueError('Expected one finite GP input per 2 us bin and C52 load channel')
    loads.tofile(folder/'nominal_bins.f64')
    deployment.write_phase(folder/common.PHASE_FILE, physical_clock, prediction['local_q'], prediction['local_v'])
    return loads


def run(root, campaign):
    if root.drive.casefold() != 'f:':
        raise ValueError('Store PADTHR timing on F:')
    root.mkdir(parents=True, exist_ok=True)
    if any(p.name not in ('run.stdout.log', 'run.stderr.log') for p in root.iterdir()):
        raise FileExistsError(f'Preserving earlier timings at {root}')

    def status(state, **fields):
        save(root/'status.json', dict(state=state, updated=now().isoformat(), campaign=str(campaign), **fields))

    try:
        status('waiting_for_100ms_training')
        dataset = wait_for_dataset(campaign)
        status('loading_training', dataset=str(dataset))
        start = time.perf_counter()
        manifest = read_json(dataset)
        if manifest['clocks']['end_s'] != END_S:
            raise ValueError('Timing requires a genuine 100 ms training package')
        training, layout = load_training(dataset, PHASE_MODE)
        load_s = time.perf_counter()-start
        skipped = {}
        for angle in manifest['holdout_angles_deg']:
            try:
                donors = compatible_donors(training, angle)
            except PhaseCoverageError as error:
                skipped[angle] = str(error)
            else:
                break
        else:
            save(root/'phase_coverage.json', skipped)
            raise PhaseCoverageError('None of the reserved angles has a same-topology training bracket')
        status('fitting_gp', angle_deg=angle)
        start = time.perf_counter()
        event_length, nominal, reference, _ = gp._validate(training, layout, PHASE_MODE, end_s=END_S)
        fit_s = time.perf_counter()-start
        start = time.perf_counter()
        prediction = gp._predict(donors, angle, layout, event_length, nominal, reference, end_s=END_S)
        predict_s = time.perf_counter()-start
        mesh.configure(angle, 52, end=END_S, wide_angle=True)
        start = time.perf_counter()
        np.savez_compressed(root/'prediction.npz', **prediction)
        forces = prepare_inputs(root, prediction)
        prepare_s = time.perf_counter()-start
        dll = deployment.compile_callback(root)
        save(root/'prediction_receipt.json', dict(
            dataset=str(dataset), dataset_sha256=gp._sha(dataset),
            prediction_sha256=gp._sha(root/'prediction.npz'), target_deg=angle,
            training_angles_deg=[row.angle for row in training], donor_angles_deg=[row.angle for row in donors],
            skipped_holdouts=skipped, uses_holdout_f16=False,
            event_kernel_length_deg=event_length,
            nominal={key: nominal[key] for key in ('warp', 'length_deg', 'loss')},
            reference={key: reference[key] for key in ('warp', 'length_deg', 'loss')}))

        status('running_c52_raw', angle_deg=angle)
        start = time.perf_counter()
        mesh.run_raw(root/'raw', angle, 52, end=END_S, wide_angle=True)
        raw_wall_s = time.perf_counter()-start
        completed(root/'raw')
        raw = read_json(root/'raw'/'receipt.json')

        status('running_c52_gp_pd', angle_deg=angle)
        start = time.perf_counter()
        deployment.native.prepare(root, starter_dll=dll)
        corrected = deployment.replay_lane(root, 'reference_pd', dll, forces)
        pd_workflow_s = time.perf_counter()-start
        completed(root/'reference_pd')
        raw_native_s = raw['starter_wall_s']+raw['engine_wall_s']
        pd_native_s = corrected['starter_wall_s']+corrected['engine_wall_s']
        warm_s = predict_s+prepare_s+pd_native_s
        payload = dict(angle_deg=angle, end_s=END_S, coarse_elements=52, held_out_fine_used=False,
                       physical_checks_passed=corrected['physical_checks_passed'],
                       nominal_update_s=2e-6, feedback_update_s=.8e-6,
                       seconds=dict(compact_load=load_s, offline_fit=fit_s, gp_predict=predict_s,
                                    prediction_and_native_files=prepare_s, raw_wall=raw_wall_s,
                                    raw_starter=raw['starter_wall_s'], raw_engine=raw['engine_wall_s'],
                                    raw_native=raw_native_s, gp_pd_starter=corrected['starter_wall_s'],
                                    gp_pd_engine=corrected['engine_wall_s'], gp_pd_native=pd_native_s,
                                    gp_pd_native_workflow_with_audit=pd_workflow_s, gp_pd_warm=warm_s,
                                    gp_pd_warm_over_raw_native=warm_s-raw_native_s,
                                    gp_pd_warm_with_setup_and_audit=predict_s+prepare_s+pd_workflow_s))
        save(root/'timing.json', payload)
        status('finished' if corrected['physical_checks_passed'] else 'finished_with_physical_findings',
               angle_deg=angle, timing=str(root/'timing.json'))
    except BaseException as error:
        status('failed', error=str(error), traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('campaign', type=Path)
    args = parser.parse_args()
    run(args.root.resolve(), args.campaign.resolve(strict=True))
