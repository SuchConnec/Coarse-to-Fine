"""Time the two fixed-stroke 21-donor holdouts with the qualified pure Engine."""

import argparse
import os
from pathlib import Path
import subprocess
from time import perf_counter

from ejs_output import f_output_path


CASES = (('speed_4p125', 4.125), ('speed_5p375', 5.375))
LANES = ('raw_c144', 'gp_only', 'gp_pd')
RUNTIME = '/tmp/ejs01_c144_runtime.uZtulITm'
ENGINE_SHA256 = '27036dc83c4ed8aed4f4090e61f607590e9b6cbfd26328cb6b0bdfb312d2f00e'
CPU = 14
F_ROOT = Path('F:/Coarse-to-Fine')


def archived_sources(dataset, retrain, fitted, case_id, speed):
    from fit_c144_campaign_gp import effective_masses, read_json
    from fit_fixed_stroke_speed_gp import fingerprint
    from run_peak_speed_labels import verify_pilot_source
    from run_peak_speed_pilot import configure
    from replay_fixed_stroke_speed_gp import load_frozen_prediction
    from validate_c144_campaign_gp import model_source

    coarse = dataset / 'cases' / case_id / 'C144'
    schedule = configure(speed)
    verify_pilot_source(coarse, 'C144', schedule)
    model, coarse_binding, _ = model_source(coarse, 1.)
    masses = effective_masses(model, read_json(coarse / 'receipt.json')['output_actual_inertia_z_kg_m2'])
    prediction = fitted / 'predictions' / case_id / 'gp'
    frozen = load_frozen_prediction(prediction, coarse)
    if (frozen['peak_speed_rad_s'], frozen['split']) != (speed, 'holdout'):
        raise ValueError(f'Wrong frozen prediction for {case_id}')
    archive_bindings = {}
    prediction_binding = {'path': str(prediction / 'prediction.json'),
                          **fingerprint(prediction / 'prediction.json')}
    for lane, mode in (('gp_only', 'gp'), ('gp_pd', 'gp-pd')):
        path = retrain / case_id / lane / 'receipt.json'
        prior = read_json(path)
        if (prior['phase'], prior['mode'], prior['peak_speed_rad_s']) != ('completed', mode, speed):
            raise ValueError(f'Archive replay was not accepted: {path}')
        if (prior['prediction'] != prediction_binding or prior['coarse_receipt'] != coarse_binding
                or prior['shared_nominal_impulse'] != frozen['artifacts']['nominal_impulse.npy']):
            raise ValueError(f'Frozen prediction or C144 provenance differs from archive: {path}')
        archive_bindings[lane] = dict(path=str(path), **fingerprint(path))
    fine_path = dataset / 'cases' / case_id / 'F3' / 'timings.json'
    return coarse, schedule, model, masses, prediction, frozen, archive_bindings, fine_path


def run(output):
    import numpy as np
    from fit_c144_campaign_gp import read_json, write_json
    from fit_fixed_stroke_speed_gp import fingerprint, read_donors, read_roster
    from run import DT
    from run_c144_binary_intercept import stage_native
    from time_ejs01_pure_showcase import (launch_native, predict_for_solve, quiet_deck,
                                         stage_raw, validate_prediction)

    dataset = F_ROOT / 'EJS01-fixed-stroke-speed-compact-20261202-r01'
    supplements = tuple(F_ROOT / f'EJS01-fixed-stroke-speed-expansion-20261209-r0{i}' for i in (1, 2))
    retrain = F_ROOT / 'EJS01-fixed-stroke-speed-retrain21-20261214-r01'
    fitted = retrain / 'fit21'
    output.mkdir(exist_ok=False)
    report = dict(schema='ejs01-fixed-stroke-retrain21-pure-timing-v1', pid=os.getpid(),
                  phase='starting', runtime=RUNTIME, engine_sha256=ENGINE_SHA256,
                  cpu=CPU, threads=1, storage='ext4', repetition=1, cases={})

    def status(phase):
        report['phase'] = phase
        write_json(output / 'status.json', report)
        print(phase, flush=True)

    try:
        status('verifying_runtime')
        engine = subprocess.check_output(
            ['wsl.exe', '--exec', 'sha256sum', f'{RUNTIME}/engine'],
            text=True, timeout=30, creationflags=subprocess.CREATE_NO_WINDOW).split()[0]
        if engine != ENGINE_SHA256:
            raise ValueError('Qualified pure timing Engine fingerprint differs')

        status('loading_model')
        started = perf_counter()
        fitted_model = read_json(fitted / 'model.json')
        lock = read_json(fitted / 'frozen.json')
        if lock['status'] != 'frozen' or lock['model'] != fingerprint(fitted / 'model.json'):
            raise ValueError('The 21-donor model is not frozen')
        roster = read_roster(dataset, supplements)['train']
        donors = read_donors(dataset, roster)
        if len(donors) != 21 or [d.receipt for d in donors] != fitted_model['donor_receipts']:
            raise ValueError('Loaded donors differ from the frozen 21-donor fit')
        # Resident predictions must not encounter first-read page faults.
        for donor in donors:
            donor.q = np.array(donor.q, copy=True)
        coefficients = np.asarray(fitted_model['event_inverse_speed_coefficients'])
        speeds = np.asarray([donor.clock['peak_speed_rad_s'] for donor in donors])
        report['resident_model_load_s'] = perf_counter() - started
        report['model'] = lock['model']
        report['training_speeds_rad_s'] = speeds.tolist()

        for case_id, speed in CASES:
            status('verifying_' + case_id)
            (coarse, schedule, model, masses, prediction, frozen,
             archive_bindings, fine_path) = archived_sources(dataset, retrain, fitted, case_id, speed)
            cycles = round(schedule['score_end_s'] / DT)
            folder = output / case_id
            folder.mkdir()
            row = dict(peak_speed_rad_s=speed, expected_cycles=cycles,
                       elapsed_horizon_s=cycles * DT,
                       prediction_sha256=fingerprint(prediction / 'prediction.json')['sha256'],
                       original_native_bindings=archive_bindings,
                       archived_f3=dict(path=str(fine_path),
                                        scope='original Engine process; includes historical output and native guard steps',
                                        **read_json(fine_path)), runs={})
            report['cases'][case_id] = row
            for lane in LANES:
                staged = folder / (lane + '_inputs')
                if lane == 'raw_c144':
                    forecast_s = 0.
                    status(f'staging_{case_id}_{lane}')
                    stage_raw(coarse, staged, cycles, DT)
                else:
                    status(f'forecast_{case_id}_{lane}')
                    knots, table, gains, forecast_s = predict_for_solve(
                        lane, donors, coefficients, speeds, masses, speed, cycles)
                    validate_prediction(lane, prediction, schedule, masses, frozen, knots, table, gains)
                    status(f'staging_{case_id}_{lane}')
                    config = dict(intercept_transport='binary', backend='linux',
                                  history_interval_s=5.e-5, end_cycles=cycles, intercept_audit_stride=0)
                    _, deck, _ = stage_native(staged, coarse, model, knots, table, gains, config, {})
                    quiet_deck(deck, staged, cycles, DT)
                    del table, knots, gains
                status(f'integrating_{case_id}_{lane}')
                evidence = folder / lane
                launch_native(lane, CPU, RUNTIME, 'ext4', staged, evidence, cycles=cycles)
                native = read_json(evidence / 'receipt.json')
                row['runs'][lane] = dict(resident_prediction_s=forecast_s,
                                         regenerated_input_verified=(lane != 'raw_c144'),
                                         pure_computation_s=forecast_s + native['core_s'], **native)
                status(f'completed_{case_id}_{lane}')
        status('finished')
    except Exception as error:
        report['error'] = str(error)
        status('failed')
        raise


if __name__ == '__main__':
    for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[variable] = '1'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=f_output_path, required=True)
    run(parser.parse_args().output)
