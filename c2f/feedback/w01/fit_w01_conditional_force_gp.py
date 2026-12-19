"""Fit shared three-speed W01 force and bias posteriors on archived trajectories."""

from argparse import ArgumentParser
import os
from pathlib import Path
import shutil

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np

from conditional_phase_gp import fit_phase_gp
import fit_w01_composite_force_gp as composite
import fit_w01_speed_surrogates as source
import run_reference_feedback as replay
from run_w01_speed_holdouts import CASES
from w01_conditional_force_labels import build_training


TRAINING = (1.90, 1.95, 2.00)
PHASE_SPEED = 1.95
OVERLAP_START = .08985
CORE_END = .089999
TAIL_END = .09050
UPDATE = composite.UPDATE_S
NATIVE = composite.NATIVE_S
FRAMES = composite.FRAMES
WIDTH = 256
ARCHIVE = Path(__file__).resolve().parent / 'runs/composite_force_gp_20261124_r02'


def phase_grid(first, last):
    return UPDATE * np.arange(round(first / UPDATE), round(last / UPDATE) + 1)


def fit_models(data, core_phase, tail_phase):
    config = dict(phase_length_samples=6., speed_length_m_s=.05, block_size=256,
                  overlap=24, max_support=192, dense_windows=((.074, TAIL_END),), nugget=1e-10)
    weights = np.where((core_phase >= .076) & (core_phase < .088), 4., 1.)
    print('Fitting three-speed core', flush=True)
    core = fit_phase_gp(core_phase, TRAINING, data['core'], phase_weights=weights, **config)
    print('Fitting endpoint-only tail', flush=True)
    tail = fit_phase_gp(tail_phase, (TRAINING[0], TRAINING[-1]), data['tail'], **config)
    return core, tail, config


def predict(core, tail, speed, phase):
    """Use all available speeds through their measured overlap and the endpoints thereafter."""
    transition = np.clip((phase - OVERLAP_START) / (CORE_END - OVERLAP_START), 0., 1.)
    mix = transition**3 * (10. + transition * (-15. + 6. * transition))
    before = phase <= CORE_END
    after = phase > OVERLAP_START
    result = np.zeros((len(phase), 3 * WIDTH))
    result[before] = (1. - mix[before, None]) * core.predict(speed, phase[before])
    if after.any():
        result[after] += mix[after, None] * tail.predict(speed, phase[after])
    if not np.isfinite(result).all():
        raise ValueError('Invalid shared GP prediction')
    return result


def export_reference(path, times, q, v, offset, mass, beta):
    with path.open('xb') as stream:
        stream.write(source.GP_HEADER.pack(b'W01GPA1\0', 403, WIDTH, len(times), UPDATE, *beta))
        for start in range(0, len(times), 2048):
            take = slice(start, start + 2048)
            np.column_stack((times[take], q[take], v[take], offset[take] / mass)).astype('<f8').tofile(stream)


def export_case(out, case, speed, data, core, tail, clock):
    target = out / case / 'models'
    target.mkdir(parents=True, exist_ok=False)
    carrier_path = target / 'w01_nominal_gp.bin'
    archived = ARCHIVE / case / 'models/w01_nominal_gp.bin'
    shutil.copyfile(archived, carrier_path)
    wheel = np.frombuffer(data['mapping'], dtype=source.DOF)['role'] == 1
    carrier = composite.carrier_bins(carrier_path, data['mapping'])
    carrier_mean = composite.held_force_means(carrier[:, wheel])
    times = np.arange(FRAMES) * UPDATE
    old_times = np.maximum(0., times - NATIVE)
    phase = clock.map(times, speed, PHASE_SPEED)
    old_phase = clock.map(old_times, speed, PHASE_SPEED)
    paired = np.column_stack((old_phase, phase)).ravel()
    states = predict(core, tail, speed, paired).reshape(FRAMES, 2, 3 * WIDTH)
    r = states[:, 1, :WIDTH]
    q_old = states[:, 0, WIDTH:2*WIDTH]
    q = states[:, 1, WIDTH:2*WIDTH]
    v = (q - q_old) / NATIVE
    b = states[:, 1, 2*WIDTH:]
    beta = data['beta']
    mass = data['mass']
    anchor = data['anchor']
    explicit_bias = r - mass * (beta[0] * q + beta[1] * v)

    direct_path = target / 'direct_intercept.bin'
    reference_path = target / 'explicit_reference.bin'
    composite.export_affine(direct_path, times, anchor, b - carrier_mean, mass, beta)
    export_reference(reference_path, times, q + anchor, v, r - carrier_mean, mass, beta)
    direct_audit = composite.audit_native_reconstruction(direct_path, times, anchor, b, carrier[:, wheel],
                                                          carrier_mean, mass)
    delta = b - explicit_bias
    report = dict(schema='w01_conditional_force_case_v1', heldout_speed_m_s=speed,
                  training_speeds_m_s=list(TRAINING), native_step_s=NATIVE, feedback_step_s=UPDATE,
                  data_scope='Frozen model queries and archived coarse-only carrier. Fine holdout excluded.',
                  endpoint_only_tail_first_native_ms=float(times[np.flatnonzero(phase > CORE_END)[0]] * 1000)
                  if (phase > CORE_END).any() else None,
                  nominal_model=source.model_receipt(carrier_path),
                  members={name: source.model_receipt(path) for name, path in
                           (('direct_intercept', direct_path), ('explicit_reference', reference_path))},
                  explicit_velocity='Difference of two query posterior positions spaced by the native 0.5 µs step',
                  direct_velocity='Included in each archived training-speed teacher at its physical old-half-step clock',
                  direct_native_reconstruction=direct_audit,
                  same_state_force_difference_n={name: {
                      'rms': float(np.sqrt(np.mean(delta[mask]**2))),
                      'peak': float(np.max(np.abs(delta[mask])))} for name, mask in
                      (('whole', np.ones(len(times), dtype=bool)), ('76_to_88_ms', (times >= .076) & (times < .088)))})
    replay.write_status(target / 'fit_receipt.json', report)
    print(f'{case}: both model files and mapping audit saved', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if (out/'shared_fit.json').exists() or any((out/case/'models').exists() for case in CASES):
        raise FileExistsError('Use an unused W01 run directory')
    core_phase, tail_phase = phase_grid(0., CORE_END), phase_grid(OVERLAP_START, TAIL_END)
    data = build_training(core_phase, tail_phase, training_root=composite.TRAINING_ROOT,
                          midpoint_bins=out/'inputs/midpoint_bins.npz')
    print('Prepared raw labels by training speed', flush=True)
    core, tail, config = fit_models(data, core_phase, tail_phase)
    clock = source.ProgressClock(*source.read_drive_curve(source.SOURCE_DECK))
    for case, speed in CASES.items():
        export_case(out, case, speed, data, core, tail, clock)
    replay.write_status(out/'shared_fit.json', dict(
        schema='w01_shared_conditional_gp_v1', training_speeds_m_s=list(TRAINING),
        phase_coordinate='Physical time in preload, otherwise travel expressed on 1.95 m/s drive clock',
        overlap_phase_s=[OVERLAP_START, CORE_END], endpoint_tail_phase_end_s=TAIL_END,
        config=config, core=core.diagnostics, tail=tail.diagnostics,
        input_receipts=data['receipts'], source_sha256=replay.sha256(Path(__file__)),
        model_source_sha256=replay.sha256(Path(__file__).with_name('conditional_phase_gp.py'))))
    print(out/'shared_fit.json', flush=True)


if __name__ == '__main__':
    main()
