"""Fit coarse-state feedback to same-phase teacher differences for the 18-degree replay."""

import argparse
import json
from pathlib import Path

import numpy as np

import threshold_replay as replay
from threshold_f16_target import PREPARED, WINDOWS


BASELINE = replay.RUNS / 'threshold_pd_tilt18_F16_pair01/pd_kick'
RAW = replay.RUNS / 'threshold_replay_tilt18_C_dt040_74ms_01'
SAMPLE_INTERVAL = 20e-6
GUARD_INTERVAL = 0.12e-3
TRAIN_SAMPLES = 384
NOISE_VARIANCE = 1e-8
SEED = 41


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def coarse_states(folder, cycles, nominal_digest=None):
    receipt = read_json(folder / 'receipt.json')
    if receipt['status'] != 'native_completed':
        raise ValueError(f'Coarse trajectory has not completed in {folder}')
    callback = receipt.get('callback_config', {})
    if (receipt.get('kick_dv_m_s', 0.) != 0. or callback.get('kick_dv_m_s', 0.) != 0.
            or callback.get('feedback_enabled', False)):
        raise ValueError(f'Expected an unperturbed trajectory without feedback in {folder}')
    if nominal_digest is not None and receipt.get('nominal_f64_loads_sha256') != nominal_digest:
        raise ValueError(f'Unperturbed anchor has a different 2 us nominal load in {folder}')
    model = replay.source_model(folder)
    for key in ('initial_m', 'quad', 'top', 'ground_profile_m'):
        np.testing.assert_array_equal(model[key], replay.SMALL[key])
    history_path = folder / f'{replay.CASE}T01'
    time, global_state, groups = replay.BASE.history(history_path, preload=True)
    native_cycles = np.rint(time/replay.DT).astype(int)
    np.testing.assert_array_equal(native_cycles, np.arange(len(native_cycles)))
    np.testing.assert_allclose(global_state[:, 6], replay.DT, rtol=1e-5, atol=0.)
    if cycles[-1] >= len(time) or not np.all(np.diff(cycles) > 0):
        raise ValueError(f'The archived native clock does not cover the requested frames in {folder}')
    group = groups[4]
    if group['codes'][:4] != [1, 2, 4, 5]:
        raise ValueError('Expected native DX, DY, VX and VY channels')
    columns = {int(node): slot for slot, node in enumerate(group['entity_ids'])}
    selected = [columns[int(node)+1] for node in replay.FREE]
    result = group['data'][cycles[:, None], selected, :4].astype('<f8')
    result[..., :2] += model['initial_m'][replay.FREE]
    if not np.isfinite(result).all():
        raise ValueError(f'Nonfinite coarse state in {folder}')
    return result


def teacher(state, target, gains):
    """Reference PD acceleration on absolute XY and the previous native half-step velocity."""
    return -gains[0]*(state[..., :2]-target[..., :2]) - gains[1]*(state[..., 2:]-target[..., 2:])


def fit_linear_gp(features, labels):
    """Shared linear-kernel GP posterior mean, evaluated in its two-dimensional weight space."""
    scales = np.sqrt(np.mean(features**2, axis=0))
    scale_label = float(np.sqrt(np.mean(labels**2)))
    if np.any(scales <= 0.) or scale_label <= 0.:
        raise ValueError('The unperturbed lanes must differ in displacement and velocity')
    normalized = features/scales
    by_magnitude = np.argsort(np.linalg.norm(normalized, axis=1), kind='stable')
    rng = np.random.default_rng(SEED)
    strata = np.array_split(by_magnitude, 4)
    ids = np.concatenate([rng.choice(stratum, size=TRAIN_SAMPLES//len(strata), replace=False)
                          for stratum in strata])
    x_fit, y_fit = normalized[ids], labels[ids]/scale_label
    # Unit prior covariance on the weights yields K(x, x') = x·x'.
    design_condition = float(np.linalg.cond(x_fit))
    if not np.isfinite(design_condition):
        raise ValueError('The training sample cannot identify the two feedback slopes')
    beta = np.linalg.solve(x_fit.T@x_fit + NOISE_VARIANCE*np.eye(2), x_fit.T@y_fit)
    return beta*scale_label/scales, design_condition, ids


def score_force(features, labels, masses, beta):
    target = labels * masses[None, :, None]
    error = (features@beta-labels) * masses[None, :, None]
    return dict(frames=len(features), force_rms_N=float(np.sqrt(np.mean(target**2))),
                force_error_rms_N=float(np.sqrt(np.mean(error**2))),
                force_error_max_abs_N=float(np.max(abs(error))))


def select_window(times, interval, margin=0.):
    return (times >= interval[0] - margin) & (times <= interval[1] + margin)


def train(args):
    if args.raw.resolve() == args.anchor.resolve():
        raise ValueError('Use distinct unperturbed raw and nominal-force coarse histories')
    baseline = read_json(BASELINE / 'receipt.json')
    replay.configure_case(float(baseline['tilt_deg']), baseline['end_s'], baseline['dt_s'])
    config = baseline['callback_config']
    kick, end = config['kick_cycle'], config['end_cycle']
    stride = config['feedback_update_every_native_steps']
    gains = np.array([config['kp_s_minus_2'], config['kd_s_minus_1']])
    if end != replay.STEPS or len(replay.FREE) != 112 or stride != 2 or not 0 < kick < end:
        raise ValueError('Expected the archived C104 reference-PD clock and node list')
    prepared = read_json(args.target.with_name('prep_receipt.json'))
    if Path(prepared['source_reference']).resolve() != Path(config['target_reference']).resolve():
        raise ValueError('Prepared feedback target differs from the original 26,624-element reference')
    if replay.sha(args.target) != prepared['frames_sha256']:
        raise ValueError('Prepared F16 target does not match its reconstruction receipt')
    target = np.load(args.target, mmap_mode='r', allow_pickle=False)
    if target.shape != (end+2, replay.MASTER+1, 4) or target.dtype != np.dtype('<f8'):
        raise ValueError('Expected prepared XY and half-step velocity on the native time grid')

    sample_stride = round(SAMPLE_INTERVAL/replay.DT)
    samples = np.arange((kick+1) % stride, end+1, sample_stride)
    times = samples*replay.DT
    deployed = np.arange(kick+1, end+1)
    anchor_cycles = np.union1d(samples, deployed)
    raw = coarse_states(args.raw, samples)
    anchor = coarse_states(args.anchor, anchor_cycles, config['nominal_f64_loads_sha256'])
    anchor_sample = anchor[np.searchsorted(anchor_cycles, samples)]
    teacher_target = target[samples[:, None], replay.FREE]
    labels = teacher(raw, teacher_target, gains)-teacher(anchor_sample, teacher_target, gains)
    delta = raw-anchor_sample
    features = np.stack((delta[..., :2], delta[..., 2:]), axis=-1)
    windows = {key: WINDOWS[key] for key in ('front_touch', 'shared_support')}
    held = np.logical_or.reduce([select_window(times, interval, GUARD_INTERVAL)
                                 for interval in windows.values()])
    fit_features, fit_labels = features[~held].reshape(-1, 2), labels[~held].ravel()
    beta, condition, fit_ids = fit_linear_gp(fit_features, fit_labels)
    selected_frames = samples[~held][fit_ids//(2*len(replay.FREE))]
    if np.any(beta >= 0.):
        raise ValueError('Expected restoring signed state slopes')

    masses = replay.BASE.cell_mass(replay.SMALL)[replay.FREE]
    offline = {}
    for name, interval in windows.items():
        score = select_window(times, interval)
        offline[name] = score_force(features[score], labels[score], masses, beta)
    cancellation_residual = float(np.max(abs(features@(-gains)-labels)))
    if cancellation_residual > 1e-8:
        raise ValueError('Same-phase teacher differencing did not cancel the fine reference')

    args.out.mkdir(parents=True, exist_ok=True)
    bias_file = args.out / 'phase_anchor_xy.f64'
    shape = (len(deployed), len(replay.FREE), 6)
    with bias_file.open('xb') as stream:
        for first in range(0, len(deployed), 4096):
            rows = deployed[first:first+4096]
            coarse = anchor[np.searchsorted(anchor_cycles, rows)]
            bias = teacher(coarse, target[rows[:, None], replay.FREE], gains)
            if not np.isfinite(bias).all():
                raise ValueError('Nonfinite offline phase bias')
            np.concatenate((coarse, bias), axis=-1).astype('<f8', copy=False).tofile(stream)
    if bias_file.stat().st_size != 8*np.prod(shape):
        raise ValueError('Incomplete offline feedback table')

    report = dict(method='shared linear-kernel Gaussian process on same-phase teacher differences',
                  training_pair={'raw': str(args.raw.resolve()), 'unperturbed_nominal_anchor': str(args.anchor.resolve())},
                  teacher_only_target=str(args.target.resolve()), prepared_target_sha256=prepared['frames_sha256'],
                  original_fine_reference=prepared['source_reference'],
                  teacher_gains_kp_kd=gains.tolist(), slope_coefficients_kp_kd=beta.tolist(),
                  nominal_f64_loads_sha256=config['nominal_f64_loads_sha256'],
                  noise_variance=NOISE_VARIANCE, sample_interval_s=SAMPLE_INTERVAL,
                  seed=SEED, sampled_training_scalars=len(fit_ids),
                  selected_training_cycles=selected_frames.tolist(), input_condition_number=condition,
                  held_windows_s=windows, excluded_guard_s=GUARD_INTERVAL,
                  max_teacher_cancellation_residual_m_s2=cancellation_residual,
                  offline_held_window_teacher_force_score=offline,
                  phase_anchor=dict(file=bias_file.name, sha256=replay.sha(bias_file), shape=shape,
                                    cycles_inclusive=[kick+1, end], dtype='<f8', order='C',
                                    fields=['x_m', 'y_m', 'vx_minus_m_s', 'vy_minus_m_s', 'ax_m_s2', 'ay_m_s2']),
                  note='Phase bias contains offline F16 teacher acceleration on the unperturbed nominal anchor. '
                       'The pulse trajectories do not appear in the fit or in the phase table.')
    replay.BASE.write_json(args.out / 'training.json', report)
    print(json.dumps(dict(slope_coefficients_kp_kd=beta.tolist(), scores=offline,
                          phase_anchor=str(bias_file.resolve())), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=RAW)
    parser.add_argument('--target', type=Path, default=PREPARED / 'frames.npy')
    parser.add_argument('--anchor', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    train(parser.parse_args())


if __name__ == '__main__':
    main()
