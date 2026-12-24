"""Fit the W01 compact-kernel nominal-force GP to the PADTHR 2 us labels."""

import argparse
import hashlib
from pathlib import Path
import struct
import sys

import numpy as np

import threshold_gp_replay as gp_replay
import threshold_replay as replay

sys.path.append(str(replay.ROOT.parent / 'w01_feedback_v01'))
from train_w01_autonomous_gp import (  # noqa: E402
    KERNEL_RADIUS, MAX_STRIDE, NUGGET, SEGMENT_BINS, fit_segment, metrics, wendland,
)


STEP_S = 4e-7
FORCE_S = 2e-6
END_S = .074
HOLD_STEPS = 5
MAX_RMS = .003
MAX_COMPONENT = .08
OUT = replay.RUNS / 'threshold_autonomous_gp_tilt18_F16_01/model_w01_tolerance'
LABEL_SOURCE = gp_replay.PAIR / 'nominal_kick'
HEADER = struct.Struct('<8siiqdq')
SECTION = struct.Struct('<qqqqq')
MAGIC = b'PADNGP1\0'


def training_labels():
    config = gp_replay.original_config()
    model = replay.source_model(LABEL_SOURCE)
    if float(model['tilt_deg']) != 18. or len(model['quad']) != 104:
        raise ValueError('Expected the archived 18-degree C104 source')
    pulse = config['kick_cycle']
    steps = config['end_cycle']
    clock = np.arange(steps+1) * STEP_S
    source = LABEL_SOURCE / 'applied_load.npz'
    with np.load(source, allow_pickle=False) as table:
        values = table['loads']
        np.testing.assert_array_equal(table['time_s'], clock)
        np.testing.assert_array_equal(table['node_ids'], [i+1 for i, _ in replay.DOFS])
        np.testing.assert_array_equal(table['dof'], [d for _, d in replay.DOFS])
        if int(table['nominal_hold_steps']) != HOLD_STEPS:
            raise ValueError('Expected five native steps per nominal-force bin')
    trace = gp_replay.callback_trace(LABEL_SOURCE, config)
    if np.any(trace[1:, 6:]) or np.count_nonzero(trace[0, 6:]) != 1:
        raise ValueError('Archived nominal-only replay contains additional callback loads')
    values[pulse, :2*len(replay.FREE)] -= trace[0, 6:]
    digest = hashlib.sha256(np.ascontiguousarray(values, dtype='<f8')).hexdigest()
    if digest != config['nominal_f64_loads_sha256']:
        raise ValueError('Removing the pulse failed to recover the exact frozen nominal table')
    held = values[:-1].reshape(-1, HOLD_STEPS, len(replay.DOFS))
    np.testing.assert_array_equal(held, np.broadcast_to(held[:, :1], held.shape))
    labels = held[:, 0].copy()
    if labels.shape != (round(END_S/FORCE_S), 227) or not np.isfinite(labels).all():
        raise ValueError('Unexpected nominal force labels')
    return labels, digest, float(trace[0, 4]*STEP_S)


def predict(segment, bins):
    """Evaluate the posterior on the same compact support as the native callback."""
    centers, alpha = segment.centers, segment.alpha
    right = np.searchsorted(centers, bins, side='right')
    forces = np.zeros((len(bins), alpha.shape[1]))
    for offset in range(-KERNEL_RADIUS, KERNEL_RADIUS):
        indices = right+offset
        valid = (indices >= 0) & (indices < len(centers))
        selected = indices[valid]
        weights = wendland(np.abs(bins[valid]-centers[selected])/(KERNEL_RADIUS*segment.stride))
        forces[valid] += weights[:, None]*alpha[selected]
    return forces


def fit(labels, known, max_rms, max_component):
    segments = []
    prediction = np.empty_like(labels)
    for start in range(0, len(labels), SEGMENT_BINS):
        stop = min(start+SEGMENT_BINS, len(labels))
        bins = np.arange(start, stop)
        stride = MAX_STRIDE
        while stride:
            segment = fit_segment(labels, known, start, stop, stride)
            if segment is not None:
                values = predict(segment, bins)
                residual = (values-labels[bins])[known[bins]]
                if (stride == 1 or not residual.size or
                        (np.sqrt(np.mean(residual**2)) <= max_rms and
                         np.max(np.abs(residual)) <= max_component)):
                    segments.append(segment)
                    prediction[bins] = values
                    break
            stride //= 2
        if not stride:
            raise ValueError(f'Insufficient training centers near bin {start}')
    return segments, prediction


def score(labels, prediction, enabled, windows):
    time = np.arange(len(labels))*FORCE_S
    result = {}
    for name, (start, end) in windows.items():
        include = enabled & (time >= start-1e-13) & (time < end-1e-13)
        if np.any(include):
            result[name] = metrics(labels, prediction, include)
    return result


def export(path, segments, bins, components):
    with path.open('xb') as stream:
        stream.write(HEADER.pack(MAGIC, components, HOLD_STEPS, bins, FORCE_S, len(segments)))
        for segment in segments:
            centers = segment.centers
            if not np.all(np.diff(centers) == segment.stride):
                raise ValueError('The production callback expects regularly spaced GP centers')
            stream.write(SECTION.pack(segment.start, segment.stop, int(centers[0]),
                                      segment.stride, len(centers)))
            segment.alpha.astype('<f8', copy=False).tofile(stream)


def train(out, max_rms, max_component):
    out.mkdir(parents=True, exist_ok=True)
    model_path = out/'nominal_gp.bin'
    report_path = out/'nominal_training.json'
    if model_path.exists() or report_path.exists():
        raise FileExistsError('Expected fresh nominal GP output paths')
    replay.configure_case(18., END_S, STEP_S)
    labels, source_digest, pulse_impulse = training_labels()
    windows = gp_replay.read_json(gp_replay.PAIR/'independent_F16_score.json')['window_intervals_s']
    bins, components = labels.shape
    known = np.ones(bins, dtype=bool)
    segments, predicted = fit(labels, known, max_rms, max_component)
    production = score(labels, predicted, known, windows)
    if any(row['rmse_n'] > max_rms or row['peak_component_error_n'] > max_component
           for row in production.values()):
        raise ValueError('The nominal GP exceeds the predeclared force-fit caps')
    num_centers = sum(len(segment.centers) for segment in segments)
    print(f'Nominal GP fitted {len(segments)} sections and {num_centers} centers', flush=True)

    indices = np.arange(bins)
    folds = {'isolated_2us_bins': indices % 11 == 5,
             'contiguous_8us_gaps': (indices % 67 >= 13) & (indices % 67 < 17)}
    held_out = {}
    for name, withheld in folds.items():
        _, inference = fit(labels, ~withheld, max_rms, max_component)
        held_out[name] = score(labels, inference, withheld, windows)
        print(f"{name}: {held_out[name]['whole']['rmse_n']:.6g} N RMS", flush=True)

    export(model_path, segments, bins, components)
    report = dict(
        definition='Phase-conditioned block-local Wendland C2 GP posterior mean with shared kernel across force components',
        source_nominal_labels=str(LABEL_SOURCE/'applied_load.npz'),
        source_nominal_f64_loads_sha256=source_digest, removed_pulse_impulse_Ns=pulse_impulse,
        original_fine_reference=gp_replay.original_config()['target_reference'],
        model=str(model_path.resolve()), model_sha256=replay.sha(model_path), model_bytes=model_path.stat().st_size,
        dense_truth_bytes=labels.nbytes, native_dt_s=STEP_S, nominal_bin_s=FORCE_S,
        native_steps_per_bin=HOLD_STEPS, bins=bins, components=components,
        dof_node_ids=[i+1 for i, _ in replay.DOFS], dof_axes=[d for _, d in replay.DOFS],
        kernel_radius_centers=KERNEL_RADIUS, nugget=NUGGET, section_bins=SEGMENT_BINS,
        section_count=len(segments), coefficients_per_dof=num_centers,
        section_counts_by_stride={str(s): sum(section.stride == s for section in segments)
                                  for s in sorted({section.stride for section in segments})},
        force_fit_caps=dict(rms_N=max_rms, peak_component_N=max_component),
        same_18deg_force_fit=production, known_phase_holdouts=held_out, window_intervals_s=windows,
        validation_scope='Production fit uses all archived 18-degree labels. Offline holdouts omit their labels from '
                         'both the fit and the center-stride choice. Whole-trajectory transfer is untested.',
    )
    replay.BASE.write_json(report_path, report)
    print(f'Wrote {model_path} and {report_path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--max-rms-n', type=float, default=MAX_RMS)
    parser.add_argument('--max-peak-n', type=float, default=MAX_COMPONENT)
    args = parser.parse_args()
    if not all(np.isfinite(v) and v > 0. for v in (args.max_rms_n, args.max_peak_n)):
        parser.error('Expected positive finite force-fit caps')
    train(args.out, args.max_rms_n, args.max_peak_n)


if __name__ == '__main__':
    main()
