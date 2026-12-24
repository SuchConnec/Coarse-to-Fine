"""Measure native transmitted angular impulse errors from the frozen 21-donor holdouts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


RUN_ROOT = Path('F:/Coarse-to-Fine/EJS01-fixed-stroke-speed-retrain21-20261214-r01')
CASES = ('speed_4p125', 'speed_5p375')
LANES = ('raw_c144', 'gp_only', 'gp_pd', 'f3')


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return dict(path=path.as_posix(), bytes=path.stat().st_size, sha256=digest.hexdigest())


def load_torque(source):
    folder = Path(source['path'])
    native_path = folder / 'receipt.json'
    trajectory_path = folder / 'trajectory.npz'
    native = json.loads(native_path.read_text(encoding='utf-8'))
    native_fingerprint = fingerprint(native_path)
    trajectory_fingerprint = fingerprint(trajectory_path)
    if (native['status'] != 'solved' or not native['physical_checks']
            or not all(native['physical_checks'].values())
            or native_fingerprint['sha256'] != source['native_receipt_sha256']
            or trajectory_fingerprint['sha256'] != source['trajectory_sha256']
            or trajectory_fingerprint['sha256'] != native['source_hashes']['trajectory.npz']):
        raise ValueError(f'Source does not match an accepted frozen comparison: {folder}')
    with np.load(trajectory_path, allow_pickle=False) as data:
        edges = np.asarray(data['torque_edges_s'], dtype=np.float64)
        centers = np.asarray(data['torque_time_s'], dtype=np.float64)
        torque = np.asarray(data['transmitted_torque_nm'], dtype=np.float64)
    if (edges.ndim != 1 or len(edges) != len(torque) + 1 or centers.shape != torque.shape
            or torque.ndim != 1 or not np.isfinite(torque).all()
            or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0.)
            or not np.allclose(centers, (edges[:-1] + edges[1:]) / 2, rtol=0., atol=1e-15)):
        raise ValueError(f'Invalid native torque bins: {folder}')
    return edges, torque, dict(native_receipt=native_fingerprint, trajectory=trajectory_fingerprint)


def integrate_window(edges, torque, reference, start, end):
    """Integrate bin-mean torque difference, resetting cumulative impulse at start."""
    if not edges[0] <= start < end <= edges[-1]:
        raise ValueError('Scoring interval is outside the measured torque-bin horizon')
    grid = np.r_[start, edges[(edges > start) & (edges < end)], end]
    dt = np.diff(grid)
    indices = np.searchsorted(edges, (grid[:-1] + grid[1:]) / 2, side='right') - 1
    error = torque[indices] - reference[indices]
    accumulated = np.r_[0., np.cumsum(dt * error)]
    # The bin torque is constant, so cumulative error varies linearly on each
    # bin. Integrate its square exactly, including partial bins at window edges.
    left, right = accumulated[:-1], accumulated[1:]
    rms = np.sqrt(np.sum(dt * (left**2 + left * right + right**2) / 3) / (end - start))
    return dict(cumulative_rms_nm_s=float(rms),
                cumulative_peak_abs_nm_s=float(np.abs(accumulated).max()),
                endpoint_signed_error_nm_s=float(accumulated[-1]),
                endpoint_abs_error_nm_s=float(abs(accumulated[-1])),
                integrated_abs_torque_error_nm_s=float(np.sum(dt * np.abs(error))))


def evaluate_case(root, case):
    comparison = root / case / 'comparison.json'
    report = json.loads(comparison.read_text(encoding='utf-8'))
    if report['case_id'] != case or report['split'] != 'holdout':
        raise ValueError(f'Expected a frozen holdout comparison: {comparison}')
    data = {lane: load_torque(report['source'][lane]) for lane in LANES}
    edges, reference, _ = data['f3']
    if (edges[0] != 0. or abs(edges[-1] - report['windows_s']['full'][1]) > 1e-15
            or not np.allclose(np.diff(edges), .0002, atol=1e-15, rtol=0.)):
        raise ValueError(f'Torque edges do not cover the declared full score interval: {case}')
    if any(not np.array_equal(data[lane][0], edges) for lane in LANES):
        raise ValueError(f'Source torque bin clocks differ: {case}')
    # The bin edge equals the declared score horizon mathematically. Avoid a
    # false out-of-range result from decimal representation of that endpoint.
    windows = {}
    for name, (start, end) in report['windows_s'].items():
        if name == 'full':
            end = float(edges[-1])
        windows[name] = dict(window_s=[start, end], metrics={
            lane: integrate_window(edges, data[lane][1], reference, start, end) for lane in LANES})
    return dict(peak_speed_rad_s=report['peak_speed_rad_s'], comparison=fingerprint(comparison),
                source={lane: data[lane][2] for lane in LANES},
                frozen_prediction_receipt_sha256=report['frozen_prediction_receipt_sha256'],
                bin_count=len(reference), mean_bin_width_s=float(np.mean(np.diff(edges))),
                full_horizon_s=[float(edges[0]), float(edges[-1])],
                f3_signed_total_impulse_nm_s=float(np.dot(reference, np.diff(edges))),
                f3_integrated_abs_torque_nm_s=float(np.dot(np.abs(reference), np.diff(edges))),
                windows=windows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, default=RUN_ROOT)
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('impulse.json'))
    args = parser.parse_args()
    result = dict(schema='ejs01-frozen-holdout-transmitted-angular-impulse-v1',
                  reference='F3', units='N m s',
                  source_signal='Native transmitted torque on the output hub, defined as the difference of angular impulse at the 0.2 ms bin edges divided by the bin width.',
                  definition='E(t) = integral from the window start to t of (tau_lane - tau_F3). Torque is interpreted as the native bin mean, constant within each bin. The cumulative trajectory is piecewise linear, and its time RMS is integrated analytically.',
                  endpoint_note='A signed net impulse error can cancel across opposite torque directions. Cumulative RMS and cumulative peak retain the within-window discrepancy.',
                  scope='Transmitted contact torque impulse only; no GP correction-force impulse, total rotational momentum, or boundary reconstruction.',
                  cases={case: evaluate_case(args.run_root, case) for case in CASES})
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
