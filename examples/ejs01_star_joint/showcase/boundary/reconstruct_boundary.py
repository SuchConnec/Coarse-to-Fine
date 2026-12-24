"""EJS01 boundary representation recovery from four retained TRAIN fine histories.

No FEM runs are performed. Fit a single affine-invariant linear residual
operator, jointly supervised with displacement and physical half-step velocity.
At evaluation the learned operator sees only the actual coarse trajectory.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path.insert(0, str(PROJECT / 'FEM/v016_learning/elastic_joint_reversal_r01'))
import compare_star as compare
import run_star as native


ARCHIVE = Path('F:/Coarse-to-Fine')
TRAIN = (
    ('EJS01-fixed-stroke-speed-compact-20261202-r01', 'speed_4p00'),
    ('EJS01-fixed-stroke-speed-expansion-20261209-r01', 'speed_4p1875'),
    ('EJS01-fixed-stroke-speed-compact-20261202-r01', 'speed_5p25'),
    ('EJS01-fixed-stroke-speed-expansion-20261209-r02', 'speed_5p417'),
)
RETRAIN = ARCHIVE / 'EJS01-fixed-stroke-speed-retrain21-20261214-r01'
QUERY = ('speed_4p125', 'speed_5p375')
LANES = ('raw_c144', 'gp_only', 'gp_pd')
SIGNALS = ('displacement_m', 'velocity_m_s')
RELATIVE_RIDGE = 1e-3


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            sha.update(block)
    return sha.hexdigest()


def ensure_hashed(path, receipt):
    actual = digest(path)
    if actual != receipt['source_hashes'][path.name]:
        raise ValueError(f'Native source fingerprint differs: {path}')
    return actual


def mesh(folder):
    receipt = read_json(folder / 'receipt.json')
    if receipt['status'] != 'solved' or not all(receipt['physical_checks'].values()):
        raise ValueError(f'Invalid native receipt: {folder}')
    path = folder / 'mesh.npz'
    ensure_hashed(path, receipt)
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in ('coords_m', 'elements', 'rubber_nodes', 'boundary_nodes')}


class Geometry:
    def __init__(self, coarse, fine):
        self.coarse = coarse
        self.fine = fine
        self.coarse_ids = coarse['rubber_nodes']
        self.boundary_ids = fine['boundary_nodes']
        xy = coarse['coords_m'][self.coarse_ids]
        fine_xy = fine['coords_m'][fine['rubber_nodes']]
        d, match = cKDTree(fine_xy).query(xy)
        if d.max() > 1e-10 or len(np.unique(match)) != len(match):
            raise ValueError('Coarse nodes must be unique coincident F3 material nodes')
        self.fine_coarse_ids = fine['rubber_nodes'][match]
        self.shared = np.isin(self.boundary_ids, self.fine_coarse_ids)

        cells = coarse['elements']
        edges = np.sort(np.stack((cells, np.roll(cells, -1, axis=1)), axis=-1), axis=-1)
        unique, counts = np.unique(edges.reshape(-1, 2), axis=0, return_counts=True)
        edges = unique[counts == 1]
        points = fine['coords_m'][self.boundary_ids]
        a, b = coarse['coords_m'][edges].transpose(1, 0, 2)
        delta = b - a
        fraction = np.clip(np.sum((points[:, None] - a) * delta, axis=2) / np.sum(delta * delta, axis=1), 0., 1.)
        projected = a + fraction[..., None] * delta
        distances = np.linalg.norm(projected - points[:, None], axis=-1)
        nearest = distances.argmin(axis=1)
        self.mapping_error = float(distances[np.arange(len(points)), nearest].max())
        # The nested polygonal boundary differs only by rounded coordinates.
        if self.mapping_error > 2e-12:
            raise ValueError(f'F3 boundary is not on coarse Q4 edges: {self.mapping_error:g} m')
        self.indices = np.searchsorted(self.coarse_ids, edges[nearest])
        if not np.array_equal(self.coarse_ids[self.indices], edges[nearest]):
            raise ValueError('Exterior edge contains nonmaterial node')
        self.weights = fraction[np.arange(len(points)), nearest]
        # Explicitly pin exact shared material nodes, including vertex ties.
        coincident = {int(f): i for i, f in enumerate(self.fine_coarse_ids)}
        for j in np.flatnonzero(self.shared):
            self.indices[j] = coincident[int(self.boundary_ids[j])]
            self.weights[j] = 0.
        # Remove all affine coordinate modes from features. Barycentric lift
        # is already affine-exact and a learned correction must preserve that.
        scaled = (xy - xy.mean(axis=0)) / np.max(np.linalg.norm(xy, axis=1))
        self.affine_basis, _ = np.linalg.qr(np.column_stack((np.ones(len(xy)), scaled)))

    def audit(self, points, grid):
        expected = self.coarse if grid == 'C144' else self.fine
        if not np.array_equal(points, expected['coords_m']):
            raise ValueError(f'Initial {grid} geometry differs from the training mapping')

    def lift(self, value):
        w = self.weights[None, :, None]
        return (1. - w) * value[:, self.indices[:, 0]] + w * value[:, self.indices[:, 1]]

    def features(self, value):
        mode = np.einsum('nk,tnv->tkv', self.affine_basis, value)
        linear = np.einsum('nk,tkv->tnv', self.affine_basis, mode)
        return (value - linear).reshape(len(value), -1)

    def reconstruct(self, value, coefficient):
        residual = (self.features(value) @ coefficient).reshape(len(value), len(self.boundary_ids), 2)
        return self.lift(value) + residual

    def receipt(self):
        return dict(coarse_material_nodes=len(self.coarse_ids), fine_boundary_nodes=len(self.boundary_ids),
                    common_boundary_nodes=int(self.shared.sum()),
                    novel_boundary_nodes=int((~self.shared).sum()),
                    max_initial_mapping_m=self.mapping_error,
                    interpolation='Q4 one-dimensional basis restricted to each fixed coarse exterior edge; exact shared nodes pinned')


def train_source(case, geo):
    root, name = case
    publication = ARCHIVE / root
    dataset = read_json(publication / 'dataset.json')
    row = next(r for r in dataset['cases']['train'] if r['case_id'] == name)
    folder = publication / 'cases' / name
    retention = read_json(folder / 'retention.json')
    if retention['split'] != 'train' or not retention['native_retained']:
        raise ValueError(f'Expected retained TRAIN native history: {folder}')
    fine = folder / 'F3'
    source = read_json(fine / 'receipt.json')
    if source['status'] != 'solved' or not all(source['physical_checks'].values()):
        raise ValueError(f'Invalid F3 receipt: {fine}')
    fine_mesh = mesh(fine)
    geo.audit(fine_mesh['coords_m'], 'F3')
    geo.audit(mesh(folder / 'C144')['coords_m'], 'C144')
    history = fine / 'EJS01T01'
    sha = ensure_hashed(history, source)
    time, glob, groups = native.native.history(history, preload=True)
    raw = native.native.node_history(groups[native.NODE_GROUP], np.arange(1, len(fine_mesh['coords_m']) + 1))
    declared = read_json(fine / 'speed_pilot.json')
    if declared['drive_scale'] != 1. or declared['peak_speed_rad_s'] != row['peak_command_rad_s']:
        raise ValueError('Unexpected TRAIN stroke or peak command speed')
    dt = source['actual_dt_s']
    if not np.allclose(glob[:, 6], dt, rtol=1.e-4, atol=0.):
        raise ValueError('Unexpected F3 native integration step')
    # Exclude the two terminal guard observations and use the accepted horizon.
    take = time <= declared['score_end_s'] + 1e-9
    # Slice only the selected material nodes from the native 12k-node frame.
    coarse = raw[:, geo.fine_coarse_ids, :][take].astype(float)
    boundary = raw[:, geo.boundary_ids, :][take].astype(float)
    if not np.isfinite(coarse).all() or not np.isfinite(boundary).all():
        raise ValueError('Nonfinite TRAIN history')
    return coarse, boundary, dict(case_id=name, split='train', speed_rad_s=row['peak_command_rad_s'],
        history=str(history), history_sha256=sha, receipt_sha256=digest(fine / 'receipt.json'),
        dataset_index_sha256=digest(publication / 'dataset.json'), observations=int(take.sum()),
        last_time_s=float(time[take][-1]), native_step_s=dt)


def fit(geo):
    # Equal weighting of whole TRAIN cases, and equal scale normalization of
    # displacement/velocity blocks from TRAIN alone. This shared coefficient
    # is linear and time-independent: d/dt of its displacement residual is
    # the same operator acting on coarse velocity at the velocity clock.
    data, sources = [], []
    for train in TRAIN:
        coarse, boundary, source = train_source(train, geo)
        features = [geo.features(coarse[..., j:j+2]) for j in (0, 2)]
        targets = [(boundary[..., j:j+2] - geo.lift(coarse[..., j:j+2])).reshape(len(coarse), -1) for j in (0, 2)]
        data.append((features, targets))
        sources.append(source)
        print('TRAIN read', train[1], source['observations'], flush=True)
    scales = [np.sqrt(np.mean([np.mean(features[j] ** 2) for features, _ in data])) for j in (0, 1)]
    f = data[0][0][0].shape[1]
    k = data[0][1][0].shape[1]
    gram, cross = np.zeros((f, f)), np.zeros((f, k))
    for features, targets in data:
        for x, y, scale in zip(features, targets, scales):
            norm = len(x) * len(TRAIN) * scale ** 2
            gram += (x.T @ x) / norm
            cross += (x.T @ y) / norm
    ridge = RELATIVE_RIDGE * np.trace(gram) / f
    coefficient = solve(gram + ridge * np.eye(f), cross, assume_a='pos')
    # The exact material anchor nodes have analytically zero residual.
    coefficient[:, np.repeat(geo.shared, 2)] = 0.
    if not np.isfinite(coefficient).all():
        raise ValueError('Nonfinite learned coefficient')
    return coefficient, sources, scales, float(ridge)


def archive_motion(folder, source, expected_coords, selection):
    receipt_path = folder / 'receipt.json'
    receipt = read_json(receipt_path)
    if (receipt['status'] != 'solved' or not all(receipt['physical_checks'].values())
            or digest(receipt_path) != source['native_receipt_sha256']):
        raise ValueError(f'Invalid scoring source receipt: {folder}')
    path = folder / 'trajectory.npz'
    if ensure_hashed(path, receipt) != source['trajectory_sha256']:
        raise ValueError(f'Different scoring trajectory: {folder}')
    with np.load(path, allow_pickle=False) as values:
        coords = values['coords_m']
        if not np.array_equal(coords, expected_coords):
            raise ValueError(f'Scoring geometry changed: {folder}')
        q = values['position_m'][:, selection] - coords[selection]
        v = values['velocity_m_s'][:, selection].astype(float)
        t = values['time_s']
        tv = values['velocity_time_s']
    return dict(displacement_m=(t, q), velocity_m_s=(tv, v))


def moments(error, timeline, indices):
    nodes = error[:, indices]
    rms_by_time = np.sqrt(np.mean(np.sum(nodes * nodes, axis=-1), axis=-1))
    peak = int(rms_by_time.argmax())
    return dict(rms=float(np.sqrt(np.trapezoid(rms_by_time ** 2, timeline) / (timeline[-1] - timeline[0]))),
                peak=float(rms_by_time[peak]), peak_time_s=float(timeline[peak]),
                samples=len(timeline), window_s=[float(timeline[0]), float(timeline[-1])])


def evaluate(name, geo, coefficient):
    report_path = RETRAIN / name / 'comparison.json'
    report = read_json(report_path)
    if report['split'] != 'holdout' or report['case_id'] != name:
        raise ValueError('Expected archived whole-case holdout')
    source = report['source']
    selection = np.r_[geo.fine_coarse_ids, geo.boundary_ids]
    fine_all = archive_motion(Path(source['f3']['path']), source['f3'], geo.fine['coords_m'], selection)
    n = len(geo.coarse_ids)
    projected = {key: (t, values[:, :n]) for key, (t, values) in fine_all.items()}
    reference = {key: (t, values[:, n:]) for key, (t, values) in fine_all.items()}
    inputs = {lane: archive_motion(Path(source[lane]['path']), source[lane], geo.coarse['coords_m'], geo.coarse_ids)
              for lane in LANES}
    inputs['projected_f3_diagnostic'] = projected
    metrics = {lane: {} for lane in inputs}
    for signal in SIGNALS:
        clock, truth = reference[signal]
        limits = [entry[signal][0] for entry in inputs.values()]
        left = max([clock[0]] + [c[0] for c in limits])
        right = min([clock[-1]] + [c[-1] for c in limits])
        windows = {window: (max(bounds[0], left), min(bounds[1], right))
                   for window, bounds in report['windows_s'].items()}
        timelines = {window: np.r_[lo, clock[(clock > lo) & (clock < hi)], hi]
                     for window, (lo, hi) in windows.items()}
        union = np.unique(np.concatenate(list(timelines.values())))
        fine_values = compare.align(clock, truth, union)
        for lane, entry in inputs.items():
            t, values = entry[signal]
            coarse = compare.align(t, values, union)
            lift = geo.lift(coarse)
            recovered = geo.reconstruct(coarse, coefficient)
            for window, timeline in timelines.items():
                select = np.searchsorted(union, timeline)
                scores = {}
                for method, value in (('q4', lift), ('learned', recovered)):
                    error = value[select] - fine_values[select]
                    scores[method] = {label: moments(error, timeline, mask) for label, mask in (
                        ('all_boundary', np.ones(len(geo.boundary_ids), dtype=bool)),
                        ('novel_boundary', ~geo.shared))}
                metrics[lane].setdefault(window, {})[signal] = scores
    result = dict(case_id=name, split='holdout', peak_speed_rad_s=report['peak_speed_rad_s'],
                  source_comparison=str(report_path), source_comparison_sha256=digest(report_path),
                  sources=source, windows_s=report['windows_s'], metrics=metrics)
    write_json(HERE / f'accuracy_{name}.json', result)
    print('HOLDOUT scored', name, flush=True)
    return result


def main():
    base, case = TRAIN[0]
    folder = ARCHIVE / base / 'cases' / case
    geo = Geometry(mesh(folder / 'C144'), mesh(folder / 'F3'))
    print('Mapping', geo.receipt(), flush=True)
    coefficient, sources, scales, ridge = fit(geo)
    model_path = HERE / 'model.npz'
    np.savez_compressed(model_path, coefficient=coefficient, coarse_ids=geo.coarse_ids,
                        fine_boundary_ids=geo.boundary_ids, matching_f3_ids=geo.fine_coarse_ids,
                        shared=geo.shared, indices=geo.indices, weights=geo.weights, affine_basis=geo.affine_basis)
    frozen = dict(schema='ejs01-fixed-linear-boundary-residual-v1', training_sources=sources,
                  model=str(model_path), model_sha256=digest(model_path), code_sha256=digest(Path(__file__)),
                  geometry=geo.receipt(), relative_ridge=RELATIVE_RIDGE, absolute_ridge=ridge,
                  training_feature_scales_q_v=scales, coefficient_shape=list(coefficient.shape),
                  fit_policy='TRAIN-only equal case weighting; global q/v joint ridge; coarse affine modes removed; fixed regularization; no DEV or HOLDOUT fitting')
    write_json(HERE / 'frozen.json', frozen)
    print('Model frozen before HOLDOUT trajectory access', flush=True)
    results = {case: evaluate(case, geo, coefficient) for case in QUERY}
    write_json(HERE / 'summary.json', dict(schema='ejs01-boundary-representation-comparison-v1', frozen=frozen,
        scoring='Physical F3 q and old-half-step v saved clocks (50 us observations); same window endpoints and support. Time trapezoid of mean squared node XY norm; peak=max frame RMS. Global motion.',
        cases=results))


if __name__ == '__main__':
    main()
