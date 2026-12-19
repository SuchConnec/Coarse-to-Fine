"""Parameter-only boundary diagnostics for the frozen 36-case GP."""
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.distance import cdist
from scipy.stats import qmc

KEYS = ['relative_speed_m_s', 'axis_ratio_1', 'axis_ratio_2', 'angle_1_deg', 'angle_2_deg']
SEED = 2026101057


def hull_check(point, hull):
    matrix = np.vstack([hull.T, np.ones(len(hull))])
    target = np.r_[point, 1.]
    result = linprog(np.zeros(len(hull)), A_eq=matrix, b_eq=target,
                     bounds=(0., None), method='highs')
    if not result.success:
        if result.status != 2:
            raise RuntimeError(result.message)
        return dict(inside=False, coefficients=None, residual=None)
    error = float(np.max(np.abs(matrix @ result.x - target)))
    assert error < 1e-8 and result.x.min() >= -1e-10
    return dict(inside=True, coefficients=result.x.tolist(), residual=error)


def select(records, train36):
    training = np.array([[records[c][k] for k in KEYS] for c in train36])
    low, span = training.min(axis=0), np.ptp(training, axis=0)
    assert np.all(span > 0)
    existing = (np.array([[row[k] for k in KEYS] for row in records.values()]) - low) / span
    hull = (training - low) / span
    proposals = qmc.LatinHypercube(d=5, seed=SEED).random(256)
    audits, eligible = [], []
    for i, point in enumerate(proposals):
        hc = hull_check(point, hull)
        distance = float(cdist(point[None], existing).min())
        audits.append(dict(index=i, normalized=point.tolist(), nearest_existing=distance, hull=hc))
        if hc['inside'] and distance >= .12:
            eligible.append(i)
    picks = []
    for _ in range(2):
        available = [i for i in eligible if i not in picks]
        if not available:
            raise RuntimeError('Insufficient interior proposals')
        def score(i):
            return min(audits[i]['nearest_existing'],
                       float(cdist(proposals[i:i+1], proposals[picks]).min()) if picks else float('inf'))
        chosen = min(available, key=lambda i: (-score(i), i))
        assert score(chosen) >= .12
        picks.append(chosen)
    anchor = np.array([.5, .43, .57, .46, .54])
    points = [proposals[i] for i in picks]
    roles = [('interior', 'interior_far_1'), ('interior', 'interior_far_2')]
    for index, role in ((0, 'speed_upper'), (1, 'shape1_upper'), (3, 'pose1_upper')):
        point = anchor.copy(); point[index] = 1.
        points.append(point); roles.append(('boundary', role))
    points.append(np.array([.5, 1., 0., 1., 0.]))
    roles.append(('boundary', 'shape_pose_corner'))
    for index, role in ((0, 'speed_plus_10_percent_span'), (1, 'shape1_plus_10_percent_span')):
        point = anchor.copy(); point[index] = 1.1
        points.append(point); roles.append(('extrapolation', role))
    rows = []
    for i, (point, (stratum, role)) in enumerate(zip(points, roles)):
        cid = f'B57{i}'
        distance = float(cdist(point[None], existing).min())
        assert cid not in records and distance > 1e-6
        hc = hull_check(point, hull)
        rows.append(dict(case_id=cid, group_id=cid, split='validation',
            family='boundary_diagnostic_v57', stratum=stratum, design_role=role,
            execution_order=i, normalized=point.tolist(), nearest_existing=distance,
            nearest_train36=float(cdist(point[None], hull).min()),
            in_training_box=bool(np.all((point >= 0) & (point <= 1))),
            train36_hull=hc, **dict(zip(KEYS, (low + span * point).tolist()))))
    # Extrapolation pairs differ from their boundary controls in one variable only.
    for inner, outer, index in ((2, 6, 0), (3, 7, 1)):
        delta = np.array(rows[outer]['normalized']) - rows[inner]['normalized']
        np.testing.assert_allclose(delta, np.eye(5)[index] * .1, atol=1e-14)
        assert not rows[outer]['train36_hull']['inside']
    return rows, dict(seed=SEED, train_hull_ids=train36, keys=KEYS, low=low.tolist(),
        span=span.tolist(), range_from_actual_frozen_training=True, proposals=audits, interior_picks=picks,
        anchor_normalized=anchor.tolist(), no_dynamics_labels_used=True,
        diagnostic_not_final_test=True, passed=True)


def tests():
    simplex = np.vstack([np.zeros(5), np.eye(5)])
    assert hull_check(np.ones(5) / 10, simplex)['inside']
    assert not hull_check(np.ones(5), simplex)['inside']
    return dict(passed=True, hull_inside_and_outside=True, rectangular_box_not_hull=True)
