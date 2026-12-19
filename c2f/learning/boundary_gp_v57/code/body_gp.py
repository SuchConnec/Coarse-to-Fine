"""Shared one-body GP with complete two-body causal context."""
from __future__ import annotations

import numpy as np
from scipy.linalg import cholesky, cho_solve
from scipy.spatial.distance import cdist

LAGS = np.array([24., 12., 6., 0.]) * 1e-6
DURATION = 316 * 6e-6


def rotation(angle_deg):
    a = np.deg2rad(angle_deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def sample_history(times, x, v, starts, x0):
    queries = np.asarray(starts)[:, None] - LAGS
    valid = queries >= -2e-14
    clipped = np.maximum(queries, 0.)
    if clipped.max() > times[-1] + 2e-12 or clipped.min() < times[0] - 2e-12:
        raise ValueError('Causal history not covered by source trajectory')
    def interpolate(values):
        flat = values.reshape(len(times), -1)
        out = np.stack([np.interp(clipped.ravel(), times, flat[:, k])
                        for k in range(flat.shape[1])], axis=-1)
        return out.reshape(*queries.shape, 98, 2)
    raw = np.concatenate((interpolate(x) - x0, interpolate(v)), axis=-1)
    return raw, valid


def local_context(raw, x0, edge, record, velocity0, body):
    if raw.shape[1:] != (4, 98, 4):
        raise ValueError('Expected four history samples, 98 nodes and four channels')
    order = np.r_[np.arange(body * 49, (body + 1) * 49),
                  np.arange((1 - body) * 49, (2 - body) * 49)]
    r = rotation(record[f'angle_{body + 1}_deg'])
    state = raw[:, :, order].copy()
    state[..., :2] = state[..., :2] @ r
    state[..., 2:] = state[..., 2:] @ r
    center = x0[body * 49:(body + 1) * 49].mean(axis=0)
    geometry = (x0[order] - center) @ r
    local_edges = []
    for b in (body, 1 - body):
        mask = (edge[0] // 49 == b) & (edge[1] // 49 == b)
        local_edges.append(edge[:, mask] - b * 49)
    np.testing.assert_array_equal(local_edges[0], local_edges[1])
    pairs = np.concatenate((local_edges[0], local_edges[1] + 49), axis=1)
    if pairs.shape[1] != edge.shape[1]:
        raise ValueError('Unexpected cross-body mesh edge')
    src, dst = pairs
    d0 = geometry[dst] - geometry[src]
    length = np.linalg.norm(d0, axis=-1)
    h = np.median(length)
    current = geometry[None] + state[:, -1, :, :2]
    delta = current[:, dst] - current[:, src]
    ef = np.concatenate((np.broadcast_to(d0 / h, delta.shape), delta / h,
                         (np.linalg.norm(delta, axis=-1) / length)[..., None]), axis=-1)
    relative_angle = np.deg2rad(record[f'angle_{2 - body}_deg'] - record[f'angle_{body + 1}_deg'])
    relative_velocity = (velocity0[(1 - body) * 49:(2 - body) * 49].mean(axis=0)
                         - velocity0[body * 49:(body + 1) * 49].mean(axis=0)) @ r
    parameters = np.r_[record['relative_speed_m_s'] / 100.,
                       record[f'axis_ratio_{body + 1}'], record[f'axis_ratio_{2 - body}'],
                       np.cos(relative_angle), np.sin(relative_angle), relative_velocity / 100.]
    return state, geometry, ef, parameters


def fit_normalization(cases, fitted_ids):
    sums, squares, count = np.zeros(4), np.zeros(4), 0
    fs, fss, fc = np.zeros(2), 0., 0
    parameters = []
    for case in cases:
        d = case['data']
        for body in (0, 1):
            state, _, _, p = local_context(case['raw'], d['initial_geometry'], d['edge_index'],
                                           case['record'], case['velocity0'], body)
            present = state[:, -1].reshape(-1, 4)
            sums += present.sum(axis=0)
            squares += (present ** 2).sum(axis=0)
            count += len(present)
            force = d['correction_force'][:, body * 49:(body + 1) * 49] @ rotation(case['record'][f'angle_{body + 1}_deg'])
            fs += force.sum(axis=(0, 1))
            fss += float(np.sum(force ** 2))
            fc += force.shape[0] * 49
            parameters.append(p)
    mean = sums / count
    std = np.sqrt(np.maximum(squares / count - mean ** 2, 0.))
    std = np.where(std > 1e-8, std, 1.)
    fm = fs / fc
    fstd = float(np.sqrt(max(fss / (2 * fc) - np.mean(fm ** 2), 0.)))
    if fstd < 1e-8:
        raise ValueError('Degenerate force normalization')
    p = np.asarray(parameters)
    ps = p.std(axis=0)
    return dict(state_mean=mean.tolist(), state_std=std.tolist(),
                force_mean=fm.tolist(), force_std=fstd,
                parameter_mean=p.mean(axis=0).tolist(),
                parameter_std=np.where(ps > 1e-8, ps, 1.).tolist(),
                fitted_cases=list(fitted_ids), fit_on='pooled TRAIN cases and both roles only',
                per_case_normalization=False, per_body_normalization=False)


def feature_rows(raw, valid, starts, x0, edge, record, velocity0, norm):
    rows, parameters = [], []
    for body in (0, 1):
        state, geometry, ef, p = local_context(raw, x0, edge, record, velocity0, body)
        hist = (state - norm['state_mean']) / norm['state_std']
        hist *= valid[:, :, None, None]
        values = hist.transpose(0, 2, 1, 3).reshape(len(starts), -1)
        mask = np.broadcast_to(valid[:, None, :], (len(starts), 98, 4)).reshape(len(starts), -1)
        edges = ef.reshape(len(starts), -1)
        geom = np.broadcast_to((geometry / .1).ravel(), (len(starts), geometry.size))
        # Group RMS weights do not depend on the number of scalar entries.
        rows.append(np.concatenate((np.asarray(starts)[:, None] / DURATION,
                    values / np.sqrt(values.shape[1]), mask / np.sqrt(mask.shape[1]),
                    edges / np.sqrt(edges.shape[1]), geom / np.sqrt(geom.shape[1])), axis=1))
        parameters.append((p - norm['parameter_mean']) / norm['parameter_std'])
    return np.concatenate(rows), np.asarray(parameters)


def targets(case, norm):
    values = []
    for body in (0, 1):
        f = case['data']['correction_force'][:, body * 49:(body + 1) * 49]
        f = f @ rotation(case['record'][f'angle_{body + 1}_deg'])
        values.append(((f - norm['force_mean']) / norm['force_std']).reshape(len(f), 98))
    return np.concatenate(values)


def restore_force(prediction, record, norm):
    prediction = prediction.reshape(2, -1, 49, 2)
    forces = []
    for body in (0, 1):
        local = prediction[body] * norm['force_std'] + norm['force_mean']
        forces.append(local @ rotation(record[f'angle_{body + 1}_deg']).T)
    return np.concatenate(forces, axis=1)


def matern(distance, length):
    r = np.sqrt(3.) * distance / length
    return (1 + r) * np.exp(-r)


class BodyGP:
    def __init__(self, centered_x, center, norm2, parameters, row_context, coefficient, theta):
        self.centered_x = centered_x
        self.center = center
        self.norm2 = norm2
        self.parameters = parameters
        self.row_context = row_context
        self.coefficient = coefficient
        self.theta = theta

    def distance(self, x):
        q = x - self.center
        return self.centered_distance(q)

    def centered_distance(self, q):
        d2 = np.einsum('ij,ij->i', q, q)[:, None] + self.norm2[None] - 2 * q @ self.centered_x.T
        ii, jj = np.where(d2 < 1e-9)
        if len(ii):
            delta = q[ii] - self.centered_x[jj]
            d2[ii, jj] = np.einsum('ij,ij->i', delta, delta)
        return np.sqrt(np.maximum(d2, 0.))

    def predict(self, x, parameters, row_context):
        amplitude, lh, lp = np.exp(self.theta)
        context_kernel = matern(cdist(parameters / np.sqrt(parameters.shape[1]),
                                      self.parameters / np.sqrt(parameters.shape[1])), lp)
        outputs = []
        for begin in range(0, len(x), 128):
            end = min(begin + 128, len(x))
            k = amplitude * matern(self.distance(x[begin:end]), lh)
            k *= context_kernel[row_context[begin:end, None], self.row_context[None]]
            outputs.append(k @ self.coefficient)
        return np.concatenate(outputs)


def fit_gp(x, y, parameters, row_context, theta, noise, progress=None):
    x = np.ascontiguousarray(x, dtype=np.float64)
    center = x.mean(axis=0)
    # This fit consumes its private feature buffer; keep only the centered copy.
    x -= center
    xc = x
    norm2 = np.einsum('ij,ij->i', xc, xc)
    gp = BodyGP(xc, center, norm2, parameters, row_context, None, np.asarray(theta))
    amplitude, lh, lp = np.exp(theta)
    kp = matern(cdist(parameters / np.sqrt(parameters.shape[1]),
                      parameters / np.sqrt(parameters.shape[1])), lp)
    k = np.empty((len(x), len(x)), dtype=np.float64, order='F')
    for begin in range(0, len(x), 256):
        end = min(begin + 256, len(x))
        k[begin:end] = amplitude * matern(gp.centered_distance(xc[begin:end]), lh)
        k[begin:end] *= kp[row_context[begin:end, None], row_context[None]]
        if progress:
            progress('kernel', completed_rows=end, total_rows=len(x))
    k[np.diag_indices_from(k)] += noise
    if progress:
        progress('cholesky', total_rows=len(x))
    from exact_backend import factor_solve
    gp.coefficient, gp.solver_audit = factor_solve(k, y, progress)
    return gp, y - noise * gp.coefficient


def predict_case(gp, case, norm):
    d = case['data']
    x, p = feature_rows(case['raw'], case['valid'], d['label_starts'], d['initial_geometry'],
                        d['edge_index'], case['record'], case['velocity0'], norm)
    rc = np.repeat(np.arange(2), len(d['label_starts']))
    return restore_force(gp.predict(x, p, rc), case['record'], norm)


def force_metrics(pred, truth, starts, contact_end_s):
    error = pred - truth
    def score(a, b):
        denom = float(np.linalg.norm(b))
        return dict(relative_l2=float(np.linalg.norm(a - b) / denom) if denom > 1e-12 else None,
                    vector_rms_error_N=float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=-1)))))
    result = score(pred, truth)
    result['per_body'] = [score(pred[:, b*49:(b+1)*49], truth[:, b*49:(b+1)*49]) for b in (0, 1)]
    after = starts >= contact_end_s
    result['post_contact'] = score(pred[after], truth[after]) if np.any(after) else None
    impulse_error = error.sum(axis=0) * 6e-6
    result['final_nodal_impulse_rms_N_s'] = float(np.sqrt(np.mean(np.sum(impulse_error ** 2, axis=-1))))
    result['net_resultant_error_rms_N'] = float(np.sqrt(np.mean(np.sum(error.sum(axis=1) ** 2, axis=-1))))
    return result
