"""Controlled changes to the frozen shared-body GP inputs and role sharing."""
import copy
import numpy as np
from scipy.special import logsumexp
from body_gp import feature_rows, local_context, rotation, fit_gp, restore_force

EXTRA_LAGS = np.array([192., 96., 48., 24., 0.]) * 1e-6


def sample_lags(times, x, v, starts, x0, lags):
    query = np.asarray(starts)[:, None] - np.asarray(lags)
    valid = query >= -2e-14
    q = np.maximum(query, 0.).ravel()
    if q.min() < times[0]-2e-14 or q.max() > times[-1]+2e-14:
        raise ValueError('Causal history not covered')
    hi = np.clip(np.searchsorted(times, q, side='right'), 1, len(times)-1)
    lo = hi-1
    weight = (q-times[lo]) / (times[hi]-times[lo])
    if np.any(weight < -1e-7) or np.any(weight > 1+1e-7):
        raise ValueError('History extrapolation forbidden')
    def at(values):
        shape = (-1,) + (1,)*(values.ndim-1)
        result = values[lo]*(1-weight.reshape(shape)) + values[hi]*weight.reshape(shape)
        return result.reshape(*query.shape, 98, 2)
    return np.concatenate((at(x)-x0, at(v)), axis=-1), valid


def parameter_scale(cases, norm):
    parameters = []
    for case in cases:
        d = case['data']
        parameters.append([local_context(case['raw'][:1], d['initial_geometry'], d['edge_index'],
                           case['record'], case['velocity0'], b)[-1] for b in (0, 1)])
    p = np.asarray(parameters)
    pooled = p.reshape(-1, p.shape[-1]).std(axis=0)
    within = np.sqrt(np.mean(p.var(axis=0), axis=0))
    np.testing.assert_allclose(pooled, norm['parameter_std'], rtol=1e-10, atol=1e-12)
    updated = copy.deepcopy(norm)
    updated['parameter_std'] = np.maximum(within, 1e-6).tolist()
    updated['parameter_metric'] = 'one global scale: pooled within-role TRAIN variance; global mean unchanged'
    audit = dict(columns=['speed', 'self_axis_ratio', 'other_axis_ratio', 'cos_relative_angle',
                          'sin_relative_angle', 'relative_vx_local', 'relative_vy_local'],
                 pooled_std=pooled.tolist(), within_role_std=within.tolist(),
                 pooled_over_within=(pooled/np.maximum(within, 1e-6)).tolist(),
                 common_transform_for_all_cases_and_roles=True, fit_on='49 TRAIN cases only')
    return updated, audit


def motion_summary(case, body):
    raw, d = case['extra_raw'], case['data']
    r = rotation(case['record'][f'angle_{body+1}_deg'])
    positions = (raw[..., :2]+d['initial_geometry']) @ r
    velocities = raw[..., 2:] @ r
    initial = d['initial_geometry'] @ r
    blocks, centers, speeds = [], [], []
    for b in (body, 1-body):
        ids = slice(b*49, (b+1)*49)
        weight = d['nodal_mass'][ids]
        weight = weight / weight.sum()
        x, v = positions[:, :, ids], velocities[:, :, ids]
        c, vc = np.einsum('j,tlji->tli', weight, x), np.einsum('j,tlji->tli', weight, v)
        initial_c = np.einsum('j,ji->i', weight, initial[ids])
        centered, internal_v = x-c[:, :, None], v-vc[:, :, None]
        covariance = np.einsum('j,tlji,tljk->tlik', weight, centered, centered)
        inertia = np.einsum('j,tlj->tl', weight, np.sum(centered**2, axis=-1))
        spin = np.einsum('j,tlj->tl', weight,
               centered[..., 0]*internal_v[..., 1]-centered[..., 1]*internal_v[..., 0]) / inertia
        blocks.append(np.concatenate(((c-initial_c)/.1, vc/100.,
              np.stack((covariance[..., 0, 0], covariance[..., 0, 1], covariance[..., 1, 1]), -1)/.01,
              spin[..., None]/1e4), axis=-1))
        centers.append(c)
        speeds.append(vc)
    separation = centers[1]-centers[0]
    distance = np.linalg.norm(separation, axis=-1)
    normal = separation / np.maximum(distance[..., None], 1e-12)
    # Smooth support gap is a descriptor of observed coarse geometry, not the native contact gap.
    supports = []
    for b, c, sign in ((body, centers[0], 1), (1-body, centers[1], -1)):
        direction = sign*normal
        projection = np.einsum('tlji,tli->tlj', positions[:, :, b*49:(b+1)*49]-c[:, :, None], direction)
        supports.append(logsumexp(2000.*projection, axis=-1)/2000.)
    gap = (distance-supports[0]-supports[1])/.01
    closing = np.sum((speeds[1]-speeds[0])*normal, axis=-1)/100.
    return np.concatenate((*blocks, gap[..., None], closing[..., None]), axis=-1)


def summary_normalization(cases):
    values = np.concatenate([motion_summary(c, b)[c['extra_valid']] for c in cases for b in (0, 1)])
    return dict(mean=values.mean(axis=0).tolist(), std=np.maximum(values.std(axis=0), 1e-6).tolist(),
                fit_on='valid causal samples of TRAIN cases and both roles only',
                lags_s=EXTRA_LAGS.tolist(), channels=18, explicit_native_contact_force=False)


def pack(case, norm, variant, summary_norm=None):
    d = case['data']
    x, p = feature_rows(case['raw'], case['valid'], d['label_starts'], d['initial_geometry'],
                       d['edge_index'], case['record'], case['velocity0'], norm)
    if variant == 'history192':
        valid = case['extra_valid']
        added = []
        for body in (0, 1):
            z = (motion_summary(case, body)-summary_norm['mean'])/summary_norm['std']
            z *= valid[:, :, None]
            flat = np.concatenate((z.reshape(len(z), -1), valid.astype(float)), axis=1)
            added.append(flat/np.sqrt(flat.shape[1]))
        x = np.concatenate((x, np.concatenate(added)), axis=1)
    return x, p


class RoleSplitGP:
    def __init__(self, models):
        self.models = models

    def predict(self, x, parameters, row_context):
        # Query contexts are self body 0/1; training context IDs remain those of the 49 cases.
        role = np.asarray(row_context) % 2
        result = np.empty((len(x), 98))
        for b, model in enumerate(self.models):
            use = np.flatnonzero(role == b)
            if len(use):
                result[use] = model.predict(x[use], parameters, np.asarray(row_context)[use])
        return result


def fit_variant(x, y, p, rc, variant, theta, noise, progress):
    if variant != 'separate_roles':
        model, pred = fit_gp(x, y, p, rc, theta, noise, progress)
        return model, pred, [model.solver_audit]
    models, audits = [], []
    pred = np.empty_like(y)
    for body in (0, 1):
        use = np.flatnonzero(rc % 2 == body)
        progress('role_begin', role=body)
        model, pred[use] = fit_gp(x[use], y[use], p, rc[use], theta, noise, progress)
        models.append(model)
        audits.append(model.solver_audit)
    return RoleSplitGP(models), pred, audits


def predict_case(model, case, norm, variant, summary_norm=None):
    x, p = pack(case, norm, variant, summary_norm)
    rc = np.repeat(np.arange(2), len(case['data']['label_starts']))
    return restore_force(model.predict(x, p, rc), case['record'], norm)
