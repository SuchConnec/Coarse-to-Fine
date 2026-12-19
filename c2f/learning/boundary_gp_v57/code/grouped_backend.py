"""Weighted feature-distance Matérn GP; deployment uses identical scaling."""
import numpy as np
from body_gp import BodyGP, fit_gp

BLOCKS = [('time', 0, 1), ('history_and_validity', 1, 789),
          ('mesh_and_geometry', 789, 1727), ('local_contact', 1727, 3491)]


def feature_scale(weights):
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (4,) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError('Four positive feature-distance weights required')
    return np.concatenate([np.full(end - start, w) for w, (_, start, end) in zip(weights, BLOCKS)])


class WeightedBodyGP(BodyGP):
    def predict(self, x, parameters, row_context):
        return super().predict(np.asarray(x) * self.feature_scale, parameters, row_context)


def fit_weighted(x, y, parameters, row_context, theta, noise, progress, weights):
    scale = feature_scale(weights)
    gp, prediction = fit_gp(np.asarray(x, dtype=np.float64) * scale, y,
                           parameters, row_context, theta, noise, progress)
    result = WeightedBodyGP(gp.centered_x, gp.center, gp.norm2, gp.parameters,
                           gp.row_context, gp.coefficient, gp.theta)
    result.feature_scale = scale
    result.group_weights = np.asarray(weights)
    result.solver_audit = gp.solver_audit | dict(feature_groups=BLOCKS, group_weights=list(weights))
    return result, prediction
