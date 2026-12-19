"""Shared conditional GP on a rectangular speed and prescribed-phase grid."""

from dataclasses import dataclass
from functools import partial

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def _distance(left, right, length):
    return np.abs(left[:, None] - right[None, :]) / length


def _wendland(left, right, length):
    distance = _distance(left, right, length)
    gap = np.maximum(1. - distance, 0.)
    return gap**4 * (1. + 4.*distance)


def _matern(left, right, length):
    distance = np.sqrt(3.)*_distance(left, right, length)
    return (1. + distance)*np.exp(-distance)


class _Kriging:
    def __init__(self, points, kernel, nugget):
        self.points, self.kernel = points, kernel
        self.origin = .5*(points[0] + points[-1])
        self.half_range = .5*(points[-1] - points[0])
        covariance = kernel(points, points)
        covariance.flat[::len(points)+1] += nugget
        self.factor = cho_factor(covariance, lower=True, check_finite=False)
        self.trend = self.design(points)
        self.precision_trend = self.solve(self.trend)
        self.trend_factor = cho_factor(self.trend.T@self.precision_trend, lower=True, check_finite=False)

    def design(self, points):
        return np.column_stack((np.ones(len(points)), (points-self.origin)/self.half_range))

    def solve(self, rhs):
        return cho_solve(self.factor, rhs, check_finite=False)

    def solve_trend(self, rhs):
        return cho_solve(self.trend_factor, rhs, check_finite=False)

    def coefficients(self, values):
        # Generalized least squares for the affine mean; the GP fits its residual.
        trend_coefficients = self.solve_trend(self.precision_trend.T@values)
        return self.solve(values-self.trend@trend_coefficients), trend_coefficients

    def weights(self, points):
        cross = self.kernel(self.points, points)
        ordinary = self.solve(cross)
        remaining = self.design(points).T-self.trend.T@ordinary
        return ordinary + self.precision_trend@self.solve_trend(remaining)

    def posterior(self, points, diagonal_only=False):
        cross = self.kernel(self.points, points)
        inverse_cross = self.solve(cross)
        remaining = self.design(points).T-self.trend.T@inverse_cross
        inverse_remaining = self.solve_trend(remaining)
        if diagonal_only:
            # Both correlation kernels have an identically unit prior diagonal.
            return 1. - np.sum(cross*inverse_cross, axis=0) + np.sum(remaining*inverse_remaining, axis=0)
        covariance = self.kernel(points, points) - cross.T@inverse_cross + remaining.T@inverse_remaining
        return .5*(covariance+covariance.T)


def _nonnegative(variance):
    if np.min(variance) < -1e-9:
        raise ValueError('The universal kriging posterior has a negative variance')
    return np.maximum(variance, 0.)


def _select_support(pool, candidates, weights, budget, kernel, nugget):
    # The affine mean uses an improper flat prior. Two separated seed samples
    # identify it before we compare integrated posterior variances.
    seeds = candidates[[0, -1]]
    seed_gp = _Kriging(pool[seeds], kernel, nugget)
    initial = float(weights@_nonnegative(seed_gp.posterior(pool, diagonal_only=True)))
    if budget == len(candidates):
        selected = candidates
    elif budget == 2:
        selected = seeds
    else:
        covariance = seed_gp.posterior(pool)
        active = candidates[1:-1].copy()
        support = seeds.tolist()
        for _ in range(budget-2):
            cross = covariance[:, active]
            variance = _nonnegative(covariance[active, active])+nugget
            reduction = (weights@np.square(cross))/variance
            best = int(np.argmax(reduction))
            support.append(int(active[best]))
            standardized = cross[:, best]/np.sqrt(variance[best])
            covariance -= np.outer(standardized, standardized)
            active = np.delete(active, best)
        selected = np.sort(support)
    model = _Kriging(pool[selected], kernel, nugget)
    posterior = float(weights@_nonnegative(model.posterior(pool, diagonal_only=True)))
    uniform = candidates[np.rint(np.linspace(0, len(candidates)-1, budget)).astype(int)]
    if np.array_equal(selected, uniform):
        uniform_posterior = posterior
    else:
        uniform_model = _Kriging(pool[uniform], kernel, nugget)
        uniform_posterior = float(weights@_nonnegative(uniform_model.posterior(pool, diagonal_only=True)))
    return selected, model, initial, posterior, uniform, uniform_posterior


def _smoothstep(x):
    x = np.clip(x, 0., 1.)
    return x**3*(10. + x*(-15. + 6.*x))


def _blend(phase, start, stop, count, overlap):
    weight = np.ones(len(phase))
    if start:
        weight *= _smoothstep((phase-(start-overlap))/(2*overlap))
    if stop < count:
        weight *= _smoothstep(((stop+overlap)-phase)/(2*overlap))
    return weight


@dataclass
class _Block:
    start: int
    stop: int
    left: int
    right: int
    support: np.ndarray
    model: _Kriging


@dataclass
class ConditionalPhaseGP:
    """A separable speed/phase posterior with shared support for every output."""

    phase: np.ndarray
    phase_step: float
    values: np.ndarray
    speed_model: _Kriging
    blocks: list
    overlap: int
    diagnostics: dict

    def predict(self, speed, phase_query):
        """Predict all output columns at one speed and arbitrary covered phase points."""
        phase_query = np.asarray(phase_query, dtype=float)
        if phase_query.ndim != 1 or not np.isfinite(phase_query).all() or not np.isfinite(speed):
            raise ValueError('Expected finite scalar speed and one-dimensional query phases')
        index = (phase_query-self.phase[0])/self.phase_step
        last = len(self.phase)-1
        if np.any(index < -1e-8) or np.any(index > last+1e-8):
            raise ValueError('Query phase lies outside the fitted phase grid')
        index = np.clip(index, 0., last)
        speed_weights = self.speed_model.weights(np.asarray([speed], dtype=float))[:, 0]
        prediction = np.zeros((len(index), self.values.shape[2]), dtype=float)
        total_weight = np.zeros(len(index))
        for block in self.blocks:
            take = np.flatnonzero((index >= block.left) & (index <= block.right))
            if not len(take):
                continue
            query = index[take]
            weight = _blend(query, block.start, block.stop, len(self.phase), self.overlap)
            combined = np.zeros((len(block.support), self.values.shape[2]), dtype=float)
            for row, coefficient in enumerate(speed_weights):
                combined += coefficient*self.values[row, block.support]
            alpha, mean = block.model.coefficients(combined)
            fitted = block.model.design(query)@mean + block.model.kernel(query, block.model.points)@alpha
            prediction[take] += weight[:, None]*fitted
            total_weight[take] += weight
        if np.any(total_weight <= 0.):
            raise ValueError('The phase block blend leaves an uncovered query')
        return prediction/total_weight[:, None]


def fit_phase_gp(phase, train_speeds, values, *, phase_length_samples=6., speed_length_m_s=.05,
                 block_size=256, overlap=24, max_support=None, phase_weights=None,
                 dense_windows=(), candidate_stride=1, nugget=1e-10):
    """Fit a common-grid conditional GP with affine trends in phase and speed.

    Values have shape ``[speed, phase, output]``. Each phase support is observed
    at every training speed, giving a separable posterior and identical weights
    for all output columns. The independent stabilizers enter the speed and
    phase correlation matrices before taking their Kronecker product.
    ``max_support`` caps support phases per overlapping block. The selector
    maximizes weighted integrated phase variance reduction on the block's phase
    grid, with phase weights independent of the values. A block whose core
    touches a ``dense_windows`` interval uses its full grid. Windows are in the
    same phase units as ``phase``. Variance diagnostics describe the weighted
    local phase posteriors, rather than the covariance of the blended output.
    """
    phase = np.asarray(phase, dtype=float)
    train_speeds = np.asarray(train_speeds, dtype=float)
    values = np.asarray(values)
    if (phase.ndim != 1 or len(phase) < 2 or not np.isfinite(phase).all()
            or train_speeds.ndim != 1 or len(train_speeds) < 2 or not np.isfinite(train_speeds).all()
            or np.any(np.diff(train_speeds) <= 0.)
            or values.ndim != 3 or values.shape[:2] != (len(train_speeds), len(phase))
            or not values.shape[2] or not np.isfinite(values).all()):
        raise ValueError('Expected sorted speed and phase vectors with finite [speed, phase, output] values')
    phase_step = (phase[-1]-phase[0])/(len(phase)-1)
    if phase_step <= 0. or not np.allclose(np.diff(phase), phase_step, rtol=1e-8, atol=0.):
        raise ValueError('Phase must be a uniformly spaced, increasing common grid')
    if (not 1 <= overlap < block_size/2 or candidate_stride < 1
            or (max_support is not None and max_support < 2)
            or not all(np.isfinite(x) and x > 0. for x in (phase_length_samples, speed_length_m_s, nugget))):
        raise ValueError('Invalid GP length, overlap, support budget, or nugget')
    windows = tuple((float(lo), float(hi)) for lo, hi in dense_windows)
    if any(not np.isfinite(lo) or not np.isfinite(hi) or hi < lo for lo, hi in windows):
        raise ValueError('Dense windows must have finite, ordered phase endpoints')
    weights = np.ones(len(phase)) if phase_weights is None else np.asarray(phase_weights, dtype=float)
    if (weights.shape != phase.shape or not np.isfinite(weights).all() or np.any(weights < 0.)
            or not np.any(weights > 0.)):
        raise ValueError('Phase weights must be finite, nonnegative, and nonzero somewhere')

    speed_kernel = partial(_matern, length=speed_length_m_s)
    phase_kernel = partial(_wendland, length=phase_length_samples)
    speed_model = _Kriging(train_speeds, speed_kernel, nugget)
    blocks, block_report = [], []
    totals = np.zeros(4)
    all_indices = np.arange(len(phase))
    for start in range(0, len(phase), block_size):
        stop = min(start+block_size, len(phase))
        left, right = max(start-overlap, 0), min(stop+overlap, len(phase))
        pool = all_indices[left:right]
        dense = any(phase[start] <= hi and phase[stop-1] >= lo for lo, hi in windows)
        stride = 1 if dense else candidate_stride
        candidates = np.unique(np.r_[np.arange(0, len(pool), stride), len(pool)-1])
        budget = len(candidates) if dense or max_support is None else min(max_support, len(candidates))
        pool_weights = weights[pool]*_blend(pool, start, stop, len(phase), overlap)
        selected, model, initial, posterior, uniform, uniform_posterior = _select_support(
            pool, candidates, pool_weights, budget, phase_kernel, nugget)
        support = pool[selected]
        totals += (initial, posterior, uniform_posterior, pool_weights.sum())
        blocks.append(_Block(start, stop, left, right, support, model))
        block_report.append(dict(core_indices=[start, stop], pool_indices=[left, right], dense_window=dense,
                                 candidate_count=len(candidates), support_count=len(support),
                                 support_indices=support.tolist(), uniform_support_indices=pool[uniform].tolist(),
                                 min_stride_samples=int(np.min(np.diff(support))),
                                 max_stride_samples=int(np.max(np.diff(support))),
                                 seeded_variance=initial, selected_variance=posterior,
                                 uniform_variance=uniform_posterior))

    initial, selected, uniform = (totals[:3]/totals[3]).tolist()
    diagnostics = dict(train_speeds_m_s=train_speeds.tolist(), phase_step=phase_step,
                       phase_length_samples=phase_length_samples, speed_length_m_s=speed_length_m_s,
                       phase_kernel='Wendland C2', speed_kernel='Matern 3/2', nugget=nugget,
                       affine_speed_trend=True, affine_phase_trend=True, overlap_samples=overlap,
                       support_count_with_overlaps=sum(len(block.support) for block in blocks),
                       unique_phase_support_count=len(np.unique(np.concatenate([block.support for block in blocks]))),
                       total_training_observations_with_overlaps=len(train_speeds)*sum(len(block.support) for block in blocks),
                       seeded_integrated_variance=initial, selected_integrated_variance=selected,
                       uniform_integrated_variance=uniform,
                       selected_variance_reduction_fraction=1.-selected/initial if initial else None,
                       uniform_variance_reduction_fraction=1.-uniform/initial if initial else None,
                       blocks=block_report)
    return ConditionalPhaseGP(phase, phase_step, values, speed_model, blocks, overlap, diagnostics)
