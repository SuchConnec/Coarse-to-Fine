"""Stream a separable conditional phase GP without retaining dense donor labels."""

from dataclasses import dataclass
from functools import partial

import numpy as np

from conditional_phase_gp import _Kriging, _blend, _matern, _select_support, _wendland


@dataclass(frozen=True)
class _Block:
    start: int
    stop: int
    left: int
    right: int
    support: np.ndarray
    model: _Kriging


@dataclass
class StreamedConditionalPhaseGP:
    """Shared speed/phase posterior with donor observations gathered on demand."""

    phase: np.ndarray
    phase_step: float
    output_columns: int
    read_support: object
    speed_model: _Kriging
    blocks: list
    overlap: int
    diagnostics: dict

    def predict(self, speed, phase_query):
        return self.predict_many([(speed, phase_query)])[0]

    def predict_many(self, queries, *, out=None, columns=None, query_batch_size=4):
        """Reuse each loaded block across queries, writing into optional float64 buffers.

        ``queries`` contains ``(speed, phase_times)`` pairs. Optional ``columns``
        contains one output slice per query. Query buffers may be memory mapped.
        """
        queries = list(queries)
        if not queries or query_batch_size < 1:
            raise ValueError("Expected at least one query and a positive query batch size")
        if columns is None:
            columns = [slice(None)]*len(queries)
        if len(columns) != len(queries):
            raise ValueError("Expected one output-column slice per query")
        widths = [len(range(*cols.indices(self.output_columns))) for cols in columns]
        if any(width == 0 for width in widths):
            raise ValueError("Selected query requires at least one GP output column")

        speeds, index = [], []
        last = len(self.phase)-1
        for speed, phase in queries:
            values = np.asarray(phase, dtype=float)
            if values.ndim != 1 or not np.isfinite(values).all() or not np.isfinite(speed):
                raise ValueError("Expected finite scalar speed and one-dimensional query phases")
            coordinate = (values-self.phase[0])/self.phase_step
            if np.any(coordinate < -1e-8) or np.any(coordinate > last+1e-8):
                raise ValueError("Query phase lies outside the fitted phase grid")
            index.append(np.clip(coordinate, 0., last))
            speeds.append(speed)
        fast_path = [bool(np.all(np.diff(values) >= 0.)) for values in index]
        shapes = [(len(values), width) for values, width in zip(index, widths)]
        result = [np.empty(shape) for shape in shapes] if out is None else list(out)
        if len(result) != len(queries) or any(
                array.shape != shape or array.dtype != np.float64 or not array.flags.writeable
                for array, shape in zip(result, shapes)):
            raise ValueError("Expected one writable float64 output array of the requested shape per query")
        for array in result:
            array.fill(0.)
        total = [np.zeros(len(values)) for values in index]
        unique_speeds, speed_slots = np.unique(speeds, return_inverse=True)
        speed_weights = self.speed_model.weights(unique_speeds).T

        for block in self.blocks:
            active = []
            for item, (values, sorted_query) in enumerate(zip(index, fast_path)):
                if sorted_query:
                    left = np.searchsorted(values, block.left, side="left")
                    right = np.searchsorted(values, block.right, side="right")
                    if left < right:
                        active.append((item, slice(left, right)))
                else:
                    take = np.flatnonzero((values >= block.left) & (values <= block.right))
                    if take.size:
                        active.append((item, take))
            if not active:
                continue
            observations = np.asarray(self.read_support(block.support), dtype=np.float64)
            shape = (len(self.speed_model.points), len(block.support), self.output_columns)
            if observations.shape != shape or not np.isfinite(observations).all():
                raise ValueError(f"Expected finite support observations with shape {shape}")
            flat = observations.reshape(shape[0], -1)
            # Reuse weights for coincident phase clocks, as during the preload.
            phase_weights = {}
            for begin in range(0, len(active), query_batch_size):
                batch = active[begin:begin+query_batch_size]
                slots, inverse = np.unique([speed_slots[item] for item, _ in batch], return_inverse=True)
                speed_mixed = (speed_weights[slots] @ flat).reshape(len(slots), *shape[1:])
                for (item, take), row in zip(batch, inverse):
                    query = index[item][take]
                    local = query-block.left
                    key = local.tobytes()
                    if key not in phase_weights:
                        if len(phase_weights) >= query_batch_size:
                            phase_weights.clear()
                        phase_weights[key] = block.model.weights(local)
                    weight = _blend(query, block.start, block.stop, len(self.phase), self.overlap)
                    predicted = phase_weights[key].T @ speed_mixed[row, :, columns[item]]
                    result[item][take] += weight[:, None]*predicted
                    total[item][take] += weight
        for array, weights in zip(result, total):
            if np.any(weights <= 0.):
                raise ValueError("The phase block blend leaves an uncovered query")
            array /= weights[:, None]
        return result


def fit_phase_gp_streamed(phase, train_speeds, output_columns, read_support, *, phase_length_samples=6.,
                          speed_length_m_s=.05, block_size=256, overlap=24, max_support=None, phase_weights=None,
                          dense_windows=(), candidate_stride=1, nugget=1e-10):
    """Plan the same affine-trend covariance acquisitions used by the dense GP.

    ``read_support(indices)`` receives global phase indices and returns
    ``[train_speed, support_phase, output_column]`` values in declared order.
    Support acquisition depends on the training phase grid and covariance only.
    """
    phase, train_speeds = np.asarray(phase, dtype=float), np.asarray(train_speeds, dtype=float)
    if (phase.ndim != 1 or len(phase) < 2 or not np.isfinite(phase).all()
            or train_speeds.ndim != 1 or len(train_speeds) < 2 or not np.isfinite(train_speeds).all()
            or np.any(np.diff(train_speeds) <= 0.) or output_columns < 1 or not callable(read_support)):
        raise ValueError("Expected sorted speed/phase vectors, positive output size and a support reader")
    phase_step = (phase[-1]-phase[0])/(len(phase)-1)
    if phase_step <= 0. or not np.allclose(np.diff(phase), phase_step, rtol=1e-8, atol=0.):
        raise ValueError("Phase must be a uniformly spaced, increasing common grid")
    if (not 1 <= overlap < block_size/2 or candidate_stride < 1
            or (max_support is not None and max_support < 2)
            or not all(np.isfinite(value) and value > 0. for value in (phase_length_samples, speed_length_m_s, nugget))):
        raise ValueError("Invalid GP length, overlap, support budget, or nugget")
    windows = tuple((float(lo), float(hi)) for lo, hi in dense_windows)
    if any(not np.isfinite(lo) or not np.isfinite(hi) or hi < lo for lo, hi in windows):
        raise ValueError("Dense windows must have finite, ordered phase endpoints")
    weights = np.ones(len(phase)) if phase_weights is None else np.asarray(phase_weights, dtype=float)
    if (weights.shape != phase.shape or not np.isfinite(weights).all() or np.any(weights < 0.)
            or not np.any(weights > 0.)):
        raise ValueError("Phase weights must be finite, nonnegative, and nonzero somewhere")

    speed_kernel = partial(_matern, length=speed_length_m_s)
    phase_kernel = partial(_wendland, length=phase_length_samples)
    speed_model = _Kriging(train_speeds, speed_kernel, nugget)
    totals = np.zeros(4)
    blocks, block_report, templates = [], [], {}
    for start in range(0, len(phase), block_size):
        stop = min(start+block_size, len(phase))
        left, stop_pool = max(start-overlap, 0), min(stop+overlap, len(phase))
        pool = np.arange(left, stop_pool)
        dense = any(phase[start] <= hi and phase[stop-1] >= lo for lo, hi in windows)
        stride = 1 if dense else candidate_stride
        candidates = np.unique(np.r_[np.arange(0, len(pool), stride), len(pool)-1])
        budget = len(candidates) if dense or max_support is None else min(max_support, len(candidates))
        pool_weights = weights[pool]*_blend(pool, start, stop, len(phase), overlap)
        key = (len(pool), stride, budget, pool_weights.tobytes())
        if key not in templates:
            # The kernels and centered affine design are invariant under an integer phase shift.
            templates[key] = _select_support(pool-left, candidates, pool_weights, budget, phase_kernel, nugget)
        selected, model, initial, posterior, uniform, uniform_posterior = templates[key]
        support = pool[selected]
        totals += (initial, posterior, uniform_posterior, pool_weights.sum())
        blocks.append(_Block(start, stop, left, stop_pool, support, model))
        block_report.append(dict(core_indices=[start, stop], pool_indices=[left, stop_pool], dense_window=dense,
                                 candidate_count=len(candidates), support_count=len(support),
                                 support_indices=support.tolist(), uniform_support_indices=pool[uniform].tolist(),
                                 min_stride_samples=int(np.min(np.diff(support))),
                                 max_stride_samples=int(np.max(np.diff(support))), seeded_variance=initial,
                                 selected_variance=posterior, uniform_variance=uniform_posterior))

    initial, selected, uniform = (totals[:3]/totals[3]).tolist()
    diagnostics = dict(train_speeds_m_s=train_speeds.tolist(), phase_step=phase_step,
                       phase_length_samples=phase_length_samples, speed_length_m_s=speed_length_m_s,
                       phase_kernel="Wendland C2", speed_kernel="Matern 3/2", nugget=nugget,
                       affine_speed_trend=True, affine_phase_trend=True, overlap_samples=overlap,
                       support_count_with_overlaps=sum(len(block.support) for block in blocks),
                       unique_phase_support_count=len(np.unique(np.concatenate([block.support for block in blocks]))),
                       total_training_observations_with_overlaps=len(train_speeds)*sum(len(b.support) for b in blocks),
                       seeded_integrated_variance=initial, selected_integrated_variance=selected,
                       uniform_integrated_variance=uniform,
                       selected_variance_reduction_fraction=1.-selected/initial if initial else None,
                       uniform_variance_reduction_fraction=1.-uniform/initial if initial else None, blocks=block_report,
                       observation_access="One support block at a time", acquisition_templates=len(templates))
    return StreamedConditionalPhaseGP(phase, phase_step, output_columns, read_support, speed_model, blocks,
                                      overlap, diagnostics)
