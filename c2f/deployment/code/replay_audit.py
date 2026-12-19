import numpy as np

def interval_average(starts, values, tau, lo, hi):
    starts = np.asarray(starts, dtype=float)
    values = np.asarray(values, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    if (starts.ndim != 1 or len(starts) == 0 or values.shape != (len(starts), 2)
            or lo.ndim != 1 or hi.shape != lo.shape or tau <= 0):
        raise ValueError('Invalid force interval shapes')
    if not all(np.isfinite(a).all() for a in (starts, values, lo, hi)):
        raise ValueError('Nonfinite force audit')
    if np.any(np.diff(starts) <= 0) or np.any(hi <= lo):
        raise ValueError('Nonpositive audit interval')
    bounds = np.r_[starts, starts[-1] + tau]
    if np.any(lo < bounds[0]) or np.any(hi > bounds[-1]):
        raise ValueError('Audit interval exceeds table coverage')
    first = np.clip(np.searchsorted(bounds, lo, side='right') - 1, 0, len(starts) - 1)
    last = np.clip(np.searchsorted(bounds, hi, side='left') - 1, 0, len(starts) - 1)
    impulse = np.zeros((len(lo), 2))
    # Integrate local overlaps, avoiding subtraction of accumulated large impulses.
    for offset in range(int(np.max(last - first, initial=0)) + 1):
        rows = np.flatnonzero(first + offset <= last)
        index = first[rows] + offset
        width = np.maximum(0., np.minimum(hi[rows], bounds[index + 1])
                           - np.maximum(lo[rows], bounds[index]))
        impulse[rows] += width[:, None] * values[index]
    return impulse / (hi - lo)[:, None]


def audit(starts, label, internal_ids, rows, tau):
    rows = np.asarray(rows, dtype=float)
    if rows.ndim != 2 or not len(rows) or rows.shape[1] != 9 or not np.isfinite(rows).all():
        raise ValueError('Invalid application audit records')
    node = int(rows[0, 2])
    if np.any(rows[:, 2] != node):
        raise ValueError('Audited node changed within run')
    index = list(internal_ids).index(node)
    expected = interval_average(starts, label[:, index], tau, rows[:, 3], rows[:, 4])
    difference = expected - rows[:, 5:7]
    relative = float(np.linalg.norm(difference) / max(np.linalg.norm(expected), 1e-30))
    impulse = expected * (rows[:, 4] - rows[:, 3])[:, None]
    impulse_relative = float(np.linalg.norm(impulse - rows[:, 7:9])
                             / max(np.linalg.norm(impulse), 1e-30))
    if relative > 1e-10 or impulse_relative > 1e-10:
        raise ValueError(f'Applied impulse differs from force table: {relative}, {impulse_relative}')
    return dict(relative_l2=relative, rows=len(rows), internal_node=node,
                impulse_relative_l2=impulse_relative,
                maximum_force_difference_n=float(np.max(np.abs(difference))),
                minimum_audit_interval_s=float(np.min(rows[:, 4] - rows[:, 3])),
                method='direct piecewise-constant interval overlaps',
                unchanged_relative_tolerance=1e-10, target_state_overwrite=False)
