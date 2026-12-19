"""Stable interval-local force audit; the FEM and prescribed table are unchanged."""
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


def replay(name, end, mapinfo, starts, label):
    from common import LABEL, PHYS, CAP, r74, read, write
    folder = LABEL / name / 'replay'
    names = ['CONTACT_0000.rad', 'pair0.dat', 'pair1.dat', 'otto_gpts_pairs.txt',
             'otto_gpts.on', 'mass_project.dat', 'mass_project.on']
    r74.stage_inputs(folder, PHYS / name / 'n6', names)
    (folder / 'CONTACT_0001.rad').write_text(r74.deck(end - CAP), encoding='ascii')
    r74.force_table(folder / 'correction_force.txt', starts, label, mapinfo['internal_ids'])
    markers = ['force_correct_mode.on', 'correction_interval_mode.on', 'force_read_audit.on']
    for marker in markers:
        (folder / marker).touch()
    if (folder / 'force_probe_mode.on').exists() or (folder / 'target_kinematics.txt').exists():
        raise ValueError('Target state overwrite in replay')
    names += ['CONTACT_0001.rad', 'correction_force.txt'] + markers
    reused = (folder / 'run_complete.json').exists()
    timing = r74.execute(folder, r74.ENGINE, names)
    if reused and (folder / 'metrics.json').exists() and (folder / 'trajectory.npz').exists():
        metrics = read(folder / 'metrics.json')
    else:
        metrics = r74.V73.collect(folder, 3, 'CONTACT')
    rows = np.loadtxt(folder / 'correction_impulse_audit.txt', ndmin=2)
    result = audit(starts, label, mapinfo['internal_ids'], rows, r74.TAU)
    result['completed_solver_reused'] = reused
    write(folder / 'force_application_audit.json', result)
    return metrics, timing


def regression_tests():
    from common import ROOT, write
    h = 6e-6
    starts = np.arange(4) * h
    force = np.array([[1., -2.], [3., 4.], [-5., 6.], [7., -8.]])
    lo = np.array([0., h / 2, h, h - 4e-17, 0., 4 * h - 1e-7])
    hi = np.array([h / 2, 1.5 * h, h + 8e-17, h + 4e-17, 4 * h, 4 * h])
    got = interval_average(starts, force, h, lo, hi)
    np.testing.assert_allclose(got[[0, 1, 2, 4, 5]],
                               [force[0], (force[0] + force[1]) / 2, force[1],
                                force.mean(axis=0), force[-1]], rtol=1e-13, atol=1e-13)
    width = hi[3] - lo[3]
    want = ((h - lo[3]) * force[0] + (hi[3] - h) * force[1]) / width
    np.testing.assert_array_equal(got[3], want)
    impulse = got * (hi - lo)[:, None]
    rows = np.column_stack((np.arange(len(lo)), lo, np.ones(len(lo)), lo, hi, got, impulse))
    assert audit(starts, force[:, None], [1], rows, h)['relative_l2'] == 0.
    tampered = rows.copy(); tampered[0, 5] += .01
    try:
        audit(starts, force[:, None], [1], tampered, h)
    except ValueError:
        pass
    else:
        raise AssertionError('Genuine force mismatch was not rejected')
    for left, right in (([-1e-7], [0.]), ([4 * h], [4 * h + 1e-7]), ([h], [h])):
        try:
            interval_average(starts, force, h, left, right)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid interval was not rejected')
    write(ROOT / 'tests/interval_audit_regression.json', dict(passed=True,
          tiny_intervals=True, boundary_crossings=True, multiple_intervals=True,
          genuine_mismatch_rejected=True, invalid_coverage_rejected=True,
          original_tolerance_unchanged=True))
