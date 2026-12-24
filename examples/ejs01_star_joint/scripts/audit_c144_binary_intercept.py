"""Audit the C144 XY binary intercept against native stock CLOAD and F3."""

import argparse
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np

import validate_c144_campaign_gp as validate


run, probe, feedback, compare = (validate.run, validate.probe, validate.feedback, validate.compare)
DATA = Path('F:/Coarse-to-Fine/EJS01-drive-scale-active-20261127-r01')
ARCHIVE = DATA / 'validation_20261129_r01/holdouts/scale_09125'
PAIRED = DATA / 'paired_validation_20261130_r02'
STOCK = PAIRED / 'rollouts/scale_09125/direct/rollout'
AUDIT = 'c144_intercept_applied.f64'
PARITY_RMS_FRACTION = .01


def dense_history(path, end_cycles):
    time, globals_, groups = run.native.history(path / f'{run.CASE}T01', preload=True)
    cycle = np.rint(time / run.DT).astype(np.int64)
    if (not np.array_equal(cycle, np.arange(len(cycle))) or cycle[-1] not in (end_cycles-1, end_cycles)
            or np.max(np.abs(time - cycle * run.DT)) > .02 * run.DT
            or not np.allclose(globals_[:, 6], run.DT, rtol=1e-4, atol=0.)):
        raise ValueError(f'Expected a dense 1-us native history through cycle {end_cycles}: {path}')
    return time, globals_, groups


def applied_log(path, expected_rows, width):
    columns = width + 3
    size = path.stat().st_size
    if size % (8 * columns) or size // (8 * columns) not in (expected_rows, expected_rows+1):
        raise ValueError('The callback impulse ledger must contain one row per native cycle')
    data = np.memmap(path, mode='r', dtype='<f8', shape=(size // (8 * columns), columns))
    cycles = np.arange(len(data))
    if not np.array_equal(data[:, 0], cycles) or np.max(np.abs(data[:, 1]-cycles*run.DT)) > .02 * run.DT:
        raise ValueError('The callback impulse ledger is not on the native cycle clock')
    return data[:expected_rows]


def audit_loads(native, model, coarse, clock_end, knots, table, gains, *, reaction_includes_intercept=False):
    time, globals_, groups = dense_history(native, clock_end)
    rubber, _, _ = probe.dofs(model)
    width = 2 * len(rubber)
    log = applied_log(native / AUDIT, len(time), width)
    reaction = groups[probe.REACTION_GROUP]
    if reaction['entity_ids'] != (rubber+1).tolist() or reaction['codes'] != [probe.RX, probe.RY]:
        raise ValueError('Unexpected native XY reaction output order')
    ang = run.native.channels(groups[run.ENCODER_GROUP], [628, 12], (model['master_nodes']+1).tolist())[:, 1]
    hub = run.native.channels(groups[run.BODY_GROUP], [6], [2])[:, 0, 0]
    states = run.native.node_history(groups[run.NODE_GROUP], np.arange(1, len(model['coords_m'])+1))
    if np.any(log[0, 2:]):
        raise ValueError('Initial callback impulse and work must be zero')

    angular_impulse = np.zeros(len(time))
    sum_b = np.zeros(width)
    sum_pd = np.zeros(width)
    prior_b = table[0, :-1]
    work = gross_work = 0.
    peaks = dict(hook_impulse_ns=0., hook_force_n=0., native_rx_ry_impulse_ns=0.,
                 combined_xy_impulse_ns=0., combined_beyond_f32_roundoff_ns=0.,
                 hook_work_j=0., state_fraction=0.)
    for start in range(1, len(time), 512):
        stop = min(start+512, len(time))
        take = slice(start, stop)
        impulses = log[take, 2:-1]
        xy = states[take, rubber].astype(float)
        q, v = xy[:, :, :2].reshape(-1, width), xy[:, :, 2:].reshape(-1, width)
        b = feedback.interpolate_steps(knots, table, np.arange(start, stop))
        pd = q * gains[:-1, 0] + v * gains[:-1, 1]
        expected_b = sum_b + np.cumsum(b[:, :-1], axis=0) * run.DT
        expected_pd = sum_pd + np.cumsum(pd, axis=0) * run.DT
        measured_reaction = reaction['data'][take].reshape(-1, width)
        # USERWI records the large opposing PD impulse in float32. Its
        # half-ULP remains when the float64 intercept is added back.
        quantization = .5 * np.abs(np.spacing(measured_reaction))
        hook_error = impulses - expected_b
        expected_reaction = expected_pd + expected_b if reaction_includes_intercept else expected_pd
        reaction_error = measured_reaction.astype(float) - expected_reaction
        xy_error = np.abs(reaction_error if reaction_includes_intercept else hook_error + reaction_error)
        diff = np.diff(np.vstack((log[start-1, 2:-1], impulses)), axis=0) / run.DT
        pair = b[:, :-1] + np.vstack((prior_b, b[:-1, :-1]))
        work_step = np.sum(.5 * pair * v, axis=1) * run.DT
        expected_work = work + np.cumsum(work_step)
        omega, theta = ang[take, 1], ang[take, 0]
        prior_angular = angular_impulse[start-1]
        angular_impulse[take] = prior_angular + np.cumsum(
            b[:, -1] + theta*gains[-1, 0] + omega*gains[-1, 1]) * run.DT

        values = dict(hook_impulse_ns=np.max(np.abs(hook_error)), hook_force_n=np.max(np.abs(diff-b[:, :-1])),
                      native_rx_ry_impulse_ns=np.max(np.abs(reaction_error)), combined_xy_impulse_ns=xy_error.max(),
                      combined_beyond_f32_roundoff_ns=np.max(np.maximum(0., xy_error-quantization)),
                      hook_work_j=np.max(np.abs(log[take, -1] - expected_work)),
                      state_fraction=max(np.abs(q).max()/.02, np.abs(theta).max(),
                                         np.abs(v).max()/20., np.abs(omega).max()/20.))
        if not np.isfinite(list(values.values())).all():
            raise ValueError('The applied force or work audit contains nonfinite values')
        peaks = {key: max(peaks[key], float(value)) for key, value in values.items()}
        sum_b, sum_pd = expected_b[-1], expected_pd[-1]
        prior_b, work = b[-1, :-1], expected_work[-1]
        gross_work += float(np.sum(np.abs(.5 * pair * v)) * run.DT)

    with patch.object(probe, 'ORIGINAL', coarse):
        inertia = probe.inertia()
    angular_error = float(np.max(np.abs(inertia*ang[1:, 1] - hub[:-1] - angular_impulse[:-1])))
    work_limit = max(1e-7, 2e-7 * gross_work)
    limits = dict(hook_impulse_ns=1e-8, hook_force_n=5e-7,
                  combined_beyond_f32_roundoff_ns=2e-7, hook_work_j=work_limit,
                  state_fraction=1., angular_next_step_nms=5e-5)
    metrics = dict(**peaks, angular_next_step_nms=angular_error)
    report = dict(cycles_observed=len(time), last_cycle=len(time)-1, source_audit=str(native/AUDIT),
                  native_reaction_contains_intercept=reaction_includes_intercept,
                  final_hook_work_j=float(log[-1, -1]), gross_hook_work_j=gross_work,
                  final_hook_impulse_xy_max_ns=float(np.max(np.abs(log[-1, 2:-1]))),
                  maxima=metrics, limits=limits, passed=all(metrics[key] < limit for key, limit in limits.items()))
    return report, angular_impulse, (time, globals_, groups)


def dense_parity(stock, history, end_cycles):
    time, globals_, groups = history
    stock_t, stock_globals, stock_groups = dense_history(stock, end_cycles)
    count = min(len(time), len(stock_t))
    if groups.keys() != stock_groups.keys():
        raise ValueError('Stock and binary runs differ in dense output history groups')
    names = [('external_work_j', globals_[:, 8], stock_globals[:, 8])]
    fields = {
        run.NODE_GROUP: (('nodal_displacement_m', slice(0, 2)), ('nodal_velocity_m_s', slice(2, 4))),
        run.ENCODER_GROUP: (('shaft_rotation_rad', slice(0, 1)), ('shaft_rate_rad_s', slice(1, 2))),
        run.BODY_GROUP: (('hub_angular_impulse_nm_s', slice(None)),),
        run.CONTACT_GROUP: (('contact_face_angular_impulse_nm_s', slice(None)),),
    }
    for gid, components in fields.items():
        a, b = groups[gid], stock_groups[gid]
        if (a['entity_ids'] != b['entity_ids'] or a['codes'] != b['codes'] or a['data'].shape[1:] != b['data'].shape[1:]):
            raise ValueError(f'Stock and binary runs differ in group {gid} layout')
        names.extend((key, a['data'][..., take], b['data'][..., take]) for key, take in components)
    maxima = {}
    for name, a, b in names:
        maxima[name] = max(float(np.max(np.abs(a[k:min(k+512, count)].astype(float)-b[k:min(k+512, count)])))
                           for k in range(0, count, 512))
    return dict(stock_path=str(stock), common_cycles=count, last_common_cycle=count-1,
                max_clock_difference_s=float(np.max(np.abs(time[:count]-stock_t[:count]))),
                max_absolute_difference=maxima, final_binary_external_work_j=float(globals_[count-1, 8]),
                final_stock_external_work_j=float(stock_globals[count-1, 8]))


def check_sparse_clock(native, history, end_cycles):
    """Verify that sparse deployment changed only which native cycles are saved."""
    time, globals_, groups = history
    st, sg, sparse_groups = run.native.history(native / f'{run.CASE}T01', preload=True)
    sl = (native / f'{run.CASE}_0001.out').read_text(encoding='utf-8', errors='replace')
    cycles = re.findall(r'TOTAL NUMBER OF CYCLES\s*:\s*(\d+)', sl)
    if 'NORMAL TERMINATION' not in sl or not cycles or abs(int(cycles[-1])-end_cycles) > 1:
        raise ValueError('The sparse benchmark did not complete the audited native horizon')
    indices = np.rint(st / run.DT).astype(np.int64)
    stride = round(run.HISTORY_DT / run.DT)
    if (indices[0] != 0 or indices[-1] >= len(time) or st[-1] < run.SCORE_END
            or not np.all(np.abs(np.diff(indices)-stride) <= 1) or groups.keys() != sparse_groups.keys()
            or not np.allclose(st, indices*run.DT, rtol=0., atol=.02*run.DT)):
        raise ValueError('Sparse output is not on the expected 50-us reporting clock')
    items = {'global': (globals_, sg)}
    for gid, sparse in sparse_groups.items():
        dense = groups[gid]
        if dense['entity_ids'] != sparse['entity_ids'] or dense['codes'] != sparse['codes']:
            raise ValueError(f'Dense and sparse runs differ in group {gid} layout')
        items[str(gid)] = (dense['data'], sparse['data'])
    comparison = {}
    for key, (dense, sparse) in items.items():
        a = dense[indices].astype(float)
        b = sparse.astype(float)
        comparison[key] = dict(identical=bool(np.array_equal(a, b)), delta_max=float(np.abs(a-b).max()))
    return dict(sparse_path=str(native), common_rows=len(indices), last_output_cycle=int(indices[-1]),
                output_history_comparison=comparison, passed=all(row['identical'] for row in comparison.values()))


def score_f3(native, coarse, fine, stock_comparison):
    baseline = validate.read(stock_comparison)
    raw = compare.read_run(coarse)
    corrected = compare.read_run(native, verify_starter=False)
    reference = compare.read_run(fine, verify_starter=False)
    if raw['sha256'] != baseline['raw_c144_sha256'] or reference['sha256'] != baseline['F3_stage_reference_sha256']:
        raise ValueError('Use the archived score with the same raw C144 and F3 trajectories')
    ci, fi, mask, weight, mapping_error = compare.match_nodes(raw, reference)
    if (len(ci), int(mask.sum())) != (216, 72):
        raise ValueError('Expected the frozen C144/F3 material-node map')
    corrected_motion, fine_motion = (compare.deforming_motion(s, ids, mask, raw['coords_m'][ci], weight)
                                     for s, ids in ((corrected, ci), (reference, fi)))
    for dest, source in ((corrected_motion, corrected), (fine_motion, reference)):
        dest['transmitted_torque_nm'] = (source['torque_time_s'], source['transmitted_torque_nm'])
    scores = {}
    for window, times in baseline['windows_s'].items():
        scores[window] = {}
        for name in validate.PRIMARY:
            rms = compare.summarize(corrected_motion[name], fine_motion[name], *times)['absolute_rms']
            old = baseline['rms']['corrected'][window][name]['absolute_rms']
            orig = baseline['rms']['raw_c144'][window][name]['absolute_rms']
            scores[window][name] = dict(binary_rms=rms, stock_gp_rms=old, raw_rms=orig,
                                         relative_change=(rms-old)/old if old > 0. else None,
                                         agrees=abs(rms-old) <= PARITY_RMS_FRACTION*old,
                                         improved=rms < orig)
    pos, neg, _, _ = compare.torque_channels(corrected)
    events = compare.events(corrected, pos, neg, baseline['event_threshold_nm'])
    matches = {key: events[key] == baseline['events']['corrected'][key] for key in validate.EVENTS}
    passed = all(matches.values()) and all(x['agrees'] and x['improved'] for row in scores.values() for x in row.values())
    return dict(windows=baseline['windows_s'], rms=scores, event_times_s=events, matches_stock=matches,
                score_parity_limit=PARITY_RMS_FRACTION, common_rubber_nodes=len(ci),
                common_interior_nodes=int(mask.sum()), node_mapping_error_m=mapping_error, passed=passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, required=True, help='Dense binary run directory containing native outputs')
    parser.add_argument('--coarse', type=Path, default=ARCHIVE/'raw_coarse/attempt_001/native')
    parser.add_argument('--fine', type=Path, default=ARCHIVE/'raw_fine/attempt_001/native')
    parser.add_argument('--prediction', type=Path, default=PAIRED/'models/scale_09125')
    parser.add_argument('--dense-stock', type=Path, default=STOCK/'native')
    parser.add_argument('--stock-comparison', type=Path, default=STOCK/'comparison.json')
    parser.add_argument('--sparse-native', type=Path, help='Separately timed sparse binary deployment to verify against the audited dense run')
    parser.add_argument('--smoke', action='store_true', help='Only audit a dense frozen-table prefix, without F3 scoring')
    args = parser.parse_args()
    native = args.native.resolve()
    cfg = validate.read(native/'run_config.json')
    count = cfg['end_cycles']
    full = round(run.RUN_END / run.DT)
    if (args.smoke and not 1 < count < full) or (not args.smoke and count != full):
        raise ValueError('Smoke audits require a strict prefix. Full audits require 156.1 ms native duration')
    log = (native / f'{run.CASE}_0001.out').read_text(encoding='utf-8', errors='replace')
    cycles = re.findall(r'TOTAL NUMBER OF CYCLES\s*:\s*(\d+)', log)
    if not cycles or abs(int(cycles[-1])-count) > 1 or 'NORMAL TERMINATION' not in log:
        raise ValueError('Native solve did not terminate normally on the requested cycle')
    predicted, binding = validate.verify_prediction(args.prediction, 'direct')
    model, _, axes = validate.model_source(args.coarse, predicted['drive_scale'])
    validate.verify_columns(predicted, axes)
    _, knots, table, gains, _ = validate.force_inputs(args.prediction, 'direct', model, args.coarse, False)
    audit, shaft, history = audit_loads(native, model, args.coarse, count, knots, table, gains,
                                       reaction_includes_intercept=cfg.get('binary_reaction_in_native', False))
    report = dict(schema='ejs01-c144-binary-intercept-audit-v1', scale=predicted['drive_scale'],
                  source_prediction=binding['receipt'], smoke=args.smoke, requested_cycles=count,
                  native_cycles=int(cycles[-1]), applied=audit,
                  native_mpi_domains=cfg.get('engine_mpi_domains'), accepted=False)
    out = native / 'binary_intercept_audit.json'
    validate.write(out, report)
    if not audit['passed']:
        raise RuntimeError(f'Binary load, work or angular audit failed. See {out}')
    if not args.smoke:
        report['native_dense_parity'] = dense_parity(args.dense_stock, history, count)
        if args.sparse_native:
            report['sparse_output_parity'] = check_sparse_clock(args.sparse_native, history, count)
        time, globals_, groups = history
        stride = round(run.HISTORY_DT / run.DT)
        reduced = {key: dict(group, data=group['data'][::stride]) for key, group in groups.items()}
        timing = validate.read(native/'timing.json')
        receipt = run.export(native, model, run.DT,
                             {key: timing[key] for key in ('starter_seconds', 'engine_seconds')},
                             probe.starter_evidence(native),
                             output_correction_impulse=(np.arange(len(time))*run.DT, shaft),
                             history_data=(time[::stride], globals_[::stride], reduced))
        report['physical_checks'] = receipt['physical_checks']
        validate.write(out, report)
        if receipt['status'] != 'solved':
            raise RuntimeError(f'C144 binary runtime failed native physical checks. See {out}')
        report['comparison'] = score_f3(native, args.coarse, args.fine, args.stock_comparison)
    report['dense_accepted'] = args.smoke or report['comparison']['passed']
    report['accepted'] = report['dense_accepted'] and report.get('sparse_output_parity', {'passed': True})['passed']
    validate.write(out, report)
    print(f'Binary C144 accepted={report["accepted"]}: {out}', flush=True)
    return 0 if report['accepted'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
