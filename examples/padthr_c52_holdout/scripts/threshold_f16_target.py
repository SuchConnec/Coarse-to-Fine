"""Project archived F16 states to a consistent 0.4 us coarse target and inverse probe."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from certify_threshold import rms_metrics, sample_block
import threshold_replay as replay


REFERENCE = replay.RUNS/'threshold_cert_tilt18_F16_r16_dt040_74ms_01'
PREPARED = replay.RUNS/'threshold_replay_tilt18_F16_target01'
PROBE = replay.RUNS/'threshold_replay_tilt18_F16_probe01'
SCORE_DT = 20e-6
WINDOWS = {'whole': (0., .074), 'front_touch': (.0595, .0604), 'shared_support': (.0668, .0697)}


def rotation_state(x, v):
    a, b = replay.SMALL['top'][[0, -1]]
    lever, relative_v = x[..., b, :] - x[..., a, :], v[..., b, :] - v[..., a, :]
    angle = np.unwrap(np.arctan2(lever[..., 1], lever[..., 0]))
    angular_v = (lever[..., 0]*relative_v[..., 1] - lever[..., 1]*relative_v[..., 0]) / (lever**2).sum(axis=-1)
    return angle, angular_v


def rotated(values, angle):
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    return np.stack((c*values[..., 0] - s*values[..., 1], s*values[..., 0] + c*values[..., 1]), axis=-1)


def local_state(x, v):
    angle, spin = rotation_state(x, v)
    r = x[:, replay.FREE] - x[:, replay.MASTER, None]
    rigid_v = v[:, replay.MASTER, None] + spin[:, None, None]*np.stack((-r[..., 1], r[..., 0]), axis=-1)
    q = rotated(r, -angle)
    w = rotated(v[:, replay.FREE] - rigid_v, -angle)
    return q-q[:1], w-w[:1]


def aligned_reference(reference, clock):
    model = replay.source_model(reference)
    labels = replay.shared_material_nodes(model)
    if (len(model['quad']) != 26624
            or not np.array_equal(model['initial_m'][labels], replay.SMALL['initial_m'])
            or not np.array_equal(model['ground_profile_m'], replay.SMALL['ground_profile_m'])):
        raise ValueError('Expected the archived F16 mesh and the exact coarse material points')
    archive = reference/f'{replay.CASE}T01'
    # Sequential loading avoids revisiting scattered pages of a cold 1.6 GB history file.
    payload = np.fromfile(archive, dtype='u1')
    digest = hashlib.sha256(payload).hexdigest()
    with patch.object(np, 'memmap', return_value=payload):
        t, glob, groups = replay.BASE.history(archive)
    data = groups[4]
    if data['codes'][:4] != [1, 2, 4, 5]:
        raise ValueError('Expected DX/DY/VX/VY history')
    order = {int(node): idx for idx, node in enumerate(data['entity_ids'])}
    columns = [order[int(node)+1] for node in labels]
    t_velocity = t - .5*glob[:, 6]
    if not np.all(np.diff(t_velocity) > 0.):
        raise ValueError('Archived velocity clock is not monotone')
    q = sample_block(t, data['data'][..., :2], clock, columns)
    v = sample_block(t_velocity, data['data'][..., 2:4], clock, columns)
    metadata = dict(source_reference=str(reference.resolve()), source_history_sha256=digest,
                    source_position_time_range_s=[float(t[0]), float(t[-1])],
                    source_maximum_sample_interval_s=float(np.diff(t).max()),
                    source_native_dt_range_s=[float(glob[:, 6].min()), float(glob[:, 6].max())],
                    fine_shared_node_ids_one_based=(labels+1).tolist())
    return q+model['initial_m'][labels], v, metadata


def prepare(reference, output, anchor_dt=SCORE_DT):
    output.mkdir(parents=True, exist_ok=False)
    stride = round(anchor_dt/replay.DT)
    anchor_count = round(replay.END/anchor_dt)
    if (stride < 1 or not np.isclose(stride*replay.DT, anchor_dt, rtol=0., atol=1e-12)
            or not np.isclose(anchor_count*anchor_dt, replay.END, rtol=0., atol=1e-12)):
        raise ValueError('The physical anchor step must be a native-step multiple and divide the duration')
    anchors = np.arange(anchor_count+2)*anchor_dt
    anchor_x, anchor_v, metadata = aligned_reference(reference, anchors)
    angle_anchor, spin_anchor = rotation_state(anchor_x, anchor_v)
    q_spline = CubicHermiteSpline(anchors, anchor_x[:, replay.INDEPENDENT], anchor_v[:, replay.INDEPENDENT], extrapolate=False)
    a_spline = CubicHermiteSpline(anchors, angle_anchor, spin_anchor, extrapolate=False)
    time = np.arange(replay.STEPS+2)*replay.DT
    angle = a_spline(time)
    angular_v = np.r_[0., np.diff(angle)/replay.DT]
    np.save(output/'angular_velocity_rad_s.npy', angular_v, allow_pickle=False)
    frames_file = output/'frames.npy'
    frames = np.lib.format.open_memmap(frames_file, mode='w+', dtype='<f8', shape=(len(time), replay.MASTER+1, 4))
    top = replay.SMALL['top']
    initial = replay.SMALL['initial_m']
    r0 = initial[top] - initial[replay.MASTER]
    heel_nodes = replay.SMALL['heel_contact_nodes']
    heel = np.flatnonzero(np.isin(replay.INDEPENDENT, heel_nodes))
    clipping_count = 0
    clipping_m = 0.
    for first in range(0, len(time), 4096):
        last = min(first+4096, len(time))
        q = q_spline(time[first:last])
        deficit = np.maximum(0., -q[:, heel, 1])
        clipping_count += int(np.count_nonzero(deficit))
        clipping_m = max(clipping_m, float(deficit.max()))
        q[:, heel, 1] += deficit
        frames[first:last, replay.INDEPENDENT, :2] = q
        frames[first:last, top, :2] = q[:, -1, None] + rotated(r0[None], angle[first:last]-angle[0])
    frames[0, :, :2] = initial
    frames[0, :, 2:] = (0., -replay.BASE.SPEED)
    for first in range(1, len(time), 4096):
        last = min(first+4096, len(time))
        frames[first:last, :, 2:] = np.diff(frames[first-1:last, :, :2], axis=0)/replay.DT
    frames.flush()

    clock = anchors[:-1]
    indices = np.arange(len(clock))*stride
    reconstructed_x = frames[indices, :, :2]
    reconstructed_v = .5*(frames[indices, :, 2:]+frames[indices+1, :, 2:])
    ref_x, ref_v = anchor_x[:-1], anchor_v[:-1]
    local_q, local_v = local_state(reconstructed_x, reconstructed_v)
    ref_local_q, ref_local_v = local_state(ref_x, ref_v)
    windows = WINDOWS if float(replay.SMALL['tilt_deg']) == 18. and replay.END == .074 else {'whole': (0., replay.END)}
    audit = {}
    for window, (start, end) in windows.items():
        s = (clock >= start-1e-12) & (clock <= end+1e-12)
        audit[window] = dict(local_q=rms_metrics(local_q[s], ref_local_q[s], clock[s]),
                             local_v=rms_metrics(local_v[s], ref_local_v[s], clock[s]),
                             global_q=rms_metrics(reconstructed_x[s][:, replay.FREE]-initial[replay.FREE],
                                                  ref_x[s][:, replay.FREE]-initial[replay.FREE], clock[s]),
                             global_v=rms_metrics(reconstructed_v[s][:, replay.FREE], ref_v[s][:, replay.FREE], clock[s]))

    report = dict(**metadata, target_status='reconstructed from archived native F16 histories',
                  dt_s=replay.DT, end_s=replay.END, rows=len(time), anchor_dt_s=anchor_dt,
                  position_and_velocity_anchors='Linear interpolation on each archived native clock, separately',
                  reconstruction='Cubic Hermite correlated q/v anchors; consecutive 0.4 us q and angle differences; rigid top pose',
                  half_step_phase='Position row k at k*dt, velocity row k at (k-0.5)*dt; row zero uses the original initial condition',
                  frames_mapped_fields=['absolute_x_m', 'absolute_y_m', 'half_step_vx_m_s', 'half_step_vy_m_s'],
                  heel_vertical_clipping=dict(samples=clipping_count, max_displacement_m=clipping_m),
                  frames_sha256=replay.sha(frames_file), window_intervals_s=windows, audit=audit)
    replay.BASE.write_json(output/'prep_receipt.json', report)
    print(json.dumps(report, indent=2), flush=True)


def inverse(prepared, folder):
    receipt = json.loads((prepared/'prep_receipt.json').read_text(encoding='utf-8'))
    frames_file = prepared/'frames.npy'
    frames = np.load(frames_file, mmap_mode='r', allow_pickle=False)
    angular_v = np.load(prepared/'angular_velocity_rad_s.npy', allow_pickle=False)
    if (frames.shape != (replay.STEPS+2, replay.MASTER+1, 4)
            or angular_v.shape != (len(frames),) or receipt['dt_s'] != replay.DT
            or receipt['end_s'] != replay.END):
        raise ValueError('Prepared reference does not match the native inverse clock')
    values = np.column_stack((frames[1:, replay.INDEPENDENT, 2:].reshape(replay.STEPS+1, -1), angular_v[1:]))
    active = np.ones(values.shape, dtype=bool)
    heel = set(map(int, replay.SMALL['heel_contact_nodes']))
    for col, (node, axis) in enumerate(replay.DOFS):
        if axis == 'Y' and node in heel:
            held = (frames[1:, node, 1] <= .35e-6) & (np.abs(values[:, col]) < 2e-5)
            active[:, col] = ~held
    times = (np.arange(len(values))+.5)*replay.DT
    replay.start(folder, replay.SMALL, 'inverse_probe', lambda path:
                 replay.write_loading(path, values, times, True, active))
    np.savez_compressed(folder/'target.npz', target_source=receipt['source_reference'],
                        prepared_trajectory=str(frames_file.resolve()), active=active,
                        dof_node_ids=np.array([node+1 for node, _ in replay.DOFS]),
                        dof_axes=np.array([axis for _, axis in replay.DOFS]))
    time, _, _, x, v, _, generalized, _ = replay.source_motion(folder)
    report = dict(target=receipt['source_reference'], prepared_trajectory=str(frames_file.resolve()),
                  held_heel_normal_steps=int((~active).sum()), windows={})
    for name, (start, end) in receipt['window_intervals_s'].items():
        selected = np.flatnonzero((time >= start-1e-12) & (time <= end+1e-12) & (time <= replay.END+.25*replay.DT))
        actual_x, actual_v = x[selected][:, replay.FREE], v[selected][:, replay.FREE]
        target = frames[selected][:, replay.FREE]
        report['windows'][name] = dict(position_rms_m=replay.vector_rms(actual_x-target[..., :2]),
                                       velocity_rms_m_s=replay.vector_rms(actual_v-target[..., 2:]),
                                       angular_velocity_rms_rad_s=float(np.sqrt(np.mean((generalized[selected, -1]-angular_v[selected])**2))))
    replay.BASE.write_json(folder/'tracking.json', report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'inverse', 'both'))
    parser.add_argument('--source', type=Path, default=REFERENCE)
    parser.add_argument('--prepared', type=Path, default=PREPARED)
    parser.add_argument('--probe', type=Path, default=PROBE)
    parser.add_argument('--tilt-deg', type=float, default=18.)
    parser.add_argument('--end', type=float, default=.074)
    parser.add_argument('--anchor-dt', type=float, default=SCORE_DT)
    args = parser.parse_args()
    if not np.isfinite(args.anchor_dt) or args.anchor_dt <= 0.:
        parser.error('Require a positive finite physical anchor step')
    replay.configure_case(args.tilt_deg, args.end, 4e-7)
    if args.stage in ('prepare', 'both'):
        prepare(args.source, args.prepared, args.anchor_dt)
    if args.stage in ('inverse', 'both'):
        inverse(args.prepared, args.probe)


if __name__ == '__main__':
    main()
