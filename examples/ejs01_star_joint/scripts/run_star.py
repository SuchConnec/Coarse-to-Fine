"""Native planar reversal of a free, continuous six-lobe elastomer insert."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from run import (DT, GAP, HISTORY_DT, INPUT_I, LINE_STIFFNESS, OUTPUT_I, OUTPUT_MASS, PHASES,
                 ROOT, RUBBER_WIDTH, SCORE_END, TORQUE_DT, command, digest, fields, group,
                 native, numbers, signed_gap)


CASE = 'EJS01'
LEVELS = {'C': 1, 'F1': 2, 'F2': 4, 'F2_radial': 4, 'F3': 8}
RUN_END = SCORE_END + 2 * HISTORY_DT
CONTACT_GROUP = 2
NODE_GROUP = 4
BODY_GROUP = 7
ENCODER_GROUP = 8


def forces_ids(model):
    return list(range(1, 2*(len(model['contact_hub'])+len(model['root_hub']))+1))


def sections(items, width=10):
    return [fields(*items[i:i+width]) for i in range(0, len(items), width)]


def verify_insert(model):
    elements = model['elements']
    rubber = np.unique(elements)
    nodes = np.concatenate((model['master_nodes'], model['input_secondary'], model['output_secondary']))
    if np.intersect1d(rubber, nodes).size or len(np.unique(nodes)) != len(nodes):
        raise ValueError('The elastomer and each rigid hub must have independent nodes')
    edges = np.searchsorted(rubber, elements)
    start, end = edges.ravel(), np.roll(edges, -1, axis=1).ravel()
    adjacency = coo_matrix((np.ones(len(start)), (start, end)), shape=(len(rubber), len(rubber))).tocsr()
    if connected_components(adjacency, directed=False, return_labels=False) != 1:
        raise ValueError('The six lobes and center annulus must form one connected insert')
    if native.corner_jacobians(model['coords_m'], elements).min() <= 0.:
        raise ValueError('Nonpositive initial rubber element Jacobian')
    if (model['contact_segments'].shape != (12, 4) or model['root_segments'].shape != (6, 4)
            or np.bincount(model['contact_hub'], minlength=2).tolist() != [6, 6]
            or np.bincount(model['root_hub'], minlength=2).tolist() != [3, 3]):
        raise ValueError('Expected two flanks and one inner chord per jaw')
    faces = np.vstack((model['contact_segments'], model['root_segments']))
    hubs = np.r_[model['contact_hub'], model['root_hub']]
    for i, key in enumerate(('input_secondary', 'output_secondary')):
        if not np.isin(faces[hubs == i], model[key]).all():
            raise ValueError('A contact face does not move with its assigned hub')
    if not all(np.isin(model[key], rubber).all() for key in ('pad_face_nodes', 'root_face_nodes')):
        raise ValueError('Contact chains must use material nodes of the unbonded insert')
    return rubber


def starter(model, material_card=None):
    coords = model['coords_xyz_m']
    master = model['master_nodes']
    rubber = verify_insert(model)
    core = model['elements']
    faces = np.vstack((model['contact_segments'], model['root_segments']))
    chains = [*model['pad_face_nodes'], *model['root_face_nodes']]
    face_hubs = np.r_[model['contact_hub'], model['root_hub']]
    face_elements = len(core)+np.arange(1, len(faces)+1)
    if material_card is None:
        young, poisson = 2.2e6, .37
        long_shear = young/(2*(1+poisson))
        material_card = [
            '/MAT/LAW34/1', 'Nominal viscoelastic rubber',
            numbers(1100.), numbers(young/(3*(1-2*poisson))), numbers(1.35*long_shear, long_shear, 175.),
            numbers(0., 0., 0.),
        ]
    deck = ['#RADIOSS STARTER', '/BEGIN', CASE, fields(2023, 0), fields('kg', 'm', 's', width=20),
            fields('kg', 'm', 's', width=20), '/TITLE', 'Unbonded continuous star insert in driven joint reversal',
            '/IOFLAG', fields(1, '', '', 0, 0, 0, 1), '/SHFRA/V4', *material_card,
            '/PROP/SHELL/1', 'Plane QBAT with effective axial width', fields(12, 0, 30, 0, 0),
            fields(.01, .01, .01, 0, 0), fields(0, 1, RUBBER_WIDTH, .833, 0, 0),
            '/MAT/ELAST/2', 'Rigid flank surface support', numbers(2700., 0.), numbers(70e9, .33),
            '/PROP/SHELL/2', 'Flank shells carried by each rigid hub', fields(24, 0, 30, 0, 0),
            fields(.01, .01, .01, 0, 0), fields(0, 1, .001, .833, 0, 0),
            '/NODE', *(fields(i+1)+numbers(*point) for i, point in enumerate(coords)),
            '/PART/1', 'Single annular center with six continuous lobes', fields(1, 1, 0), '/SHELL/1',
            *(fields(eid, *(cell+1)) for eid, cell in enumerate(core, start=1)),
            '/PART/2', 'Rigid input and output flank support elements', fields(2, 2, 0), '/SHELL/2',
            *(fields(eid, *(face+1)) for eid, face in zip(face_elements, faces))]
    for gid, title, ids in ((101, 'Entire independent star insert', rubber), (102, 'Both fixed center axes', master),
                            (103, 'Driven input axis', master[:1]), (104, 'Input metal only', model['input_secondary']),
                            (105, 'Output metal and load only', model['output_secondary'])):
        deck += group(gid, title, ids)
    deck += ['/BCS/1', 'Star insert free within XY plane', '   001 111' + fields(0, 101),
             '/BCS/2', 'Axes fixed except rotation about Z', '   111 110' + fields(0, 102)]
    for i, title, mass, inertia in ((0, 'Driven input hub and claws', .4, INPUT_I),
                                   (1, 'Free output hub and equalized loaded arm', OUTPUT_MASS, OUTPUT_I)):
        deck += [f'/RBODY/{i+1}', title, fields(master[i]+1, 0, 0, 3)+numbers(mass)+fields(104+i, 0, 3, 0),
                 numbers(*inertia), numbers(0., 0., 0.), fields(0, 0)]
    clock = np.r_[np.arange(0., SCORE_END, 100e-6), RUN_END + .001]
    travel = float(model['drive_scale']) * command(clock)
    deck += ['/FUNCT/1', 'Input angle command in radians', *(numbers(t, q) for t, q in zip(clock, travel)),
             '/IMPDISP/1', 'Input hub only', fields(1, 'ZZ', 0, 0, 103, '', 0), numbers(1., 1., 0., 1.)]
    for i, (ids, face, hub) in enumerate(zip(chains, faces, face_hubs)):
        title = f'Hub {hub+1} contact face {i+1}'
        deck += [f'/SURF/SEG/{301+i}', title, fields(face_elements[i], *(face+1))]
        edge = coords[face[1], :2] - coords[face[0], :2]
        edge /= np.linalg.norm(edge)
        # Lump a line penalty per projected material interval. End stations
        # carry half the weight, so refining keeps the same integrated stiffness.
        length = abs((coords[ids[-1], :2] - coords[ids[0], :2]) @ edge)
        stiffness = LINE_STIFFNESS*length/(len(ids)-1)
        for offset, candidate, weight in ((0, ids[1:-1], 1.), (1, ids[[0, -1]], .5)):
            iid = 2*i+offset+1
            gid = 200+iid
            deck += group(gid, f'Star flank {i+1} nodes {offset}', candidate)
            deck += [f'/INTER/TYPE7/{iid}', title,
                     fields(gid, 301+i, 1, 0, 1000, '', 0, 0, 0, 0),
                     numbers(0., 0., 0.), numbers(0., 0., 0., 0.)+fields(0, 0),
                     numbers(stiffness*weight, 0., GAP, 0., 0.),
                     fields('000', '', '', 0)+numbers(1e-30, 0., 0.),
                     fields(0, 0)+numbers(0.)+fields(0, 0, 0)+numbers(0.)+fields(0)]
    deck += ['/TH/PART/1', 'Part energy and mass', fields('IE', 'KE', 'MASS', 'HE'), fields(1, 2),
             f'/TH/INTER/{CONTACT_GROUP}', 'Individual contact moments on metal hubs', fields('MZ'),
             *sections(forces_ids(model)), f'/TH/NODE/{NODE_GROUP}', 'Planar states', fields('DX', 'DY', 'VX', 'VY'),
             *(fields(i+1, 0) for i in range(len(coords))),
             f'/TH/RBODY/{BODY_GROUP}', 'Condensed hub moment impulses', fields('MZ'), fields(1, 2),
             f'/TH/NODE/{ENCODER_GROUP}', 'Hub encoders', fields('DRZ', 'VRZ'), *(fields(i+1, 0) for i in master),
             '/END', '']
    return '\n'.join(deck)


def engine(dt):
    return '\n'.join(['#RADIOSS ENGINE', f'/RUN/{CASE}/1', numbers(RUN_END), '/VERS/2023', '/PRINT/10000',
                      '/DT/NODA/STOP', numbers(.67, 1.e-10)+fields(0), '/DTIX', numbers(dt, dt),
                      '/TFILE/4', numbers(HISTORY_DT), ''])


def input_command_table(starter):
    with starter.open(encoding='ascii') as lines:
        for line in lines:
            if line.rstrip() == '/FUNCT/1':
                break
        else:
            raise ValueError('Input rotation table is missing')
        next(lines)
        values = []
        for line in lines:
            if line.rstrip() == '/IMPDISP/1':
                break
            values.append(line)
    return np.loadtxt(values)


def max_tooth_overlap(positions, model, rubber):
    """Test against every convex jaw, including the unassigned notch-root edges."""
    teeth = np.vstack((model['input_jaw_nodes'], model['output_jaw_nodes']))
    polygon = model['coords_m'][teeth]
    cross = (polygon[:, :, 0]*np.roll(polygon[:, :, 1], -1, axis=1)
             - polygon[:, :, 1]*np.roll(polygon[:, :, 0], -1, axis=1))
    orientation = np.sign(cross.sum(axis=1))
    worst = 0.
    for start in range(0, len(positions), 32):
        current = positions[start:start+32]
        face = current[:, teeth]
        edge = np.roll(face, -1, axis=2)-face
        normals = np.stack((-edge[..., 1], edge[..., 0]), axis=-1)
        normals *= orientation[None, :, None, None]/np.linalg.norm(normals, axis=-1, keepdims=True)
        p = current[:, rubber]
        offset = np.einsum('tjev,tjev->tje', normals, face)
        gaps = np.einsum('tjev,tmv->tjme', normals, p)-offset[:, :, None]
        worst = max(worst, float(gaps.min(axis=-1).max()))
    return worst


def finite_root_gaps(positions, model):
    segments, nodes = model['root_segments'], model['root_face_nodes']
    normal = signed_gap(positions, dict(model, pad_face_nodes=nodes, contact_segments=segments))
    line = positions[:, segments[:, :2]]
    delta = line[:, :, 1] - line[:, :, 0]
    radius = positions[:, nodes] - line[:, :, 0, None]
    projected = np.einsum('tjkv,tjv->tjk', radius, delta)
    inside = (projected >= 0.) & (projected <= np.square(delta).sum(axis=-1)[..., None])
    return normal[inside]


def export(folder, model, dt, timings, listing, *, output_correction_impulse=None, history_data=None):
    log = (folder/f'{CASE}_0001.out').read_text(errors='replace')
    if 'NORMAL TERMINATION' not in log:
        raise RuntimeError('OpenRadioss Engine did not complete')
    cycles = int(re.findall(r'TOTAL NUMBER OF CYCLES\s*:\s*(\d+)', log)[-1])
    t, glob, groups = native.history(folder/f'{CASE}T01') if history_data is None else history_data
    raw = native.node_history(groups[NODE_GROUP], np.arange(1, len(model['coords_m'])+1))
    pos, vel = model['coords_m']+raw[..., :2], raw[..., 2:]
    vt = np.maximum(0., t-.5*glob[:, 6])
    angular = native.channels(groups[ENCODER_GROUP], [628, 12], (model['master_nodes']+1).tolist())
    angle, omega = angular[..., 0], angular[..., 1]
    hubs = native.channels(groups[BODY_GROUP], [6], [1, 2])[..., 0]
    faces = native.channels(groups[CONTACT_GROUP], [24], forces_ids(model))[..., 0]
    faces = faces.reshape(len(t), -1, 2).sum(axis=-1)
    n_flanks = len(model['contact_hub'])
    face_hubs = np.r_[model['contact_hub'], model['root_hub']]
    by_hub = np.column_stack([faces[:, face_hubs == i].sum(axis=1) for i in (0, 1)])
    edges = TORQUE_DT*np.arange(round(SCORE_END/TORQUE_DT)+1)
    torque_time = .5*(edges[:-1]+edges[1:])
    face_tau = np.diff(np.column_stack([np.interp(edges, t, col) for col in faces.T]), axis=0)/TORQUE_DT
    tau = np.diff(np.interp(edges, t, hubs[:, 1]))/TORQUE_DT
    i_rows = re.findall(r'PRINCIPAL INERTIA +([^\n]+)', listing)
    if len(i_rows) != 2:
        raise ValueError('Expected two RBODY inertia listings')
    output_i = max(map(float, i_rows[-1].split()))
    # The impulse sample includes the current cycle, while the saved angular
    # half-step velocity has received it one cycle later.
    output_balance = output_i*omega[:, 1]-hubs[:, 1]
    if output_correction_impulse is not None:
        correction_clock, inclusive_impulse = output_correction_impulse
        output_balance -= np.interp(np.maximum(0., t-dt), correction_clock, inclusive_impulse)
    out_residual = float(np.max(np.abs(output_balance)))
    moment_residual = np.max(np.abs(hubs-by_hub), axis=0)
    energy = glob[:, [0, 1, 7, 10, 11]].sum(axis=1)-glob[:, 8]
    energy_residual = float(abs(energy-energy[0]).max())
    work_scale = float(abs(glob[:, 8]).max())
    master = pos[:, model['master_nodes']]
    rigidity = []
    for axis, key in enumerate(('input_secondary', 'output_secondary')):
        distance = np.linalg.norm(pos[:, model[key]]-master[:, axis, None], axis=-1)
        rigidity.append(float(np.abs(distance-distance[0]).max()))
    table = input_command_table(folder/f'{CASE}_0000.rad')
    wanted = np.interp(t, table[:, 0], table[:, 1])
    core = model['elements']
    jac0 = native.corner_jacobians(model['coords_m'], core)
    min_jac = min(float((native.corner_jacobians(pos[i:i+64], core)/jac0).min()) for i in range(0, len(t), 64))
    gaps = signed_gap(pos, model)
    root_gaps = finite_root_gaps(pos, model)
    root_initial = finite_root_gaps(pos[:1], model)
    rubber = np.unique(core)
    overlap = max_tooth_overlap(pos, model, rubber)
    pos_side = (torque_time > .004) & (torque_time < PHASES[2])
    neg_side = (torque_time > PHASES[2]) & (torque_time < PHASES[3]+.010)
    initial_moment = float(np.abs(face_tau[0]).max())
    checks = dict(overall_clock=abs(cycles-round(RUN_END/dt)) <= 1 and t[-1] >= SCORE_END,
                  fixed_dt=np.allclose(glob[:, 6], dt, rtol=1.e-4, atol=0.), finite=np.isfinite(pos).all() and
                  np.isfinite(vel).all() and np.isfinite(omega).all() and np.isfinite(face_tau).all(),
                  positive_jacobians=min_jac > 0., fixed_axes=np.abs(master).max() < 1.e-9,
                  rigid_jaws=max(rigidity) < 1.e-8, commanded_input=np.abs(angle[:, 0]-wanted).max() < 2.e-4,
                  initially_unloaded=min(gaps[0].min(), root_initial.min()) > GAP and initial_moment <= 1.e-5,
                  bounded_overlap=overlap < GAP and min(gaps.min(), root_gaps.min()) > -GAP,
                  output_angular_momentum=out_residual < .002*np.abs(hubs[:, 1]).max(),
                  independent_flank_moments=np.all(moment_residual < .002*np.abs(hubs).max(axis=0)),
                  native_energy_balance=work_scale > 0. and energy_residual < .02*work_scale,
                  contact_loads_both_hubs=np.all(np.abs(by_hub).max(axis=0) > 1.e-3),
                  output_carries_both_torque_directions=tau[pos_side].max() > .25 and tau[neg_side].min() < -.25,
                  output_reverses=omega[:, 1].max() > .5 and omega[:, 1].min() < -.5)
    np.savez_compressed(folder/'trajectory.npz', **model, time_s=t, velocity_time_s=vt,
                        position_m=pos, velocity_m_s=vel, input_angle_rad=angle[:, 0], output_angle_rad=angle[:, 1],
                        input_omega_rad_s=omega[:, 0], output_omega_rad_s=omega[:, 1], command_rad=wanted,
                        torque_time_s=torque_time, torque_edges_s=edges, transmitted_torque_nm=tau,
                        flank_torque_nm=face_tau[:, :n_flanks], root_torque_nm=face_tau[:, n_flanks:],
                        actual_dt_s=glob[:, 6])
    checks = {key: bool(value) for key, value in checks.items()}
    receipt = dict(case=CASE, status='solved' if all(checks.values()) else 'audit_failed', physical_checks=checks,
                   cycles=cycles, requested_dt_s=dt, actual_dt_s=float(glob[0, 6]),
                   actual_dt_range_s=[float(glob[:, 6].min()), float(glob[:, 6].max())], **timings,
                   rubber_elements=len(core), rubber_nodes=len(rubber), independent_insert=True,
                   output_actual_inertia_z_kg_m2=output_i, max_output_momentum_residual_nms=out_residual,
                   max_contact_hub_moment_residual_nms=moment_residual.tolist(),
                   torque_peak_nm=[float(tau.min()), float(tau.max())],
                   output_omega_range_rad_s=[float(omega[:, 1].min()), float(omega[:, 1].max())],
                   min_corner_jacobian_ratio=min_jac, min_signed_flank_clearance_m=float(gaps.min()),
                   initial_min_flank_clearance_m=float(gaps[0].min()), min_signed_root_clearance_m=float(root_gaps.min()),
                   initial_min_root_clearance_m=float(root_initial.min()), max_tooth_overlap_m=overlap,
                   max_native_energy_residual_j=energy_residual, max_native_external_work_j=work_scale,
                   warning_ids=sorted(set(re.findall(r'WARNING ID\s*:\s*(\d+)', listing))),
                   source_hashes={name: digest(folder/name) for name in (f'{CASE}_0000.rad', f'{CASE}_0001.rad',
                                                                       f'{CASE}T01', 'mesh.npz', 'trajectory.npz')})
    (folder/'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(folder.name, receipt['status'], 'torque:', receipt['torque_peak_nm'], 'checks:', checks, flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('level', choices=LEVELS)
    time_step = parser.add_mutually_exclusive_group()
    time_step.add_argument('--half-step', dest='step_divisor', action='store_const', const=2,
                           help='Use a requested step of 0.5 microseconds')
    time_step.add_argument('--quarter-step', dest='step_divisor', action='store_const', const=4,
                           help='Use a requested step of 0.25 microseconds')
    parser.set_defaults(step_divisor=1)
    parser.add_argument('--drive-scale', type=float, default=1.)
    parser.add_argument('--material', choices=('nominal', 'nbr80'), default='nominal',
                        help='Select the nominal LAW34 deck or the validated NBR80 proxy')
    parser.add_argument('--engine-threads', type=int, default=1,
                        help='OpenMP threads for the native Engine')
    parser.add_argument('--engine-timeout', type=int, default=2400,
                        help='Maximum Engine runtime in seconds')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--export-existing', action='store_true')
    args = parser.parse_args()
    if not (0. < args.drive_scale <= 1.):
        parser.error('Drive scale must lie in (0, 1]')
    if args.engine_threads < 1 or args.engine_timeout < 1:
        parser.error('Engine thread count and timeout must be positive')
    suffix = {1: '', 2: '_half', 4: '_quarter'}[args.step_divisor]
    name = args.level+suffix
    run_family = 'star_reversal_r02' if args.material == 'nominal' else 'star_reversal_nbr80'
    folder = (args.output or ROOT/'runs'/run_family/name).resolve()
    dt = DT/args.step_divisor
    if args.export_existing:
        with np.load(folder/'mesh.npz', allow_pickle=False) as data:
            model = dict(data)
        timings = json.loads((folder/'timings.json').read_text(encoding='utf-8'))
    else:
        from star_mesh import mesh

        model = mesh(LEVELS[args.level], refine_radial_lobes=args.level == 'F2_radial')
        model.update(score_end_s=SCORE_END, phase_time_s=PHASES, drive_reverse_start_s=PHASES[2],
                     drive_end_s=PHASES[5], drive_scale=args.drive_scale, contact_gap_m=GAP)
        material_card = None
        if args.material == 'nbr80':
            material_card = (ROOT/'material_nbr80.rad').read_text(encoding='ascii').splitlines()
        data = starter(model, material_card).encode('ascii')
        baseline = folder.with_name(args.level)/f'{CASE}_0000.rad'
        if args.step_divisor > 1 and baseline.is_file() and baseline.read_bytes() != data:
            raise ValueError('Time-step study must preserve the original Starter deck byte for byte')
        folder.mkdir(parents=True, exist_ok=False)
        (folder/f'{CASE}_0000.rad').write_bytes(data)
        (folder/f'{CASE}_0001.rad').write_bytes(engine(dt).encode('ascii'))
        np.savez(folder/'mesh.npz', **model)
        start = native.execute(folder, 'starter_win64.exe', ['-i', f'{CASE}_0000.rad', '-np', '1'], 'starter.log')
        native.verify_starter(folder, CASE)
        engine_args = ['-i', f'{CASE}_0001.rad', '-norst']
        if args.engine_threads > 1:
            engine_args.extend(['-nt', str(args.engine_threads)])
        solve = native.execute(folder, 'engine_win64.exe', engine_args, 'engine.log', timeout=args.engine_timeout)
        timings = dict(starter_seconds=start, engine_seconds=solve, engine_threads_requested=args.engine_threads)
        (folder/'timings.json').write_text(json.dumps(timings)+'\n', encoding='utf-8')
    if export(folder, model, dt, timings, native.verify_starter(folder, CASE))['status'] != 'solved':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
