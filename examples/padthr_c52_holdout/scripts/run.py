"""Build, run and audit a two-pad planar landing in stock OpenRadioss."""

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
LEARNING = ROOT.parent / 'FEM/v016_learning'
sys.path.insert(0, str(LEARNING / 'thick_pad_gripper_r01'))
from run import RADIOSS, channels, corner_jacobians, execute, fields, history, node_history


CASE = 'DUALPAD'
RHO = 1020.
SHEAR = 427063.873  # Falope et al. Table B.6, compression fit with alpha = 2
NU = .49
WIDTH, HEIGHT, RADIUS, DEPTH = .040, .015, .006, .050
CENTERS = (-.045, .045)
PLATE_MASS, PLATE_LENGTH, PLATE_HEIGHT = 2., .160, .004
GRAVITY, SPEED, GAP = 9.81, .20, .0005
END, DT, HISTORY_DT, FORCE_DT = .060, 1e-6, 20e-6, 100e-6
LABELS = ('Heel', 'Forefoot')
PLATE_LOCAL = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [PLATE_LENGTH/2, PLATE_HEIGHT/2]


def numbers(*values):
    return fields(*(f'{value:.12E}' for value in values), width=20)


def group(identifier, name, node_ids):
    ids = np.asarray(node_ids, dtype=int) + 1
    return [f'/GRNOD/NODE/{identifier}', name, *(fields(*ids[i:i + 10]) for i in range(0, len(ids), 10))]


def mesh(refinement, tilt):
    radius_start = WIDTH / 2 - RADIUS
    x = np.r_[np.linspace(-WIDTH/2, -radius_start, 3*refinement, endpoint=False),
              np.linspace(-radius_start, radius_start, 7*refinement, endpoint=False),
              np.linspace(radius_start, WIDTH/2, 3*refinement + 1)]
    corner = np.maximum(0., np.abs(x) - radius_start)
    bottom = -PLATE_HEIGHT/2 - HEIGHT + RADIUS - np.sqrt(np.maximum(0., RADIUS**2 - corner**2))
    depth_coordinate = np.linspace(0., 1., 4*refinement + 1)[:, None]
    y = (1 - depth_coordinate) * bottom + depth_coordinate * (-PLATE_HEIGHT / 2)
    row_count, col_count = y.shape
    node_per_pad = y.size
    grids = np.arange(2*node_per_pad).reshape(2, row_count, col_count)
    quad = np.stack((grids[:, :-1, :-1], grids[:, :-1, 1:], grids[:, 1:, 1:], grids[:, 1:, :-1]), axis=-1)
    local = np.concatenate([np.stack((np.broadcast_to(x + center, y.shape), y), axis=-1).reshape(-1, 2)
                            for center in CENTERS] + [np.zeros((1, 2))])
    angle = np.deg2rad(tilt)
    rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    # Use the CAD minimum, independent of the discrete sampling of the arc.
    heel_min = (CENTERS[0] - radius_start)*np.sin(angle) + (-PLATE_HEIGHT/2 - HEIGHT + RADIUS)*np.cos(angle) - RADIUS
    coords = local @ rotation + [0., GAP - heel_min]
    return dict(initial_m=coords, grid=grids, quad=quad.reshape(-1, 4),
                pad_id=np.repeat([0, 1], (row_count - 1)*(col_count - 1)), master=len(coords) - 1,
                top=grids[:, -1, :].ravel(), bottom=grids[:, 0, :], local_m=local)


def starter(model):
    coords, master = model['initial_m'], model['master']
    free = np.setdiff1d(np.arange(master), model['top'])
    deck = ['#RADIOSS STARTER', '/BEGIN', CASE, fields(2023, 0),
            fields('kg', 'm', 's', width=20), fields('kg', 'm', 's', width=20),
            '/TITLE', 'Planar two-pad foot, free heel-first impact', '/IOFLAG', fields(1), '/SHFRA/V4',
            '/MAT/OGDEN/1', 'VytaFlex 30 quasi-static compression fit', numbers(RHO),
            numbers(NU, 0.) + fields(0, 0) + numbers(0.) + fields(0, 0),
            numbers(SHEAR, 0., 0., 0., 0.), '', numbers(2., 0., 0., 0., 0.), '',
            '/PROP/SHELL/1', 'Planar QBAT, effective out-of-plane width 50 mm', fields(12, 0, 30, 0, 0),
            fields(.01, .01, .01, 0, 0), fields(0, 1, DEPTH, .833, 0, 0), '/NODE',
            *(fields(i + 1) + numbers(x, y, 0.) for i, (x, y) in enumerate(coords))]
    for pad, label in enumerate(LABELS):
        part = pad + 1
        deck += [f'/PART/{part}', f'{label} solid pad', fields(1, 1, 0), f'/SHELL/{part}']
        deck += [fields(i + 1, *(model['quad'][i] + 1)) for i in np.flatnonzero(model['pad_id'] == pad)]
    for gid, label, nodes in ((101, 'Free section nodes', free), (102, 'Plate main node', [master]),
                              (103, 'Bonded pad upper faces', model['top']),
                              (104, 'Whole moving assembly', np.arange(len(coords)))):
        deck += group(gid, label, nodes)
    inertia = PLATE_MASS / 12 * np.array([DEPTH**2 + PLATE_HEIGHT**2,
                                         DEPTH**2 + PLATE_LENGTH**2,
                                         PLATE_LENGTH**2 + PLATE_HEIGHT**2])
    deck += ['/BCS/1', 'Restrict elastomer to the XY section', '   001 111' + fields(0, 101),
             '/BCS/2', 'Free XY translation and Z pitch', '   001 110' + fields(0, 102),
             '/RBODY/1', 'Equivalent rigid plate mass and inertia with bonded pad nodes',
             fields(master + 1, 0, 0, 3) + numbers(PLATE_MASS) + fields(103, 0, 3, 0),
             numbers(*inertia), numbers(0., 0., 0.), fields(0, 0),
             '/INIVEL/TRA/1', 'Uniform vertical approach', numbers(0., -SPEED, 0.) + fields(104, 0),
             '/GRAV/1', 'Downward gravity', fields(0, 'Y', 0, 0, 104, '') + numbers(1., -GRAVITY)]
    for pad, label in enumerate(LABELS):
        gid = 201 + pad
        # Include the exposed side surfaces in case the bulge rolls toward the floor.
        g = model['grid'][pad]
        contact_nodes = np.unique(np.r_[g[0], g[:-1, 0], g[:-1, -1]])
        deck += group(gid, f'{label} exposed contact nodes', contact_nodes)
        deck += [f'/RWALL/PLANE/{pad + 1}', f'{label} frictionless ground at Y=0', fields(0, 0, gid, 0),
                 numbers(0., 0., 0., 0.) + fields(0), numbers(0., 0., 0.), numbers(0., 1., 0.)]
    deck += ['/TH/PART/1', 'Pad energy and mass', fields('IE', 'KE', 'MASS', 'HE'), fields(1, 2),
             '/TH/RWALL/3', 'Separate cumulative normal wall impulses', fields('FNY'), fields(1, 2),
             '/TH/NODE/4', 'Native displacements and velocities', fields('DX', 'DY', 'VX', 'VY'),
             *(fields(i + 1, 0) for i in range(len(coords))), '/END', '']
    return '\n'.join(deck)


def engine(dt, end):
    return '\n'.join(['#RADIOSS ENGINE', f'/RUN/{CASE}/1', numbers(end + 3*HISTORY_DT),
                      '/VERS/2023', '/PRINT/5000', '/DT/NODA/STOP', numbers(.67, 1e-10) + fields(0),
                      '/DTIX', numbers(dt, dt), '/TFILE/4', numbers(HISTORY_DT), ''])


def write_json(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def cell_mass(model):
    points = model['initial_m'][model['quad']]
    next_points = np.roll(points, -1, axis=1)
    area = .5 * (points[:, :, 0]*next_points[:, :, 1] - points[:, :, 1]*next_points[:, :, 0]).sum(axis=1)
    mass = np.zeros(len(model['initial_m']))
    np.add.at(mass, model['quad'].ravel(), np.repeat(RHO * DEPTH * area / 4, 4))
    mass[model['master']] = PLATE_MASS
    return mass


def export(folder, model, dt, end, native_data=None):
    time, glob, groups = native_data if native_data is not None else history(folder / f'{CASE}T01')
    if time[-1] < end:
        raise RuntimeError(f'Native history ends at {time[-1]:.7f}s, before {end:.7f}s')
    coords, master = model['initial_m'], model['master']
    count = np.searchsorted(time, end + .5*HISTORY_DT)
    time, glob = time[:count], glob[:count].astype(float)
    state = node_history(groups[4], np.arange(1, len(coords) + 1))[:count].astype(float)
    nodes, velocity = coords + state[..., :2], state[..., 2:]
    vector = nodes[:, model['top'][-1]] - nodes[:, model['top'][0]]
    angle = np.arctan2(vector[:, 1], vector[:, 0])
    c, s = np.cos(angle), np.sin(angle)
    rotations = np.stack((c, s, -s, c), axis=-1).reshape(-1, 2, 2)
    plate = PLATE_LOCAL @ rotations + nodes[:, master, None]
    relative_bottom = nodes[:, model['bottom']] - nodes[:, master, None, None]
    local_y = -relative_bottom[..., 0]*s[:, None, None] + relative_bottom[..., 1]*c[:, None, None]
    compression = local_y - local_y[0]

    wall = channels(groups[3], [2], [1, 2])[:count, :, 0].astype(float)
    upward_impulse = -(wall - wall[0])
    edges = np.arange(round(end/FORCE_DT) + 1) * FORCE_DT
    edge_impulse = np.column_stack([np.interp(edges, time, w) for w in upward_impulse.T])
    force = np.diff(edge_impulse, axis=0) / np.diff(edges)[:, None]
    q = model['quad']
    j0 = corner_jacobians(coords, q)
    min_j = min(float((corner_jacobians(nodes[i:i + 48], q)/j0).min()) for i in range(0, len(time), 48))

    mass = cell_mass(model)
    weight_impulse = -mass.sum()*GRAVITY*time
    momentum_change = velocity[:, :, 1] @ mass - velocity[0, :, 1] @ mass
    momentum_error = momentum_change - (upward_impulse.sum(axis=1) + weight_impulse)
    momentum_scale = mass.sum() * SPEED
    gravity_work = -GRAVITY*(state[:, :, 1] @ mass)
    mechanical = glob[:, [0, 1, 7]].sum(axis=1)
    ledger = glob[:, [0, 1, 7, 9, 10, 11]].sum(axis=1) - glob[:, 8]
    impact_energy = .5*mass.sum()*SPEED**2
    wall_work = glob[:, 8] - glob[0, 8] - gravity_work
    rigid_error = np.abs(np.linalg.norm(nodes[:, model['top']] - nodes[:, master, None], axis=2)
                         - np.linalg.norm(coords[model['top']] - coords[master], axis=1)).max()
    penetration = max(0., -float(nodes[..., 1].min()))
    mass_error = float(abs(glob[0, 5] - mass.sum()))
    sampled = slice(None, None, 10)
    np.savez_compressed(folder / 'trajectory.npz', time_s=time[sampled], nodes_m=nodes[sampled, :master],
                        quad=q, pad_id=model['pad_id'], plate_m=plate[sampled], ground_y_m=0.,
                        force_time_s=.5*(edges[:-1] + edges[1:]), force_edges_s=edges,
                        heel_N=force[:, 0], fore_N=force[:, 1],
                        velocity_m_s=velocity[sampled, :master], plate_angle_deg=np.rad2deg(angle[sampled]),
                        max_pad_compression_m=compression[sampled].max(axis=-1), pad_grid=model['grid'],
                        initial_nodes_m=coords[:master], wall_impulse_ns=upward_impulse[sampled])
    relative_energy_residual = float(np.abs(ledger - ledger[0]).max()/impact_energy)
    stats = dict(samples=len(time), quads=len(q), expected_mass_kg=float(mass.sum()), native_mass_kg=float(glob[0, 5]),
                 max_native_mass_change_kg=float(np.ptp(glob[:, 5])), initial_kinetic_energy_j=float(mechanical[0]),
                 min_saved_corner_jacobian_ratio=min_j, max_ground_overlap_um=1e6*penetration,
                 max_plate_attachment_distance_error_m=float(rigid_error),
                 min_max_actual_dt_s=[float(glob[:, 6].min()), float(glob[:, 6].max())],
                 peak_100us_force_N=force.max(axis=0).tolist(), final_contact_impulse_Ns=edge_impulse[-1].tolist(),
                 max_pad_compression_mm=(1e3*compression.max(axis=(0, 2))).tolist(),
                 pad_initial_gap_mm=(1e3*nodes[0, model['bottom'], 1].min(axis=1)).tolist(),
                 min_max_pitch_deg=np.rad2deg([angle.min(), angle.max()]).tolist(),
                 final_gravity_work_j=float(gravity_work[-1]), final_native_external_work_j=float(glob[-1, 8] - glob[0, 8]),
                 estimated_final_wall_work_j=float(wall_work[-1]),
                 max_energy_ledger_residual_over_impact_energy=relative_energy_residual,
                 final_mechanical_change_less_gravity_j=float(mechanical[-1] - mechanical[0] - gravity_work[-1]),
                 max_momentum_residual_over_initial_momentum=float(np.abs(momentum_error).max()/momentum_scale),
                 final_momentum_residual_Ns=float(momentum_error[-1]))
    stats['checks'] = dict(positive_jacobian=min_j > 0., ground_overlap_below_5um=penetration < 5e-6,
                           rigid_bond_error_below_0p1um=bool(rigid_error < 1e-7),
                           native_mass_error_below_1mg=mass_error < 1e-6,
                           requested_time_step=bool(np.allclose(glob[:, 6], dt, rtol=.001, atol=0.)),
                           ledger_residual_below_2pct=relative_energy_residual < .02,
                           momentum_residual_below_2pct=stats['max_momentum_residual_over_initial_momentum'] < .02,
                           both_pads_activate=bool(np.all(force.max(axis=0) > 1.)))
    write_json(folder / 'audit.json', stats)
    return stats


def run(args):
    folder = ROOT / 'runs' / args.name
    folder.mkdir(parents=True, exist_ok=False)
    model = mesh(args.refine, args.tilt)
    starter_deck, engine_deck = [folder / f'{CASE}_{i:04d}.rad' for i in (0, 1)]
    starter_deck.write_text(starter(model), encoding='ascii', newline='\n')
    engine_deck.write_text(engine(args.dt, args.end), encoding='ascii', newline='\n')
    shutil.copyfile(__file__, folder / 'run_snapshot.py')
    receipt = dict(status='prepared', refinement=args.refine, tilt_deg=args.tilt, end_s=args.end, dt_s=args.dt,
                   quads=len(model['quad']), node_count=len(model['initial_m']), shear_pa=SHEAR, poisson=NU,
                   executable_dir=str(RADIOSS / 'exec'), source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write_json(folder / 'receipt.json', receipt)
    if args.prepare_only:
        return
    try:
        receipt['starter_wall_s'] = execute(folder, 'starter_win64.exe', ['-i', starter_deck.name, '-np', '1'], 'starter.log')
        listing = starter_deck.with_suffix('.out').read_text(errors='replace')
        if re.findall(r'(\d+) ERROR\(S\)', listing)[-1:] != ['0']:
            raise RuntimeError('Starter inputs did not pass')
        receipt['starter_warning_ids'] = sorted(set(re.findall(r'WARNING ID\s*:\s*(\d+)', listing)))
        receipt['status'] = 'running'
        write_json(folder / 'receipt.json', receipt)
        receipt['engine_wall_s'] = execute(folder, 'engine_win64.exe', ['-i', engine_deck.name], 'engine.log')
        listing = engine_deck.with_suffix('.out').read_text(errors='replace')
        if 'NORMAL TERMINATION' not in listing:
            raise RuntimeError('Engine did not terminate normally')
        stats = export(folder, model, args.dt, args.end)
        receipt['status'] = 'pilot_checks_passed' if all(stats['checks'].values()) else 'pilot_checks_flagged'
        print(json.dumps(stats, indent=2), flush=True)
    except BaseException as error:
        receipt.update(status='failed', error=str(error))
        raise
    finally:
        write_json(folder / 'receipt.json', receipt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--refine', type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument('--dt', type=float, default=DT)
    parser.add_argument('--end', type=float, default=END)
    parser.add_argument('--tilt', type=float, default=2.)
    parser.add_argument('--prepare-only', action='store_true')
    run(parser.parse_args())
