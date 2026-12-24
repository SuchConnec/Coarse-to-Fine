"""Nested thickness meshes for the two solid pads."""

import argparse
from pathlib import Path
import numpy as np

import threshold_replay as replay


DT, END = .4e-6, .074


def mesh(angle, count, *, wide_angle=False):
    model = replay.threshold.build_model(tilt_deg=angle, wide_angle=wide_angle)
    if count == 104:
        return model
    if count != 52:
        raise ValueError('Expected 52 or 104 pad elements')
    old_nodes = model['grid'][:, ::2].ravel()
    grid = np.arange(len(old_nodes)).reshape(2, 3, 14)
    master = len(old_nodes)
    vertices = np.r_[old_nodes, int(model['master'])]
    quad = np.stack((grid[:, :-1, :-1], grid[:, :-1, 1:], grid[:, 1:, 1:], grid[:, 1:, :-1]), axis=-1)
    contact = [np.unique(np.r_[g[0], g[:-1, 0], g[:-1, -1]]) for g in grid]
    result = dict(model, initial_m=model['initial_m'][vertices], local_m=model['local_m'][vertices],
                  grid=grid, quad=quad.reshape(-1, 4), pad_id=np.repeat([0, 1], 26),
                  master=master, top=grid[:, -1, :].ravel(), bottom=grid[:, 0, :],
                  heel_contact_nodes=contact[0], fore_contact_nodes=contact[1],
                  terrain_node_ids=np.arange(master+2, master+2+len(model['terrain_xyz_m'])))
    np.testing.assert_allclose(replay.BASE.cell_mass(result).sum(), replay.BASE.cell_mass(model).sum(),
                               rtol=1e-13, atol=0.)
    np.testing.assert_array_equal(result['initial_m'][grid[:, 0]], model['initial_m'][model['bottom']])
    return result


def configure(angle, count, *, end=END, wide_angle=False):
    model = mesh(angle, count, wide_angle=wide_angle)
    if not all(replay.threshold.geometry_checks(model)['checks'].values()):
        raise ValueError('Coarse initial geometry did not pass the native preflight')
    replay.configure_case(angle, end, DT, coarse_model=model)
    return model


def run_raw(folder, angle, count, *, end=END, wide_angle=False):
    model = configure(angle, count, end=end, wide_angle=wide_angle)
    deck = replay.threshold.build_starter(model)
    replay.start(folder, model, 'active_sampling_raw', lambda path: path.write_text(
        deck, encoding='ascii', newline='\n'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--angle', type=float, default=18.)
    parser.add_argument('--elements', type=int, choices=(52, 104), default=52)
    args = parser.parse_args()
    run_raw(args.folder, args.angle, args.elements)
