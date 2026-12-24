"""Export 58--74 ms 20 us forefoot node geometry, plate pose and contact diagnostics.

Covers the two C52/F16 angle-holdout cases (18.25, 19.75 deg) and two lanes:
  fine         : 26,624-element F16 reference (PADTHRT01 TFILE = 20 us)
  reference_pd : 52-element nominal GP correction + reference PD (TFILE = 0.2 us)

Self-contained (only numpy). PADTHRT01 parsing follows
compliant_insertion_r01/native_history.py; gap/velocity/plate definitions follow
dual_pad_landing_r01/contact_diag.py (output/padthr_force_cause_20261215_r01)
and dual_pad_landing_r01/run.py; force packets follow threshold_replay.py.

Usage:
  python export_geometry_58_74ms.py --root <c52_gp_angle_holdout_20261129_r01> \
      --angle 18.25 --lane fine --out <output_dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
from export_forces_100us import EDGES, FORCE_DT, channels, history

T0, T1 = 0.058, 0.074
FRAME_DT = 20e-6
FRAMES = np.arange(round(T0 / FRAME_DT), round(T1 / FRAME_DT) + 1)
TIMES = FRAMES * FRAME_DT  # 801 frames, 58.000 .. 74.000 ms
PLATE_LOCAL = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [.160/2, .004/2]
GAP_CAP_M = 10e-6  # TYPE24 gap cap from threshold.py:type24_card()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def frame_indices(time: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Verify that selected native T01 rows fall on the nominal 20 us frame clock."""
    if rows[-1] >= len(time):
        raise ValueError('Native history ends before 74 ms')
    for wanted, actual in zip(TIMES, rows):
        if abs(time[actual] - wanted) > 2e-6:
            raise ValueError(f'Native time grid does not match 20 us frame {wanted * 1e3:.3f} ms')
    return rows


def build(root: Path, angle: float, lane: str, out: Path):
    tag = f'a{angle:.2f}'.replace('.', 'p')
    fine_sub = 'a18p25' if angle == 18.25 else 'a19p75_serial'
    folder = (root / 'references' / fine_sub) if lane == 'fine' else (root / tag / 'reference_pd')
    model = dict(np.load(folder / 'model.npz', allow_pickle=False))
    if float(model['tilt_deg']) != angle:
        raise ValueError('Model tilt does not match the requested angle')
    expected = 26624 if lane == 'fine' else 52
    if len(model['quad']) != expected:
        raise ValueError('Unexpected mesh refinement for the lane')
    t01 = folder / 'PADTHRT01'
    time, _, groups = history(t01, preload=(lane == 'fine'))
    # F16 T01 saves every 20 us; C52 T01 saves every native step (4e-7 s), 50 rows per frame.
    rows = FRAMES if lane == 'fine' else FRAMES * 50
    frame_indices(time, rows)

    node_group = groups[4]
    ids = np.asarray(node_group['entity_ids'], dtype=int)
    codes = node_group['codes']
    if ids[0] != 1 or ids[-1] != len(model['initial_m']):
        raise ValueError('Unexpected nodal group in T01')
    channel_idx = [codes.index(c) for c in (1, 2, 4, 5)]
    native = np.asarray(node_group['data'][rows][:, :, channel_idx], dtype=float)
    node_xy = model['initial_m'][None] + native[..., :2]
    node_vxy = native[..., 2:]

    cand = np.asarray(model['fore_contact_nodes'], dtype=int)
    cand_xy = node_xy[:, cand, :]
    cand_vxy = node_vxy[:, cand, :]
    terrain = model['ground_profile_m']
    ground_x, ground_y = terrain.T
    slope = np.diff(ground_y) / np.diff(ground_x)
    facet = np.clip(np.searchsorted(ground_x, cand_xy[..., 0], side='right') - 1,
                    0, len(slope) - 1)
    grade = slope[facet]
    norm = np.hypot(1., grade)
    gap_um = 1e6 * (cand_xy[..., 1] - np.interp(cand_xy[..., 0], ground_x, ground_y))
    penetration_um = np.maximum(0., -gap_um)
    vn_mm_s = 1e3 * (cand_vxy[..., 1] - grade * cand_vxy[..., 0]) / norm
    vt_mm_s = 1e3 * (cand_vxy[..., 0] + grade * cand_vxy[..., 1]) / norm
    activation = (gap_um <= GAP_CAP_M * 1e6).astype(np.int8)

    # Continuous exposed polyline edge clearance (TYPE24 acts on edges, so nodes
    # can remain >10 um above the terrain while the facet between them penetrates).
    grid = model['grid'][1]
    path = np.r_[grid[:0:-1, 0], grid[0], grid[1:, -1]]
    sample = node_xy[:, path, :]
    min_edge_gap_um = np.full(len(TIMES), np.inf)
    for lo in range(0, len(TIMES), 64):
        chunk = sample[lo:lo + 64]
        local_min = np.full(len(chunk), np.inf)
        for k in range(len(path) - 1):
            a, b = chunk[:, k], chunk[:, k + 1]
            dx = b[:, 0] - a[:, 0]
            step = np.divide(ground_x[None, :] - a[:, 0, None], dx[:, None],
                             out=np.full((len(chunk), len(ground_x)), np.nan),
                             where=np.abs(dx[:, None]) > 1e-14)
            z = a[:, 1, None] + step * (b[:, 1] - a[:, 1])[:, None] - ground_y[None, :]
            local_min = np.minimum(local_min,
                                   np.min(np.where((step >= 0.) & (step <= 1.), z, np.inf), axis=1))
        min_edge_gap_um[lo:lo + 64] = 1e6 * local_min
    edge_penetration_um = np.maximum(0., -min_edge_gap_um)
    contact_active = (min_edge_gap_um <= GAP_CAP_M * 1e6).astype(np.int8)

    master = int(model['master'])
    top = model['top']
    lever = node_xy[:, top[-1]] - node_xy[:, top[0]]
    angle_rad = np.arctan2(lever[:, 1], lever[:, 0])
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    rotations = np.stack((c, s, -s, c), axis=-1).reshape(-1, 2, 2)
    plate_corners = np.einsum('tij,kj->tik', rotations, PLATE_LOCAL).transpose(0, 2, 1) + node_xy[:, master, None, :]

    # Interface-level contact forces at 100 us bins for the same 58--74 ms window.
    impulse = np.zeros((len(time), 2, 2))
    impulse[:, 0, 1] = -channels(groups[3], [2], [1])[:, 0, 0]
    impulse[:, 1] = -channels(groups[5], [1, 2], [2])[:, 0]
    impulse -= impulse[:1]
    values = np.stack([np.interp(EDGES, time, c)
                       for c in impulse.reshape(len(time), 4).T], axis=1)
    force = (np.diff(values, axis=0) / np.diff(EDGES)[:, None]).reshape(-1, 2, 2)
    k0, k1 = round(T0 / FORCE_DT), round(T1 / FORCE_DT)
    heel_fy = force[k0:k1, 0, 1]
    forefoot_fy = force[k0:k1, 1, 1]
    heel_fx = force[k0:k1, 0, 0]
    forefoot_fx = force[k0:k1, 1, 0]
    # Solver-side activation proxy: sustained forefoot contact >= 2 N (THRESHOLD_N
    # from threshold_contact_phases.py) on the 100 us interface force bins.
    forefoot_active_100us = (forefoot_fy >= 2.).astype(np.int8)
    forefoot_active_20us = np.r_[np.repeat(forefoot_active_100us, 5), forefoot_active_100us[-1]]

    payload = dict(
        time_s=TIMES,
        frame_dt_s=np.array(FRAME_DT),
        node_ids=(cand + 1).astype(np.int64),
        node_xy_m=cand_xy,
        node_vxy_m_s=cand_vxy,
        gap_um=gap_um,
        penetration_um=penetration_um,
        activation=activation,
        min_node_gap_um=gap_um.min(axis=1),
        min_edge_gap_um=min_edge_gap_um,
        edge_penetration_um=edge_penetration_um,
        contact_active=contact_active,
        vn_mm_s=vn_mm_s,
        vt_mm_s=vt_mm_s,
        plate_master_xy_m=node_xy[:, master, :],
        plate_master_vxy_m_s=node_vxy[:, master, :],
        plate_angle_deg=np.rad2deg(angle_rad),
        plate_corners_xy_m=plate_corners,
        force_edges_ms=EDGES[k0:k1 + 1] * 1e3,
        heel_fy_N=heel_fy,
        forefoot_fy_N=forefoot_fy,
        heel_fx_N=heel_fx,
        forefoot_fx_N=forefoot_fx,
        forefoot_active_100us=forefoot_active_100us,
        forefoot_active_20us=forefoot_active_20us,
        ground_profile_m=terrain,
    )

    if lane == 'reference_pd':
        free = np.setdiff1d(np.arange(master), model['top'])
        trace = np.memmap(folder / 'pd_applied.f64', dtype='<f8', mode='r',
                          shape=(185000, 6 + 2 * len(free)))
        # 20 us frame = 50 native steps; trace row 0 is cycle 1.
        pd_rows = FRAMES * 50 - 1
        payload['pd_node_ids'] = (free + 1).astype(np.int64)
        payload['pd_node_fx_N'] = trace[pd_rows, 6::2].copy()
        payload['pd_node_fy_N'] = trace[pd_rows, 7::2].copy()
        del trace

    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f'{lane}_geometry.npz', **payload)
    receipt = dict(
        angle_deg=angle, lane=lane, source=str(folder),
        t01_sha256=sha256(t01), model_sha256=sha256(folder / 'model.npz'),
        frames=len(TIMES), frame_dt_us=FRAME_DT * 1e6,
        interval_ms=[T0 * 1e3, T1 * 1e3],
        candidate_nodes=len(cand),
        force_bins=len(heel_fy),
        gap_cap_um=GAP_CAP_M * 1e6,
        sign='positive upward in global Y; penetration_um = max(0, -gap_um)',
        velocity_note='native saved VX/VY at 20 us T01 stamps (half-step clock convention applies)',
        native_interface_force_note='TYPE24/T01 records interface resultant FNX/FNY, not per-node contact force',
        arrays={key: list(value.shape) for key, value in payload.items()},
    )
    (out / f'{lane}_geometry_receipt.json').write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'{tag}/{lane}: {len(TIMES)} frames x {len(cand)} nodes -> {out / f"{lane}_geometry.npz"}')
    print(f'  min node gap_um={gap_um.min():.4f}, min edge gap_um={min_edge_gap_um.min():.4f}, '
          f'max edge penetration_um={edge_penetration_um.max():.4f}, '
          f'active frames={int(contact_active.sum())}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--angle', type=float, required=True, choices=(18.25, 19.75))
    ap.add_argument('--lane', required=True, choices=('fine', 'reference_pd'))
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    build(args.root, args.angle, args.lane, args.out)


if __name__ == '__main__':
    main()
