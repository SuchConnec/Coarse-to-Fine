"""Regenerate the C52 / F16 PADTHR Starter deck (contact card) from model.npz.

Self-contained: only numpy is required. Reproduces the exact /INTER/TYPE24/2
and /SURF/SEG/990 contact card used by the 18.25 and 19.75 degree C52/F16
angle-holdout cases (byte-for-byte identical to the archived PADTHR_0000.rad).

Deck generation follows dual_pad_landing_r01/run.py and threshold.py:

Usage:
  python generate_contact_card.py --model <C52_model.npz|F16_model.npz> \
      --out PADTHR_0000.rad
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

CASE = 'PADTHR'
RHO, SHEAR, NU = 1020., 427063.873, .49
WIDTH, HEIGHT, RADIUS, DEPTH = .040, .015, .006, .050
CENTERS = (-.045, .045)
PLATE_MASS, PLATE_LENGTH, PLATE_HEIGHT = 2., .160, .004
GRAVITY, SPEED, GAP = 9.81, .20, .0005
LABELS = ('Heel', 'Forefoot')
PLATE_LOCAL = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [PLATE_LENGTH/2, PLATE_HEIGHT/2]
GROUND_RHO, GROUND_E, GROUND_NU, GROUND_THICKNESS = 1000., 100e6, .3, DEPTH
GROUND_HALF_WIDTH = .05


def fields(*values, width=10):
    return ''.join(f'{value!s:>{width}}' for value in values)


def numbers(*values):
    return fields(*(f'{value:.12E}' for value in values), width=20)


def group(identifier, name, node_ids):
    ids = np.asarray(node_ids, dtype=int) + 1
    return [f'/GRNOD/NODE/{identifier}', name,
            *(fields(*ids[i:i + 10]) for i in range(0, len(ids), 10))]


def base_starter(model):
    """Verbatim from dual_pad_landing_r01/run.py:starter()."""
    coords, master = model['initial_m'], int(model['master'])
    free = np.setdiff1d(np.arange(master), model['top'])
    deck = ['#RADIOSS STARTER', '/BEGIN', 'DUALPAD', fields(2023, 0),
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
        deck += [fields(i + 1, *(model['quad'][i] + 1))
                 for i in np.flatnonzero(model['pad_id'] == pad)]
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


def type24_card(gap_m=1e-5, stiffness_scale=1.):
    """Verbatim from dual_pad_landing_r01/threshold.py:type24_card()."""
    if not 0. < gap_m <= 20e-6 or not stiffness_scale > 0.:
        raise ValueError('Require a positive gap cap <=20 um and positive stiffness scale')
    return ["/INTER/TYPE24/2", "Forefoot against fixed terrain",
            fields(0, 990, 1000, 0, 0, 3, 0, 1000, 0, 0),
            fields(202, "", "", 1000) + numbers(0., gap_m, gap_m),
            numbers(0., 0.) + fields(0, 1000) + numbers(0., 0.),
            numbers(stiffness_scale, 0.) + " "*20 + numbers(0., 0.),
            "       000" + " "*20 + fields(1000) + numbers(.05) + " "*20 + numbers(0.),
            fields(0, 0) + numbers(0.) + fields("", 0) + numbers(0.) + fields("", 0)]


def _blocks(deck):
    lines = deck.splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith('/')]
    prefix = lines[:starts[0]]
    return prefix, [lines[a:b] for a, b in zip(starts, starts[1:] + [len(lines)])]


def build_starter(model, gap_m=1e-5, stiffness_scale=1.):
    """Verbatim from dual_pad_landing_r01/threshold.py:build_starter()."""
    prefix, blocks = _blocks(base_starter(model))
    out = prefix[:]
    for block in blocks:
        key = block[0]
        if key in ("/RWALL/PLANE/2", "/END"):
            continue
        if key == "/BEGIN":
            block = block.copy(); block[1] = CASE
        elif key == "/TITLE":
            tilt_deg = float(model.get("tilt_deg", 1.25))
            block = [key, f"Dual-pad shallow rounded threshold, {tilt_deg:g} degree free landing"]
        elif key == "/TH/PART/1":
            block = block.copy(); block[-1] = fields(1, 2, 3)
        elif key == "/TH/RWALL/3":
            block = [key, "Heel cumulative wall impulse", fields("FNY"), fields(1)]
        out.extend(block)
    xyz, ids, faces = (model[k] for k in ("terrain_xyz_m", "terrain_node_ids", "terrain_quads"))
    out += ["/MAT/ELAST/2", "Fixed elastic support for terrain contact stiffness",
            numbers(GROUND_RHO, 0.), numbers(GROUND_E, GROUND_NU),
            "/PROP/SHELL/2", "Fixed terrain shell; depth sets numerical contact stiffness",
            fields(12, 0, 3, 0, 0), fields(.01, .01, .01, 0, 0),
            fields(0, 1, GROUND_THICKNESS, .833, 0, 0),
            "/PART/3", "Fully fixed terrain", fields(2, 2, 0), "/NODE"]
    out += [fields(int(i)) + numbers(*p) for i, p in zip(ids, xyz)]
    out += group(990, "Fixed terrain nodes", (ids - 1).tolist())
    out += ["/BCS/990", "Terrain fixed in all DOFs", "   111 111" + fields(0, 990),
            "/SURF/SEG/990", "Upward oriented fixed terrain"]
    out += [fields(990001 + i, *ids[q]) for i, q in enumerate(faces)]
    out += ["/SHELL/3"] + [fields(990001 + i, *ids[q]) for i, q in enumerate(faces)]
    out += type24_card(gap_m, stiffness_scale)
    out += ["/TH/INTER/5", "Forefoot main-side cumulative force and moment impulses",
            fields("FNX", "FNY", "FNZ", "MZ"), fields(2),
            "/TH/INTER/6", "Forefoot contact elastic and friction energies",
            fields("CE_ELAST", "CE_FRIC"), fields(2),
            "/TH/NODE/7", "Fixed terrain three-dimensional motion check",
            fields("DX", "DY", "DZ", "VX", "VY", "VZ")]
    out += [fields(int(i), 0) for i in ids] + ["/END", ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    with np.load(args.model, allow_pickle=False) as data:
        model = {key: data[key] for key in data.files}
    args.out.write_text(build_starter(model), encoding='ascii', newline='\n')
    print(f'Wrote {args.out} ({args.out.stat().st_size} bytes, '
          f'{len(model["quad"])} pad elements, tilt={float(model["tilt_deg"])} deg)')


if __name__ == '__main__':
    main()
