"""Portable v150-v153 input preparation; never launches an FEM executable.

    from parameterized_inputs import prepare_case
    folder = prepare_case(plan['records']['NC001'], 6, 'physical/NC001/n6')

Requires Python >=3.10, NumPy and SciPy. Ship this file together with
_parameterized_core/. See PARAMETERIZED_INPUTS.md for the record contract.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import json
import math
import numbers
import re
import uuid

if __package__:
    from ._parameterized_core import smooth_geometry, square_geometry
    from ._parameterized_core import mesh_adapter144 as adapter
    from ._parameterized_core.io import read, write
else:
    from _parameterized_core import smooth_geometry, square_geometry
    from _parameterized_core import mesh_adapter144 as adapter
    from _parameterized_core.io import read, write

INPUT_FILES = (
    'CONTACT_0000.rad', 'CONTACT_0001.rad', 'otto_gpts.dat', 'otto_gpts.on',
    'mass_project.dat', 'mass_project.on', 'diagnostic_mesh.dat', 'coverage_boundary.dat',
)
PREPARATION_VERSION = 'parameterized-inputs-v03-1'
END_S = .0024


def _validated_record(record, n):
    if isinstance(n, bool) or not isinstance(n, numbers.Integral) or n not in (6, 120):
        raise ValueError('n must be the integer 6 or 120')
    if not isinstance(record, Mapping):
        raise TypeError('record must be a parameter mapping from the batch plan')
    # Preserve optional split/provenance fields, without holding caller-owned lists.
    row = json.loads(json.dumps(dict(record), allow_nan=False))
    required = ('id', 'pair', 'axis_ratios', 'initial_angles_deg', 'offset_m',
                'radius_m', 'relative_speed_m_s', 'initial_surface_gap_m', 'friction')
    missing = [key for key in required if key not in row]
    if missing:
        raise ValueError('Missing record fields: '+', '.join(missing))
    if not isinstance(row['id'], str) or not re.fullmatch(r'[A-Za-z0-9_.-]+', row['id']):
        raise ValueError('id must be a nonempty ASCII case identifier')
    if row['pair'] not in ('CC', 'CQ', 'EQ', 'QQ'):
        raise ValueError('Supported pairs: CC, CQ, EQ, QQ')
    for key in ('axis_ratios', 'initial_angles_deg'):
        if not isinstance(row[key], list) or len(row[key]) != 2:
            raise ValueError(key+' must contain two numbers')
    values = row['axis_ratios']+row['initial_angles_deg']+[row[k] for k in required[4:]]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError('Geometry parameters must be finite real numbers')
    if min(row['axis_ratios']) <= 0:
        raise ValueError('axis_ratios must be positive')
    fixed = dict(radius_m=.08, relative_speed_m_s=80., initial_surface_gap_m=.005, friction=0.)
    if any(row[k] != v for k, v in fixed.items()):
        raise ValueError('Frozen parameter family requires radius=.08, speed=80, gap=.005, friction=0')
    if row['pair'] in ('CQ', 'EQ', 'QQ'):
        square_bodies = (0, 1) if row['pair'] == 'QQ' else (1,)
        if any(row['axis_ratios'][b] != 1. or row['initial_angles_deg'][b] != 0. for b in square_bodies):
            raise ValueError('Flat-face construction requires axis-aligned, unscaled squares')
        if row['pair'] == 'CQ' and row['axis_ratios'][0] != 1.:
            raise ValueError('CQ requires a circle; use EQ for an ellipse')
    return row, int(n)


def _generator_binding():
    here = Path(__file__).resolve().parent
    files = [Path(__file__).resolve()]
    files += sorted((here/'_parameterized_core').glob('*.py'))
    files += [here/'_parameterized_core/source_provenance.json']
    return {p.relative_to(here).as_posix(): adapter.sha(p) for p in files}


def prepare_case(record, n, destination) -> Path:
    """Build this record's n6 or n120 mesh/contact inputs and return its folder.

    The destination must be absent/empty or have a valid matching receipt from
    this module. Matching calls verify all hashes and return without rewriting.
    A started/completed solve or an unbound nonempty folder is never overwritten.
    Each call stages independently in the destination's parent; failed staging
    folders are retained for diagnosis. No original dataset is read at runtime.
    """
    row, n = _validated_record(record, n)
    folder = Path(destination).expanduser().resolve()
    signature = dict(record=row, n=n, end_s=END_S,
                     mechanism='v142-closed-slave-reference-measure', protocol='v145-r03-advisory')
    binding = _generator_binding()
    receipt = folder/'repaired_input.json'
    if receipt.exists():
        saved = read(receipt)
        if (saved.get('preparation_version') != PREPARATION_VERSION
                or saved.get('signature') != signature or saved.get('generator_files') != binding):
            raise ValueError('Existing input signature or generator binding changed')
        expected = set(INPUT_FILES+('case.json',))
        if set(saved.get('files', {})) != expected:
            raise ValueError('Incomplete prepared input manifest')
        for name, checksum in saved['files'].items():
            if adapter.sha(folder/name) != checksum:
                raise ValueError('Prepared input checksum changed: '+name)
        return folder
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise FileExistsError('Destination must be empty or have a matching preparation receipt: '+str(folder))
    folder.parent.mkdir(parents=True, exist_ok=True)
    stage = folder.parent/('.'+folder.name+'.prepare-'+uuid.uuid4().hex)
    stage.mkdir()
    geometry = smooth_geometry if row['pair'] == 'CC' else square_geometry
    geometry.prepare(row, n, stage, END_S)
    open_model = stage/'otto_gpts.open.dat'
    (stage/'otto_gpts.dat').rename(open_model)
    adaptation = adapter.expand(stage/'CONTACT_0000.rad', open_model, stage/'otto_gpts.dat')
    adaptation['source_model'] = 'generated open patch on the same mesh'
    open_model.unlink()
    (stage/'generation.json').unlink()
    adapter.diagnostic_mesh(stage/'CONTACT_0000.rad', stage/'diagnostic_mesh.dat')
    _, parts = adapter.read_mesh(stage/'CONTACT_0000.rad')
    master = adapter.perimeter(parts[adaptation['master_part']])[:-1]
    slave = adapter.perimeter(parts[adaptation['slave_part']])[:-1]
    (stage/'coverage_boundary.dat').write_text(
        f'{len(master)} {len(slave)}\n'+' '.join(map(str, master))+'\n'
        +' '.join(map(str, slave))+'\n', encoding='ascii', newline='\n')
    # Canonical Linux line endings also make Windows dry-run outputs portable.
    for name in INPUT_FILES+('case.json',):
        path = stage/name
        path.write_bytes(path.read_bytes().replace(b'\r\n', b'\n'))
    audit = adapter.validate(stage/'CONTACT_0000.rad', stage/'otto_gpts.dat', True)
    model = adapter.read_model(stage/'otto_gpts.dat')
    if model['order'] != 8 or audit['penalty_values'] != [.001, 1e8, .01]:
        raise RuntimeError('Unexpected pressure or quadrature definition')
    if audit['mesh_nodes'] != 2*(n+1)**2 or audit['slave_edges'] != 4*n:
        raise RuntimeError('Mesh-bound contact dimensions are inconsistent')
    adaptation.update(mesh_sha256=audit['mesh_sha256'], model_sha256=audit['model_sha256'])
    write(stage/'repaired_input.json', dict(preparation_version=PREPARATION_VERSION,
          signature=signature, adaptation=adaptation, validation=audit,
          generator_files=binding,
          source_provenance='_parameterized_core/source_provenance.json',
          files={name: adapter.sha(stage/name) for name in INPUT_FILES+('case.json',)}))
    # Only an empty destination is removed; an independently populated one fails.
    if folder.exists():
        folder.rmdir()
    stage.rename(folder)
    return folder
