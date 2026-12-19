"""Mesh-bound v142 input adapter: retain this mesh's master, close its slave FE perimeter."""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import json
import numpy as np


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read_mesh(path):
    nodes, parts, mode = {}, defaultdict(list), None
    for raw in Path(path).read_text(encoding='ascii').splitlines():
        s = raw.strip()
        if not s or s.startswith('#'):
            continue
        if s.startswith('/'):
            mode = 'node' if s == '/NODE' else int(s.split('/')[2]) if s.startswith('/SHELL/') else None
            continue
        if mode == 'node':
            v = s.split(); i = int(v[0])
            if i in nodes:
                raise ValueError('Duplicate FE node')
            nodes[i] = np.array([float(v[1]), float(v[2])])
        elif isinstance(mode, int):
            v = list(map(int, s.split()))
            if len(v) != 5 or len(set(v[1:])) != 4:
                raise ValueError('Only nondegenerate Q4 elements supported')
            parts[mode].append(v[1:])
    if not nodes or not parts or not np.isfinite(list(nodes.values())).all():
        raise ValueError('Invalid FE mesh')
    for cells in parts.values():
        for q in cells:
            if not set(q) <= nodes.keys():
                raise ValueError('Unknown connectivity node')
            p = np.array([nodes[i] for i in q])
            e = np.roll(p, -1, axis=0) - p
            if np.any(e[:, 0]*np.roll(e[:, 1], -1)-e[:, 1]*np.roll(e[:, 0], -1) <= 0):
                raise ValueError('Nonpositive initial Q4 corner')
    return nodes, dict(parts)


def perimeter(cells):
    directed = [(q[j], q[(j+1) % 4]) for q in cells for j in range(4)]
    counts = Counter(tuple(sorted(e)) for e in directed)
    if max(counts.values()) > 2:
        raise ValueError('Nonmanifold FE mesh')
    outer = [e for e in directed if counts[tuple(sorted(e))] == 1]
    nxt = dict(outer)
    if len(nxt) != len(outer) or len({b for _, b in outer}) != len(outer):
        raise ValueError('Boundary is not one oriented cycle')
    start = min(nxt); cycle = [start]
    while len(cycle) <= len(outer):
        n = nxt[cycle[-1]]
        cycle.append(n)
        if n == start:
            break
        if n in cycle[:-1]:
            raise ValueError('Repeated node before closure')
    if len(cycle) != len(outer)+1 or cycle[-1] != start:
        raise ValueError('Multiple boundary components: unsupported')
    return cycle


def read_model(path):
    t = Path(path).read_text(encoding='ascii').split()
    if t[0] != 'OTTO_GPTS_V1':
        raise ValueError('Wrong model format')
    b, c, s, degree, k, order = map(int, t[1:7])
    if b != c or k != c+degree+1 or degree != 2 or order < 2:
        raise ValueError('Unsupported master formulation')
    if not np.isfinite(np.array(t[7:], dtype=float)).all():
        raise ValueError('Nonfinite contact input')
    offset = 10
    master = [(int(t[offset+3*i]), np.array(t[offset+3*i+1:offset+3*i+3], dtype=float)) for i in range(b)]
    offset += 3*b
    projection = np.array(t[offset:offset+b*c], dtype=float).reshape(b, c)
    offset += b*c+k+c+2*c
    slave = [(int(t[offset+3*i]), np.array(t[offset+3*i+1:offset+3*i+3], dtype=float)) for i in range(s)]
    if len(t) != offset+3*s+2*order:
        raise ValueError('Unexpected token count')
    return dict(tokens=t, b=b, c=c, s=s, degree=degree, k=k, order=order,
                slave_offset=offset, master=master, slave=slave, projection=projection)


def validate(mesh_path, model_path, require_closed=False):
    nodes, parts = read_mesh(mesh_path)
    m = read_model(model_path)
    body_nodes = {p: set(i for q in qs for i in q) for p, qs in parts.items()}
    part_roles = []
    max_reference_error = 0.
    for role in ('master', 'slave'):
        group = m[role]; ids = [i for i, _ in group]
        if not set(ids) <= nodes.keys():
            raise ValueError('Contact IDs not in this FE mesh')
        error = max(float(np.max(np.abs(x-nodes[i]))) for i, x in group)
        if error > 1e-10:
            raise ValueError(f'{role} reference coordinates mismatch this FE mesh: {error}')
        max_reference_error = max(max_reference_error, error)
        owners = [p for p, s in body_nodes.items() if set(ids) <= s]
        if len(owners) != 1:
            raise ValueError('Ambiguous body ownership')
        p = owners[0]; part_roles.append(p)
        cycle = perimeter(parts[p]); edges = {tuple(sorted(e)) for e in zip(cycle[:-1], cycle[1:])}
        group_edges = [tuple(sorted(e)) for e in zip(ids[:-1], ids[1:])]
        if not set(group_edges) <= edges or len(set(group_edges)) != len(group_edges):
            raise ValueError('Contact sequence is not a sequence of real FE exterior edges')
        if role == 'slave' and require_closed:
            if ids[0] != ids[-1] or len(set(ids[:-1])) != len(ids)-1 or set(group_edges) != edges:
                raise ValueError('Incomplete or duplicate slave boundary')
    if part_roles[0] == part_roles[1]:
        raise ValueError('Master and slave belong to the same body')
    if np.linalg.matrix_rank(m['projection']) != m['c']:
        raise ValueError('Singular master projection')
    return dict(mesh_sha256=sha(mesh_path), model_sha256=sha(model_path), mesh_nodes=len(nodes),
                elements=sum(map(len, parts.values())), master_part=part_roles[0], slave_part=part_roles[1],
                master_nodes=m['b'], master_controls=m['c'], slave_entries=m['s'],
                slave_edges=m['s']-1, gauss_per_edge=m['order'], quadrature_points=(m['s']-1)*m['order'],
                max_reference_coordinate_error_m=max_reference_error, complete_slave_checked=require_closed,
                penalty_values=list(map(float, m['tokens'][7:10])))


def expand(mesh_path, source_model, destination):
    audit = validate(mesh_path, source_model)
    nodes, parts = read_mesh(mesh_path); m = read_model(source_model)
    cycle = perimeter(parts[audit['slave_part']])
    t = m['tokens']; head = t[:m['slave_offset']]; head[3] = str(len(cycle))
    # Preserve this mesh's master mapping, reference controls, pressure and integration order.
    body = [str(v) for i in cycle for v in (i, format(nodes[i][0], '.17g'), format(nodes[i][1], '.17g'))]
    tail = t[m['slave_offset']+3*m['s']:]
    out = Path(destination)
    if out.exists():
        raise FileExistsError(out)
    out.write_text(' '.join(head)+'\n'+'\n'.join(' '.join(body[j:j+3]) for j in range(0, len(body), 3))+'\n'+' '.join(tail)+'\n', encoding='ascii')
    result = validate(mesh_path, out, require_closed=True)
    result.update(source_model=str(source_model), source_model_sha256=sha(source_model),
                  source_slave_edges=m['s']-1, master_data_unchanged=True,
                  contact_representation_mesh_dependent=True)
    return result


def diagnostic_mesh(mesh_path, destination):
    nodes, parts = read_mesh(mesh_path)
    cells = [q for qs in parts.values() for q in qs]
    focus = sorted(nodes)[:min(8, len(nodes))]
    Path(destination).write_text(f'{len(focus)} {len(cells)}\n'+' '.join(map(str, focus))+'\n'+
                                '\n'.join(' '.join(map(str, q)) for q in cells)+'\n', encoding='ascii')
