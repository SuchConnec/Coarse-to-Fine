from __future__ import annotations
from pathlib import Path
import numpy as np
from . import mesh
CAP=1e-7
RADIUS=.08
HALF_SIDE=RADIUS*np.sqrt(np.pi)/2

def body_xy(kind, n):
    u, v = np.meshgrid(np.linspace(-1, 1, n+1), np.linspace(-1, 1, n+1))
    if kind == 'circle':
        x, y = mesh.square_to_disk(u, v)
        return np.column_stack((x.ravel(), y.ravel()))*RADIUS
    if kind == 'square':
        return np.column_stack((u.ravel(), v.ravel()))*HALF_SIDE
    raise ValueError(kind)


def connectivity(n, offset=0):
    grid = np.arange((n+1)**2).reshape(n+1, n+1)+offset
    return np.column_stack((grid[:-1, :-1].ravel(), grid[:-1, 1:].ravel(),
                            grid[1:, 1:].ravel(), grid[1:, :-1].ravel()))


def quality(x, n):
    p = x[connectivity(n)]
    e = np.roll(p, -1, axis=1)-p
    cross = e[..., 0]*np.roll(e, -1, axis=1)[..., 1]-e[..., 1]*np.roll(e, -1, axis=1)[..., 0]
    area = .5*np.sum(p[..., 0]*np.roll(p[..., 1], -1, axis=1)-p[..., 1]*np.roll(p[..., 0], -1, axis=1), axis=1)
    if cross.min() <= 0 or area.min() <= 0:
        raise ValueError('Invalid Q4 mesh')
    return dict(min_area_m2=float(area.min()), min_corner_cross=float(cross.min()),
                area_m2=float(area.sum()), nodes=len(x), elements=n*n)
def rotation(angle_deg):
    a = np.deg2rad(angle_deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
def cards(text):
    result=[]
    for line in text.splitlines():
        if line.startswith('/') or not result:
            result.append([line])
        else:
            result[-1].append(line)
    return result


def coordinates(deck):
    block=next(c for c in cards(deck.read_text()) if c[0]=='/NODE')
    return np.array([[float(line[10:30]),float(line[30:50])] for line in block[1:] if line.strip() and not line.startswith('#')])
def deck(end,cap=CAP):
    return ('#RADIOSS ENGINE\n/DT/NODA/STOP\n0.67 1e-10 0\n/DTIX\n'
            f'{cap:.16e} {cap:.16e}\n/PRINT/-100/55\n/TFILE/4\n2e-6\n'
            f'/RUN/CONTACT/1\n{end:.16e}\n/VERS/2023\n')
def extended_master_indices(n: int) -> np.ndarray:
    if n % 6:
        raise ValueError("Mesh must preserve the frozen n6 material partition")
    extension = n // 6
    grid = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    return np.array(grid[0, n-extension:n+1].tolist()
                    + grid[1:, -1].tolist()
                    + grid[-1, n-1:n-extension-1:-1].tolist())
def write_model(path: Path, boundary_ids: np.ndarray, boundary_points: np.ndarray,
                projection: np.ndarray, curve, slave_ids: np.ndarray,
                slave_points: np.ndarray, transition: float,
                pressure_transition: float, thickness: float,
                quadrature_order: int) -> None:
    gauss, weights = np.polynomial.legendre.leggauss(quadrature_order)
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write(f"OTTO_GPTS_V1 {len(boundary_ids)} {projection.shape[1]} "
                     f"{len(slave_ids)} {curve.degree} {len(curve.knots)} "
                     f"{quadrature_order}\n")
        stream.write(f"{transition:.17g} {pressure_transition:.17g} {thickness:.17g}\n")
        for node, point in zip(boundary_ids, boundary_points):
            stream.write(f"{int(node)} {point[0]:.17g} {point[1]:.17g}\n")
        np.savetxt(stream, projection, fmt="%.17g")
        np.savetxt(stream, curve.knots[None, :], fmt="%.17g")
        np.savetxt(stream, curve.weights[None, :], fmt="%.17g")
        np.savetxt(stream, curve.control_points, fmt="%.17g")
        for node, point in zip(slave_ids, slave_points):
            stream.write(f"{int(node)} {point[0]:.17g} {point[1]:.17g}\n")
        for xi, weight in zip(gauss, weights):
            stream.write(f"{xi:.17g} {weight:.17g}\n")
