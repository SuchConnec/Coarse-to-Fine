from __future__ import annotations
from pathlib import Path
import numpy as np

def nested_q4_map(fine_n: int, coarse_n: int, bodies: int = 2):
    if fine_n % coarse_n:
        raise ValueError("fine_n must be divisible by coarse_n")
    ratio = fine_n // coarse_n
    fine_per_body = (fine_n + 1) ** 2
    coarse_per_body = (coarse_n + 1) ** 2
    indices = np.empty((bodies * fine_per_body, 4), dtype=np.int32)
    weights = np.empty_like(indices, dtype=np.float64)
    for body in range(bodies):
        for row in range(fine_n + 1):
            coarse_row = min(row // ratio, coarse_n - 1)
            eta = (row - coarse_row * ratio) / ratio
            for column in range(fine_n + 1):
                coarse_column = min(column // ratio, coarse_n - 1)
                xi = (column - coarse_column * ratio) / ratio
                fine = body * fine_per_body + row * (fine_n + 1) + column
                base = body * coarse_per_body
                lower_left = base + coarse_row * (coarse_n + 1) + coarse_column
                indices[fine] = [lower_left, lower_left + 1,
                                 lower_left + coarse_n + 1,
                                 lower_left + coarse_n + 2]
                weights[fine] = [(1 - xi) * (1 - eta), xi * (1 - eta),
                                 (1 - xi) * eta, xi * eta]
    return indices, weights


def write_map(path: Path, coordinates: np.ndarray, indices: np.ndarray,
              weights: np.ndarray, sample_dt: float) -> None:
    if len(coordinates) != len(indices):
        raise ValueError("coordinate and projection sizes differ")
    coarse_count = int(indices.max()) + 1
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write(f"MASS_PROJECT_V1 {len(indices)} {coarse_count} {sample_dt:.17g}\n")
        for node, (xy, targets, shape) in enumerate(
                zip(coordinates, indices, weights), start=1):
            fields = [str(node), f"{xy[0]:.17g}", f"{xy[1]:.17g}"]
            for target, value in zip(targets, shape):
                fields += [str(int(target)), f"{value:.17g}"]
            stream.write(" ".join(fields) + "\n")
