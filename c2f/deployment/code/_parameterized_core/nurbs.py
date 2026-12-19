from __future__ import annotations
from pathlib import Path
import numpy as np
from dataclasses import dataclass

def _find_span(n: int, degree: int, u: float, knots: np.ndarray) -> int:
    if u >= knots[n + 1]:
        return n
    if u <= knots[degree]:
        return degree
    low, high = degree, n + 1
    mid = (low + high) // 2
    while u < knots[mid] or u >= knots[mid + 1]:
        if u < knots[mid]:
            high = mid
        else:
            low = mid
        mid = (low + high) // 2
    return mid


def _basis_derivatives(span: int, u: float, degree: int, order: int,
                       knots: np.ndarray) -> np.ndarray:
    """Algorithm A2.3 from The NURBS Book, up to ``order`` derivatives."""
    order = min(order, degree)
    ndu = np.zeros((degree + 1, degree + 1), dtype=float)
    left = np.zeros(degree + 1, dtype=float)
    right = np.zeros(degree + 1, dtype=float)
    ndu[0, 0] = 1.0

    for j in range(1, degree + 1):
        left[j] = u - knots[span + 1 - j]
        right[j] = knots[span + j] - u
        saved = 0.0
        for r in range(j):
            ndu[j, r] = right[r + 1] + left[j - r]
            temp = ndu[r, j - 1] / ndu[j, r]
            ndu[r, j] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        ndu[j, j] = saved

    derivatives = np.zeros((order + 1, degree + 1), dtype=float)
    derivatives[0] = ndu[:, degree]
    work = np.zeros((2, degree + 1), dtype=float)
    for r in range(degree + 1):
        s1, s2 = 0, 1
        work[0, 0] = 1.0
        for k in range(1, order + 1):
            value = 0.0
            rk = r - k
            pk = degree - k
            if r >= k:
                work[s2, 0] = work[s1, 0] / ndu[pk + 1, rk]
                value = work[s2, 0] * ndu[rk, pk]
            j1 = 1 if rk >= -1 else -rk
            j2 = k - 1 if r - 1 <= pk else degree - r
            for j in range(j1, j2 + 1):
                work[s2, j] = ((work[s1, j] - work[s1, j - 1])
                               / ndu[pk + 1, rk + j])
                value += work[s2, j] * ndu[rk + j, pk]
            if r <= pk:
                work[s2, k] = -work[s1, k - 1] / ndu[pk + 1, r]
                value += work[s2, k] * ndu[r, pk]
            derivatives[k, r] = value
            s1, s2 = s2, s1

    factor = degree
    for k in range(1, order + 1):
        derivatives[k] *= factor
        factor *= degree - k
    return derivatives


@dataclass(frozen=True)
class NurbsCurve2D:
    degree: int
    knots: np.ndarray
    control_points: np.ndarray
    weights: np.ndarray
    periodic: bool = False

    def __post_init__(self) -> None:
        knots = np.asarray(self.knots, dtype=float)
        points = np.asarray(self.control_points, dtype=float)
        weights = np.asarray(self.weights, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("control_points must have shape [n, 2]")
        if weights.shape != (len(points),) or np.any(weights <= 0):
            raise ValueError("weights must be positive and match control_points")
        if len(knots) != len(points) + self.degree + 1:
            raise ValueError("invalid knot-vector length")
        if np.any(np.diff(knots) < 0):
            raise ValueError("knots must be nondecreasing")
        object.__setattr__(self, "knots", knots)
        object.__setattr__(self, "control_points", points)
        object.__setattr__(self, "weights", weights)

    @property
    def domain(self) -> tuple[float, float]:
        return float(self.knots[self.degree]), float(self.knots[-self.degree - 1])

    def with_control_points(self, control_points: np.ndarray) -> "NurbsCurve2D":
        return NurbsCurve2D(self.degree, self.knots, control_points, self.weights, self.periodic)

    def basis_derivatives(self, u: float, order: int = 2) -> np.ndarray:
        """Return rational basis functions and derivatives through ``order``."""
        if order not in (0, 1, 2):
            raise ValueError("only derivative orders 0, 1, and 2 are supported")
        lo, hi = self.domain
        u = float(np.clip(u, lo, hi))
        n = len(self.control_points) - 1
        span = _find_span(n, self.degree, u, self.knots)
        local = _basis_derivatives(span, u, self.degree, order, self.knots)
        polynomial = np.zeros((order + 1, n + 1), dtype=float)
        first = span - self.degree
        polynomial[:, first:span + 1] = local

        weighted = polynomial * self.weights[None, :]
        denominator = weighted.sum(axis=1)
        rational = np.zeros_like(weighted)
        rational[0] = weighted[0] / denominator[0]
        if order >= 1:
            rational[1] = (weighted[1] - denominator[1] * rational[0]) / denominator[0]
        if order >= 2:
            rational[2] = (weighted[2] - 2.0 * denominator[1] * rational[1]
                           - denominator[2] * rational[0]) / denominator[0]
        return rational

    def basis(self, u: float, derivative_order: int = 0) -> np.ndarray:
        """Return all rational basis functions or their first/second derivative."""
        return self.basis_derivatives(u, derivative_order)[derivative_order]

    def derivatives(self, u: float, order: int = 2) -> np.ndarray:
        order = min(order, 2)
        return self.basis_derivatives(u, order) @ self.control_points

    def point(self, u: float) -> np.ndarray:
        return self.derivatives(u, 0)[0]

    def outward_normal(self, u: float) -> np.ndarray:
        tangent = self.derivatives(u, 1)[1]
        norm = np.linalg.norm(tangent)
        if norm <= np.finfo(float).eps:
            raise ValueError("degenerate NURBS tangent")
        return np.array([tangent[1], -tangent[0]]) / norm

    def project(self, point: np.ndarray, samples: int = 96,
                tolerance: float = 1e-13, max_iterations: int = 30,
                initial_parameter: float | None = None) -> tuple[float, np.ndarray]:
        """Closest-point projection using sampled initialization and Newton iteration."""
        point = np.asarray(point, dtype=float)
        lo, hi = self.domain
        if initial_parameter is None:
            candidates = np.linspace(lo, hi, samples, endpoint=not self.periodic)
            distances = np.array([np.dot(self.point(u) - point, self.point(u) - point)
                                  for u in candidates])
            u = float(candidates[np.argmin(distances)])
        else:
            u = float(np.clip(initial_parameter, lo, hi))
        for _ in range(max_iterations):
            curve_point, tangent, second = self.derivatives(u, 2)
            offset = curve_point - point
            residual = float(np.dot(offset, tangent))
            jacobian = float(np.dot(tangent, tangent) + np.dot(offset, second))
            if abs(jacobian) <= np.finfo(float).eps:
                break
            step = residual / jacobian
            if self.periodic:
                u = ((u - step - lo) % (hi - lo)) + lo
            else:
                u = float(np.clip(u - step, lo, hi))
            if abs(step) <= tolerance:
                break
        projected = self.point(u)
        stationarity = abs(float(np.dot(projected - point, self.derivatives(u, 1)[1])))
        if initial_parameter is not None and stationarity > 1e-9:
            return self.project(point, samples=samples, tolerance=tolerance,
                                max_iterations=max_iterations, initial_parameter=None)
        return u, projected


def interpolate_curve(points: np.ndarray, degree: int = 2) -> tuple[NurbsCurve2D, np.ndarray]:
    """Interpolate ordered points using chord parameters and averaged open knots."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) <= degree:
        raise ValueError("points must have shape [n>degree, 2]")
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if np.any(lengths <= np.finfo(float).eps):
        raise ValueError("interpolation points must be distinct")
    parameters = np.concatenate(([0.0], np.cumsum(lengths)))
    parameters /= parameters[-1]
    count = len(points)
    knots = np.zeros(count + degree + 1, dtype=float)
    knots[-degree - 1:] = 1.0
    for j in range(1, count - degree):
        knots[j + degree] = np.sum(parameters[j:j + degree]) / degree

    provisional = NurbsCurve2D(degree, knots, np.zeros_like(points), np.ones(count))
    interpolation = np.vstack([provisional.basis(u) for u in parameters])
    control_points = np.linalg.solve(interpolation, points)
    return NurbsCurve2D(degree, knots, control_points, np.ones(count)), parameters
