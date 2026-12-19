from __future__ import annotations
from pathlib import Path
import numpy as np
from dataclasses import dataclass
from scipy.linalg import cho_factor, cho_solve
from .mortar import MortarTie, assemble_mortar_tie_elements
from .nurbs import NurbsCurve2D, interpolate_curve

@dataclass(frozen=True)
class InterfaceReduction:
    curve: NurbsCurve2D
    tie: MortarTie
    boundary_mass: np.ndarray
    control_mass: np.ndarray
    mass_factor: tuple

    @property
    def projection(self) -> np.ndarray:
        return self.tie.projection

    def reduce_force(self, boundary_force: np.ndarray) -> np.ndarray:
        force = np.asarray(boundary_force, dtype=float)
        if force.shape != (len(self.boundary_mass), 2):
            raise ValueError("boundary force has an incompatible shape")
        return self.projection.T @ force

    def solve_acceleration(self, boundary_force: np.ndarray,
                           control_contact_force: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        reduced = self.reduce_force(boundary_force)
        if control_contact_force is not None:
            contact = np.asarray(control_contact_force, dtype=float)
            if contact.shape != reduced.shape:
                raise ValueError("control contact force has an incompatible shape")
            reduced = reduced + contact
        control_acceleration = np.column_stack([
            cho_solve(self.mass_factor, reduced[:, 0]),
            cho_solve(self.mass_factor, reduced[:, 1]),
        ])
        return control_acceleration, self.projection @ control_acceleration


def build_interface_reduction(boundary_points: np.ndarray, boundary_mass: np.ndarray,
                              degree: int = 2, quadrature_order: int = 8) -> InterfaceReduction:
    points = np.asarray(boundary_points, dtype=float)
    masses = np.asarray(boundary_mass, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) <= degree:
        raise ValueError("boundary_points must have shape [n>degree, 2]")
    if masses.shape != (len(points),) or np.any(masses <= 0.0):
        raise ValueError("boundary masses must be positive and match points")
    curve, _ = interpolate_curve(points, degree=degree)
    elements = np.column_stack((np.arange(len(points) - 1),
                                np.arange(1, len(points))))
    tie = assemble_mortar_tie_elements(points, elements, 1, curve, quadrature_order)
    control_mass = tie.projection.T @ (masses[:, None] * tie.projection)
    return InterfaceReduction(curve, tie, masses, control_mass,
                              cho_factor(control_mass, lower=True, check_finite=True))
