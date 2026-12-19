from __future__ import annotations
from pathlib import Path
import numpy as np
from dataclasses import dataclass
from .nurbs import NurbsCurve2D

@dataclass(frozen=True)
class MortarTie:
    d_matrix: np.ndarray
    m_matrix: np.ndarray
    projection: np.ndarray
    condition_number: float
    projection_residual: float


def lagrange_shape(nodes: np.ndarray, coordinate: float) -> tuple[np.ndarray, np.ndarray]:
    """Lagrange basis and derivative at one parent coordinate."""
    nodes = np.asarray(nodes, dtype=float)
    count = len(nodes)
    values = np.ones(count, dtype=float)
    derivatives = np.zeros(count, dtype=float)
    for i in range(count):
        for j in range(count):
            if i != j:
                values[i] *= (coordinate - nodes[j]) / (nodes[i] - nodes[j])
        for j in range(count):
            if i == j:
                continue
            term = 1.0 / (nodes[i] - nodes[j])
            for k in range(count):
                if k != i and k != j:
                    term *= (coordinate - nodes[k]) / (nodes[i] - nodes[k])
            derivatives[i] += term
    return values, derivatives


def assemble_mortar_tie_elements(fe_boundary_nodes: np.ndarray, elements: np.ndarray,
                                 degree: int, curve: NurbsCurve2D,
                                 quadrature_order: int = 8) -> MortarTie:
    """Mortar tie using isoparametric boundary elements of the requested degree."""
    nodes = np.asarray(fe_boundary_nodes, dtype=float)
    elements = np.asarray(elements, dtype=int)
    if elements.ndim != 2 or elements.shape[1] != degree + 1:
        raise ValueError("boundary element connectivity is incompatible with degree")
    parent_nodes = np.linspace(-1.0, 1.0, degree + 1)
    gauss_x, gauss_w = np.polynomial.legendre.leggauss(quadrature_order)
    d_matrix = np.zeros((len(nodes), len(nodes)), dtype=float)
    m_matrix = np.zeros((len(nodes), len(curve.control_points)), dtype=float)
    for element in elements:
        coordinates = nodes[element]
        for xi, weight in zip(gauss_x, gauss_w):
            shape, derivative = lagrange_shape(parent_nodes, xi)
            point = shape @ coordinates
            jacobian = np.linalg.norm(derivative @ coordinates)
            if jacobian <= np.finfo(float).eps:
                raise ValueError("degenerate FE boundary element")
            parameter, _ = curve.project(point)
            nurbs_shape = curve.basis(parameter)
            scale = weight * jacobian
            d_matrix[np.ix_(element, element)] += scale * np.outer(shape, shape)
            m_matrix[element] += scale * np.outer(shape, nurbs_shape)
    projection = np.linalg.solve(d_matrix, m_matrix)
    residual = np.linalg.norm(d_matrix @ projection - m_matrix) / max(np.linalg.norm(m_matrix), 1.0)
    return MortarTie(d_matrix, m_matrix, projection,
                     float(np.linalg.cond(d_matrix)), float(residual))
