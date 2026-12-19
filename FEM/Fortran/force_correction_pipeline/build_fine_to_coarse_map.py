#!/usr/bin/env python3
"""Build a fine-Q4 to coarse-node interpolation map from OpenRadioss decks.

Output columns:
  coarse_node_id fine_elem_id fine_n1 fine_n2 fine_n3 fine_n4 N1 N2 N3 N4 xi eta residual
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np


def parse_float(text: str) -> float:
    return float(text.replace("D", "E").replace("d", "e"))


def parse_radioss_nodes_and_q4(deck: Path):
    nodes: dict[int, tuple[float, float]] = {}
    q4: list[tuple[int, tuple[int, int, int, int]]] = []
    block = None
    for raw in deck.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("$"):
            continue
        upper = line.upper()
        if upper.startswith("/"):
            if upper.startswith("/NODE"):
                block = "NODE"
            elif upper.startswith("/SHELL") or upper.startswith("/QUAD"):
                block = "Q4"
            else:
                block = None
            continue
        parts = line.split()
        if block == "NODE" and len(parts) >= 3:
            try:
                nodes[int(parts[0])] = (parse_float(parts[1]), parse_float(parts[2]))
            except ValueError:
                continue
        elif block == "Q4" and len(parts) >= 5:
            try:
                eid = int(parts[0])
                conn = tuple(int(x) for x in parts[1:5])
            except ValueError:
                continue
            if len(conn) == 4:
                q4.append((eid, conn))
    if not nodes:
        raise ValueError(f"no /NODE block parsed from {deck}")
    q4 = [(eid, conn) for eid, conn in q4 if all(n in nodes for n in conn)]
    if not q4:
        raise ValueError(f"no valid Q4 /SHELL elements parsed from {deck}")
    return nodes, q4


def q4_shape(xi: float, eta: float) -> np.ndarray:
    return 0.25 * np.array([
        (1.0 - xi) * (1.0 - eta),
        (1.0 + xi) * (1.0 - eta),
        (1.0 + xi) * (1.0 + eta),
        (1.0 - xi) * (1.0 + eta),
    ], dtype=np.float64)


def q4_dshape(xi: float, eta: float):
    dxi = 0.25 * np.array([-(1.0 - eta), (1.0 - eta), (1.0 + eta), -(1.0 + eta)], dtype=np.float64)
    deta = 0.25 * np.array([-(1.0 - xi), -(1.0 + xi), (1.0 + xi), (1.0 - xi)], dtype=np.float64)
    return dxi, deta


def natural_coords(point: np.ndarray, xy: np.ndarray, max_iter: int = 30):
    xi = 0.0
    eta = 0.0
    for _ in range(max_iter):
        n = q4_shape(xi, eta)
        residual_vec = n @ xy - point
        if np.linalg.norm(residual_vec) < 1e-12:
            break
        dxi, deta = q4_dshape(xi, eta)
        jac = np.column_stack((dxi @ xy, deta @ xy))
        try:
            delta = np.linalg.solve(jac, residual_vec)
        except np.linalg.LinAlgError:
            return xi, eta, float(np.linalg.norm(residual_vec)), False
        xi -= float(delta[0])
        eta -= float(delta[1])
        if np.linalg.norm(delta) < 1e-12:
            break
    residual = float(np.linalg.norm(q4_shape(xi, eta) @ xy - point))
    return xi, eta, residual, True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fine-deck", required=True, type=Path)
    ap.add_argument("--coarse-deck", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tol", type=float, default=1e-8)
    ap.add_argument("--bbox-pad", type=float, default=1e-10)
    args = ap.parse_args()

    fine_nodes, fine_q4 = parse_radioss_nodes_and_q4(args.fine_deck)
    coarse_nodes, _ = parse_radioss_nodes_and_q4(args.coarse_deck)

    elems = []
    for eid, conn in fine_q4:
        xy = np.array([fine_nodes[n] for n in conn], dtype=np.float64)
        lo = xy.min(axis=0) - args.bbox_pad
        hi = xy.max(axis=0) + args.bbox_pad
        elems.append((eid, conn, xy, lo, hi))

    rows = []
    missing = []
    for coarse_id, coords in sorted(coarse_nodes.items()):
        point = np.array(coords, dtype=np.float64)
        best = None
        for eid, conn, xy, lo, hi in elems:
            if np.any(point < lo) or np.any(point > hi):
                continue
            xi, eta, residual, ok = natural_coords(point, xy)
            if not ok:
                continue
            inside = (-1.0 - args.tol <= xi <= 1.0 + args.tol and
                      -1.0 - args.tol <= eta <= 1.0 + args.tol)
            if inside and (best is None or residual < best[0]):
                best = (residual, eid, conn, xi, eta)
        if best is None:
            missing.append(coarse_id)
            continue
        residual, eid, conn, xi, eta = best
        rows.append((coarse_id, eid, conn, q4_shape(xi, eta), xi, eta, residual))

    if missing:
        sample = ", ".join(str(x) for x in missing[:20])
        raise ValueError(f"failed to locate {len(missing)} coarse nodes in fine mesh; first missing: {sample}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        f.write("# coarse_node_id fine_elem_id fine_n1 fine_n2 fine_n3 fine_n4 N1 N2 N3 N4 xi eta residual\n")
        for coarse_id, eid, conn, w, xi, eta, residual in rows:
            f.write(
                f"{coarse_id:d} {eid:d} {conn[0]:d} {conn[1]:d} {conn[2]:d} {conn[3]:d} "
                f"{w[0]:.16E} {w[1]:.16E} {w[2]:.16E} {w[3]:.16E} "
                f"{xi:.16E} {eta:.16E} {residual:.16E}\n"
            )


if __name__ == "__main__":
    main()
