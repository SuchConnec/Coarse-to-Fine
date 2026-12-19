"""Read the PALP01 training excerpt with Python and NumPy only."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np


def load_sample():
    directory = Path(__file__).resolve().parent
    meta = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    blob = (directory / "sample.npz").read_bytes()
    if meta["schema"] != 1 or meta["role"] != "train":
        raise ValueError("Expected a PALP01 schema 1 training sample")
    if hashlib.sha256(blob).hexdigest() != meta["sample_sha256"]:
        raise ValueError("Sample SHA-256 differs from manifest")
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        data = dict(archive)

    frames = data["frame"]
    n = len(frames)
    for name, shape in {
        "X_m": (5029, 2), "cells": (4864, 4), "mass_kg": (5029,),
        "u_m": (n, 5029, 2), "v_m_s": (n, 5029, 2),
        "coarse_to_fine": (346,), "coarse_cells": (304, 4),
        "ref_u_m": (n, 329, 2), "ref_v_m_s": (n, 329, 2),
        "impulse_N_s": (n - 1, 329, 2),
    }.items():
        if data[name].shape != shape:
            raise ValueError(f"Unexpected shape for {name}")
    if not all(np.isfinite(a).all() for a in data.values()):
        raise ValueError("Non-finite data")
    np.testing.assert_array_equal(frames, meta["frame"])
    step = meta["field_stride_us"] * 1e-6
    t = frames * step
    np.testing.assert_allclose(data["t_s"], t, rtol=0, atol=1e-15)
    np.testing.assert_allclose(data["t_v_s"], np.maximum(0, t - step / 2), rtol=0, atol=1e-15)
    np.testing.assert_allclose(data["start_s"], data["t_v_s"][:-1], rtol=0, atol=1e-15)
    np.testing.assert_allclose(data["end_s"], t[:-1] + step / 2, rtol=0, atol=1e-15)
    # Only adjacent original frames can verify the coarse half-step identity.
    i = np.flatnonzero(np.diff(frames) == 1)
    du = data["ref_u_m"][i + 1] - data["ref_u_m"][i]
    np.testing.assert_allclose(du / step, data["ref_v_m_s"][i + 1], rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(data["fixed"][data["coarse_to_fine"]], np.arange(346) >= 329)
    for key in ("u_m", "v_m_s"):
        np.testing.assert_array_equal(data[key][:, data["fixed"]], 0)
    return meta, data


def main():
    meta, data = load_sample()
    print(f"PALP01 {meta['case']} ({meta['role']})")
    print(f"{len(data['X_m'])} fine nodes, {len(data['cells'])} Q4 elements")
    # Node 0 is the inclusion centre. Positive y points upward.
    print("  t [ms]   centre uy [mm]   probe Fy [N]")
    for t, uy, fy in zip(data["t_s"], data["u_m"][:, 0, 1], data["probe_reaction_N"][:, 1]):
        print(f"{t * 1e3:8.3f} {uy * 1e3:16.6f} {fy:14.6f}")
    duration = data["end_s"] - data["start_s"]
    correction = data["impulse_N_s"] / duration[:, None, None]
    j = int(np.flatnonzero(data["frame"] == 500)[0])
    print(f"Coarse correction L2 norm at 2 ms [N] = {np.linalg.norm(correction[j]):.6f}")


if __name__ == "__main__":
    main()
