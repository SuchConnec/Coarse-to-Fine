"""Audit the frozen-contact spectral step bound along an existing avg6 feedback run."""
import argparse
import csv
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import scipy
from scipy.signal import lfilter

HERE = Path(__file__).resolve().parent
W01 = Path("F:/Coarse-to-Fine/W01-C2F")
DEFAULT_RUN = W01 / "feedback_reference_avg6us_full_01/reference_feedback"
NOMINAL = W01 / "averaging_diagnostic_20261119_01/labels/avg6us/correction_native.bin"
TARGET = HERE.parent / ("FEM/v016_learning/wheel_obstacle_w01/reference_v03/replay_native_v02/"
                        "full_target_exact_constraints_01/w01_target.bin")
DOF = np.dtype([("id", "<i4"), ("internal", "<i4"), ("axis", "<i4"), ("role", "<i4"), ("mass", "<f8")])
NODE = np.dtype([("id", "<i4"), ("role", "<i4"), ("q0", "<f8", 2)])
HEAD = [("cycle", "<i4"), ("tt", "<f8"), ("dt1", "<f8"), ("dt2", "<f8")]
FORCE = np.dtype(HEAD + [("f", "<f8", 257)])
STATE = np.dtype(HEAD + [("hub", "<f8", 5), ("state", "<f8", (193, 6))])


def force_file(path, magic):
    with path.open("rb") as stream:
        tag, total, count, frames = struct.unpack("<8siiq", stream.read(24))
        if (tag, total, count) != (magic, 403, 257):
            raise ValueError(f"Unexpected native force schema {path}")
        dofs = np.fromfile(stream, dtype=DOF, count=count)
        offset = stream.tell()
    if path.stat().st_size != offset + FORCE.itemsize * frames:
        raise ValueError("Native force record count does not match file size")
    return dofs, np.memmap(path, dtype=FORCE, mode="r", offset=offset, shape=(frames,))


def state_file():
    with TARGET.open("rb") as stream:
        magic, total, moving, frames, captures = struct.unpack("<8siiqq", stream.read(32))
        if (magic, total, moving) != (b"W01NAT2\0", 403, 193) or captures != frames-1:
            raise ValueError("Incorrect full native reference")
        nodes = np.fromfile(stream, dtype=NODE, count=total)
        offset = stream.tell()
    return nodes[nodes["role"] != 0], np.memmap(TARGET, dtype=STATE, mode="r", offset=offset, shape=(frames,))


def original_nodes(run):
    with (run / "node_mapping.csv").open(newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: int(row["internal_id"]))
    ids = np.array([int(row["external_id"]) for row in rows], dtype="<i4")
    mass = np.array([float(row["mass"]) for row in rows], dtype="<f8")
    coordinates = np.array([[float(row["x"]), float(row["y"]), 0.] for row in rows], dtype="<f8")
    return ids, mass, coordinates


def stream_positions(pipe, run, first, after_last):
    ids, mass, coordinates = original_nodes(run)
    meta = json.loads((run / "geometry.json").read_text())
    selected = meta["selected_nodes"]
    tref, reference = state_file()
    dofs, actual_force = force_file(run / "w01_native_applied.bin", b"W01APP2\0")
    nominal_dofs, nominal_force = force_file(NOMINAL, b"W01NCF2\0")
    np.testing.assert_array_equal(dofs, nominal_dofs)
    free = np.flatnonzero(dofs["role"] == 1)
    if len(free) != 256:
        raise ValueError("Expected 128 free wheel nodes")
    ext = dofs["id"][free]
    axes = dofs["axis"][free]
    masses = dofs["mass"][free]
    tref_slots = {int(node): j for j, node in enumerate(tref["id"])}
    coord_slots = {int(node): j for j, node in enumerate(selected)}
    observed_columns = np.array([1 + 4 * coord_slots[node] + axis for node, axis in zip(ext, axes)])
    actual_columns = np.array([tref_slots[node] for node in ext])
    free_slots = {(int(node), int(axis)): j for j, (node, axis) in enumerate(zip(ext, axes))}
    tread = np.array([free_slots[int(node), axis] for node in meta["slave_nodes"][:-1] for axis in (0, 1)])
    size = 1 + 4 * len(selected)
    observer_path = run / "selected_states.bin"
    nobs, remainder = divmod(observer_path.stat().st_size, 8*size)
    if remainder or 4*(nobs-1)+1 != len(actual_force) or after_last > len(actual_force):
        raise ValueError("Expected one saved native configuration per four steps")
    observed = np.memmap(observer_path, dtype="<f8", mode="r", shape=(nobs, size))
    start, stop, kp, kd, _, _, _, pulse = (run / "w01_feedback.cfg").read_text().split()
    kp, kd, pulse = map(float, (kp, kd, pulse))
    if int(start) != 0 or int(stop) < after_last or pulse != 0 or kd <= 0:
        raise ValueError("Reconstruction expects native-step feedback from zero with no pulse")
    h = 0.25e-6
    alpha = 1. / (1. + h*kp/kd)
    begin = first - first % 4
    q0 = observed[begin//4, observed_columns] - reference["state"][begin, actual_columns, axes]
    zi = (q0*alpha)[None, :]
    limit_q = limit_v = 0.
    sink_type = np.dtype([("tt", "<f8"), ("position", "<f8", 128)])
    pipe.write(struct.pack("<ii", after_last-first, len(ids)))
    for array in (ids, mass, coordinates):
        pipe.write(array.tobytes())
    for lo in range(begin, after_last, 4096):
        hi = min(lo+4096, after_last)
        a, b, target = actual_force[lo:hi], nominal_force[lo:hi], reference[lo:hi]
        for field, _ in HEAD:
            np.testing.assert_array_equal(a[field], b[field])
            np.testing.assert_array_equal(a[field], target[field])
        np.testing.assert_array_equal(a["cycle"], np.arange(lo, hi))
        if np.any(a["dt2"] != h) or np.any(a["dt1"][int(lo==0):] != h):
            raise ValueError("Native force stream is not fixed at 0.25 µs")
        acc_err = -(a["f"][:, free]-b["f"][:, free])/masses
        dq = np.empty_like(acc_err)
        skip = int(lo == begin)
        if skip:
            dq[0] = q0
        dq[skip:], zi = lfilter([alpha*h/kd], [1., -alpha], acc_err[skip:], axis=0, zi=zi)
        dv = (acc_err-kp*dq)/kd
        q = target["state"][:, actual_columns, axes] + dq
        v = target["state"][:, actual_columns, axes+2] + dv
        coincident = np.flatnonzero(a["cycle"] % 4 == 0)
        stored = observed[a["cycle"][coincident]//4]
        np.testing.assert_allclose(a["tt"][coincident], stored[:, 0], rtol=0, atol=1e-14)
        limit_q = max(limit_q, float(np.max(np.abs(q[coincident]-stored[:, observed_columns]), initial=0.)))
        limit_v = max(limit_v, float(np.max(np.abs(v[coincident]-stored[:, observed_columns+2]), initial=0.)))
        cutoff = max(0, first-lo)
        records = np.empty(hi-lo-cutoff, dtype=sink_type)
        records["tt"] = a["tt"][cutoff:]
        records["position"] = q[cutoff:, tread]
        pipe.write(records.tobytes())
        if hi == after_last or (lo-begin) % 65536 == 0:
            print(f"Streamed {hi-first:,} of {after_last-first:,} native frames", flush=True)
    return dict(stored_q_component_max_m=limit_q, stored_v_component_max_m_s=limit_v,
                kp_s_inv2=kp, kd_s_inv=kd)


def process_bounds(binary, output, run, first, reconstruction):
    result = np.fromfile(binary, dtype="<f8").reshape(-1, 5)
    native = np.loadtxt(run / "otto_gpts_history.csv", delimiter=",", skiprows=1, usecols=(0, 1, 3, 5))
    observed = native[first:first+len(result)]
    np.testing.assert_allclose(result[:, 0], observed[:, 1], rtol=0., atol=1e-14)
    dp = abs(result[:, 1]-observed[:, 3])
    active_mismatch = int(np.count_nonzero(result[:, 2] != observed[:, 2]))
    kp, kd = (reconstruction[k] for k in ("kp_s_inv2", "kd_s_inv"))
    lam_min, lam_max = result[:, 3], result[:, 4]
    contact = np.full(len(result), np.inf)
    positive = lam_max > 0
    contact[positive] = 2e6/np.sqrt(lam_max[positive])
    feedback = 4e6/(np.sqrt(kd**2+4*(lam_max+kp))+kd)
    # A negative frozen stiffness mode is unstable for every positive h in this model.
    unstable = lam_min+kp < 0.
    stamp = result[:, 0]*1e3
    np.savetxt(output / "step_bounds.csv",
               np.column_stack((observed[:, 0], stamp, result[:, 1]*1e6, result[:, 2], lam_min, lam_max, contact, feedback)),
               header="cycle,time_ms,penetration_um,active_gpts,lambda_min_per_s2,lambda_max_per_s2,contact_positive_dt_us,contact_plus_pd_positive_dt_us",
               comments="", delimiter=",", fmt=["%d", "%.8f", "%.8g", "%d", "%.10g", "%.10g", "%.10g", "%.10g"])
    def summary(data):
        i = int(np.argmin(data))
        finite_minimum = np.isfinite(data[i])
        return {"minimum_us": float(data[i]) if finite_minimum else None,
                "time_ms": float(stamp[i]) if finite_minimum else None,
                "frame_count_less_than_step_us": {str(s): int(np.count_nonzero(data < s))
                                                   for s in (0.25, 0.5, 0.75, 1., 2., 6.)}}
    receipt = dict(native_frames=len(result), first_ms=float(stamp[0]), last_ms=float(stamp[-1]),
                   trajectory_reconstruction=reconstruction,
                   contact_penetration_max_difference_m=float(np.max(dp)),
                   contact_active_count_disagreement_frames=active_mismatch,
                   contact_positive_step_bound=summary(contact), contact_plus_pd_positive_step_bound=summary(feedback),
                   contact_negative_frames=int(np.count_nonzero(lam_min < -1.)),
                   contact_plus_pd_negative_frames=int(np.count_nonzero(unstable)),
                   most_negative_contact_lambda_per_s2=float(lam_min.min()),
                   most_negative_contact_time_ms=float(stamp[lam_min.argmin()]),
                   scope=("Frozen tangent of the projected GPTS contact force, fixed road, diagonal nodal mass; "
                          "optional isotropic PD on all free tread DOFs. No elastic shell, material history, "
                          "changing active sets under perturbations, sample-held feedback, or nonlinear step certification."))
    (output / "summary.json").write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n")
    print(json.dumps(receipt, indent=2), flush=True)
    if reconstruction["stored_q_component_max_m"] > 1e-10 or reconstruction["stored_v_component_max_m_s"] > 1e-7 or np.max(dp) > 1e-10:
        raise ValueError("Reconstructed trajectory exceeds the independent validation tolerance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--start-ms", type=float, default=76.)
    parser.add_argument("--end-ms", type=float, default=88.)
    args = parser.parse_args()
    first, last = (round(t*4000) for t in (args.start_ms, args.end_ms))
    if first < 0 or last <= first:
        raise ValueError("Expected an increasing native-time window from zero")
    args.output.mkdir(parents=True, exist_ok=False)
    lapack, = (Path(scipy.__file__).resolve().parent.parent / "scipy.libs").glob("libscipy_openblas-*.dll")
    with tempfile.TemporaryDirectory(prefix="w01_contact_step_build_") as scratch:
        exe = Path(scratch) / "contact_stability_bound.exe"
        subprocess.run(["g++", "-O3", "-std=c++17", str(HERE / "contact_stability_bound.cpp"), "-o", str(exe)], check=True)
        binary = args.output / "spectra.bin"
        with binary.open("xb") as output:
            command = [str(exe), str(args.run / "otto_gpts.dat"), str(lapack)]
            with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=output) as process:
                try:
                    reconstruction = stream_positions(process.stdin, args.run, first, last+1)
                finally:
                    process.stdin.close()
                if process.wait():
                    raise RuntimeError("Native contact window scan failed")
        process_bounds(binary, args.output, args.run, first, reconstruction)


if __name__ == "__main__":
    main()
