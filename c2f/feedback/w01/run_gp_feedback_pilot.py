"""Audit W01 feedback regression on archived coarse trajectories before autonomous replay."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import struct

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist

from run_contact_stability_bound import HEAD, NODE, STATE, TARGET, force_file
from run_reference_feedback import FEEDBACK, SOURCE_REPO, REL, write_status


HERE = Path(__file__).resolve().parent
W01 = Path("F:/Coarse-to-Fine/W01-C2F" if os.name == "nt" else "/mnt/f/Coarse-to-Fine/W01-C2F")
ARCHIVE = W01 / "averaging_diagnostic_20261119_01"
NATIVE = SOURCE_REPO / REL / "replay_native_v02/labels_full_01/correction_native.bin"
AVG2 = ARCHIVE / "labels/avg2us/correction_native.bin"
AVG6 = ARCHIVE / "labels/avg6us/correction_native.bin"
ANCHOR = W01 / "feedback_reference_avg6us_full_01/reference_feedback"
CADENCE = W01 / "feedback_cadence_pilot_01"
PULSE = W01 / "feedback_reference_pulse_01"
HALF_STEP = W01 / "feedback_timestep_avg6us_trials_01/h0p5us"
QUARTER_STEP_S = 0.25e-6
OBSERVED_STEP_S = 1e-6
TRAIN = {
    "avg6_fixed": (ANCHOR.parent / "fixed_force", AVG6),
    "native_fixed": (W01 / "feedback_reference_full_025us_01/fixed_force", NATIVE),
    "avg6_hold4": (CADENCE / "hold_04", AVG6),
}
TEST = {
    "avg2_fixed": (ARCHIVE / "runs/avg2us", AVG2),
    "avg6_hold2": (CADENCE / "hold_02", AVG6),
    "native_pulse_fixed": (PULSE / "fixed_force", NATIVE),
    "native_pulse_feedback": (PULSE / "reference_feedback", NATIVE),
}


def reference_file(path):
    with path.open("rb") as stream:
        magic, total, moving, frames, captured = struct.unpack("<8siiqq", stream.read(32))
        if (magic, total, moving, frames) != (b"W01NAT2\0", 403, 193, captured + 1):
            raise ValueError(f"Unexpected W01 reference format in {path}")
        nodes = np.fromfile(stream, dtype=NODE, count=total)
        offset = stream.tell()
    if path.stat().st_size != offset + frames * STATE.itemsize:
        raise ValueError(f"Inconsistent W01 reference size in {path}")
    return nodes[nodes["role"] != 0], np.memmap(path, dtype=STATE, mode="r", offset=offset, shape=(frames,))


def observed_file(run, dofs):
    geometry = json.loads((run / "geometry.json").read_text())
    slots = {node: slot for slot, node in enumerate(geometry["selected_nodes"])}
    cols = np.array([1 + 4 * slots[node] + axis for node, axis in zip(dofs["id"], dofs["axis"])])
    width = 1 + 4 * len(slots)
    path = run / "selected_states.bin"
    rows, remainder = divmod(path.stat().st_size, width * 8)
    if remainder or not rows:
        raise ValueError(f"Unexpected W01 coarse observer size in {path}")
    return np.memmap(path, dtype="<f8", mode="r", shape=(rows, width)), cols


def align(observed, cols, rows, ref_meta, reference, dofs, native_step):
    cycle = rows * round(OBSERVED_STEP_S / native_step)
    ref_slots = {node: slot for slot, node in enumerate(ref_meta["id"])}
    slots = np.array([ref_slots[node] for node in dofs["id"]])
    axes = dofs["axis"]
    saved = observed[rows]
    target = reference[cycle]
    np.testing.assert_array_equal(target["cycle"], cycle)
    np.testing.assert_allclose(saved[:, 0], target["tt"], rtol=0, atol=1e-14)
    np.testing.assert_array_equal(ref_meta["role"][slots], dofs["role"])
    state = target["state"]
    return cycle, saved[:, 0], saved[:, cols], saved[:, cols+2], state[:, slots, axes], state[:, slots, axes+2]


def load_lane(run, nominal_path, dofs, ref_meta, reference, start, stop, stride):
    nominal_dofs, nominal = force_file(nominal_path, b"W01NCF2\0")
    actual_dofs, actual = force_file(run / "w01_native_applied.bin", b"W01APP2\0")
    np.testing.assert_array_equal(dofs, nominal_dofs)
    np.testing.assert_array_equal(dofs, actual_dofs)
    free = dofs["role"] == 1
    wheel = dofs[free]
    observed, cols = observed_file(run, wheel)
    rows = np.arange(start, min(stop, len(observed), (len(actual)-1)//4+1), stride)
    if not len(rows):
        raise ValueError(f"No covered W01 observer rows in {run}")
    cycle, times, q, v, qr, vr = align(observed, cols, rows, ref_meta, reference, wheel, QUARTER_STEP_S)
    total, base = actual[cycle], nominal[cycle]
    for field, _ in HEAD:
        np.testing.assert_array_equal(total[field], base[field])
    np.testing.assert_array_equal(total["cycle"], cycle)
    np.testing.assert_allclose(times, total["tt"], rtol=0, atol=1e-14)

    # At these sampled cycles the role-1 teacher is either disabled or updates now.
    configured = np.zeros_like(q)
    cfg = run / "w01_feedback.cfg"
    if cfg.is_file():
        first, last, kp, kd, pulse_cycle, node, axis, pulse_dv = cfg.read_text().split()
        active = (cycle >= int(first)) & (cycle < int(last))
        cadence = run / "w01_force_cadence.cfg"
        if cadence.is_file():
            mode, every, _ = cadence.read_text().split()
            if mode != "hold" or np.any(cycle[active] % int(every)):
                raise ValueError(f"Saved rows are not all hold-cadence update cycles in {run}")
        configured[active] = -float(kp) * (q[active]-qr[active]) - float(kd) * (v[active]-vr[active])
        pulse_rows = active & (cycle == int(pulse_cycle))
        pulse_dof = (wheel["id"] == int(node)) & (wheel["axis"] == int(axis))
        configured[np.ix_(pulse_rows, pulse_dof)] += float(pulse_dv) / QUARTER_STEP_S
    actual_feedback = total["f"][:, free] - base["f"][:, free]
    mismatch = float(np.max(np.abs(actual_feedback - configured * wheel["mass"])))
    if mismatch > 1e-9:
        raise ValueError(f"W01 observer is not aligned with force-time state in {run}: {mismatch:g} N")
    teacher = -FEEDBACK[0]*(q-qr) - FEEDBACK[1]*(v-vr)
    return dict(rows=rows, times=times, q=q, v=v, teacher=teacher, force_audit_max_n=mismatch)


def differences(sample, anchor):
    indices = np.searchsorted(anchor["rows"], sample["rows"])
    np.testing.assert_array_equal(anchor["rows"][indices], sample["rows"])
    x = np.stack((sample["q"]-anchor["q"][indices], sample["v"]-anchor["v"][indices]), axis=-1)
    return x, sample["teacher"]-anchor["teacher"][indices]


def kernel(a, b):
    # The kernel is the covariance of f(x)-f(0), so zero deviation gives zero force change.
    ka = np.exp(-.5 * np.sum(a*a, axis=1))
    kb = np.exp(-.5 * np.sum(b*b, axis=1))
    return np.exp(-.5 * cdist(a, b, metric="sqeuclidean")) - ka[:, None] - kb[None, :] + 1.


def train_model(lanes, anchor, count):
    rng = np.random.default_rng(41)
    pairs = [differences(lane, anchor) for lane in lanes]
    x = np.concatenate([data.reshape(-1, 2) for data, _ in pairs])
    y = np.concatenate([label.ravel() for _, label in pairs])
    scale = np.sqrt(np.mean(x*x, axis=0))
    y_scale = float(np.sqrt(np.mean(y*y)))
    if np.any(scale == 0) or y_scale == 0:
        raise ValueError("The archived training trajectories do not excite both teacher inputs")
    # Same training rows for both kernels; stratify log-scale excursions by rank on each replay.
    fit_x, fit_y = [], []
    for data, label in pairs:
        z = data.reshape(-1, 2) / scale
        order = np.argsort(np.linalg.norm(z, axis=1), kind="stable")
        for block in np.array_split(order, 4):
            chosen = rng.choice(block, size=min(len(block), count//(4*len(pairs))), replace=False)
            fit_x.append(z[chosen])
            fit_y.append(label.ravel()[chosen] / y_scale)
    fit_x, fit_y = np.concatenate(fit_x), np.concatenate(fit_y)
    # Linear-kernel GP posterior in weight space with unit prior covariance.
    noise = 1e-8
    beta = np.linalg.solve(fit_x.T @ fit_x + noise*np.eye(2), fit_x.T @ fit_y) * y_scale / scale
    cov = kernel(fit_x, fit_x)
    cov.flat[::len(fit_x)+1] += noise
    alpha = cho_solve(cho_factor(cov, check_finite=True), fit_y)
    return scale, y_scale, beta, fit_x, alpha


def score_lane(lane, anchor, model, masses):
    scale, y_scale, beta, design, alpha = model
    x, y = differences(lane, anchor)
    z = x.reshape(-1, 2)/scale
    rbf = np.empty(len(z))
    for first in range(0, len(z), 4096):
        block = slice(first, first+4096)
        rbf[block] = kernel(z[block], design) @ alpha * y_scale
    predictions = {
        "phase_only": np.zeros_like(y),
        "rbf_gp": rbf.reshape(y.shape),
        "linear_gp": x @ beta,
        "known_pd": x @ -np.asarray(FEEDBACK),
    }
    teacher_force = lane["teacher"] * masses
    true_delta_force = y*masses
    rms = lambda values: float(np.sqrt(np.mean(values**2)))
    return dict(
        start_ms=float(lane["times"][0]*1e3), end_ms=float(lane["times"][-1]*1e3),
        saved_frames=len(y), teacher_force_rms_n=rms(teacher_force),
        phase_departure_force_rms_n=rms(true_delta_force),
        force_audit_max_n=lane["force_audit_max_n"],
        models={name: {"force_rmse_n": rms((values-y)*masses),
                       "force_max_abs_error_n": float(np.max(np.abs((values-y)*masses)))}
                for name, values in predictions.items()},
    )


def export_half_step(path, end_ms, beta, wheel):
    native_step = .5e-6
    ref_meta, reference = reference_file(HALF_STEP / "inputs/target.bin")
    observed, cols = observed_file(HALF_STEP / "reference_feedback", wheel)
    count = round(end_ms*1e-3/OBSERVED_STEP_S)
    if not 0 < count <= len(observed):
        raise ValueError("Requested model horizon is outside the archived half-step coarse anchor")
    if not np.isclose(end_ms*1e-3, count*OBSERVED_STEP_S, rtol=0., atol=1e-14):
        raise ValueError("The half-step model horizon must be a multiple of 1 us")
    with path.open("xb") as stream:
        stream.write(struct.pack("<8siiqddd", b"W01GPA1\0", 403, len(wheel), count,
                                 OBSERVED_STEP_S, *beta))
        for first in range(0, count, 1024):
            rows = np.arange(first, min(count, first+1024))
            _, times, q, v, qr, vr = align(observed, cols, rows, ref_meta, reference, wheel, native_step)
            bias = -FEEDBACK[0]*(q-qr) - FEEDBACK[1]*(v-vr)
            np.column_stack((times, q, v, bias)).astype("<f8", copy=False).tofile(stream)
    return {"path": str(path), "frames": count, "requested_end_ms": end_ms,
            "last_update_ms": float(times[-1]*1e3),
            "step_s": native_step, "feedback_update_s": OBSERVED_STEP_S,
            "bytes": path.stat().st_size}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "gp_feedback_pilot_result.json")
    parser.add_argument("--stride", type=int, default=4, help="Sample one per this many 1-us observer rows")
    parser.add_argument("--train-points", type=int, default=384)
    parser.add_argument("--export-model", type=Path)
    parser.add_argument("--deploy-end-ms", type=float, default=90., help="Exclusive half-step rollout end")
    args = parser.parse_args()
    if args.stride < 1 or args.train_points < 4*len(TRAIN):
        parser.error("Use a positive stride and include at least four points per training replay")
    ref_meta, reference = reference_file(TARGET)
    dofs, _ = force_file(AVG6, b"W01NCF2\0")
    wheel = dofs[dofs["role"] == 1]
    if len(wheel) != 256:
        raise ValueError("Unexpected free wheel DOF count")
    start, stop = 77000, 90001
    anchor = load_lane(ANCHOR, AVG6, dofs, ref_meta, reference, start, stop, args.stride)
    trained = {name: load_lane(*src, dofs, ref_meta, reference, start, stop, args.stride)
               for name, src in TRAIN.items()}
    model = train_model(trained.values(), anchor, args.train_points)
    scores = {}
    for name, src in TEST.items():
        # Exclude the pulse replays' shared pre-perturbation prefix from held-out scoring.
        first = start + ((78350-start)//args.stride+1)*args.stride if name.startswith("native_pulse_") else start
        lane = load_lane(*src, dofs, ref_meta, reference, first, stop, args.stride)
        scores[name] = score_lane(lane, anchor, model, wheel["mass"])
        print(f"{name}: {scores[name]['saved_frames']} frames", flush=True)
    export = export_half_step(args.export_model, args.deploy_end_ms, model[2], wheel) if args.export_model else None
    result = {
        "scope": "Offline same-W01 lane transfer of a known PD teacher; no autonomous rollout or unseen F2 case.",
        "state_inputs": "Coarse wheel position and old staggered velocity at force update, external DOF and known clock.",
        "phase_anchor": "Archived stable coarse q/v and an offline teacher acceleration bias at each shared phase, also used by the phase-only baseline.",
        "deployment_limitation": "The phase bias embeds offline F2 information; no live fine-state read is required, but a new phase bias has not been predicted for a new case.",
        "source_integration_step_us": QUARTER_STEP_S*1e6,
        "sampling_interval_us": args.stride,
        "training": {name: {"frames": len(lane["times"]), "start_ms": float(lane["times"][0]*1e3),
                            "end_ms": float(lane["times"][-1]*1e3), "force_audit_max_n": lane["force_audit_max_n"]}
                     for name, lane in trained.items()},
        "anchor_force_audit_max_n": anchor["force_audit_max_n"],
        "training_gp_scalar_samples": len(model[3]),
        "linear_gp_beta_q_s2": float(model[2][0]),
        "linear_gp_beta_v_s1": float(model[2][1]),
        "held_out_whole_replays": scores,
        "half_step_model": export,
    }
    write_status(args.output, result)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
