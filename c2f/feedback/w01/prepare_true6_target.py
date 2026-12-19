"""Prepare a fixed 6-us W01NAT2 target from the saved F2 trajectory."""

import argparse
from bisect import bisect_left, bisect_right
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator


DT = 6e-6
MAGIC = b"W01NAT2\0"
REFERENCE = Path("FEM/v016_learning/wheel_obstacle_w01/reference_v03")
PREFIX = np.dtype([("cycle", "<i4"), ("tt", "<f8"), ("dt1", "<f8"), ("dt2", "<f8"),
                   ("theta_q", "<f8"), ("theta_minus", "<f8"), ("theta_plus", "<f8"),
                   ("omega_minus", "<f8"), ("omega_plus", "<f8")])


def clock(end_s):
    if not np.isfinite(end_s) or not 0 < end_s <= 0.130:
        raise ValueError("The 6-us W01 end time must be within (0, 0.130] s")
    times = [0.0]
    while times[-1] <= end_s:
        times.append(times[-1] + DT)
    return np.array(times)


def sample_f2(source, meta, slots, times):
    file = source / "selected_states.bin"
    width = 1 + 4 * len(meta["selected_nodes"])
    rows, remainder = divmod(file.stat().st_size, width * 8)
    if remainder or rows < 3:
        raise ValueError("The F2 selected-state file has an invalid extent")
    data = np.memmap(file, dtype="<f8", mode="r", shape=(rows, width))
    saved_times = data[:, 0]
    source_end = float(saved_times[-1])
    if saved_times[0] != 0 or not np.isfinite(source_end) or times[-1] > source_end:
        raise ValueError("The saved F2 clock does not cover the native target through its ghost position")
    columns = (1 + 4 * slots[:, None] + np.arange(2)).ravel()
    q = np.empty((len(times), len(slots), 2))
    # Two sample halo points preserve the derivatives of the original F2 PCHIP.
    chunk = 256
    for start in range(0, len(times), chunk):
        stop = min(start + chunk, len(times))
        query = times[start:stop]
        lo = max(0, bisect_right(saved_times, query[0]) - 3)
        hi = min(rows, bisect_left(saved_times, query[-1]) + 3)
        local_times = saved_times[lo:hi]
        increments = np.diff(local_times)
        if not np.isfinite(local_times).all() or np.any(increments <= 0) or np.max(abs(increments - 1e-6)) > 1e-11:
            raise ValueError("The F2 selected-state clock does not match the verified saved clock")
        indices = np.arange(lo, hi)[:, None]
        values = data[indices, columns].reshape(hi - lo, len(slots), 2)
        q[start:stop] = PchipInterpolator(local_times, values, axis=0, extrapolate=False)(query)
        if start % (chunk * 32) == 0 or stop == len(times):
            print(f"Prepared F2 positions for {stop}/{len(times)} native 6-us records", flush=True)
    if not np.isfinite(q).all():
        raise ValueError("The reconstructed F2 target has nonfinite positions")
    return q, source_end


def planar_increment(angle_step):
    square = np.maximum(1e-10, angle_step * angle_step)
    radius = np.sqrt(square)
    return np.arctan2(angle_step * np.sin(radius) * radius, np.cos(radius) * square)


def prescribed(coarse, times, center_x0):
    # Evaluate FIXVEL at the native midpoint and accumulate DEPLA and ROTBMR
    # updates in the original order. Neither drive is copied from the 0.25-us run.
    lines = (coarse / "CONTACT_0000.rad").read_text().splitlines()
    start = lines.index("/FUNCT/2") + 2
    stop = next(i for i in range(start, len(lines)) if lines[i].startswith("/"))
    curve = np.array([[float(row[:20]), float(row[20:40])] for row in lines[start:stop]])
    if len(curve) < 2 or np.any(np.diff(curve[:, 0]) <= 0):
        raise ValueError("Unexpected prescribed W01 drive curve")
    for number, axis, factor in ((1, "X", 2.0), (2, "ZZ", -40.0)):
        loc = lines.index(f"/IMPVEL/{number}")
        if lines[loc + 2].split()[:2] != ["2", axis] or list(map(float, lines[loc + 3].split())) != [1., factor, 0., 1.]:
            raise ValueError("Unexpected prescribed W01 IMPVEL card")

    vx_plus = 2.0 * np.interp(times + DT / 2, curve[:, 0], curve[:, 1])
    omega_plus = -20.0 * vx_plus
    omega_minus = np.r_[0., omega_plus[:-1]]
    center_x = np.cumsum(np.r_[center_x0, DT * vx_plus[:-1]])
    theta = np.cumsum(planar_increment(omega_minus * DT))
    theta_plus = theta + .5 * planar_increment(omega_plus * DT)
    theta_minus = np.r_[0., theta_plus[:-1]]
    return center_x, vx_plus, theta, theta_minus, theta_plus, omega_minus, omega_plus


def rotate(radii, theta):
    c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
    return np.stack((c * radii[:, 0] - s * radii[:, 1],
                     s * radii[:, 0] + c * radii[:, 1]), axis=2)


def geometry_check(coarse, q, wheel, tread, angular_elements, radial_elements, geometry):
    contact = geometry.contact_model(coarse / "otto_gpts.dat")
    graph, _, _, curvature, road_error = geometry.fixed_road(contact.spline)
    quads = geometry.quad_connectivity(radial_elements + 1, angular_elements)
    corner, overlap, q8_dx, wheel_step = float("inf"), 0., 0., 0.
    for start in range(0, len(q), 512):
        stop = min(start + 512, len(q))
        states = q[start:stop]
        _, depths = geometry.edge_requirements(states[:, tread], contact.gauss, graph, road_error, 0)
        corner = min(corner, float(geometry.min_corner_cross(states[:, wheel], quads).min()))
        overlap = max(overlap, float(depths.max()))
        path = q[max(0, start - 1):stop]
        dx = np.diff(path[:, tread, 0], axis=0)
        for weight in (1 + contact.gauss[[0, -1]]) / 2:
            jump = (1 - weight) * dx + weight * np.roll(dx, -1, axis=1)
            q8_dx = max(q8_dx, float(np.abs(jump).max(initial=0.)))
        jumps = np.linalg.norm(np.diff(path[:, wheel], axis=0), axis=-1)
        wheel_step = max(wheel_step, float(jumps.max(initial=0.)))
    upper = overlap + curvature * q8_dx**2 / 8
    lower = corner - wheel_step**2
    guard = 8 * contact.transition
    if upper >= guard or lower <= 0:
        raise ValueError(f"6-us target geometry exceeds capture limits: overlap {upper:.9g} m, corner {lower:.9g} m²")
    return {"maximum_native_q8_vertical_overlap_upper_m": overlap, "between_frame_overlap_upper_m": upper,
            "native_penetration_hard_guard_m": guard, "min_native_corner_cross_m2": corner,
            "between_frame_corner_cross_lower_m2": lower}


def prepare(repo: Path, output: Path, end_s: float = .130) -> dict:
    reference = repo / REFERENCE
    source = reference / "F2_candidate_01"
    coarse = reference / "revisions/c64r2/C64R2_raw_01"
    if output.exists():
        raise FileExistsError(f"6-us target output already exists: {output}")
    sys.path.insert(0, str(reference / "probe"))
    import contact_feasible_preview as geometry
    import prepare_target_w01 as existing

    sm, cm = existing.metadata(source), existing.metadata(coarse)
    if sm["level"] != "F2" or cm["level"] != "C64R2":
        raise ValueError("The 6-us W01 target requires F2 and C64R2")
    if (source / "exit_code.txt").read_text().strip() != "0" or "NORMAL TERMINATION" not in (source / "engine.log").read_text():
        raise ValueError("The F2 source has no completed native run")
    header, source_slots, _, _, mapping = existing.layout(source, coarse, sm, cm)
    moving = header[header["role"] != existing.FIXED]
    slots = {int(node): index for index, node in enumerate(moving["id"])}
    hub = slots[cm["hub_id"]]
    inner = np.array([slots[node] for node in cm["hub_secondary_nodes"]])
    wheel = np.array([slots[node] for node in cm["wheel_nodes"]])
    tread = np.array([slots[node] for node in cm["slave_nodes"][:-1]])
    initial = np.column_stack((moving["x0"], moving["y0"]))
    radii = initial[inner] - initial[hub]
    active = np.repeat((moving["role"] == existing.FREE)[:, None], 2, axis=1)
    active[hub, 1] = True
    if (len(header), len(moving), int(active.sum())) != (403, 193, 257):
        raise ValueError("The 6-us W01 target does not have the verified C64R2 dimensions")

    times = clock(end_s)
    q, source_end = sample_f2(source, sm, source_slots, times)
    center_x, vx_plus, theta, theta_minus, theta_plus, omega_minus, omega_plus = prescribed(coarse, times, initial[hub, 0])
    q[:, hub, 0] = center_x
    q[:, inner] = q[:, hub:hub + 1] + rotate(radii, theta)
    initial_snap = float(np.max(abs(q[0] - initial)))
    if initial_snap > existing.COORD_ATOL:
        raise ValueError(f"The restricted F2 initial state differs from C64R2 by {initial_snap:.9g} m")
    q[0] = initial
    # Every captured cell has a successor position. The final ghost's outgoing
    # free velocity is unused by the probe. F2 need not extend one cell past it.
    vp = np.empty_like(q)
    vp[:-1] = np.diff(q, axis=0) / DT
    vp[-1] = vp[-2]
    vp[:, hub, 0] = vx_plus
    half_radii = rotate(radii, theta_plus)
    tangents = np.stack((-half_radii[:, :, 1], half_radii[:, :, 0]), axis=2)
    vp[:, inner] = vp[:, hub:hub + 1] + omega_plus[:, None, None] * tangents
    vm = np.concatenate((np.zeros_like(vp[:1]), vp[:-1]))
    closure = float(np.max(abs(np.diff(q[:, active], axis=0) - DT * vp[:-1, active])))
    if closure > 1e-18:
        raise ValueError(f"The 6-us target violates the native free-coordinate closure by {closure:.9g} m")
    evidence = geometry_check(coarse, q, wheel, tread, cm["angular_elements"], cm["radial_elements"], geometry)

    output.mkdir(parents=True, exist_ok=False)
    target = output / "w01_target.bin"
    part = target.with_suffix(".part")
    abi = np.dtype(PREFIX.descr + [("data", "<f8", (len(moving), 6))])
    if abi.itemsize != 68 + 48 * len(moving):
        raise ValueError("The target ABI contains unexpected padding")
    digest = hashlib.sha256()
    with part.open("xb") as stream:
        packed = struct.pack("<8siiqq", MAGIC, len(header), len(moving), len(times), len(times) - 1)
        for data in (packed, header.tobytes()):
            stream.write(data)
            digest.update(data)
        for start in range(0, len(times), 512):
            stop = min(start + 512, len(times))
            frames = np.empty(stop - start, dtype=abi)
            region = slice(start, stop)
            frames["cycle"] = np.arange(start, stop)
            frames["tt"] = times[region]
            frames["dt1"] = DT
            if start == 0:
                frames["dt1"][0] = 0.
            frames["dt2"] = DT
            for name, values in (("theta_q", theta), ("theta_minus", theta_minus), ("theta_plus", theta_plus),
                                 ("omega_minus", omega_minus), ("omega_plus", omega_plus)):
                frames[name] = values[region]
            frames["data"] = np.concatenate((q[region], vm[region], vp[region]), axis=2)
            data = frames.tobytes()
            stream.write(data)
            digest.update(data)
    expected_bytes = 32 + 24 * len(header) + abi.itemsize * len(times)
    if part.stat().st_size != expected_bytes:
        raise ValueError("The serialized 6-us target has the wrong length")
    part.rename(target)
    result = {"schema": "w01-6us-native-target-v1", "format": "W01NAT2", "source": str(source),
              "coarse_topology": str(coarse), "target": str(target), "sha256": digest.hexdigest(),
              "bytes": expected_bytes, "native_dt_s": DT, "requested_probe_end_s": end_s,
              "capture_count": len(times) - 1, "record_count": len(times), "n_total": len(header),
              "n_moving": len(moving), "active_dofs": int(active.sum()), "mapping": mapping,
              "last_capture_tt_s": float(times[-2]), "ghost_position_time_s": float(times[-1]),
              "last_saved_f2_time_s": source_end, "max_active_position_update_closure_m": closure,
              "max_initial_position_snap_m": initial_snap,
              "serialized_shared_velocity_endpoints_bitwise_equal": True,
              "geometry_evidence": evidence,
              "positions": "Active components unrestricted in contact, with F2 PCHIP at actual accumulated 6-us native times.",
              "prescribed_boundary": "Original deck FIXVEL at the native midpoint, DEPLA and ROTBMR increments, rigid inner reconstruction.",
              "ghost_velocity": "The last ghost's outgoing active velocity is unused; its incoming velocity matches the preceding capture bitwise."}
    (output / "target_audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("target", "sha256", "capture_count", "last_capture_tt_s", "ghost_position_time_s")}), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--end-s", type=float, default=.130)
    args = parser.parse_args()
    prepare(args.repo.resolve(), args.output.resolve(), args.end_s)
