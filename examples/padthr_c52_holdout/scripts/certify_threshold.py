"""Independent threshold reference runs and comparisons; preserve existing runs.

The two run variants are explicitly authorized reference checks. Physical model
and contact settings are inherited unchanged from threshold.py.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("threshold_certification_model", ROOT / "threshold.py")
model_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(model_module)
base = model_module.base
ORIGINAL_BUILD_MODEL = model_module.build_model


def build_reference_model(refine=1, *args, **kwargs):
    """Extend the common threshold model to one more mesh refinement."""
    if refine != 16 or kwargs.get('wide_angle', False):
        return ORIGINAL_BUILD_MODEL(refine, *args, **kwargs)
    previous = ORIGINAL_BUILD_MODEL(8, *args, **kwargs)
    model = base.mesh(16, float(previous["tilt_deg"]))
    inherited = ("terrain_xyz_m", "terrain_quads", "ground_profile_m", "bump_height_m",
                 "bump_width_m", "bump_center_m", "terrain_step_m", "tilt_deg")
    model.update({key: previous[key].copy() for key in inherited})
    model["terrain_node_ids"] = np.arange(len(model["initial_m"]) + 1,
                                          len(model["initial_m"]) + len(model["terrain_xyz_m"]) + 1)
    exposed = [np.unique(np.r_[g[0], g[:-1, 0], g[:-1, -1]]) for g in model["grid"]]
    model.update(heel_contact_nodes=exposed[0], fore_contact_nodes=exposed[1], refinement=np.array(16))
    common = model["grid"][:, ::2, ::2].ravel()
    if not np.array_equal(model["initial_m"][common], previous["initial_m"][:-1]):
        raise ValueError("F16 coordinates are not exactly nested in the F8 material grid")
    if not np.array_equal(model["initial_m"][-1], previous["initial_m"][-1]):
        raise ValueError("F16 plate master changed")
    return model


model_module.build_model = build_reference_model


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def execute(folder, executable, arguments, log_name, timeout, threads=1):
    env = os.environ.copy()
    rad = base.RADIOSS
    env.update(OPENRADIOSS_PATH=str(rad), RAD_CFG_PATH=str(rad / "hm_cfg_files"),
               RAD_H3D_PATH=str(rad / "extlib/h3d/lib/win64"), KMP_STACKSIZE="400m",
               OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE", KMP_AFFINITY="disabled",
               OPENBLAS_NUM_THREADS="1")
    libraries = ("exec", "extlib/hm_reader/win64", "extlib/intelOneAPI_runtime/win64", "extlib/h3d/lib/win64")
    env["PATH"] = os.pathsep.join([*(str(rad / p) for p in libraries), env["PATH"]])
    command = [str(rad / "exec" / executable), *arguments]
    begin = time.perf_counter()
    with (folder / log_name).open("wb") as stream:
        subprocess.run(command, cwd=folder, env=env, stdout=stream,
                       stderr=subprocess.STDOUT, check=True, timeout=timeout)
    return dict(command=command, elapsed_s=time.perf_counter() - begin, timeout_s=timeout,
                requested_openmp_threads=threads, omp_dynamic=False, kmp_affinity="disabled",
                executable_sha256=sha(command[0]))


def run(args):
    folder = ROOT / "runs" / args.name
    if folder.exists():
        raise FileExistsError(f"Preserving existing directory: {folder}")
    receipt = model_module.prepare(folder, refine=args.refine, dt=args.dt,
                                   end=args.end, history_dt=args.history_dt, tilt_deg=args.tilt_deg)
    receipt.update(reference_role="mesh refinement" if args.refine >= 8 else "time-step halving",
                   authorization="User explicitly authorized these finer-mesh and half-step reference runs.",
                   certification_driver_sha256=sha(__file__), status="prepared_reference_check",
                   requested_openmp_threads=args.threads,
                   geometry_construction="Original mesh and exact cached F8 terrain; F16 common nodes exactly nested" if args.refine == 16 else "Original threshold mesh")
    for name in ("threshold.py", "run.py", "certify_threshold.py"):
        (folder / (name + ".source_snapshot")).write_bytes((ROOT / name).read_bytes())
    write_json(folder / "receipt.json", receipt)
    print(json.dumps(dict(status="starting", folder=str(folder), refine=args.refine,
                          tilt_deg=args.tilt_deg, requested_dt_s=args.dt, history_dt_s=args.history_dt,
                          score_end_s=args.end)), flush=True)
    try:
        receipt["starter_execution"] = execute(folder, "starter_win64.exe",
                                                ["-i", "PADTHR_0000.rad", "-np", "1", "-nt", str(args.threads)],
                                                "starter.log", args.timeout, args.threads)
        listing = (folder / "PADTHR_0000.out").read_text(errors="replace")
        errors = re.findall(r"(\d+)\s+ERROR\(S\)", listing)
        if not errors or int(errors[-1]) != 0:
            raise RuntimeError("Starter did not report zero errors")
        receipt["starter_warning_ids"] = sorted(set(re.findall(r"WARNING ID\s*:\s*(\d+)", listing)))
        receipt["status"] = "engine_running"
        write_json(folder / "receipt.json", receipt)
        print(json.dumps(dict(status="engine_running", name=args.name)), flush=True)
        receipt["engine_execution"] = execute(folder, "engine_win64.exe", ["-i", "PADTHR_0001.rad", "-nt", str(args.threads)],
                                               "engine.log", args.timeout, args.threads)
        audit = model_module.export(folder)
        native_t, glob, _ = base.history(folder / "PADTHRT01")
        receipt.update(status="reference_run_completed", actual_dt_range_s=[float(glob[:, 6].min()), float(glob[:, 6].max())],
                       native_history_time_range_s=[float(native_t[0]), float(native_t[-1])],
                       native_history_sample_count=len(native_t), t01_sha256=sha(folder / "PADTHRT01"),
                       checks=audit["checks"], reference_certified=False)
        print(json.dumps({k: receipt[k] for k in ("status", "actual_dt_range_s", "native_history_sample_count", "checks")}), flush=True)
    except BaseException as error:
        receipt.update(status="reference_run_failed", error=repr(error))
        raise
    finally:
        write_json(folder / "receipt.json", receipt)


def sample_block(clock, block, query, columns):
    """Read only the needed native rows and columns from a memory-mapped T01."""
    if query[0] < clock[0] - 1e-12 or query[-1] > clock[-1] + 1e-12:
        raise ValueError("Requested scoring grid is not covered by the native clock")
    right = np.clip(np.searchsorted(clock, query, side="right"), 1, len(clock) - 1)
    left = right - 1
    weight = (query - clock[left]) / (clock[right] - clock[left])
    lo = block[left[:, None], np.asarray(columns)[None, :], :].astype(float)
    hi = block[right[:, None], np.asarray(columns)[None, :], :].astype(float)
    return lo + weight[:, None, None] * (hi - lo)


def common_material_ids(model, refinement):
    own = (model["grid"].shape[1] - 1) // 4
    if own % refinement:
        raise ValueError("Requested common material grid is not nested")
    stride = own // refinement
    ids = model["grid"][:, ::stride, ::stride].ravel()
    return np.r_[ids, int(model["master"])]


def load_for_comparison(folder, time_grid, common_refinement=4, *, preload=False):
    folder = Path(folder)
    with np.load(folder / "model.npz", allow_pickle=False) as source:
        model = {key: source[key] for key in source.files}
    ids = common_material_ids(model, common_refinement)
    initial = model["initial_m"][ids]
    with (folder / "receipt.json").open(encoding="utf-8") as source:
        receipt = json.load(source)
    t, glob, groups = base.history(folder / "PADTHRT01", preload=preload)
    if groups[4]["codes"][:4] != [1, 2, 4, 5]:
        raise ValueError("Expected DX/DY/VX/VY in native motion history")
    lookup = {int(node): i for i, node in enumerate(groups[4]["entity_ids"])}
    columns = [lookup[int(node) + 1] for node in ids]
    raw = groups[4]["data"]
    q = sample_block(t, raw[..., :2], time_grid, columns)
    velocity_clock = t - .5 * glob[:, 6]
    if not np.all(np.diff(velocity_clock) > 0):
        raise ValueError("Native half-step velocity clock is not monotone")
    v = sample_block(velocity_clock, raw[..., 2:4], time_grid, columns)
    x = initial[None] + q
    shape = (2, 4 * common_refinement + 1, 13 * common_refinement + 1)
    grid = np.arange(len(ids) - 1).reshape(shape)
    a, b = int(grid[0, -1, 0]), int(grid[1, -1, -1])
    separation, relative_velocity = x[:, b] - x[:, a], v[:, b] - v[:, a]
    omega = (separation[:, 0] * relative_velocity[:, 1] - separation[:, 1] * relative_velocity[:, 0]) / (separation**2).sum(axis=1)
    angle = np.unwrap(np.arctan2(separation[:, 1], separation[:, 0]))
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    def rotate(values):
        return np.stack((c * values[..., 0] + s * values[..., 1],
                         -s * values[..., 0] + c * values[..., 1]), axis=-1)
    radius = x[:, :-1] - x[:, -1, None]
    rigid_v = v[:, -1, None] + omega[:, None, None] * np.stack((-radius[..., 1], radius[..., 0]), axis=-1)
    local_x = rotate(radius)
    local_v = rotate(v[:, :-1] - rigid_v)
    bottom = grid[:, 0, :]
    bottom_change = local_x[:, bottom, 1] - local_x[0, bottom, 1]
    free = np.ones(shape, dtype=bool)
    free[:, -1] = False
    impulse = np.zeros((len(t), 2, 2))
    impulse[:, 0, 1] = -base.channels(groups[3], [2], [1])[:, 0, 0]
    impulse[:, 1] = -base.channels(groups[5], [1, 2], [2])[:, 0]
    impulse -= impulse[:1]
    score_impulse = np.stack([[np.interp(time_grid, t, impulse[:, pad, axis]) for axis in range(2)] for pad in range(2)], axis=1).transpose(2, 1, 0)
    # Own full bottom row captures maxima that the common grid may miss.
    own_bottom_ids = model["grid"][:, 0, :].ravel()
    own_columns = [lookup[int(node) + 1] for node in own_bottom_ids]
    own_q = sample_block(t, raw[..., :2], time_grid, own_columns)
    own_radius = model["initial_m"][own_bottom_ids][None] + own_q - x[:, -1, None]
    own_local_y = rotate(own_radius)[..., 1].reshape(len(time_grid), 2, -1)
    own_bottom_change = own_local_y - own_local_y[:1]
    own_local_initial = model["local_m"][own_bottom_ids, 0].reshape(2, -1)
    mean_compression = np.stack([np.trapz(own_bottom_change[:, j], own_local_initial[j], axis=1) /
                                 np.ptp(own_local_initial[j]) for j in range(2)], axis=1)
    audit_path = folder / "audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else None
    starter = (folder / "PADTHR_0000.rad").read_text(encoding="ascii")
    canonical = model_module.build_starter(model)
    engine_listing = (folder / "PADTHR_0001.out").read_text(errors="replace")
    thread_records = re.findall(r"NUMBER OF THREADS PER DOMAIN\s+(\d+)", engine_listing)
    score = t <= time_grid[-1] + 1e-12
    ledger = glob[:, [0, 1, 7, 9, 10, 11]].sum(axis=1) - glob[:, 8]
    initial_kinetic = .5 * base.cell_mass(model).sum() * base.SPEED**2
    result = dict(name=folder.name, folder=str(folder.resolve()), initial=initial, grid=grid, free=free.ravel(),
                  common_refinement=common_refinement,
                  ground_profile_m=model["ground_profile_m"],
                  global_q=q[:, :-1], global_v=v[:, :-1], global_v_change=v[:, :-1] - v[:1, :-1],
                  local_q=local_x - local_x[:1], local_v=local_v - local_v[:1],
                  plate_q=q[:, -1], plate_v=v[:, -1], plate_angle_change=angle - angle[0], omega=omega,
                  max_compression=own_bottom_change.max(axis=-1), mean_compression=mean_compression,
                  common_max_compression=bottom_change.max(axis=-1), impulse=score_impulse,
                  metadata=dict(receipt=receipt, audit=audit, raw_t01_sha256=sha(folder / "PADTHRT01"),
                                starter_sha256=sha(folder / "PADTHR_0000.rad"),
                                canonical_starter_exact_match=starter == canonical,
                                canonical_threshold_source_sha256=sha(ROOT / "threshold.py"),
                                actual_dt_range_s=[float(glob[:, 6].min()), float(glob[:, 6].max())],
                                raw_history_samples=len(t), maximum_position_sample_interval_s=float(np.diff(t).max()),
                                native_history_time_range_s=[float(t[0]), float(t[-1])],
                                native_normal_termination="NORMAL TERMINATION" in engine_listing,
                                native_openmp_threads=int(thread_records[-1]) if thread_records else None,
                                native_parallel_arithmetic_on="PARALLEL ARITHMETIC ON" in engine_listing,
                                requested_step_cap_respected=bool(np.all(glob[:, 6] <= receipt["dt_s"] * (1 + 1e-6))),
                                native_stable_step_below_requested_cap=bool(float(glob[:, 6].min()) < receipt["dt_s"] * (1 - 1e-3)),
                                scoring_energy_ledger_residual_over_initial_kinetic=float(np.abs(ledger[score] - ledger[0]).max() / initial_kinetic),
                                velocity_clock="native position time minus half actual native dt",
                                maximum_bonded_local_velocity_m_s=float(np.linalg.norm(local_v[:, grid[:, -1, :].ravel()], axis=-1).max())))
    result["metadata"]["contact_events"] = contact_events(result, time_grid)
    return result


def contact_events(run, time_grid):
    result = {}
    for interval in (.0001, .00002):
        edges = np.arange(round(time_grid[-1] / interval) + 1) * interval
        item = {}
        for pad, name in enumerate(("heel", "forefoot")):
            impulse = np.interp(edges, time_grid, run["impulse"][:, pad, 1])
            force = np.diff(impulse) / np.diff(edges)
            thresholds = {}
            for threshold in (.1, 1.):
                active = force >= threshold
                starts = np.flatnonzero(active[:-1] & active[1:])
                last = np.flatnonzero(active)
                thresholds[f"{threshold:g}N"] = dict(
                    first_two_consecutive_bins_start_s=float(edges[starts[0]]) if len(starts) else None,
                    first_bin_center_s=float(.5 * (edges[starts[0]] + edges[starts[0] + 1])) if len(starts) else None,
                    last_active_bin_edges_s=[float(edges[last[-1]]), float(edges[last[-1] + 1])] if len(last) else None)
            item[name] = thresholds
        result[f"{interval * 1e6:g}us_impulse_means"] = item
    return result


def rms_metrics(candidate, reference, time_grid, vector=True):
    error = candidate - reference
    power = (error**2).sum(axis=-1) if vector else error**2
    ref_power = (reference**2).sum(axis=-1) if vector else reference**2
    if power.ndim > 1:
        power, ref_power = power.mean(axis=1), ref_power.mean(axis=1)
    duration = time_grid[-1] - time_grid[0]
    rms = float(np.sqrt(np.trapz(power, time_grid) / duration))
    reference_rms = float(np.sqrt(np.trapz(ref_power, time_grid) / duration))
    norm_error = np.linalg.norm(error, axis=-1) if vector else np.abs(error)
    return dict(rms_error=rms, reference_rms=reference_rms,
                relative_rms_percent=100 * rms / reference_rms if reference_rms > 1e-12 else None,
                maximum_error=float(norm_error.max()))


def force_metrics(candidate, reference, time_grid, start, end, interval):
    edges = np.arange(round((end - start) / interval) + 1) * interval + start
    def resample(run):
        at_edges = np.stack([[np.interp(edges, time_grid, run["impulse"][:, pad, axis])
                              for axis in range(2)] for pad in range(2)], axis=1).transpose(2, 1, 0)
        return np.diff(at_edges, axis=0) / np.diff(edges)[:, None, None], at_edges[-1] - at_edges[0]
    cf, ci = resample(candidate)
    rf, ri = resample(reference)
    result = {}
    for pad, name in enumerate(("heel", "forefoot")):
        difference = cf[:, pad, 1] - rf[:, pad, 1]
        ref_rms = float(np.sqrt(np.mean(rf[:, pad, 1]**2)))
        rms = float(np.sqrt(np.mean(difference**2)))
        cp, rp = float(cf[:, pad, 1].max()), float(rf[:, pad, 1].max())
        result[name] = dict(vertical_rms_error_n=rms, reference_vertical_rms_n=ref_rms,
                            relative_vertical_rms_percent=100 * rms / ref_rms if ref_rms > .001 else None,
                            candidate_vertical_peak_n=cp, reference_vertical_peak_n=rp,
                            signed_peak_difference_percent=100 * (cp - rp) / abs(rp) if abs(rp) > .001 else None,
                            candidate_xy_impulse_ns=ci[pad].tolist(), reference_xy_impulse_ns=ri[pad].tolist(),
                            vertical_impulse_difference_percent=100 * (ci[pad, 1] - ri[pad, 1]) / abs(ri[pad, 1]) if abs(ri[pad, 1]) > 1e-6 else None)
    return result


def compare_pair(candidate, reference, time_grid):
    coord_difference = float(np.abs(candidate["initial"] - reference["initial"]).max())
    if coord_difference > 1e-12:
        raise ValueError(f"Initial common material coordinates differ: {coord_difference}")
    if not np.array_equal(candidate["ground_profile_m"], reference["ground_profile_m"]):
        raise ValueError("Terrain contact facets differ between reference runs")
    setting_keys = ("tilt_deg", "bump_height_mm", "bump_support_width_mm", "bump_center_global_x_mm",
                    "terrain_step_mm", "gap_cap_per_side_m", "stiffness_scale", "numerical_contact_viscosity",
                    "ground_contact_support_young_pa", "ground_contact_support_thickness_m")
    c_receipt, r_receipt = candidate["metadata"]["receipt"], reference["metadata"]["receipt"]
    different = [key for key in setting_keys if key in c_receipt and key in r_receipt and c_receipt[key] != r_receipt[key]]
    if different:
        raise ValueError(f"Physical/contact settings differ: {different}")
    if not all(r["metadata"]["canonical_starter_exact_match"] for r in (candidate, reference)):
        raise ValueError("Starter differs from the exact shared canonical physical/contact model")
    result = dict(candidate=candidate["name"], reference=reference["name"],
                  common_material_nodes=len(candidate["free"]), free_material_nodes=int(candidate["free"].sum()),
                  maximum_initial_coordinate_difference_m=coord_difference,
                  terrain_exactly_identical=True, canonical_starters_exact_match=True,
                  compared_physical_contact_setting_keys=list(setting_keys), windows={})
    for label, start, end in (("whole", 0., .0122), ("forefoot_touch", .0069, .0078),
                              ("dual_support", .0072, .0119), ("rear_release_guard", .0119, .0122)):
        use = np.flatnonzero((time_grid >= start - 1e-12) & (time_grid <= end + 1e-12))
        times = time_grid[use]
        stride = candidate["common_refinement"]
        c_subset = candidate["grid"][:, :-1:stride, ::stride].ravel()
        window = dict(start_s=start, end_s=end, samples=len(times), free_material={},
                      coarse_shared_free_material={}, coarse_shared_free_material_nodes=len(c_subset))
        for key in ("global_q", "global_v", "global_v_change", "local_q", "local_v"):
            window["free_material"][key] = rms_metrics(candidate[key][use][:, candidate["free"]],
                                                        reference[key][use][:, reference["free"]], times)
            window["coarse_shared_free_material"][key] = rms_metrics(candidate[key][use][:, c_subset],
                                                                       reference[key][use][:, c_subset], times)
        for key in ("plate_q", "plate_v"):
            window[key] = rms_metrics(candidate[key][use], reference[key][use], times)
        for key in ("plate_angle_change", "omega"):
            window[key] = rms_metrics(candidate[key][use], reference[key][use], times, vector=False)
            window[key].update(candidate_maximum_absolute=float(np.abs(candidate[key][use]).max()),
                               reference_maximum_absolute=float(np.abs(reference[key][use]).max()))
        window["peak_compression"] = {}
        for pad, name in enumerate(("heel", "forefoot")):
            item = {}
            for key in ("max_compression", "mean_compression", "common_max_compression"):
                cp, rp = float(candidate[key][use, pad].max()), float(reference[key][use, pad].max())
                item[key] = dict(candidate_m=cp, reference_m=rp, difference_m=cp - rp,
                                 signed_difference_percent=100 * (cp - rp) / abs(rp) if abs(rp) > 1e-8 else None)
            window["peak_compression"][name] = item
        window["force_100us_impulse_means"] = force_metrics(candidate, reference, time_grid, start, end, .0001)
        window["force_20us_impulse_means"] = force_metrics(candidate, reference, time_grid, start, end, .00002)
        result["windows"][label] = window
    return result


def compare(args):
    output = ROOT / args.output
    if output.exists():
        raise FileExistsError(f"Preserving existing report: {output}")
    grid = np.arange(611) * 20e-6
    loaded = [load_for_comparison(ROOT / "runs" / name, grid, args.common_refinement) for name in args.runs]
    report = dict(status="reference_comparison_not_automatic_certification", score_end_s=.0122,
                  scoring_interval_s=20e-6, reference_certified=False,
                  common_material_refinement=args.common_refinement,
                  units={"global_q": "m", "local_q": "m", "global_v": "m/s", "global_v_change": "m/s",
                         "local_v": "m/s", "plate_q": "m", "plate_v": "m/s", "plate_angle_change": "rad",
                         "omega": "rad/s", "compression": "m", "impulse": "N s"},
                  definitions={"q": "displacement from the exact shared initial material coordinates",
                               "global_v": "physical velocity at common time; global_v_change also removes each initial velocity",
                               "local_v": "translation and endpoint-velocity-derived angular rigid motion removed at the same physical time",
                               "sampling": "linear interpolation of q and half-step v independently; native history resolution is reported",
                               "rms": "time-trapezoidal RMS vector norm, equal weights on common free material nodes",
                               "compression": "full own bottom row maximum and initial-material-x trapezoid weighted average; top row excluded from field metrics",
                               "force": "native cumulative contact impulse differences over common 100us and 20us bins; force on pads",
                               "scope": "No thresholds inferred or relaxed; all native checks, including failures, retained."},
                  runs={r["name"]: r["metadata"] for r in loaded}, comparisons=[],
                  comparison_driver_sha256=sha(__file__))
    for i in range(1, len(loaded)):
        report["comparisons"].append(compare_pair(loaded[0], loaded[i], grid))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    lines = ["# Threshold reference comparisons", "", "This report describes refinement checks; it does not automatically certify a reference.",
             "", "q and half-step v are aligned separately to a 20 microsecond physical-time grid over 0--12.2 ms.", "",
             "Run | native threads | actual dt (microseconds) | maximum energy-ledger residual (%)",
             "---|---:|---:|---:"]
    for name, meta in report["runs"].items():
        dt_low, dt_high = np.asarray(meta["actual_dt_range_s"]) * 1e6
        lines.append(f"{name} | {meta['native_openmp_threads']} | {dt_low:.8g}--{dt_high:.8g} | {100 * meta['scoring_energy_ledger_residual_over_initial_kinetic']:.6g}")
    lines += ["", "The complete JSON retains original audit checks, requested step caps, actual stable steps, contact events, forces, and source hashes.", ""]
    for pair in report["comparisons"]:
        lines += [f"## {pair['candidate']} against {pair['reference']}", "",
                  f"Common free material nodes: {pair['free_material_nodes']}.", "",
                  "Window | global q (%) | velocity change (%) | local q (%) | local v (%)", "---|---:|---:|---:|---:"]
        for name, window in pair["windows"].items():
            values = [window["free_material"][key]["relative_rms_percent"] for key in ("global_q", "global_v_change", "local_q", "local_v")]
            lines.append(name + " | " + " | ".join("n/a" if v is None else f"{v:.5g}" for v in values))
        lines += ["", "Coarse-grid shared free material nodes: 112.", "",
                  "Window | global q (%) | velocity change (%) | local q (%) | local v (%)", "---|---:|---:|---:|---:"]
        for name, window in pair["windows"].items():
            values = [window["coarse_shared_free_material"][key]["relative_rms_percent"] for key in ("global_q", "global_v_change", "local_q", "local_v")]
            lines.append(name + " | " + " | ".join("n/a" if v is None else f"{v:.5g}" for v in values))
        lines += [""]
    output.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(dict(output=str(output), comparisons=[dict(candidate=p["candidate"], reference=p["reference"],
                          windows={name: w["free_material"] for name, w in p["windows"].items()}) for p in report["comparisons"]]), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    p = sub.add_parser("run")
    p.add_argument("--name", required=True)
    p.add_argument("--refine", type=int, choices=(4, 8, 16), required=True)
    p.add_argument("--tilt-deg", type=float, default=model_module.TILT_DEG)
    p.add_argument("--dt", type=float, required=True)
    p.add_argument("--end", type=float, default=.0122)
    p.add_argument("--history-dt", type=float, default=20e-6)
    p.add_argument("--timeout", type=float, default=900.)
    p.add_argument("--threads", type=int, choices=(1, 2, 4, 8), default=1)
    p.set_defaults(function=run)
    p = sub.add_parser("compare")
    p.add_argument("--runs", nargs="+", required=True, help="First run is compared against each subsequent run")
    p.add_argument("--common-refinement", type=int, choices=(1, 4, 8), default=4)
    p.add_argument("--output", required=True, help="New JSON path relative to project directory")
    p.set_defaults(function=compare)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
