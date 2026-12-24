"""Run and validate the stock F16 reference for the PADTHR angle campaign."""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

import certify_threshold as cert
from threshold_contact_phases import event_report_from_impulse, validate_intervals


CASE = "PADTHR"
END = .074
DT_CAP = .4e-6
HISTORY_DT = 20e-6
NATIVE_TIMEOUT_S = 16000.
PHYSICAL_CHECKS = (
    "positive_jacobian", "heel_overlap_below_5um", "forefoot_overlap_below_5um",
    "all_forefoot_nodes_within_terrain", "rigid_bond_error_below_0p1um", "ground_fixed",
    "native_mass_error_below_1mg", "native_mass_constant", "ledger_residual_below_2pct",
    "momentum_residual_below_2pct", "both_pads_activate",
)
INPUT_FILES = (
    ("model.npz", "model_sha256"),
    (f"{CASE}_0000.rad", "starter_sha256"),
    (f"{CASE}_0001.rad", "engine_sha256"),
)
PHYSICS = {
    "bump_height_mm": 1.25,
    "bump_support_width_mm": 14.,
    "bump_center_global_x_mm": 54.,
    "terrain_step_mm": .25,
    "gap_cap_per_side_m": 1e-5,
    "stiffness_scale": 1.,
    "numerical_contact_viscosity": .05,
    "ground_contact_support_young_pa": cert.model_module.GROUND_E,
    "ground_contact_support_thickness_m": cert.model_module.GROUND_THICKNESS,
}


class FinePhysicalGateError(ValueError):
    """A completed, internally consistent F16 run failed its physical gate."""


def write_receipt(folder, receipt):
    destination = folder / "receipt.json"
    pending = destination.with_suffix(".json.tmp")
    pending.write_text(json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(destination)


def check_starter(folder):
    listing = (folder / f"{CASE}_0000.out").read_text(errors="replace")
    if re.findall(r"(\d+)\s+ERROR\(S\)", listing)[-1:] != ["0"]:
        raise ValueError(f"{folder}: F16 Starter did not report zero errors")
    return sorted(set(re.findall(r"WARNING ID\s*:\s*(\d+)", listing)))


def validate_artifacts(folder, angle, receipt, *, hash_history, end_s=END,
                       wide_angle=False, phase_mode='legacy'):
    expected = {
        "case": CASE, "status": "reference_run_completed", "refinement": 16, "tilt_deg": angle,
        "dt_s": DT_CAP, "end_s": end_s, "history_dt_s": HISTORY_DT, **PHYSICS,
    }
    for key, value in expected.items():
        if receipt.get(key) != value:
            raise ValueError(f"{folder}: F16 receipt has unexpected {key}: {receipt.get(key)!r}")
    geometry = receipt["geometry"]
    geometry_checks = geometry["checks"]
    if geometry["moving_q4"] != 26624 or not geometry_checks or any(x is not True for x in geometry_checks.values()):
        raise ValueError(f"{folder}: F16 reference has invalid geometry")
    if receipt.get('wide_angle_placement', False) is not wide_angle:
        raise ValueError(f'{folder}: F16 reference uses a different placement protocol')
    if receipt.get('phase_mode', 'legacy') != phase_mode:
        raise ValueError(f'{folder}: F16 reference uses a different contact phase protocol')
    for name, digest_key in INPUT_FILES:
        if cert.sha(folder / name) != receipt[digest_key]:
            raise ValueError(f"{folder}: archived F16 input has changed: {name}")
    if sorted(receipt["starter_warning_ids"]) != check_starter(folder):
        raise ValueError(f"{folder}: F16 Starter warnings disagree with the receipt")
    if "NORMAL TERMINATION" not in (folder / f"{CASE}_0001.out").read_text(errors="replace"):
        raise ValueError(f"{folder}: F16 Engine output lacks normal termination")

    checks = receipt["checks"]
    audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
    if audit["checks"] != checks:
        raise ValueError(f"{folder}: F16 receipt and physical audit disagree")
    if any(type(checks.get(name)) is not bool for name in PHYSICAL_CHECKS):
        raise ValueError(f'{folder}: F16 physical audit is missing a required boolean check')
    if phase_mode == 'multi':
        phase = receipt.get('fine_events')
        if not isinstance(phase, dict) or not isinstance(phase.get('sustained_forefoot_intervals_s'), list):
            raise ValueError(f'{folder}: F16 receipt lacks native forefoot phase evidence')
        validate_intervals(phase['sustained_forefoot_intervals_s'], 0., end_s)

    # F16 is stability limited below the .4 us cap. The old
    # requested_time_step audit tests equality, which is not the F16 contract.
    dt_min, dt_max = receipt["actual_dt_range_s"]
    start, stop = receipt["native_history_time_range_s"]
    samples = receipt["native_history_sample_count"]
    if not (math.isfinite(dt_min) and math.isfinite(dt_max) and 0. < dt_min <= dt_max <= DT_CAP * (1. + 1e-5)):
        raise ValueError(f"{folder}: F16 actual timestep violates the native cap")
    if (not math.isfinite(start) or not math.isfinite(stop) or abs(start) > 1e-12
            or stop - .5 * dt_max < end_s + HISTORY_DT - 1e-12
            or samples < round(end_s / HISTORY_DT) + 2):
        raise ValueError(f"{folder}: F16 history does not cover the last displacement and half-step velocity anchors")
    history_sha = receipt["t01_sha256"]
    if history_sha != audit["source_t01_sha256"] or (
            hash_history and cert.sha(folder / f"{CASE}T01") != history_sha):
        raise ValueError(f"{folder}: F16 history hash disagrees with its audit")

    failed = [name for name in PHYSICAL_CHECKS if checks[name] is False]
    if failed:
        raise FinePhysicalGateError(f"{folder}: F16 physical checks failed: {', '.join(failed)}")
    if phase_mode == 'multi' and not phase['sustained_forefoot_intervals_s']:
        raise FinePhysicalGateError(f'{folder}: F16 lacks sustained forefoot contact in the requested horizon')


def fine_native_check(folder, angle, *, end_s=END, wide_angle=False, phase_mode='legacy', hash_history=True):
    """Validate an archived or new F16 receipt, including its actual native files."""
    folder = Path(folder)
    receipt = json.loads((folder / "receipt.json").read_text(encoding="utf-8"))
    validate_artifacts(folder, float(angle), receipt, hash_history=hash_history, end_s=end_s,
                       wide_angle=wide_angle, phase_mode=phase_mode)
    return receipt


def _fine_events(time, groups, end_s):
    impulse = -np.column_stack((cert.base.channels(groups[3], [2], [1])[:, 0, 0],
                                cert.base.channels(groups[5], [2], [2])[:, 0, 0]))
    return event_report_from_impulse(time, impulse, end_s=end_s)


def run_fine(folder, angle, threads, *, timeout_s=None, end_s=END, wide_angle=False, phase_mode='legacy'):
    """Run and audit F16, optionally using the wide-angle contact protocol."""
    folder = Path(folder).resolve()
    angle, end_s = float(angle), float(end_s)
    if not math.isfinite(angle):
        raise ValueError("Landing angle must be finite")
    if (not 0. < end_s <= cert.model_module.MAX_END_S
            or not math.isclose(end_s/cert.base.FORCE_DT, round(end_s/cert.base.FORCE_DT), rel_tol=0., abs_tol=1e-8)):
        raise ValueError('The F16 horizon must end at a 100 us force bin boundary')
    if phase_mode not in ('legacy', 'multi'):
        raise ValueError(f'Unknown F16 contact phase mode: {phase_mode}')
    if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
        raise ValueError("OpenRadioss threads must be a positive integer")
    if timeout_s is None:
        timeout_s = NATIVE_TIMEOUT_S * max(1., end_s / END)
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("OpenRadioss timeout must be finite and positive")
    if folder.exists():
        raise FileExistsError(f"Preserving existing F16 directory: {folder}")

    receipt = dict(case=CASE, tilt_deg=angle, refinement=16, dt_s=DT_CAP, end_s=end_s,
                   history_dt_s=HISTORY_DT, requested_openmp_threads=threads)
    if phase_mode != 'legacy':
        receipt['phase_mode'] = phase_mode
    prepared = False
    try:
        receipt.update(cert.model_module.prepare(folder, refine=16, dt=DT_CAP,
                                                end=end_s, history_dt=HISTORY_DT, tilt_deg=angle,
                                                wide_angle=wide_angle))
        prepared = True
        receipt.update(status="starter_running",
                       reference_role="F16 PADTHR angle sample with stock native physical audit",
                       run_authorization="PADTHR one-dimensional angle campaign after the coarse mesh gate",
                       certification_driver_sha256=cert.sha(Path(__file__)),
                       requested_openmp_threads=threads)
        write_receipt(folder, receipt)
        options = ["-nt", str(threads)]
        receipt["starter_execution"] = cert.execute(
            folder, "starter_win64.exe", ["-i", f"{CASE}_0000.rad", "-np", "1", *options],
            "starter.log", timeout_s, threads)
        receipt["starter_warning_ids"] = check_starter(folder)
        receipt["status"] = "engine_running"
        write_receipt(folder, receipt)
        receipt["engine_execution"] = cert.execute(
            folder, "engine_win64.exe", ["-i", f"{CASE}_0001.rad", *options],
            "engine.log", timeout_s, threads)
        receipt["status"] = "native_auditing"
        write_receipt(folder, receipt)
        audit = cert.model_module.export(folder, save_trajectory=not wide_angle)
        native_time, global_history, groups = cert.base.history(folder / f"{CASE}T01")
        receipt.update(status="reference_run_completed", reference_certified=False,
                       actual_dt_range_s=[float(global_history[:, 6].min()), float(global_history[:, 6].max())],
                       native_history_time_range_s=[float(native_time[0]), float(native_time[-1])],
                       native_history_sample_count=len(native_time),
                       t01_sha256=audit["source_t01_sha256"], checks=audit["checks"])
        if phase_mode == 'multi':
            receipt['fine_events'] = _fine_events(native_time, groups, end_s)
        del native_time, global_history, groups
        # The stock audit just hashed the completed history, so no second disk
        # pass is necessary until another process reopens the archived sample.
        validate_artifacts(folder, angle, receipt, hash_history=False, end_s=end_s,
                           wide_angle=wide_angle, phase_mode=phase_mode)
    except BaseException as error:
        # Stock preparation creates the directory exclusively. A concurrent
        # allocation must leave the other worker's directory and receipt alone.
        if prepared or not isinstance(error, FileExistsError):
            try:
                folder.mkdir(parents=True, exist_ok=True)
                receipt.update(status="reference_run_failed", error=repr(error))
                write_receipt(folder, receipt)
            except OSError as receipt_error:
                if hasattr(error, 'add_note'):
                    error.add_note(f"Failed to save F16 failure receipt: {receipt_error}")
        raise
    write_receipt(folder, receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--angle', type=float, required=True)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--end', type=float, default=END)
    parser.add_argument('--timeout-s', type=float)
    parser.add_argument('--wide-angle', action='store_true')
    parser.add_argument('--phase-mode', choices=('legacy', 'multi'), default='legacy')
    args = parser.parse_args()
    run_fine(args.folder, args.angle, args.threads, timeout_s=args.timeout_s, end_s=args.end,
             wide_angle=args.wide_angle, phase_mode=args.phase_mode)
