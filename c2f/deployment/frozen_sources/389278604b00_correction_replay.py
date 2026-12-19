"""Prepare and finalize the coarse/probe/true-label replay part of the three-case audit.

Solver execution is deliberately kept outside this script because the managed Windows
environment only permits direct WSL invocations.  Each stage writes a manifest whose
entries can be run directly, then this script validates and packages their outputs.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial import cKDTree

from mesh_and_deck import write_deck
from run_evaluation import atomic_json, compact_trajectory, compare_runs, parse_deck_nodes

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
PIPE = Path(CONFIG["paths"]["fortran_root"]) / "force_correction_pipeline"


def import_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


TABLE = import_file("force_frame_table", PIPE / "make_load_time_grid.py")
MAKE_CORRECTION = PIPE / "make_correction_force.py"


def marker(folder: Path, name: str) -> None:
    (folder / f"{name}.on").touch()


def solver_manifest(root: Path, stage: str, entries: list[dict]) -> None:
    atomic_json(root / f"{stage}_manifest.json", {
        "stage": stage,
        "entries": entries,
        "starter": CONFIG["paths"]["starter"],
        "engine": CONFIG["paths"]["engine"],
        "probe_engine": CONFIG["paths"]["probe_engine"],
        "fortran_root": CONFIG["paths"]["fortran_root"],
        "wsl_distribution": CONFIG["paths"]["wsl_distribution"],
    })


def prepare_coarse(run_root: Path) -> None:
    entries = []
    for case in CONFIG["cases"]:
        for n in CONFIG["coarse_meshes"]:
            folder = run_root / case["id"] / f"coarse_n{n}"
            if not (folder / "COARSE_0000.rad").exists():
                folder.mkdir(parents=True, exist_ok=True)
                audit = write_deck(folder, "COARSE", n, case, CONFIG)
                atomic_json(folder / "mesh_audit.json", audit)
                for name in ("dump_node_trajectory", "dump_total_force", "dt_diagnostics",
                             "dtnoda_diagnostics", "type7_contact_regularization",
                             "type7_contact_diagnostics"):
                    marker(folder, name)
                (folder / "type7_contact_regularization.txt").write_text("2.0000000000000000E-02\n0.0\n")
            entries.append({"folder": str(folder), "root": "COARSE", "kind": "starter_engine"})
    solver_manifest(run_root, "coarse", entries)
    atomic_json(run_root / "status.json", {"status": "coarse_prepared", "runs": len(entries)})


def is_normal(folder: Path) -> bool:
    log = folder / "engine.log"
    return log.exists() and "NORMAL TERMINATION" in log.read_text(errors="ignore")


def ensure_normal(folder: Path) -> None:
    if not is_normal(folder):
        raise RuntimeError(f"engine did not terminate normally: {folder}")


def append_endpoint(data: dict[str, np.ndarray], end: float) -> dict[str, np.ndarray]:
    if data["times"][-1] >= end - 1e-12:
        return data
    result = dict(data)
    result["times"] = np.r_[data["times"], end]
    for key in ("x", "d", "v", "a"):
        result[key] = np.concatenate([data[key], data[key][-1:]], axis=0)
    return result


def write_target(coarse: Path, fine_npz: Path, destination: Path) -> dict:
    nodes = parse_deck_nodes(coarse / "COARSE_0000.rad")
    with np.load(coarse / "trajectory.npz") as c, np.load(fine_npz) as f:
        coarse_external = c["external"].astype(int)
        coarse_internal = c["internal"].astype(int)
        coarse_xy = np.asarray([nodes[int(i)] for i in coarse_external])
        distance, fine_index = cKDTree(f["x"][0]).query(coarse_xy)
        if distance.max() > 2e-8 or len(np.unique(fine_index)) != len(fine_index):
            raise ValueError(f"nested coarse/fine node map failed, max residual={distance.max():.3e}")
        data = {key: np.array(f[key]) for key in ("times", "x", "d", "v", "a")}
        data = append_endpoint(data, float(CONFIG["run_end_s"]))
        with destination.open("w", encoding="utf-8") as stream:
            stream.write("# cycle time node_id x y dx dy vx vy ax ay\n")
            for cycle, time in enumerate(data["times"]):
                values = np.concatenate([data[k][cycle, fine_index] for k in ("x", "d", "v", "a")], axis=1)
                for internal, row in zip(coarse_internal, values):
                    stream.write(f"{cycle:d} {time:.16E} {internal:d} " + " ".join(f"{v:.16E}" for v in row) + "\n")
    return {"nodes": len(coarse_external), "frames": len(data["times"]),
            "max_spatial_residual_m": float(distance.max()), "end_s": float(data["times"][-1])}


def copy_engine_state(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("COARSE_0000.rad", "COARSE_0000_0001.rst", "COARSE_0001.rad"):
        shutil.copy2(source / name, destination / name)


def finalize_coarse_prepare_probe(run_root: Path) -> None:
    entries = []
    rejected = []
    for case in CONFIG["cases"]:
        fine = run_root / case["id"] / f"fine_n{CONFIG['fine_mesh']}_a02" / "trajectory.npz"
        for n in CONFIG["coarse_meshes"]:
            coarse = run_root / case["id"] / f"coarse_n{n}"
            if not is_normal(coarse):
                rejected.append({"case": case["id"], "mesh_n": n, "reason": "coarse solver did not terminate normally"})
                continue
            audit = json.loads((coarse / "mesh_audit.json").read_text())
            compact_trajectory(coarse, "COARSE", audit, delete_text=False)
            target = coarse / "target_kinematics.txt"
            target_info = write_target(coarse, fine, target)
            atomic_json(coarse / "target_info.json", target_info)
            probe = run_root / case["id"] / f"probe_n{n}"
            if probe.exists():
                shutil.rmtree(probe)
            copy_engine_state(coarse, probe)
            shutil.copy2(target, probe / "target_kinematics.txt")
            for name in ("force_probe_mode", "dump_node_trajectory", "dump_total_force",
                         "dt_diagnostics", "dtnoda_diagnostics", "type7_contact_regularization",
                         "type7_contact_diagnostics"):
                marker(probe, name)
            (probe / "probe_max_step.txt").write_text("1.0000000000000000E-06\n")
            (probe / "type7_contact_regularization.txt").write_text("2.0000000000000000E-02\n0.0\n")
            entries.append({"folder": str(probe), "root": "COARSE", "kind": "probe_engine"})
    solver_manifest(run_root, "probe", entries)
    atomic_json(run_root / "coarse_rejections.json", rejected)
    atomic_json(run_root / "status.json", {"status": "probe_prepared", "runs": len(entries), "rejected": len(rejected)})


def cumulative_integral(times: np.ndarray, values: np.ndarray, query: np.ndarray) -> np.ndarray:
    dt = np.diff(times)
    area = 0.5 * (values[:-1] + values[1:]) * dt[:, None, None]
    cumulative = np.concatenate([np.zeros_like(values[:1]), np.cumsum(area, axis=0)], axis=0)
    clipped = np.clip(query, times[0], times[-1])
    index = np.clip(np.searchsorted(times, clipped, side="right") - 1, 0, len(times) - 2)
    local = clipped - times[index]
    slope = (values[index + 1] - values[index]) / (times[index + 1] - times[index])[:, None, None]
    result = cumulative[index] + values[index] * local[:, None, None] + 0.5 * slope * local[:, None, None] ** 2
    before, after = query < times[0], query > times[-1]
    result[before] = values[0] * (query[before] - times[0])[:, None, None]
    result[after] = cumulative[-1] + values[-1] * (query[after] - times[-1])[:, None, None]
    return result


def filter_label(raw_path: Path, destination: Path) -> dict:
    times, nodes, force = TABLE.frame_table(raw_path)
    tau = float(CONFIG["label_window_s"])
    filtered = (cumulative_integral(times, force, times + tau / 2) -
                cumulative_integral(times, force, times - tau / 2)) / tau
    with destination.open("w", encoding="utf-8") as stream:
        stream.write("# cycle time node_id fx_corr fy_corr\n")
        for cycle, current in enumerate(times):
            for j, node in enumerate(nodes):
                stream.write(f"{cycle:d} {current:.16E} {int(node):d} {filtered[cycle,j,0]:.16E} {filtered[cycle,j,1]:.16E}\n")
    raw_rms = float(np.sqrt(np.mean(np.sum(force * force, axis=2))))
    label_rms = float(np.sqrt(np.mean(np.sum(filtered * filtered, axis=2))))
    return {"frames": len(times), "nodes": len(nodes), "raw_force_rms_N": raw_rms,
            "label_force_rms_N": label_rms, "label_window_s": tau}


def run_make_correction(target: Path, force: Path, out: Path) -> None:
    module = import_file("make_correction_force_runtime", MAKE_CORRECTION)
    import sys
    old = sys.argv
    try:
        sys.argv = [str(MAKE_CORRECTION), "--target", str(target), "--coarse-force", str(force),
                    "--out", str(out), "--allow-extrapolate"]
        module.main()
    finally:
        sys.argv = old


def finalize_probe_prepare_corrected(run_root: Path) -> None:
    entries = []
    rejected = []
    for case in CONFIG["cases"]:
        for n in CONFIG["coarse_meshes"]:
            coarse = run_root / case["id"] / f"coarse_n{n}"
            probe = run_root / case["id"] / f"probe_n{n}"
            if not probe.exists():
                continue
            if not is_normal(probe):
                rejected.append({"case": case["id"], "mesh_n": n, "reason": "probe was not run or did not terminate normally"})
                continue
            raw = coarse / "correction_raw.txt"
            label = coarse / "correction_label_6us.txt"
            run_make_correction(probe / "target_kinematics.txt", probe / "coarse_total_force.txt", raw)
            info = filter_label(raw, label)
            atomic_json(coarse / "label_info.json", info)
            corrected = run_root / case["id"] / f"corrected_n{n}"
            if corrected.exists():
                shutil.rmtree(corrected)
            copy_engine_state(coarse, corrected)
            shutil.copy2(label, corrected / "correction_force.txt")
            for name in ("force_correct_mode", "corrected_free_time", "dump_node_trajectory",
                         "force_read_audit", "dt_diagnostics", "dtnoda_diagnostics",
                         "type7_contact_regularization", "type7_contact_diagnostics"):
                marker(corrected, name)
            (corrected / "type7_contact_regularization.txt").write_text("2.0000000000000000E-02\n0.0\n")
            entries.append({"folder": str(corrected), "root": "COARSE", "kind": "corrected_engine"})
    solver_manifest(run_root, "corrected", entries)
    atomic_json(run_root / "probe_rejections.json", rejected)
    atomic_json(run_root / "status.json", {"status": "corrected_prepared", "runs": len(entries), "rejected": len(rejected)})


def force_read_summary(path: Path) -> dict:
    if not path.exists():
        return {"present": False}
    lines = [x for x in path.read_text(errors="ignore").splitlines() if x.strip() and not x.startswith("#")]
    return {"present": True, "rows": len(lines), "sample": lines[:3]}


def matching_indices(coarse_path: Path, fine_path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(coarse_path) as coarse, np.load(fine_path) as fine:
        distance, fine_index = cKDTree(fine["x"][0]).query(coarse["x"][0])
        if distance.max() > 2e-8 or len(np.unique(fine_index)) != len(fine_index):
            raise ValueError(f"comparison node map failed, max residual={distance.max():.3e}")
        return np.arange(coarse["x"].shape[1]), fine_index


def finalize_corrected(run_root: Path) -> dict:
    report = {}
    completed = 0
    for case in CONFIG["cases"]:
        cid = case["id"]
        fine = run_root / cid / f"fine_n{CONFIG['fine_mesh']}_a02" / "trajectory.npz"
        report[cid] = {}
        for n in CONFIG["coarse_meshes"]:
            coarse = run_root / cid / f"coarse_n{n}"
            corrected = run_root / cid / f"corrected_n{n}"
            if not corrected.exists():
                report[cid][f"n{n}"] = {"status": "rejected_before_replay"}
                continue
            ensure_normal(corrected)
            audit = json.loads((coarse / "mesh_audit.json").read_text())
            compact_trajectory(corrected, "COARSE", audit, delete_text=True)
            coarse_index, fine_index = matching_indices(coarse / "trajectory.npz", fine)
            original = compare_runs(coarse / "trajectory.npz", fine, CONFIG, coarse_index, fine_index)
            replay = compare_runs(corrected / "trajectory.npz", fine, CONFIG, coarse_index, fine_index)
            q_improvement = 100 * (1 - replay["position_rms_mm"] / original["position_rms_mm"])
            v_improvement = 100 * (1 - replay["velocity_rms_m_s"] / original["velocity_rms_m_s"])
            report[cid][f"n{n}"] = {
                "original_vs_fine": original,
                "true_label_replay_vs_fine": replay,
                "position_rms_improvement_percent": q_improvement,
                "velocity_rms_improvement_percent": v_improvement,
                "label": json.loads((coarse / "label_info.json").read_text()),
                "force_read_audit": force_read_summary(corrected / "force_read_audit.txt"),
            }
            completed += 1
    atomic_json(run_root / "correction_replay_evaluation.json", report)
    atomic_json(run_root / "status.json", {"status": "three_case_evaluation_complete", "completed_replays": completed,
                                            "uniform_candidate_replays": len(CONFIG["cases"])})
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("prepare-coarse", "prepare-probe", "prepare-corrected", "finalize"))
    ap.add_argument("--run", type=Path, required=True)
    args = ap.parse_args()
    run = args.run.resolve()
    if args.stage == "prepare-coarse":
        prepare_coarse(run)
    elif args.stage == "prepare-probe":
        finalize_coarse_prepare_probe(run)
    elif args.stage == "prepare-corrected":
        finalize_probe_prepare_corrected(run)
    else:
        print(json.dumps(finalize_corrected(run), indent=2))


if __name__ == "__main__":
    main()
