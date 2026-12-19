"""Wait for accepted W01 references, then run the four-way showcase."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
import os
import time
import traceback

from fit_w01_grid_conditional_force_gp import speed_case
from run_w01_active_speed_batches import atomic_write
from run_w01_extended_speed import read
from run_w01_intercept_cohort import absolute_path, raw_attempts
from run_w01_intercept_stage1 import run
from run_w01_speed_holdout_references import exclusive_case
from run_reference_feedback import sha256


HERE = Path(__file__).resolve().parent
BASE = Path("F:/Coarse-to-Fine/W01-C2F")
RAW = BASE / "c64r1_wide_speed_20261202_r01"
COHORT = BASE / "c64r1_wide_no_depth_cutoff_20261204_r01"
MANIFEST = RAW / "manifest.json"
CATALOG = COHORT.with_name(COHORT.name + "_compact") / "catalog.json"
PROGRESS = COHORT / "wide_followup_status.json"
ENGINE = HERE / "runs/w01_pure_inference_engine_20261215_r01/engine_w01_feedback"
MESHS = ("coarse_r1", "fine_f2")
METHODS = {"uncorrected_c64r1": "原粗 C64R1", "nominal_exact": "仅 GP 力",
           "explicit_reference": "GP 力＋PD 参考反馈", "fine_f2": "细参考 F2"}
METRICS = (("position_rms_um", "位移 RMS（μm）", 1.), ("velocity_rms_m_s", "速度 RMS（mm/s）", 1e3),
           ("peak_frame_position_rms_um", "位移峰值（μm）", 1.),
           ("peak_frame_velocity_rms_m_s", "速度峰值（mm/s）", 1e3))


def await_references(names, manifest, plan_digest, publish):
    last = None
    while True:
        live = read(PROGRESS)
        if live["manifest_sha256"] != plan_digest or live["holdout_speeds_m_s"] != manifest["test_speeds_m_s"]:
            raise ValueError("The raw queue no longer follows the frozen W01 holdout plan")
        ready = [name for name in names if live["outcomes"].get(name, {}).get("state") == "holdout_evidence_ready"]
        if ready != last:
            publish("waiting_for_holdouts", ready=ready, waiting=[name for name in names if name not in ready])
            last = ready
        if len(ready) == len(names):
            break
        time.sleep(60)

    sources = {}
    for name in names:
        outcome = live["outcomes"][name]
        raw = raw_attempts(RAW, manifest, name, meshes=MESHS)
        expected = {mesh: absolute_path(value, RAW) for mesh, value in outcome["paths"].items()}
        audit = absolute_path(outcome["audit"], COHORT)
        if raw != expected or sha256(audit) != outcome["audit_sha256"]:
            raise ValueError(f"The raw archive or fine source audit changed for {name}")
        sources[name] = raw
    return sources


def frozen_predictions(output, manifest, plan_digest):
    path = output / "predictions/shared_fit.json"
    completed = read(path)
    if (completed["schema"] != "w01-wide-full-travel-paired-gp-v1"
            or completed["training_speeds_m_s"] != manifest["training_speeds_m_s"]
            or completed["wide_manifest"]["sha256"] != plan_digest
            or completed["heldout_data_opened"] is not False):
        raise ValueError("Expected the frozen training-only 27-donor model")
    catalog = read(CATALOG)
    if catalog["training_speeds_m_s"] != manifest["training_speeds_m_s"]:
        raise ValueError("The accepted catalog changed after the model was fitted")
    metadata = read(output / "predictions/frozen_gp/manifest.json")
    if (sha256(output / "predictions/frozen_gp/manifest.json") != completed["frozen_gp"]["sha256"]
            or metadata["compact_catalog"]["sha256"] != sha256(CATALOG)):
        raise ValueError("The predictions do not bind the current 27-donor catalog")
    return completed


def wait_for_fit(output, manifest, plan_digest, publish):
    import psutil

    launch = read(output / "fit_launch.json")
    publish("waiting_for_fit", fit_pid=launch["pid"])
    while not (output / "predictions/shared_fit.json").exists():
        if not psutil.pid_exists(launch["pid"]):
            raise RuntimeError(f"The fit exited without its acceptance receipt. See {output / 'fit_stderr.log'}")
        time.sleep(15)
    return frozen_predictions(output, manifest, plan_digest)


def timing_rows(native, pair, score):
    result = {}
    for method in tuple(METHODS)[:-1]:
        lane = "raw" if method == "uncorrected_c64r1" else method
        source = native["runs"]["timing"][lane]
        clock = source.get("native_timing", {})
        prediction = 0.0 if lane == "raw" else pair["lanes"][lane]["prediction_wall_s"]
        integration = clock.get("integration_wall_s") if source["completed_planned_steps"] else None
        if source["completed_planned_steps"] and (integration is None or integration <= 0):
            raise ValueError(f"No in-process timing for completed native lane {lane}")
        result[method] = dict(prediction_wall_s=prediction, pure_native_wall_s=integration,
                              pure_total_s=None if integration is None else prediction + integration,
                              complete=source["completed_planned_steps"], process_wall_s=source["engine_wall_s"],
                              native_receipt=source.get("receipt"), returncode=source["returncode"])
    result["fine_f2"] = score["fine_timing_archive"]
    return result


def measurement(entry, field, factor):
    value = entry.get(field)
    return f"{value * factor:,.1f}" if value is not None else "—"


def write_report(destination, summary):
    lines = ["# W01 宽速度四路对照", "",
             "27 档冻结训练，四档独立留出。两条 GP 对照使用同一名义力和偏置。F2 为同工况评分真值。",
             "对 64 个外圈共有材料点每 1 μs 评分。原粗与 F2 的积分步长为 250 ns。两条 GP 回放按 0.5 μs 积分，每 1 μs 更新反馈。"
             "速度对齐到 0.5 μs 积分网格的旧半步时层。峰值为逐帧节点向量 RMS 的最大值。",
             "越障窗按 1.95 m/s 的 76.0–88.0 ms 映射到同一规定行驶距离。带 * 的误差来自提前终止的有效前缀，"
             "百分数用同一前缀的原粗误差为基准。", "",
             "计时每条路线每档实测一次。三条粗网格路线按 0.5 μs 积分，在 WSL 本地 ext4 单线程绑核顺序运行，"
             "关闭密集历史、逐步力和定期进度输出。纯计算等于常驻 GP 预测加纯积分。F2 归档在 F 盘运行并保留原生观测。", ""]
    for name, report in summary["cases"].items():
        score = report["score"]
        lines += [f"## {report['speed_m_s']:g} m/s（`{name}`）", ""]
        for key, label in (("full", "全程"), ("obstacle", "越障")):
            begin, end = score["windows_s"][key]
            lines += [f"{label}窗 **{begin * 1000:.1f}–{end * 1000:.1f} ms**。", "",
                      "| 指标 | 原粗 | 仅 GP 力 | GP 力＋PD | F2 真值 |", "|---|---:|---:|---:|---:|"]
            for field, metric, factor in METRICS:
                cells = []
                for method in tuple(METHODS)[:-1]:
                    entry = score["lanes"][method]["windows"][key]
                    value = measurement(entry, field, factor)
                    if method != "uncorrected_c64r1" and entry["frames"]:
                        relative = score["reductions_vs_uncorrected"][method][key].get(field)
                        if not entry["covers_requested_window"]:
                            value += "*"
                        if relative is not None:
                            value += f"（{'↓' if relative >= 0 else '↑'}{abs(relative):,.0f}%）"
                    cells.append(value)
                lines.append(f"| {metric} | " + " | ".join([*cells, "0.0"]) + " |")
            lines.append("")
            for method, windows in score["common_windows"].items():
                prefix = windows[key]["uncorrected_c64r1"]
                if prefix["frames"] and not prefix["covers_requested_window"]:
                    lines.append(f"{METHODS[method]}的共同评分窗为 {prefix['first_ms']:.1f}–{prefix['last_ms']:.1f} ms，"
                                 f"该窗原粗位移与速度 RMS 分别为 {prefix['position_rms_um']:,.1f} μm、"
                                 f"{prefix['velocity_rms_m_s'] * 1e3:,.1f} mm/s。")
                    lines.append("")
        for method in tuple(METHODS)[:-1]:
            done = score["lanes"][method]["native"]
            if not done["completed_score_horizon"]:
                end_s = done["actual_end_s"]
                end_ms = f"{1000 * end_s:.1f} ms" if end_s is not None else "未知"
                reason = done.get("exit_reason") or "原生观测未覆盖评分终点"
                lines.append(f"{METHODS[method]}提前结束，末时刻 {end_ms}，原生退出码 `{done['returncode']}`。{reason}。")
                lines.append("")
        lines += ["| 方法 | 常驻 GP（秒） | 纯积分（秒） | 纯计算（秒） | 原生归档或提前退出耗时（秒） |",
                  "|---|---:|---:|---:|---:|"]
        for method in tuple(METHODS)[:-1]:
            row = report["timing"][method]
            times = [measurement(row, key, 1.) for key in ("prediction_wall_s", "pure_native_wall_s", "pure_total_s")]
            fallback = "—" if row["complete"] else measurement(row, "process_wall_s", 1.)
            lines.append(f"| {METHODS[method]} | " + " | ".join([*times, fallback]) + " |")
        fine = report["timing"]["fine_f2"]
        lines += [f"| 细参考 F2 | 0.0 | 待测 | 待测 | {fine['engine_process_wall_s']:,.1f} |", ""]
        near = fine.get("score_horizon_progress")
        if near:
            lines.append(f"F2 归档 Engine 全程至 {1000 * fine['actual_end_s']:.1f} ms。临近评分终点的进度点为 "
                         f"{1000 * near['physical_time_s']:.1f} ms，原生累计 {near['engine_internal_elapsed_s']:,.1f} 秒。")
            lines.append("")
    destination.write_text("\n".join(lines), encoding="utf-8")


def showcase(args, publish):
    output = args.output
    logs = output / "validation_logs"
    logs.mkdir(exist_ok=True)
    manifest = read(MANIFEST)
    digest = sha256(MANIFEST)
    names = [speed_case(speed) for speed in manifest["test_speeds_m_s"]]
    fit = wait_for_fit(output, manifest, digest, publish)
    if set(fit["cases"]) != set(names) or len(names) != 4:
        raise ValueError("The model does not contain exactly the four frozen W01 holdouts")
    sources = await_references(names, manifest, digest, publish)
    from score_w01_wide_holdout import score_case

    results = {}
    for name in names:
        case = output / "cases" / name
        case.mkdir(parents=True, exist_ok=True)
        end = manifest["cases"][name]["score_end_s"]
        native = case / "native"
        receipt = native / "status.json"
        coarse, fine = (sources[name][mesh] for mesh in MESHS)
        publish("native_replays", current=name)
        if not receipt.is_file() or read(receipt)["phase"] != "finished":
            if native.exists():
                native = case / f"native_retry_{time.time_ns()}"
                receipt = native / "status.json"
            run(logs, f"{name}-native-{time.time_ns()}", "run_w01_wide_native_case.py",
                "--source", coarse, "--models-root", output / "predictions" / name,
                "--end-s", end, "--output", native, "--engine", ENGINE, "--cpu", args.cpu, wsl=True)
        state = read(receipt)
        if (state["phase"] != "finished" or state["score_end_s"] != end or state["cpu"] != args.cpu
                or absolute_path(state["source"], RAW) != coarse or state["working_filesystem"] != "/tmp"):
            raise ValueError(f"Native receipt is incomplete or mismatched at {receipt}")
        publish("scoring", current=name)
        score = score_case(MANIFEST, name, coarse, fine, native, output / "predictions")
        timing = timing_rows(state, fit["cases"][name], score)
        report = dict(speed_m_s=state["speed_m_s"], score=score, timing=timing, native_receipt=str(receipt))
        atomic_write(case / "four_way_score.json", report)
        results[name] = report
        publish("case_complete", completed=list(results))

    summary = dict(schema="w01-wide-holdout-showcase-v1", phase="complete", cases=results,
                   training_speeds_m_s=fit["training_speeds_m_s"], cpu=args.cpu,
                   frozen_fit=str(output / "predictions/shared_fit.json"), engine_sha256=sha256(ENGINE))
    atomic_write(output / "summary.json", summary)
    write_report(output / "summary.md", summary)
    publish("complete", summary=str(output / "summary.json"), report=str(output / "summary.md"))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cpu", type=int, default=12)
    args = parser.parse_args()
    args.output = args.output.resolve(strict=True)
    if os.name != "nt" or not args.output.is_relative_to(BASE.resolve()):
        parser.error("Run with Windows Python and publish the validation to an isolated F: directory")

    progress = args.output / "validation_status.json"
    state = dict(schema="w01-wide-holdout-showcase-v1", pid=os.getpid(), output=str(args.output))

    def publish(phase, **fields):
        state.update(phase=phase, updated_utc=datetime.now(timezone.utc).isoformat(), **fields)
        atomic_write(progress, state)
        print(phase, fields, flush=True)

    with exclusive_case(args.output / ".validation.lock"):
        try:
            showcase(args, publish)
        except Exception:
            publish("failed", error=traceback.format_exc())
            raise


if __name__ == "__main__":
    main()
