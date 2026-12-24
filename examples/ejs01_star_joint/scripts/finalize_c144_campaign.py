"""Freeze the completed C144 training cohort and evaluate its four untouched holdouts."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import timedelta, timezone
import hashlib
import os
from pathlib import Path
import time
import traceback

import run_drive_scale_campaign as campaign


HERE = Path(__file__).resolve().parent
HANDOFF = HERE.parents[1] / "handoff.md"
BEGIN = "<!-- EJS01_C144_21_GP_VALIDATION_BEGIN -->"
END = "<!-- EJS01_C144_21_GP_VALIDATION_END -->"
CST = timezone(timedelta(hours=8))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record_handoff(body):
    """Keep other experiment sections byte-for-byte intact."""
    for _ in range(5):
        original = HANDOFF.read_bytes()
        start = original.index(BEGIN.encode()) + len(BEGIN)
        stop = original.index(END.encode(), start)
        newline = "\r\n" if original[start:start + 2] == b"\r\n" else "\n"
        middle = (newline + body.strip().replace("\n", newline) + newline).encode()
        temp = HANDOFF.with_name(f".{HANDOFF.name}.ejs01_{os.getpid()}.tmp")
        temp.write_bytes(original[:start] + middle + original[stop:])
        if HANDOFF.read_bytes() == original:
            try:
                temp.replace(HANDOFF)
                return
            except PermissionError:
                pass
        temp.unlink(missing_ok=True)
        time.sleep(1)
    raise RuntimeError(f"Handoff file changed during update: {HANDOFF}")


def link(name, path):
    return f"[{name}]({Path(path).as_posix()})"


def wait_for_training(data, status_path, base, max_hours):
    end = campaign.now() + timedelta(hours=max_hours)
    parent_status = data / "status.json"
    while campaign.now() < end:
        try:
            state = campaign.read(parent_status)
        except (FileNotFoundError, PermissionError):
            time.sleep(2)
            continue
        scopes = state.get("verified_train_scales", [])
        if state.get("phase") == "finished" and state.get("reason") == "budget_reached":
            if state.get("grid") != "C144" or state.get("new_verified_count") != 18 or len(set(scopes)) != 21:
                raise RuntimeError("The completed campaign does not contain 21 verified C144 donors")
            return tuple(sorted(scopes))
        if state.get("phase") in ("failed", "finished"):
            raise RuntimeError(f"The source campaign stopped before all 21 donors were accepted: {state}")
        campaign.write(status_path, dict(base, phase="waiting_for_training", training_ready=len(scopes),
                                         training_active=state.get("active", [])))
        time.sleep(60)
    raise TimeoutError(f"The source campaign did not finish before {end.isoformat()}")


def freeze(data, output, training, holdouts):
    models = output / "models"
    receipt_path = models / "receipt.json"
    if not receipt_path.is_file():
        if models.exists():
            raise RuntimeError(f"Partial model exports require inspection: {models}")
        log = campaign.attempt(output / "fitting") / "fit.log"
        campaign.step("fit_c144_campaign_gp.py", ["--dataset-root", data, "--output", models], log)
    receipt = campaign.read(receipt_path)
    if (receipt.get("schema") != "ejs01-c144-campaign-conditional-gp-v1"
            or tuple(sorted(receipt.get("training_scales", []))) != training
            or tuple(sorted(receipt.get("query_scales", []))) != holdouts
            or set(training).intersection(holdouts)
            or receipt.get("heldout_data_opened") is not False
            or receipt.get("holdout_coarse_opened") is not False):
        raise RuntimeError(f"The model does not match the frozen train/holdout split: {receipt_path}")
    return models, receipt_path


def native_stage(home, grid, scale, fine_threads):
    cells = {"C144": 144, "F3": 11520}[grid]
    for folder in sorted(home.glob("attempt_*/native"), reverse=True):
        if (folder / "receipt.json").is_file():
            campaign.native_receipt(folder, cells)
            return folder
    return campaign.raw(grid, scale, campaign.attempt(home) / "native", fine_threads)


def closed_loop(home, coarse, prediction):
    for folder in sorted(home.glob("attempt_*/rollout"), reverse=True):
        if (folder / "validation_run.json").is_file():
            return folder
    attempt = campaign.attempt(home)
    folder = attempt / "rollout"
    campaign.step("validate_c144_campaign_gp.py",
                  ["run", "--coarse", coarse, "--prediction", prediction,
                   "--output", folder, "--lane", "direct"], attempt / "rollout.log")
    if not (folder / "validation_run.json").is_file():
        raise RuntimeError(f"Native run did not report its outcome in {folder}")
    return folder


def evaluate(output, models, model_receipt_sha, scale, fine_threads):
    name = campaign.case_parent(output, scale).name
    home = output / "holdouts" / name
    home.mkdir(parents=True, exist_ok=True)
    record_path = home / "result.json"
    if record_path.is_file():
        prior = campaign.read(record_path)
        if (prior["model_sha256"] != model_receipt_sha or
                prior["comparison_sha256"] != digest(Path(prior["comparison"]))):
            raise RuntimeError(f"Frozen holdout provenance changed: {home}")
        return prior
    prediction = models / name
    if not (prediction / "receipt.json").is_file():
        raise RuntimeError(f"No frozen GP prediction for holdout {scale:.4f}")

    print(f"Holdout {scale:.4f}: original C144", flush=True)
    coarse = native_stage(home / "raw_coarse", "C144", scale, fine_threads)
    print(f"Holdout {scale:.4f}: close the loop with the frozen GP", flush=True)
    rollout = closed_loop(home / "closed_loop", coarse, prediction)
    print(f"Holdout {scale:.4f}: independent F3 scoring reference", flush=True)
    fine = native_stage(home / "raw_fine", "F3", scale, fine_threads)
    comparison = rollout / "comparison.json"
    if not comparison.is_file():
        attempt = campaign.attempt(home / "scoring")
        campaign.step("validate_c144_campaign_gp.py",
                      ["score", "--coarse", coarse, "--prediction", prediction, "--output", rollout,
                       "--lane", "direct", "--fine", fine], attempt / "score.log")
    score = campaign.read(comparison)
    record = {
        "scale": scale, "coarse": str(coarse), "fine": str(fine), "rollout": str(rollout),
        "comparison": str(comparison), "comparison_sha256": digest(comparison),
        "model_sha256": model_receipt_sha, "native_completed_156ms": score["native_completed_156ms"],
        "accuracy_passed": score["accuracy_passed"], "accepted": score["accepted"],
    }
    campaign.write(record_path, record)
    print(f"Holdout {scale:.4f}: scored, accepted={record['accepted']}", flush=True)
    return record


def report(data, output, summary):
    session_path = output / "status.json"
    source = data / "selection" / "batch_009.json"
    details = [
        "#### EJS01 C144｜21 档 GP 与独立留出原生验证（2026-11-29 启动，北京时间）",
        "",
        f"第 9 批按 19 档已验收数据的 GP 后验方差下降选中 0.9950、0.9350。 "
        f"{link('选点收据', source)} · {link('训练队列', data / 'status.json')}",
        "",
    ]
    fitted = summary.get("model_receipt")
    if fitted:
        details.extend([
            f"21 档 C144 条件 GP 已冻结。四个预留幅值只在冻结后用于原生闭环和 F3 评分。 "
            f"{link('模型冻结收据', fitted)}",
            "",
        ])
    rows = summary.get("holdouts", [])
    if rows:
        details.extend([
            "下表的位移／速度／扭矩为相对对应 F3 的 RMS，分母和物理窗在每个配对内相同。"
            "位移、速度使用同一批共点胶体内节点，扭矩取原生输出爪传递扭矩。"
            "数值按原始 C144 → 直接截距 GP＋固定 PD 给出，单位为 μm／m/s／N·m。",
            "",
            "| 驱动幅值 | 156 ms 闭环 | 时间窗 | 位移 RMS | 速度 RMS | 扭矩 RMS |",
            "|---:|---|---|---:|---:|---:|",
        ])
        for row in sorted(rows, key=lambda item: item["scale"]):
            score = campaign.read(Path(row["comparison"]))
            details.extend(comparison_rows(row, score))
        details.append("")
        for row in sorted(rows, key=lambda item: item["scale"]):
            path = Path(row["comparison"])
            score = campaign.read(path)
            if row["native_completed_156ms"]:
                event = event_times(score, "reverse_flank_dominance_s")
                details.append(f"- {row['scale']:.4f} 的换边为 {event} ms"
                               f"（原粗 → 闭环，F3）。 {link('逐窗及事件评分', path)}")
            else:
                failure = score.get("failure_reason") or "未达到 156 ms 原生验收"
                details.append(f"- {row['scale']:.4f} 的闭环结果为 {failure}。 {link('逐窗及事件评分', path)}")
        details.append("")
    errors = summary.get("errors", {})
    if errors:
        for name, message in errors.items():
            details.append(f"- {name} 的验证未完成。{message}")
        details.append("")
    timestamp = campaign.now().astimezone(CST).strftime("%Y-%m-%d %H:%M")
    complete = sum(row["native_completed_156ms"] for row in rows)
    passed = sum(row["accepted"] for row in rows)
    details.append(f"截至 {timestamp} 已评分 {len(rows)}/4 档，{complete} 档闭环跑满 156 ms，"
                   f"{passed} 档通过联合精度判据。 {link('验证状态', session_path)} · "
                   f"{link('汇总收据', output / 'summary.json')}")
    record_handoff("\n".join(details))


def comparison_rows(row, score):
    rms = score["rms"]
    corrected = rms["corrected"]
    rows = []
    for window, label in (("full", "全程"), ("around_flank_swap", "换边"), ("hold", "停驱")):
        pairs = []
        for metric, factor, precision in (("rubber_displacement_m", 1e6, 4),
                                          ("rubber_speed_m_s", 1., 5),
                                          ("transmitted_torque_nm", 1., 5)):
            left = rms["raw_c144"][window][metric]["absolute_rms"] * factor
            right = ("—" if corrected is None
                     else f"{corrected[window][metric]['absolute_rms'] * factor:.{precision}f}")
            pairs.append(f"{left:.{precision}f} → {right}")
        completed = "完成" if row["native_completed_156ms"] else "未验收"
        rows.append(f"| {row['scale']:.4f} | {completed} | {label} | {' | '.join(pairs)} |")
    return rows


def event_times(score, name):
    events = score["events"]
    times = [events[lane].get(name) if events[lane] else None for lane in ("raw_c144", "corrected", "F3")]
    shown = ["—" if value is None else f"{1000 * value:.3f}" for value in times]
    return f"{shown[0]} → {shown[1]}，{shown[2]}"


def run(args):
    data, output = args.dataset_root.resolve(), args.output.resolve()
    if data.drive.upper() != "F:" or output.parent != data:
        raise ValueError("Use a distinct validation subfolder under the F: dataset root")
    output.mkdir(exist_ok=True)
    manifest = campaign.read(data / "manifest.json")
    holdouts = tuple(sorted(manifest["reserved_unseen_scales"]))
    if holdouts != tuple(sorted(campaign.HOLDOUTS)):
        raise RuntimeError("The source manifest does not contain the four frozen EJS01 holdouts")
    status = output / "status.json"
    summary_path = output / "summary.json"
    base = {"pid": os.getpid(), "started_at": campaign.now().isoformat(),
            "dataset_root": str(data), "expected_holdouts": holdouts}
    summary = dict(base, holdouts=[], errors={})
    with campaign.supervise(output):
        try:
            training = wait_for_training(data, status, base, args.training_timeout_hours)
            campaign.write(status, dict(base, phase="fitting", training_scales=training))
            models, receipt = freeze(data, output, training, holdouts)
            model_hash = digest(receipt)
            summary.update(model_receipt=str(receipt), model_sha256=model_hash, training_scales=training)
            active = set(holdouts)
            campaign.write(status, dict(summary, phase="validating", unfinished_holdouts=sorted(active)))
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                jobs = {pool.submit(evaluate, output, models, model_hash, scale, args.fine_threads): scale
                        for scale in holdouts}
                for job in as_completed(jobs):
                    scale = jobs[job]
                    try:
                        summary["holdouts"].append(job.result())
                    except Exception as error:
                        summary["errors"][f"{scale:.4f}"] = str(error)
                        traceback.print_exc()
                    active.remove(scale)
                    campaign.write(status, dict(summary, phase="validating", unfinished_holdouts=sorted(active)))
            summary["holdouts"].sort(key=lambda row: row["scale"])
            phase = "finished" if len(summary["holdouts"]) == len(holdouts) else "incomplete"
        except Exception as error:
            summary["errors"]["流程"] = str(error)
            traceback.print_exc()
            phase = "failed"
        summary["phase"] = phase
        summary["finished_at"] = campaign.now().isoformat()
        campaign.write(summary_path, summary)
        try:
            report(data, output, summary)
        except Exception as error:
            traceback.print_exc()
            summary["phase"] = phase = "handoff_update_failed"
            summary["errors"]["handoff.md"] = str(error)
        campaign.write(summary_path, summary)
        campaign.write(status, summary)
    return 0 if phase == "finished" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--fine-threads", type=int, default=4)
    parser.add_argument("--training-timeout-hours", type=float, default=18.)
    args = parser.parse_args()
    if min(args.workers, args.fine_threads, args.training_timeout_hours) <= 0:
        parser.error("Worker, thread and wait limits must be positive")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
