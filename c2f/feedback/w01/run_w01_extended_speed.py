"""Run the wider W01 speed campaign after the frozen predecessor finishes validation."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

from run_w01_active_speed_batches import atomic_write
from run_w01_raw_campaign import R1_RAW_MESHES
from run_w01_speed_references import linux
from fit_w01_grid_conditional_force_gp import speed_case as case_name


HERE = Path(__file__).resolve().parent
ARCHIVE = Path("F:/Coarse-to-Fine/W01-C2F")
NAME = "c64r1_speed_extension_20261127_r01"
PREVIOUS_NAME = "direct_intercept_speed_cohort_20261125_r02"
PREVIOUS_RESULTS = HERE / "runs" / PREVIOUS_NAME
RAW_CPUS = "0,6,8,10,12,14"
PROBE_CPUS = (2, 4)
BATCH_SIZE = 4
POLL = 30


def read(path):
    # DrvFS can briefly expose the replacement of an active worker's JSON receipt.
    for attempt in range(6):
        try:
            return json.loads(path.read_text(encoding="utf-8-sig"))
        except (FileNotFoundError, PermissionError, json.JSONDecodeError):
            if attempt == 5:
                raise
            time.sleep(.2*(attempt+1))


def timestamp():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def exclusive_watcher(root):
    import msvcrt

    root.mkdir(parents=True, exist_ok=True)
    with (root / "watch.lock").open("a+b") as stream:
        if not stream.tell():
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def predecessor(results, expected):
    state = read(results / "status.json")
    scored = []
    for speed in expected:
        name = case_name(speed)
        path = results / "rollouts" / name / "score.json"
        if path.is_file():
            score = read(path)
            if score["grid"] != "C64R1" or "explicit_reference" not in score["lanes"]:
                raise ValueError(f"Invalid predecessor score: {path}")
            scored.append(speed)
    if state["phase"] == "failed":
        raise RuntimeError(f"Predecessor failed: {state.get('error')}")
    complete = state["phase"] == "complete"
    if complete:
        frozen = read(results / "models" / "shared_fit.json")
        if (set(scored) != set(expected) or set(frozen["heldout_speeds_m_s"]) != set(expected)
                or frozen["heldout_data_opened"] is not False or state["failed"]):
            raise ValueError("The predecessor completion receipt disagrees with its scores or fit")
    return complete, dict(phase=state["phase"], scored_speeds_m_s=scored, expected_speeds_m_s=expected)


def close_finished_raw_queue(previous):
    """Release the idle previous scheduler through its own policy after all its jobs finish."""
    state = read(previous / "raw_campaign_status.json")
    if any(row["state"] != "complete" for row in state["jobs"].values()) or any(state["active_job_counts"].values()):
        raise RuntimeError("The predecessor still has unfinished raw jobs")
    path = previous / "dispatch_policy.json"
    policy = read(path)
    if policy["manifest_sha256"] != hashlib.sha256((previous / "manifest.json").read_bytes()).hexdigest():
        raise ValueError("Predecessor dispatch policy does not match its manifest")
    if not policy["finished"]:
        atomic_write(path, dict(policy, revision=policy["revision"]+1, finished=True))


def guard_evidence(asset, state):
    """Apply the archived 8 mm GPTS skip rule only to an evidenced raw Engine exit."""
    attempt = (asset / state["attempt_relative"]).resolve()
    if not attempt.is_relative_to(asset.resolve()) or state.get("returncode") != 88:
        return None
    witness = attempt / "contact_failure.csv"
    if not witness.is_file() or "penetration exceeds the verified penalty range" not in (
            attempt / "engine.log").read_text(errors="replace"):
        return None
    with witness.open(newline="") as stream:
        for row in csv.DictReader(stream):
            depth, limit = float(row["depth_m"]), float(row["guard_m"])
            if math.isfinite(depth) and math.isclose(limit, .008, rel_tol=0., abs_tol=1e-12) and depth > limit:
                return dict(attempt=str(attempt), depth_m=depth, guard_m=limit, receipt=str(witness))
    return None


def previous_starter_scratch_failure(asset, state):
    """Only retry the pre-fix Starter failure on a mounted drive, before any Engine run."""
    attempt = (asset / state["attempt_relative"]).resolve()
    if not attempt.is_relative_to(asset.resolve()) or (attempt / "engine_start_ns.txt").exists():
        return False
    receipt = attempt / "starter_scratch_receipt.json"
    if not receipt.is_file():
        return False
    starter = read(receipt)
    location = starter.get("run_location", "")
    if starter.get("returncode") != 2 or "fortran_tmpdir" in starter or not location.startswith("/mnt/f/"):
        return False
    log = (attempt / "starter.log").read_text(errors="replace")
    return (f"file = '{location}/gfortrantmp" in log and "message.F" in log
            and "Fortran runtime error: No such file or directory" in log)


def raw_progress(data, manifest, cases, meshes=R1_RAW_MESHES):
    pending, skipped = [], {}
    for name in cases:
        if name in manifest.get("reused_sources", {}):
            continue
        decks = manifest["cases"][name]["decks"]
        reused = manifest.get("reused_raw_assets", {}).get(name, {})
        missing = set(meshes).difference(decks, reused)
        if missing:
            raise ValueError(f"Missing required native meshes for {name}: {sorted(missing)}")
        case_done = True
        for mesh in meshes:
            if mesh not in decks:
                continue
            asset = data / decks[mesh]["path"]
            path = asset / "raw_status.json"
            if not path.is_file():
                case_done = False
                continue
            try:
                state = read(path)
            except FileNotFoundError:
                case_done = False
                continue
            if state["state"] == "failed":
                if previous_starter_scratch_failure(asset, state):
                    case_done = False
                    continue
                evidence = guard_evidence(asset, state)
                if not evidence:
                    raise RuntimeError(f"Raw job failed for {name}/{mesh}: {state.get('error')} ({path})")
                skipped.setdefault(name, {})[mesh] = evidence
            elif state["state"] != "complete" or not state.get("clock", {}).get("normal_termination"):
                case_done = False
        if not case_done and name not in skipped:
            pending.append(name)
    return pending, skipped


def run_raw(data, manifest, speeds, label, publish, on_ready=None, *, meshes=R1_RAW_MESHES,
            raw_cpus=RAW_CPUS, max_f2=4, max_coarse=2, engine_build=None):
    names = [case_name(s) for s in speeds]
    scratch = data / "scratch"
    scratch.mkdir(exist_ok=True)
    log = data / "logs" / f"{label}-raw.log"
    command = ["wsl.exe", "-d", "Ubuntu", "--exec", "python3", "-B", "-u",
               linux(HERE / "run_w01_raw_campaign.py"), "launch", "--repo", linux(HERE.parent),
               "--dataset-root", linux(data), "--scratch-root", linux(scratch), "--cpus", raw_cpus,
               "--max-f2", str(max_f2), "--max-coarse", str(max_coarse), "--retry-failed"]
    if engine_build is not None:
        command.extend(("--engine-build", linux(engine_build)))
    for mesh in meshes:
        command.extend(("--mesh", mesh))
    proc = None
    tries = 0
    last = None
    with log.open("a", encoding="utf-8") as stream:
        while True:
            pending, skipped = raw_progress(data, manifest, names, meshes)
            ready = [n for n in names if n not in pending and n not in skipped]
            if on_ready:
                on_ready(ready)
            key = (tuple(ready), tuple(skipped))
            if last != key:
                publish("raw", batch=label, raw_ready=ready, pending=pending, skipped=skipped)
                last = key
            if not pending:
                if proc is not None:
                    proc.wait()
                return skipped
            if proc is None or proc.poll() is not None:
                # On restart a WSL coordinator can still own this same batch.
                status = data / "raw_campaign_status.json"
                if status.is_file() and time.time()-status.stat().st_mtime < 30:
                    history = read(status)
                    selected = {k.split("/")[0] for k,v in history["jobs"].items() if v["selected"]}
                    if history["state"] == "running" and selected.intersection(pending):
                        time.sleep(POLL)
                        continue
                if tries >= 3:
                    raise RuntimeError(f"Native scheduler exited without completing {pending}. See {log}")
                tries += 1
                args = command + [part for name in pending for part in ("--case", name)]
                stream.write(f"{timestamp()} {json.dumps(args)}\n")
                stream.flush()
                proc = subprocess.Popen(args, cwd=HERE.parent, stdout=stream, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL)
            time.sleep(POLL)


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_development(data, manifest, speeds, publish):
    from extended_speed_pipeline import ProjectionSkip, exact_target, source_paths

    skipped = run_raw(data, manifest, speeds, "wing_development", publish)
    if not skipped:
        for speed in speeds:
            name = case_name(speed)
            publish("preparing_development_reference", speed_m_s=speed)
            try:
                exact_target(data / "cases" / name, speed, manifest["label_end_s"],
                             source_paths(data, manifest, name))
            except ProjectionSkip as exc:
                skipped[name] = exc.evidence
    return skipped


def campaign(data, watch, previous, previous_results, auxiliary, *, compact_root=None):
    active_policy = {"required_raw_meshes": list(R1_RAW_MESHES)}

    def publish(phase, **fields):
        state = dict(phase=phase, updated_utc=timestamp(), pid=os.getpid(), dataset=str(data),
                     predecessor_results=str(previous_results), **active_policy, **fields)
        atomic_write(watch / "status.json", state)
        if (data / "manifest.json").is_file() and phase != "waiting_for_predecessor":
            atomic_write(data / "expansion_status.json", state)

    try:
        old = read(previous / "manifest.json")
        expected = sorted(old["development_speeds_m_s"] + old["test_speeds_m_s"])
        while True:
            finished, evidence = predecessor(previous_results, expected)
            if finished:
                break
            publish("waiting_for_predecessor", predecessor=evidence)
            time.sleep(POLL)
        close_finished_raw_queue(previous)

        from extended_speed_acquisition import PRIORITY_INTERVALS, WING_SPACING, propose
        from extended_speed_pipeline import ProjectionSkip, catalog_training_donor, fit_and_validate, freeze_model, label_case
        from extended_speed_validation import evaluate, make_plan
        from stage_w01_extended_speed import stage
        from threadpoolctl import threadpool_limits

        publish("staging", predecessor=evidence)
        manifest = stage(data, previous, auxiliary, compact_root=compact_root)
        if compact_root is not None:
            manifest = dict(manifest, compact_training_root=str(compact_root.resolve()))
            active_policy["compact_training_root"] = manifest["compact_training_root"]
        digest = hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest()
        logs, selections, results = (data / name for name in ("logs", "selections", "results"))
        for folder in (logs, selections, results, data / "scratch"):
            folder.mkdir(exist_ok=True)
        for key in ("TEMP", "TMP", "TMPDIR"):
            os.environ[key] = str(data / "scratch")
        plan = make_plan(manifest)
        dev = plan["development_speeds_m_s"]
        max_new = min(24, manifest["new_training_budget"])
        budget = max_new - len(dev)
        gaps = PRIORITY_INTERVALS
        policy = dict(schema="w01-extension-adaptive-policy-v2", manifest_sha256=digest,
                      central_freeze_m_s=[1.850, 2.050], priority_gaps_m_s=[list(g) for g in gaps],
                      gap_priority_until_m_s=WING_SPACING, max_new_adaptive_speeds=max_new,
                      training_attempt_limit=budget, batch_size=BATCH_SIZE, validation_plan=plan)
        policy_path = selections / "adaptive_policy.json"
        if policy_path.is_file():
            if read(policy_path) != policy:
                raise ValueError(f"Adaptive policy differs from its frozen settings: {policy_path}")
        else:
            atomic_write(policy_path, policy)
        policy_digest = file_digest(policy_path)
        active_policy.update(adaptive_policy=str(policy_path), adaptive_policy_sha256=policy_digest)
        manifest = dict(manifest, prospective_development_speeds_m_s=dev)
        attempted = []
        observed = list(manifest["inherited_training_speeds_m_s"])
        pool = manifest["candidate_training_speeds_m_s"]
        all_skips = {}
        revision = 0
        previous_gate = previous_gate_hash = best = None
        dev_skips = None
        tests = manifest["expansion_test_speeds_m_s"]
        while len(attempted) < budget:
            revision += 1
            name = f"batch_{revision:03d}"
            receipt = selections / f"{name}.json"
            eligible = sorted(set(pool) - set(attempted) - set(dev))
            count = min(BATCH_SIZE, budget-len(attempted))
            if receipt.is_file():
                decision = read(receipt)
            else:
                publish("calibrating_uncertainty", revision=revision, trained_labels=len(observed))
                with threadpool_limits(limits=1, user_api="blas"):
                    decision = propose(data, manifest, sorted(observed), eligible, count,
                                       attempted=attempted, reserved_development=dev)
                decision.update(manifest_sha256=digest, revision=revision, observed_before_batch=sorted(observed),
                                eligible_before_batch=eligible, policy_sha256=policy_digest)
                atomic_write(receipt, decision)
            speeds = [v["speed_m_s"] for v in decision["selected"]]
            legacy_first = (revision == 1 and "policy_sha256" not in decision
                            and speeds == [1.700, 2.200, 2.170, 1.730]
                            and decision["eligible_before_batch"] == sorted(pool))
            if (decision["manifest_sha256"] != digest or decision["observed_before_batch"] != sorted(observed)
                    or decision["revision"] != revision or len(set(speeds)) != count or len(speeds) != count
                    or not set(speeds) <= set(eligible)
                    or (not legacy_first and (decision.get("policy_sha256") != policy_digest
                                               or decision["eligible_before_batch"] != eligible))):
                raise ValueError(f"Inconsistent replay of selected training batch: {receipt}")
            attempted.extend(speeds)
            done = selections / f"{name}_labels.json"
            if done.is_file():
                labels = read(done)
                if labels["manifest_sha256"] != digest or labels["speeds_m_s"] != speeds:
                    raise ValueError(f"Incomplete archived training batch: {done}")
                permitted = {case_name(s) for s in speeds}
                for case, path in labels["audited_labels"].items():
                    if case not in permitted:
                        raise ValueError(f"Unexpected archived training case: {case}")
                    if compact_root is not None:
                        # Publish a legacy completed batch once, keeping its original receipt and gate digest.
                        catalog_training_donor(data, manifest, case, publish=True)
                    elif not Path(path).is_file():
                        raise ValueError(f"Incomplete archived training batch: {done}")
            else:
                pending_labels, audited, projection_skips = {}, {}, {}
                for speed in speeds:
                    case = case_name(speed)
                    if compact_root is not None:
                        existing = catalog_training_donor(data, manifest, case)
                        if existing:
                            audited[case] = str(existing)
                with ThreadPoolExecutor(max_workers=len(PROBE_CPUS)) as executor:
                    def start_labels(ready):
                        for case, (future, _) in list(pending_labels.items()):
                            if future.done():
                                try:
                                    audited[case] = str(future.result())
                                except ProjectionSkip as exc:
                                    projection_skips[case] = exc.evidence
                                del pending_labels[case]
                        busy = {cpu for _, cpu in pending_labels.values()}
                        waiting = [case for case in ready if case not in audited and case not in pending_labels
                                   and case not in projection_skips]
                        for case, cpu in zip(waiting, (cpu for cpu in PROBE_CPUS if cpu not in busy)):
                            pending_labels[case] = (executor.submit(label_case, data, manifest, case, logs, cpu), cpu)

                    missing = [s for s in speeds if case_name(s) not in audited]
                    skipped = run_raw(data, manifest, missing, name, publish, start_labels) if missing else {}
                    accepted = [case_name(s) for s in speeds if case_name(s) not in skipped]
                    while len(audited) + len(projection_skips) < len(accepted):
                        start_labels(accepted)
                        if len(audited) + len(projection_skips) < len(accepted):
                            publish("labelling", batch=name, completed=list(audited), active=list(pending_labels))
                            time.sleep(POLL)
                labels = dict(manifest_sha256=digest, speeds_m_s=speeds, audited_labels=audited,
                              skipped={**skipped, **projection_skips})
                atomic_write(done, labels)
            if (set(labels["audited_labels"]) & set(labels["skipped"])
                    or set(labels["audited_labels"]) | set(labels["skipped"]) != {case_name(s) for s in speeds}):
                raise ValueError(f"Missing training outcomes in {done}")
            observed.extend(s for s in speeds if case_name(s) in labels["audited_labels"])
            all_skips.update(labels["skipped"])
            bracketed = min(observed) < min(tests) and max(observed) > max(tests)
            coverage_ready = bracketed and all(any(lo < s < hi for s in observed) for lo, hi in gaps)
            gate_path = selections / f"{name}_validation.json"
            inputs = dict(revision=revision, policy_sha256=policy_digest, label_receipt_sha256=file_digest(done),
                          previous_gate_sha256=previous_gate_hash, attempted_training_count=len(attempted),
                          observed_speeds_m_s=sorted(observed), coverage_ready=coverage_ready)
            if gate_path.is_file():
                gate = read(gate_path)
                if gate["inputs"] != inputs:
                    raise ValueError(f"Validation receipt belongs to a different training history: {gate_path}")
            else:
                publish("checking_development", batch=name, training_count=len(observed), coverage_ready=coverage_ready)
                if min(observed) < min(dev) and max(observed) > max(dev):
                    if dev_skips is None:
                        dev_skips = prepare_development(data, manifest, dev, publish)
                    if dev_skips:
                        gate = dict(decision="stop", reason="development_reference_unavailable", skipped=dev_skips)
                    else:
                        with threadpool_limits(limits=1, user_api="blas"):
                            gate = evaluate(data, manifest, sorted(observed), plan, previous_gate,
                                            attempted_count=len(attempted), coverage_ready=coverage_ready)
                else:
                    gate = dict(decision="continue", reason="development_speeds_need_training_brackets")
                gate["inputs"] = inputs
                atomic_write(gate_path, gate)
            if gate["decision"] not in ("stop", "continue"):
                raise ValueError(f"Unknown development decision: {gate_path}")
            previous_gate_hash = file_digest(gate_path)
            if "worst_normalized_error" in gate:
                if not math.isfinite(gate["worst_normalized_error"]):
                    raise ValueError(f"Invalid validation error: {gate_path}")
                previous_gate = gate
                if coverage_ready and (best is None or gate["worst_normalized_error"] < best["worst_normalized_error"]):
                    best = gate
            if gate["decision"] == "stop" and (coverage_ready or gate["reason"] == "development_reference_unavailable"):
                break
        stop_reason = (gate["reason"] if gate["decision"] == "stop" else "adaptive_speed_limit")
        selection = dict(policy_sha256=policy_digest, stop_reason=stop_reason, last_gate=str(gate_path),
                         adaptive_speed_limit=max_new, training_attempt_limit=budget, attempted_training_speeds_m_s=attempted,
                         development_speeds_m_s=dev, audited_training_speeds_m_s=sorted(observed),
                         best_revision=best["inputs"]["revision"] if best else None,
                         final_training_speeds_m_s=best["inputs"]["observed_speeds_m_s"] if best else [])
        atomic_write(selections / "training_stop.json", selection)
        if best is None:
            publish("acquisition_stopped_without_validated_model", selection=selection, skipped=all_skips)
            return
        training = selection["final_training_speeds_m_s"]
        publish("fitting", trained_labels=len(observed), training_speeds_m_s=training, selection=selection, skipped=all_skips)
        frozen = freeze_model(data, manifest, training, results)
        if not Path(frozen).is_file():
            raise ValueError("Missing frozen expansion GP")
        test_skips = run_raw(data, manifest, tests, "validation", publish)
        publish("validating", frozen_model=str(frozen), training_count=len(training), test_skips=test_skips)
        report = fit_and_validate(data, manifest, training, results, PROBE_CPUS[0], skipped=test_skips)
        if report.get("errors"):
            raise RuntimeError(f"Expansion validation incomplete. See {results}: {report.get('errors')}")
        phase = report["phase"] if report["phase"] in ("complete", "complete_with_skips") else "data_complete_validation_partial"
        publish(phase, adaptive_speed_limit=max_new, selected_new_training=len(attempted), selection=selection,
                new_training_labels=len(observed)-len(manifest["inherited_training_speeds_m_s"]),
                training_count=len(training), skipped=all_skips, test_skips=test_skips, validation=report)
    except Exception as error:
        publish("failed", error=repr(error))
        raise


def preflight(args):
    from extended_speed_acquisition import PRIORITY_INTERVALS, propose
    from extended_speed_validation import make_plan
    from stage_w01_extended_speed import plan

    data, previous = args.data.resolve(), args.previous.resolve()
    manifest = plan(data, previous, args.auxiliary.resolve(), compact_root=args.compact_root)
    acquired = manifest["inherited_training_speeds_m_s"]
    plan = make_plan(manifest)
    dev = plan["development_speeds_m_s"]
    candidates = sorted(set(manifest["candidate_training_speeds_m_s"]) - set(dev))
    # A recovered predecessor can retain just the canonical compact training cases.
    source = args.compact_root if all((args.compact_root / "cases" / case_name(s) / "compact_r1").is_dir()
                                      for s in acquired) else previous
    before = propose(source, manifest, acquired, candidates, BATCH_SIZE, attempted=[], reserved_development=dev)
    old = read(previous / "manifest.json")
    complete, gate = predecessor(args.previous_results, sorted(old["development_speeds_m_s"] + old["test_speeds_m_s"]))
    report = dict(checked_utc=timestamp(), intended_dataset=str(data), predecessor_complete=complete,
                  predecessor_snapshot=gate, available_training_speeds_m_s=acquired,
                  candidate_training_speeds_m_s=candidates, adaptive_speed_limit=min(24, manifest["new_training_budget"]),
                  training_attempt_limit=min(24, manifest["new_training_budget"])-len(dev),
                  validation_plan=plan, priority_gaps_m_s=PRIORITY_INTERVALS,
                  test_speeds_m_s=manifest["expansion_test_speeds_m_s"],
                  reused_raw_assets=manifest["reused_raw_assets"], previous_manifest_sha256=manifest["previous_manifest_sha256"],
                  auxiliary_manifest_sha256=manifest["auxiliary_manifest_sha256"],
                  new_raw_end_s=manifest["native_stop_s"], new_label_end_s=manifest["label_end_s"],
                  acquisition_preview=before)
    args.watch.mkdir(parents=True, exist_ok=True)
    atomic_write(args.watch / "preflight.json", report)
    print(args.watch / "preflight.json", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ARCHIVE / NAME)
    parser.add_argument("--watch", type=Path, default=HERE / "runs" / NAME)
    parser.add_argument("--previous", type=Path, default=ARCHIVE / PREVIOUS_NAME)
    parser.add_argument("--previous-results", type=Path, default=PREVIOUS_RESULTS)
    parser.add_argument("--auxiliary", type=Path, default=ARCHIVE / "speed_reference_pd_20261125_01")
    parser.add_argument("--compact-root", type=Path, help="Shared standalone C64R1 compact training archive on F:")
    parser.add_argument("--preflight", action="store_true", help="Verify the plan against existing data and write a preview in the watch directory")
    args = parser.parse_args()
    args.compact_root = (args.compact_root or args.data.parent / "c64r1_compact_training_v01").resolve()
    if os.name != "nt" or any(p.resolve().drive.upper() != "F:" for p in (args.data, args.compact_root)):
        parser.error("Run the Windows supervisor with its expansion dataset and compact archive on F:")
    if args.preflight:
        preflight(args)
        return
    with exclusive_watcher(args.watch):
        campaign(args.data.resolve(), args.watch.resolve(), args.previous.resolve(),
                 args.previous_results.resolve(), args.auxiliary.resolve(), compact_root=args.compact_root)


if __name__ == "__main__":
    main()
