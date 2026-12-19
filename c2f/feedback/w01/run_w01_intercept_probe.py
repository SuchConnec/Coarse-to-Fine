"""Capture native W01 forces against an audited target in WSL scratch."""

from argparse import ArgumentParser
from errno import EXDEV
import json
from pathlib import Path
import shutil
import tempfile

import run_w01_speed_references as raw


def _archive_file(source, destination):
    if not source.is_symlink():
        try:
            source.replace(destination)
            return
        except OSError as error:
            if error.errno != EXDEV:
                raise
    # Preserve copyfile's symlink behavior and publish a cross-device copy only once complete.
    with tempfile.TemporaryDirectory(prefix=".w01-probe-archive-", dir=destination.parent) as path:
        staged = Path(path) / destination.name
        shutil.copyfile(source, staged)
        staged.replace(destination)


def capture(source, target, output, cpu, *, engine_override=None):
    audit = json.loads(target.with_name("target_audit.json").read_text(encoding="utf-8"))
    if not audit["passed"] or raw.sha256(target) != audit["sha256"]:
        raise ValueError(f"Probe input does not match its target audit: {target}")
    output.mkdir(exist_ok=False)
    _, _, native = raw.paths(raw.REPO)
    engine = (native / "probe_build_01/engine_w01_probe_native_v02"
              if engine_override is None else engine_override.resolve())
    engine_receipt = json.loads((engine.parent / "build_receipt.json").read_text(encoding="utf-8"))
    if (engine_override is not None and Path(engine_receipt["engine"]).resolve() != engine
            or raw.sha256(engine) != engine_receipt["engine_sha256"]):
        raise ValueError(f"The archived probe engine changed: {engine}")
    scratch = Path(tempfile.mkdtemp(prefix=f"w01-probe-{source.parent.name}-", dir=output))
    preserve_scratch = False
    try:
        for item in (*raw.CORE, raw.RESTART):
            shutil.copyfile(source / item, scratch / item)
        deck = scratch / "CONTACT_0001.rad"
        lines = deck.read_text(encoding="ascii").splitlines()
        end_s = audit.get("required_probe_end_s", .5 * (audit["last_capture_tt_s"] + audit["ghost_position_tt_s"]))
        lines[lines.index("/RUN/CONTACT/1") + 1] = f"{end_s:.16e}"
        deck.write_text("\n".join(lines) + "\n", encoding="ascii")
        meta = json.loads((scratch / "geometry.json").read_text(encoding="utf-8"))
        meta["end_s"] = end_s
        raw.write_status(scratch / "geometry.json", meta)
        staged_target = scratch / "w01_target_native.bin"
        shutil.copyfile(target, staged_target)
        (scratch / "w01_probe_mode.on").touch()
        hashes = {item.name: raw.sha256(item) for item in scratch.iterdir()}
        if hashes[staged_target.name] != audit["sha256"]:
            raise ValueError("The staged target differs from the audited target")
        state = {"phase": "running", "scratch": str(scratch), "cpu": cpu, "required_end_s": end_s,
                 "input_sha256": hashes, "source": str(source), "target": str(target),
                 "case_specific_starter": True}
        if engine_override is not None:
            state["experimental_engine"] = {"path": str(engine), "sha256": engine_receipt["engine_sha256"]}
        status = output / "status.json"
        raw.write_status(status, state)
        try:
            result = raw.engine_run(raw.REPO, scratch, engine, cpu, scratch_root=scratch)
            if not (scratch / "w01_probe_capture.bin").is_file():
                raise ValueError("Native probe completed without its force capture")
            state.update(phase="complete", normal_termination=True, returncode=0, engine=result)
        except Exception as error:
            state.update(phase="failed", normal_termination=False, error=str(error))
            raise
        finally:
            # Keep unarchived evidence available if a move or terminal receipt fails.
            preserve_scratch = True
            files = [item for item in scratch.iterdir() if item != staged_target and item.is_file()]
            # Copy links before moving any scratch files they may reference.
            for item in sorted(files, key=lambda item: not item.is_symlink()):
                _archive_file(item, output / item.name)
            raw.write_status(status, state)
            preserve_scratch = False
        return result
    finally:
        if not preserve_scratch:
            if scratch.resolve().parent != output.resolve():
                raise ValueError(f"Probe scratch points outside its output directory: {scratch}")
            shutil.rmtree(scratch)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--engine", type=Path, help="Use a separate probe Engine verified by its build receipt")
    args = parser.parse_args()
    print(capture(args.source, args.target, args.output, args.cpu, engine_override=args.engine), flush=True)


if __name__ == "__main__":
    main()
