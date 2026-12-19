"""Generate native W01 scoring references at two previously unseen speeds."""

from argparse import ArgumentParser, Namespace
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import time

import run_w01_speed_references as references


HOLDOUTS = {1.925: "speed_1p925", 1.975: "speed_1p975"}
RETRY_OUTPUTS = {
    "fine_audit": ("fine_f2/energy_audit.json", "fine_f2/reference_audit.json"),
    "target_projection": ("target_projected_025",),
    "target_exact_constraints": ("target_native_025",),
    "heldout_scoring_clock": ("scoring_halfstep_90ms",),
}
NATIVE_STAGES = {"raw_native": "coarse_raw", "fine_native": "fine_f2"}


@contextmanager
def exclusive_case(path):
    import msvcrt

    with path.open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError(f"A reference launcher already holds {path}") from error
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def check_no_native_writer(folder):
    # If Windows died while awaiting WSL, its native child can still have this
    # case as its working directory. Never archive that child's live outputs.
    script = r"""from pathlib import Path
import os
import sys
case = Path(sys.argv[1]).resolve()
for process in Path('/proc').glob('[0-9]*'):
    try:
        targets = [(process / 'cwd').resolve(strict=True)]
        args = (process / 'cmdline').read_bytes().split(b'\0')
        if b'--run-dir' in args:
            run_dir = args[args.index(b'--run-dir') + 1]
            targets.append(Path(os.fsdecode(run_dir)).resolve())
    except (IndexError, OSError, RuntimeError):
        continue
    if any(target == case or case in target.parents for target in targets):
        print(process.name)
"""
    result = subprocess.run(["wsl.exe", "-d", "Ubuntu", "--cd", "/tmp", "--exec", "python3", "-c",
                             script, references.linux(folder)], check=True, timeout=20,
                            stdout=subprocess.PIPE, text=True)
    if result.stdout.strip():
        raise RuntimeError(f"WSL processes are still using {folder}: {result.stdout.strip()}")


def archive_attempt(folder, stage, items):
    paths = [item for item in items if item.exists()]
    if not paths:
        return
    case_folder = folder.resolve()
    archive = case_folder / "attempts" / f"{stage}-{time.time_ns()}"
    if not archive.resolve().is_relative_to(case_folder):
        raise ValueError(f"Retry archive escaped the case directory: {archive}")
    for path in paths:
        resolved = path.resolve()
        if not resolved.is_relative_to(case_folder) or resolved == case_folder:
            raise ValueError(f"Retry output escaped the case directory: {path}")
    check_no_native_writer(case_folder)
    archive.mkdir(parents=True)
    for path in paths:
        destination = archive / path.relative_to(folder)
        destination.parent.mkdir(parents=True, exist_ok=True)
        path.rename(destination)


def native_completion(repo, run, deck_receipt):
    """Recover a full native run that finished before its checkpoint was written."""
    fem = repo / "FEM"
    binaries = {
        "starter": fem / "Fortran/OpenRadioss/starter/cbuild_starter_linux64_gf/starter_linux64_gf",
        "engine": fem / "v016_learning/panel_impact_v157/build/engine",
    }
    outputs = (references.RESTART, "CONTACTT01", "node_mapping.csv", "panel_history.csv", "selected_states.bin")
    if not all((run / item).is_file() and (run / item).stat().st_size > 0 for item in outputs):
        return None
    if any(references.sha256(run / name) != digest for name, digest in deck_receipt["input_sha256"].items()):
        raise ValueError(f"Preflight deck hashes changed at {run}")
    receipt = {}
    try:
        for name, binary in binaries.items():
            exit_file = "exit_code.txt" if name == "engine" else "starter_exit_code.txt"
            code = int((run / exit_file).read_text(encoding="ascii"))
            begin = int((run / f"{name}_start_ns.txt").read_text(encoding="ascii"))
            end = int((run / f"{name}_end_ns.txt").read_text(encoding="ascii"))
            if code or not 0 < begin < end:
                return None
            receipt[name] = {"exit_code": 0, "seconds": (end - begin) * 1e-9,
                             "binary_sha256": references.sha256(binary)}
        engine = (run / "engine.log").read_text(errors="replace")
        listing = (run / "CONTACT_0000.out").read_text(errors="replace")
        preload_damping = any(float(line.split()[-1]) == 600.
                              for line in listing.splitlines() if "ALPHA IN Y-DIRECTION" in line)
        if "NORMAL TERMINATION" not in engine or not preload_damping:
            return None
    except (FileNotFoundError, ValueError):
        return None
    return receipt


def repair_case(repo, folder, state):
    stages = state["stages"]
    if "decks" not in stages:
        archive_attempt(folder, "decks", [folder / name for name in NATIVE_STAGES.values()])
        return
    for key, name in NATIVE_STAGES.items():
        if key in stages:
            continue
        run = folder / name
        receipt = native_completion(repo, run, stages["decks"][name])
        if receipt is not None:
            stages[key] = receipt
            references.write_status(folder / "status.json", state)
            continue
        archive_attempt(folder, key, [path for path in run.iterdir() if path.name not in references.CORE])
        return
    for key, names in RETRY_OUTPUTS.items():
        if key not in stages:
            archive_attempt(folder, key, [folder / name for name in names])
            return


def prepare_holdout_reference(repo, output, speed_mps, *, cpu=14, resume=False, decks_only=False):
    """Prepare the original 130 ms coarse/F2 protocol and a scoring-only 90 ms target."""
    if os.name != "nt":
        raise RuntimeError("Prepare holdout references from Windows, using the archived WSL solver")
    if speed_mps not in HOLDOUTS or cpu < 0:
        raise ValueError(f"Expected a supported holdout speed and a nonnegative WSL CPU: {HOLDOUTS}")
    repo, output = Path(repo).resolve(), Path(output).resolve()
    case = HOLDOUTS[speed_mps]
    if (output / case).resolve().parent != output:
        raise ValueError(f"Holdout case escaped the campaign directory: {output / case}")
    references.add_import_paths(repo)
    output.mkdir(parents=True, exist_ok=True)
    args = Namespace(repo=repo, output=output, stage="decks" if decks_only else "launch", cpu=cpu, resume=resume)

    def recover(folder, state):
        if not decks_only or "decks" not in state["stages"]:
            repair_case(repo, folder, state)

    with exclusive_case(output / f"{case}_reference.lock"):
        return references.process_case(args, "heldout", case=(case, speed_mps), repair=recover)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("decks", "launch"))
    parser.add_argument("--speed", type=float, choices=tuple(HOLDOUTS), required=True)
    parser.add_argument("--repo", type=Path, default=references.REPO)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=14)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = prepare_holdout_reference(args.repo, args.output, args.speed, cpu=args.cpu, resume=args.resume,
                                       decks_only=args.stage == "decks")
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
