"""Launch the serial W01 full-trajectory and force-cadence experiments from Windows."""
from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys

from run_reference_feedback import REL, SOURCE_REPO, write_status


HERE = Path(__file__).resolve().parent
ROOT = Path("F:/Coarse-to-Fine/W01-C2F")
TRUE6 = ROOT / "feedback_reference_true6us_01"


def linux(path):
    absolute = path.resolve()
    return f"/mnt/{absolute.drive[0].lower()}/{Path(*absolute.parts[1:]).as_posix()}"


def windows_python(script, *args):
    return [sys.executable, "-B", "-u", str(script), *map(str, args)]


def ubuntu_python(script, *args):
    return ["wsl.exe", "-d", "Ubuntu", "--exec", "python3", "-B", "-u", linux(script), *args]


def execute(command, log):
    with log.open("xb") as stream:
        return subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("full", "average6", "true6"))
    args = parser.parse_args()
    if os.name != "nt":
        raise RuntimeError("Launch from the Windows Python environment with NumPy and SciPy")
    stages = {
        "full": [("full", ubuntu_python(HERE / "run_reference_feedback.py", "--full"))],
        "average6": [("average6", ubuntu_python(HERE / "run_average6_feedback.py"))],
        "true6": [
            ("true6_target", windows_python(HERE / "prepare_true6_target.py", "--output", TRUE6 / "target")),
            ("true6_probe", ubuntu_python(HERE / "run_true6_feedback.py", "probe")),
            ("true6_labels", windows_python(SOURCE_REPO / REL / "replay_native_v02/build_labels_native.py",
                                             TRUE6 / "probe", "--out", TRUE6 / "labels")),
            ("true6_replay", ubuntu_python(HERE / "run_true6_feedback.py", "replay")),
        ],
    }
    lane = args.only or "all"
    campaign = ROOT / f"feedback_followup_{lane}_01"
    campaign.mkdir(parents=True, exist_ok=False)
    status_path = campaign / "status.json"
    groups = [args.only] if args.only else list(stages)
    status = {"phase": "starting", "groups": groups, "steps": {}}
    failed = False
    for group in groups:
        for name, command in stages[group]:
            log = campaign / f"{name}.log"
            status["phase"] = name
            status["steps"][name] = {"phase": "running", "log": str(log)}
            write_status(status_path, status)
            try:
                rc = execute(command, log)
            except OSError as error:
                status["steps"][name].update(phase="launch_error", error=str(error))
                write_status(status_path, status)
                failed = True
                break
            status["steps"][name].update(phase="exited", returncode=rc)
            write_status(status_path, status)
            if rc:
                failed = True
                break
    status["phase"] = "finished_with_failures" if failed else "finished"
    write_status(status_path, status)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
