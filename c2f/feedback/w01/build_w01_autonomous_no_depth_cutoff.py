"""Relink the validated dense C64R1 autonomous GP Engine with measured-only contact depth."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256 as hashlib_sha256
import json
from pathlib import Path
import shlex
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from build_w01_probe_cap import CONTACT, checked, substitute
from build_w01_probe_no_depth_cutoff import DEFAULT_OUTPUT as MEASURED_CONTACT
from run_reference_feedback import HERE, sha256, write_status
from run_w01_c64r1_replay import C64R1, verify_engine


BASE = HERE / "runs/c64r1_applied_trace_20261130_r01/build_c64r1/engine_w01_feedback"
OUTPUT = HERE / "runs/w01_wide_gp_pilot_no_depth_20261206_r01"


def response_inputs(command):
    members = {}
    for flag in command:
        if not flag.startswith("@"):
            continue
        path = Path(flag[1:])
        rows = [shlex.split(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if not rows or any(len(row) != 1 or not Path(row[0]).is_absolute() or not row[0].endswith(".o") for row in rows):
            raise ValueError(f"Unexpected object layout in frozen linker response file: {path}")
        members[flag] = [row[0] for row in rows]
    if len(members) != 3:
        raise ValueError("Expected all three frozen linker response files")
    return members


def stage_link(command, members, paths, scratch):
    directory = scratch / "objects"
    directory.mkdir()

    def copy(item):
        index, path = item
        source = Path(path)
        staged = directory / f"{index:04d}-{source.name}"
        data = source.read_bytes()
        staged.write_bytes(data)
        digest = hashlib_sha256(data).hexdigest()
        if sha256(staged) != digest:
            raise ValueError(f"Native-scratch copy differs from the frozen link input: {path}")
        return path, (staged, digest)

    with ThreadPoolExecutor(max_workers=8) as executor:
        copies = dict(executor.map(copy, enumerate(paths)))
    response_map = {}
    for flag, objects in members.items():
        path = scratch / Path(flag[1:]).name
        path.write_text("\n".join(shlex.quote(str(copies[item][0])) for item in objects) + "\n", encoding="utf-8")
        response_map[flag] = f"@{path}"
    staged_command = [str(copies[part][0]) if part in copies else response_map.get(part, part) for part in command]
    return staged_command, copies


def build(output=OUTPUT):
    if sys.platform != "linux":
        raise ValueError("Use Ubuntu WSL to relink the autonomous Engine")
    output = Path(output).resolve()
    if output.parent != (HERE / "runs").resolve():
        raise ValueError("Use a new build folder under w01_feedback_v01/runs")
    started = perf_counter()
    parent_engine = verify_engine(BASE, C64R1, skip_applied_trace=True)
    stock_path = BASE.parent / "build_receipt.json"
    stock = json.loads(stock_path.read_bytes())
    if stock.get("optional_history_stride"):
        raise ValueError("This build preserves the dense stock observer")
    original_bridge = CONTACT / "bridge.o"
    contact_path = MEASURED_CONTACT / "contact_build_receipt.json"
    contact_info = json.loads(contact_path.read_bytes())
    bridge = MEASURED_CONTACT / "bridge.o"
    if (contact_info.get("contact_depth_cutoff_enabled") is not False
            or "contact_guard_m" not in contact_info or contact_info["contact_guard_m"] is not None
            or contact_info.get("contact_scope", {}).get("closed_slave_nodes") != 65
            or contact_info.get("bridge_object") != str(bridge) or sha256(bridge) != contact_info["bridge_object_sha256"]
            or sha256(original_bridge) != contact_info["baseline_bridge_sha256"]):
        raise ValueError("The separately verified W01 cached contact object is required")
    link = stock["link"]
    if link[0] != "gfortran" or "-Wl,--wrap=correct_" not in link:
        raise ValueError("Unexpected frozen autonomous link entry")
    members = response_inputs(link)
    paths = tuple(dict.fromkeys([*(item for rows in members.values() for item in rows),
                                 *(part for part in link if part.endswith((".o", ".a"))), str(bridge)]))
    provenance_paths = (stock_path, contact_path, *(Path(flag[1:]) for flag in members))
    provenance = {str(path): sha256(path) for path in provenance_paths}
    output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="w01-autonomous-link-", dir="/tmp") as temporary:
        scratch = Path(temporary).resolve()
        if scratch.parent != Path("/tmp").resolve():
            raise ValueError("Link scratch escaped its WSL-native directory")
        staged_link, staged = stage_link(link, members, paths, scratch)
        staged_at = perf_counter()
        print(f"Copied and verified {len(staged)} linker inputs in {staged_at-started:.2f} s", flush=True)

        baseline_engine = scratch / "baseline" / BASE.name
        baseline_engine.parent.mkdir()
        baseline_link = substitute(staged_link, BASE, baseline_engine)
        checked(baseline_link, output / "link_baseline.log")
        if sha256(baseline_engine) != parent_engine["sha256"]:
            raise ValueError("WSL-native scratch relink failed to reproduce the frozen autonomous Engine")
        baseline_at = perf_counter()

        engine = scratch / BASE.name
        candidate_link = substitute(substitute(staged_link, BASE, engine), staged[str(original_bridge)][0], staged[str(bridge)][0])
        checked(candidate_link, output / "link.log")
        engine_hash = sha256(engine)
        if engine_hash == parent_engine["sha256"] or staged[str(bridge)][1] != contact_info["bridge_object_sha256"]:
            raise ValueError("The isolated autonomous Engine did not bind the measured-only bridge")
        if any(sha256(Path(path)) != digest for path, digest in provenance.items()):
            raise ValueError("An archived build receipt or linker response changed during the isolated build")
        final = output / engine.name
        shutil.copy2(engine, final)
        if sha256(final) != engine_hash:
            raise ValueError("The published autonomous Engine differs from its native-scratch build")

    ordered_digest = hashlib_sha256()
    for path, (_, digest) in staged.items():
        ordered_digest.update(f"{path}\0{digest}\n".encode("utf-8"))
    receipt = dict(stock, schema="w01-c64r1-autonomous-depth-measurement-build-v1", engine=str(final),
                   engine_sha256=engine_hash, parent_engine=parent_engine,
                   link=substitute(substitute(link, BASE, final), original_bridge, bridge),
                   scratch_baseline_link=baseline_link, scratch_candidate_link=candidate_link,
                   source_receipts_and_responses_sha256=provenance,
                   link_input_count=len(staged), ordered_link_input_sha256=ordered_digest.hexdigest(),
                   frozen_autonomous_engine_reproduced=True,
                   contact_object=dict(path=str(bridge), sha256=contact_info["bridge_object_sha256"]),
                   contact_depth_cutoff_enabled=False, contact_guard_m=None, penetration_history_field="penetration_m",
                   windowed_observer=False, optional_applied_trace=True, optional_history_stride=False,
                   solver_launched=False, stage_wall_s=staged_at-started,
                   baseline_link_wall_s=baseline_at-staged_at, total_build_wall_s=perf_counter()-started,
                   scope="C64R1 autonomous GP and PD with native motion history and measured contact depth.")
    write_status(output / "build_receipt.json", receipt)
    verify_engine(final, C64R1, expected_sha=engine_hash, skip_applied_trace=True)
    return receipt


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    receipt = build(args.output)
    print(json.dumps({key: receipt[key] for key in ("engine", "engine_sha256", "total_build_wall_s")}, indent=2), flush=True)
