"""Build an isolated W01 165-um probe by relinking the frozen 160-um Engine."""

from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
import subprocess
import sys

from native_source import replace_once
from run_reference_feedback import HERE, REL, SOURCE_REPO, run_logged, sha256, write_status


DEFAULT_OUTPUT = HERE / "runs/w01_probe_cap_165_20261203_r01"
REFERENCE = SOURCE_REPO / REL
CONTACT = REFERENCE / "performance_v01/contact/cached"
PROBE = REFERENCE / "replay_native_v02/probe_build_01"
ERROR_CHECK = "if(depth>8.0*transition)"
ERROR_REPORT = "<<m.failed_point.y<<','<<8*m.transition"
GUARD_METHOD = "    double pressure(double depth) const {"


def patched_contact(source):
    result = replace_once(
        source, GUARD_METHOD,
        "    double penetration_guard() const {\n"
        "        return transition == 20e-6 ? 165e-6 : 8.0*transition;\n"
        "    }\n\n" + GUARD_METHOD,
    )
    result = replace_once(result, ERROR_CHECK, "if(depth>penetration_guard())")
    result = replace_once(result, ERROR_REPORT, "<<m.failed_point.y<<','<<m.penetration_guard()")
    original = replace_once(result, "if(depth>penetration_guard())", ERROR_CHECK)
    original = replace_once(original, "<<m.failed_point.y<<','<<m.penetration_guard()", ERROR_REPORT)
    if original.replace(result[result.index("    double penetration_guard()"):result.index(GUARD_METHOD)], "", 1) != source:
        raise ValueError("The generated contact source changes more than the penetration guard")
    return result


def substitute(command, old, new):
    old = str(old)
    if command.count(old) != 1:
        raise ValueError(f"Expected one {old} in the frozen probe link")
    return [str(new) if item == old else item for item in command]


def checked(command, log):
    if run_logged(command, log):
        raise RuntimeError(f"W01 probe build command failed: {log}")


def build(output=DEFAULT_OUTPUT):
    if sys.platform != "linux":
        raise ValueError("Use this builder inside WSL to keep the frozen Linux toolchain and paths")
    output = Path(output).resolve()
    if output.parent != (HERE / "runs").resolve():
        raise ValueError("Use a new build directory directly inside w01_feedback_v01/runs")
    receipt_path = PROBE / "build_receipt.json"
    old = json.loads(receipt_path.read_bytes())
    old_engine = PROBE / "engine_w01_probe_native_v02"
    old_bridge = CONTACT / "bridge.o"
    target_bridge = PROBE / "w01_target_bridge.o"
    verified = {Path(path): digest for path, digest in old["input_sha256"].items()}
    verified.update({old_engine: old["engine_sha256"], target_bridge: old["bridge_object_sha256"]})
    if any(sha256(path) != digest for path, digest in verified.items()):
        raise ValueError("A frozen W01 probe input differs from its build receipt")
    compiler = subprocess.check_output(["g++", "--version"], text=True).splitlines()[0]
    if compiler != old["compiler_version"]:
        raise ValueError(f"Probe baseline used {old['compiler_version']}; found {compiler}")
    old_link = old["link_command"]
    if old_link[0] != "gfortran" or "-Wl,--wrap=correct_" not in old_link:
        raise ValueError("Unexpected frozen probe linker or correction hook")

    sources = (CONTACT / "bridge.cpp", CONTACT / "frozen/nurbs_gpts_bridge.cpp",
               CONTACT / "frozen/closest_quadratic.h")
    recorded_inputs = [receipt_path, *verified, *sources, CONTACT.parent / "build.sh",
                       *[Path(arg[1:]) for arg in old_link if arg.startswith("@")],
                       *[Path(arg) for arg in old_link if arg.endswith(".a")]]
    fingerprints = {str(path): sha256(path) for path in recorded_inputs}

    output.mkdir(parents=True, exist_ok=False)
    frozen = output / "frozen"
    frozen.mkdir()
    cpp = output / "bridge.cpp"
    contact = frozen / sources[1].name
    shutil.copyfile(sources[0], cpp)
    shutil.copyfile(sources[1], contact)
    shutil.copyfile(sources[2], frozen / sources[2].name)
    baseline_obj = output / "baseline_bridge.o"
    object_path = output / "bridge.o"
    # Original flags are recorded by performance_v01/contact/build.sh.
    compile_base = ["g++", "-std=c++14", "-O2", "-Wall", "-Wextra", "-c", str(cpp),
                    "-o", str(baseline_obj)]
    checked(compile_base, output / "compile_baseline.log")
    baseline_object_hash = sha256(baseline_obj)
    if baseline_object_hash != verified[old_bridge]:
        raise ValueError("The copied, unmodified contact bridge did not reproduce its frozen object")

    baseline_engine = output / "baseline_probe_engine"
    baseline_link = substitute(substitute(old_link, old_engine, baseline_engine), old_bridge, baseline_obj)
    checked(baseline_link, output / "link_baseline.log")
    baseline_engine_hash = sha256(baseline_engine)
    if baseline_engine_hash != old["engine_sha256"]:
        raise ValueError("Relinking the reproduced contact bridge did not reproduce the frozen probe Engine")

    contact.write_text(patched_contact(contact.read_text(encoding="ascii")), encoding="ascii", newline="\n")
    compile_candidate = substitute(compile_base, baseline_obj, object_path)
    checked(compile_candidate, output / "compile.log")
    engine = output / old_engine.name
    link = substitute(substitute(old_link, old_engine, engine), old_bridge, object_path)
    checked(link, output / "link.log")
    if sha256(object_path) == baseline_object_hash or sha256(engine) == baseline_engine_hash:
        raise ValueError("The isolated probe did not incorporate the requested penetration guard")
    if any(sha256(Path(path)) != digest for path, digest in fingerprints.items()):
        raise ValueError("A frozen W01 build input changed during this isolated build")

    result = dict(schema="w01-isolated-probe-penetration-cap-build-v1", engine=str(engine),
                  engine_sha256=sha256(engine), bridge_object=str(object_path), bridge_object_sha256=sha256(object_path),
                  compiler_version=compiler, baseline_bridge_sha256=baseline_object_hash,
                  baseline_engine_sha256=baseline_engine_hash, baseline_bridge_fingerprint_matches=True,
                  baseline_engine_fingerprint_matches=True,
                  compiler_commands=[compile_base, compile_candidate], baseline_link_command=baseline_link,
                  link_command=link, input_sha256=fingerprints,
                  generated_source_sha256={str(contact): sha256(contact), str(cpp): sha256(cpp),
                                           str(frozen / sources[2].name): sha256(frozen / sources[2].name)},
                  old_penetration_guard_m=160e-6, new_penetration_guard_m=165e-6, transition_m=20e-6,
                  scope="Only hard penetration stop and its failure receipt change for the W01 transition. The penalty law is preserved.",
                  solver_launched=False)
    write_status(output / "build_receipt.json", result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = build(args.output)
    print(json.dumps({key: result[key] for key in ("engine", "engine_sha256", "bridge_object", "bridge_object_sha256")}, indent=2))
