"""Link isolated W01 raw and native-state Engines that measure penetration."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
import shutil
import sys

from build_w01_probe_cap import substitute
from build_w01_probe_no_depth_cutoff import patch_contact, symbols
from native_source import replace_once
from run_reference_feedback import HERE, SOURCE_REPO, run_logged, sha256, write_status
import w01_raw_native_state as native_state


OUTPUT = HERE / "runs/w01_raw_no_depth_cutoff_20261204_r01"
PANEL = SOURCE_REPO / "FEM/v016_learning/panel_impact_v157"
SCHEMA = "w01-isolated-raw-depth-measurement-build-v1"


def checked(command, output):
    if run_logged(command, output, cwd=PANEL):
        raise RuntimeError(f"W01 raw Engine build command failed: {output}")


def build(output=OUTPUT):
    if sys.platform != "linux":
        raise ValueError("Build the isolated raw Engines inside Ubuntu WSL")
    output = Path(output).resolve()
    if output.parent != (HERE / "runs").resolve():
        raise ValueError("Use a new build directory directly inside w01_feedback_v01/runs")

    stock_engine, stock_bridge = (PANEL / "build" / name for name in ("engine", "bridge.o"))
    observer_build = native_state.BUILD / "build.json"
    observer_receipt = json.loads(observer_build.read_bytes())
    observer = native_state.approved_profile(stock_engine)
    hook = HERE / "w01_raw_native_state.cpp"
    if observer_receipt["inputs_sha256"].get(str(hook)) != sha256(hook):
        raise ValueError("The raw-state hook differs from its validated source")
    build_script = PANEL / "build/build.sh"
    link_base = shlex.split(build_script.read_text().splitlines()[-1])
    if link_base[0] != "gfortran" or "-Wl,--wrap=correct_" not in link_base:
        raise ValueError("Unexpected frozen production raw linker or CORRECT hook")

    source = PANEL / "bridge.cpp"
    contact, header = (PANEL / "frozen" / name for name in ("nurbs_gpts_bridge.cpp", "closest_quadratic.h"))
    cached_paths = (stock_engine, stock_bridge, observer_build, native_state.RECEIPT, build_script,
                    source, contact, header, hook,
                    *(PANEL / flag[1:] for flag in link_base if flag.startswith("@")),
                    *(PANEL / flag for flag in link_base if flag.endswith(".a")))
    checksums = {str(path): sha256(path) for path in cached_paths}
    if any(checksums.get(path) != expected for path, expected in observer_receipt["inputs_sha256"].items()):
        raise ValueError("Production raw inputs differ from the archived observer build")

    output.mkdir(parents=True, exist_ok=False)
    frozen = output / "frozen"
    frozen.mkdir()
    copied_bridge, copied_contact = output / source.name, frozen / contact.name
    shutil.copyfile(source, copied_bridge)
    shutil.copyfile(header, frozen / header.name)
    changed = patch_contact(contact.read_text(encoding="ascii"))
    changed = replace_once(changed, "slave_count==65\n", "(slave_count==65 || slave_count==257)\n")
    copied_contact.write_text(changed, encoding="ascii", newline="\n")

    bridge = output / "bridge.o"
    compile_bridge = ["g++", "-std=c++14", "-O2", "-Wall", "-Wextra", "-c", str(copied_bridge),
                      "-o", str(bridge)]
    checked(compile_bridge, output / "compile.log")
    if symbols(bridge) != symbols(stock_bridge) or sha256(bridge) == checksums[str(stock_bridge)]:
        raise ValueError("The isolated raw bridge did not implement an ABI-compatible change")

    renamed, observer_obj = output / "panel_for_native_state.o", output / "native_state.o"
    rename_command = ["objcopy", "--redefine-sym", "__wrap_correct_=w01_panel_correct_",
                      "--redefine-sym", "dependent_contact_step_=w01_panel_step_", str(bridge), str(renamed)]
    compile_state = ["g++", "-std=c++14", "-O2", "-Wall", "-Wextra", "-Werror", "-c", str(hook),
                     "-o", str(observer_obj)]
    checked(rename_command, output / "rename_native_state.log")
    checked(compile_state, output / "compile_native_state.log")

    raw_engine = output / "engine_w01_raw_no_depth"
    state_engine = output / "engine_w01_raw_state_no_depth"
    raw_link = substitute(substitute(link_base, "build/engine", raw_engine), "build/bridge.o", bridge)
    state_link = substitute(raw_link, raw_engine, state_engine)
    index = state_link.index(str(bridge))
    state_link[index:index+1] = [str(renamed), str(observer_obj)]
    with ThreadPoolExecutor(max_workers=2) as executor:
        raw = executor.submit(checked, raw_link, output / "link_raw.log")
        instrumented = executor.submit(checked, state_link, output / "link_native_state.log")
        raw.result()
        instrumented.result()

    if any(sha256(Path(path)) != digest for path, digest in checksums.items()):
        raise ValueError("An original raw Engine input changed during the isolated link")
    engines = {key: dict(path=str(path), sha256=sha256(path), bytes=path.stat().st_size)
               for key, path in (("raw", raw_engine), ("native_state", state_engine))}
    result = dict(schema=SCHEMA, engines=engines, contact_depth_cutoff_enabled=False, contact_guard_m=None,
                  contact_scope=dict(boundary_nodes=105, closed_slave_nodes=[65, 257], transition_m=20e-6,
                                     transition_pressure_pa=100e6, thickness_m=.01),
                  penetration_history_field="penetration_m", solver_launched=False,
                  old_raw_engine_sha256=checksums[str(stock_engine)], archived_native_state_profile=observer,
                  bridge_object=dict(path=str(bridge), sha256=sha256(bridge)), input_sha256=checksums,
                  generated_contact_source_sha256=sha256(copied_contact),
                  commands=[compile_bridge, rename_command, compile_state, raw_link, state_link])
    write_status(output / "build_receipt.json", result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(json.dumps(build(args.output)["engines"], indent=2), flush=True)
