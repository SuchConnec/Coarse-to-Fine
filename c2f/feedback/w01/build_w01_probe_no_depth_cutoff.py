"""Relink an isolated W01 probe with measured contact depth and no magnitude cutoff."""

from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
import subprocess
import sys

from build_w01_probe_cap import CONTACT, DEFAULT_OUTPUT as BASELINE_PROOF, PROBE, checked, substitute
from native_source import replace_once
from run_reference_feedback import HERE, sha256, write_status


DEFAULT_OUTPUT = HERE / "runs/w01_probe_no_depth_cutoff_20261204_r01"
CONTACT_SCOPE = dict(boundary_nodes=105, control_nodes=105, closed_slave_nodes=65, degree=2, quadrature_order=8,
                     transition_m=20e-6, transition_pressure_pa=100e6, thickness_m=.01)


def patch_contact(source):
    pressure = "    double pressure(double depth) const {"
    source = replace_once(source, pressure,
                          "    double penetration_guard() const {\n"
                          "        const bool w01 = boundary_count==105 && control_count==105 && slave_count==65\n"
                          "                     && degree==2 && order==8 && transition==20e-6\n"
                          "                     && pressure_transition==100e6 && thickness==.01;\n"
                          "        return w01 ? std::numeric_limits<double>::infinity() : 8.0*transition;\n"
                          "    }\n\n" + pressure)
    source = replace_once(source, "                if(depth>8.0*transition) {",
                          '                if(!std::isfinite(depth)) throw std::runtime_error("Nonfinite GPTS penetration");\n'
                          "                if(depth>penetration_guard()) {")
    source = replace_once(source, "<<m.failed_point.y<<','<<8*m.transition",
                          "<<m.failed_point.y<<','<<m.penetration_guard()")
    source = replace_once(source, "                result.slave[edge]+=force*left;",
                          '                if(!std::isfinite(force.x) || !std::isfinite(force.y))\n'
                          '                    throw std::runtime_error("Nonfinite GPTS quadrature force");\n'
                          "                result.slave[edge]+=force*left;")
    return replace_once(source, "                result.potential+=scale*potential_density(depth);result.active++;",
                        "                result.potential+=scale*potential_density(depth);\n"
                        '                if(!std::isfinite(result.potential)) throw std::runtime_error("Nonfinite GPTS contact energy");\n'
                        "                result.active++;")


def symbols(path):
    output = subprocess.check_output(["nm", "-g", "--defined-only", str(path)], text=True)
    return {tuple(line.split()[1:]) for line in output.splitlines()}


def build(output=DEFAULT_OUTPUT):
    if sys.platform != "linux":
        raise ValueError("Build the isolated W01 probe inside Ubuntu WSL")
    output = Path(output).resolve()
    if output.parent != (HERE / "runs").resolve():
        raise ValueError("Use a new build directory directly inside w01_feedback_v01/runs")

    stock_receipt = PROBE / "build_receipt.json"
    baseline_receipt = BASELINE_PROOF / "build_receipt.json"
    stock = json.loads(stock_receipt.read_bytes())
    baseline = json.loads(baseline_receipt.read_bytes())
    old_bridge = CONTACT / "bridge.o"
    old_engine = PROBE / "engine_w01_probe_native_v02"
    stock_inputs = {Path(path): digest for path, digest in stock["input_sha256"].items()}
    stock_inputs[old_engine] = stock["engine_sha256"]
    stock_inputs[PROBE / "w01_target_bridge.o"] = stock["bridge_object_sha256"]
    if any(sha256(path) != digest for path, digest in stock_inputs.items()):
        raise ValueError("The frozen probe build inputs changed")
    if (baseline["baseline_bridge_fingerprint_matches"] is not True
            or baseline["baseline_engine_fingerprint_matches"] is not True
            or baseline["baseline_bridge_sha256"] != stock_inputs[old_bridge]
            or baseline["baseline_engine_sha256"] != stock_inputs[old_engine]):
        raise ValueError("The cached bridge and archived probe need their existing bitwise reproduction proof")

    compiler = subprocess.check_output(["g++", "--version"], text=True).splitlines()[0]
    if compiler != stock["compiler_version"]:
        raise ValueError(f"Expected {stock['compiler_version']}; found {compiler}")
    source_paths = (CONTACT / "bridge.cpp", CONTACT / "frozen/nurbs_gpts_bridge.cpp",
                    CONTACT / "frozen/closest_quadratic.h")
    compile_base = baseline["compiler_commands"][0]
    link_base = stock["link_command"]
    if compile_base[:6] != ["g++", "-std=c++14", "-O2", "-Wall", "-Wextra", "-c"]:
        raise ValueError("The original cached bridge compiler flags changed")
    if link_base[0] != "gfortran" or "-Wl,--wrap=correct_" not in link_base:
        raise ValueError("The original probe linker or CORRECT hook changed")
    original_paths = [stock_receipt, baseline_receipt, *source_paths, *stock_inputs,
                      *[Path(arg[1:]) for arg in link_base if arg.startswith("@")],
                      *[Path(arg) for arg in link_base if arg.endswith(".a")]]
    original_hashes = {str(path): sha256(path) for path in original_paths}
    if any(baseline["input_sha256"].get(str(path)) != original_hashes[str(path)] for path in source_paths):
        raise ValueError("Cached contact source differs from the reproduced build")

    output.mkdir(parents=True, exist_ok=False)
    frozen = output / "frozen"
    frozen.mkdir()
    cpp, contact, header = output / "bridge.cpp", frozen / source_paths[1].name, frozen / source_paths[2].name
    shutil.copyfile(source_paths[0], cpp)
    shutil.copyfile(source_paths[2], header)
    contact.write_text(patch_contact(source_paths[1].read_text(encoding="ascii")), encoding="ascii", newline="\n")
    obj = output / "bridge.o"
    compile_command = [*compile_base[:6], str(cpp), "-o", str(obj)]
    checked(compile_command, output / "compile.log")
    old_symbols, new_symbols = symbols(old_bridge), symbols(obj)
    if new_symbols != old_symbols or sha256(obj) == stock_inputs[old_bridge]:
        raise ValueError("The isolated bridge did not implement an ABI-compatible change")
    object_receipt = dict(schema="w01-isolated-probe-depth-measurement-build-v1",
                          bridge_object=str(obj), bridge_object_sha256=sha256(obj),
                          global_definition_symbols=len(new_symbols), baseline_bridge_sha256=stock_inputs[old_bridge],
                          baseline_engine_sha256=stock_inputs[old_engine], compiler_version=compiler,
                          baseline_build_receipt=str(baseline_receipt), compile_command=compile_command,
                          input_sha256=original_hashes,
                          generated_source_sha256={str(p): sha256(p) for p in (cpp, contact, header)},
                          contact_scope=CONTACT_SCOPE, contact_guard_m=None, contact_depth_cutoff_enabled=False,
                          penetration_magnitude_gate=False,
                          penetration_history_field="penetration_m", solver_launched=False)
    write_status(output / "contact_build_receipt.json", object_receipt)
    print(json.dumps({key: object_receipt[key] for key in ("bridge_object", "bridge_object_sha256")}), flush=True)

    engine = output / old_engine.name
    link = substitute(substitute(link_base, old_engine, engine), old_bridge, obj)
    checked(link, output / "link.log")
    if sha256(engine) == stock_inputs[old_engine] or sha256(obj) != object_receipt["bridge_object_sha256"]:
        raise ValueError("The isolated probe does not bind the new bridge object")
    if any(sha256(Path(path)) != digest for path, digest in original_hashes.items()):
        raise ValueError("The original probe build inputs changed during the isolated link")
    receipt = dict(object_receipt, engine=str(engine), engine_sha256=sha256(engine), link_command=link)
    write_status(output / "build_receipt.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = build(args.output)
    print(json.dumps({key: result[key] for key in ("engine", "engine_sha256")}, indent=2), flush=True)
