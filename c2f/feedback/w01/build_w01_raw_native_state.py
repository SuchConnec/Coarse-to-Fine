"""Link the original W01 coarse Engine and a read-only native-step recording wrapper in WSL."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
PANEL = HERE.parent / "FEM/v016_learning/panel_impact_v157"
ROOT = Path("/mnt/f/Coarse-to-Fine/W01-C2F/c64r1_native_state_sidecar_20261130_r01")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if os.name != "posix" or args.root.resolve() != ROOT:
        parser.error("Use the dedicated WSL /mnt/f W01 observer validation root")
    folder = ROOT / "build_buffered_v2"
    folder.mkdir(parents=True, exist_ok=True)
    baseline = PANEL / "build/engine"
    wrapper = HERE / "w01_raw_native_state.cpp"
    script = PANEL / "build/build.sh"
    link = shlex.split(script.read_text().splitlines()[-1])
    if (link[0] != "gfortran" or link.count("build/engine") != 1 or link.count("build/bridge.o") != 1
            or "-Wl,--wrap=correct_" not in link):
        raise ValueError("Unexpected frozen panel Engine link command")
    inputs = {str(p):sha(p) for p in (wrapper, baseline, script, PANEL / "build/bridge.o",
              *(PANEL / f"build/objects{i}.rsp" for i in (1, 2, 3)))}
    receipt = folder / "build.json"
    final = folder / "engine_w01_raw_state"
    if receipt.is_file():
        prior = json.loads(receipt.read_bytes())
        if prior["inputs_sha256"] != inputs or prior["engine_sha256"] != sha(final):
            raise ValueError("Existing W01 observer build has different inputs")
        return
    with tempfile.TemporaryDirectory(prefix="build-", dir=folder) as temp:
        tmp = Path(temp)
        panel, addon, exe = (tmp/n for n in ("panel.o", "state.o", "engine"))
        env = dict(os.environ, TMPDIR=str(tmp), TMP=str(tmp), TEMP=str(tmp))
        commands = [
            ["objcopy", "--redefine-sym", "__wrap_correct_=w01_panel_correct_",
             "--redefine-sym", "dependent_contact_step_=w01_panel_step_", str(PANEL / "build/bridge.o"), str(panel)],
            ["g++", "-std=c++14", "-O2", "-Wall", "-Wextra", "-Werror", "-c", str(wrapper), "-o", str(addon)],
        ]
        link[link.index("build/engine")] = str(exe)
        index = link.index("build/bridge.o")
        link[index:index+1] = [str(panel), str(addon)]
        commands.append(link)
        for command in commands:
            subprocess.run(command, cwd=PANEL, env=env, check=True)
        if final.is_file() and sha(final) != sha(exe):
            raise ValueError("Unreceipted observer executable differs from rebuilt bytes")
        if not final.exists():
            os.rename(exe, final)
        versions = {tool: subprocess.check_output([tool, "--version"], text=True).splitlines()[0]
                    for tool in ("g++","gfortran","ld","objcopy")}
        result = dict(schema="w01-raw-state-engine-build-v1", inputs_sha256=inputs, toolchain=versions,
                      baseline_sha256=inputs[str(baseline)], engine_sha256=sha(final),
                      engine=str(final), commands=commands)
        staged = tmp / "build.json"
        staged.write_text(json.dumps(result, indent=2) + "\n")
        os.rename(staged, receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    main()
