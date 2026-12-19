"""Build a fresh W01 C64R1 restart for a speed-only inference request."""

import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from time import perf_counter

from run_reference_feedback import sha256, write_status
from run_w01_speed_references import CORE, RESTART, STARTER_TIMEOUT


def starter_with_drive(text, speed, spin):
    """Change the two prescribed velocity scales on the frozen native mesh."""
    rows = text.splitlines()
    for number, value in ((1, speed), (2, spin)):
        index = rows.index(f"/IMPVEL/{number}") + 3
        rows[index] = "".join(f"{x:20.10E}" for x in (1., value, 0., 1.))
    return ("\n".join(rows) + "\n").encode("ascii")


def build_fresh_source(template, speed, output, cpu, repo):
    start = perf_counter()
    template, output, repo = map(Path, (template, output, repo))
    if not math.isfinite(speed) or speed <= 0 or cpu not in os.sched_getaffinity(0):
        raise ValueError("Expected a positive speed and an available CPU")
    output.mkdir(parents=True, exist_ok=False)
    meta = json.loads((template / "geometry.json").read_text())
    if meta["level"] != "C64R1" or meta["nodes"] != 339:
        raise ValueError("Expected the fixed W01 C64R1 mesh")
    spin = speed * meta["prescribed_spin_rad_s"] / meta["drive_speed_mps"]
    card = "CONTACT_0000.rad"
    deck = (template / card).read_text(encoding="ascii")
    (output / card).write_bytes(starter_with_drive(deck, speed, spin))
    for name in (*CORE, "node_mapping.csv"):
        if name not in (card, "geometry.json"):
            shutil.copyfile(template / name, output / name)
    meta.update(drive_speed_mps=speed, prescribed_spin_rad_s=spin, campaign_role="inference")
    write_status(output / "geometry.json", meta)

    radioss = repo / "FEM/Fortran/OpenRadioss"
    executable = radioss / "starter/cbuild_starter_linux64_gf/starter_linux64_gf"
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               RAD_CFG_PATH=str(radioss / "hm_cfg_files"), LD_LIBRARY_PATH=str(radioss / "exec"),
               TMPDIR=str(output), TEMP=str(output), TMP=str(output))
    command = ["taskset", "-c", str(cpu), str(executable), "-i", card, "-np", "1"]
    with (output / "starter.log").open("xb") as log:
        launch = perf_counter()
        child = subprocess.run(command, cwd=output, env=env, stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT, timeout=STARTER_TIMEOUT)
        exit_time = perf_counter()
    listing = (output / "CONTACT_0000.out").read_text(errors="replace")
    errors = re.findall(r"(\d+)\s+ERROR\(S\)", listing)
    if child.returncode or not errors or int(errors[-1]) or (output / RESTART).stat().st_size == 0:
        raise RuntimeError(f"Fresh native Starter failed; see {output / 'starter.log'}")

    hashes = {name: sha256(output / name) for name in (*CORE, RESTART, "node_mapping.csv")}
    receipt = output / "fresh_starter.json"
    data = dict(schema="w01-fresh-inference-starter-v1", speed_m_s=speed, spin_rad_s=spin,
                cpu=cpu, command=command, returncode=child.returncode, native_errors=int(errors[-1]),
                template=str(template), template_deck_sha256=sha256(template / card),
                mapping_source="fixed C64R1 mesh; checked against the live native map on force initialization",
                source_sha256=hashes, deck_assembly_s=launch-start, starter_wall_s=exit_time-launch)
    write_status(receipt, data)
    return dict(deck_assembly_s=data["deck_assembly_s"], starter_wall_s=data["starter_wall_s"],
                source_preparation_s=perf_counter()-start, receipt=str(receipt))
