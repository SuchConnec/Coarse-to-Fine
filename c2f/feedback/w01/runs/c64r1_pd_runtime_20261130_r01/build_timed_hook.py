"""Build a timing-only copy of the exact C64R1 CORRECT used for the W01 comparison."""

import hashlib
import json
import os
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "direct_intercept_speed_stage1_20261125_r01/build_c64r1"
DEST = HERE / "timed_build"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected exactly one source anchor: {old!r}")
    return source.replace(old, new)


def build():
    DEST.mkdir(exist_ok=True)
    receipt = json.loads((SOURCE / "build_receipt.json").read_text())
    cpp = "native_force_feedback.cpp"
    gp = "gp_feedback_c64r1_generated.hpp"
    sources = {cpp: receipt["generated_source_sha256"], **receipt["additional_source_sha256"]}
    scope = HERE.parent.parent
    for name, expected in sources.items():
        original = (SOURCE if (SOURCE / name).exists() else scope) / name
        if digest(original) != expected:
            raise ValueError(f"Changed source: {original}")
        (DEST / name).write_bytes(original.read_bytes())

    gp_path = DEST / gp
    source = gp_path.read_text()
    source = replace(source, "            const double model_time", "            const auto reading = Clock::now();\n            const double model_time")
    source = replace(source, "            --remaining_;", """            --remaining_;
            const auto arithmetic = Clock::now();
            timing.reference_ns += elapsed_ns(reading, arithmetic);
            ++timing.reference_rows;""")
    source = replace(source, "        }\n        for (std::size_t i = 0; i < coordinates; ++i) force", """            timing.pd_update_ns += elapsed_ns(arithmetic, Clock::now());
        }
        const auto adding = Clock::now();
        for (std::size_t i = 0; i < coordinates; ++i) force""")
    source = replace(source, "        if (cycle == pulse_cycle_", "        timing.hold_add_ns += elapsed_ns(adding, Clock::now());\n        if (cycle == pulse_cycle_")
    gp_path.write_text(source)

    native = DEST / cpp
    source = native.read_text()
    source = replace(source, "#include <algorithm>", "#include <algorithm>\n#include <chrono>")
    source = replace(source, '#include "force_cadence.hpp"', '#include "timing.hpp"\n#include "force_cadence.hpp"')
    source = replace(source, "~Replay(){if(active_){try{summary();}", """~Replay(){if(active_){try{
  const auto start=Clock::now();
  summary();
  timing.final_flush_ns = elapsed_ns(start, Clock::now());
  timing.write_receipt();
  }""")
    source = replace(source, "if(!checked_)initialize(n);", """if(!checked_){
   const auto start = Clock::now();
   initialize(n);
   timing.init_ns += elapsed_ns(start, Clock::now());
  }""")
    source = replace(source, "   max_clock_=std::max(max_clock_,nominal_gp_", "   const auto nominal = Clock::now();\n   max_clock_=std::max(max_clock_,nominal_gp_")
    source = replace(source, "dt2,dofs_,force_));\n   if(use_gp_)", "dt2,dofs_,force_));\n   timing.nominal_ns += elapsed_ns(nominal, Clock::now());\n   if(use_gp_)")
    source = replace(source, "  std::copy(a,a+3*n", "  const auto checking = Clock::now();\n  std::copy(a,a+3*n")
    source = replace(source, "  write<std::int32_t>(actual_,cycle);", """  const auto writing = Clock::now();
  timing.apply_audit_ns += elapsed_ns(checking, writing);
  write<std::int32_t>(actual_,cycle);""")
    source = replace(source, "if(count_%4096==0)summary();", "if(count_%4096==0)summary();\n  timing.trace_ns += elapsed_ns(writing, Clock::now());")
    source = replace(source, "try{replay.apply(*n,*cycle,*t,*dt1,*dt2,x,v,mass,a);}", """try{
  const auto begin = Clock::now();
  replay.apply(*n,*cycle,*t,*dt1,*dt2,x,v,mass,a);
  timing.hook_ns += elapsed_ns(begin, Clock::now());
  ++timing.calls;
 }""")
    native.write_text(source)
    (DEST / "timing.hpp").write_bytes((HERE / "timing.hpp").read_bytes())
    def redirect(arg):
        return arg.replace(str(SOURCE), str(DEST))

    for number in range(1, 4):
        name = f"objects{number}.rsp"
        (DEST / name).write_text(redirect((SOURCE / name).read_text()))
    env = dict(os.environ, TMPDIR=str(DEST), TMP=str(DEST), TEMP=str(DEST))
    for stage in ("compile", "link"):
        command = [redirect(arg) for arg in receipt[stage]]
        with (DEST / f"{stage}.log").open("w") as log:
            subprocess.run(command, cwd=DEST, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        receipt[stage] = command
    receipt["production_engine_sha256"] = receipt["engine_sha256"]
    receipt["engine_sha256"] = digest(DEST / "engine_w01_feedback")
    receipt["scope"] = "Timing-only instrumentation of the production C64R1 CORRECT."
    receipt["production_build_receipt"] = str(SOURCE / "build_receipt.json")
    receipt["generated_source_sha256"] = digest(native)
    receipt["additional_source_sha256"].update({gp: digest(gp_path), "timing.hpp": digest(DEST / "timing.hpp")})
    (DEST / "build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(receipt["engine_sha256"], DEST / "engine_w01_feedback", flush=True)


if __name__ == "__main__":
    build()
