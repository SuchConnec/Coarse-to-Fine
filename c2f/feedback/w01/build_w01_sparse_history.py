"""Relink a trace-capable W01 C64R1 engine with an opt-in sampled observer."""

import argparse
from pathlib import Path
import shutil

from native_source import replace_once
from run_reference_feedback import HERE, REL, SOURCE_REPO, run_logged, sha256, write_status
from run_w01_c64r1_replay import C64R1, read_json, verify_engine


def build(base, output):
    verify_engine(base, C64R1, skip_applied_trace=True)
    parent = read_json(base.parent / "build_receipt.json")
    cached = SOURCE_REPO / REL / "performance_v01/contact/cached"
    output.mkdir(parents=True, exist_ok=False)
    frozen = output / "frozen"
    frozen.mkdir()
    dependencies = [cached / "bridge.cpp", cached / "frozen/nurbs_gpts_bridge.cpp",
                    cached / "frozen/closest_quadratic.h", HERE / "w01_history.hpp"]
    shutil.copyfile(dependencies[2], frozen / dependencies[2].name)
    shutil.copyfile(dependencies[3], output / dependencies[3].name)
    bridge = '#include "w01_history.hpp"\n' + dependencies[0].read_text()
    bridge = replace_once(bridge, " ids.assign(ex,ex+n);",
                          " w01_history::contact.configure();\n ids.assign(ex,ex+n);")
    bridge = replace_once(bridge, " summary<<*cy<<",
                          " if(w01_history::stride){\n"
                          "  auto& history=w01_history::contact;\n"
                          "  history.min_area_ratio=minratio;history.max_fixed_displacement=maxfixed;\n"
                          "  history.cumulative_correction_work=work;\n"
                          " }\n if(w01_history::due(*cy)) summary<<*cy<<")
    bridge = replace_once(bridge, "if(*t+1e-14>=next)",
                          "if(w01_history::stride ? w01_history::due(*cy) : *t+1e-14>=next)")
    bridge = replace_once(bridge, "if(*cy%100==0)", "if(!w01_history::stride && *cy%100==0)")
    contact = dependencies[1].read_text()
    contact = replace_once(contact, "    history<<*cycle<<",
                           "    if(w01_history::stride){\n"
                           "        w01_history::contact.observe(*cycle,*time,engine->cached.active,\n"
                           "            engine->cached.maximum_penetration,slave_resultant.x,slave_resultant.y);\n"
                           "        if(!w01_history::due(*cycle)) return;\n"
                           "    }\n    history<<*cycle<<")
    contact = replace_once(contact, "if(*cycle%50==0)", "if(!w01_history::stride && *cycle%50==0)")
    cpp = output / "bridge.cpp"
    cpp.write_text(bridge)
    (frozen / "nurbs_gpts_bridge.cpp").write_text(contact)
    obj = output / "bridge.o"
    compile = ["g++", "-std=c++14", "-O2", "-Wall", "-Wextra", "-c", str(cpp), "-o", str(obj)]
    if run_logged(compile, output / "compile.log"):
        raise RuntimeError(f"Observer compilation failed: {output / 'compile.log'}")
    link = parent["link"].copy()
    engine = output / base.name
    for old, new in ((base, engine), (cached / "bridge.o", obj)):
        if link.count(str(old)) != 1:
            raise ValueError(f"Expected one {old} in the original link command")
        link[link.index(str(old))] = str(new)
    if run_logged(link, output / "link.log"):
        raise RuntimeError(f"Observer engine link failed: {output / 'link.log'}")
    receipt = dict(parent, parent_engine=verify_engine(base, C64R1), engine_sha256=sha256(engine),
                   link=link, observer_compile=compile, optional_history_stride=True,
                   observer_sources={str(f): sha256(f) for f in dependencies},
                   generated_observer_sources={str(f): sha256(f) for f in (cpp, frozen / "nurbs_gpts_bridge.cpp")},
                   scope="C64R1 trace-capable force hook and optional history cadence in the observer bridge.")
    write_status(output / "build_receipt.json", receipt)
    return engine


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.base_engine.resolve(), args.output.resolve()))
