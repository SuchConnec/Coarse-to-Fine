"""Relink the frozen W01 C64R1 wide-pilot Engine for pure native timing."""

import argparse
import json
from pathlib import Path
import re
import shlex
import shutil
import sys
from tempfile import TemporaryDirectory

from build_w01_autonomous_no_depth_cutoff import BASE, OUTPUT as WIDE_BUILD, response_inputs, stage_link
from build_w01_probe_cap import checked, substitute
from native_source import replace_once
from run_reference_feedback import HERE, REL, SOURCE_REPO, sha256, write_status
from run_w01_c64r1_replay import C64R1, verify_engine
from wide_native_clock import MAX_AFFINE_ROWS, MAX_END_S, MAX_NATIVE_STEPS, MAX_NOMINAL_BINS


OUTPUT = HERE / "runs/w01_pure_inference_engine_20261215_r01"
CPP_FLAGS = ["g++", "-std=c++14", "-O2", "-Wall", "-Wextra", "-c"]


def patch_resol(source):
    anchor = "              INTEGER :: SZ_NPCONT2\n"
    source = replace_once(source, anchor, anchor + "              INTEGER :: W01_TIMED\n")
    anchor = " 100          CONTINUE\n"
    source = replace_once(source, anchor, "              W01_TIMED=0\n" + anchor + """              IF (NCYCLE == 0) THEN
                CALL W01_INFERENCE_BEGIN(NUMNOD,NCYCLE,TT,NODES%X,NODES%MS,NODES%ITAB,
     .               NSPMD,NTHREAD,MERGE(1,0,SENSORS%ANIM_ID/=0.OR.SENSORS%NANIM/=0
     .               .OR.H3D_DATA%N_SENS_H3D>0.OR.IRAD2R==1),W01_TIMED)
              ENDIF
""")
    anchor = "              ! Restart File criteria\n"
    source = replace_once(source, anchor, """              IF (W01_TIMED>0.AND.NCYCLE==W01_TIMED)
     .          CALL W01_INFERENCE_END(NUMNOD,NCYCLE,TT,NODES%X,NODES%V)

""" + anchor)
    # These are absent in the isolated fixed-protocol working directory.
    # Guard actual calls, including continuation lines, without changing them.
    for name, count in {
        "MANCTR": 1, "APPLY_TARGET_STATE": 1, "LIMIT_TARGET_TIME_STEP": 1,
        "DUMP_DT_DIAGNOSTIC_STAGE": 4, "DUMP_COARSE_FORCE": 1,
    }.items():
        pattern = rf"(?m)^([ ]*)CALL {name}\("
        source, replaced = re.subn(pattern, rf"\1IF (W01_TIMED==0) CALL {name}(", source)
        if replaced != count:
            raise ValueError(f"Unexpected Fortran call count for {name}: {replaced}")
    return source


def patch_ecrit(source):
    anchor = "      INTEGER IPRI, INFO, I,M, JPRI, ILIGN,ITHIS, ADRRPM, ISENS,NTY,INTHE,IABFIS\n"
    source = replace_once(source, anchor, anchor + "      INTEGER W01_INFERENCE_PRINT_ALLOWED\n")
    return replace_once(source, "      IF(IPRI==0)THEN\n",
                        "      IF(IPRI==0.AND.W01_INFERENCE_PRINT_ALLOWED()/=0)THEN\n")


def ecrit_source_and_command():
    engine = SOURCE_REPO / "FEM/Fortran/OpenRadioss/engine"
    build = engine / "cbuild_engine_linux64_gf/CMakeFiles"
    rules = build / "engine_linux64_gf.dir"
    obj = rules / "source/output/ecrit.F.o"
    source = engine / "source/output/ecrit.F"
    for path in (obj, source):
        if not path.is_file():
            raise ValueError(f"Missing original ECRIT input: {path}")
    flag_file = (rules / "flags.make").read_text(encoding="utf-8")
    include_line = next(line for line in flag_file.splitlines() if line.startswith("Fortran_INCLUDES = "))
    command = next(line.strip() for line in (rules / "build.make").read_text(encoding="utf-8").splitlines()
                   if line.startswith("\t/usr/bin/gfortran ") and
                   f"-c {source} -o " in line)
    flags = shlex.split(command[:command.index(" -c ")]
                        .replace("$(Fortran_DEFINES)", "")
                        .replace("$(Fortran_INCLUDES)", include_line.split(" = ", 1)[1])
                        .replace("$(Fortran_FLAGS)", f"-I{build / 'modules'}"))
    return source, obj, flags


def patch_force(source):
    source = replace_once(source, " bool record_applied_trace_ = true;",
                          " bool record_applied_trace_ = true, timed_ = false;")
    source = replace_once(source, " void initialize(int n){",
                          " void initialize(int n, bool timed){\n  timed_ = timed;")
    source = replace_once(source, '  record_applied_trace_ = !exists("w01_skip_applied_trace.on");',
                          '  record_applied_trace_ = !timed_ && !exists("w01_skip_applied_trace.on");')
    source = replace_once(source, "gp_feedback_.initialize(dofs_);", "gp_feedback_.initialize(dofs_, timed_);")
    source = replace_once(source, " ~Replay(){", " void prepare(int n){initialize(n, true);}\n ~Replay(){")
    source = replace_once(source, "if(!checked_)initialize(n);", "if(!checked_)initialize(n, false);")
    source = replace_once(source, "if(count_%4096==0)summary();", "if(!timed_&&count_%4096==0)summary();")
    return source + """
extern "C" void w01_inference_prepare_force_(int* n) {
 replay.prepare(*n);
}
"""


def patch_affine(source):
    source = replace_once(source, "remaining_ <= 130001", f"remaining_ <= {MAX_AFFINE_ROWS}")
    source = replace_once(source, "    std::ifstream model_;",
                          "    std::ifstream model_;\n    std::vector<double> staged_rows_;\n    std::size_t staged_offset_ = 0;")
    source = replace_once(source, "void initialize(const std::vector<Dof>& dofs)",
                          "void initialize(const std::vector<Dof>& dofs, bool preload)")
    anchor = "        model_.seekg(header_bytes, std::ios::beg);\n"
    source = replace_once(source, anchor, anchor + """        if (preload) {
            staged_rows_.resize(static_cast<std::size_t>(remaining_) * (1 + row_.size()));
            require(bool(model_.read(reinterpret_cast<char*>(staged_rows_.data()), remaining_ * row_bytes)),
                    "Truncated W01 GP model during preload");
            model_.close();
        }
""")
    before = """            const double model_time = read<double>(model_);
            require(std::abs(model_time - time) <= clock_tolerance,
                    "W01 GP model phase differs from the current engine phase");
            require(bool(model_.read(reinterpret_cast<char*>(row_.data()), row_.size() * sizeof(double))),
                    "Truncated W01 GP model row");"""
    after = """            double model_time;
            if (staged_rows_.empty()) {
                model_time = read<double>(model_);
                require(bool(model_.read(reinterpret_cast<char*>(row_.data()), row_.size() * sizeof(double))),
                        "Truncated W01 GP model row");
            } else {
                model_time = staged_rows_[staged_offset_++];
                std::copy_n(staged_rows_.data() + staged_offset_, row_.size(), row_.data());
                staged_offset_ += row_.size();
            }
            require(std::abs(model_time - time) <= clock_tolerance,
                    "W01 GP model phase differs from the current engine phase");"""
    return replace_once(source, before, after)


def patch_nominal(source):
    return replace_once(source, "bins <= 65001", f"bins <= {MAX_NOMINAL_BINS}")


def patch_contact(source):
    first = "        if(!checked) { active=bool(std::ifstream"
    last = "        engine->cached=engine->contact(x);"
    begin, end = source.index(first), source.index(last)
    setup = source[begin:end]
    setup = replace_once(setup, '            history.open("otto_gpts_history.csv");',
                          '            if (w01_inference::quiet) return;\n            history.open("otto_gpts_history.csv");')
    signature = "OCB_EXPORT void dependent_contact_step_("
    index = source.index(signature)
    source = (source[:index] + """static void w01_prepare_contact(int* node_count, double* time, double* x,
                                double* mass, int* ids, int* processes, int* threads) {
    using namespace ocb;
""" + setup + "}\n\n" + source[index:begin]
              + "        w01_prepare_contact(node_count,time,x,mass,ids,processes,threads);\n"
              + "        if (!active) return;\n" + source[end:])
    anchor = '    if(!engine || last_cycle!=*cycle) fail("GPTS audit cycle mismatch");\n'
    source = replace_once(source, anchor, anchor + """    if (w01_inference::quiet) {
        w01_inference::peak_depth = std::max(w01_inference::peak_depth, engine->cached.maximum_penetration);
        w01_inference::active_cycles += engine->cached.active > 0;
        return;
    }
""")
    source = replace_once(source, "    history<<*cycle<<",
                          """    if(w01_history::stride){
        w01_history::contact.observe(*cycle,*time,engine->cached.active,
            engine->cached.maximum_penetration,slave_resultant.x,slave_resultant.y);
        if(!w01_history::due(*cycle)) return;
    }
    history<<*cycle<<""")
    return replace_once(source, "if(*cycle%50==0)", "if(!w01_history::stride && *cycle%50==0)")


def patch_bridge(source):
    source = '#include "w01_inference_timing.hpp"\n#include "w01_history.hpp"\n' + source
    source = replace_once(source, " ids.assign(ex,ex+n);",
                          " w01_history::contact.configure();\n ids.assign(ex,ex+n);")
    source = replace_once(source, ' if(!pure){states.open("selected_states.bin"',
                          ' if(!pure&&!w01_inference::quiet){states.open("selected_states.bin"')
    anchor = ' if(pure){__real_correct_(n,cy,t,dt2,dt1,x,d,v,m,a);return;}\n'
    source = replace_once(source, anchor, anchor + """ if(w01_inference::quiet){
  std::array<double,1017> before;
  std::copy_n(a,3*(*n),before.begin());
  __real_correct_(n,cy,t,dt2,dt1,x,d,v,m,a);
  for(int i:fixed){
   maxfixed=std::max(maxfixed,std::hypot(x[3*i]-initial[3*i],x[3*i+1]-initial[3*i+1]));
   if(std::abs(a[3*i]-before[3*i])+std::abs(a[3*i+1]-before[3*i+1])>1e-10)
    ocb::fail("Correction applied to constrained node");
  }
  for(size_t j=0;j<quads.size();j++)minratio=std::min(minratio,area(quads[j],x)/area0[j]);
  if(minratio<=0 || maxfixed>1e-10)ocb::fail("Invalid element or fixed boundary motion");
  return;
 }
""")
    source = replace_once(source, " summary<<*cy<<", """ if(w01_history::stride){
  auto& history=w01_history::contact;
  history.min_area_ratio=minratio;history.max_fixed_displacement=maxfixed;
  history.cumulative_correction_work=work;
 }
 if(w01_history::due(*cy)) summary<<*cy<<""")
    source = replace_once(source, "if(*t+1e-14>=next)",
                          "if(w01_history::stride ? w01_history::due(*cy) : *t+1e-14>=next)")
    source = replace_once(source, "if(*cy%100==0)", "if(!w01_history::stride && *cy%100==0)")
    return source + """
extern "C" void w01_inference_prepare_force_(int*);
extern "C" int w01_inference_print_allowed_(){
 return w01_inference::quiet ? 0 : 1;
}
extern "C" void w01_inference_begin_(int* n,int* cycle,double* time,double* x,double* mass,
                                    int* ids,int* domains,int* threads,int* sensors,int* timed){
 *timed=0;
 try {
  if(!w01_inference::configure(*n,*cycle,*time,*domains,*threads,*sensors)) return;
  panel::init(*n,ids,x,mass);
  w01_prepare_contact(n,time,x,mass,ids,domains,threads);
  if(!ocb::active || !ocb::engine) throw std::runtime_error("W01 contact initialization is required");
  w01_inference_prepare_force_(n);
  *timed=w01_inference::planned;
  w01_inference::started=w01_inference::Clock::now();
 } catch(const std::exception& error){ocb::fail(error.what());}
}
extern "C" void w01_inference_end_(int* n,int* cycle,double* time,double* x,double* v){
 try {
  w01_inference::min_area_ratio=panel::minratio;
  w01_inference::max_fixed_displacement=panel::maxfixed;
  w01_inference::finish(*n,*cycle,*time,x,v);
 } catch(const std::exception& error){ocb::fail(error.what());}
}
extern "C" void __real_dump_dtnoda_pick_(int*,double*,int*,int*,int*,int*,int*,double*,double*,
    double*,double*,double*,double*,double*,int*,int*,int*);
extern "C" void __wrap_dump_dtnoda_pick_(int* cycle,double* time,int* branch,int* first,int* last,
    int* node,int* id,double* pick,double* dt,double* mass,double* stiff,double* nodal,
    double* minimum,double* factor,int* i_minimum,int* element,int* element_type){
 if(!w01_inference::quiet)
  __real_dump_dtnoda_pick_(cycle,time,branch,first,last,node,id,pick,dt,mass,stiff,nodal,
                         minimum,factor,i_minimum,element,element_type);
}
"""


def build(output):
    if sys.platform != "linux":
        raise ValueError("Use Ubuntu WSL for the isolated W01 timing build")
    output = output.resolve()
    if output.parent != (HERE / "runs").resolve():
        raise ValueError("Use a new standalone directory under w01_feedback_v01/runs")
    sys.path.insert(0, str(SOURCE_REPO / REL / "probe"))
    from build_w01_probe import ORIGINAL, SOURCE, base_equivalence, compiler_flags

    wide_engine = WIDE_BUILD / BASE.name
    parent = verify_engine(wide_engine, C64R1, skip_applied_trace=True)
    stock = json.loads((WIDE_BUILD / "build_receipt.json").read_bytes())
    link = stock["link"]
    members = response_inputs(link)
    contact_obj = Path(stock["contact_object"]["path"])
    contact = contact_obj.parent
    native = BASE.parent / "native_force_feedback.cpp"
    affine = BASE.parent / "gp_feedback_c64r1_generated.hpp"
    nominal = BASE.parent / "autonomous_gp_c64r1_generated.hpp"
    bare_bridge = contact / "bridge.cpp"
    bare_contact = contact / "frozen/nurbs_gpts_bridge.cpp"
    header = contact / "frozen/closest_quadratic.h"
    contact_receipt = json.loads((contact / "contact_build_receipt.json").read_bytes())
    dependencies = {name: BASE.parent / name if (BASE.parent / name).is_file() else HERE / name
                    for name in stock["additional_source_sha256"]}
    expected = {Path(path): digest for path, digest in contact_receipt["generated_source_sha256"].items()}
    expected.update({
        native: stock["generated_source_sha256"],
        contact_obj: stock["contact_object"]["sha256"],
        SOURCE: "3bbe070197e61c32e9f15909a5d379def5ae9f8673667d77249f83e407b273ed",
        ORIGINAL: "9d05416bc466f847ff26691a830cf8ef4f8ccf6526934dfb9300ea02a769e6e2",
        **{dependencies[name]: digest for name, digest in stock["additional_source_sha256"].items()},
    })
    if (stock["contact_depth_cutoff_enabled"] is not False or
            any(sha256(path) != digest for path, digest in expected.items())):
        raise ValueError("Frozen native, affine or contact sources differ from their receipts")
    original_force = BASE.parent / "native_force_feedback.o"
    ecrit, original_ecrit, ecrit_flags = ecrit_source_and_command()
    expected.update({ecrit: sha256(ecrit), original_ecrit: sha256(original_ecrit)})
    changed_objects = (str(ORIGINAL), str(original_force), str(original_ecrit))
    entries = [item for rows in members.values() for item in rows]
    if any(entries.count(item) != 1 for item in changed_objects):
        raise ValueError("Expected each frozen W01 compile object once in the response files")
    output.mkdir(parents=True, exist_ok=False)
    frozen = output / "frozen"
    frozen.mkdir()
    shutil.copyfile(header, frozen / header.name)
    shutil.copyfile(HERE / "w01_history.hpp", output / "w01_history.hpp")
    timer_header = "w01_inference_timing.hpp"
    (output / timer_header).write_text(
        replace_once((HERE / timer_header).read_text(encoding="utf-8"), "planned > 180000",
                     f"planned > {MAX_NATIVE_STEPS}"), encoding="utf-8")
    for name, path in dependencies.items():
        shutil.copyfile(path, output / name)
    for path, original, transform in (
        (output / SOURCE.name, SOURCE, patch_resol),
        (output / ecrit.name, ecrit, patch_ecrit),
        (output / native.name, native, patch_force),
        (output / affine.name, affine, patch_affine),
        (output / nominal.name, nominal, patch_nominal),
        (output / bare_bridge.name, bare_bridge, patch_bridge),
        (frozen / bare_contact.name, bare_contact, patch_contact),
    ):
        path.write_text(transform(original.read_text(encoding="utf-8")), encoding="utf-8")

    paths = tuple(dict.fromkeys([*entries, *(part for part in link if part.endswith((".a", ".o")))]))
    flags = compiler_flags()
    with TemporaryDirectory(prefix="w01-inference-link-", dir="/tmp") as temporary:
        scratch = Path(temporary).resolve()
        compiled_base = scratch / "base_resol.o"
        checked([*flags, "-c", str(SOURCE), "-o", str(compiled_base)], output / "compile_base_resol.log")
        if not base_equivalence(ORIGINAL, compiled_base):
            raise ValueError("Original RESOL source does not reproduce the frozen solver object")
        compiled_ecrit = scratch / "base_ecrit.o"
        checked([*ecrit_flags, "-c", str(ecrit), "-o", str(compiled_ecrit)], output / "compile_base_ecrit.log")
        if sha256(compiled_ecrit) != expected[original_ecrit]:
            raise ValueError("Original ECRIT source does not reproduce the frozen solver object")
        staged_link, staged = stage_link(link, members, paths, scratch)
        baseline = scratch / "baseline" / BASE.name
        baseline.parent.mkdir()
        checked(substitute(staged_link, wide_engine, baseline), output / "link_baseline.log")
        if sha256(baseline) != parent["sha256"]:
            raise ValueError("Re-linked baseline differs from the frozen wide-pilot Engine")
        resol_obj, ecrit_obj, force_obj, bridge_obj = (scratch / name for name in
                                                     ("resol.o", "ecrit.o", "force.o", "bridge.o"))
        commands = (
            ([*flags, "-c", str(output / SOURCE.name), "-o", str(resol_obj)], "compile_resol.log"),
            ([*ecrit_flags, "-c", str(output / ecrit.name), "-o", str(ecrit_obj)], "compile_ecrit.log"),
            ([*CPP_FLAGS, str(output / native.name), "-o", str(force_obj)], "compile_force.log"),
            ([*CPP_FLAGS, str(output / bare_bridge.name), "-o", str(bridge_obj)], "compile_bridge.log"),
        )
        for command, logfile in commands:
            checked(command, output / logfile)
        objects = {path.name: sha256(path) for path in (resol_obj, ecrit_obj, force_obj, bridge_obj)}
        candidate = scratch / BASE.name
        candidate_link = substitute(substitute(staged_link, wide_engine, candidate), staged[str(contact_obj)][0], bridge_obj)
        candidate_link += ["-Wl,--wrap=dump_dtnoda_pick_"]
        replacements = {str(staged[str(frozen_obj)][0]): str(candidate_obj) for frozen_obj, candidate_obj in
                        ((ORIGINAL, resol_obj), (original_ecrit, ecrit_obj), (original_force, force_obj))}
        responses = []
        for arg in candidate_link:
            if arg.startswith("@"):
                response = Path(arg[1:])
                rows = response.read_text(encoding="utf-8").splitlines()
                rows = [replacements.get(row, row) for row in rows]
                response.write_text("\n".join(rows) + "\n", encoding="utf-8")
                responses.append(response)
        if len(responses) != 3:
            raise ValueError("Unexpected linker response count")
        checked(candidate_link, output / "link.log")
        engine = output / BASE.name
        shutil.copy2(candidate, engine)
        if sha256(engine) != sha256(candidate):
            raise ValueError("Published W01 candidate differs from its isolated binary")

    receipt = dict(
        schema="w01-c64r1-pure-native-inference-build-v1", mesh=C64R1.name, dimensions=C64R1.dimensions,
        engine=str(engine), engine_sha256=sha256(engine), parent_engine=parent,
        frozen_autonomous_engine_reproduced=True, baseline_resol_equal_except_archive_path_strings=True,
        baseline_ecrit_identical=True, engine_progress_output_disabled_during_timing=True,
        contact_depth_cutoff_enabled=False, optional_applied_trace=True, optional_history_stride=True,
        maximum_horizon_s=MAX_END_S, maximum_native_steps=MAX_NATIVE_STEPS,
        maximum_nominal_bins=MAX_NOMINAL_BINS, maximum_affine_rows=MAX_AFFINE_ROWS,
        input_sha256={str(path): digest for path, digest in expected.items()},
        generated_source_sha256={str(path.relative_to(output)): sha256(path) for path in output.rglob("*")
                                 if path.suffix in {".F", ".cpp", ".hpp", ".h"}},
        compiler_flags=flags, compile_commands=[command for command, _ in commands], compiled_object_sha256=objects,
        config="w01_inference_timing.cfg", timing_receipt="w01_inference_timing.json",
        terminal_state="w01_inference_terminal.f64",
    )
    write_status(output / "build_receipt.json", receipt)
    return verify_engine(engine, C64R1, history_stride=2, skip_applied_trace=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(json.dumps(build(args.output), indent=2), flush=True)
