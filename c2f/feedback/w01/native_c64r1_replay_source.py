"""Generate an isolated C64R1 variant of the proven W01 native force hook."""

from textwrap import indent

from native_autonomous_gp_source import generate_autonomous_gp_source
from native_source import replace_once


TOTAL_NODES = 339
FREE_WHEEL_AXES = 128
FORCE_DOFS = 129
FREE_FIRST = 65
FREE_LAST = 128
HUB_ID = 129


def optional_applied_trace(source):
    """Gate the three writes to the force trace independently of the force audit."""
    source = replace_once(source, " std::ifstream input_;std::ofstream actual_;",
                          " bool record_applied_trace_ = true;\n std::ifstream input_;std::ofstream actual_;")
    source = replace_once(source, '  require(!exists("w01_native_applied.bin"),',
                          '  record_applied_trace_ = !exists("w01_skip_applied_trace.on");\n'
                          '  require(!exists("w01_native_applied.bin"),')
    # Each block owns only file operations. The force addition, checks, counters,
    # and periodic JSON audit are shared by both modes.
    for start, end in (
        ("  auto tail=actual_.tellp();", "actual_.flush();"),
        ('  actual_.open("w01_native_applied.bin",', 'require(bool(actual_),"Cannot create actual-force trace");'),
        ("  write<std::int32_t>(actual_,cycle);", 'require(bool(actual_),"Cannot append actual-force trace");'),
    ):
        first = source.index(start)
        last = source.index(end, first) + len(end)
        block = source[first:last]
        source = replace_once(source, block, "  if(record_applied_trace_){\n" + indent(block, " ") + "\n  }")
    return replace_once(source, 'require(bool(out)&&bool(actual_),"Cannot write native force receipt");',
                        'require(bool(out)&&(!record_applied_trace_||bool(actual_)),"Cannot write native force receipt");')


def generate_c64r1_replay_source(base_source, output):
    cadence, inactive_reference, original_affine, original_nominal = generate_autonomous_gp_source(base_source, output)
    nominal = output.with_name("autonomous_gp_c64r1_generated.hpp")
    nominal_source = replace_once(original_nominal.read_text(encoding="utf-8"),
                                  "static constexpr int components = 257;",
                                  f"static constexpr int components = {FORCE_DOFS};")
    nominal.write_text(nominal_source, encoding="utf-8", newline="\n")
    affine = output.with_name("gp_feedback_c64r1_generated.hpp")
    affine_source = replace_once(original_affine.read_text(encoding="utf-8"),
                                 "static constexpr std::size_t coordinates = 256;",
                                 f"static constexpr std::size_t coordinates = {FREE_WHEEL_AXES};")
    affine_source = replace_once(affine_source, "total_nodes == 403", f"total_nodes == {TOTAL_NODES}")
    affine.write_text(affine_source, encoding="utf-8", newline="\n")

    source = output.read_text(encoding="utf-8")
    for old, new in ((original_nominal, nominal), (original_affine, affine)):
        source = replace_once(source, f'#include "{old.name}"', f'#include "{new.name}"')
    source = replace_once(source, 'total_==n&&n==403&&k==257&&frames_>0,"Native-cell force header is not C64R2"',
                          f'total_==n&&n=={TOTAL_NODES}&&k=={FORCE_DOFS}&&frames_>0,"Native force header is not C64R1"')
    source = replace_once(source, 'free==256&&hub==1,"C64R2 correction mask mismatch"',
                          f'free=={FREE_WHEEL_AXES}&&hub==1,"C64R1 correction mask mismatch"')
    source = replace_once(source, 'd.role==1||(d.role==3&&d.axis==1),"Correction is not an allowed free coordinate"',
                          f'(d.role==1&&d.ext>={FREE_FIRST}&&d.ext<={FREE_LAST})||'
                          f'(d.role==3&&d.ext=={HUB_ID}&&d.axis==1),"Correction does not match a C64R1 outer axis or hub Y"')
    source = replace_once(source, '  use_gp_ = exists("w01_gp_model.bin");',
                          '  use_gp_ = exists("w01_gp_model.bin");\n'
                          '  require(!exists("w01_target_native.bin"),"C64R1 replay cannot stage a fine target");\n'
                          '  require(!use_gp_||use_autonomous_,"C64R1 affine model requires the nominal GP carrier");')
    source = replace_once(source, '  }else if(!use_autonomous_){\n   feedback_.initialize(dofs_,ext);\n  }', '  }')
    output.write_text(optional_applied_trace(source), encoding="utf-8", newline="\n")
    return cadence, inactive_reference, nominal, affine
