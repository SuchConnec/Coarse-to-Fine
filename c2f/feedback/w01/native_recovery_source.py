"""Generate an isolated autonomous W01 hook with a finite reference recovery window."""
from pathlib import Path

from native_autonomous_gp_source import generate_autonomous_gp_source
from native_source import replace_once


def generate_recovery_source(base_source, output):
    headers = generate_autonomous_gp_source(base_source, output)
    source = output.read_text(encoding="utf-8")
    header = Path(__file__).with_name("recovery_feedback.hpp")
    source = replace_once(source, '#include "autonomous_gp.hpp"',
                          '#include "autonomous_gp.hpp"\n#include "recovery_feedback.hpp"')
    source = replace_once(source, " NominalGp nominal_gp_;",
                          " NominalGp nominal_gp_;\n RecoveryFeedback recovery_feedback_;")
    source = replace_once(
        source, '  if(!active_){\n',
        '  require(!exists("w01_recovery.cfg") || use_autonomous_,'
        '"W01 recovery requires autonomous nominal GP");\n'
        '  require(exists("w01_recovery.cfg")==exists("w01_recovery_target.bin"),'
        '"W01 recovery requires both its configuration and target");\n'
        '  if(!active_){\n',
    )
    source = replace_once(
        source, '   frames_=nominal_gp_.initialize(input_,frames_,dofs_,use_gp_);',
        '   frames_=nominal_gp_.initialize(input_,frames_,dofs_,use_gp_);\n'
        '   recovery_feedback_.initialize(dofs_,frames_,use_gp_);',
    )
    source = replace_once(
        source, '   max_clock_=std::max(max_clock_,nominal_gp_.apply(cycle,t,dt1,dt2,dofs_,force_));',
        '   max_clock_=std::max(max_clock_,nominal_gp_.apply(cycle,t,dt1,dt2,dofs_,force_));\n'
        '   recovery_feedback_.adjust(cycle,t,x,v,dofs_,force_);',
    )
    output.write_text(source, encoding="utf-8", newline="\n")
    return *headers, header
