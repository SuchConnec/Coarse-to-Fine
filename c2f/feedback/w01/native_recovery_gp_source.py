"""Generate an isolated native W01 coarse-state recovery GP hook."""
from pathlib import Path

from native_recovery_source import generate_recovery_source
from native_source import replace_once


def generate_recovery_gp_source(base_source, output):
    headers = generate_recovery_source(base_source, output)
    source = output.read_text(encoding="utf-8")
    header = Path(__file__).with_name("recovery_gp.hpp")
    source = replace_once(source, '#include "recovery_feedback.hpp"',
                          '#include "recovery_feedback.hpp"\n#include "recovery_gp.hpp"')
    source = replace_once(source, " RecoveryFeedback recovery_feedback_;",
                          " RecoveryFeedback recovery_feedback_;\n CoarseStateRecoveryGp recovery_gp_;")
    source = replace_once(
        source,
        '  require(!exists("w01_recovery.cfg") || use_autonomous_,',
        '  const bool use_recovery_gp=exists("w01_recovery_gp.bin");\n'
        '  require(!use_recovery_gp || (use_autonomous_ && !exists("w01_gp_model.bin")\n'
        '          && !exists("w01_recovery.cfg") && !exists("w01_recovery_target.bin")),\n'
        '          "W01 coarse-state recovery GP requires autonomous mode without reference inputs");\n'
        '  require(!exists("w01_recovery.cfg") || use_autonomous_,',
    )
    source = replace_once(
        source, '   recovery_feedback_.initialize(dofs_,frames_,use_gp_);',
        '   recovery_feedback_.initialize(dofs_,frames_,use_gp_);\n'
        '   if(use_recovery_gp) recovery_gp_.initialize(dofs_,frames_);',
    )
    source = replace_once(
        source, '   recovery_feedback_.adjust(cycle,t,x,v,dofs_,force_);',
        '   recovery_feedback_.adjust(cycle,t,x,v,dofs_,force_);\n'
        '   recovery_gp_.adjust(cycle,t,x,v,dofs_,force_);',
    )
    source = replace_once(
        source, '   <<",\\n  \\"mapping_and_mass_checked\\": true,',
        '   <<",\\n  \\"coarse_state_recovery_gp\\": "<<(recovery_gp_.enabled()?"true":"false")\n'
        '   <<",\\n  \\"mapping_and_mass_checked\\": true,',
    )
    output.write_text(source, encoding="utf-8", newline="\n")
    return *headers, header
