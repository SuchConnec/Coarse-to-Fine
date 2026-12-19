"""Build the W01 cadence hook with a coarse-state-only GP feedback lane."""
from pathlib import Path

from native_cadence_source import generate_cadence_source
from native_source import replace_once


def generate_gp_feedback_source(base_source, output):
    headers = generate_cadence_source(base_source, output)
    source = output.read_text(encoding="utf-8")
    include = '#include "feedback_cadence_generated.hpp"'
    source = replace_once(source, include, f'{include}\n#include "gp_feedback.hpp"')
    source = replace_once(source, " Feedback feedback_;", " Feedback feedback_;\n GpFeedback gp_feedback_;\n bool use_gp_ = false;")
    source = replace_once(
        source, "  feedback_.initialize(dofs_,ext);",
        '  use_gp_ = exists("w01_gp_model.bin");\n'
        '  if(use_gp_){\n'
        '   require(!exists("w01_target_native.bin"),"W01 GP lane must not include a fine target");\n'
        '   gp_feedback_.initialize(dofs_);\n'
        '  }else{\n'
        '   feedback_.initialize(dofs_,ext);\n'
        '  }',
    )
    call = "feedback_.adjust(cycle,t,dt1,dt2,x,v,dofs_,force_,action);"
    source = replace_once(
        source, f"  {call}",
        "  if(use_gp_) gp_feedback_.adjust(cycle,t,dt1,dt2,x,v,dofs_,force_,action);\n"
        f"  else {call}",
    )
    output.write_text(source, encoding="utf-8", newline="\n")
    return *headers, Path(__file__).with_name("gp_feedback.hpp")
