"""Generate the native W01 force engine with an optional causal memory correction."""
from pathlib import Path

from native_autonomous_gp_source import generate_autonomous_gp_source
from native_source import replace_once


def generate_memory_force_source(base_source, output):
    headers = generate_autonomous_gp_source(base_source, output)
    header = Path(__file__).with_name("w01_memory_force.hpp")
    source = output.read_text(encoding="utf-8")
    source = replace_once(source, '#include "autonomous_gp.hpp"',
                          '#include "autonomous_gp.hpp"\n#include "w01_memory_force.hpp"')
    source = replace_once(source, " NominalGp nominal_gp_;",
                          " NominalGp nominal_gp_;\n W01MemoryForce memory_force_;")
    anchor = '  use_autonomous_=exists("w01_autonomous_gp.on");'
    source = replace_once(
        source, anchor,
        anchor + '\n  const bool use_memory_force=exists("w01_memory_force.bin");\n'
        '  require(!use_memory_force || (active_ && use_autonomous_ && !exists("w01_gp_model.bin")),\n'
        '          "W01 memory force requires the autonomous nominal GP without reference feedback");',
    )
    anchor = "   frames_=nominal_gp_.initialize(input_,frames_,dofs_,use_gp_);"
    source = replace_once(source, anchor, anchor + "\n   if(use_memory_force) memory_force_.initialize(dofs_);")
    anchor = "   max_clock_=std::max(max_clock_,nominal_gp_.apply(cycle,t,dt1,dt2,dofs_,force_));"
    source = replace_once(source, anchor, anchor + "\n   memory_force_.adjust(cycle,dt1,dt2,x,v,force_);")
    source = replace_once(
        source, r'   <<",\n  \"mapping_and_mass_checked\": true,',
        '   ;\n  memory_force_.write_audit(out);\n  out\n'
        r'   <<",\n  \"mapping_and_mass_checked\": true,',
    )
    output.write_text(source, encoding="utf-8", newline="\n")
    return *headers, header
