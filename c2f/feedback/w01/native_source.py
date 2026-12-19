"""Generate a feedback-capable clone of the original W01 native force hook."""
from argparse import ArgumentParser
from pathlib import Path


def replace_once(source: str, original: str, replacement: str) -> str:
    if source.count(original) != 1:
        raise ValueError(f"Expected one original native source anchor: {original!r}")
    return source.replace(original, replacement)


def generate(base_source: Path, output: Path) -> None:
    source = base_source.read_text(encoding="utf-8")
    dof_definition = "struct Dof{int ext,n,axis,role;double mass;};"
    source = replace_once(source, dof_definition, f'{dof_definition}\n#include "feedback.hpp"')
    source = replace_once(source, " std::ifstream input_;std::ofstream actual_;",
                          " std::ifstream input_;std::ofstream actual_;\n Feedback feedback_;")
    source = replace_once(source, '  if(!active_)return;\n  require(!exists("w01_probe_mode.on")',
                          '  if(!active_){\n   require(!exists("w01_feedback.cfg"),'
                          '"W01 feedback requires native force mode");\n   return;\n  }\n'
                          '  require(!exists("w01_probe_mode.on")')
    call = '  require(free==256&&hub==1,"C64R2 correction mask mismatch");'
    source = replace_once(source, call,
                          f"{call}\n  feedback_.initialize(dofs_,ext);\n  ")
    source = replace_once(source, "double dt2,const double* mass,double* a){",
                          "double dt2,const double* x,const double* v,const double* mass,double* a){")
    source = replace_once(source, ',"Truncated native force frame");std::copy(a,a+3*n,before_.begin());',
                          ',"Truncated native force frame");\n'
                          '  feedback_.adjust(cycle,t,dt1,dt2,x,v,dofs_,force_);\n'
                          '  std::copy(a,a+3*n,before_.begin());')
    source = replace_once(source, "double*dt1,double*,double*,double*,double*mass,double*a){",
                          "double*dt1,double*x,double*,double*v,double*mass,double*a){")
    source = replace_once(source, "replay.apply(*n,*cycle,*t,*dt1,*dt2,mass,a);",
                          "replay.apply(*n,*cycle,*t,*dt1,*dt2,x,v,mass,a);")
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(source)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    generate(args.baseline, args.output)


if __name__ == "__main__":
    main()
