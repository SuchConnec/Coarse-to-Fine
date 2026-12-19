"""Build the cadence variant without changing the audited reference feedback sources."""
from pathlib import Path
from tempfile import TemporaryDirectory

from native_source import generate, replace_once


HERE = Path(__file__).resolve().parent


def generate_cadence_source(base_source, output):
    with TemporaryDirectory() as scratch:
        reference = Path(scratch) / "native_force.cpp"
        generate(base_source, reference)
        source = reference.read_text(encoding="utf-8")
    source = replace_once(source, '#include "feedback.hpp"',
                          '#include "force_cadence.hpp"\n#include "feedback_cadence_generated.hpp"')
    source = replace_once(source, " Feedback feedback_;", " Feedback feedback_;\n ForceCadence cadence_;")
    source = replace_once(source, "  feedback_.initialize(dofs_,ext);",
                          "  feedback_.initialize(dofs_,ext);\n  cadence_.initialize(dofs_.size(),frames_);")
    source = replace_once(source, "  feedback_.adjust(cycle,t,dt1,dt2,x,v,dofs_,force_);",
                          "  const auto action = cadence_.adjust(input_,cycle,t,dt1,dt2,force_);\n"
                          "  feedback_.adjust(cycle,t,dt1,dt2,x,v,dofs_,force_,action);")
    output.write_text(source, encoding="utf-8", newline="\n")

    feedback = (HERE / "feedback.hpp").read_text(encoding="utf-8")
    feedback = replace_once(feedback, "    std::vector<int> target_slots_;",
                            "    std::vector<int> target_slots_;\n    std::vector<double> held_force_;")
    feedback = replace_once(feedback, "        next_ = start_;",
                            "        held_force_.resize(dofs.size());\n        next_ = start_;")
    feedback = replace_once(feedback, "const std::vector<Dof>& dofs, std::vector<double>& force) {",
                            "const std::vector<Dof>& dofs, std::vector<double>& force,\n"
                            "                const CadenceAction& action) {")
    feedback = replace_once(feedback, "            const double feedback = -dof.mass * (kp_ * eq + kd_ * ev);",
                            "            if (action.update_feedback) {\n"
                            "                held_force_[index] = -dof.mass * (kp_ * eq + kd_ * ev);\n"
                            "            }\n"
                            "            const double feedback = action.feedback_multiplier * held_force_[index];")
    header = output.with_name("feedback_cadence_generated.hpp")
    header.write_text(feedback, encoding="utf-8", newline="\n")
    return HERE / "force_cadence.hpp", header
