"""Generate a W01 replay engine with an explicit learned nominal force mode."""
from pathlib import Path

from native_gp_feedback_source import generate_gp_feedback_source
from native_source import replace_once


def generate_autonomous_gp_source(base_source, output):
    headers = generate_gp_feedback_source(base_source, output)
    source = output.read_text(encoding="utf-8")
    source = replace_once(source, '#include "gp_feedback.hpp"',
                          '#include "gp_feedback.hpp"\n#include "autonomous_gp.hpp"')
    source = replace_once(source, '#include <string>', '#include <string>\n#include <utility>')
    source = replace_once(source, " bool use_gp_ = false;",
                          " bool use_gp_ = false, use_autonomous_ = false;\n NominalGp nominal_gp_;")
    source = replace_once(
        source, '  checked_=true;active_=exists("w01_native_force_mode.on");',
        '  checked_=true;active_=exists("w01_native_force_mode.on");\n'
        '  use_autonomous_=exists("w01_autonomous_gp.on");\n'
        '  require(!use_autonomous_ || active_,"W01 autonomous GP requires native force mode");\n'
        '  require(use_autonomous_ || !exists("w01_nominal_gp.bin"),"W01 nominal GP file requires autonomous mode");',
    )
    source = replace_once(
        source,
        '  input_.open("correction_native.bin",std::ios::binary);\n'
        "  const std::array<char,8> expected{{'W','0','1','N','C','F','2',0}};std::array<char,8> magic{};",
        '  if(use_autonomous_){\n'
        '   require(!exists("correction_native.bin")&&!exists("w01_target_native.bin"),\n'
        '           "W01 autonomous GP lane cannot include a true force table or fine target");\n'
        '  }\n'
        '  input_.open(use_autonomous_ ? "w01_nominal_gp.bin" : "correction_native.bin",std::ios::binary);\n'
        "  const std::array<char,8> expected = use_autonomous_\n"
        "      ? std::array<char,8>{{'W','0','1','N','G','P','1',0}}\n"
        "      : std::array<char,8>{{'W','0','1','N','C','F','2',0}};\n"
        "  std::array<char,8> magic{};",
    )
    source = replace_once(
        source, '  use_gp_ = exists("w01_gp_model.bin");\n  if(use_gp_){',
        '  use_gp_ = exists("w01_gp_model.bin");\n'
        '  if(use_autonomous_){\n'
        '   frames_=nominal_gp_.initialize(input_,frames_,dofs_,use_gp_);\n'
        '   input_.close();\n'
        '  }\n'
        '  if(use_gp_){',
    )
    source = replace_once(
        source, '  }else{\n   feedback_.initialize(dofs_,ext);\n  }\n  cadence_.initialize(dofs_.size(),frames_);',
        '  }else if(!use_autonomous_){\n   feedback_.initialize(dofs_,ext);\n  }\n'
        '  if(!use_autonomous_) cadence_.initialize(dofs_.size(),frames_);',
    )
    start = "  const auto cy=read<std::int32_t>(input_);"
    stop = "  std::copy(a,a+3*n,before_.begin());"
    old = source[source.index(start):source.index(stop)]
    table_branch = "".join(" " + line for line in old.splitlines(keepends=True))
    source = replace_once(
        source, old,
        '  if(use_autonomous_){\n'
        '   max_clock_=std::max(max_clock_,nominal_gp_.apply(cycle,t,dt1,dt2,dofs_,force_));\n'
        '   if(use_gp_) gp_feedback_.adjust(cycle,t,dt1,dt2,x,v,dofs_,force_,{cycle%2==0,1.0});\n'
        '  }else{\n' + table_branch + '  }\n',
    )
    source = replace_once(
        source, '   <<",\\n  \\"mapping_and_mass_checked\\": true,',
        '   <<",\\n  \\"nominal_source\\": \\""<<(use_autonomous_?"gp_prediction":"force_table")<<"\\","\n'
        '   <<"\\n  \\"state_feedback_model\\": "<<(use_gp_?"true":"false")\n'
        '   <<",\\n  \\"mapping_and_mass_checked\\": true,',
    )
    output.write_text(source, encoding="utf-8", newline="\n")
    return *headers, Path(__file__).with_name("autonomous_gp.hpp")


def generate_autonomous_gp_timestep_source(base_source, output):
    """Build the step-size comparison without changing archived engine inputs."""
    cadence, reference, feedback, nominal = generate_autonomous_gp_source(base_source, output)

    nominal_clock = nominal.read_text(encoding="utf-8")
    nominal_clock = replace_once(
        nominal_clock,
        "    static constexpr int steps_per_bin = 4;\n    static constexpr double step_s = 5e-7;",
        "    static constexpr double feedback_update_s = 1e-6;\n"
        "    int feedback_hold_steps_ = 2;\n"
        "    int steps_per_bin = 4;\n"
        "    double step_s = 5e-7;",
    )
    nominal_clock = replace_once(nominal_clock, "interval_s_ == steps_per_bin * step_s",
                                 "interval_s_ == 2 * feedback_update_s")
    nominal_clock = replace_once(
        nominal_clock,
        '                    && mode == "hold" && hold_steps == 2 && cells_ > 0\n'
        '                    && cells_ <= steps_per_bin * bins,\n'
        '                "W01 autonomous GP requires hold 2 and a model covering the horizon");',
        '                    && mode == "hold" && (hold_steps == 1 || hold_steps == 2) && cells_ > 0,\n'
        '                "W01 autonomous GP requires one or two steps per 1 us feedback update");\n'
        '        feedback_hold_steps_ = hold_steps;\n'
        '        steps_per_bin = 2 * hold_steps;\n'
        '        step_s = feedback_update_s / hold_steps;\n'
        '        require(cells_ <= steps_per_bin * bins, "W01 autonomous GP model misses requested horizon");',
    )
    nominal_clock = replace_once(
        nominal_clock, "    double apply(int cycle,",
        "    int feedback_hold_steps() const { return feedback_hold_steps_; }\n\n"
        "    double apply(int cycle,",
    )
    nominal_variant = output.with_name("autonomous_gp_timestep_generated.hpp")
    nominal_variant.write_text(nominal_clock, encoding="utf-8", newline="\n")

    feedback_clock = feedback.read_text(encoding="utf-8")
    feedback_clock = replace_once(feedback_clock, "    int stop_ = 0;",
                                  "    int stop_ = 0;\n    int hold_steps_ = 2;")
    feedback_clock = replace_once(
        feedback_clock, "    void initialize(const std::vector<Dof>& dofs) {",
        "    void initialize(const std::vector<Dof>& dofs, int hold_steps = 2) {\n"
        '        require(hold_steps == 1 || hold_steps == 2, "Invalid W01 GP feedback hold interval");\n'
        "        hold_steps_ = hold_steps;",
    )
    feedback_clock = replace_once(feedback_clock, "(stop_ + 1LL) / 2 <= remaining_",
                                  "(stop_ + hold_steps_ - 1LL) / hold_steps_ <= remaining_")
    feedback_clock = replace_once(
        feedback_clock,
        '                    && action.update_feedback == (cycle % 2 == 0)\n'
        '                    && std::abs(2.0 * dt2 - update_s_) <= clock_tolerance,\n'
        '                "W01 GP requires 0.5 us integration and feedback held for two steps");',
        '                    && action.update_feedback == (cycle % hold_steps_ == 0)\n'
        '                    && std::abs(hold_steps_ * dt2 - update_s_) <= clock_tolerance,\n'
        '                "W01 GP requires a 1 us feedback update interval");',
    )
    feedback_variant = output.with_name("gp_feedback_timestep_generated.hpp")
    feedback_variant.write_text(feedback_clock, encoding="utf-8", newline="\n")

    source = output.read_text(encoding="utf-8")
    for original, variant in ((nominal, nominal_variant), (feedback, feedback_variant)):
        source = replace_once(source, f'#include "{original.name}"', f'#include "{variant.name}"')
    source = replace_once(source, "gp_feedback_.initialize(dofs_);",
                          "gp_feedback_.initialize(dofs_, use_autonomous_ ? nominal_gp_.feedback_hold_steps() : 2);")
    source = replace_once(source, "{cycle%2==0,1.0}", "{cycle % nominal_gp_.feedback_hold_steps() == 0, 1.0}")
    output.write_text(source, encoding="utf-8", newline="\n")
    return cadence, reference, feedback_variant, nominal_variant
