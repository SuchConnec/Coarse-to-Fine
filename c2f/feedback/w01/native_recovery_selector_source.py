"""Generate the recovery engine with an optional native velocity selector pulse."""
from pathlib import Path

from native_recovery_gp_source import generate_recovery_gp_source
from native_source import replace_once


def generate_recovery_selector_source(base_source, output):
    *headers, recovery = generate_recovery_gp_source(base_source, output)
    selector = Path(__file__).with_name("recovery_selector.hpp")
    variant = output.with_name("recovery_selector_generated.hpp")
    header = recovery.read_text(encoding="utf-8")
    header = replace_once(
        header, "    std::ofstream applied_;",
        "    std::ofstream applied_;\n    RecoverySelector selector_;",
    )
    header = replace_once(
        header, "    bool enabled() const { return stop_ > start_; }",
        "    bool enabled() const { return stop_ > start_; }\n"
        "    bool selector_enabled() const { return selector_.enabled(); }",
    )
    anchor = '        require(count == force_indices_.size(), "Incomplete W01 recovery coordinate mask");'
    header = replace_once(
        header, anchor,
        anchor + "\n        selector_.initialize(start_, stop_, beta_q_ == 0.0 && beta_v_ == 0.0,"
        "\n                             dofs, force_indices_);",
    )
    anchor = "            write<std::int32_t>(applied_, cycle);"
    header = replace_once(header, anchor, "            selector_.add(cycle, time, v, held_);\n" + anchor)
    variant.write_text(header, encoding="utf-8", newline="\n")

    source = output.read_text(encoding="utf-8")
    source = replace_once(
        source, f'#include "{recovery.name}"',
        f'#include "{selector.name}"\n#include "{variant.name}"',
    )
    anchor = '  const bool use_recovery_gp=exists("w01_recovery_gp.bin");'
    source = replace_once(
        source, anchor,
        anchor + '\n  require(!exists("w01_recovery_selector.cfg") || use_recovery_gp,'
        '"W01 recovery selector needs phase-only recovery inputs");',
    )
    anchor = r'   <<",\n  \"mapping_and_mass_checked\": true,'
    source = replace_once(
        source, anchor,
        r'   <<",\n  \"coarse_state_recovery_selector\": "<<(recovery_gp_.selector_enabled()?"true":"false")'
        "\n" + anchor,
    )
    output.write_text(source, encoding="utf-8", newline="\n")
    return *headers, selector, variant
