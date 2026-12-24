"""Build an isolated timing variant from the accepted C144 link archive."""

import argparse
from pathlib import Path
import re
import subprocess
from textwrap import dedent

from fit_c144_campaign_gp import write_json
from run import digest
from run_fixed_speed_binary_native import ARCHIVE, ARCHIVE_SHA, REPO, f_path
from time_c144_explicit_request import NATIVE_DRIVER, wsl_path


HERE = Path(__file__).resolve().parent
ENGINE = "engine_c144_pure"
RAD = REPO / "FEM/Fortran/OpenRadioss"
RESOL = REPO / "FEM/research_archive/contact_enhancement_v01/runs/otto-nurbs-mass-projection-v04/build/resol_otto_projected.F"
ECRIT = RAD / "engine/source/output/ecrit.F"
BINARY = HERE / "ejs01_c144_binary_intercept_force.c"
TIMER = HERE / "ejs01_pure_native_clock.c"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return source.replace(old, new, 1)


def patch_resol(source):
    anchor = "              INTEGER :: SZ_NPCONT2\n"
    source = replace_once(source, anchor, anchor + "              INTEGER :: EJS_TIMED\n")
    anchor = " 100          CONTINUE\n"
    source = replace_once(source, anchor, "              EJS_TIMED=0\n" + anchor + """              IF (NCYCLE == 0) THEN
                CALL EJS01_BEGIN(NUMNOD,NCYCLE,TT,NODES%X,NSPMD,NTHREAD,
     .            MERGE(1,0,SENSORS%ANIM_ID/=0.OR.SENSORS%NANIM/=0
     .                .OR.H3D_DATA%N_SENS_H3D>0.OR.IRAD2R==1),EJS_TIMED)
              ENDIF
""")
    anchor = "              ! Restart File criteria\n"
    source = replace_once(source, anchor, """              IF (EJS_TIMED>0.AND.NCYCLE==EJS_TIMED)
     .          CALL EJS01_END(NUMNOD,NCYCLE,TT,NODES%X,NODES%V,NODES%D,NODES%VR)

""" + anchor)
    for name, count in {"MANCTR": 1, "APPLY_TARGET_STATE": 1, "LIMIT_TARGET_TIME_STEP": 1,
                        "DUMP_DT_DIAGNOSTIC_STAGE": 4, "DUMP_COARSE_FORCE": 1}.items():
        source, replaced = re.subn(rf"(?m)^( +)CALL {name}\(",
                                   rf"\1IF (EJS_TIMED==0) CALL {name}(", source)
        if replaced != count:
            raise ValueError(f"Unexpected {name} call count: {replaced}")
    return source


def patch_ecrit(source):
    anchor = "      INTEGER IPRI, INFO, I,M, JPRI, ILIGN,ITHIS, ADRRPM, ISENS,NTY,INTHE,IABFIS\n"
    source = replace_once(source, anchor, anchor + "      INTEGER EJS01_PRINT_ALLOWED\n")
    return replace_once(source, "      IF(IPRI==0)THEN\n",
                        "      IF(IPRI==0.AND.EJS01_PRINT_ALLOWED()/=0)THEN\n")


def patch_binary(source):
    return source + """
int ejs01_preload_binary_force(int n, double time, const double *x, int steps)
{
    if (initialized) fail("binary force initialization ran before the timer preload");
    initialize(n, time, x);
    if (enabled && (audit_stride || knot_stride * (row_count - 1) < steps - 1))
        fail("timed binary force requires complete rows and no applied-force audit");
    return enabled;
}
"""


BUILD = dedent("""\
    #!/usr/bin/env bash
    set -euo pipefail
    here=$1
    rad=$2
    input=$3
    late_correct=$4
    timer=$5
    engine="$rad/engine"
    cmake="$engine/cbuild_engine_linux64_gf/CMakeFiles"
    stage=$(mktemp -d /tmp/ejs01_pure_link.XXXXXXXX)
    tar -xf "$input" -C "$stage"
    cd "$stage"
    printf '%s\n' '9d05416bc466f847ff26691a830cf8ef4f8ccf6526934dfb9300ea02a769e6e2  object_1519.o' | sha256sum -c -
    printf '%s\n' 'e1e4638e757f19dfb2c61e45b8f914919020f76ba0c62de36ea2a1d7e60bb92a  object_3187.o' | sha256sum -c -
    inc=(-I"$cmake/modules" -I"$rad/common_source/includes" -I"$rad/common_source/modules"
         -I"$engine/share/includes" -I"$engine/share/r8" -I"$engine/share/spe_inc"
         -I"$cmake/includes_engine_linux64_gf")
    flags=(-nostdinc -DWITHOUT_LINALG -DCOMP_GFORTRAN=1 -ffp-contract=off -frounding-math
           -fopenmp -DMYREAL8 -DCPP_mach=CPP_p4linux964 -DCPP_rel=80 -DCPP_comp=f90 -ffixed-line-length-none)
    gfortran "${inc[@]}" "${flags[@]}" -O2 -w -fallow-argument-mismatch -fallow-invalid-boz -std=legacy \
      -c "$here/resol_otto_projected.F" -o object_1519.o
    gfortran "${inc[@]}" "${flags[@]}" -O3 -fdec-math -c "$here/ecrit.F" -o object_3187.o
    gcc -std=c11 -O3 -Wall -Wextra -Werror -fPIC -c "$late_correct" -o galerkin_correct.o
    gcc -std=c11 -O3 -Wall -Wextra -Werror -fPIC -c "$here/ejs01_c144_binary_intercept_force.c" -o c144_binary_intercept_force.o
    gcc -std=c11 -O3 -Wall -Wextra -Werror -fPIC -c "$timer" -o timing_clock.o
    gfortran -rdynamic -fopenmp @objects1.rsp @objects2.rsp @objects3.rsp \
      -Wl,--wrap=__force_mod_MOD_force c144_binary_intercept_force.o timing_clock.o \
      -o engine_c144_pure -lrt libz.a libmd5.a -ldl -lstdc++ legacy_force_helpers.o projected_state_bridge.o
    cp -- engine_c144_pure "$here/"
    """)


def build(output):
    output = f_path(output)
    if digest(ARCHIVE) != ARCHIVE_SHA:
        raise ValueError("Frozen EJS01 link archive fingerprint differs")
    if digest(RESOL) != "3bbe070197e61c32e9f15909a5d379def5ae9f8673667d77249f83e407b273ed":
        raise ValueError("Expected the accepted projected RESOL source")
    output.mkdir()
    for path, transform in ((RESOL, patch_resol), (ECRIT, patch_ecrit), (BINARY, patch_binary)):
        (output / path.name).write_text(transform(path.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    local_build = output / "link.sh"
    local_build.write_text(BUILD, encoding="utf-8", newline="\n")
    correction = HERE / "ejs01_galerkin_correct.c"
    command = ["wsl.exe", "--exec", "bash", wsl_path(local_build), wsl_path(output), wsl_path(RAD),
               wsl_path(ARCHIVE), wsl_path(correction), wsl_path(TIMER)]
    with (output / "build.log").open("x", encoding="utf-8") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=300)
    staged = subprocess.check_output(["wsl.exe", "--exec", "bash", wsl_path(NATIVE_DRIVER), "stage-runtime",
                                      wsl_path(REPO), wsl_path(output / ENGINE)], text=True, timeout=180).strip()
    receipt = dict(engine=str(output / ENGINE), engine_sha256=digest(output / ENGINE), runtime=staged,
                   originals={str(path): digest(path) for path in (RESOL, ECRIT, BINARY, ARCHIVE, correction, TIMER)},
                   boundaries="Explicit loop entry after in-memory preload to native state update at the configured step")
    write_json(output / "build_receipt.json", receipt)
    print(staged, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    build(parser.parse_args().output)
