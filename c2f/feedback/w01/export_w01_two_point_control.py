"""Pair archived two-point wheel references with a frozen C64R1 nominal force and PD."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from fit_w01_grid_conditional_force_gp import artifact, speed_case
from fit_w01_speed_surrogates import GP_HEADER
from run_gp_reference_baseline import read_json
from run_reference_feedback import sha256, write_status
from run_w01_c64r1_replay import C64R1, C64R2
from train_w01_autonomous_gp import HEADER, DOF, MODEL_MAGIC


def wheel_coordinates(path, grid):
    """Read model row order as (outer ring angle index, axis) coordinates."""
    with path.open("rb") as stream:
        magic, nodes, count, _ = HEADER.unpack(stream.read(HEADER.size))
        if (magic, nodes, count) != (MODEL_MAGIC, grid.total_nodes, grid.force_dofs):
            raise ValueError(f"Unexpected nominal model dimensions at {path}")
        rows = DOF.iter_unpack(stream.read(count * DOF.size))
        return [(node - (grid.hub_id - 64), axis) for node, _, axis, role, _ in rows if role == 1]


def affine(path, grid):
    with path.open("rb") as stream:
        header = stream.read(GP_HEADER.size)
    magic, nodes, axes, frames, update, bq, bv = GP_HEADER.unpack(header)
    if (magic, nodes, axes, frames, update) != (b"W01GPA1\0", grid.total_nodes, grid.wheel_axes, 90000, 1e-6):
        raise ValueError(f"Unexpected 90 ms reference table at {path}")
    columns = 1 + 3 * axes
    if path.stat().st_size != len(header) + 8 * frames * columns:
        raise ValueError(f"Incomplete reference table at {path}")
    return header, (bq, bv), np.memmap(path, mode="r", dtype="<f8", offset=len(header), shape=(frames, columns))


def export(case, frozen, archive, output):
    speed = float(case.removeprefix("speed_").replace("p", "."))
    shared = read_json(frozen / "shared_fit.json")
    frozen_dir = frozen / case / "models"
    old_dir = archive / f"{case}_models"
    receipt_path = frozen_dir / "fit_receipt.json"
    if sha256(receipt_path) != shared["cases"][case]["fit_receipt_sha256"]:
        raise ValueError(f"Frozen case receipt changed for {case}")
    current, old = read_json(receipt_path), read_json(old_dir / "fit_receipt.json")
    if (old["prediction_speed_m_s"] != speed or current["heldout_speed_m_s"] != speed
            or [row["speed_m_s"] for row in old["training"]] != [1.90, 2.00]
            or speed in current["training_speeds_m_s"] or current["grid"] != C64R1.name):
        raise ValueError(f"Two-point donors or frozen validation speed mismatch for {case}")
    nominal, gp = frozen_dir / "w01_nominal_gp.bin", frozen_dir / "explicit_reference.bin"
    old_nominal, two_point = old_dir / "w01_nominal_gp.bin", old_dir / "w01_gp_model.bin"
    for path, receipt in ((nominal, current["nominal_model"]), (gp, current["members"]["explicit_reference"]),
                          (old_nominal, old["models"]["nominal"]), (two_point, old["models"]["feedback"])):
        if sha256(path) != receipt["sha256"]:
            raise ValueError(f"Source artifact changed: {path}")
    coords, old_coords = wheel_coordinates(nominal, C64R1), wheel_coordinates(old_nominal, C64R2)
    if len(set(coords)) != 128 or set(coords) != {(i, axis) for i in range(64) for axis in (0, 1)}:
        raise ValueError(f"Missing C64R1 outer ring coordinates for {case}")
    if any(old_coords.count(coord) != 1 for coord in coords):
        raise ValueError(f"Outer DOFs are not unique in the two-point reference for {case}")
    slots = np.array([old_coords.index(coord) for coord in coords])
    header, beta, learned_rows = affine(gp, C64R1)
    _, old_beta, old_rows = affine(two_point, C64R2)
    if beta != old_beta:
        raise ValueError(f"PD gains differ for {case}")
    np.testing.assert_allclose(learned_rows[:, 0], old_rows[:, 0], rtol=0, atol=1e-12)
    width = C64R1.wheel_axes
    destination = output / case
    output.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=output) as work:
        stage = Path(work) / case
        stage.mkdir()
        copyfile(nominal, stage / nominal.name)
        with (stage / gp.name).open("xb") as stream:
            stream.write(header)
            for start in range(0, len(learned_rows), 1024):
                take = slice(start, start + 1024)
                # The last block of columns stores the 1-us nominal correction divided by mass.
                block = learned_rows[take].copy()
                block[:, 1:1+width] = old_rows[take, 1+slots]
                block[:, 1+width:1+2*width] = old_rows[take, 1+C64R2.wheel_axes+slots]
                block.tofile(stream)
        report = {key: current[key] for key in ("heldout_speed_m_s", "grid", "dimensions", "native_step_s",
                  "feedback_step_s", "nominal_bin_s", "end_s", "beta_position_s_inv2", "beta_velocity_s_inv")}
        exported = artifact(stage / gp.name) | {"path": str(destination / gp.name)}
        report.update(schema="w01-two-point-reference-fixed-nominal-v1", members={"explicit_reference": exported},
                      nominal_model=current["nominal_model"] | {"path": str(destination / nominal.name)},
                      nominal_training_speeds_m_s=current["training_speeds_m_s"],
                      reference_training_speeds_m_s=[row["speed_m_s"] for row in old["training"]],
                      reference_weights=[row["weight"] for row in old["training"]],
                      reference_alignment=old["alignment"], reference_velocity=old["feedback_target"],
                      source_two_point_receipt=artifact(old_dir / "fit_receipt.json"),
                      source_two_point_reference=artifact(two_point), source_frozen_case=artifact(receipt_path),
                      source_frozen_reference=artifact(gp), c64r2_reference_column_indices=slots.tolist())
        if sha256(stage / nominal.name) != current["nominal_model"]["sha256"]:
            raise ValueError(f"Copied nominal model checksum mismatch for {case}")
        write_status(stage / "fit_receipt.json", report)
        stage.rename(destination)
    return destination


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for speed in (1.925, 1.975):
        print(export(speed_case(speed), args.frozen.resolve(), args.archive.resolve(), args.output.resolve()), flush=True)
