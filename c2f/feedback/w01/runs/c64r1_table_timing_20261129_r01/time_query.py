"""Time a single 90-ms W01 speed query using the archived 33-donor configuration."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import sys

here = Path(__file__).resolve()
sys.path.insert(0, str(here.parents[2]))
import fit_w01_grid_conditional_force_gp as gp
import numpy as np


def run():
    model_receipt = here.parents[1] / "direct_intercept_speed_cohort_20261125_r02/models/shared_fit.json"
    archived = gp.read_json(model_receipt)
    speeds = archived["training_speeds_m_s"]
    speed = 1.925
    case = gp.speed_case(speed)
    data = Path(archived["donors"][0]["artifacts"]["target"]["path"]).parents[3]
    temp_parent = data.parent / "c64r1_compact_validation_20261129_r01"
    gains = gp.read_json(Path(archived["gain_source"]["path"]))
    beta = gains["linear_gp_beta_q_s2"], gains["linear_gp_beta_v_s1"]
    assert len(speeds) == 33 and data.drive.upper() == "F:" and temp_parent.is_dir()
    report = dict(query_speed_m_s=speed, donors=len(speeds), physical_horizon_s=.09, backend="streamed",
                  archive=str(model_receipt), data=str(data), output_drive="F:",
                  timing="One query, same fitted phase extent and production routines. OS cache uncontrolled.")
    with TemporaryDirectory(dir=temp_parent, prefix="query_timer_") as temp, ExitStack() as resources:
        folder = Path(temp)
        def work(name, shape):
            return gp.map_work_array(folder / name, shape, resources)

        start = perf_counter()
        donors = [gp.read_donor(data, "C64R1", Path("."), s, work) for s in speeds]
        report["donor_read_hash_and_stage_s"] = perf_counter()-start
        print("Loaded 33 training donors", flush=True)
        start = perf_counter()
        clock = gp.ProgressClock(*donors[0].curve.T)
        native = gp.native_times(round(.09/gp.STEP), gp.STEP)
        phase_speed = archived["canonical_phase_speed_m_s"]
        phase = gp.UPDATE*np.arange(round(archived["phase_support_extent_s"][1]/gp.UPDATE)+1)
        weights = np.where((phase >= .076) & (phase < .088), 4., 1.)
        read, width, wheel, mass, anchor = gp.streamed_training(donors, phase, clock, phase_speed, beta)
        model = gp.fit_phase_gp_streamed(phase, speeds, width, read, phase_weights=weights, **archived["config"])
        if model.diagnostics["blocks"] != archived["model"]["blocks"]:
            raise ValueError("Rebuilt phase blocks differ from the archived GP")
        report["shared_model_setup_after_donor_loading_s"] = perf_counter()-start

        start = perf_counter()
        forecasts = gp.predict_holdouts_streamed(model, [speed], clock, phase_speed, native, len(wheel), len(mass), work)
        current, old_q = forecasts[speed]
        nominal, q, _ = np.split(current, (len(wheel), len(wheel)+len(mass)), axis=1)
        velocity = (q-old_q)/gp.STEP
        if not all(np.isfinite(a).all() for a in (nominal, q, velocity)):
            raise ValueError("Nonfinite forecast")
        report["predict_and_derive_velocity_s"] = perf_counter()-start
        start = perf_counter()
        nominal_path = folder / "w01_nominal_gp.bin"
        carrier, _ = gp.export_nominal(nominal_path, nominal.reshape(-1, 2, len(wheel)).mean(axis=1),
                                      donors[0].dofs, len(donors[0].target_nodes))
        report["encode_and_write_nominal_s"] = perf_counter()-start
        start = perf_counter()
        ref_path = folder / "explicit_reference.bin"
        offset = nominal[:, wheel]-gp.carrier_means(carrier[:, wheel], native)
        gp.export_affine(ref_path, native[::2], anchor+q, velocity, offset, mass, beta, len(donors[0].target_nodes))
        report["encode_and_write_reference_s"] = perf_counter()-start
        report["single_query_through_two_files_s"] = sum(report[k] for k in (
            "predict_and_derive_velocity_s", "encode_and_write_nominal_s", "encode_and_write_reference_s"))
        start = perf_counter()
        baseline = archived["cases"][case]
        report["outputs"] = {}
        for path, old in ((nominal_path, baseline["nominal_model"]), (ref_path, baseline["members"]["explicit_reference"])):
            digest = gp.sha256(path)
            report["outputs"][path.name] = dict(bytes=path.stat().st_size, sha256=digest, archived_sha256=old["sha256"],
                                                 identical_to_batched_export=digest == old["sha256"])
            if digest != old["sha256"] and path == ref_path:
                old_data = np.memmap(old["path"], dtype="<f8", mode="r", offset=gp.GP_HEADER.size, shape=(90000,385))
                new_data = np.memmap(path, dtype="<f8", mode="r", offset=gp.GP_HEADER.size, shape=(90000,385))
                differences = np.zeros(4)
                for off in range(0,90000,1024):
                    delta = np.abs(new_data[off:off+1024]-old_data[off:off+1024])
                    for i,cols in enumerate((slice(0,1),slice(1,129),slice(129,257),slice(257,385))):
                        differences[i] = max(differences[i], float(delta[:,cols].max()))
                del old_data,new_data
                report["outputs"][path.name]["max_abs_time_q_v_accel_difference"] = differences.tolist()
        report["file_verification_s"] = perf_counter()-start
    gp.write_status(here.with_name("timing.json"), report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    run()
