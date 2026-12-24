"""Retrospective PADTHR direct readout comparison. No solver launch or archive writes.

Run with E:/Anaconda/envs/python-3.10/python.exe -B pad_compare.py
Only original held angles 18.25 and 19.75 deg. Use the original 10-angle GP,
material-node protocol, reference-dependent scoring windows and 100 us force bins.
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import gc
import hashlib
import json
import platform
import sys
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
from unittest.mock import patch
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "dual_pad_landing_r01"
sys.path.insert(0, str(SRC))
import numpy as np
import scipy
from scipy.interpolate import CubicHermiteSpline
from threadpoolctl import threadpool_info, threadpool_limits
import threshold_active_case as original
import threshold_active_gp_predict as gp
import threshold_active_mesh as mesh
from threshold_tilt_gp_score import mask, event_windows, FORCE_DT
from certify_threshold import rms_metrics, force_metrics

ROOT = Path("F:/Coarse-to-Fine/PADTHR-C2F")
BASE = ROOT / "c52_gp_angle_holdout_20261129_r01"
MODEL = BASE / "model"
TIMING = ROOT / "c52_19p75_pure_timing_20261208_r01/full/comparison.json"
T = gp.PHYSICAL_CLOCK
QUERIES = [18.25, 19.75]
METHODS = ("linear", "gp", "linear_aligned", "gp_aligned")
FIELDS = ("local_q", "local_v", "global_q", "global_v", "impulse")


def read(p):
    return json.loads(Path(p).read_bytes())


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def caseid(a):
    return f"a{a:.2f}".replace(".", "p")


def history(folder, angle, sha):
    """Same original extraction, hash the in-memory T01 buffer before parsing."""
    mesh.configure(angle, 52)
    file = folder / "PADTHRT01"
    assert read(folder / "receipt.json")["t01_sha256"] == sha
    block = np.fromfile(file, dtype="u1")
    assert hashlib.sha256(block).hexdigest() == sha
    load = np.fromfile
    def same_data(path, *args, **kwargs):
        if str(path) == str(file) and kwargs.get("dtype") == "u1":
            return block
        return load(path, *args, **kwargs)
    with patch.object(np, "fromfile", same_data):
        arrays = original.motion(folder, T, fine=True)
    assert arrays["local_q"].shape == (3701, 56, 2)
    return {k: arrays[k] for k in FIELDS}


def load_bank():
    m = read(MODEL / "model_receipt.json")
    manifest = read(MODEL / "dataset_frozen.json")
    assert m["holdout_angles_deg"] == QUERIES and m["uses_heldout_fine_reference"] is False
    assert m["dataset_sha256"] == digest(MODEL / "dataset_frozen.json")
    assert m["loo_sha256"] == digest(MODEL / "whole_angle_loo.json")
    assert m["reference_model"]["warp"] == m["nominal_model"]["warp"] == "with_release"
    assert m["event_length_deg"] == m["reference_model"]["length_deg"] == m["nominal_model"]["length_deg"] == .15
    assert m["kernel_nugget"] == gp.GP_NUGGET == 1e-6
    rows = sorted(manifest["train"], key=lambda item:item["angle_deg"])
    angles = np.array([r["angle_deg"] for r in rows])
    assert len(np.unique(angles)) == len(rows) == len(m["train"]) == 10
    assert not set(angles).intersection(QUERIES + m["development_angles_deg"])
    donors, sources = [], []
    for r, meta in zip(rows, m["train"]):
        angle = r["angle_deg"]
        assert angle == meta["angle_deg"] and meta["fine_t01_sha256"] == r["fine_sha256"]
        assert digest(r["report"]) == meta["report_sha256"]
        report = read(r["report"])
        assert report["acceptance"] == "accepted" and report["source_fine_t01_sha256"] == r["fine_sha256"]
        data = history(Path(r["fine_path"]), angle, r["fine_sha256"])
        win, evt = event_windows(data, T)
        knots = gp._event_times(dict(window_s=win, fine_events=evt))
        np.testing.assert_allclose(knots, gp._event_times(report), atol=1e-14, rtol=0.)
        # A single spline jointly evaluates local and global displacement histories.
        q = np.concatenate((data["local_q"], data["global_q"]), axis=1)
        v = np.concatenate((data["local_v"], data["global_v"]), axis=1)
        path = CubicHermiteSpline(T, q, v, extrapolate=False)
        donors.append(SimpleNamespace(angle=angle, events=knots, path=path, rate=path.derivative(), data=data))
        sources.append(dict(angle_deg=angle, path=r["fine_path"], sha256=r["fine_sha256"],
                            events_s=knots.tolist(), case_score=r["report"]))
        print("Verified F16 donor", angle, flush=True)
    return SimpleNamespace(angles=angles, rows=donors, sources=sources, meta=m)


def coeff(bank, angle, method):
    if method.startswith("gp"):
        return gp._weights(bank.rows, angle, bank.meta["reference_model"]["length_deg"])
    j = int(np.searchsorted(bank.angles, angle))
    assert 0 < j < len(bank.angles)
    a, b = bank.angles[j-1:j+1]
    w = np.zeros(len(bank.rows))
    w[j-1:j+1] = ((b-angle)/(b-a), (angle-a)/(b-a))
    return w


def predict(bank, angle, method):
    w = coeff(bank, angle, method)
    out = {k:np.zeros_like(bank.rows[0].data[k]) for k in FIELDS}
    aligned = method.endswith("aligned")
    if aligned:
        # Identical event and response weights in this archived configuration.
        knots = w @ np.stack([r.events for r in bank.rows])
        knots[0], knots[-1] = 0., gp.END_S
        assert np.all(np.diff(knots) > 0.)
    for i in np.flatnonzero(w):
        r = bank.rows[i]
        if not aligned:
            for k in FIELDS:
                out[k] += w[i] * r.data[k]
            continue
        u, rate = gp._warp(knots, r.events, "with_release", T)
        q = r.path(u)
        v = r.rate(u) * rate[:, None, None]
        for j, name in enumerate(("local", "global")):
            out[name+"_q"] += w[i]*q[:,56*j:56*j+56]
            out[name+"_v"] += w[i]*v[:,56*j:56*j+56]
        for pad in range(2):
            for axis in range(2):
                out["impulse"][:,pad,axis] += w[i]*np.interp(u,T,r.data["impulse"][:,pad,axis])
    # Compute the requested 100 us mean forces from the predicted cumulative impulse.
    out["vertical_N"] = np.diff(out["impulse"][::5,:,1], axis=0)/FORCE_DT
    return out


def verify_prediction(bank, angle, pred):
    folder = BASE / caseid(angle)
    lock = read(folder/"prediction_lock.json")
    assert lock["angle_deg"] == angle and not lock["uses_holdout_fine"]
    assert lock["training_angles_deg"] == list(bank.angles)
    assert lock["model_receipt_sha256"] == digest(MODEL/"model_receipt.json")
    assert lock["prediction_sha256"] == digest(lock["prediction_path"])
    with np.load(lock["prediction_path"]) as z:
        np.testing.assert_allclose(z["time_s"], T, atol=1e-14, rtol=0.)
        np.testing.assert_allclose(z["reference_kriging_weights"], coeff(bank,angle,"gp"), atol=1e-12, rtol=0.)
        np.testing.assert_allclose(z["event_times_s"], gp._events(bank.rows,angle,.15), atol=1e-14, rtol=0.)
        diffs = {}
        for field in ("local_q", "local_v"):
            np.testing.assert_allclose(pred[field], z[field], atol=1e-9, rtol=1e-10)
            diffs[field] = float(np.max(abs(pred[field]-z[field])))
    return dict(max_absolute_difference_SI=diffs, frozen_prediction=lock["prediction_path"],
                sha256=lock["prediction_sha256"], lock_sha256=digest(folder/"prediction_lock.json"))


def benchmark(bank):
    # Warm all paths twice. Time one complete new prediction with the data and
    # Hermite coefficients resident. Rotate order and include weight calculation.
    times = {caseid(a):{m:[] for m in METHODS} for a in QUERIES}
    seq = [(a,m) for a in QUERIES for m in METHODS]
    gc.collect()
    for k in range(13):
        for a, m in seq:
            start = perf_counter()
            p = predict(bank,a,m)
            elapsed = perf_counter()-start
            if k >= 2:
                times[caseid(a)][m].append(elapsed)
            assert np.isfinite(p["vertical_N"]).all()
            del p
        seq = seq[1:]+seq[:1]
    return {c:{m:dict(median_s=float(np.median(s)), min_s=min(s), max_s=max(s), samples_s=s)
               for m,s in mm.items()} for c,mm in times.items()}


def score(run, ref, bounds):
    k = mask(T,bounds)
    f = force_metrics(run,ref,T,*bounds,FORCE_DT)
    err = {}
    for name in FIELDS[:4]:
        res = rms_metrics(run[name][k],ref[name][k],T[k])
        key,scale = ("_um",1.e6) if name.endswith("_q") else ("_mm_s",1.e3)
        err[name+key] = scale*res["rms_error"]
    for pad in ("heel","forefoot"):
        err[pad+"_fy_n"] = f[pad]["vertical_rms_error_n"]
    return err


def evaluate(bank, angle, runs, trace):
    folder = BASE / caseid(angle)
    b = read(folder/"final_score.json")
    assert b["training_angles_deg"] == list(bank.angles)
    assert b["prediction_lock_sha256"] == trace["lock_sha256"] and b["prediction_sha256"] == trace["sha256"]
    assert b["rollout_receipt_sha256"] == digest(folder/"rollout_receipt.json")
    assert read(folder/"rollout_receipt.json")["identical_nominal_trace"]
    assert b["held_angle_deg"]==angle and b["duration_s"]==gp.END_S
    assert b["comparison_clock_s"] == gp.PHYSICAL_STEP_S and b["force_bin_s"] == FORCE_DT
    assert b["fine_t01_sha256"] not in [s["sha256"] for s in bank.sources]
    truth = history(Path(b["fine_path"]), angle, b["fine_t01_sha256"])
    windows,_ = event_windows(truth,T)
    for key, bounds in windows.items():
        np.testing.assert_allclose(bounds,b["windows_s"][key],rtol=0.,atol=1e-14)
    scores = b["scores"]
    for name, run in runs.items():
        for key,bounds in windows.items():
            scores[key][name] = score(run,truth,bounds)
    for k in windows:
        print(angle,k, json.dumps(scores[k]), flush=True)
    return dict(angle_deg=angle, scores=scores, windows_s=windows,
                angle_weights={m:coeff(bank,angle,m).tolist() for m in METHODS},
                predicted_events_s={m:(coeff(bank,angle,m) @ np.stack([r.events for r in bank.rows])).tolist()
                                    for m in ("linear_aligned","gp_aligned")},
                true_events_s=gp._event_times(dict(window_s=windows,fine_events=b["contact"])).tolist(),
                min_predicted_vertical_force_N={m:d["vertical_N"].min(axis=0).tolist() for m,d in runs.items()},
                reference_t01_sha256=b["fine_t01_sha256"], reference_path=b["fine_path"],
                native_scores=str(folder/"final_score.json"), native_score_sha256=digest(folder/"final_score.json"),
                native_audits=b["native_lane_physical_audits"], archived_wall_s=b["timing_s"],
                verification=trace)


def main():
    with threadpool_limits(limits=1):
        pools = threadpool_info()
        assert pools and all(p["num_threads"]==1 for p in pools)
        print("Loading verified training archive", flush=True)
        start=perf_counter()
        bank=load_bank()
        elapsed=perf_counter()-start
        preds = {a:{m:predict(bank,a,m) for m in METHODS} for a in QUERIES}
        checks = {a:verify_prediction(bank,a,preds[a]["gp_aligned"]) for a in QUERIES}
        print("Reproduced frozen GP references",checks,flush=True)
        times = benchmark(bank)
        print("Warm resident time ms", {k:{m:round(s["median_s"]*1e3,3) for m,s in t.items()} for k,t in times.items()},flush=True)
        # First access to held-out native histories and scoring results occurs after prediction.
        results = {caseid(a):evaluate(bank,a,preds[a],checks[a]) for a in QUERIES}
        t = read(TIMING)
        assert t["physical_time_s"] == .074 and t["archived_fine_reference"]["fine_history_sha256"] == results["a19p75"]["reference_t01_sha256"]
        for entry in t["records"]:
            assert entry["native_clock"]["steps"]==185000 and entry["threads"]==1 and not entry["dense_output"]
        info = dict(training=bank.sources, frozen_model=str(MODEL/"model_receipt.json"),
                    methods=METHODS, queries=results, resident_prediction=times,
                    timing_note="Seconds. 2 warm-ups and 11 repeats per angle and method, single-thread. Each call includes angle weights, predicted time map if used, 3701 samples of local/global 56-node XY q and v and two pad XY impulses, 740 bins of each vertical force. No I/O or training. No solver invocation.",
                    historical_native_timing_19p75=t["methods"], historical_source=str(TIMING),
                    historical_source_sha256=digest(TIMING), historical_fine=t["archived_fine_reference"],
                    load_and_verify_seconds=elapsed, software=dict(python=sys.version, executable=sys.executable,
                        platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__, pools=pools),
                    hashes={str(p):digest(p) for p in [Path(__file__),SRC/"threshold_active_case.py",
                        SRC/"threshold_active_gp_predict.py", SRC/"threshold_tilt_gp_score.py",
                        SRC/"certify_threshold.py",SRC/"threshold_replay.py", MODEL/"dataset_frozen.json"]})
        (HERE/"results.json").write_text(json.dumps(info,indent=2,allow_nan=False),encoding="utf-8")
        print("Saved",HERE/"results.json",flush=True)


if __name__ == "__main__":
    main()
