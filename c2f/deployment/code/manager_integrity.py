"""Validation of completed cases; only verified receipts advance stages."""
from pathlib import Path
import math,csv
from io_utils import read,sha
INPUTS=("CONTACT_0000.rad","CONTACT_0001.rad","otto_gpts.dat","otto_gpts.on","mass_project.dat","mass_project.on","diagnostic_mesh.dat","coverage_boundary.dat")
def required_paths(cid):
    prefix=f"cases/{cid}/data"
    out=[f"{prefix}/labels/{cid}/{x}" for x in ["quality_r03.json","labels/interval_label.npz","labels/audit.json","mapping/mapping.json","replay/trajectory.npz"]]
    for n in (6,120):
        out += [f"{prefix}/physical/{cid}/n{n}/{x}" for x in (*INPUTS,"trajectory.npz","metrics_r03.json","run_complete.json")]
    return set(out)
def verify_receipt(root,cid,entry,engine_sha):
    r=read(root/"receipts"/f"{cid}.json")
    if r.get("case")!=cid or r.get("record")!=entry["record"] or r.get("passed") is not True or r.get("stage")!=entry["stage"]:
        raise RuntimeError("Invalid accepted receipt for "+cid)
    if r.get("engine_sha256")!=engine_sha:raise RuntimeError("Receipt Engine mismatch")
    if not required_paths(cid)<=set(r.get("files",{})):raise RuntimeError("Missing accepted artifact binding")
    for rel,h in r["files"].items():
        p=(root/rel).resolve()
        if not p.is_relative_to((root/"cases"/cid).resolve()) or sha(p)!=h:raise RuntimeError("Artifact binding failed: "+rel)
    for n in (6,120):
        if not read(root/"cases"/cid/"data/physical"/cid/f"n{n}/metrics_r03.json").get("passed"):raise RuntimeError("Physical check failed")
    if not read(root/"cases"/cid/"data/labels"/cid/"quality_r03.json").get("passed"):raise RuntimeError("Replay check failed")
    return r
def verify_skip(root,cid):
    e=read(root/"skipped"/f"{cid}.json")
    if e.get("case")!=cid or e.get("exit_code")!=88 or e.get("accepted") is not False:raise RuntimeError("Invalid skip")
    p=Path(e["failure_csv"]).resolve()
    if not p.is_relative_to((root/"cases"/cid).resolve()):raise RuntimeError("Skip outside its case")
    log=p.parent/"engine.log"
    if sha(p)!=e["failure_sha256"] or sha(log)!=e["log_sha256"]:raise RuntimeError("Skip evidence changed")
    if "penetration exceeds the verified penalty range" not in log.read_text(errors="replace").lower():raise RuntimeError("Skip guard log absent")
    depths=[float(x["depth_m"]) for x in csv.DictReader(p.open())]
    if not any(math.isfinite(x) and x>.008 for x in depths):raise RuntimeError("Skip depth not proven")
    return e
