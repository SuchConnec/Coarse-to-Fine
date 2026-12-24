"""Read stock OpenRadioss B01 output and score the first confined recollision."""
import argparse
import hashlib
import json
from math import gcd
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
U32 = struct.Struct(">I")
DIAMETER, SPEED = .16, 80.
TIME = DIAMETER / SPEED
GUARD = .00010


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def history(path, *, preload=False):
    """Read framed T01 samples, binding every variable to its native ID."""
    data = np.fromfile(path, dtype="u1") if preload else np.memmap(path, dtype="u1", mode="r")
    cursor = 0

    def record():
        nonlocal cursor
        size = U32.unpack_from(data, cursor)[0]
        start, end = cursor + 4, cursor + 4 + size
        if U32.unpack_from(data, end)[0] != size:
            raise ValueError(f"Invalid T01 framing at byte {cursor}")
        cursor = end + 4
        return data[start:end]

    preamble = [record() for _ in range(4)]
    if tuple(map(len, preamble)) != (84, 80, 24, 88):
        raise ValueError("Unexpected native T01 preamble")
    part_count = int(np.frombuffer(preamble[2], ">i4")[0])
    parts, part_codes = [], None
    for _ in range(part_count):
        obj, variables = record(), record()
        codes = np.frombuffer(variables, ">i4").tolist()
        if len(obj) != 60 or (part_codes is not None and codes != part_codes):
            raise ValueError("Unexpected legacy part history metadata")
        parts.append(U32.unpack_from(obj)[0]); part_codes = codes
    while U32.unpack_from(data, cursor)[0] == 44:
        record()  # legacy material, subset and property descriptors
    info = np.frombuffer(record(), ">i4")
    part_set = np.frombuffer(record(), ">i4").tolist()
    # The global model set may list internal part indices, while the header gives external IDs.
    if tuple(info[:5]) != (0, 0, 0, part_count, 0) or part_set not in (parts, list(range(1, part_count + 1))):
        raise ValueError("Unexpected native legacy part-set descriptor")
    groups = [{"id": 1, "type": 0, "entity_ids": parts, "codes": part_codes}]
    while U32.unpack_from(data, cursor)[0] == 60:
        info = np.frombuffer(record(), ">i4")
        group_id, group_type, _, count, variables = map(int, info[:5])
        if not (0 < count < 1000000 and 0 < variables <= 32):
            raise ValueError(f"Invalid metadata of group {group_id}")
        ids = []
        for _ in range(count):
            obj = record()
            if len(obj) != 44:
                raise ValueError("Invalid T01 entity metadata")
            ids.append(U32.unpack_from(obj)[0])
        codes = np.frombuffer(record(), ">i4").astype(int)
        if len(codes) != variables:
            raise ValueError("Invalid T01 variable metadata")
        groups.append({"id": group_id, "type": group_type, "entity_ids": ids, "codes": codes.tolist()})
    sizes = [4, 88, *(4 * len(g["entity_ids"]) * len(g["codes"]) for g in groups)]
    stride = sum(n + 8 for n in sizes)
    count, extra = divmod(len(data) - cursor, stride)
    if not count or extra:
        raise ValueError(f"Incomplete T01 history, {count} complete samples and {extra} trailing bytes")
    blocks, framing = [], []
    for size in sizes:
        for loc in (cursor, cursor + size + 4):
            markers = np.ndarray((count,), dtype=">u4", buffer=data, offset=loc, strides=(stride,))
            framing.append((markers, size))
        block = np.ndarray((count, size // 4), dtype=">f4", buffer=data, offset=cursor+4, strides=(stride, 4))
        blocks.append(block)
        cursor += size + 8
    # A full series is about 1 GB at n48. Validate nearby markers together
    # to reuse resident pages across the global, contact, and nodal groups.
    for lo in range(0, count, 128):
        span = slice(lo, lo + 128)
        if any(np.any(markers[span] != size) for markers, size in framing):
            raise ValueError("Native T01 sample record framing changed")
    for group, block in zip(groups, blocks[2:]):
        group["data"] = block.reshape(count, len(group["entity_ids"]), len(group["codes"]))
    time = blocks[0][:, 0].astype(float)
    glob = blocks[1].astype(float)
    if not np.isfinite(glob).all() or not np.all(np.diff(time) > 0):
        raise ValueError("Nonfinite or out-of-order native samples")
    return time, glob, {g["id"]: g for g in groups}


def channels(group, codes, ids):
    all_ids, all_codes = group["entity_ids"], group["codes"]
    if not set(ids).issubset(all_ids) or not set(codes).issubset(all_codes):
        raise ValueError(f"Native group {group['id']} schema differs: {all_codes}")
    return group["data"][:, [all_ids.index(i) for i in ids], :][:, :, [all_codes.index(c) for c in codes]].astype(float)


def node_history(group, ids):
    # The full nodal block is kept as a view, including for multi-GB references.
    if not np.array_equal(group["entity_ids"], ids) or group["codes"][:4] != [1, 2, 4, 5]:
        raise ValueError("Expected exact native nodal ID order and DX/DY/VX/VY")
    return group["data"][:, :, :4]


def intervals(t, impulse, label):
    active = np.flatnonzero(impulse > max(2e-6, 3e-7 * float(np.sum(impulse))))
    if not len(active):
        return []
    # Merge momentary zero samples inside a pulse. Keep positive impulse from
    # the complete span and require a separate inactive guard for recollision.
    edges = np.flatnonzero(np.diff(t[active]) > 2.1e-5) + 1
    events = []
    for rows in np.split(active, edges):
        first, last = int(rows[0]), int(rows[-1])
        total = float(np.sum(impulse[first:last+1]))
        if total < .002:
            continue
        events.append({"label": label, "begin_s": float(t[max(0, first-1)]), "end_s": float(t[last]),
                       "impulse_Ns": total, "start_record": first, "end_record": last})
    return events


def contact_events(t, groups, scene):
    pair = {}
    part_names = {i: name for name, i in scene["part_ids"].items()}
    interface_group = groups[2]
    ids = [entry["id"] for entry in scene["interface_groups"]]
    # The first normal-force vector is native cumulative force impulse. Use
    # norm increments per interface before aggregating reciprocal directions.
    interface = channels(interface_group, [1, 2, 3], ids)
    for i, entry in enumerate(scene["interface_groups"]):
        label = "-".join(sorted((part_names[entry["secondary"]], part_names[entry["main"]])))
        j = np.linalg.norm(np.diff(interface[:, i, :], axis=0, prepend=0), axis=1)
        pair[label] = pair.get(label, np.zeros(len(t))) + j
    wall_group = groups[3]
    wall = channels(wall_group, [1, 2, 3], [entry["id"] for entry in scene["wall_groups"]])
    events = []
    for label, j in pair.items():
        events.extend(intervals(t, j, label))
    for i, entry in enumerate(scene["wall_groups"]):
        j = np.linalg.norm(np.diff(wall[:, i, :], axis=0, prepend=0), axis=1)
        events.extend(intervals(t, j, f"{part_names[entry['body']]}-{entry['plane']}"))
    return sorted(events, key=lambda e: e["begin_s"]), -wall.sum(axis=1)[:, :2]


def recollision(events, terminal):
    matches = [e for e in events if e["label"] == "B-C"]
    if len(matches) < 2:
        return None
    first, repeat = matches[:2]
    between = [e for e in events if first["end_s"] < e["begin_s"] < repeat["begin_s"]]
    struck = {e["label"].split("-")[0] for e in between if e["label"].split("-")[-1] in
              {"left", "right", "bottom", "top"}}
    guarded = repeat["end_s"] + GUARD
    if not {"B", "C"}.issubset(struck) or terminal < guarded or (len(matches) > 2 and matches[2]["begin_s"] < guarded):
        return None
    return {"first": first, "repeat": repeat, "walls_between": between,
            "has_prior_AB": any(e["label"] == "A-B" and e["end_s"] <= first["begin_s"] for e in events)}


def outline_clearance(a, b):
    """Positive boundary distance for separated polygons, zero for overlap."""
    def cross(x, y):
        return x[...,0]*y[...,1] - x[...,1]*y[...,0]

    def inside(p, poly):
        q = np.roll(poly,-1,axis=0)
        crossing = (poly[:,1] > p[1]) != (q[:,1] > p[1])
        x, y = poly[crossing], q[crossing]
        return bool(np.count_nonzero(p[0] < x[:,0]+(p[1]-x[:,1])*(y[:,0]-x[:,0])/(y[:,1]-x[:,1])) % 2)

    da, db = np.roll(a,-1,axis=0)-a, np.roll(b,-1,axis=0)-b
    ab = b[None,:,:]-a[:,None,:]
    x1, x2 = cross(da[:,None,:],ab), cross(da[:,None,:],ab+db[None,:,:])
    y1, y2 = cross(db[None,:,:],-ab), cross(db[None,:,:],-ab+da[:,None,:])
    if np.any((x1*x2 < 0.) & (y1*y2 < 0.)) or inside(a[0],b) or inside(b[0],a):
        return 0.

    def distance(delta, edge):
        f = np.sum(delta*edge[None,:,:],axis=2) / np.sum(edge**2,axis=1)[None,:]
        projected = delta - np.clip(f,0.,1.)[:,:,None]*edge[None,:,:]
        return float(np.min(np.linalg.norm(projected,axis=2)))

    return min(distance(-ab,db),distance(ab.transpose(1,0,2),da))


def read_case(path, *, preload=False):
    scene = load_json(path / "scene.json")
    with np.load(path / "mesh.npz") as data:
        mesh = {key: data[key] for key in data.files}
    t, global_, groups = history(path / "B01T01", preload=preload)
    nodes = node_history(groups[4], mesh["node_ids"])
    events, wall_impulse = contact_events(t, groups, scene)
    masses_momenta = channels(groups[1], [6,3,4], [1,2,3])
    for event in events:
        row = event["end_record"]
        event["released_COM_velocity_m_s"] = {body: (masses_momenta[row, i, 1:]/masses_momenta[row, i, 0]).tolist()
                                                  for i, body in enumerate("ABC") if body in event["label"].split("-")}
    match = recollision(events, float(t[-1]))
    if match:
        k = int(np.searchsorted(t, match["repeat"]["end_s"] + GUARD))
        x = mesh["xy"] + nodes[k,:,:2].astype(float)
        match["guard_sample_s"] = float(t[k])
        match["guard_BC_boundary_clearance_m"] = outline_clearance(x[mesh["boundary_loops"][1]],x[mesh["boundary_loops"][2]])
    receipt_path = path / "receipt.json"
    return {"path": path, "scene": scene, "mesh": mesh, "t": t, "g": global_, "groups": groups,
            "nodes": nodes, "events": events, "wall_impulse": wall_impulse,
            "receipt": load_json(receipt_path), "receipt_sha256": hashlib.sha256(receipt_path.read_bytes()).hexdigest(),
            "recollision": match}


def physical(case, horizon):
    n = int(np.searchsorted(case["t"], horizon, side="right"))
    t, g = case["t"][:n], case["g"][:n]
    geom, scene = case["mesh"], case["scene"]
    xmin, xmax, ymin, ymax = scene["bounds_m"]
    xy, quads = geom["xy"], geom["quads"]
    gap, min_corner_jacobian, max_speed = np.inf, np.inf, 0.
    for k in range(0, n, 48):
        state = case["nodes"][k:min(k+48,n)].astype(float)
        x = xy + state[:, :, :2]
        gap = min(gap, float(np.min(x[:, :, 0] - xmin)), float(np.min(xmax - x[:, :, 0])),
                  float(np.min(x[:, :, 1] - ymin)), float(np.min(ymax - x[:, :, 1])))
        q = x[:, quads]
        edges = np.roll(q, -1, axis=2) - q
        nxt = np.roll(edges, -1, axis=2)
        cross = edges[..., 0] * nxt[..., 1] - edges[..., 1] * nxt[..., 0]
        min_corner_jacobian = min(min_corner_jacobian, float(np.min(cross)))
        max_speed = max(max_speed, float(np.linalg.norm(state[:, :, 2:], axis=2).max()))
    # The B01 model consists solely of QBAT shells. Their numerical damping
    # is available as part HE and excluded from global HE by the solver.
    global_energy = g[:, [0, 1, 7, 9, 10, 11]].sum(axis=1) - g[:, 8]
    if np.max(abs(g[:, 7])) > 1e-8:
        raise ValueError("The B01 QBAT ledger expects zero overlapping global HE")
    part_he = channels(case["groups"][1], [7], [1,2,3])[:n, :, 0].sum(axis=1)
    energy = global_energy + part_he
    ratio = float(np.max(abs(energy - energy[0])) / g[0, 1])
    impulse = g[:, 2:4] - g[0, 2:4] - case["wall_impulse"][:n]
    gravity = np.asarray(scene["gravity_m_s2"], dtype=float)
    if gravity.ndim == 0:
        gravity = np.array([0., -float(gravity)])
    impulse -= t[:, None] * g[0, 5] * gravity[:2]
    momentum = float(np.linalg.norm(impulse, axis=1).max() / np.linalg.norm(g[0, 2:4]))
    listing = (case["path"] / "B01_0001.out").read_text(encoding="ascii", errors="replace")
    dt = g[:, 6]
    max_sample_step = float(np.max(np.diff(t)))
    checks = {"normal_termination": "NORMAL TERMINATION" in listing and case["receipt"]["status"] == "solved",
              "mass_constant": float(np.ptp(g[:, 5])) <= 2e-7 * g[0, 5],
              "positive_quad_corners": min_corner_jacobian > 0., "wall_clearance": gap >= -.001 * DIAMETER,
              "energy_balance": ratio <= .02, "momentum_balance": momentum <= .01,
              "history_cadence": max_sample_step <= 2.001e-6,
              "requested_recollision": (case["recollision"] is not None and case["recollision"]["has_prior_AB"]
                                        and case["recollision"]["guard_BC_boundary_clearance_m"] > 0.)}
    return {"checks": {key: bool(value) for key, value in checks.items()},
            "max_energy_error_fraction_initial_KE": ratio, "momentum_error_fraction": momentum,
            "global_channels_only_energy_error_fraction_initial_KE": float(np.max(abs(global_energy-global_energy[0]))/g[0,1]),
            "QBAT_part_HE_at_score_end_J": float(part_he[-1]),
            "minimum_wall_clearance_m": gap, "minimum_quad_corner_cross_m2": min_corner_jacobian,
            "max_speed_m_s": max_speed, "actual_dt_min_ns": float(dt.min()*1e9),
            "actual_dt_median_ns": float(np.median(dt)*1e9), "actual_dt_max_ns": float(dt.max()*1e9),
            "samples": n, "max_sample_interval_s": max_sample_step, "last_sample_s": float(case["t"][-1]),
            "events": case["events"], "recollision": case["recollision"],
            "receipt_sha256": case["receipt_sha256"]}


def common_nodes(a, b):
    na, nb = a["scene"]["mesh_n"], b["scene"]["mesh_n"]
    common = gcd(na, nb)
    indices = []
    for n in (na, nb):
        count, stride = (n + 1)**2, n // common
        use = np.arange(count).reshape(n + 1, n + 1)[::stride, ::stride].ravel()
        indices.append(np.r_[use, use + count, use + 2*count])
    ids_a, ids_b = indices
    np.testing.assert_allclose(a["mesh"]["xy"][ids_a], b["mesh"]["xy"][ids_b], atol=3e-9, rtol=0.)
    return ids_a, ids_b


def same_physical_inputs(cases):
    keys = ("centers_m", "velocities_m_s", "bounds_m", "gravity_m_s2", "thickness_m", "young_pa", "poisson",
            "density_kg_m3", "type7", "wall_groups", "interface_groups")
    signature = [{key: case["scene"][key] for key in keys} | {
        "parsed_shell_dn": case["receipt"]["starter_audit"].get("parsed_shell_dn", .001)} for case in cases]
    solvers = [case["receipt"]["solver_sha256"] for case in cases]
    threads = {case["receipt"]["threads"] for case in cases}
    if any(item != signature[0] for item in signature) or any(item != solvers[0] for item in solvers) or len(threads) != 1:
        raise ValueError("The three reference runs do not share the same physical inputs and solver")


def verify_active_frames(case, stop):
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    from run_native import RADIOSS, solver_env

    spacing = case["scene"]["animation_interval_s"]
    times = [0., stop, *(e["end_s"] for e in case["events"] if e["end_s"] <= stop)]
    frames = sorted(set(round(t/spacing) + 1 for t in times))
    all_active = True
    for number in frames:
        path = case["path"] / f"B01A{number:03d}"
        data = subprocess.check_output([str(RADIOSS/"exec/anim_to_vtk_win64.exe"), path.name], cwd=path.parent,
                                       env=solver_env(), timeout=45)
        reader = vtk.vtkUnstructuredGridReader()
        reader.ReadFromInputStringOn()
        reader.SetInputString(data)
        reader.ReadAllScalarsOn()
        reader.ReadAllFieldsOn()
        reader.Update()
        grid = reader.GetOutput()
        cell = grid.GetCellData()
        ids = vtk_to_numpy(cell.GetArray("ELEMENT_ID"))
        flag = vtk_to_numpy(cell.GetArray("EROSION_STATUS"))
        # The native animation also contains wall graphics, whose element IDs are zero.
        shell = ids > 0
        expected = np.arange(1, len(case["mesh"]["quads"]) + 1)
        all_active &= np.array_equal(np.sort(ids[shell]), expected) and np.all(flag[shell] == 1)
    return {"frames": frames, "all_active": bool(all_active)}


def compare(a, b, stop, bounds):
    n = int(np.searchsorted(a["t"], stop, side="right"))
    t = a["t"][:n]
    j = np.clip(np.searchsorted(b["t"], t), 1, len(b["t"])-1)
    w = (t - b["t"][j-1]) / (b["t"][j] - b["t"][j-1])
    ids_a, ids_b = common_nodes(a, b)
    totals = np.zeros(2)
    for lo in range(0, n, 64):
        s = slice(lo,min(n,lo+64)); k = j[s]
        other = b["nodes"][k[:,None]-1,ids_b].astype(float)*(1-w[s,None,None])
        other += b["nodes"][k[:,None],ids_b].astype(float)*w[s,None,None]
        err = a["nodes"][s][:,ids_a].astype(float) - other
        totals += [np.sum(err[:,:,:2]**2), np.sum(err[:,:,2:]**2)]
    rms = np.sqrt(totals/(n*len(ids_a)))
    ea, eb = ([e for e in run["events"] if e["begin_s"] <= stop] for run in (a,b))
    same = [e["label"] for e in ea] == [e["label"] for e in eb]
    event_differences = []
    if same:
        for x,y in zip(ea,eb):
            event_differences.append({"label": x["label"],
                                      "begin_delta_s": x["begin_s"] - y["begin_s"],
                                      "end_delta_s": x["end_s"] - y["end_s"],
                                      "impulse_delta_fraction": (x["impulse_Ns"] - y["impulse_Ns"])/y["impulse_Ns"]})
    max_timing = max((max(abs(e["begin_delta_s"]), abs(e["end_delta_s"])) for e in event_differences), default=None)
    max_impulse = max((abs(e["impulse_delta_fraction"]) for e in event_differences), default=None)
    checks = {"same_event_order": same, "event_times": max_timing is not None and max_timing <= bounds[0]*TIME,
              "event_impulses": max_impulse is not None and max_impulse <= bounds[1],
              "displacement_rms": rms[0] <= bounds[2]*DIAMETER, "velocity_rms": rms[1] <= bounds[3]*SPEED}
    return {"checks": {k: bool(v) for k,v in checks.items()}, "a_event_order": [e["label"] for e in ea],
            "b_event_order": [e["label"] for e in eb], "event_differences": event_differences,
            "max_event_time_delta_s": max_timing, "max_event_impulse_fraction": max_impulse, "displacement_rms_m": float(rms[0]),
            "velocity_rms_m_s": float(rms[1]), "common_nodes": len(ids_a)}


def qualification(cases, run_audits):
    all_recollisions = all(c["recollision"] for c in cases)
    stop = float(max(c["recollision"]["repeat"]["end_s"] for c in cases)+GUARD if all_recollisions
                 else min(c["t"][-1] for c in cases))
    runs = []
    for case in cases:
        key = (case["path"], stop)
        if key not in run_audits:
            print(f"Scoring {case['path']}", file=sys.stderr, flush=True)
            run_audits[key] = physical(case, stop)
        runs.append(run_audits[key])
    result = {"cases": {str(c["path"].resolve()): r for c,r in zip(cases,runs)}, "score_end_s": stop,
              "qualified": False}
    if len(cases)==3 and all_recollisions and all(c["t"][-1] >= stop for c in cases):
        same_physical_inputs(cases)
        for case, run in zip(cases, runs):
            if "active_frame_audit" not in run:
                frames = verify_active_frames(case, stop)
                run["active_frame_audit"] = frames
                run["checks"]["active_shells_at_key_frames"] = frames["all_active"]
        space = compare(cases[0],cases[1],stop,(.025,.10,.0075,.03))
        time = compare(cases[1],cases[2],stop,(.005,.05,.002,.01))
        dt = [r["actual_dt_median_ns"] for r in runs]
        fixed = all(abs(r["actual_dt_max_ns"]-r["actual_dt_min_ns"]) <= .01 for r in runs)
        for case in cases:
            per_cycle_dt = case["receipt"]["engine_audit"]["printed_dt_range_s"]
            fixed &= (abs(per_cycle_dt[1] - per_cycle_dt[0]) <= 1e-11 and
                      abs(per_cycle_dt[0]*1e9-case["receipt"]["requested_cap_ns"]) <= .01)
        clock = bool(fixed and abs(dt[0]-dt[1]) <= .01 and abs(dt[1]/dt[2]-2.) <= .005)
        result.update(space=space,time=time,matched_actual_fixed_clocks=clock,
                      qualified=clock and all(all(r["checks"].values()) for r in (*runs,space,time)))
        if result["qualified"]:
            result["qualified_reference"] = str(cases[-1]["path"].resolve())
    return result


def write_result(result, output):
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if output:
        output.write_text(encoded, encoding="utf-8")
        print(f"{output}: qualified = {result['qualified']}", file=sys.stderr, flush=True)
    else:
        print(encoded, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="one pilot, or space-coarser, space-finer, time-finer")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bridge-run", type=Path, help="an additional spatial comparator on the same clock")
    parser.add_argument("--bridge-output", type=Path)
    args = parser.parse_args()
    if len(args.runs) not in (1,3):
        parser.error("Provide one pilot or the three qualification cases")
    if bool(args.bridge_run) != bool(args.bridge_output) or (args.bridge_run and len(args.runs) != 3):
        parser.error("The bridge run and output are a pair and require the original triad")
    cases = []
    for path in args.runs:
        print(f"Reading {path}", file=sys.stderr, flush=True)
        cases.append(read_case(path, preload=True))
    run_audits = {}
    write_result(qualification(cases, run_audits), args.output)
    if args.bridge_run:
        print(f"Reading {args.bridge_run}", file=sys.stderr, flush=True)
        bridge = read_case(args.bridge_run, preload=True)
        write_result(qualification([bridge, *cases[1:]], run_audits), args.bridge_output)


if __name__ == "__main__":
    main()
