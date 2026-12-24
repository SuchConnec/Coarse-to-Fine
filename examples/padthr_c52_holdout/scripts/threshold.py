"""Prepare and postprocess a native shallow-threshold pilot; never launch a solver.

Preparation is allowed before the flat-pad true-force gate. Starter/Engine runs
remain conditional on successful q/v true-force FREE replay, managed by the
caller. A zero-height TYPE24 control separates terrain from contact-method effects.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
_SPEC = importlib.util.spec_from_file_location("dual_pad_threshold_base", ROOT / "run.py")
base = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(base)
fields, numbers = base.fields, base.numbers
CASE = "PADTHR"
TILT_DEG = 1.25
MAX_END_S = .120
GROUND_RHO, GROUND_E, GROUND_NU, GROUND_THICKNESS = 1000., 100e6, .3, base.DEPTH
GROUND_HALF_WIDTH = .05
CONTACT_SOURCE = ("F:/Coarse-to-Fine/COMAN-C2F-v02/"
                  "eccentric_AC_F2_contact_30ms_02/A_landing/HEELAX_0000.rad")
CONTACT_DOC = "https://help.altair.com/hwsolvers/rad/topics/solvers/rad/inter_type24_starter_r.htm"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bump_height(x, height, width, center):
    """C2 height profile; width is the complete compact-support width."""
    u = (np.asarray(x) - center) / (width / 2.)
    return height * np.maximum(0., 1. - u*u)**3


def continuous_pad_clearances(tilt_deg, profile, plate_y):
    """Vertical gaps of the continuous pad outlines to their native contact surfaces."""
    tilt = np.deg2rad(tilt_deg)
    c, s = np.cos(tilt), np.sin(tilt)
    radius = base.RADIUS
    flat_half = base.WIDTH/2 - radius
    arc_y_local = -base.PLATE_HEIGHT/2 - base.HEIGHT + radius
    heel = (base.CENTERS[0] - flat_half)*s + arc_y_local*c - radius + plate_y

    ground_x, ground_y = profile.T
    turns = np.arctan(np.diff(ground_y)/np.diff(ground_x))
    centers = base.CENTERS[1] + np.array([-flat_half, flat_half])
    arc_x = centers*c - arc_y_local*s
    arc_y = centers*s + arc_y_local*c + plate_y
    fore = []
    # For 0–30 degrees the pad sides ascend faster than the permitted terrain
    # slopes, so the lowest clearance is along the rounded lower outline.
    for x_center, y_center, start, stop in zip(arc_x, arc_y, (tilt-np.pi/2, tilt), (tilt, tilt+np.pi/2)):
        # An arc extremum is at an endpoint, terrain vertex, or facet tangency.
        u = (ground_x - x_center)/radius
        asin = np.arcsin(u[np.abs(u) <= 1.])
        vertices = np.r_[asin, np.pi-asin]
        turn_x = x_center + radius*np.sin(turns)
        tangencies = turns[(ground_x[:-1] <= turn_x) & (turn_x <= ground_x[1:])]
        candidates = np.r_[vertices, tangencies]
        candidates = np.r_[start, stop, candidates[(start <= candidates) & (candidates <= stop)]]
        x = x_center + radius*np.sin(candidates)
        y = y_center - radius*np.cos(candidates)
        fore.append(float(np.min(y - np.interp(x, ground_x, ground_y))))

    # Along the rotated flat section the gap is piecewise linear.
    flat_x = arc_x + radius*s
    flat_y = arc_y - radius*c
    x = np.r_[flat_x, ground_x[(flat_x[0] < ground_x) & (ground_x < flat_x[1])]]
    fore.append(float(np.min(np.interp(x, flat_x, flat_y) - np.interp(x, ground_x, ground_y))))
    return np.array([heel, min(fore)])


def build_model(refine=1, bump_height_mm=1.25, bump_width_mm=14.,
                bump_center_mm=54., terrain_step_mm=.25, *, tilt_deg=TILT_DEG, wide_angle=False):
    refinements = (1, 2, 4, 8, 16) if wide_angle else (1, 2, 4, 8)
    if refine not in refinements:
        raise ValueError(f"refine must be one of {refinements}")
    if wide_angle and not 0. <= tilt_deg <= 30.:
        raise ValueError("Wide-angle placement requires an inclination from 0 to 30 degrees")
    if not (bump_height_mm == 0. or 1. <= bump_height_mm <= 1.5):
        raise ValueError("Use zero for the control or a 1--1.5 mm pilot bump")
    if not 12. <= bump_width_mm <= 16. or not 0.05 <= terrain_step_mm <= 1.:
        raise ValueError("Support width must be 12--16 mm and terrain step 0.05--1 mm")
    if not 48. <= bump_center_mm <= 56.:
        raise ValueError("Keep the bump center in the forefoot forward half: x=48--56 mm")
    m = base.mesh(refine, tilt_deg)
    h, width, center, step = np.array([bump_height_mm, bump_width_mm,
                                      bump_center_mm, terrain_step_mm])*1e-3
    # Identical terrain in every solid-mesh level, with exact endpoints and crest.
    a, b = center-width/2., center+width/2.
    x = np.unique(np.r_[-.12, a, np.linspace(a, b, int(np.ceil(width/step))+1), center, b, .12])
    profile = np.column_stack((x, bump_height(x, h, width, center)))
    if wide_angle:
        plate_y = m["initial_m"][m["master"], 1]
        clearances = continuous_pad_clearances(tilt_deg, profile, plate_y)
        lift = base.GAP - min(clearances)
        if lift <= 1e-12:
            lift = 0.
        else:
            m["initial_m"][:, 1] += lift
        m.update(wide_angle_placement=np.array(True), initial_placement_lift_m=np.array(lift))
    xyz = np.array([[px, py, z] for px, py in profile
                    for z in (-GROUND_HALF_WIDTH, GROUND_HALF_WIDTH)])
    # z first, then +x: cross product points toward +y (the admissible side).
    faces = np.array([[2*i, 2*i+1, 2*i+3, 2*i+2] for i in range(len(x)-1)], dtype=int)
    node_ids = np.arange(len(m["initial_m"])+1, len(m["initial_m"])+len(xyz)+1)
    exposed = [np.unique(np.r_[g[0], g[:-1, 0], g[:-1, -1]]) for g in m["grid"]]
    m.update(terrain_xyz_m=xyz, terrain_quads=faces, terrain_node_ids=node_ids,
             ground_profile_m=profile, heel_contact_nodes=exposed[0],
             fore_contact_nodes=exposed[1], refinement=np.array(refine), tilt_deg=np.array(tilt_deg),
             bump_height_m=np.array(h), bump_width_m=np.array(width),
             bump_center_m=np.array(center), terrain_step_m=np.array(step))
    return m


def type24_card(gap_m=1e-5, stiffness_scale=1.):
    """2023 fixed-width card, using the completed COMAN TYPE24 parameter choices.

    Explicit nodes-to-surface; no edge contact; each side's gap capped at 10 um.
    VISs=.05 is numerical contact damping, not material hysteresis.
    """
    if not 0. < gap_m <= 20e-6 or not stiffness_scale > 0.:
        raise ValueError("Require a positive gap cap <=20 um and positive stiffness scale")
    # Use the actual 2023 CFG column boundaries, including reserved fields.
    # In particular grnd_IDs is followed by 20 blank columns before Iedge.
    return ["/INTER/TYPE24/2", "Forefoot against fixed terrain",
            fields(0, 990, 1000, 0, 0, 3, 0, 1000, 0, 0),
            fields(202, "", "", 1000) + numbers(0., gap_m, gap_m),
            numbers(0., 0.) + fields(0, 1000) + numbers(0., 0.),
            numbers(stiffness_scale, 0.) + " "*20 + numbers(0., 0.),
            "       000" + " "*20 + fields(1000) + numbers(.05) + " "*20 + numbers(0.),
            fields(0, 0) + numbers(0.) + fields("", 0) + numbers(0.) + fields("", 0)]


def _blocks(deck):
    lines = deck.splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("/")]
    prefix = lines[:starts[0]]
    return prefix, [lines[a:b] for a, b in zip(starts, starts[1:]+[len(lines)])]


def build_starter(model, gap_m=1e-5, stiffness_scale=1.):
    prefix, blocks = _blocks(base.starter(model))
    out = prefix[:]
    for block in blocks:
        key = block[0]
        if key in ("/RWALL/PLANE/2", "/END"):
            continue
        if key == "/BEGIN":
            block = block.copy(); block[1] = CASE
        elif key == "/TITLE":
            tilt_deg = float(model.get("tilt_deg", TILT_DEG))
            block = [key, f"Dual-pad shallow rounded threshold, {tilt_deg:g} degree free landing"]
        elif key == "/TH/PART/1":
            block = block.copy(); block[-1] = fields(1, 2, 3)
        elif key == "/TH/RWALL/3":
            block = [key, "Heel cumulative wall impulse", fields("FNY"), fields(1)]
        out.extend(block)
    xyz, ids, faces = (model[k] for k in ("terrain_xyz_m", "terrain_node_ids", "terrain_quads"))
    out += ["/MAT/ELAST/2", "Fixed elastic support for terrain contact stiffness",
            numbers(GROUND_RHO, 0.), numbers(GROUND_E, GROUND_NU),
            "/PROP/SHELL/2", "Fixed terrain shell; depth sets numerical contact stiffness",
            fields(12, 0, 3, 0, 0), fields(.01, .01, .01, 0, 0),
            fields(0, 1, GROUND_THICKNESS, .833, 0, 0),
            "/PART/3", "Fully fixed terrain", fields(2, 2, 0), "/NODE"]
    out += [fields(int(i))+numbers(*p) for i, p in zip(ids, xyz)]
    out += base.group(990, "Fixed terrain nodes", (ids-1).tolist())
    out += ["/BCS/990", "Terrain fixed in all DOFs", "   111 111"+fields(0, 990),
            "/SURF/SEG/990", "Upward oriented fixed terrain"]
    out += [fields(990001+i, *ids[q]) for i, q in enumerate(faces)]
    out += ["/SHELL/3"] + [fields(990001+i, *ids[q]) for i, q in enumerate(faces)]
    out += type24_card(gap_m, stiffness_scale)
    out += ["/TH/INTER/5", "Forefoot main-side cumulative force and moment impulses",
            fields("FNX", "FNY", "FNZ", "MZ"), fields(2),
            "/TH/INTER/6", "Forefoot contact elastic and friction energies",
            fields("CE_ELAST", "CE_FRIC"), fields(2),
            "/TH/NODE/7", "Fixed terrain three-dimensional motion check",
            fields("DX", "DY", "DZ", "VX", "VY", "VZ")]
    out += [fields(int(i), 0) for i in ids] + ["/END", ""]
    return "\n".join(out)


def engine(dt=1e-6, end=.030, history_dt=20e-6):
    if dt <= 0 or history_dt < dt or not 0 < end <= MAX_END_S:
        raise ValueError(f"Require 0<dt<=history_dt and 0<end<={MAX_END_S*1e3:g} ms")
    return "\n".join(["#RADIOSS ENGINE", f"/RUN/{CASE}/1", numbers(end+3*history_dt),
                      "/VERS/2023", "/PRINT/5000", "/DT/NODA/STOP",
                      numbers(.67, 1e-10)+fields(0), "/DTIX", numbers(dt, dt),
                      "/TFILE/4", numbers(history_dt), ""])


def geometry_checks(m):
    p, xyz, faces = m["ground_profile_m"], m["terrain_xyz_m"], m["terrain_quads"]
    n = np.cross(xyz[faces[:, 1]]-xyz[faces[:, 0]], xyz[faces[:, 3]]-xyz[faces[:, 0]])
    fore = m["initial_m"][m["fore_contact_nodes"]]
    clearance = fore[:, 1]-np.interp(fore[:, 0], p[:, 0], p[:, 1])
    mid = (p[:-1, 0]+p[1:, 0])/2
    smooth = bump_height(mid, m["bump_height_m"], m["bump_width_m"], m["bump_center_m"])
    error = np.abs(smooth-(p[:-1, 1]+p[1:, 1])/2).max()
    moving_mass = base.cell_mass(m).sum()
    ground_mass = np.linalg.norm(n, axis=1).sum()*GROUND_THICKNESS*GROUND_RHO
    checks = dict(positive_pad_jacobian=bool((base.corner_jacobians(m["initial_m"], m["quad"]) > 0).all()),
                  upward_terrain_normals=bool((n[:, 1] > 0).all()),
                  disjoint_contact_groups=not bool(np.intersect1d(m["heel_contact_nodes"], m["fore_contact_nodes"]).size),
                  positive_forefoot_initial_clearance=bool(clearance.min() > 0.))
    report = dict(checks=checks, moving_mass_kg=float(moving_mass), fixed_ground_mass_kg=float(ground_mass),
                  forefoot_min_initial_vertical_clearance_mm=float(clearance.min()*1e3),
                  terrain_midpoint_linearization_error_um=float(error*1e6),
                  terrain_facets=len(faces), moving_q4=len(m["quad"]))
    if m.get("wide_angle_placement", False):
        plate_y = m["initial_m"][m["master"], 1]
        heel, front = continuous_pad_clearances(float(m["tilt_deg"]), p, plate_y)
        checks["continuous_minimum_clearance_is_0p5mm"] = bool(
            np.isclose(min(heel, front), base.GAP, rtol=0., atol=1e-12))
        report.update(initial_placement_lift_mm=float(m["initial_placement_lift_m"])*1e3,
                      continuous_heel_clearance_mm=float(heel)*1e3,
                      continuous_forefoot_clearance_mm=float(front)*1e3)
    return report


def prepare(folder, refine=1, bump_height_mm=1.25, bump_width_mm=14., bump_center_mm=54.,
            terrain_step_mm=.25, dt=1e-6, end=.030, history_dt=20e-6,
            gap_m=1e-5, stiffness_scale=1., *, tilt_deg=TILT_DEG, coarse_model=None, wide_angle=False):
    folder = Path(folder)
    if coarse_model is None:
        m = build_model(refine, bump_height_mm, bump_width_mm, bump_center_mm, terrain_step_mm,
                        tilt_deg=tilt_deg, wide_angle=wide_angle)
    else:
        m = coarse_model
        expected = (tilt_deg, bump_height_mm, bump_width_mm, bump_center_mm, terrain_step_mm)
        actual = (float(m["tilt_deg"]), *(float(m[name])*1e3 for name in (
            "bump_height_m", "bump_width_m", "bump_center_m", "terrain_step_m")))
        if (not np.allclose(actual, expected, atol=1e-12, rtol=0) or int(m["refinement"]) != refine
                or bool(m.get("wide_angle_placement", False)) != wide_angle):
            raise ValueError("The supplied coarse mesh and declared geometry disagree")
    checks = geometry_checks(m)
    if not all(checks["checks"].values()):
        raise ValueError(f"Geometry preflight failed: {checks}")
    start, eng = build_starter(m, gap_m, stiffness_scale), engine(dt, end, history_dt)
    folder.mkdir(parents=True, exist_ok=False)
    (folder/f"{CASE}_0000.rad").write_text(start, encoding="ascii", newline="\n")
    (folder/f"{CASE}_0001.rad").write_text(eng, encoding="ascii", newline="\n")
    np.savez_compressed(folder/"model.npz", **m)
    report = dict(status="prepared_not_run", case=CASE, tilt_deg=tilt_deg,
                  refinement=refine, bump_height_mm=bump_height_mm, bump_support_width_mm=bump_width_mm,
                  bump_center_global_x_mm=bump_center_mm, terrain_step_mm=terrain_step_mm,
                  gap_cap_per_side_m=gap_m, stiffness_scale=stiffness_scale, numerical_contact_viscosity=.05,
                  ground_contact_support_young_pa=GROUND_E, ground_contact_support_thickness_m=GROUND_THICKNESS,
                  nominal_type24_stiffness_per_secondary_n_m=.5*GROUND_E*GROUND_THICKNESS*stiffness_scale,
                  dt_s=dt, end_s=end, history_dt_s=history_dt, force_window_s=base.FORCE_DT,
                  run_authorization="Only after flat-pad q/v true-force free replay succeeds; caller must verify.",
                  contact_template=CONTACT_SOURCE, contact_reference=CONTACT_DOC,
                  base_source_sha256=sha256(ROOT/"run.py"), threshold_source_sha256=sha256(__file__),
                  starter_sha256=sha256(folder/f"{CASE}_0000.rad"),
                  engine_sha256=sha256(folder/f"{CASE}_0001.rad"), model_sha256=sha256(folder/"model.npz"),
                  geometry=checks,
                  notes=["Preparation does not constitute native-card validation or a successful solve.",
                         "Zero-height TYPE24 control is required to isolate terrain from RWALL-to-TYPE24 changes.",
                         "Ground is a faceted approximation to a C2 profile; terrain is identical across pad meshes.",
                         "Ground mass is fixed and excluded from moving-body gravity and momentum.",
                         "Ground E times thickness sets TYPE24 penalty stiffness; it is a numerical support, not a calibrated floor material.",
                         "Normal reaction on a slope can contain X force with zero friction.",
                         "Existing flat-ground visualizer needs ground_profile_m support for this case."])
    if wide_angle:
        report["wide_angle_placement"] = True
    base.write_json(folder/"receipt.json", report)
    return report


def export(folder, *, save_trajectory=True):
    """Audit a caller-completed native run and optionally export a plotting trajectory.

    T01 forces are MAIN-side impulses. Both contact resultants are negated to
    obtain forces on the pads; the signed X/Y momentum audit checks that choice.
    Native outputs and the prepared receipt are never overwritten.
    """
    folder = Path(folder)
    receipt = json.loads((folder/"receipt.json").read_text(encoding="utf-8"))
    for name, key in (("model.npz", "model_sha256"), (f"{CASE}_0000.rad", "starter_sha256"),
                      (f"{CASE}_0001.rad", "engine_sha256")):
        if sha256(folder/name) != receipt[key]:
            raise ValueError(f"Prepared input changed: {name}")
    if "NORMAL TERMINATION" not in (folder/f"{CASE}_0001.out").read_text(errors="replace"):
        raise ValueError("Native Engine has not terminated normally")
    with np.load(folder/"model.npz", allow_pickle=False) as z:
        m = {k: z[k] for k in z.files}
    m["master"] = int(m["master"])
    t, glob, groups = base.history(folder/f"{CASE}T01")
    end, hist = receipt["end_s"], receipt["history_dt_s"]
    if t[-1] < end:
        raise ValueError("Native history does not cover the requested scoring window")
    count = np.searchsorted(t, end+.5*hist)
    t, glob = t[:count], glob[:count]
    moving_n = len(m["initial_m"])
    motion = base.node_history(groups[4], np.arange(1, moving_n+1))[:count].astype(float)
    ground_state = base.channels(groups[7], [1, 2, 3, 4, 5, 6], m["terrain_node_ids"].tolist())[:count]
    nodes, velocity = m["initial_m"]+motion[..., :2], motion[..., 2:4]
    impulse = np.zeros((len(t), 2, 2))
    impulse[:, 0, 1] = -base.channels(groups[3], [2], [1])[:count, 0, 0]
    impulse[:, 1] = -base.channels(groups[5], [1, 2], [2])[:count, 0]
    impulse -= impulse[:1]
    edges = np.r_[np.arange(0., end-1e-12, base.FORCE_DT), end]
    edge_i = np.stack([np.column_stack([np.interp(edges, t, impulse[:, j, k]) for k in range(2)])
                       for j in range(2)], axis=1)
    forces = np.diff(edge_i, axis=0)/np.diff(edges)[:, None, None]
    mass = base.cell_mass(m)
    dp = np.einsum("tnc,n->tc", velocity-velocity[:1], mass)
    external_i = impulse.sum(axis=1)
    external_i[:, 1] -= mass.sum()*base.GRAVITY*t
    momentum_error = dp-external_i
    gravity_work = -base.GRAVITY*(motion[:, :, 1]@mass)
    ledger = glob[:, [0, 1, 7, 9, 10, 11]].sum(axis=1)-glob[:, 8]
    impact = .5*mass.sum()*base.SPEED**2
    j0 = base.corner_jacobians(m["initial_m"], m["quad"])
    min_j = min(float((base.corner_jacobians(nodes[i:i+48], m["quad"])/j0).min())
                for i in range(0, len(t), 48))
    profile = m["ground_profile_m"]
    fore = nodes[:, m["fore_contact_nodes"]]
    inside = (fore[..., 0] >= profile[0, 0]) & (fore[..., 0] <= profile[-1, 0])
    gaps = fore[..., 1]-np.interp(fore[..., 0], profile[:, 0], profile[:, 1])
    fore_overlap = max(0., -float(gaps.min()))
    heel_overlap = max(0., -float(nodes[:, m["heel_contact_nodes"], 1].min()))
    master = m["master"]
    rigid_error = np.abs(np.linalg.norm(nodes[:, m["top"]]-nodes[:, master, None], axis=2)
                         -np.linalg.norm(m["initial_m"][m["top"]]-m["initial_m"][master], axis=1)).max()
    ground_motion = float(np.abs(ground_state).max())
    geo = geometry_checks(m)
    expected_mass = geo["moving_mass_kg"]+geo["fixed_ground_mass_kg"]
    rel_e = float(np.abs(ledger-ledger[0]).max()/impact)
    rel_p = float(np.linalg.norm(momentum_error, axis=1).max()/(mass.sum()*base.SPEED))
    audit = dict(status="postprocessed", reference_certified=False,
                 min_saved_corner_jacobian_ratio=min_j,
                 max_heel_vertical_overlap_um=heel_overlap*1e6,
                 max_forefoot_vertical_overlap_um=fore_overlap*1e6,
                 rigid_attachment_max_error_m=float(rigid_error),
                 fixed_ground_max_abs_displacement_or_velocity=ground_motion,
                 expected_total_native_mass_kg=expected_mass, native_mass_kg=float(glob[0, 5]),
                 max_native_mass_change_kg=float(np.ptp(glob[:, 5])),
                 peak_100us_vertical_force_n=forces[:, :, 1].max(axis=0).tolist(),
                 peak_absolute_100us_forefoot_horizontal_force_n=float(np.abs(forces[:, 1, 0]).max()),
                 pad_contact_impulse_xy_ns=edge_i[-1].tolist(),
                 max_energy_ledger_residual_over_initial_kinetic=rel_e,
                 max_xy_momentum_residual_over_initial_vertical_momentum=rel_p,
                 final_xy_momentum_residual_ns=momentum_error[-1].tolist(),
                 estimated_heel_wall_work_j=float(glob[-1, 8]-glob[0, 8]-gravity_work[-1]),
                 final_type24_global_contact_energy_j=float(glob[-1, 10]),
                 source_t01_sha256=sha256(folder/f"{CASE}T01"),
                 notes=["Overlap is sampled vertical node-to-faceted-heightfield geometry, not internal native penalty depth.",
                        "Ledger includes contact elastic/dissipated energy and heel-wall work; it is not a no-dissipation claim.",
                        "Momentum uses saved native samples; it is a global audit, not an exact single-step force certification.",
                        "Raw velocity clock is time_s minus half the actual native dt; trajectory exports both clocks."])
    audit["checks"] = dict(positive_jacobian=min_j > 0., heel_overlap_below_5um=heel_overlap < 5e-6,
                           forefoot_overlap_below_5um=fore_overlap < 5e-6,
                           all_forefoot_nodes_within_terrain=bool(inside.all()),
                           rigid_bond_error_below_0p1um=bool(rigid_error < 1e-7),
                           ground_fixed=ground_motion < 1e-12,
                           native_mass_error_below_1mg=abs(glob[0, 5]-expected_mass) < 1e-6,
                           native_mass_constant=float(np.ptp(glob[:, 5])) < 1e-6,
                           requested_time_step=bool(np.allclose(glob[:, 6], receipt["dt_s"], rtol=.001, atol=0)),
                           ledger_residual_below_2pct=rel_e < .02, momentum_residual_below_2pct=rel_p < .02,
                           both_pads_activate=bool((forces[:, :, 1].max(axis=0) > 1.).all()))
    if save_trajectory:
        vector = nodes[:, m["top"][-1]]-nodes[:, m["top"][0]]
        angle = np.arctan2(vector[:, 1], vector[:, 0])
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.stack((c, s, -s, c), axis=-1).reshape(-1, 2, 2)
        plate = base.PLATE_LOCAL@rotation+nodes[:, master, None]
        bottom = nodes[:, m["bottom"]]-nodes[:, master, None, None]
        local_y = -bottom[..., 0]*s[:, None, None]+bottom[..., 1]*c[:, None, None]
        take = slice(None, None, max(1, int(round(200e-6/hist))))
        np.savez_compressed(folder/"trajectory.npz", time_s=t[take], velocity_time_s=(t-.5*glob[:, 6])[take],
                            nodes_m=nodes[take, :master], velocity_m_s=velocity[take, :master],
                            initial_nodes_m=m["initial_m"][:master], quad=m["quad"], pad_id=m["pad_id"],
                            pad_grid=m["grid"], plate_m=plate[take], plate_angle_deg=np.rad2deg(angle[take]),
                            max_pad_compression_m=(local_y-local_y[:1])[take].max(axis=-1),
                            ground_profile_m=profile, force_time_s=.5*(edges[1:]+edges[:-1]), force_edges_s=edges,
                            heel_N=forces[:, 0, 1], fore_N=forces[:, 1, 1],
                            pad_force_xy_n=forces, pad_contact_impulse_xy_ns=impulse[take],
                            global_energy_history=glob[take])
    audit["checks"] = {key: bool(passed) for key, passed in audit["checks"].items()}
    base.write_json(folder/"audit.json", audit)
    return audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", help="New preparation directory name under runs/")
    p.add_argument("--refine", type=int, choices=(1, 2, 4, 8), default=1)
    p.add_argument("--bump-height-mm", type=float, default=1.25)
    p.add_argument("--bump-width-mm", type=float, default=14.)
    p.add_argument("--bump-center-mm", type=float, default=54.)
    p.add_argument("--terrain-step-mm", type=float, default=.25)
    p.add_argument("--tilt-deg", type=float, default=TILT_DEG)
    p.add_argument("--dt", type=float, default=1e-6)
    p.add_argument("--end", type=float, default=.030)
    p.add_argument("--history-dt", type=float, default=20e-6)
    p.add_argument("--gap-um", type=float, default=10.)
    p.add_argument("--stiffness-scale", type=float, default=1.)
    p.add_argument("--prepare-only", action="store_true", help="Explicit alias for the default; solving is never offered")
    p.add_argument("--export", action="store_true", help="Postprocess a completed native run; never execute the solver")
    a = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", a.name):
        p.error("Use a single run name")
    folder = ROOT/"runs"/a.name
    if a.export:
        report = export(folder)
    else:
        report = prepare(folder, a.refine, a.bump_height_mm, a.bump_width_mm, a.bump_center_mm,
                         a.terrain_step_mm, a.dt, a.end, a.history_dt, a.gap_um*1e-6, a.stiffness_scale,
                         tilt_deg=a.tilt_deg)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
