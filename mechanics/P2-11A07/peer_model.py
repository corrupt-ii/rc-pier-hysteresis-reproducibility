# -*- coding: utf-8 -*-
"""
A7.7.35 PEER Lehman 815 / 1015
OpenSeesPy 3.8.0 pilot comparison: A0 flexure-only vs A1 equivalent base-slip spring.

IMPORTANT:
1) A0 retains the A7.7.29 flexure-only baseline.
2) A1 adds a LINEAR equivalent rotational spring at the column-footing interface.
   Its specimen-specific stiffness is calibrated from PEER Tables 3.7/3.8:
   reported slip-component percentages and raw reported force peaks.
3) A1 is a phenomenological equivalent spring, NOT a bar-by-bar anchorage model,
   and NOT the report's four-transition nonlinear bond-slip constitutive law.
   The calibration uses the same specimens' test summaries and is not independent
   validation.
4) The spring is elastic in this pilot. Pinching, cyclic degradation, hook action,
   and explicit bar-level bond-slip are not represented.
5) Adding base flexibility may reduce reaction force at a fixed imposed top
   displacement; it is not assumed to correct underpredicted peak strength.
6) The Ltop=0 P-Delta-corrected force column remains a scenario, not a confirmed
   measured net shear. Both raw reported force and this scenario are retained.
7) All reported, derived, calibrated, and assumed quantities are distinguished.
8) No simulation results are pre-filled. Results are created only after running
   this script in the user's OpenSeesPy 3.8.0 environment.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import openseespy.opensees as ops
except Exception as exc:
    raise SystemExit(
        "OpenSeesPy is not available in this Python environment.\n"
        "Install with: python -m pip install openseespy==3.8.0\n"
        f"Import detail: {exc}"
    )

# --------------------------- PEER-reported inputs ---------------------------
MM_PER_IN = 25.4
KSI_TO_MPA = 6.894757293168361

COMMON = {
    "D_mm": 609.6,                         # PEER SPD records 370 / 371
    "P_kN": 653.86,                         # 147 kips; PEER SPD / report
    "fc_MPa": 4.9 * KSI_TO_MPA,             # PEER Report 1998/01, Table A.9
    "ft_MPa": 0.42 * KSI_TO_MPA,            # PEER Report 1998/01, Table A.9
    "cover_clear_mm": 0.75 * MM_PER_IN,     # PEER Report, Table A.5
    "db_long_mm": 15.9,                     # No.5 bar; PEER SPD / report
    "n_long": 22,                           # PEER SPD / report
    "db_spiral_mm": 0.25 * MM_PER_IN,       # No.2 / 1/4-in spiral
    "spiral_pitch_mm": 1.25 * MM_PER_IN,    # PEER Report §3.2.3 / Appendix A.6
    "rho_s_reported": 0.007,                # PEER Report §3.2.2 / SPD 0.7%
    "fy_long_MPa": 68.4 * KSI_TO_MPA,       # Report Table 3.2 actual yield
    "fu_long_MPa": 93.3 * KSI_TO_MPA,       # Report Table 3.2 actual ultimate
    "eps_su_spiral": 0.07,                  # Report Appendix A.4.2 apparent fracture strain
    "Es_MPa": 200000.0,                     # ASSUMED; no numeric Es in imported record
    "steel_b": 0.01,                        # ASSUMED Steel02 hardening ratio
    "Ec_formula": "4700*sqrt(fc_MPa)",      # ASSUMED normal-weight concrete estimate
    "epsU_cover": 0.008,                    # Report's 0.8% cover-spalling estimate
    "concrete_lambda": 0.10,                # ASSUMED Concrete02 unloading parameter
    "tension_softening_strain": 0.002,      # ASSUMED for Concrete02 Ets
    "Pdelta_Ltop_mm_scenario": 0.0,         # SCENARIO ONLY; not explicit in SPD record
}

SPECIMENS = {
    "815": {
        "L_mm": 4876.8,
        "record_id": 370,
        "input_csv": "PEER_LEHMAN_815_typeIII_Ltop0_scenario.csv",
        "label": "Lehman 815",
        "n_ele": 8,
    },
    "1015": {
        "L_mm": 6096.0,
        "record_id": 371,
        "input_csv": "PEER_LEHMAN_1015_typeIII_Ltop0_scenario.csv",
        "label": "Lehman 1015",
        "n_ele": 10,
    },
}


# PEER Report 1998/01 Tables 3.7 and 3.8.
# target displacement is nominal inches; percentages are report-reported values.
# Component displacement in mm is derived as target_mm * percentage / 100.
SLIP_COMPONENT_TARGETS = {
    "815": [
        {"disp_in": 3.5, "ductility": 1, "bending_pct": 70.0, "slip_pct": 23.0, "shear_pct": 0.3},
        {"disp_in": 5.25, "ductility": 2, "bending_pct": 63.0, "slip_pct": 28.0, "shear_pct": 0.4},
        {"disp_in": 7.0, "ductility": 2, "bending_pct": 59.0, "slip_pct": 30.0, "shear_pct": 0.4},
        {"disp_in": 10.5, "ductility": 3, "bending_pct": 57.0, "slip_pct": 29.0, "shear_pct": 0.5},
        {"disp_in": 17.5, "ductility": 5, "bending_pct": 57.0, "slip_pct": 28.0, "shear_pct": 0.4},
    ],
    "1015": [
        {"disp_in": 5.0, "ductility": 1, "bending_pct": 55.0, "slip_pct": 24.0, "shear_pct": 0.3},
        {"disp_in": 7.5, "ductility": 2, "bending_pct": 54.0, "slip_pct": 29.0, "shear_pct": 0.3},
        {"disp_in": 10.0, "ductility": 2, "bending_pct": 56.0, "slip_pct": 31.0, "shear_pct": 0.3},
        {"disp_in": 15.0, "ductility": 3, "bending_pct": 60.0, "slip_pct": 28.0, "shear_pct": 0.3},
        {"disp_in": 25.0, "ductility": 5, "bending_pct": 64.0, "slip_pct": 26.0, "shear_pct": 0.2},
    ],
}

# Two published spiral-yield definitions are retained as sensitivity cases:
# Report Table 3.2 actual yield at the report's 0.005 strain definition: 96.9 ksi.
# Report Appendix A.4.2 / PEER SPD yield: 88 ksi at strain 0.0035.
SPIRAL_FY_CASES = {
    "report_table_actual_96p9ksi": 96.9 * KSI_TO_MPA,
    "appendix_spd_88ksi": 88.0 * KSI_TO_MPA,
}

MAX_DU_MM_DEFAULT = 2.0
MAX_RECURSION_DEFAULT = 7


def section_properties(fyh_mpa: float) -> dict:
    D = COMMON["D_mm"]
    R = D / 2.0
    c = COMMON["cover_clear_mm"]
    ds = COMMON["db_spiral_mm"]
    s = COMMON["spiral_pitch_mm"]
    db = COMMON["db_long_mm"]
    nbar = COMMON["n_long"]

    # Derived geometry: clear cover is measured to the outside of the spiral.
    r_spiral_cl = R - c - ds / 2.0
    r_core = r_spiral_cl
    r_bar = R - c - ds - db / 2.0

    Ag = math.pi * R**2
    Ab = math.pi * db**2 / 4.0
    Asp = math.pi * ds**2 / 4.0
    As_long = nbar * Ab
    dc = 2.0 * r_spiral_cl
    rho_l = As_long / Ag
    rho_s_geom = 4.0 * Asp / (s * dc)
    rho_cc = As_long / (math.pi * r_core**2)
    s_clear = s - ds

    # Mander-style circular confinement estimate; all derived values are
    # model calculations, not direct PEER measurements.
    ke = ((1.0 - s_clear / (2.0 * dc))**2) / (1.0 - rho_cc)
    fl = 0.5 * ke * rho_s_geom * fyh_mpa
    fco = COMMON["fc_MPa"]
    Ec = 4700.0 * math.sqrt(fco)
    eps_co = 2.0 * fco / Ec
    fcc = fco * (
        -1.254
        + 2.254 * math.sqrt(1.0 + 7.94 * fl / fco)
        - 2.0 * fl / fco
    )
    eps_cc = eps_co * (1.0 + 5.0 * (fcc / fco - 1.0))
    eps_cu = 0.004 + 1.4 * rho_s_geom * fyh_mpa * COMMON["eps_su_spiral"] / fcc
    ft = COMMON["ft_MPa"]
    Ets = ft / COMMON["tension_softening_strain"]

    return {
        "R_mm": R,
        "Ag_mm2": Ag,
        "Ab_long_mm2": Ab,
        "As_long_mm2": As_long,
        "rho_l_calculated": rho_l,
        "r_spiral_centerline_mm": r_spiral_cl,
        "r_core_mm": r_core,
        "r_long_bar_center_mm": r_bar,
        "core_diameter_mm": dc,
        "rho_s_calculated": rho_s_geom,
        "rho_s_reported": COMMON["rho_s_reported"],
        "rho_cc": rho_cc,
        "ke_Mander": ke,
        "fl_MPa": fl,
        "fc_unconfined_MPa": fco,
        "Ec_assumed_MPa": Ec,
        "eps_co_assumed": eps_co,
        "fc_confined_MPa": fcc,
        "eps_cc_Mander": eps_cc,
        "eps_cu_Mander": eps_cu,
        "ft_reported_MPa": ft,
        "Ets_assumed_MPa": Ets,
        "fy_spiral_case_MPa": fyh_mpa,
    }


def configure_solver():
    # PATCH01: A0/A1 use only single-point constraints; no equalDOF MP constraint
    # remains in A1. Plain avoids the retained/constrained-node ambiguity.
    ops.constraints("Plain")
    ops.numberer("RCM")
    try:
        ops.system("UmfPack")
    except Exception:
        ops.system("BandGeneral")
    ops.test("NormDispIncr", 1.0e-7, 100, 0)
    ops.algorithm("Newton")



def axial_preload_step(step: float, depth: int = 0, max_depth: int = 8) -> bool:
    """
    Apply one adaptive axial load-factor increment.
    Failed increments are retried with alternative algorithms and then bisected.
    """
    algorithms = ("Newton", "NewtonLineSearch", "KrylovNewton", "ModifiedNewton")
    for alg in algorithms:
        try:
            # Force-based convergence test is better scaled for the axial preload
            # than mixing translational and rotational DOFs in NormDispIncr.
            ops.test("NormUnbalance", 1.0, 150, 0)
            if alg == "ModifiedNewton":
                ops.algorithm("ModifiedNewton", "-initial")
            elif alg == "NewtonLineSearch":
                ops.algorithm("NewtonLineSearch")
            else:
                ops.algorithm(alg)
            ops.integrator("LoadControl", float(step))
            ok = ops.analyze(1)
            if ok == 0:
                return True
        except Exception:
            continue

    if depth >= max_depth:
        return False

    half = 0.5 * step
    return (
        axial_preload_step(half, depth + 1, max_depth)
        and axial_preload_step(half, depth + 1, max_depth)
    )


def run_axial_preload(target_factor: float = 1.0, base_step: float = 0.01) -> None:
    """
    Reach the full axial load factor with adaptive small steps.
    The load pattern is linear, so target_factor=1.0 applies the full specified P.
    """
    ops.test("NormUnbalance", 1.0, 150, 0)
    ops.algorithm("Newton")
    ops.integrator("LoadControl", base_step)
    ops.analysis("Static")

    n_steps = int(round(target_factor / base_step))
    if not math.isclose(n_steps * base_step, target_factor, rel_tol=0.0, abs_tol=1.0e-10):
        raise ValueError("target_factor must be divisible by base_step.")

    completed = 0
    for step_id in range(n_steps):
        if not axial_preload_step(base_step, 0, 8):
            current_factor = float(ops.getTime())
            raise RuntimeError(
                "Adaptive axial preload failed at "
                f"load factor {current_factor:.8f}; "
                f"next base increment={base_step:.6g}. "
                "Check section stiffness, units, element formulation, and material inputs."
            )
        completed += 1

    final_factor = float(ops.getTime())
    if abs(final_factor - target_factor) > 1.0e-6:
        raise RuntimeError(
            f"Axial preload ended at load factor {final_factor:.8f}, "
            f"expected {target_factor:.8f}."
        )
    print(
        f"Axial preload converged: {completed} nominal increments, "
        f"final load factor={final_factor:.6f}."
    )


def build_model(spec: dict, fyh_mpa: float, slip_spring_k: float | None = None):
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)

    L = float(spec["L_mm"])
    props = section_properties(fyh_mpa)

    # Material tags: 1=unconfined cover, 2=confined core, 3=longitudinal steel.
    cover_tag, core_tag, steel_tag = 1, 2, 3
    fco = COMMON["fc_MPa"]
    Ec = props["Ec_assumed_MPa"]
    eps_co = props["eps_co_assumed"]
    ft = COMMON["ft_MPa"]
    Ets = props["Ets_assumed_MPa"]
    lam = COMMON["concrete_lambda"]

    ops.uniaxialMaterial(
        "Concrete02", cover_tag,
        -fco, -eps_co, -0.20 * fco, -COMMON["epsU_cover"],
        lam, ft, Ets
    )
    ops.uniaxialMaterial(
        "Concrete02", core_tag,
        -props["fc_confined_MPa"], -props["eps_cc_Mander"],
        -0.20 * props["fc_confined_MPa"], -props["eps_cu_Mander"],
        lam, ft, Ets
    )
    ops.uniaxialMaterial(
        "Steel02", steel_tag,
        COMMON["fy_long_MPa"], COMMON["Es_MPa"], COMMON["steel_b"],
        18.0, 0.925, 0.15
    )

    sec_tag = 1
    ops.section("Fiber", sec_tag)
    ops.patch(
        "circ", core_tag, 32, 12,
        0.0, 0.0, 0.0, props["r_core_mm"], 0.0, 360.0
    )
    ops.patch(
        "circ", cover_tag, 32, 4,
        0.0, 0.0, props["r_core_mm"], props["R_mm"], 0.0, 360.0
    )
    ops.layer(
        "circ", steel_tag, COMMON["n_long"], props["Ab_long_mm2"],
        0.0, 0.0, props["r_long_bar_center_mm"], 0.0, 360.0
    )

    n_ele = int(spec["n_ele"])
    node_tags = []
    for i in range(n_ele + 1):
        tag = i + 1
        y = L * i / n_ele
        ops.node(tag, 0.0, y)
        node_tags.append(tag)

    base_node = node_tags[0]
    top_node = node_tags[-1]

    # A0: original fully fixed column base.
    # A1: directly restrain the column-base translations (Ux, Uy), release
    #     rotation (Rz), and connect Rz to a fixed ground node with a zeroLength
    #     rotational spring. This deliberately avoids equalDOF/Transformation
    #     reaction ambiguity: shear and axial reactions are read at base_node;
    #     spring moment is read at ground_node.
    ground_node = base_node
    spring_element = None
    if slip_spring_k is None:
        ops.fix(base_node, 1, 1, 1)
    else:
        ground_node = 9001
        spring_element = 9001
        ops.node(ground_node, 0.0, 0.0)
        ops.fix(ground_node, 1, 1, 1)
        ops.fix(base_node, 1, 1, 0)
        if isinstance(slip_spring_k, dict):
            # P2-11A07: generalized moment-rotation proxy, not local bond stress-slip.
            pts = slip_spring_k["points_M_Nmm_theta_rad"]
            assert len(pts)==3 and 0<pts[0][1]<pts[1][1]<pts[2][1]
            positive = [v for pair in pts for v in pair]
            negative = [-v for v in positive]
            px, py = slip_spring_k["pinchX"], slip_spring_k["pinchY"]
            ops.uniaxialMaterial("Hysteretic", 4, *positive, *negative, px, py, 0.0, 0.0, 0.0)
        else:
            ops.uniaxialMaterial("Elastic", 4, float(slip_spring_k))
        ops.element(
            "zeroLength", spring_element, ground_node, base_node,
            "-mat", 4, "-dir", 3
        )

    ops.geomTransf("PDelta", 1)
    ops.beamIntegration("Lobatto", 1, sec_tag, 5)
    for i in range(n_ele):
        ops.element(
            "forceBeamColumn", i + 1,
            node_tags[i], node_tags[i + 1], 1, 1,
            "-iter", 50, 1.0e-8
        )

    # Apply constant axial compression.
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(top_node, 0.0, -COMMON["P_kN"] * 1000.0, 0.0)

    # Transformation handler is necessary for A1's equalDOF constraints.
    configure_solver()
    run_axial_preload(target_factor=1.0, base_step=0.01)

    ops.reactions()
    # Axial and horizontal support reactions are carried by the column-base
    # translational restraints. For A1, ground_node carries only spring moment.
    axial_reaction_kN = abs(ops.nodeReaction(base_node, 2)) / 1000.0
    axial_error_pct = abs(axial_reaction_kN - COMMON["P_kN"]) / COMMON["P_kN"] * 100.0
    if axial_error_pct > 1.0:
        ops.wipe()
        raise RuntimeError(
            f"Support equilibrium check failed for {spec.get('label', 'specimen')}: "
            f"axial reaction={axial_reaction_kN:.6f} kN, "
            f"target={COMMON['P_kN']:.6f} kN, error={axial_error_pct:.4f}%. "
            "Cyclic analysis was stopped; do not interpret this case as valid."
        )
    ops.loadConst("-time", 0.0)
    ops.wipeAnalysis()

    # Unit lateral reference load is required by DisplacementControl.
    ops.timeSeries("Linear", 2)
    ops.pattern("Plain", 2, 2)
    ops.load(top_node, 1.0, 0.0, 0.0)
    configure_solver()
    ops.integrator("DisplacementControl", top_node, 1, 1.0e-6)
    ops.analysis("Static")

    return ground_node, base_node, top_node, props, axial_reaction_kN, axial_error_pct


def estimate_slip_spring_k(input_dir: Path, specimen_key: str) -> tuple[float, list[dict]]:
    """
    Estimate an equivalent elastic base rotational stiffness from PEER reported
    slip percentages and raw experimental force peaks.

    M = V * L
    theta_slip = (slip_fraction * delta_top) / L
    K_theta = M / theta_slip = V * L^2 / (slip_fraction * delta_top)

    This is a specimen-specific equivalent calibration, not a bar-level bond-slip
    constitutive law. The raw PEER force is used; Ltop=0 corrected force is not
    used because it is a scenario rather than a confirmed measured net shear.
    """
    spec = SPECIMENS[specimen_key]
    input_path = input_dir / spec["input_csv"]
    data = pd.read_csv(input_path, encoding="utf-8-sig")
    disp = pd.to_numeric(data["displacement_mm"], errors="coerce")
    force = pd.to_numeric(data["force_reported_kN"], errors="coerce")
    if disp.isna().any() or force.isna().any():
        raise ValueError(f"{input_path.name}: invalid displacement/force values.")

    L = float(spec["L_mm"])
    detail_rows = []
    k_values = []

    for target in SLIP_COMPONENT_TARGETS[specimen_key]:
        delta_mm = float(target["disp_in"]) * MM_PER_IN
        slip_fraction = float(target["slip_pct"]) / 100.0
        tolerance_mm = max(2.0, 0.015 * delta_mm)

        pos_mask = (disp > 0.0) & ((disp - delta_mm).abs() <= tolerance_mm)
        neg_mask = (disp < 0.0) & ((disp + delta_mm).abs() <= tolerance_mm)
        pos_forces = force[pos_mask]
        neg_forces = force[neg_mask]
        if pos_forces.empty or neg_forces.empty:
            raise ValueError(
                f"{specimen_key}: cannot locate both positive and negative PEER force "
                f"peaks near {delta_mm:.3f} mm (window ±{tolerance_mm:.3f} mm)."
            )

        v_pos_kN = float(pos_forces.max())
        v_neg_abs_kN = abs(float(neg_forces.min()))
        v_mean_kN = 0.5 * (v_pos_kN + v_neg_abs_kN)
        theta_slip_rad = (slip_fraction * delta_mm) / L
        moment_Nmm = v_mean_kN * 1000.0 * L
        k_theta = moment_Nmm / theta_slip_rad
        k_values.append(k_theta)

        detail_rows.append({
            "specimen": spec["label"],
            "target_displacement_in": float(target["disp_in"]),
            "target_displacement_mm": delta_mm,
            "slip_component_pct_PEER": float(target["slip_pct"]),
            "positive_force_peak_raw_kN_windowed": v_pos_kN,
            "negative_force_peak_abs_raw_kN_windowed": v_neg_abs_kN,
            "mean_abs_force_used_kN": v_mean_kN,
            "derived_slip_displacement_mm": slip_fraction * delta_mm,
            "derived_slip_rotation_rad": theta_slip_rad,
            "derived_base_moment_Nmm": moment_Nmm,
            "derived_equivalent_Ktheta_Nmm_per_rad": k_theta,
            "force_window_tolerance_mm": tolerance_mm,
            "status": "derived_calibration_not_independent_validation",
        })

    k_median = float(np.median(np.asarray(k_values, dtype=float)))
    for row in detail_rows:
        row["specimen_median_Ktheta_Nmm_per_rad"] = k_median
    return k_median, detail_rows


def attempt_increment(top_node: int, du: float) -> bool:
    algorithms = ("Newton", "NewtonLineSearch", "KrylovNewton", "ModifiedNewton")
    for alg in algorithms:
        try:
            ops.test("NormDispIncr", 1.0e-7, 100, 0)
            if alg == "ModifiedNewton":
                ops.algorithm("ModifiedNewton", "-initial")
            elif alg == "NewtonLineSearch":
                ops.algorithm("NewtonLineSearch")
            else:
                ops.algorithm(alg)
            ops.integrator("DisplacementControl", top_node, 1, float(du))
            ok = ops.analyze(1)
            if ok == 0:
                return True
        except Exception:
            continue
    return False


def advance_increment(top_node: int, du: float, depth: int, max_depth: int) -> bool:
    if attempt_increment(top_node, du):
        return True
    if depth >= max_depth:
        return False
    half = 0.5 * du
    return (
        advance_increment(top_node, half, depth + 1, max_depth)
        and advance_increment(top_node, half, depth + 1, max_depth)
    )


def metric_pack(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y = y_true[mask]
    p = y_pred[mask]
    if len(y) == 0:
        return {"n": 0}
    err = p - y
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    denom = float(np.max(y) - np.min(y))
    ss_tot = float(np.sum((y - np.mean(y))**2))
    r2 = float(1.0 - np.sum(err**2) / ss_tot) if ss_tot > 0 else None
    return {
        "n": int(len(y)),
        "MAE_kN": mae,
        "RMSE_kN": rmse,
        "NRMSE_range_pct": (rmse / denom * 100.0) if denom > 0 else None,
        "R2": r2,
        "mean_bias_kN": float(np.mean(err)),
    }


def peak_pack(y_exp: np.ndarray, y_model: np.ndarray) -> dict:
    out = {}
    for label, selector in [
        ("positive_peak", lambda a: int(np.argmax(a))),
        ("negative_peak", lambda a: int(np.argmin(a))),
    ]:
        if len(y_exp) == 0 or len(y_model) == 0:
            continue
        ie = selector(y_exp)
        im = selector(y_model)
        expv = float(y_exp[ie])
        modv = float(y_model[im])
        out[label] = {
            "experimental_kN": expv,
            "model_kN": modv,
            "absolute_error_kN": abs(modv - expv),
            "relative_error_pct": abs(modv - expv) / max(abs(expv), 1.0e-12) * 100.0,
        }
    return out


def run_case(specimen_key: str, fy_case: str, fyh: float,
             input_dir: Path, output_dir: Path,
             max_du_mm: float, max_recursion: int,
             model_variant: str, slip_spring_k: float | None) -> dict:
    spec = SPECIMENS[specimen_key]
    input_path = input_dir / spec["input_csv"]
    if not input_path.exists():
        raise FileNotFoundError(f"Required input CSV not found: {input_path}")

    data = pd.read_csv(input_path, encoding="utf-8-sig")
    required = [
        "displacement_mm", "force_reported_kN",
        "net_horizontal_shear_kN_Ltop0_scenario"
    ]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"{input_path.name} missing required columns: {missing}")

    disp = pd.to_numeric(data["displacement_mm"], errors="coerce").to_numpy(float)
    raw_force = pd.to_numeric(data["force_reported_kN"], errors="coerce").to_numpy(float)
    corrected_force = pd.to_numeric(
        data["net_horizontal_shear_kN_Ltop0_scenario"], errors="coerce"
    ).to_numpy(float)

    valid = np.isfinite(disp) & np.isfinite(raw_force) & np.isfinite(corrected_force)
    if not valid.all():
        raise ValueError(f"{input_path.name}: invalid numeric rows detected; refusing silent deletion.")
    if len(disp) < 10:
        raise ValueError(f"{input_path.name}: too few data rows.")

    case_name = f"{model_variant}_LEHMAN_{specimen_key}_{fy_case}"
    case_dir = output_dir / case_name
    case_dir.mkdir(parents=True, exist_ok=True)

    ground_node, base_node, top_node, props, axial_reaction, axial_error = build_model(
        spec, fyh, slip_spring_k=slip_spring_k
    )

    rows = []
    convergence_failures = 0
    processed = 0
    failure_message = None

    for i, target in enumerate(disp):
        current = float(ops.nodeDisp(top_node, 1))
        delta = float(target - current)
        if abs(delta) > 1.0e-10:
            nsub = max(1, int(math.ceil(abs(delta) / max_du_mm)))
            du = delta / nsub
            success = True
            for _ in range(nsub):
                if not advance_increment(top_node, du, 0, max_recursion):
                    success = False
                    break
            if not success:
                convergence_failures += 1
                failure_message = (
                    f"Nonconvergence at input row {i+1}, target displacement {target:.6g} mm."
                )
                break

        ops.reactions()
        # A1: base_node has fixed Ux/Uy; ground_node is the rotational spring anchor.
        # A0: ground_node == base_node, so the same extraction remains valid.
        base_rx_n = float(ops.nodeReaction(base_node, 1))
        base_ry_n = float(ops.nodeReaction(base_node, 2))
        model_shear_kn = -base_rx_n / 1000.0
        base_vertical_reaction_kn = abs(base_ry_n) / 1000.0
        axial_equilibrium_error_pct = (
            abs(base_vertical_reaction_kn - COMMON["P_kN"]) / COMMON["P_kN"] * 100.0
        )
        base_rotation_rad = float(ops.nodeDisp(base_node, 3))
        base_rotation_disp_mm = base_rotation_rad * float(spec["L_mm"])
        base_support_moment_kNm = float(ops.nodeReaction(ground_node, 3)) / 1.0e6
        lateral_reference_load_factor_n = float(ops.getLoadFactor(2))
        lateral_equilibrium_residual_kN = (
            model_shear_kn - lateral_reference_load_factor_n / 1000.0
        )

        rows.append({
            "point_index": i + 1,
            "target_displacement_mm": float(target),
            "model_top_displacement_mm": float(ops.nodeDisp(top_node, 1)),
            "force_reported_kN": float(raw_force[i]),
            "force_Ltop0_scenario_kN": float(corrected_force[i]),
            "model_base_shear_kN": model_shear_kn,
            "base_vertical_reaction_kN": base_vertical_reaction_kn,
            "axial_equilibrium_error_pct": axial_equilibrium_error_pct,
            "lateral_reference_load_factor_N": lateral_reference_load_factor_n,
            "lateral_equilibrium_residual_kN": lateral_equilibrium_residual_kN,
            "base_interface_rotation_rad": base_rotation_rad,
            "base_rotation_equivalent_top_disp_mm": base_rotation_disp_mm,
            "base_support_moment_kNm": base_support_moment_kNm,
            "residual_vs_raw_kN": model_shear_kn - float(raw_force[i]),
            "residual_vs_Ltop0_scenario_kN": model_shear_kn - float(corrected_force[i]),
            "converged": True,
        })
        processed += 1

    result = pd.DataFrame(rows)
    result_path = case_dir / f"{case_name}_pointwise_comparison.csv"
    result.to_csv(result_path, index=False, encoding="utf-8-sig")

    if processed:
        yraw = result["force_reported_kN"].to_numpy(float)
        ycorr = result["force_Ltop0_scenario_kN"].to_numpy(float)
        ymod = result["model_base_shear_kN"].to_numpy(float)
        x = result["target_displacement_mm"].to_numpy(float)
        raw_metrics = metric_pack(yraw, ymod)
        corr_metrics = metric_pack(ycorr, ymod)
        raw_peaks = peak_pack(yraw, ymod)
        corr_peaks = peak_pack(ycorr, ymod)
        signed_work = float(np.sum(0.5 * (ymod[1:] + ymod[:-1]) * np.diff(x))) if len(x) > 1 else 0.0

        plt.figure(figsize=(10, 7))
        plt.plot(disp, raw_force, color="0.65", linewidth=0.9, label="PEER force reported")
        plt.plot(disp, corrected_force, linewidth=1.0, label="PEER Ltop=0 corrected scenario")
        plt.plot(x, ymod, linewidth=1.0, label=f"OpenSeesPy {model_variant}")
        plt.xlabel("Lateral displacement (mm)")
        plt.ylabel("Lateral force / base shear (kN)")
        plt.title(f"{spec['label']} | {fy_case} | {model_variant} vs PEER")
        plt.grid(True, alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(case_dir / f"{case_name}_hysteresis_comparison.png", dpi=220)
        plt.close()
    else:
        raw_metrics = corr_metrics = raw_peaks = corr_peaks = {}
        signed_work = None

    status = "COMPLETED" if processed == len(disp) else "PARTIAL_NONCONVERGENCE"
    summary = {
        "stage": "A7.7.35",
        "model_variant": model_variant,
        "model_description": (
            "A0: original flexure-only fixed-base baseline"
            if model_variant == "A0"
            else "P2-11A07: flexure plus equivalent base rotational spring; elastic or Hysteretic proxy"
        ),
        "specimen": spec["label"],
        "PEER_record_id": spec["record_id"],
        "spiral_fy_sensitivity_case": fy_case,
        "spiral_fy_MPa": fyh,
        "status": status,
        "support_reaction_extraction": {
            "axial_and_horizontal_reactions": "column_base_node Ux/Uy restraints",
            "rotational_spring_moment": "fixed_ground_node Rz restraint for A1; base node for A0",
            "A1_constraint_method": "direct fix(base_node, Ux=1, Uy=1, Rz=0); no equalDOF MP constraint",
            "equilibrium_guard": "A case is stopped before cyclic loading if axial reaction error exceeds 1%"
        },
        "input_rows": int(len(disp)),
        "processed_rows": int(processed),
        "convergence_failures": int(convergence_failures),
        "failure_message": failure_message,
        "axial_load_target_kN": COMMON["P_kN"],
        "axial_reaction_kN": axial_reaction,
        "axial_reaction_error_pct": axial_error,
        "equivalent_base_spring_Ktheta_Nmm_per_rad": slip_spring_k if not isinstance(slip_spring_k, dict) else None,
        "nonlinear_interface_proxy": slip_spring_k if isinstance(slip_spring_k, dict) else None,
        "section_properties": props,
        "metrics_vs_raw_reported_force": raw_metrics,
        "metrics_vs_Ltop0_scenario_force": corr_metrics,
        "peak_errors_vs_raw": raw_peaks,
        "peak_errors_vs_Ltop0_scenario": corr_peaks,
        "signed_work_kN_mm_not_pure_dissipated_energy": signed_work,
        "limitations": [
            "A1 is a specimen-specific linear equivalent rotational spring calibrated from PEER Tables 3.7/3.8 component percentages and windowed raw force peaks.",
            "A1 is not a bar-by-bar anchorage bond-slip model and does not implement the report's four-transition nonlinear bond-slip law.",
            "A1 does not include cyclic pinching, cyclic degradation, hook action, or explicit anchorage geometry.",
            "The A1 calibration uses the same specimens' response summaries; it is calibration, not independent validation.",
            "Base flexibility may reduce reaction force at a fixed imposed top displacement; peak strength improvement is not assumed.",
            "No explicit shear deformation component; PEER Tables 3.7/3.8 report very small shear fractions for these specimens.",
            "No bar buckling, bar fracture, spiral fracture, or low-cycle fatigue material.",
            "Ltop=0 corrected PEER force is a scenario, not a confirmed measured net shear.",
            "Concrete and steel constitutive curve shape parameters include stated assumptions."
        ],
        "source_input": input_path.name,
    }
    with open(case_dir / f"{case_name}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    ops.wipe()
    return summary


def write_parameter_register(output_dir: Path, calibrations: dict):
    rows = []
    def add(parameter, value, unit, status, source_or_note):
        rows.append({
            "parameter": parameter, "value": value, "unit": unit,
            "status": status, "source_or_note": source_or_note
        })

    add("D", COMMON["D_mm"], "mm", "reported", "PEER SPD records 370/371")
    add("L_815", SPECIMENS["815"]["L_mm"], "mm", "reported", "PEER SPD record 370")
    add("L_1015", SPECIMENS["1015"]["L_mm"], "mm", "reported", "PEER SPD record 371")
    add("P_axial", COMMON["P_kN"], "kN", "reported", "147 kips; PEER SPD and PEER Report §3.2.5")
    add("fc_column", COMMON["fc_MPa"], "MPa", "reported_specific_series_II", "4.9 ksi; PEER Report 1998/01 Table A.9")
    add("ft_column", COMMON["ft_MPa"], "MPa", "reported_specific_series_II", "0.42 ksi; PEER Report 1998/01 Table A.9")
    add("longitudinal_bar_diameter", COMMON["db_long_mm"], "mm", "reported", "No.5 bar; PEER SPD / PEER Report §3.2.3")
    add("longitudinal_bar_count", COMMON["n_long"], "count", "reported", "PEER SPD records 370/371 and Report Appendix Table A.6")
    add("spiral_diameter", COMMON["db_spiral_mm"], "mm", "reported", "1/4 in No.2 spiral; PEER Report §3.2.3 / Appendix Table A.6")
    add("spiral_pitch", COMMON["spiral_pitch_mm"], "mm", "reported", "1-1/4 in; PEER Report §3.2.3 / Appendix Table A.6")
    add("cover_clear", COMMON["cover_clear_mm"], "mm", "reported", "3/4 in clear cover; PEER Report Appendix Table A.5")
    add("fy_long", COMMON["fy_long_MPa"], "MPa", "reported_report_table_actual", "68.4 ksi; PEER Report Table 3.2; SPD summary lists 462 MPa")
    add("fu_long", COMMON["fu_long_MPa"], "MPa", "reported_report_table_actual", "93.3 ksi; PEER Report Table 3.2")
    add("fy_spiral_case_1", SPIRAL_FY_CASES["report_table_actual_96p9ksi"], "MPa", "reported_sensitivity_case", "96.9 ksi; PEER Report Table 3.2 actual yield")
    add("fy_spiral_case_2", SPIRAL_FY_CASES["appendix_spd_88ksi"], "MPa", "reported_sensitivity_case", "88 ksi; PEER Report Appendix A.4.2; PEER SPD lists 606.8 MPa")
    add("Ec", 4700.0 * math.sqrt(COMMON["fc_MPa"]), "MPa", "assumed", "4700*sqrt(fc) estimate; not a direct numeric test value in this imported model")
    add("Es", COMMON["Es_MPa"], "MPa", "assumed", "200 GPa conventional elastic modulus")
    add("Steel02_b", COMMON["steel_b"], "-", "assumed_fixed_for_A735", "Held at 0.010; no re-tuning in A7.7.35")
    add("cover_spalling_strain", COMMON["epsU_cover"], "-", "report_informed_model_parameter", "0.8% cover strain cited as spalling estimate")
    add("Concrete02_lambda", COMMON["concrete_lambda"], "-", "assumed", "Concrete02 unloading parameter")
    add("tension_softening_strain", COMMON["tension_softening_strain"], "-", "assumed_fixed_for_A735", "Held at 0.002; no re-tuning in A7.7.35")
    add("PEER_815_1015_slip_component", "Tables 3.7/3.8", "%", "reported", "Bending/slip/shear component ratios; residual kept as other/error")
    add("A1_base_spring", "Elastic zeroLength rotational spring", "-", "model_assumption", "Equivalent spring; not an explicit bar-by-bar bond-slip model")
    add("A1_spring_calibration", "median Ktheta per specimen", "N*mm/rad", "derived_calibrated", "From PEER reported slip fraction, target displacement and windowed raw force peaks")
    add("A1_cyclic_rule", "elastic/no pinching/no cyclic degradation", "-", "assumed", "Pilot-only simplification; report does not provide a full cyclic spring law for 815/1015")
    add("PEER_4_transition_bond_law", "0.2 / 0.4 / 1.0 mm; 6.2 / 1.4 MPa", "-", "report_derived_not_implemented", "Four-transition envelope based on Column 415 bond-slip observations; Figure 4.12 shows predicted Series II force-slip responses")
    add("anchor_embedment", "21.5 in ≈ 34 db; 90° hook 12.5 db", "-", "reported_geometry", "PEER Report §3.2.2–3.2.3; hook geometry not explicitly represented in A1")
    add("Pdelta_Ltop", COMMON["Pdelta_Ltop_mm_scenario"], "mm", "scenario_only", "A7.7.28 Ltop=0 scenario; not explicit in PEER record")

    for key, info in calibrations.items():
        add(f"Ktheta_A1_{key}", info["Ktheta_Nmm_per_rad"], "N*mm/rad", "derived_calibrated", info["note"])
    pd.DataFrame(rows).to_csv(output_dir / "A7_7_35_parameter_register.csv", index=False, encoding="utf-8-sig")


def _resolve_cli_path(raw_path: str | None, script_dir: Path) -> Path | None:
    """Resolve relative CLI paths from the script location, never from an arbitrary CWD."""
    if raw_path is None:
        return None
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = script_dir / candidate
    return candidate.resolve()


def _locate_default_input_dir(script_dir: Path) -> Path:
    """Find the bundled PEER inputs even if the script is launched from another CWD."""
    candidates = [
        script_dir / "inputs",
        script_dir / "A7_7_29_PEER_OpenSeesPy_3_8" / "inputs",
        script_dir.parent / "A7_7_29_PEER_OpenSeesPy_3_8" / "inputs",
    ]
    required = [SPECIMENS[k]["input_csv"] for k in ("815", "1015")]
    checked = []
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in checked:
            continue
        checked.append(candidate)
        if all((candidate / name).is_file() for name in required):
            return candidate
    details = "\n".join(
        f"  - {candidate} (missing: {', '.join(name for name in required if not (candidate / name).is_file())})"
        for candidate in checked
    )
    raise SystemExit(
        "Could not locate the bundled PEER input CSV files. Checked:\n"
        f"{details}\n"
        "Put the two CSV files in an 'inputs' folder beside this script, or pass "
        "--input-dir with the full path to the folder containing both CSV files."
    )


def main():
    script_dir = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(
        description="A7.7.35 PEER Lehman 815/1015 A0/A1 equivalent base-slip spring pilot"
    )
    ap.add_argument(
        "--input-dir", default=None,
        help="Folder containing the two PEER CSVs; relative paths are resolved from this script."
    )
    ap.add_argument(
        "--out-dir", default=None,
        help="Output folder; by default outputs_A7_7_35 is created beside the resolved inputs folder."
    )
    ap.add_argument("--specimens", nargs="+", default=["815", "1015"], choices=["815", "1015"])
    ap.add_argument("--variants", nargs="+", default=["A0", "A1"], choices=["A0", "A1"])
    ap.add_argument("--max-du-mm", type=float, default=MAX_DU_MM_DEFAULT)
    ap.add_argument("--max-recursion", type=int, default=MAX_RECURSION_DEFAULT)
    args = ap.parse_args()

    input_dir = _resolve_cli_path(args.input_dir, script_dir)
    if input_dir is None:
        input_dir = _locate_default_input_dir(script_dir)

    required_inputs = [SPECIMENS[k]["input_csv"] for k in args.specimens]
    missing_inputs = [name for name in required_inputs if not (input_dir / name).is_file()]
    if missing_inputs:
        raise SystemExit(
            f"Input directory is incorrect or incomplete; resolved input directory: {input_dir}; "
            f"missing required CSV files: {', '.join(missing_inputs)}"
        )

    output_dir = _resolve_cli_path(args.out_dir, script_dir)
    if output_dir is None:
        output_dir = input_dir.parent / "outputs_A7_7_35"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Calibrate the A1 equivalent rotational spring once per specimen.
    calibrations = {}
    calibration_rows = []
    for specimen_key in args.specimens:
        k_theta, detail_rows = estimate_slip_spring_k(input_dir, specimen_key)
        calibrations[specimen_key] = {
            "Ktheta_Nmm_per_rad": k_theta,
            "note": "Median of five specimen-specific Ktheta estimates derived from PEER Table 3.7/3.8 ratios and raw force peaks."
        }
        calibration_rows.extend(detail_rows)

    pd.DataFrame(calibration_rows).to_csv(
        output_dir / "A7_7_35_slip_spring_calibration.csv",
        index=False, encoding="utf-8-sig"
    )
    write_parameter_register(output_dir, calibrations)

    try:
        ops_version = str(ops.version())
    except Exception:
        ops_version = "unknown"

    print("=" * 78)
    print("A7.7.35 PEER LEHMAN 815 / 1015 - A0 vs A1 BASE-SLIP PILOT")
    print("=" * 78)
    print(f"OpenSees version : {ops_version}")
    if not ops_version.startswith("3.8"):
        print("WARNING: this script was prepared for OpenSeesPy 3.8.0; verify the active environment.")
    print(f"Script directory: {script_dir}")
    print(f"Input directory  : {input_dir}")
    print(f"Output directory : {output_dir}")
    print(f"Specimens        : {', '.join(args.specimens)}")
    print(f"Variants         : {', '.join(args.variants)}")
    for key, info in calibrations.items():
        print(f"A1 Ktheta {key}: {info['Ktheta_Nmm_per_rad']:.6e} N*mm/rad")
    print("-" * 78)
    print("A0 = original fixed-base flexure-only model")
    print("A1 = A0 plus linear equivalent base rotational spring")
    print("A1 spring is calibration-only; it is not a direct bar-level bond-slip law.")

    all_summaries = []
    for variant in args.variants:
        for specimen_key in args.specimens:
            for fy_case, fyh in SPIRAL_FY_CASES.items():
                spring_k = None if variant == "A0" else calibrations[specimen_key]["Ktheta_Nmm_per_rad"]
                print(
                    f"Running {variant} | specimen {specimen_key} | "
                    f"spiral Fy case {fy_case} | Ktheta={spring_k}"
                )
                summary = run_case(
                    specimen_key=specimen_key,
                    fy_case=fy_case,
                    fyh=fyh,
                    input_dir=input_dir,
                    output_dir=output_dir,
                    max_du_mm=args.max_du_mm,
                    max_recursion=args.max_recursion,
                    model_variant=variant,
                    slip_spring_k=spring_k,
                )
                all_summaries.append(summary)
                print(
                    f"Status={summary['status']} | "
                    f"processed={summary['processed_rows']}/{summary['input_rows']} | "
                    f"axial reaction error={summary['axial_reaction_error_pct']:.4f}%"
                )

    summary_json = output_dir / "A7_7_35_run_summary.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, ensure_ascii=False, indent=2)

    flat_rows = []
    for s in all_summaries:
        raw = s.get("metrics_vs_raw_reported_force", {})
        corr = s.get("metrics_vs_Ltop0_scenario_force", {})
        pos_peak = s.get("peak_errors_vs_raw", {}).get("positive_peak", {})
        neg_peak = s.get("peak_errors_vs_raw", {}).get("negative_peak", {})
        flat_rows.append({
            "model_variant": s["model_variant"],
            "specimen": s["specimen"],
            "spiral_fy_sensitivity_case": s["spiral_fy_sensitivity_case"],
            "status": s["status"],
            "input_rows": s["input_rows"],
            "processed_rows": s["processed_rows"],
            "convergence_failures": s["convergence_failures"],
            "axial_reaction_error_pct": s["axial_reaction_error_pct"],
            "Ktheta_Nmm_per_rad": s["equivalent_base_spring_Ktheta_Nmm_per_rad"],
            "RMSE_vs_raw_kN": raw.get("RMSE_kN"),
            "R2_vs_raw": raw.get("R2"),
            "RMSE_vs_Ltop0_scenario_kN": corr.get("RMSE_kN"),
            "positive_peak_relative_error_pct": pos_peak.get("relative_error_pct"),
            "negative_peak_relative_error_pct": neg_peak.get("relative_error_pct"),
        })
    pd.DataFrame(flat_rows).to_csv(
        output_dir / "A7_7_35_model_comparison_summary.csv",
        index=False, encoding="utf-8-sig"
    )

    print("=" * 78)
    print(f"A7.7.35 finished | completed cases={len(all_summaries)}")
    print(f"Results: {output_dir}")
    print("Check A7_7_35_model_comparison_summary.csv, calibration CSV, and each case's pointwise CSV.")
    print("A completed case means all input points converged; it does not by itself establish model validity.")


if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()
