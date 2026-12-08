# -*- coding: utf-8 -*-
"""Postprocess pointwise 3-grid GCI from P2-11A-04 actual OpenSees outputs."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

EXPECTED = {"815": [4, 8, 16], "1015": [5, 10, 20]}
FS = 1.25
EPS = 1.0e-10

def metrics(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    m = np.isfinite(y) & np.isfinite(p)
    y = y[m]; p = p[m]
    if len(y) == 0:
        return {"n": 0}
    e = p-y
    sst = float(np.sum((y-y.mean())**2))
    return {
        "n": int(len(y)),
        "MAE_kN": float(np.mean(np.abs(e))),
        "RMSE_kN": float(np.sqrt(np.mean(e**2))),
        "R2": float(1.0-np.sum(e**2)/sst) if sst > 0 else None,
        "mean_bias_kN": float(np.mean(e)),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "outputs_P2-11A04"))
    args = ap.parse_args()
    root = Path(args.out_dir).resolve()
    files = list(root.rglob("*_pointwise_comparison.csv"))
    if not files:
        raise SystemExit(f"No pointwise comparison files found under {root}. Run mesh study first.")

    frames = []
    for f in files:
        d = pd.read_csv(f, encoding="utf-8-sig")
        needed = {"specimen","fy_case","mesh_n_ele","point_index","target_displacement_mm",
                  "force_reported_kN","force_Ltop0_scenario_kN","model_base_shear_kN",
                  "axial_equilibrium_error_pct","lateral_equilibrium_residual_kN"}
        if not needed.issubset(d.columns):
            continue
        frames.append(d)
    if not frames:
        raise SystemExit("Pointwise files found, but none contains required mesh metadata columns.")

    all_rows = []
    summary_rows = []
    mesh_metric_rows = []
    plot_dir = root / "P2-11A04_postprocess"
    plot_dir.mkdir(exist_ok=True)

    all_df = pd.concat(frames, ignore_index=True)
    for (specimen, fy_case), group in all_df.groupby(["specimen","fy_case"]):
        mesh_counts = EXPECTED[str(specimen)]
        by_mesh = {}
        for n in mesh_counts:
            q = group[group["mesh_n_ele"] == n].copy()
            if len(q):
                q = q.sort_values("point_index").drop_duplicates("point_index", keep="last")
                by_mesh[n] = q

        if not all(n in by_mesh for n in mesh_counts):
            summary_rows.append({
                "specimen": specimen, "fy_case": fy_case, "status": "INCOMPLETE_MESH_SET",
                "available_meshes": ",".join(str(n) for n in sorted(by_mesh)),
                "expected_meshes": ",".join(map(str, mesh_counts))
            })
            continue

        nc, nm, nf = mesh_counts
        def slim(n, tag):
            q = by_mesh[n][[
                "point_index","target_displacement_mm","force_reported_kN",
                "force_Ltop0_scenario_kN","model_base_shear_kN",
                "axial_equilibrium_error_pct","lateral_equilibrium_residual_kN"
            ]].copy()
            q = q.rename(columns={
                "target_displacement_mm": f"u_{tag}",
                "force_reported_kN": f"raw_{tag}",
                "force_Ltop0_scenario_kN": f"scenario_{tag}",
                "model_base_shear_kN": f"F_{tag}",
                "axial_equilibrium_error_pct": f"axial_err_{tag}",
                "lateral_equilibrium_residual_kN": f"lateral_resid_{tag}",
            })
            return q

        a = slim(nc, "coarse")
        b = slim(nm, "middle")
        c = slim(nf, "fine")
        merged = a.merge(b, on="point_index", how="outer").merge(c, on="point_index", how="outer")
        merged["specimen"] = specimen
        merged["fy_case"] = fy_case
        merged["n_coarse"] = nc; merged["n_middle"] = nm; merged["n_fine"] = nf
        merged["u_match"] = (
            np.isfinite(merged["u_coarse"]) & np.isfinite(merged["u_middle"]) & np.isfinite(merged["u_fine"]) &
            (np.abs(merged["u_coarse"]-merged["u_middle"]) <= 1e-8) &
            (np.abs(merged["u_middle"]-merged["u_fine"]) <= 1e-8)
        )
        merged["raw_match"] = (
            np.isfinite(merged["raw_coarse"]) & np.isfinite(merged["raw_middle"]) & np.isfinite(merged["raw_fine"]) &
            (np.abs(merged["raw_coarse"]-merged["raw_middle"]) <= 1e-8) &
            (np.abs(merged["raw_middle"]-merged["raw_fine"]) <= 1e-8)
        )
        merged["equilibrium_pass"] = (
            (merged[["axial_err_coarse","axial_err_middle","axial_err_fine"]].max(axis=1) <= 1.0) &
            (merged[["lateral_resid_coarse","lateral_resid_middle","lateral_resid_fine"]].abs().max(axis=1) <= 1e-3)
        )
        d32 = merged["F_middle"] - merged["F_coarse"]
        d21 = merged["F_fine"] - merged["F_middle"]
        merged["delta_8_4_kN"] = d32
        merged["delta_16_8_kN"] = d21
        finite = np.isfinite(merged[["F_coarse","F_middle","F_fine"]]).all(axis=1)
        same_sign = (d32*d21 > 0)
        decreasing = (np.abs(d21) < np.abs(d32))
        safe_den = (np.abs(d21) > 1e-12) & (np.abs(d32) > 1e-12)
        ratio = np.where(safe_den, np.abs(d32/d21), np.nan)
        p = np.where(ratio > 0, np.log(ratio)/np.log(2.0), np.nan)
        merged["apparent_order_p"] = p
        merged["monotonic_sequence"] = same_sign
        merged["error_decreasing"] = decreasing
        nonzero_ref = (np.abs(merged["F_fine"]) > 1e-6) & (np.abs(merged["F_middle"]) > 1e-6)
        merged["formal_GCI_valid"] = (
            finite & merged["u_match"] & merged["raw_match"] & merged["equilibrium_pass"] &
            same_sign & decreasing & safe_den & (p >= 1.0) & nonzero_ref
        )
        merged["GCI_fine_middle_pct"] = np.where(
            merged["formal_GCI_valid"],
            FS*np.abs(d21/merged["F_fine"])/(2.0**p-1.0)*100.0, np.nan
        )
        merged["GCI_middle_coarse_pct"] = np.where(
            merged["formal_GCI_valid"],
            FS*np.abs(d32/merged["F_middle"])/(2.0**p-1.0)*100.0, np.nan
        )
        def reason(row):
            if not (np.isfinite(row["F_coarse"]) and np.isfinite(row["F_middle"]) and np.isfinite(row["F_fine"])):
                return "MISSING_MESH_STATE"
            if not row["u_match"]: return "DISPLACEMENT_MISMATCH"
            if not row["raw_match"]: return "RAW_INPUT_MISMATCH"
            if not row["equilibrium_pass"]: return "EQUILIBRIUM_CHECK_FAIL"
            if abs(row["F_fine"]) <= 1e-6 or abs(row["F_middle"]) <= 1e-6: return "REFERENCE_FORCE_NEAR_ZERO"
            if not row["monotonic_sequence"]: return "NONMONOTONIC_GRID_SEQUENCE"
            if not row["error_decreasing"]: return "FINE_GRID_ERROR_NOT_DECREASING"
            if not np.isfinite(row["apparent_order_p"]): return "APPARENT_ORDER_UNDEFINED"
            if row["apparent_order_p"] < 1.0: return "APPARENT_ORDER_BELOW_ONE"
            return "VALID"
        merged["GCI_status"] = merged.apply(reason, axis=1)
        merged["abs_target_displacement_mm"] = np.abs(merged["u_fine"])
        out_csv = plot_dir / f"P2-11A04_{specimen}_{fy_case}_pointwise_GCI.csv"
        merged.to_csv(out_csv, index=False, encoding="utf-8-sig")
        all_rows.append(merged)

        valid = merged[merged["formal_GCI_valid"]]
        summary_rows.append({
            "specimen": specimen,
            "fy_case": fy_case,
            "status": "PARTIAL_POINTWISE_GCI" if len(valid) < len(merged) else "ALL_STATES_POINTWISE_GCI",
            "input_states_union": int(len(merged)),
            "valid_GCI_states": int(len(valid)),
            "valid_fraction_pct": float(len(valid)/len(merged)*100.0) if len(merged) else np.nan,
            "p_min": float(valid["apparent_order_p"].min()) if len(valid) else np.nan,
            "p_median": float(valid["apparent_order_p"].median()) if len(valid) else np.nan,
            "p_max": float(valid["apparent_order_p"].max()) if len(valid) else np.nan,
            "GCI_fine_middle_min_pct": float(valid["GCI_fine_middle_pct"].min()) if len(valid) else np.nan,
            "GCI_fine_middle_median_pct": float(valid["GCI_fine_middle_pct"].median()) if len(valid) else np.nan,
            "GCI_fine_middle_max_pct": float(valid["GCI_fine_middle_pct"].max()) if len(valid) else np.nan,
            "invalid_nonmonotonic": int((merged["GCI_status"]=="NONMONOTONIC_GRID_SEQUENCE").sum()),
            "invalid_equilibrium": int((merged["GCI_status"]=="EQUILIBRIUM_CHECK_FAIL").sum()),
            "invalid_p_below_1": int((merged["GCI_status"]=="APPARENT_ORDER_BELOW_ONE").sum()),
        })

        for n in mesh_counts:
            q = by_mesh[n]
            mesh_metric_rows.append({
                "specimen": specimen, "fy_case": fy_case, "mesh_n_ele": n,
                "mesh_label": f"{n}E",
                "element_length_mm": float(q["element_length_mm"].iloc[0]),
                **metrics(q["force_reported_kN"], q["model_base_shear_kN"])
            })

        # Force-path overlay.
        fig, ax = plt.subplots(figsize=(9, 5.8))
        for n in mesh_counts:
            q = by_mesh[n]
            ax.plot(q["target_displacement_mm"], q["model_base_shear_kN"],
                    linewidth=0.9, label=f"{n}E")
        ref = by_mesh[nf]
        ax.plot(ref["target_displacement_mm"], ref["force_reported_kN"],
                color="black", linewidth=0.7, alpha=0.55, label="PEER reported force")
        ax.set_xlabel("Lateral displacement (mm)")
        ax.set_ylabel("Lateral force / base shear (kN)")
        ax.set_title(f"Column {specimen} — A0 mesh replay ({fy_case})")
        ax.grid(True, alpha=0.25); ax.legend()
        fig.tight_layout()
        fig.savefig(plot_dir / f"P2-11A04_{specimen}_{fy_case}_mesh_force_overlay.png", dpi=200)
        plt.close(fig)

        # GCI scatter, only formal states.
        fig, ax = plt.subplots(figsize=(8.5, 5.5))
        if len(valid):
            ax.scatter(valid["abs_target_displacement_mm"], valid["GCI_fine_middle_pct"], s=10)
        ax.set_xlabel("|Target displacement| (mm)")
        ax.set_ylabel("GCI fine/middle (%)")
        ax.set_title(f"Column {specimen} — valid pointwise GCI ({fy_case})")
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(plot_dir / f"P2-11A04_{specimen}_{fy_case}_GCI.png", dpi=200)
        plt.close(fig)

    if all_rows:
        pd.concat(all_rows, ignore_index=True).to_csv(
            plot_dir / "P2-11A04_all_pointwise_GCI.csv", index=False, encoding="utf-8-sig"
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(plot_dir / "P2-11A04_GCI_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(mesh_metric_rows).to_csv(
        plot_dir / "P2-11A04_mesh_vs_raw_metrics.csv", index=False, encoding="utf-8-sig"
    )
    with open(plot_dir / "P2-11A04_postprocess_status.json", "w", encoding="utf-8") as f:
        json.dump({
            "stage": "P2-11A-04",
            "postprocessing": "pointwise three-grid GCI",
            "grid_ratio": 2.0,
            "safety_factor": FS,
            "formal_conditions": [
                "same target displacement and same raw test input row",
                "three mesh solutions present",
                "axial equilibrium error <= 1%",
                "lateral equilibrium residual <= 1e-3 kN",
                "successive grid differences have same sign",
                "fine-grid difference is smaller than middle/coarse difference",
                "apparent order p >= 1",
                "reference forces are not near zero"
            ],
            "warning": "Partial pointwise GCI is not equivalent to full-path mesh objectivity."
        }, f, ensure_ascii=False, indent=2)
    print(summary_df.to_string(index=False))
    print(f"\nPostprocessed outputs: {plot_dir}")

if __name__ == "__main__":
    main()
