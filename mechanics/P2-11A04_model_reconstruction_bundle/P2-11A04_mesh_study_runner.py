# -*- coding: utf-8 -*-
"""
P2-11A-04: Three-mesh replay for PEER Lehman Columns 815 and 1015.

This runner reuses the archived A7.7.35 A0 fixed-base model without changing
its material assumptions. It runs:
  815: 4E / 8E / 16E (element lengths 4 ft / 2 ft / 1 ft)
  1015: 5E / 10E / 20E (element lengths 4 ft / 2 ft / 1 ft)
Each element uses 5 Lobatto integration points.

Only A0 is run here. A1 equivalent rotational spring is specimen-specific
calibration from the same test summaries and is not independent validation.

The script writes actual OpenSees results only when executed in a Python
environment with OpenSeesPy 3.8.0 and the bundled input CSVs.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import pandas as pd

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "A7_7_35_PATCH01_support_reaction_fix.py"
DEFAULT_INPUT = HERE / "inputs"

def load_model_module():
    spec = importlib.util.spec_from_file_location("a735_peer_model", MODEL_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load model source: {MODEL_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

def main():
    mod = load_model_module()
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default=str(DEFAULT_INPUT))
    ap.add_argument("--out-dir", default=str(HERE / "outputs_P2-11A04"))
    ap.add_argument("--specimens", nargs="+", choices=["815", "1015"], default=["815", "1015"])
    ap.add_argument(
        "--fy-cases", nargs="+",
        choices=list(mod.SPIRAL_FY_CASES.keys()),
        default=["report_table_actual_96p9ksi"]
    )
    ap.add_argument("--max-du-mm", type=float, default=2.0)
    ap.add_argument("--max-recursion", type=int, default=7)
    args = ap.parse_args()

    input_dir = Path(args.input_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    expected_meshes = {
        "815": [("4E", 4), ("8E", 8), ("16E", 16)],
        "1015": [("5E", 5), ("10E", 10), ("20E", 20)],
    }

    manifest = []
    try:
        version = str(mod.ops.version())
    except Exception:
        version = "unknown"
    print(f"OpenSees version: {version}")
    if not version.startswith("3.8.0"):
        print("WARNING: this package targets OpenSeesPy/OpenSees 3.8.0; verify version before interpreting results.")

    for specimen in args.specimens:
        spec_info = mod.SPECIMENS[specimen]
        original_n_ele = int(spec_info["n_ele"])
        L = float(spec_info["L_mm"])
        for fy_case in args.fy_cases:
            fyh = float(mod.SPIRAL_FY_CASES[fy_case])
            for mesh_label, n_ele in expected_meshes[specimen]:
                spec_info["n_ele"] = n_ele
                mesh_root = out_dir / specimen / mesh_label / fy_case
                mesh_root.mkdir(parents=True, exist_ok=True)
                print(f"\nRUN A0 | Column {specimen} | {mesh_label} | {fy_case}")
                row = {
                    "specimen": specimen,
                    "fy_case": fy_case,
                    "mesh_label": mesh_label,
                    "n_ele": n_ele,
                    "element_length_mm": L / n_ele,
                    "integration_points_per_element": 5,
                    "OpenSees_version": version,
                    "status": "NOT_STARTED",
                    "processed_rows": 0,
                    "input_rows": None,
                    "error": None,
                }
                try:
                    summary = mod.run_case(
                        specimen_key=specimen,
                        fy_case=fy_case,
                        fyh=fyh,
                        input_dir=input_dir,
                        output_dir=mesh_root,
                        max_du_mm=args.max_du_mm,
                        max_recursion=args.max_recursion,
                        model_variant="A0",
                        slip_spring_k=None,
                    )
                    case_name = f"A0_LEHMAN_{specimen}_{fy_case}"
                    case_dir = mesh_root / case_name
                    pointwise = case_dir / f"{case_name}_pointwise_comparison.csv"
                    if pointwise.exists():
                        df = pd.read_csv(pointwise, encoding="utf-8-sig")
                        df["specimen"] = specimen
                        df["fy_case"] = fy_case
                        df["mesh_label"] = mesh_label
                        df["mesh_n_ele"] = n_ele
                        df["element_length_mm"] = L / n_ele
                        df["integration_points_per_element"] = 5
                        df.to_csv(pointwise, index=False, encoding="utf-8-sig")
                        row["processed_rows"] = int(len(df))
                    row["input_rows"] = int(summary.get("input_rows", 0))
                    row["status"] = summary.get("status", "UNKNOWN")
                    row["convergence_failures"] = int(summary.get("convergence_failures", 0))
                    row["axial_reaction_error_pct"] = summary.get("axial_reaction_error_pct")
                    row["RMSE_vs_raw_kN"] = summary.get("metrics_vs_raw_reported_force", {}).get("RMSE_kN")
                    row["R2_vs_raw"] = summary.get("metrics_vs_raw_reported_force", {}).get("R2")
                    summary.update({
                        "mesh_label": mesh_label,
                        "mesh_n_ele": n_ele,
                        "element_length_mm": L / n_ele,
                        "integration_points_per_element": 5,
                        "mesh_sequence": expected_meshes[specimen],
                        "mesh_study_role": "coarse/middle/fine replay; A0 fixed-base only",
                    })
                    with open(case_dir / f"{case_name}_mesh_summary.json", "w", encoding="utf-8") as f:
                        json.dump(summary, f, ensure_ascii=False, indent=2)
                except Exception as exc:
                    row["status"] = "FAILED_EXCEPTION"
                    row["error"] = repr(exc)
                    try:
                        mod.ops.wipe()
                    except Exception:
                        pass
                    print(f"FAILED: {exc}")
                manifest.append(row)
        spec_info["n_ele"] = original_n_ele

    manifest_df = pd.DataFrame(manifest)
    manifest_df.to_csv(out_dir / "P2-11A04_mesh_run_manifest.csv", index=False, encoding="utf-8-sig")
    with open(out_dir / "P2-11A04_mesh_run_manifest.json", "w", encoding="utf-8") as f:
        json.dump({
            "stage": "P2-11A-04",
            "OpenSees_version": version,
            "model": "A7.7.35 A0 fixed-base baseline",
            "mesh_sequences": expected_meshes,
            "integration_points_per_element": 5,
            "max_du_mm": args.max_du_mm,
            "fy_cases": args.fy_cases,
            "runs": manifest,
            "note": "This manifest is produced by actual local execution; do not hand-edit statuses."
        }, f, ensure_ascii=False, indent=2)
    print("\nMesh study runs complete. Next run P2-11A04_postprocess_gci.py.")
    print(manifest_df.to_string(index=False))

if __name__ == "__main__":
    main()
