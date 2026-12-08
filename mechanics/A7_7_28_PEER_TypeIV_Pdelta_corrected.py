#!/usr/bin/env python3
# A7.7.28 PEER Type IV P-Delta correction (same-elevation Ltop=0 scenario)
# Source: PEER Structural Performance Database User's Manual, Section 3.3,
# Type IV, Equations 3.4-3.6.
# The numerical formula used in the earlier A7.7.28 script was Type IV.
# The earlier "Type III" label was incorrect; Type III uses a different
# additive correction (Eq. 3.3). This corrected file changes the classification
# and documentation, not the mathematical formula or previously generated values.
#
# L_top is the distance from the elevation of lateral-force application to the
# elevation of vertical/gravity-load application. PEER records 370/371 list
# L_bottom=450 mm and P-D code 3 ("P Ram rotation decreases V"), but do not
# display a numerical L_top field. PEER Report 1998/01 §3.2.5 states both axial
# and lateral loads were applied at the top of the column. Thus L_top=0 is a
# same-elevation geometry interpretation supported by the report, but it remains
# a derived input rather than an explicit numerical field on the record page.
#
# Keep raw load-cell force and corrected Type IV force in separate columns.
# Do not relabel the corrected column as directly measured.

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

def process_one(input_path, output_path, L_meas_mm, L_bottom_mm, P_kN, L_top_mm=0.0):
    raw = pd.read_csv(input_path, sep=r"\s+", skiprows=2, header=None, engine="python")
    if raw.shape[1] != 2:
        raise ValueError(f"{input_path}: expected 2 numeric columns, got {raw.shape[1]}")
    raw.columns = ["displacement_mm", "force_reported_kN"]
    d = raw["displacement_mm"].to_numpy(dtype=float)
    frep = raw["force_reported_kN"].to_numpy(dtype=float)

    # PEER SPD Manual §3.3, Type IV, Eq. 3.4-3.6
    alpha = np.arctan(
        d * (L_meas_mm + L_top_mm) /
        (L_meas_mm * (L_meas_mm + L_bottom_mm + L_top_mm))
    )
    ph = P_kN * np.sin(alpha)
    fh = frep - ph

    raw["drift_pct"] = d / L_meas_mm * 100.0
    raw["alpha_rad_TypeIV"] = alpha
    raw["alpha_deg_TypeIV"] = np.degrees(alpha)
    raw["P_horizontal_kN_TypeIV"] = ph
    raw["net_horizontal_shear_kN_TypeIV_Ltop_scenario"] = fh
    raw["correction_status"] = (
        "TYPE_IV; LTOP_ZERO_SAME_ELEVATION_GEOMETRY_INTERPRETATION; "
        "LTOP_NOT_EXPLICIT_NUMERIC_FIELD_ON_RECORD"
    )
    raw.to_csv(output_path, index=False, encoding="utf-8-sig")
    return len(raw), float(np.max(np.abs(ph))), float(np.max(fh)), float(np.min(fh))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", default="raw_sources")
    ap.add_argument("--output-dir", default="rerun_outputs")
    ap.add_argument("--L-top-mm", type=float, default=0.0,
                    help="Type IV geometry input; 0 means same-elevation interpretation.")
    args = ap.parse_args()
    src = Path(args.source_dir)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    specs = [
        ("815", 4876.8, 450.0, 653.86, "Lehman_815_leh815.txt"),
        ("1015", 6096.0, 450.0, 653.86, "Lehman_1015_leh1015.txt"),
    ]
    summary=[]
    for name,L,Lb,P,file in specs:
        n,phmax,fhmax,fhmin=process_one(
            src/file, out/f"Lehman_{name}_TypeIV_corrected_scenario.csv",
            L,Lb,P,args.L_top_mm
        )
        summary.append({
            "specimen":name,"points":n,"L_meas_mm":L,"L_bottom_mm":Lb,
            "L_top_mm_geometry_input":args.L_top_mm,"P_kN":P,
            "max_abs_P_H_kN":phmax,"scenario_FH_max_kN":fhmax,
            "scenario_FH_min_kN":fhmin,
            "classification":"PEER_TYPE_IV",
            "Ltop_status":"same-elevation interpretation; not explicit numeric field on PEER record page"
        })
    pd.DataFrame(summary).to_csv(
        out/"PEER_TypeIV_Pdelta_scenario_summary.csv",index=False,encoding="utf-8-sig"
    )
    print(pd.DataFrame(summary).to_string(index=False))
    print("\nNOTE: keep measured force and Type IV corrected scenario separate.")

if __name__ == "__main__":
    main()
