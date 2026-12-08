# -*- coding: utf-8 -*-
"""
P2-11A-05: corrected GCI screening and PEER force-definition audit.
Input: outputs_P2-11A04.zip produced by the user's OpenSeesPy 3.8.0 run.
This script does not rerun finite-element models; it audits existing actual outputs.
"""
from pathlib import Path
import argparse, zipfile, re, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FORCE_FLOOR_FRACTION = 0.05
APPARENT_ORDER_DIAGNOSTIC_MAX = 4.0

def specimen_from_name(name):
    m = re.search(r'_(815|1015)_report_table_actual_96p9ksi_pointwise_GCI\.csv$', name)
    return m.group(1) if m else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-zip", default="outputs_P2-11A04.zip")
    ap.add_argument("--out-dir", default="P2-11A05_outputs")
    ap.add_argument("--force-floor-fraction", type=float, default=FORCE_FLOOR_FRACTION)
    ap.add_argument("--diagnostic-p-max", type=float, default=APPARENT_ORDER_DIAGNOSTIC_MAX)
    args = ap.parse_args()
    src = Path(args.results_zip)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        raise FileNotFoundError(f"Cannot find {src}")
    all_rows=[]; summary=[]
    with zipfile.ZipFile(src) as z:
        names=[n for n in z.namelist() if n.endswith("_pointwise_GCI.csv")]
        for name in names:
            specimen=specimen_from_name(name)
            if specimen not in ("815","1015"):
                continue
            d=pd.read_csv(z.open(name))
            required={"F_coarse","F_middle","F_fine","formal_GCI_valid",
                      "apparent_order_p","GCI_fine_middle_pct","GCI_status",
                      "u_match","raw_match","equilibrium_pass"}
            missing=required-set(d.columns)
            if missing:
                raise ValueError(f"{name} missing columns: {sorted(missing)}")
            peak=float(d["F_fine"].abs().max())
            floor=args.force_floor_fraction*peak
            original=d["formal_GCI_valid"].astype(bool)
            near=d["F_fine"].abs()<floor
            screened=original & ~near
            p=pd.to_numeric(d["apparent_order_p"],errors="coerce")
            highp=screened & (p>args.diagnostic_p_max)
            stable=screened & (p>=1.0) & (p<=args.diagnostic_p_max)

            d["peak_abs_fine_force_kN"]=peak
            d["near_zero_force_floor_kN"]=floor
            d["near_zero_reference_force"]=near
            d["formal_GCI_valid_original"]=original
            d["formal_GCI_valid_after_force_floor"]=screened
            d["high_apparent_order_review_p_gt_limit"]=highp
            d["diagnostic_stable_order_p_1_to_limit"]=stable
            d["abs_delta_fine_middle_kN"]=(d["F_fine"]-d["F_middle"]).abs()
            d["abs_delta_coarse_middle_kN"]=(d["F_middle"]-d["F_coarse"]).abs()
            d["fine_middle_delta_pct_peak"]=d["abs_delta_fine_middle_kN"]/peak*100.0
            d["screened_GCI_fine_middle_pct"]=np.where(screened,d["GCI_fine_middle_pct"],np.nan)

            def status(row):
                if not bool(row["formal_GCI_valid_original"]):
                    return "ORIGINAL_FORMAL_GCI_INVALID"
                if bool(row["near_zero_reference_force"]):
                    return "NEAR_ZERO_REFERENCE_FORCE"
                if bool(row["high_apparent_order_review_p_gt_limit"]):
                    return "HIGH_APPARENT_ORDER_REVIEW"
                return "SCREENED_GCI_VALID_AND_DIAGNOSTIC_ORDER_OK"
            d["P2_11A05_status"]=d.apply(status,axis=1)

            summary.append({
                "specimen":specimen,
                "total_states":len(d),
                "original_formal_GCI_valid":int(original.sum()),
                "near_zero_states_all":int(near.sum()),
                "original_valid_rejected_by_force_floor":int((original & near).sum()),
                "formal_GCI_valid_after_force_floor":int(screened.sum()),
                "formal_GCI_valid_after_force_floor_pct_all":float(screened.mean()*100),
                "high_apparent_order_p_gt_limit":int(highp.sum()),
                "diagnostic_stable_order_states":int(stable.sum()),
                "diagnostic_stable_order_pct_all":float(stable.mean()*100),
                "force_floor_fraction_of_peak":args.force_floor_fraction,
                "force_floor_kN":floor,
                "GCI_screened_median_pct":float(d.loc[stable,"GCI_fine_middle_pct"].median()) if stable.any() else None,
                "GCI_screened_p95_pct":float(d.loc[stable,"GCI_fine_middle_pct"].quantile(.95)) if stable.any() else None,
                "GCI_screened_max_pct":float(d.loc[stable,"GCI_fine_middle_pct"].max()) if stable.any() else None,
                "fine_middle_abs_delta_median_kN":float(d["abs_delta_fine_middle_kN"].median()),
                "fine_middle_abs_delta_p95_kN":float(d["abs_delta_fine_middle_kN"].quantile(.95)),
                "fine_middle_abs_delta_max_kN":float(d["abs_delta_fine_middle_kN"].max()),
                "fine_middle_abs_delta_p95_pct_peak":float(d["fine_middle_delta_pct_peak"].quantile(.95)),
                "note":"5% force floor and p<=4 are declared audit screens, not universal code/standard thresholds."
            })
            csvout=out/f"P2-11A05_{specimen}_corrected_GCI_audit.csv"
            d.to_csv(csvout,index=False,encoding="utf-8-sig")
            all_rows.append(d)

            fig,ax=plt.subplots(figsize=(8.5,5.5))
            q=d[d["diagnostic_stable_order_p_1_to_limit"]]
            ax.scatter(q["abs_target_displacement_mm"],q["GCI_fine_middle_pct"],s=8)
            ax.set_xlabel("|Target displacement| (mm)")
            ax.set_ylabel("Fine/middle GCI (%)")
            ax.set_title(f"Column {specimen}: screened pointwise GCI (5% force floor, 1<=p<=4)")
            ax.grid(True,alpha=.25)
            fig.tight_layout()
            fig.savefig(out/f"P2-11A05_{specimen}_screened_GCI.png",dpi=200)
            plt.close(fig)

    if len(summary)!=2:
        raise RuntimeError(f"Expected 815 and 1015 GCI files; found {len(summary)}")
    sdf=pd.DataFrame(summary)
    sdf.to_csv(out/"P2-11A05_corrected_GCI_summary.csv",index=False,encoding="utf-8-sig")
    pd.concat(all_rows,ignore_index=True).to_csv(out/"P2-11A05_all_states_GCI_audit.csv",index=False,encoding="utf-8-sig")
    meta={
        "stage":"P2-11A-05",
        "input_zip":str(src),
        "models_rerun":False,
        "force_floor_fraction_of_fine_grid_peak":args.force_floor_fraction,
        "diagnostic_apparent_order_range":[1.0,args.diagnostic_p_max],
        "formal_rule":"retain original formal GCI checks but reject relative GCI when |F_fine| is below the declared force floor",
        "diagnostic_rule":"formal GCI after force floor and 1<=p<=4; this is a descriptive stable-order subset, not a universal acceptance criterion",
        "important":"all states retained with status; no state is silently deleted"
    }
    (out/"P2-11A05_audit_metadata.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    print(sdf.to_string(index=False))

if __name__=="__main__":
    main()
