#!/usr/bin/env python
# P2-09: independent audit of 19 OpenSeesPy raw output cases and V85 GCI evidence.
# Dependencies: Python 3.10+, pandas, numpy.
# Place all outputs_*.zip archives in ./P2-09_复核输入 alongside final_cases.csv,
# final_states.csv.gz and V85_evidence.zip. The script does not rerun OpenSees.
from pathlib import Path
import zipfile, json, hashlib, io, math
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
INP = ROOT / "P2-09_复核输入"
OUT = ROOT / "P2-09_复核输出"
OUT.mkdir(exist_ok=True)

def sha(b):
    return hashlib.sha256(b).hexdigest()

cases = pd.read_csv(INP / "final_cases.csv").set_index("case")
states = pd.read_csv(INP / "final_states.csv.gz")
case_rows, param_rows, archive_rows = [], [], []

for archive in sorted(INP.glob("outputs_*.zip")):
    raw = archive.read_bytes()
    with zipfile.ZipFile(archive) as z:
        crc = z.testzip()
        mnames = [n for n in z.namelist() if n.endswith("/manifest.json")]
        archive_rows.append(dict(archive=archive.name, bytes=len(raw), sha256=sha(raw),
                                 zip_crc="PASS" if crc is None else "FAIL:"+str(crc),
                                 members=len(z.namelist()), manifest_count=len(mnames)))
        for mn in mnames:
            man = json.loads(z.read(mn))
            case = man.get("case")
            if case not in cases.index:
                continue
            folder = mn.rsplit("/",1)[0] + "/"
            summary_name = next(n for n in z.namelist()
                                if n.startswith(folder) and n.endswith("_summary.json"))
            stem = summary_name.split("/")[-1].replace("_summary.json","")
            summary = json.loads(z.read(summary_name))
            params = json.loads(z.read(folder+stem+"_parameters_used.json"))
            conf = json.loads(z.read(folder+stem+"_confinement.json"))
            iface = json.loads(z.read(folder+stem+"_interface_preflight.json"))
            path = pd.read_csv(io.BytesIO(z.read(folder+stem+"_path.csv")))
            attempts = pd.read_csv(io.BytesIO(z.read(folder+stem+"_attempts.csv")))
            section_audit = pd.read_csv(io.BytesIO(z.read(folder+stem+"_section_audit.csv")))
            section_response = pd.read_csv(io.BytesIO(z.read(folder+stem+"_section_responses.csv")),
                                           usecols=["query_status"])
            fiber_response = pd.read_csv(io.BytesIO(z.read(folder+stem+"_fiber_responses.csv.gz")),
                                         compression="gzip", usecols=["query_status"])
            # Verify manifest-listed artifact hashes and sizes.
            file_hash_ok = True
            for rel, spec in man.get("files",{}).items():
                b = z.read(folder+rel)
                if len(b) != spec.get("bytes",len(b)) or sha(b) != spec.get("sha256"):
                    file_hash_ok = False
            lateral = path[path.stage.ne("GRAVITY")].copy().reset_index(drop=True)
            gravity = path[path.stage.eq("GRAVITY")]
            final = states[states.case.eq(case)].sort_values("path_index").reset_index(drop=True)
            match_fields = ["top_disp_mm","lateral_force_N","drift",
                            "top_vertical_disp_mm","max_bar_slip_proxy_mm"]
            diffs = {c: float(np.max(np.abs(lateral[c].to_numpy()-final[c].to_numpy())))
                     for c in match_fields}
            # Work reconstruction: include zero-force/zero-displacement origin for Wh;
            # include last gravity state -> first lateral state transition for Wv.
            u = np.r_[0.0,lateral.top_disp_mm.to_numpy()]
            f = np.r_[0.0,lateral.lateral_force_N.to_numpy()]
            Wh = float(np.sum(0.5*(f[1:]+f[:-1])*np.diff(u))/1000)
            P = float(cases.loc[case,"P_N"])
            zseq = np.r_[float(gravity.top_vertical_disp_mm.iloc[-1]),
                         lateral.top_vertical_disp_mm.to_numpy()]
            Wv = abs(float(P*np.diff(zseq).sum()/1000))
            geom = summary["geometry"]
            numerical = params["numerical"]
            assumptions = params["assumptions"]
            paper = params["paper"]
            attempt_algorithms = ";".join(sorted(attempts.algorithm.dropna().astype(str).unique()))
            case_rows.append(dict(
                case=case, archive=archive.name, run_status=summary.get("status"),
                solver_version=summary.get("version"), lateral_states=len(lateral),
                accepted_states=summary.get("accepted_states"),
                completed_targets=summary.get("completed_targets"),
                attempts=len(attempts), nonzero_return_codes=int((attempts.return_code.fillna(0)!=0).sum()),
                max_test_norm=float(attempts.last_test_norm.max(skipna=True)),
                max_iterations=float(attempts.iterations.max(skipna=True)),
                algorithms=attempt_algorithms,
                path_all_pass=bool(path.state_audit.eq("PASS").all()),
                global_all_pass=bool(path.global_state_audit.eq("PASS").all()),
                section_all_pass=bool(path.section_state_audit.isin(["PASS","NOT_APPLICABLE"]).all()),
                interface_all_pass=bool(path.interface_audit.eq("PASS").all()),
                section_queries=len(section_response),
                section_query_ok=int(section_response.query_status.eq("OK").sum()),
                fiber_queries=len(fiber_response),
                fiber_query_ok=int(fiber_response.query_status.eq("OK").sum()),
                interface_preflight_pass=iface.get("spring_unit_test",{}).get("pass_test"),
                interface_preflight_points=len(iface.get("spring_unit_test",{}).get("results",[])),
                max_horizontal_equilibrium_error_N=float(path.horizontal_equilibrium_error_N.abs().max()),
                max_vertical_equilibrium_error_N=float(path.vertical_equilibrium_error_N.abs().max()),
                max_moment_equilibrium_error_Nmm=float(path.moment_equilibrium_error_Nmm.abs().max()),
                max_section_axial_force_error_N=float(section_audit.max_section_axial_force_error_N.max()),
                max_base_section_moment_mismatch_Nmm=float(section_audit.base_section_moment_mismatch_Nmm.max()),
                max_interelement_moment_jump_Nmm=float(section_audit.max_interelement_moment_jump_Nmm.max()),
                Wh_reconstructed_J=Wh, Wh_summary_J=float(cases.loc[case,"Wh_J"]),
                Wh_abs_diff_J=abs(Wh-float(cases.loc[case,"Wh_J"])),
                Wv_reconstructed_J=Wv, Wv_summary_J=float(cases.loc[case,"Wv_J"]),
                Wv_abs_diff_J=abs(Wv-float(cases.loc[case,"Wv_J"])),
                path_match_max_abs_diff=max(diffs.values()), **{"diff_"+k: v for k,v in diffs.items()},
                manifest_data_complete=man.get("data_complete"),
                manifest_checks_all_true=all(v is True for v in man.get("checks",{}).values()),
                manifest_file_hashes_ok=file_hash_ok,
                physical_validation=summary.get("physical_validation"),
                formal_mesh_convergence=summary.get("formal_mesh_convergence"),
                AI_label_ready=summary.get("AI_label_ready"),
                regularization_mode=summary.get("regularization",{}).get("mode"),
            ))
            param_rows.append(dict(
                case=case, H_mm=paper.get("height_mm"), D_mm=paper.get("diameter_mm"),
                longitudinal_count=paper.get("longitudinal_count"),
                longitudinal_diameter_mm=paper.get("longitudinal_diameter_mm"),
                hoop_diameter_mm=paper.get("hoop_diameter_mm"),
                cover_to_outer_hoop_mm=assumptions.get("cover_to_outer_hoop_mm"),
                fc_MPa=assumptions.get("concrete02_fc_MPa"), Ec_MPa=paper.get("Ec_MPa"),
                longitudinal_fy_MPa=assumptions.get("fy_MPa"), Es_MPa=assumptions.get("Es_MPa"),
                steel_b=assumptions.get("steel_b"), axial_load_N=P,
                axial_scale=params.get("axial_study",{}).get("scale"),
                reported_axial_ratio=paper.get("reported_axial_ratio"),
                computed_fc30_gross_ratio=P/(math.pi*(paper["diameter_mm"]/2)**2*assumptions["concrete02_fc_MPa"]),
                confinement_spacing_mm=conf.get("spacing_mm"),
                assumed_hoop_fy_MPa=conf.get("assumed_hoop_fy_MPa"),
                core_fc_MPa=conf.get("core_fc_MPa"), core_eps_peak_abs=conf.get("core_eps_peak_abs"),
                core_residual_MPa=conf.get("core_residual_MPa"),
                core_eps_residual_abs=conf.get("core_eps_residual_abs"),
                elements=numerical.get("elements"), lobatto_points=numerical.get("lobatto_points"),
                step_mm=numerical.get("step_mm"),
                regularization_mode=params.get("regularization",{}).get("mode"),
                interface_mode=params.get("interface",{}).get("mode"),
                fiber_area_sum_mm2=geom.get("fiber_area_sum_mm2"),
                gross_area_mm2=geom.get("gross_area_mm2"),
                fiber_centroid_y_mm=geom.get("fiber_centroid_y_mm"),
                fiber_count=geom.get("fiber_count"),
            ))

case_df = pd.DataFrame(case_rows).sort_values("case")
param_df = pd.DataFrame(param_rows).sort_values("case")
archive_df = pd.DataFrame(archive_rows)
case_df.to_csv(OUT/"P2-09_19工况逐工况审计.csv",index=False,encoding="utf-8-sig")
param_df.to_csv(OUT/"P2-09_参数与几何审计.csv",index=False,encoding="utf-8-sig")
archive_df.to_csv(OUT/"P2-09_原始归档SHA256.csv",index=False,encoding="utf-8-sig")

# V85 pointwise GCI audit.
with zipfile.ZipFile(INP/"V85_evidence.zip") as z:
    mesh = pd.read_csv(io.BytesIO(z.read("inputs/v85_mesh_detail.csv.gz")),compression="gzip")
    peak = pd.read_csv(io.BytesIO(z.read("inputs/v85_peak.csv")))
    step = pd.read_csv(io.BytesIO(z.read("inputs/v85_step.csv")))
    run = pd.read_csv(io.BytesIO(z.read("inputs/v85_run_audit.csv")))
status = mesh.groupby(["metric","status"]).size().unstack(fill_value=0).reset_index()
status.to_csv(OUT/"P2-09_V85逐点GCI状态.csv",index=False,encoding="utf-8-sig")
pd.concat([peak.assign(study_type="mesh_peak"),step.assign(study_type="increment_step")],
          ignore_index=True,sort=False).to_csv(OUT/"P2-09_V85峰值步长GCI.csv",index=False,encoding="utf-8-sig")
run.to_csv(OUT/"P2-09_V85网格运行审计.csv",index=False,encoding="utf-8-sig")

print("P2-09 audit completed:", len(case_df), "cases;", int(case_df.lateral_states.sum()), "lateral states")
