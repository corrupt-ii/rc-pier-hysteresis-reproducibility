# Circular RC bridge piers | ADVEI summary data and analysis code

Supporting files for *A Multi-Scale Nonlinear Mechanics Auditing and Evidence-Aware AI Framework for Seismic Damage Assessment of Circular Reinforced Concrete Bridge Piers*.

This independent directory contains aggregate results, a de-identified graph structure, selected model parameters and code for checking reported summaries. The scope of this version is limited to this directory. For citation, record the repository commit and the directory name `advei-data-v1`.

## Verify the archive

Run `py -3.12 verify.py` on Windows or `python3 verify.py` on Linux or macOS from this directory. The verifier uses the Python standard library. It checks the SHA-256 manifest, graph links, totals and selected calculations. SHA256SUMS covers all distributed files except itself. Preserve line endings when downloading.

## Contents

| Directory | Interpretation |
|---|---|
| S1 | Selected reference parameters and engineering assumptions from Table 3, and fixed-base discretization summaries from Table 6. Bracketed references follow the manuscript. |
| S2 | A graph projection retaining 240 typed nodes and 481 relationships, the historical V17.2 rule snapshot and aggregate counts of detected mutations. Original node identifiers and source payloads are omitted. |
| S3 | Counts by source, candidate identity audit totals, grouped model metrics and external aggregate errors. Errors marked pp are in drift percentage points. |
| S4 | Aggregate cyclic response statistics, model comparisons and interval summaries of the separate monotonic mesh diagnostic. |
| S5 | Python functions for peak-normalized RMSE, signed external work and conditional grid convergence indices. |

## Reading the results

- The cyclic study spans 27 loading protocols and 81,582 simulated lateral states. States within a path are dependent. The cyclic mean peak force and median net work give each protocol equal weight. None of the simulated states provides an experimentally verified damage grade.
- Tables 9 and 10 compare instantaneous and history features. The relative decrease in mean peak-normalized error is about 59.32%. Small net work may inflate relative errors through cancellation. The work statistic averages absolute relative errors across histories. Net external work is distinct from irreversible dissipation.
- Table 11 uses a separate benchmark. Its ExtraTrees scores have a different fitting protocol. Table 12 summarizes the threshold analysis. PositiveLSTM denotes the Softplus-LSTM model. Terminal agreement concerns whether a numerical index reached its threshold. First-crossing error is averaged only over events with a crossing in both series.
- The monotonic study keeps the base hinge discretization fixed and refines only the upper column. Interval limits in mesh_intervals.csv exclude the lower endpoint and include the upper endpoint. Conditional GCI applies to 570 of 571 post-peak stations. Each reported interval mean uses eligible points only. These results do not establish formal full-column mesh convergence.
- The 278 connected components group candidate links across 380 source records. They are not confirmed unique physical specimens. Both specimens in the strict external comparison were outside the applicability domain. The graph snapshot contains 15 passing rules, 3 metadata-only passes and 2 insufficient-evidence outcomes. Mutation counts describe historical checks. They do not resolve the missing evidence.

## Access and limits

The authors retain test inputs, identifiers, split assignments, stepwise trajectories and per-case predictions to protect the evaluation protocols. This release supports summary checks. It cannot independently retrain the models or replay individual test paths. It does not redistribute original third-party measurements. Access to those records is governed by the source providers.

- [PEER Structural Performance Database](https://nisee.berkeley.edu/spd/) and [PEER reports](https://peer.berkeley.edu/publications)
- [Modern RC Bridge Column Experimental Database](https://doi.org/10.17603/ds2-1p5e-1v55), recorded as V89
- [Aldabagh et al.](https://doi.org/10.1002/eqe.4023)
- [Kawashima archive](https://doi.org/10.60756/titech-vbtz37h429) and [Built Environment Data catalogue](https://experiments.builtenvdata.eu/datasets/45/)

These research summaries do not support operational safety grading. No rights over third-party data are granted by this directory.
