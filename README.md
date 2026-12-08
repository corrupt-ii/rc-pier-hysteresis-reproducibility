# Paper 2 — research reproducibility package (v0.1-candidate)

**Release candidate only. Not yet publicly released or licensed by the authors.** See RELEASE_CHECKLIST.md. Study: given displacement history, predict component lateral force; not ground-motion-to-response inference, not direct damage-grade prediction.

## Contents
- `numerical/`: archived 19 cases (49,902 states), V85 diagnostic evidence, numerical Stop-NR-Pair training code, archived model coefficients and results.
- `experimental/`: 12-specimen protocol (103,864 states once local PEER inputs are assembled), included Kawashima 99,400 states, original benchmark and GRU code, nine archived weights, group/individual metrics.
- `mechanics/`: selected 815/1015 OpenSeesPy reproduction code and aggregate audits. Some material sensitivity inputs require separately authorized PEER curve digitization; do not treat missing data as supplied.
- `DATA_SOURCES.md`, `DATA_DICTIONARY.md`, `CITATION_DRAFT.md`, `RELEASE_CHECKLIST.md`, `SHA256SUMS.csv`.

## Reproduction (Python)
Use a separate working copy, install `python -m pip install -r requirements.txt`. Install OpenSeesPy compatible with OpenSees 3.8.0 separately for member reruns. The numerical/experimental AI scripts do not need OpenSeesPy.
1. Download the two PEER TXT files directly from URLs in DATA_SOURCES.md; place in `private_inputs/leh815.txt`, `private_inputs/leh1015.txt`. Do not upload these files to a public repo. Run `python prepare_peer_inputs.py` from the package root. The importer verifies row count and canonical numeric hash against the original training archive, reconstructs the mixed training file locally, and writes the legacy-named conditional force inputs for member scripts.
2. `cd experimental` then `python replay_archived.py` to reconstruct BW/NR/GRU predictions from frozen coefficients/weights and independently check against archived metrics. `python benchmark.py` refits BW and NR; use `gru.py` for nine fresh GRU fits (may differ across environments). Original archived training scripts retained; preserve frozen results separately. Run in a disposable working copy because scripts write results.
3. `cd ../numerical` then `python run.py` to replay numerical AI training/holdouts; original 19-case solver archives are not all bundled.
4. `cd ../mechanics/P2-11A04_model_reconstruction_bundle` then `python P2-11A04_mesh_study_runner.py --specimens 815 1015 --fy-cases report_table_actual_96p9ksi` and `python P2-11A04_postprocess_gci.py`. Other mechanics scripts reproduce the material and interface candidate runs using their own subfolders; `anchor_screen.py` creates candidate spring parameters from conditional geometry and report-based observations.

All validations are retrospective. Data and numerical results retain scope limitations; no new simulations are claimed in this packaging step.
