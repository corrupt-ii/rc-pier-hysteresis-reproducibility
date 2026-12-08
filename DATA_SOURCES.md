# Data provenance and reuse

## Kawashima data (CC BY 4.0)
Kawashima, K. (2024). *Cyclic loading test data of reinforced concrete bridge piers*. Built Environment Data (BED): Experiments, Version 1. https://doi.org/10.60756/titech-vbtz37h429 . Dataset landing page: https://experiments.builtenvdata.eu/datasets/45/ . License: https://creativecommons.org/licenses/by/4.0/ .
Acknowledge: Shahnazaryan, D., Pinho, R., Crowley, H., & O’Reilly, G. J. (2024). The Built Environment Data platform for experimental test data in earthquake engineering. *Earthquake Engineering & Structural Dynamics*, 53, 4627–4640. https://doi.org/10.1002/eqe.4231 .
Included derived tables: TP-021/024 (9,084 records), TP-054–061 (90,316 records), 99,400 total. Changes: extract chronological displacement and force, select channels, convert force units in old table to N; remove empty lines, preserve STEP and missing revised channels in expanded table. Not independent new experiments. TP-057 partial; axial channel deviations late in TP-056/058 remain unexplained.

## PEER data (redistribution permission not verified)
Lehman & Moehle, PEER Report 1998/01, *Seismic Performance of Well-Confined Concrete Bridge Columns* (2000). Report https://apps.peer.berkeley.edu/publications/peer_reports/reports_1998/9801.pdf .
- 815: https://nisee.berkeley.edu/spd/servlet/display?format=html&id=370 ; data https://depts.washington.edu/columdat/circol/txfiles/leh815.txt (2,509 rows).
- 1015: https://nisee.berkeley.edu/spd/servlet/display?format=html&id=371 ; data https://depts.washington.edu/columdat/circol/txfiles/leh1015.txt (1,955 rows).
PEER raw records, mixed observation file, raw report and digitized report curves are NOT distributed here. Retrieve directly from the official sources, follow terms, and use local importer. Do not push generated local input files or pathwise predictions containing those records. Aggregate metrics and model parameters are candidate author-derived outputs, pending rights review.

## Numerical data
49,902 audited lateral states from 19 OpenSeesPy cases, and V85 separate diagnostic grid evidence, in numerical/source_evidence.zip and numerical/v85_evidence.zip. These are simulations, not measured damage labels. Numerical code replays AI fitting from archived states, not all finite-element solver jobs. Original material/geometry assumptions remain in archived provenance.
