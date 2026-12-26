## Current manuscript

See [the study directory](study/README.md) for the expanded experiments and all 20 figures. The original v4.0.1 baseline is documented below.

# AdaDIP v4

Reproduction package for adaptive case-mix grouping and hospital cost prediction. This research software does not calculate actual payments. The MIT licence applies to the software, not to the underlying datasets.

## Offline verification

Tested with Python 3.14.5 on macOS. From the repository root, use an isolated environment and an empty output directory.

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python reproduce.py --data /path/to/extracts --out /path/to/new-output

The runner validates all six input SHA-256 digests before fitting. It executes the New York and external analyses and compares ten aggregate CSV files to expected_*.csv with numeric tolerances of 1e-9. It regenerates Figure 1 in PNG and PDF. It fails if any digest or aggregate comparison fails. No records are downloaded. To analyse other extracts, use the ny.py and external.py directly, setting ADADIP_DATA and ADADIP_OUT separately for each. Exact numerical replication needs the frozen source extracts. New provider exports can differ in ordering, compression and dates.

## Inputs and access

Use the exact filenames in inputs.sha256. Obtain the files from their providers subject to their access terms. This repository contains no patient records or individual predictions.

- [SPARCS 2021](https://health.data.ny.gov/d/tg3i-cinn) and [2022](https://health.data.ny.gov/d/5dtw-tffi). Eight 5,000-row blocks per year at offsets 0 through 1,750,000 in steps of 250,000. No explicit ordering. These samples are not representative statewide estimates.
- [UCI diabetes](https://archive.ics.uci.edu/dataset/296/) original ZIP containing diabetic_data.csv. Patient holdout and known-specialty analyses accompany specialty holdout.
- [Medicare provider and service](https://data.cms.gov/provider-summary-by-type-of-service/medicare-inpatient-hospitals/medicare-inpatient-hospitals-by-provider-and-service). Local 25,000-row provider extract, 15 states after selection.
- [Eurostat](https://ec.europa.eu/eurostat/databrowser/view/hlth_co_inpst) 2019–2021 extract. Unknown ages excluded.
- [Zigong](https://doi.org/10.13026/5m60-vs44) version 1.3. PhysioNet Restricted Health Data License applies. Do not redistribute.

## Output map

Table 1 describes cohorts. Table 2 and Figure 1 use ny/point.csv rows with mode LHO. Table 3 uses external/uci_fold_local.csv (All, spec), and the held-out or internal validation columns of the three other external CSVs. Table 4 uses the cost delta rows of ny/point.csv, low.csv and high.csv. The intervals resample hospitals with fixed predictions. See NEW_YORK.md for additional experiments. Sensitivity analyses are descriptive. The clinical settings and endpoints differ across datasets.
