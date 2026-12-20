# New York analyses

Set ADADIP_DATA to a local directory containing the two SPARCS extracts named
cohort1_us_ny_sparcs_2021_40k.csv.gz and cohort1_us_ny_sparcs_2022_40k.csv.gz.
Set ADADIP_OUT to a separate output directory. Run `python3 run.py` from
this folder with NumPy and pandas installed. No downloads are made. Only
aggregate estimates are written. Do not include discharge extracts in releases.

The historical extracts comprise eight blocks of 5,000 records per year at
offsets 0 to 1,750,000 in steps of 250,000. Their ordering matters for
random record holdouts. They are not probability samples of the state.
The yearly cost cutoff and safety-net label are retrospective and use all
eligible hospitals before splitting. The indicator identifies hospital-years
at or above the annual 75th percentile of primary Medicaid shares. Only sites
with at least 50 sampled stays set the threshold, applied to sites of all sizes.

* point.csv, low.csv, high.csv contain pooled estimates and paired percentile
  bounds using 10,000 hospital-cluster resamples conditional on fixed predictions.
  The groups column is descriptive (median number of training groups), repeated
  for convenience. LHO holds out hospitals in five folds. CV uses ten shuffled
  admission folds. Delta is full minus static. Cost is in dollars, LOS in days.
  RIV, sn and other are percentages. Gap is sn minus other in percentage points.
* M2 is adaptive splitting without calibration. Full uses status in both
  splitting and ridge. noSN omits status in both. status_split_only and
  status_ridge_only keep both stages but restrict status to the indicated
  stage. The lambda rows vary the penalty from the full model default of 20.
* hospital_year.csv averages within-site-year outlier rates with equal weight
  for each qualifying site-year. This changes aggregation only.
* m1.csv concerns simulated recovery from standard descriptions. Tied counts
  within a channel select the lexically smallest code, and tied scores across
  channels select the lexically largest candidate. A score of 0.70 is accepted.
* m4.csv compares frozen 2021 group means with partial or complete updates
  estimated in half the eligible 2022 sample and evaluated on the remainder.
  The 20 random partitions overlap and do not provide future-year validation.
