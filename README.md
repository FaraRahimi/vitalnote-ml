# VitalNote-ML

**Predicting ICU mortality from a patient's first 24 hours, and turning the prediction into an
alert decision a ward could actually make.**

VitalNote-ML combines two kinds of ICU data that are usually used separately: structured
vitals and labs, and the free-text clinical notes staff write in the first 24 hours (read with
Clinical-Longformer, a language model built for long medical text). Gradient-boosted trees
(XGBoost and LightGBM) turn both into one risk score per patient. The work started as an MSc
Digital Health thesis (Deggendorf Institute of Technology, 2025). This repository re-audits
that thesis model with a fair evaluation, then adds the analysis a hospital would need before
using it: how many alerts, how many deaths caught, for whom it works less well, and what it
cannot do.

**Code only.** MIMIC-III is credentialed data and is never included here in any form (see
[Data governance](#data-governance)).

## Results at a glance

Held-out test set: 3,958 ICU stays, 264 deaths, never used for training or tuning.

- **Ranking risk:** XGBoost AUROC **0.953** (95% CI 0.940 to 0.967), LightGBM 0.955 (0.941 to
  0.968). The two are not meaningfully different. AUPRC 0.76, against 0.07 for random.
- **The alert decision:** at the Balanced alert level the model flags **6.4 of every 100
  patients** and catches **70% of deaths**, and about 3 in 4 flags are real.
- **The notes matter:** all 768 note features together carry 28% of the model's importance,
  even though no single note feature makes the top 20.
- **Weak spot:** patients aged 80 and over (AUROC 0.913, 95% CI 0.873 to 0.946).
- **Biggest limitation:** the cohort keeps only 1 to 4 day ICU stays, and the excluded longer
  stays hold 60% of all ICU deaths.

![Alerts per 100 patients against share of deaths caught](results/alerts_vs_deaths_caught.png)

## The decision

A risk score is only useful once someone picks the alert level above which a patient is
flagged. Three levels were chosen on separate validation patients and measured on the test
patients. Per 100 ICU patients (about 6.7 die in the ICU):

| Alert level | Patients flagged | Deaths caught | Deaths missed | Flags per caught death |
|---|---|---|---|---|
| Catch most | 16.7 | 5.9 (89%) | 0.7 | 2.8 |
| Balanced | 6.4 | 4.7 (70%) | 2.0 | 1.4 |
| Low workload | 5.3 | 4.2 (62%) | 2.5 | 1.3 |

**Recommendation:** no live alerts yet. First an external validation on a hospital's own
current data, then a silent (shadow) pilot at the Balanced level: scores are logged, not shown
to staff, and compared with outcomes. Monitor patients aged 80 and over separately. The full
reasoning is in the one-page [decision memo](reports/decision_memo.md).

![AUROC by subgroup with 95% intervals](results/subgroups_auroc.png)

## Re-auditing the thesis

Before any of the analysis above, the thesis notebooks were re-run from start to finish. That
surfaced four problems, all addressed in `notebooks/06-evaluation.ipynb`:

1. **The thesis XGBoost number could not be reproduced.** The saved notebook stops with an
   error at the prediction step.
2. **The test set was used for tuning (LightGBM).** Early stopping and the alert threshold were
   both chosen on test patients, which makes the score look better than it is.
3. **The two models were tested on different patients** (20% and 30% hold-outs), so their
   comparison was not like for like.
4. **The outcome had been described as in-hospital mortality.** The code labels death *during
   the ICU stay*; a patient who dies on a ward after the ICU counts as a survivor.

The fix: one shared split for both models (60% training, 20% validation, 20% test, grouped by
patient), early stopping and thresholds chosen on validation only, the test set scored once,
and a fixed seed (a re-run reproduces every result file exactly). The thesis level of about
0.95 held up. The thesis notebooks (`05-*`) are kept unchanged as the historical record.

## Data and cohort

- **Source:** [MIMIC-III v1.4](https://physionet.org/content/mimiciii/1.4/), de-identified ICU
  records from Beth Israel Deaconess Medical Center, Boston, 2001 to 2012.
- **Cohort** (`notebooks/01-prepare.ipynb`): the last ICU stay of each patient's last
  admission, with chart data, adults, alive at 24 hours: 36,940 stays. Keeping 1 to 4 day
  ICU stays leaves 22,185. Requiring both chart features and at least one note in the first 24
  hours leaves **19,789 stays, one per patient**, with an ICU mortality of 6.2%.
- **Outcome:** death during the ICU stay.
- **Prediction time:** 24 hours after ICU admission. Only data recorded in hours 0 to 24 is
  used.

## Method

- **Structured features** (`02-patients`): 2,856 features from vitals and lab values charted in
  the first 24 hours (summaries such as mean, spread, last value, slope and number of peaks),
  plus age.
- **Note features** (`03-notes`, `04-embedding.py`): all notes written in hours 0 to 24, with
  discharge summaries and undated notes removed to prevent leakage, joined per stay and
  embedded with Clinical-Longformer (768 dimensions; long text is split into overlapping
  4,096-token chunks).
- **Models:** XGBoost and LightGBM with class weighting for the 6% death rate. The thesis also
  tried a two-branch neural network (notebook `05-cnn`; despite the name it is a fully
  connected network, not a convolutional one). It reached AUROC 0.937 on its own split, below
  the boosted trees, so it was not carried forward.
- **Evaluation** (`06-evaluation`): AUROC with 95% bootstrap intervals, AUPRC, and SHAP
  importance (aggregate only).
- **Decision analysis** (`07-decision`): alert-level sweep, three named alert levels,
  calibration with recalibration on validation, and subgroups by age, sex and admission type.

## Limitations

1. **Population.** The 1 to 4 day stay rule can only be applied after a stay ends, and the
   excluded longer stays hold 60% of ICU deaths at a 21% death rate
   ([table](results/cohort_stay_length.csv)). Performance on all ICU patients is unknown.
2. **One hospital, 2001 to 2012, no external validation.**
3. **Notes can carry care decisions.** A day-1 note can record a move to comfort care, so
   part of the signal reflects decisions, not only how sick the patient is.
4. **Calibration.** Raw scores understate risk in the low-to-middle range; a recalibration
   fitted on validation fixes this ([chart](results/calibration.png)).
5. **Small subgroups.** Elective and urgent admissions have too few deaths to judge.

## Data governance

MIMIC-III is accessed under the PhysioNet credentialed data use agreement, which forbids
sharing the data. In this repository:

- No raw tables, derived features, predictions or notebook outputs are committed.
  `dataset/` and `workspace/` are gitignored.
- A pre-commit guard (`scripts/check_no_data.py`) blocks any data file and any notebook with
  saved outputs. Only small aggregate tables in `results/` are allowed (at most 100 rows).
- Published counts under 10 are shown as "<10", and metrics built on them are suppressed.
- Patient-level data is never sent to online services, including AI tools, in line with
  PhysioNet's guidance on responsible use.

## Repository layout

```
notebooks/   pipeline: 01-prepare, 02-patients, 03-notes, 04-embedding.py,
             05-* (thesis record), 06-evaluation, 07-decision;
             04-embedding.ipynb, chart-process and lab-events are exploratory
scripts/     data guard, stay-length check
src/         vitalnote.utils (reads MIMIC tables from dataset/)
results/     aggregate tables and charts only
reports/     decision memo
```

## How to reproduce

1. Get credentialed access to MIMIC-III on PhysioNet, and put the `.csv.gz` files in
   `dataset/`.
2. Install the environment (Python 3.11):
   `POETRY_VIRTUALENVS_IN_PROJECT=true poetry install`
3. Install the data guard:
   `cp scripts/pre-commit .git/hooks/pre-commit && chmod +x .git/hooks/pre-commit`
4. Run in order: `01-prepare`, `02-patients`, `03-notes`, then
   `python notebooks/04-embedding.py` (Clinical-Longformer on Apple Silicon `mps`; slow), then
   `06-evaluation` and `07-decision`. The stay-length check:
   `python scripts/cohort_stay_length_check.py`.
5. Before committing, clear every notebook output. The guard refuses the commit otherwise.

## References

- Johnson, A. E. W., Pollard, T. J., Shen, L., et al. (2016). MIMIC-III, a freely accessible
  critical care database. *Scientific Data*, 3, 160035.
- Goldberger, A. L., Amaral, L. A. N., Glass, L., et al. (2000). PhysioBank, PhysioToolkit,
  and PhysioNet. *Circulation*, 101(23), e215 to e220.
- Li, Y., Wehbe, R. M., Ahmad, F. S., Wang, H., and Luo, Y. (2022). Clinical-Longformer and
  Clinical-BigBird: Transformers for long clinical sequences. arXiv:2201.11838.

## License

The code is released under the [MIT License](LICENSE). The license covers this repository's
code and aggregate results only. It grants no rights to MIMIC-III, which stays under the
PhysioNet credentialed data use agreement.

## About

Fara Rahimi. Built from an MSc Digital Health thesis at Deggendorf Institute of Technology
(2025), extended into a decision analysis in 2026.
