# Decision memo: should an ICU pilot VitalNote-ML, and at which alert level?

**For:** an ICU medical lead deciding whether to pilot an early-warning score, and the nursing
manager who carries the alert workload.
**Based on:** `notebooks/06-evaluation` and `notebooks/07-decision`, held-out test set of 3,958
ICU stays (264 deaths), MIMIC-III. All numbers are aggregates.

## Short answer

The model ranks risk very well (AUROC 0.953, 95% CI 0.940 to 0.967), but it has only been
tested on one hospital's shorter ICU stays. **Recommendation: no live alerts yet. Run a silent
(shadow) pilot at the Balanced alert level, after an external validation on local data.** In
the shadow pilot the model scores every patient, the scores are logged but not shown to staff,
and they are compared with what actually happened.

## What the model does

At 24 hours after ICU admission, the model gives each patient one risk score for dying during
the ICU stay, based on their vitals, labs and age plus the clinical notes written in those
first 24 hours. A ward sets an alert level: every patient scoring above it is flagged for
review.

## The choice: three alert levels

Each level was chosen on separate validation patients, then measured on the test patients.
Per 100 ICU patients (about 6.7 of whom die in the ICU):

| Alert level | Patients flagged | Deaths caught | Deaths missed | Flags per caught death |
|---|---|---|---|---|
| Catch most | 16.7 | 5.9 (89%) | 0.7 | 2.8 |
| **Balanced** | **6.4** | **4.7 (70%)** | **2.0** | **1.4** |
| Low workload | 5.3 | 4.2 (62%) | 2.5 | 1.3 |

- **Balanced** is the efficient middle: about 3 of every 4 flags are real, and moving to
  Low workload saves only about 1 flag per 100 patients while missing 0.5 more deaths.
- **Catch most** finds nearly 9 in 10 deaths, but almost 2 of every 3 flags are false alarms.
  It only makes sense if each review is quick and cheap.
- The full trade-off is in `results/alerts_vs_deaths_caught.png` and
  `results/threshold_sweep.csv`.

## Does it work for every patient?

- **Patients aged 80 and over: weaker.** AUROC 0.913 (95% CI 0.873 to 0.946), below the
  overall 0.953, and the interval does not reach it. At the Balanced level it catches 68% of
  their deaths, but it flags 8.9 per 100 of them, compared with 6.4 overall. Monitor this
  group separately in any pilot.
- **Women and men: no clear difference** in ranking (AUROC 0.946 and 0.959, intervals
  overlap). At the Balanced level it catches 67% of deaths among women and 73% among men. Worth
  watching, not yet a proven gap.
- **Emergency admissions** (80% of stays) look like the overall result. **Elective** (14
  deaths) and **urgent** admissions (fewer than 10 deaths) are too small to judge.
- Chart: `results/subgroups_auroc.png`. Table: `results/subgroups.csv`.

## Do the scores mean what they say?

Mostly. In the low-to-middle range, the raw scores understate risk (one group predicted at
about 2% had an observed death rate of about 8%). A recalibration fitted on validation
patients fixes this, at almost no cost (AUROC 0.953 to 0.951). **If scores are ever shown to
staff as percentages, use the recalibrated version.** For a yes/no flag, the raw score is
fine. Chart: `results/calibration.png`.

## Limits that come before any pilot

1. **Population.** Adults alive at 24 hours with a 1 to 4 day ICU stay. Stay length is only
   known afterwards, and the excluded longer stays hold **60% of all ICU deaths** (death rate
   21%, compared with 6% here). A live ICU cannot apply this filter on day 1, so real
   performance on all patients is unknown (`results/cohort_stay_length.csv`).
2. **Outcome.** Death during the ICU stay. A patient who dies on a ward after leaving the ICU
   counts as a survivor.
3. **One hospital, 2001 to 2012.** No external validation yet.
4. **Notes can carry care decisions.** A note from day 1 can record a move to comfort care.
   That is real day-1 information, but it means part of the signal is about decisions, not
   only about how sick the patient is.

## What would change this recommendation

- The external validation on local, current data shows a clearly lower AUROC, or the
  calibration is off.
- The 80+ gap widens on local data.
- The flag workload at the Balanced level turns out to be more than the team can review.
