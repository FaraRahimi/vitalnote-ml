"""Sanity check 2: how much does the thesis's 1 to 4 day ICU stay rule shape the cohort?

Repeats the thesis cohort steps from 01-prepare (last ICU stay per admission, last admission
per patient, chart data present, alive at 24 hours, adults) WITHOUT the stay-length rule,
then counts stays and deaths per stay-length band. Aggregate output only:
results/cohort_stay_length.csv. Run from the repo root:  .venv/bin/python scripts/cohort_stay_length_check.py
"""
import numpy as np
import pandas as pd

from vitalnote.utils import WORKSPACE_DIR, read_dataset

# ICU stays: last stay per hospital admission (as in the thesis)
icu = read_dataset("ICUSTAYS", usecols=["HADM_ID", "ICUSTAY_ID", "SUBJECT_ID", "INTIME", "OUTTIME", "LOS"],
                   parse_dates=["INTIME", "OUTTIME"])
icu = icu.sort_values(["HADM_ID", "OUTTIME"], ascending=[True, False]).drop_duplicates("HADM_ID")

# Admissions: last admission per patient, with chart data (as in the thesis)
adm = read_dataset("ADMISSIONS", usecols=["SUBJECT_ID", "HADM_ID", "ADMITTIME", "DEATHTIME", "HAS_CHARTEVENTS_DATA"],
                   parse_dates=["ADMITTIME", "DEATHTIME"])
adm = adm.sort_values(["SUBJECT_ID", "ADMITTIME"], ascending=[True, False]).drop_duplicates("SUBJECT_ID")
d = icu.merge(adm.drop(columns="SUBJECT_ID"), on="HADM_ID")
d = d[d.HAS_CHARTEVENTS_DATA == 1]

# Alive at 24 hours, adults only (as in the thesis)
d = d[((d.DEATHTIME - d.INTIME).dt.total_seconds() >= 24 * 3600) | d.DEATHTIME.isna()]
pat = read_dataset("PATIENTS", usecols=["SUBJECT_ID", "DOB"], parse_dates=["DOB"])
d = d.merge(pat, on="SUBJECT_ID")
d = d[(d.ADMITTIME.dt.year - d.DOB.dt.year) >= 18]

# Two outcomes: the thesis label (died during the ICU stay) and died anywhere in hospital
d["icu_death"] = (d.DEATHTIME.notna() & (d.INTIME <= d.DEATHTIME) & (d.DEATHTIME <= d.OUTTIME)).astype(int)
d["hospital_death"] = d.DEATHTIME.notna().astype(int)

# Stay-length bands; the thesis keeps 1 <= LOS <= 4
d["stay_length"] = np.select([d.LOS.isna(), d.LOS < 1, d.LOS <= 4],
                             ["no stay length recorded", "under 1 day", "1 to 4 days (thesis cohort)"], "over 4 days")
out = d.groupby("stay_length").agg(stays=("icu_death", "size"), icu_deaths=("icu_death", "sum"),
                                   hospital_deaths=("hospital_death", "sum"))
out["icu_mortality"] = (out.icu_deaths / out.stays).round(4)
out["hospital_mortality"] = (out.hospital_deaths / out.stays).round(4)
out = out.reindex(["under 1 day", "1 to 4 days (thesis cohort)", "over 4 days", "no stay length recorded"]).dropna(how="all")

# Small-numbers rule: any count under 10 is published as "<10", and a rate built on it is blanked
for count_col, rate_cols in [("stays", ["icu_mortality", "hospital_mortality"]),
                             ("icu_deaths", ["icu_mortality"]), ("hospital_deaths", ["hospital_mortality"])]:
    small = out[count_col] < 10
    out[rate_cols] = out[rate_cols].astype(object).where(~small, "suppressed")
out[["stays", "icu_deaths", "hospital_deaths"]] = out[["stays", "icu_deaths", "hospital_deaths"]].apply(
    lambda col: col.astype(int).astype(str).where(col >= 10, "<10"))

results = WORKSPACE_DIR.parent / "results"
results.mkdir(exist_ok=True)
out.to_csv(results / "cohort_stay_length.csv")
print("Adult stays before the stay-length rule:", len(d))
print(out.to_string())
