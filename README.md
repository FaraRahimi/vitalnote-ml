# VitalNote-ML

Predicting in-hospital mortality for adult ICU patients from their first 24 hours, combining
structured vitals and labs with clinical notes (Clinical-Longformer embeddings), on MIMIC-III.

Work in progress: the full README, results and the threshold decision analysis are coming.

## Data

This repository contains **code only**. MIMIC-III is credentialed data under the PhysioNet
data use agreement and is never included here, in any form: no raw tables, no derived
features, no patient-level rows in notebook outputs. To run the code you need your own
PhysioNet credentialed access to [MIMIC-III v1.4](https://physionet.org/content/mimiciii/1.4/),
with the CSV files placed in `dataset/`.
