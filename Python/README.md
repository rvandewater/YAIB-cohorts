## Replicate the cohorts from Python:

The Python scripts derive the cohorts with [WeavEHR](https://github.com/aidh-ms/WeavEHR), a Python framework that harmonises ICU datasets into the MEDS format. They do not need R; the R scripts in [../R](../R/README.md) derive the cohorts with `ricu`.

The following instructions assume that this folder is the current working directory in your Python session.


### Step 0: Environment and Prerequisites

WeavEHR requires Python >= 3.13. To create the environment with conda, run:

```bash
conda env create -f environment.yml
conda activate yaib-cohorts
```

[environment.yml](environment.yml) installs the WeavEHR version the scripts are tested with. Alternatively, install `pandas`, `numpy`, `polars`, `pyyaml`, `pyarrow`, `scikit-learn` and that WeavEHR version with pip.

> Note: the Docker image in [../docker](../docker) is set up for `ricu` (R and Python 3.10) and does not run these scripts.

### Step 1: Build the WeavEHR project of a dataset

The cohorts are read from a WeavEHR project per dataset, the counterpart of importing a dataset into `ricu`. Configured datasets (`--src`, WeavEHR version): MIMIC-IV (`mimic-iv`, 2.2 or 3.1) and its openly available [demo](https://physionet.org/content/mimic-iv-demo/) (`mimic-iv-demo`, 2.2), eICU-CRD (`eicu-crd`, 2.0) and its [demo](https://physionet.org/content/eicu-crd-demo/) (`eicu-demo`, 2.0), HiRID (`hirid`, 1.1.1) and AmsterdamUMCdb (`aumc`, 1.5.0, the OMOP export).


`weavehr_project_path` in [config.yaml](../config.yaml) is where the WeavEHR project of each dataset (`{src}`) is kept. It contains patient-level data, so keep it outside of this repository. Build the project from the raw data files of the dataset with WeavEHR's `weavehr build` command, into the folder `weavehr_project_path` names for it (here the default `../../weavehr-projects/{src}`):

```bash
weavehr build ../../weavehr-projects/mimic-iv-demo mimic-iv-demo/2.2=/path/to/physionet.org/files/mimic-iv-demo/2.2
weavehr build ../../weavehr-projects/eicu-demo eicu-demo/2.0=/path/to/physionet.org/files/eicu-crd-demo/2.0.1
```

One project can also hold several datasets: give `weavehr_project_path` without `{src}` and build them in one call, e.g., `weavehr build ../../weavehr-projects/all mimic-iv-demo/2.2=... eicu-demo/2.0=...`.

The dataset and concept configs are WeavEHR's own; this repository adds none (see [Clinical concepts](#clinical-concepts)).


### Step 2: Generate the Cohorts

This repository currently allows for the extraction of five prediction tasks:

Classification:

1. ICU mortality after 24 hours: [mortality.py](mortality.py)
2. Acute Kidney Injury within the next 6 hours: [aki.py](aki.py)
3. Sepsis within the next 6 hours: [sepsis.py](sepsis.py)

Regression:

4. Kidney function on the second day of ICU admission: [kidney_function.py](kidney_function.py)
5. Remaining length of stay: [los.py](los.py)


Data for a single task like mortality from a single dataset can be extracted via:
```bash
python mortality.py --src mimic-iv-demo
```

where `mortality.py` should be replaced with the task file of interest and `mimic-iv-demo` with the dataset of interest (any dataset of its WeavEHR project, e.g., `mimic-iv`, `mimic-iv-demo`, `eicu-crd`, `eicu-demo`, `hirid` or `aumc`). The hospital-level AKI and sepsis prevalence criteria apply where the dataset records the hospital of each stay (eICU and its demo).

The output directory for the extracted data can also be set in [config.yaml](../config.yaml).


### Clinical concepts

The clinical concepts and dataset configs are those of WeavEHR, including the items that YAIB's `ricu-extensions` add to ricu (e.g., non-invasive blood pressure in eICU, MIMIC-IV lab items 53085, 53086 and 53089); they were previously added here by `weavehr-extensions/datasets/` and are now part of WeavEHR. The cohorts use the WeavEHR concepts by their WeavEHR names, so the variables in the output files are named as in WeavEHR (e.g., `heart_rate`, `creatinine`), not as in ricu (`hr`, `crea`). `STATIC` and `DYNAMIC` in [src/weavehr.py](src/weavehr.py) list the variables of the tasks; time series are aggregated per time bin by their median, urine output by its sum. Any other WeavEHR concept can be loaded by its name. [src/weavehr.py](src/weavehr.py) reads the project with WeavEHR's `scan_events` and needs no configuration per dataset.

[src/weavehr.py](src/weavehr.py) takes the ICU stays from WeavEHR's ICU stay events, which every ICU dataset emits: the earliest `ICU_ADMISSION` and the latest `ICU_DISCHARGE` of each `stay_id`. HiRID records no discharge, so WeavEHR, as ricu, ends its stays at their last observation. A time-series concept keeps the values recorded within an ICU stay of the patient, from admission to discharge. The two AKI exclusions and "Sepsis onset before 6h" also look at the 7 days before the ICU admission (see below). A static concept (age, sex, height, weight) takes the last value recorded up to the end of the stay. The outcomes are WeavEHR's `aki` (the time bins with a KDIGO stage of 1 or more) and `sepsis3` (`sep3`, the first onset within the stay), ICU death (`death_icu`: WeavEHR's `MEDS_DEATH` during the stay or up to 2 h after the ICU discharge, for the patient's last stay that started before it), the completed hours of the stay (`los_icu_hours`) and, for eICU, the hospital of each stay (`hospital_id`, from `hospitalid`, as in `ricu-extensions`). A row belongs to the stay it falls in, start and end included, so a row at the moment of a transfer between two stays counts for both.

Concepts are aggregated per hour by default. `load_concepts` and `stay_windows` in [src/weavehr.py](src/weavehr.py) also take another bin width, e.g., `LoadStep('hr', args.src, interval='30min')` or `interval='2h'`; `time` is then the start of each bin in hours since ICU admission (fractional for bins that are not whole hours). The task scripts are written for hourly bins (an hourly grid, and windows and criteria in hours), so they use the default.


### Differences from the cohorts extracted with ricu

The cohorts can be compared with those extracted with `ricu` using `weavehr-yaib-compare-cohorts` from [weavehr-yaib](https://github.com/TobiasVeronaLaser/weavehr-yaib). Known differences:

- Value ranges: WeavEHR's concepts carry ricu's ranges (e.g., PaO2 below 40 mmHg is out of range) and set values outside them to null, which the tasks drop, as ricu drops them. WeavEHR's urine output has no range, unlike ricu's (0–2,000 mL).
- Values before ICU admission: ricu attaches values to ICU stays through the IDs of their source table, so it also uses values recorded before ICU admission (e.g., labs earlier in the same hospital admission, at negative times), but not those it attaches to an earlier ICU stay. Here, "Baseline creatinine > 4", "AKI onset before 6h in the ICU" and "Sepsis onset before 6h" look at the 7 days before the ICU admission (KDIGO's baseline period), wherever the values were recorded, as WeavEHR's KDIGO staging does; so AKI or sepsis that began in an earlier ICU stay within those 7 days excludes the stay. All other criteria use values within the stay only: "Less than 4 hours with any measurement" counts hours within the stay (ricu also counts hours before admission).
- AKI is WeavEHR's KDIGO staging, graded at each creatinine and urine output record, with the stage of one criterion carried to the records of the other; ricu-extensions grades creatinine and urine output only at their own records, with a urine rate per hour.
- Sepsis is WeavEHR's `sepsis3`, with suspected infection as in ricu-extensions' `susp_inf_alt` (continued antibiotics, `abx_cont`, with sampling in MIMIC-IV and AmsterdamUMCdb; AmsterdamUMCdb leaves out screening cultures). It differs from `sep3_alt` in three ways:
  - Every suspected-infection window counts. `sep3_alt` assesses only the first window of each stay (ricu's default `si_window = "first"`), so a stay whose first suspicion leads to no SOFA rise is negative there even if a later infection leads to sepsis; here it can be positive. ricu's default matches the design of the Sepsis-3 validation (Seymour et al., JAMA 2016), which took the first episode of suspected infection per encounter; for a prediction task, sepsis from a later infection is still sepsis.
  - The SOFA rise counts a component without a score as normal only after one hour from the patient's first SOFA score (also before the ICU); components first scored within that hour form the baseline. ricu evaluates SOFA on an hourly grid from the ICU admission, so its first hour forms the baseline.
  - In MIMIC-IV, suspicions also come from cultures without a hospital admission ID (e.g., in the emergency department) and from an earlier ICU stay within the 7 days; ricu drops the first and attaches the second to the earlier stay.
- Age (MIMIC-IV): WeavEHR's age is the age at each hospital admission, capped at 90; ricu uses the patient's `anchor_age`.
- Height and weight can come from before the stay (the last value up to its end); ricu uses the values attached to the stay.
- ICU death (`death_icu`): one rule for all datasets, a death (WeavEHR's `MEDS_DEATH`) during the stay or up to 2 h after the ICU discharge, so a patient who dies shortly after leaving the ICU counts as an ICU death. ricu-extensions has a rule per dataset: in eICU an ICU discharge with status "Expired"; in HiRID discharge status "dead" at the last heart rate or invasive mean arterial pressure observation; in AmsterdamUMCdb discharge destination "Overleden" at the ICU discharge, unless the date of death is more than 24 h later; in MIMIC-IV an in-hospital death whose last ward before discharge was an ICU. The rule relies on WeavEHR timing `MEDS_DEATH` at the ICU discharge where a dataset records only the day of an ICU death (AmsterdamUMCdb).
- Oxygen saturation is WeavEHR's `oxygen_saturation` in all datasets; in MIMIC-IV, ricu's `o2sat` also includes arterial oxygen saturation.
- On the demos, the `*-ricu` datasets give the same concepts as the former `weavehr-extensions/datasets/` overrides, except blood pressure in eICU (values outside ricu's limits, 0-300 and 0-200 mmHg, are dropped, as ricu does) and respiratory rate in the eICU demo (monitor values only, as in ricu-extensions for the demo; the former overrides also took the nurse-charted rates).
- AmsterdamUMCdb and HiRID have not been checked with this way of loading the concepts (there is no public demo of either).
