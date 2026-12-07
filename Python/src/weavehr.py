"""ICU stays and WeavEHR concepts in the form of ricu's `stay_windows()` and `load_concepts()`.

The WeavEHR project of a dataset (built with `weavehr build`) is read with WeavEHR's `scan_events`; concepts are WeavEHR's, by
name. A row belongs to the ICU stay of its patient that it falls in, start and end included. `time` is the start of
its time bin (one hour, or `interval`, e.g. "30min") in hours since ICU admission. The ICU stays of each dataset are
WeavEHR's ICU_ADMISSION and ICU_DISCHARGE events.
"""
from functools import cache
from pathlib import Path

import pandas as pd
import polars as pl
from weavehr import WeavEHRProject, scan_events

from . import conf

STATIC = ["patient_age", "patient_sex", "patient_height", "patient_weight"]
"""Per-stay concepts: the last value recorded up to the end of the stay."""
DYNAMIC = ["albumin", "alkaline_phosphatase", "alanine_aminotransferase", "aspartate_aminotransferase", "base_excess",
           "bicarbonate", "total_bilirubin", "bilirubin_direct", "band_form_neutrophils", "blood_urea_nitrogen",
           "calcium", "calcium_ionized", "creatine_kinase", "creatine_kinase_MB", "chloride", "creatinine",
           "C_reactive_protein", "diastolic_blood_pressure", "fibrinogen", "fraction_of_inspired_oxygen", "glucose",
           "hemoglobin", "heart_rate", "prothrombin_time_international_normalized_ratio", "potassium", "lactate",
           "lymphocytes", "mean_arterial_pressure", "mean_corpuscular_hemoglobin",
           "mean_corpuscular_hemoglobin_concentration", "mean_corpuscular_volume", "methemoglobin", "magnesium",
           "sodium", "neutrophils", "oxygen_saturation", "CO2_partial_pressure", "pH_of_blood", "phosphate",
           "platelet_count", "O2_partial_pressure", "partial_thromboplastin_time", "respiratory_rate",
           "systolic_blood_pressure", "temperature", "troponin_t", "urine_output", "white_blood_cell_count"]
"""Time series: per time bin, the median value (the sum for urine output)."""
ICU_DEATH_GRACE_HOURS = 2
"""A death up to this long after an ICU discharge is an ICU death."""
PRE_ICU_DAYS = 7
"""How far `pre_icu` and the AKI and Sepsis-3 outcomes reach back before the ICU admission (KDIGO's baseline
period), for the exclusion of stays whose onset lies before 6 h in the ICU."""


def _project(src: str) -> Path:
    return Path(conf["weavehr_project_path"].format(src=src))


def _scan(src: str, concept: str = (), events: str = (), extension: list[str] = ()) -> pl.LazyFrame:
    """A WeavEHR concept, or extracted events by event name, of dataset `src`."""
    return scan_events(_project(src), concept, dataset=src, events=events, extension_columns=extension)


def multicenter(src: str) -> bool:
    """Whether the dataset records the hospital of each ICU stay (`hospital_id` on ICU_ADMISSION; only eICU does)."""
    inputs = WeavEHRProject(_project(src), read_only=True).available_inputs(dataset=src)
    admissions = inputs.filter(pl.col("selector").str.ends_with("/ICU_ADMISSION"))
    return admissions["extension_columns"].list.contains("hospital_id").any()


@cache
def _stays(src: str) -> pl.DataFrame:
    """ICU stays (`stay_id`) of WeavEHR's ICU stay events: the earliest ICU_ADMISSION (`start`) and the latest
    ICU_DISCHARGE (`end`) of each."""
    starts = _scan(src, events="ICU_ADMISSION", extension=["stay_id"]).group_by("subject_id", "stay_id")
    ends = _scan(src, events="ICU_DISCHARGE", extension=["stay_id"]).group_by("stay_id")
    stays = starts.agg(start=pl.col("time").min()).join(ends.agg(end=pl.col("time").max()), on="stay_id")
    return stays.collect().sort("stay_id")


def _width(interval) -> pd.Timedelta:
    return pd.Timedelta(interval or "1h")


def _bin(col: str, width: pd.Timedelta) -> pl.Expr:
    """Number of the time bin of `col` since ICU admission."""
    return (pl.col(col) - pl.col("start")).dt.total_microseconds() // (width // pd.Timedelta("1us"))


def _hours(bins: pl.Expr, width: pd.Timedelta) -> pl.Expr:
    """Start of the time bins numbered `bins` in hours (whole hours if the bins are)."""
    hours = width / pd.Timedelta("1h")
    return bins * (int(hours) if hours.is_integer() else hours)


def stay_windows(src: str, interval=None) -> pd.DataFrame:
    """Start of the first (`start`, 0) and last (`end`) time bin of all ICU stays, in hours since ICU admission."""
    width = _width(interval)
    return _stays(src).select("stay_id", start=pl.lit(0), end=_hours(_bin("end", width), width)).to_pandas()


def _in_stays(rows: pl.LazyFrame, src: str, width: pd.Timedelta, pre_icu: bool = False) -> pl.LazyFrame:
    """`rows` during an ICU stay of their patient (with `pre_icu`, also in the PRE_ICU_DAYS before it), with
    `stay_id` and their time bin as `time`."""
    since = pl.col("start") - pl.duration(days=PRE_ICU_DAYS) if pre_icu else pl.col("start")
    return (rows.join(_stays(src).lazy(), on="subject_id").filter(pl.col("time").is_between(since, "end"))
            .with_columns(time=_bin("time", width)))


def _load(src: str, name: str, width: pd.Timedelta, pre_icu: bool = False) -> pl.DataFrame:
    """WeavEHR concept `name`: the last value up to the end of each stay (STATIC), or per time bin."""
    value = pl.col("text_value" if name == "patient_sex" else "numeric_value").alias(name)
    rows = _scan(src, name).select("subject_id", "time", value).drop_nulls(name)
    if name in STATIC:
        return (rows.join(_stays(src).lazy(), on="subject_id").filter(pl.col("time") <= pl.col("end"))
                .group_by("stay_id").agg(pl.col(name).sort_by("time", maintain_order=True).last()).collect())
    aggregate = pl.col(name).sum() if name == "urine_output" else pl.col(name).median()
    return _in_stays(rows, src, width, pre_icu).group_by("stay_id", "time").agg(aggregate).collect()


def _flags(src: str, name: str, rows: pl.LazyFrame, width: pd.Timedelta, first: bool = False,
           pre_icu: bool = False) -> pl.DataFrame:
    """Outcome `name`: true in the time bins with a row (with `pre_icu`, also before the stay), or in the first."""
    bins = _in_stays(rows, src, width, pre_icu).select("stay_id", "time")
    bins = bins.group_by("stay_id").agg(pl.col("time").min()) if first else bins.unique()
    return bins.with_columns(pl.lit(True).alias(name)).collect()


def _death_icu(src: str, width: pd.Timedelta) -> pl.DataFrame:
    """ICU death: WeavEHR's MEDS_DEATH, for the patient's last ICU stay that started at or before it, if it falls
    during that stay or up to ICU_DEATH_GRACE_HOURS after its discharge; dated at the death."""
    deaths = _scan(src, events="MEDS_DEATH").select("subject_id", "time")
    last_stay = (deaths.join(_stays(src).lazy(), on="subject_id").filter(pl.col("start") <= pl.col("time"))
                 .sort("start").group_by("subject_id", "time").last())
    return (last_stay.filter(pl.col("time") <= pl.col("end") + pl.duration(hours=ICU_DEATH_GRACE_HOURS))
            .select("stay_id", time=_bin("time", width), death_icu=pl.lit(True)).unique().collect())


def _hospital_id(src: str, width: pd.Timedelta) -> pl.DataFrame:
    """Hospital of each stay, where the dataset records it (see `multicenter`)."""
    admissions = _scan(src, events="ICU_ADMISSION", extension=["stay_id", "hospital_id"])
    return admissions.select("stay_id", "hospital_id").unique().collect()


OUTCOMES = {
    "los_icu_hours": lambda src, width: _stays(src).select(
        "stay_id", los_icu_hours=(pl.col("end") - pl.col("start")).dt.total_hours()),
    "death_icu": _death_icu,
    "hospital_id": _hospital_id,
    # with onsets before the ICU admission: as in R, "... onset before 6h in the ICU" excludes those stays
    "aki": lambda src, width: _flags(src, "aki", _scan(src, "aki").filter(pl.col("numeric_value") >= 1), width,
                                     pre_icu=True),
    "sep3": lambda src, width: _flags(src, "sep3", _scan(src, "sepsis3"), width, first=True, pre_icu=True),
}
"""Outcomes: completed hours of ICU stay, ICU death, hospital, AKI (KDIGO stage >= 1) and the first Sepsis-3 onset."""


def load_concepts(concepts: str | list[str], src: str, interval=None, *, pre_icu: bool = False) -> pd.DataFrame:
    """WeavEHR concepts or OUTCOMES of all ICU stays, merged on `stay_id` (and `time`)."""
    width = _width(interval)
    names = [concepts] if isinstance(concepts, str) else list(concepts)
    tables = [OUTCOMES[n](src, width) if n in OUTCOMES else _load(src, n, width, pre_icu) for n in names]
    res = tables[0]
    for table in tables[1:]:
        res = res.join(table, on=[c for c in ("stay_id", "time") if c in res.columns and c in table.columns],
                       how="full", coalesce=True)
    keys = [c for c in ("stay_id", "time") if c in res.columns]
    res = res.sort(keys).select(*keys, *names)
    return (res.with_columns(time=_hours(pl.col("time"), width)) if "time" in keys else res).to_pandas()
