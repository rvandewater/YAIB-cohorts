"""ICU stays, ICU death, hospital IDs and concepts read by src/weavehr.py from synthetic WeavEHR projects.

Each test writes completed WeavEHR step outputs (<project>/datasets/<src>/<version>/<step>/data/..., with the step's
completion marker), which src/weavehr.py reads with WeavEHR's scan_events. ICU stays are WeavEHR's ICU_ADMISSION and
ICU_DISCHARGE events with their stay_id.
"""
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from src import weavehr
from src.weavehr import load_concepts, multicenter, stay_windows

T0 = datetime(2150, 1, 1, 8)
MEDS = {"subject_id": pl.Int64, "time": pl.Datetime("us"), "code": pl.String, "numeric_value": pl.Float32,
        "text_value": pl.String}


def at(hours: float) -> datetime:
    return T0 + timedelta(hours=hours)


def write_output(src: str, version: str, step: str, file: str, rows: list[dict], extra: dict | None = None) -> None:
    """Write `file` of a completed WeavEHR step output (<project>/datasets/<src>/<version>/<step>/data/<file>)."""
    step_dir = Path(weavehr.conf["weavehr_project_path"].format(src=src), "datasets", src, version, step)
    path = step_dir / "data" / file
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = {**MEDS, **(extra or {})}
    pl.DataFrame([{col: row.get(col) for col in schema} for row in rows], schema=schema).write_parquet(path)
    (step_dir / ".complete").touch()


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Point the loader at a temporary project per source; returns a writer of extracted events."""
    monkeypatch.setitem(weavehr.conf, "weavehr_project_path", str(tmp_path / "{src}"))
    weavehr._stays.cache_clear()

    def write(src: str, version: str, events: str, rows: list[dict], extra: dict | None = None) -> None:
        write_output(src, version, "extraction", f"{events}.parquet", rows, extra)

    yield write
    weavehr._stays.cache_clear()


EICU = ("eicu-demo", "2.0")
EICU_STAY = {"stay_id": pl.Int64}


def write_eicu(write):
    # subject 1: stay 10 (discharged alive), then stay 11 (died in the ICU); subject 2: stay 20, discharged alive
    # from the ICU and died 5 h later in the hospital (WeavEHR's MEDS_DEATH is the ICU or hospital death)
    write(*EICU, "patient/ICU_ADMISSION",
          [{"subject_id": 1, "stay_id": 10, "time": at(0), "hospital_id": 5},
           {"subject_id": 1, "stay_id": 11, "time": at(48), "hospital_id": 5},
           {"subject_id": 2, "stay_id": 20, "time": at(0), "hospital_id": 7}],
          {**EICU_STAY, "hospital_id": pl.Int64})
    write(*EICU, "patient/ICU_DISCHARGE",
          [{"subject_id": 1, "stay_id": 10, "time": at(24), "text_value": "Alive"},
           {"subject_id": 1, "stay_id": 11, "time": at(60), "text_value": "Expired"},
           {"subject_id": 2, "stay_id": 20, "time": at(10), "text_value": "Alive"}], EICU_STAY)
    write(*EICU, "patient/MEDS_DEATH",
          [{"subject_id": 1, "stay_id": 11, "time": at(60), "code": "MEDS_DEATH"},
           {"subject_id": 2, "stay_id": 20, "time": at(15), "code": "MEDS_DEATH"}], EICU_STAY)


def test_eicu_icu_death_is_a_death_in_the_icu_not_a_later_hospital_death(project):
    write_eicu(project)
    res = load_concepts("death_icu", EICU[0])
    assert res.to_dict("records") == [{"stay_id": 11, "time": 12, "death_icu": True}]


def test_eicu_hospital_id_is_the_extension_column_of_the_icu_admission(project):
    write_eicu(project)
    res = load_concepts("hospital_id", EICU[0])
    assert res.to_dict("records") == [{"stay_id": 10, "hospital_id": 5}, {"stay_id": 11, "hospital_id": 5},
                                      {"stay_id": 20, "hospital_id": 7}]


def test_eicu_stays_are_the_icu_admission_and_discharge(project):
    write_eicu(project)
    assert stay_windows(EICU[0]).to_dict("records") == [
        {"stay_id": 10, "start": 0, "end": 24}, {"stay_id": 11, "start": 0, "end": 12},
        {"stay_id": 20, "start": 0, "end": 10}]


HIRID = ("hirid", "1.1.1")


HIRID_STAY = {"stay_id": pl.Int64}


def write_hirid(write):
    # WeavEHR ends a HiRID stay at the last observation and emits MEDS_DEATH at the last heart rate or arterial pressure
    write(*HIRID, "general/ICU_ADMISSION", [{"subject_id": s, "stay_id": s, "time": at(0)} for s in (100, 101)], HIRID_STAY)
    write(*HIRID, "general/ICU_DISCHARGE", [{"subject_id": 100, "stay_id": 100, "time": at(5)},
                                            {"subject_id": 101, "stay_id": 101, "time": at(2)}], HIRID_STAY)
    write(*HIRID, "general/MEDS_DEATH", [{"subject_id": 100, "stay_id": 100, "time": at(3), "code": "MEDS_DEATH"}],
          HIRID_STAY)


def test_hirid_stays_are_its_icu_stay_events(project):
    write_hirid(project)
    assert stay_windows(HIRID[0]).to_dict("records") == [
        {"stay_id": 100, "start": 0, "end": 5}, {"stay_id": 101, "start": 0, "end": 2}]
    assert load_concepts("los_icu_hours", HIRID[0])["los_icu_hours"].tolist() == [5, 2]


def test_hirid_icu_death_is_at_the_last_heart_rate_or_arterial_pressure(project):
    write_hirid(project)
    # discharge_status dead; WeavEHR's MEDS_DEATH is at 3h (the stay ends at 5h)
    assert load_concepts("death_icu", HIRID[0]).to_dict("records") == [{"stay_id": 100, "time": 3, "death_icu": True}]


AUMC = ("aumc", "1.5.0")
AUMC_STAY = {"stay_id": pl.Int64}


def test_aumc_icu_death_is_meds_death_as_weavehr_times_it(project):
    # WeavEHR times MEDS_DEATH at the ICU discharge for a death in the ICU (stay 10, 40h) and at the end of the
    # recorded day otherwise: stay 20 was discharged alive at 30h and died later that day (39h); stay 30 has
    # destination Overleden, but the recorded death is more than 24h after the discharge
    stays = [(1, 10, 40, "Overleden", 40), (2, 20, 30, "Huis", 39), (3, 30, 10, "Overleden", 60)]
    project(*AUMC, "visit_occurrence/ICU_ADMISSION",
            [{"subject_id": s, "stay_id": v, "time": at(0)} for s, v, *_ in stays], AUMC_STAY)
    project(*AUMC, "visit_occurrence/ICU_DISCHARGE",
            [{"subject_id": s, "stay_id": v, "time": at(end)}
             for s, v, end, dest, _ in stays], AUMC_STAY)
    project(*AUMC, "death/MEDS_DEATH",
            [{"subject_id": s, "time": at(death), "code": "MEDS_DEATH"} for s, *_, death in stays])
    assert load_concepts("death_icu", AUMC[0]).to_dict("records") == [{"stay_id": 10, "time": 40, "death_icu": True}]


MIMIC = ("mimic-iv-demo", "2.2")
MIMIC_STAY = {"stay_id": pl.Int64}


def test_mimic_icu_death_includes_deaths_up_to_2h_after_the_icu_discharge(project):
    # stay 10 dies 1h after its discharge: an ICU death, dated at the death (25h); stay 20 dies 3h after: not one;
    # stay 30's death 1h after its discharge falls inside the subject's next ICU stay 31, so it is stay 31's;
    # stay 40 dies during the stay
    stays = [(1, 10, 0, 24), (2, 20, 0, 24), (3, 30, 0, 24), (3, 31, 24.5, 40), (4, 40, 0, 24)]
    project(*MIMIC, "icustay/ICU_ADMISSION", [{"subject_id": s, "stay_id": i, "time": at(a)} for s, i, a, _ in stays],
            MIMIC_STAY)
    project(*MIMIC, "icustay/ICU_DISCHARGE", [{"subject_id": s, "stay_id": i, "time": at(d)} for s, i, _, d in stays],
            MIMIC_STAY)
    project(*MIMIC, "patients/MEDS_DEATH", [{"subject_id": s, "time": at(h), "code": "MEDS_DEATH"}
                                            for s, h in [(1, 25), (2, 27), (3, 25), (4, 10)]])
    assert weavehr.ICU_DEATH_GRACE_HOURS == 2
    assert load_concepts("death_icu", MIMIC[0]).to_dict("records") == [
        {"stay_id": 10, "time": 25, "death_icu": True}, {"stay_id": 31, "time": 0, "death_icu": True},
        {"stay_id": 40, "time": 10, "death_icu": True}]


def test_only_a_dataset_that_records_hospitals_is_multicenter(project):
    write_eicu(project)
    write_hirid(project)
    assert multicenter(EICU[0])
    assert not multicenter(HIRID[0])


def write_eicu_stays(write, stays: list[tuple[int, int, float, float]]) -> None:
    """eICU stays as (subject, stay, admission hour, discharge hour)."""
    write(*EICU, "patient/ICU_ADMISSION", [{"subject_id": s, "stay_id": i, "time": at(a), "hospital_id": 1}
                                           for s, i, a, _ in stays], {**EICU_STAY, "hospital_id": pl.Int64})
    write(*EICU, "patient/ICU_DISCHARGE", [{"subject_id": s, "stay_id": i, "time": at(d), "text_value": "Alive"}
                                           for s, i, _, d in stays], EICU_STAY)


def test_los_icu_hours_are_completed_hours_without_rounding_error(project):
    # whole-hour stays (eICU offsets are minutes): floor(los_icu * 24) lost an hour for e.g. 28h, 245h and 97h
    hours = list(range(1, 400))
    stays = [(i, i, 0, h) for i, h in enumerate(hours, start=1)] + [(999, 999, 0, 5 + 59 / 60)]
    write_eicu_stays(project, stays)
    res = load_concepts("los_icu_hours", EICU[0])
    assert res["los_icu_hours"].tolist() == hours + [5]


def test_a_stay_without_any_measurement_has_fewer_than_four_hours():
    import pandas as pd
    from src.criteria import base_criteria
    from src.steps import InputStep

    windows = pd.DataFrame({"stay_id": [1, 2], "start": [0, 0], "end": [20, 20]})
    dyn = pd.DataFrame({"stay_id": [1] * 5, "time": range(5), "heart_rate": [80.0] * 5})
    excl3 = base_criteria(EICU[0], windows, InputStep(dyn))[2]
    assert excl3.apply()["stay_id"].tolist() == [2]


def write_concept(src: str, version: str, name: str, rows: list[dict]) -> None:
    """Write WeavEHR concept output (<project>/datasets/<src>/<version>/concept/data/<name>/1.0.0.parquet)."""
    write_output(src, version, "concept", f"{name}/1.0.0.parquet", rows)


def test_a_row_at_a_transfer_counts_for_both_stays(project):
    # subject 1 moves from stay 10 to stay 11 at 24h; a heart rate charted at that moment lies in both stays
    write_eicu_stays(project, [(1, 10, 0, 24), (1, 11, 24, 36)])
    write_concept(*EICU, "heart_rate", [{"subject_id": 1, "time": at(24), "numeric_value": 80},
                                        {"subject_id": 1, "time": at(25), "numeric_value": 90}])
    assert load_concepts("heart_rate", EICU[0]).to_dict("records") == [
        {"stay_id": 10, "time": 24, "heart_rate": 80.0}, {"stay_id": 11, "time": 0, "heart_rate": 80.0},
        {"stay_id": 11, "time": 1, "heart_rate": 90.0}]


def test_pre_icu_rows_reach_back_seven_days(project):
    # the AKI exclusions look at the 7 days before the ICU admission: the creatinine 8 days before is not kept
    write_eicu_stays(project, [(1, 10, 0, 24)])
    write_concept(*EICU, "creatinine", [{"subject_id": 1, "time": at(h), "numeric_value": v}
                                        for h, v in [(-200, 9.0), (-100, 3.0), (-5, 1.0), (2, 2.0)]])
    assert weavehr.PRE_ICU_DAYS == 7
    assert load_concepts("creatinine", EICU[0], pre_icu=True).to_dict("records") == [
        {"stay_id": 10, "time": -100, "creatinine": 3.0}, {"stay_id": 10, "time": -5, "creatinine": 1.0},
        {"stay_id": 10, "time": 2, "creatinine": 2.0}]
    assert load_concepts("creatinine", EICU[0]).to_dict("records") == [{"stay_id": 10, "time": 2, "creatinine": 2.0}]


def test_pre_icu_rows_include_an_earlier_icu_stay_within_seven_days(project):
    # wherever recorded, as WeavEHR's KDIGO baseline: stay 11 (from 48h) also sees the creatinine of stay 10
    write_eicu_stays(project, [(1, 10, 0, 24), (1, 11, 48, 60)])
    write_concept(*EICU, "creatinine", [{"subject_id": 1, "time": at(h), "numeric_value": v}
                                        for h, v in [(12, 2.0), (30, 4.0), (50, 5.0)]])
    assert load_concepts("creatinine", EICU[0], pre_icu=True).to_dict("records") == [
        {"stay_id": 10, "time": 12, "creatinine": 2.0}, {"stay_id": 11, "time": -36, "creatinine": 2.0},
        {"stay_id": 11, "time": -18, "creatinine": 4.0}, {"stay_id": 11, "time": 2, "creatinine": 5.0}]


def test_aki_before_the_icu_admission_is_part_of_the_aki_outcome(project):
    # YAIB excludes stays whose AKI starts before 6h in the ICU, including before the admission: the outcome keeps
    # the stage >= 1 at -3h, not the one 8 days before the admission (-200h)
    write_eicu_stays(project, [(1, 10, 0, 24)])
    write_concept(*EICU, "aki", [{"subject_id": 1, "time": at(h), "numeric_value": v}
                                 for h, v in [(-200, 1.0), (-3, 1.0), (2, 0.0), (10, 2.0)]])
    assert load_concepts("aki", EICU[0]).to_dict("records") == [
        {"stay_id": 10, "time": -3, "aki": True}, {"stay_id": 10, "time": 10, "aki": True}]


def test_the_first_sepsis_onset_may_lie_before_the_icu_admission(project):
    # as for AKI, YAIB excludes stays whose first Sepsis-3 onset lies before 6h in the ICU, including before the
    # admission: the first onset is the one at -20h, not the one 8 days before the admission (-200h)
    write_eicu_stays(project, [(1, 10, 0, 24)])
    write_concept(*EICU, "sepsis3", [{"subject_id": 1, "time": at(h), "numeric_value": 1.0} for h in (-200, -20, 10)])
    assert load_concepts("sep3", EICU[0]).to_dict("records") == [{"stay_id": 10, "time": -20, "sep3": True}]


def test_any_weavehr_concept_loads_by_its_name(project):
    # the YAIB tasks use DYNAMIC, but any WeavEHR concept can be loaded, aggregated by its median per bin
    write_eicu_stays(project, [(1, 10, 0, 24)])
    write_concept(*EICU, "lactate", [{"subject_id": 1, "time": at(h), "numeric_value": v}
                                     for h, v in [(1.1, 1.0), (1.5, 3.0), (1.9, 4.0)]])
    assert "lactate" in weavehr.DYNAMIC
    assert load_concepts(["lactate"], EICU[0]).to_dict("records") == [{"stay_id": 10, "time": 1, "lactate": 3.0}]


def test_urine_output_is_summed_per_bin(project):
    write_eicu_stays(project, [(1, 10, 0, 24)])
    write_concept(*EICU, "urine_output", [{"subject_id": 1, "time": at(h), "numeric_value": v}
                                          for h, v in [(2.2, 50.0), (2.7, 30.0), (2.9, 10.0)]])
    assert load_concepts("urine_output", EICU[0]).to_dict("records") == [
        {"stay_id": 10, "time": 2, "urine_output": 90.0}]


def test_static_concepts_take_the_last_value_up_to_the_end_of_the_stay(project):
    # weight before the stay counts, a weight after its end does not; sex is a text value
    write_eicu_stays(project, [(1, 10, 0, 24)])
    write_concept(*EICU, "patient_weight", [{"subject_id": 1, "time": at(h), "numeric_value": v}
                                            for h, v in [(-48, 70.0), (12, 72.5), (30, 90.0)]])
    write_concept(*EICU, "patient_sex", [{"subject_id": 1, "time": at(0), "text_value": "Female"}])
    assert load_concepts(["patient_weight", "patient_sex"], EICU[0]).to_dict("records") == [
        {"stay_id": 10, "patient_weight": 72.5, "patient_sex": "Female"}]


@pytest.mark.parametrize("concept", ["lactate", "aki"])
def test_a_concept_without_output_raises(project, concept):
    write_eicu_stays(project, [(1, 10, 0, 24)])
    write_concept(*EICU, "heart_rate", [{"subject_id": 1, "time": at(1), "numeric_value": 80}])
    with pytest.raises(KeyError, match=concept):
        load_concepts(concept, EICU[0])
