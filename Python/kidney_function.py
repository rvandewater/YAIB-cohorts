import os
import argparse
import pyarrow as pa
import pyarrow.parquet as pq

from src import conf
from src.cohort import Cohort, SelectionCriterion
from src.criteria import base_criteria
from src.steps import (
    InputStep, LoadStep, 
    AggStep, FilterStep, CustomStep, DropStep, RenameStep,
    Pipeline
)
from src.weavehr import stay_windows, STATIC, DYNAMIC
from src.cohort_utils import (
    stop_window_at, make_grid_mapper, make_patient_mapper
)

outc_var = "creatinine"

def create_kf_task(args):
    print('Start creating the kidney function task.')
    print('   Preload variables')
    load_kf = Pipeline('Load and process kidney function')
    load_kf.add_step([
        LoadStep(outc_var, args.src, cache=True), 
        FilterStep('time', lambda x: (x > 24) & (x <= 48)),
        DropStep('time'),
        AggStep('stay_id', 'median'),
    ])
    kf = load_kf.apply()
    load_static = LoadStep(STATIC, args.src, cache=True)
    load_dynamic = LoadStep(DYNAMIC, args.src, cache=True)

    print('   Define observation times')
    base_patients = stay_windows(args.src)
    base_patients = stop_window_at(base_patients, end=168)

    patients = stop_window_at(base_patients.copy(), end=24)
    patients = stop_window_at(patients, end=24)

    print('   Define exclusion criteria')
    # General exclusion criteria
    excl1, excl2, excl3, excl4, excl5 = base_criteria(args.src, base_patients, load_dynamic)

    # Task-specific exclusion criteria
    excl6 = SelectionCriterion('Length of stay < 48h')
    excl6.add_step([
        LoadStep('los_icu_hours', src=args.src, cache=True),
        FilterStep('los_icu_hours', lambda x: x < 48)
    ])

    excl7 = SelectionCriterion('Had no creatinine measurement between 24 and 48 hours')
    excl7.add_step([
        InputStep(kf),
        CustomStep(make_patient_mapper(patients)),
        FilterStep('creatinine', lambda x: x.isnull())
    ])


    print('   Select cohort\n')
    cohort = Cohort(patients)
    cohort.add_criterion([excl1, excl2, excl3, excl4, excl5, excl6, excl7])
    print(cohort.criteria)
    patients, attrition = cohort.select()
    print('\n')

    print('   Load and format input data')
    outc_formatting = Pipeline("Prepare kidney function")
    outc_formatting.add_step([
        InputStep(kf), 
        CustomStep(make_patient_mapper(patients)),
        RenameStep(outc_var, 'label')
    ])
    outc = outc_formatting.apply()
    
    dyn_formatting = Pipeline("Prepare dynamic variables")
    dyn_formatting.add_step([
        load_dynamic,
        CustomStep(make_grid_mapper(patients, step_size=1))
    ])
    dyn = dyn_formatting.apply()

    sta_formatting = Pipeline("Prepare static variables")
    sta_formatting.add_step([
        load_static,
        CustomStep(make_patient_mapper(patients))
    ])
    sta = sta_formatting.apply()

    return (outc, dyn, sta), attrition


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', default='mimic-iv-demo', help='name of the WeavEHR dataset')
    args = parser.parse_known_args()[0]

    (outc, dyn, sta), attrition = create_kf_task(args)

    save_dir = os.path.join(conf['out_dir'], 'kidney_function', args.src)
    os.makedirs(save_dir, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(outc), os.path.join(save_dir, 'outc.parquet'))
    pq.write_table(pa.Table.from_pandas(dyn), os.path.join(save_dir, 'dyn.parquet'))
    pq.write_table(pa.Table.from_pandas(sta), os.path.join(save_dir, 'sta.parquet'))

    attrition.to_csv(os.path.join(save_dir, 'attrition.csv'))
