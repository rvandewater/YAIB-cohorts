import os
import argparse
import pyarrow as pa
import pyarrow.parquet as pq

from src import conf
from src.cohort import Cohort, SelectionCriterion
from src.criteria import base_criteria
from src.steps import (
    LoadStep,
    FilterStep, TransformStep, CustomStep, DropStep, RenameStep,
    Pipeline
)
from src.weavehr import stay_windows, STATIC, DYNAMIC
from src.cohort_utils import (
    stop_window_at, make_grid_mapper, make_patient_mapper
)

outc_var = "death_icu"

def create_mortality_task(args):
    print('Start creating the mortality task.')
    print('   Preload variables')
    load_mortality = LoadStep(outc_var, args.src, cache=True)
    load_static = LoadStep(STATIC, args.src, cache=True)
    load_dynamic = LoadStep(DYNAMIC, args.src, cache=True)

    print('   Define observation times')
    time_of_death = load_mortality.perform()
    time_of_death = time_of_death[time_of_death[outc_var] == True]
    
    base_patients = stay_windows(args.src)
    base_patients = stop_window_at(base_patients, end=168)

    patients = stop_window_at(base_patients.copy(), end=24)
    patients = stop_window_at(patients, end=time_of_death)

    print('   Define exclusion criteria')
    # General exclusion criteria
    excl1, excl2, excl3, excl4, excl5 = base_criteria(args.src, base_patients, load_dynamic)

    # Task-specific exclusion criteria
    excl6 = SelectionCriterion('Died within the first 30 hours of ICU admission')
    excl6.add_step([
        LoadStep('death_icu', src=args.src, cache=True),
        FilterStep('death_icu', lambda x: x == True),
        FilterStep('time', lambda x: x < 30)
    ])

    excl7 = SelectionCriterion('Length of stay < 30h')
    excl7.add_step([
        LoadStep('los_icu_hours', src=args.src, cache=True),
        FilterStep('los_icu_hours', lambda x: x < 30)
    ])

    print('   Select cohort\n')
    cohort = Cohort(patients)
    cohort.add_criterion([excl1, excl2, excl3, excl4, excl5, excl6, excl7])
    print(cohort.criteria)
    patients, attrition = cohort.select()
    print('\n')

    print('   Load and format input data')
    outc_formatting = Pipeline("Prepare mortality")
    outc_formatting.add_step([
        load_mortality, 
        DropStep('time'),
        CustomStep(make_patient_mapper(patients)),
        TransformStep(outc_var, lambda x: x.fillna(0).astype(int)),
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

    (outc, dyn, sta), attrition = create_mortality_task(args)

    save_dir = os.path.join(conf['out_dir'], 'mortality24', args.src)
    os.makedirs(save_dir, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(outc), os.path.join(save_dir, 'outc.parquet'))
    pq.write_table(pa.Table.from_pandas(dyn), os.path.join(save_dir, 'dyn.parquet'))
    pq.write_table(pa.Table.from_pandas(sta), os.path.join(save_dir, 'sta.parquet'))

    attrition.to_csv(os.path.join(save_dir, 'attrition.csv'))
