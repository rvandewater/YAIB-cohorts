import os
import argparse
import pyarrow as pa
import pyarrow.parquet as pq

from src import conf
from src.cohort import Cohort, SelectionCriterion
from src.criteria import base_criteria
from src.steps import (
    LoadStep,
    AggStep, FilterStep, TransformStep, CustomStep, RenameStep,
    Pipeline, CombineStep
)
from src.weavehr import multicenter, stay_windows, STATIC, DYNAMIC
from src.cohort_utils import (
    stop_window_at, make_grid_mapper, make_patient_mapper, make_prevalence_calculator, make_outcome_windower
)

outc_var = "sep3" # WeavEHR's Sepsis-3 onset (sepsis3)

def create_sepsis_task(args):
    print('Start creating the sepsis task.')
    print('   Preload variables')
    load_sepsis = LoadStep(outc_var, args.src, cache=True)
    sepsis = load_sepsis.perform()
    
    load_static = LoadStep(STATIC, args.src, cache=True)
    load_dynamic = LoadStep(DYNAMIC, args.src, cache=True)

    print('   Define observation times')
    patients = stay_windows(args.src)
    patients = stop_window_at(patients, end=24*7)

    print('   Define exclusion criteria')
    # General exclusion criteria
    excl1, excl2, excl3, excl4, excl5 = base_criteria(args.src, patients, load_dynamic)

    # Task-specific exclusion criteria
    sepsis_add6 = sepsis[sepsis['time'] >= 0].copy()
    sepsis_add6['time'] += 6
    patients = stop_window_at(patients, end=sepsis_add6)

    get_first_sepsis = Pipeline("Get sepsis patients")
    get_first_sepsis.add_step([
       load_sepsis, 
       AggStep('stay_id', 'max')
    ])
    load_hospital_id = LoadStep('hospital_id', src=args.src)
    
    excl6 = SelectionCriterion('Low sepsis prevalence')
    excl6.add_step([
        CombineStep(
            steps=[get_first_sepsis, load_hospital_id], 
            func=make_prevalence_calculator(outc_var)
        ),
        FilterStep('prevalence', lambda x: x == 0)
    ])

    excl7 = SelectionCriterion('Sepsis onset before 6h in the ICU')
    excl7.add_step([
        load_sepsis,
        AggStep(['stay_id'], lambda x: x.iloc[0]),
        FilterStep('time', lambda x: x < 6)
    ])

    print('   Select cohort\n')
    cohort = Cohort(patients)
    cohort.add_criterion(
        [excl1, excl2, excl3, excl4, excl5, excl6, excl7] if multicenter(args.src) else
        [excl1, excl2, excl3, excl4, excl5, excl7] 
    )
    print(cohort.criteria)
    patients, attrition = cohort.select()
    print('\n')

    print('   Load and format input data')
    outc_formatting = Pipeline("Prepare length of stay")
    outc_formatting.add_step([
        load_sepsis, 
        CustomStep(make_grid_mapper(patients)),
        RenameStep(outc_var, 'label'),
        CustomStep(make_outcome_windower(6)),
        TransformStep('label', lambda x: x.astype(int))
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

    (outc, dyn, sta), attrition = create_sepsis_task(args)

    save_dir = os.path.join(conf['out_dir'], 'sepsis', args.src)
    os.makedirs(save_dir, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(outc), os.path.join(save_dir, 'outc.parquet'))
    pq.write_table(pa.Table.from_pandas(dyn), os.path.join(save_dir, 'dyn.parquet'))
    pq.write_table(pa.Table.from_pandas(sta), os.path.join(save_dir, 'sta.parquet'))

    attrition.to_csv(os.path.join(save_dir, 'attrition.csv'))
