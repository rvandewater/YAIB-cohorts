import os

import argparse
import pyarrow as pa
import pyarrow.parquet as pq

from src import conf
from src.cohort import Cohort, SelectionCriterion
from src.criteria import base_criteria
from src.steps import (
    InputStep, LoadStep, 
    AggStep, FilterStep, TransformStep, CustomStep, RenameStep,
    Pipeline, CombineStep
)
from src.weavehr import multicenter, stay_windows, STATIC, DYNAMIC
from src.cohort_utils import (
    stop_window_at, make_grid_mapper, make_patient_mapper, make_prevalence_calculator, make_outcome_windower
)


outc_var = "aki" # this is a custom definition of sepsis that differs from that defined by ricu

def create_aki_task(args):
    print('Start creating the AKI task.')
    print('   Preload variables')
    load_aki = LoadStep(outc_var, args.src, cache=True)
    aki = load_aki.perform()
    
    load_static = LoadStep(STATIC, args.src, cache=True)
    load_dynamic = LoadStep(DYNAMIC, args.src, cache=True)

    print('   Define observation times')
    patients = stay_windows(args.src)
    patients = stop_window_at(patients, end=24*7)    

    print('   Define exclusion criteria')
    # General exclusion criteria
    excl1, excl2, excl3, excl4, excl5 = base_criteria(args.src, patients, load_dynamic)

    # Task-specific exclusion criteria
    aki_add6 = aki[aki['time'] >= 0].copy()
    aki_add6['time'] += 6
    patients = stop_window_at(patients, end=aki_add6)

    get_first_aki = Pipeline("Get AKI patients")
    get_first_aki.add_step([
       InputStep(aki), 
       AggStep('stay_id', 'max')
    ])
    load_hospital_id = LoadStep('hospital_id', src=args.src)
    
    excl6 = SelectionCriterion('Low AKI prevalence')
    excl6.add_step([
        CombineStep(
            steps=[get_first_aki, load_hospital_id], 
            func=make_prevalence_calculator(outc_var)
        ),
        FilterStep('prevalence', lambda x: x == 0)
    ])

    excl7 = SelectionCriterion('AKI onset before 6h in the ICU')
    excl7.add_step([
        InputStep(aki),  # includes AKI before the ICU admission (negative times), as in R
        AggStep(['stay_id'], 'first'),
        FilterStep('time', lambda x: x < 6)
    ])

    def cummin_crea(x):
        x['creatinine'] = x.groupby('stay_id')['creatinine'].cummin()
        return x

    def get_baseline_candidates(x):
        x = x.copy()
        x['time_ge_0'] = x['time'] >= 0
        x['num_in_icu'] = x.groupby('stay_id')['time_ge_0'].cumsum()
        return x[(x['time'] < 0) | (x['num_in_icu'] == 1)]        

    excl8 = SelectionCriterion('Baseline creatinine > 4')
    excl8.add_step([
        LoadStep('creatinine', src=args.src, pre_icu=True),  # with the 7 days before the ICU admission
        CustomStep(cummin_crea),
        CustomStep(get_baseline_candidates),
        AggStep(['stay_id'], 'last'),
        FilterStep('creatinine', lambda x: x > 4)
    ])

    print('   Select cohort\n')
    cohort = Cohort(patients)
    cohort.add_criterion(
        [excl1, excl2, excl3, excl4, excl5, excl6, excl7, excl8] if multicenter(args.src) else
        [excl1, excl2, excl3, excl4, excl5, excl7, excl8] 
    )
    print(cohort.criteria)
    patients, attrition = cohort.select()
    print('\n')

    print('   Load and format input data')
    outc_formatting = Pipeline("Prepare length of stay")
    outc_formatting.add_step([
        InputStep(aki), 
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

    (outc, dyn, sta), attrition = create_aki_task(args)

    save_dir = os.path.join(conf['out_dir'], 'aki', args.src)
    os.makedirs(save_dir, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(outc), os.path.join(save_dir, 'outc.parquet'))
    pq.write_table(pa.Table.from_pandas(dyn), os.path.join(save_dir, 'dyn.parquet'))
    pq.write_table(pa.Table.from_pandas(sta), os.path.join(save_dir, 'sta.parquet'))

    attrition.to_csv(os.path.join(save_dir, 'attrition.csv'))
