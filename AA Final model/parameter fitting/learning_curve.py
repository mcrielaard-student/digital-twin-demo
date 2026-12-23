"""
Learning curve: fit one day at a time and validate after every fitted day.

Fits the days in FIT_DAYS in the given order (day 1, then day 2, ...). Each day is fitted once with
fit_patient.py, which updates the stored parameters with its running average, so earlier days are never
refitted. After every fitted day the stored parameters are validated on VALIDATION_DAYS with
validate_patient.py, and one row is added to the csv file (the file is rewritten after every step, so
nothing is lost if you stop the run).

Put this file next to fit_patient.py and validate_patient.py and run:  python learning_curve.py

It works with the validate_patient.py that returns a result dictionary from validate(); if your validate
function returns other keys, only the function validate_step() below needs to be adapted.

WARNING: the run changes the parameter file and the meal-parameter file of the patient. With
RESET_AT_START = True both start from the standard values and a backup of your originals is made once
(name + '.before_learning_curve'). Set RESTORE_AT_END = True to put the originals back afterwards.
"""

import contextlib
import io
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import fit_patient as fp
import validate_patient as vp

# ----------------------------------------------------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------------------------------------------------
PATIENT = 2301
FIT_DAYS = list(range(1, 29))               # days fitted one after another (ascending order)
VALIDATION_DAYS = list(range(44, 54))       # days validated after every fitted day (not in FIT_DAYS)
OUTPUT_CSV = Path(__file__).resolve().parent / f'learning_curve_patient{PATIENT}.csv'
CSV_SEP = ';'
N_SAMPLES = 20                              # simulations per validation day for the 80 % band (0 = no band)
RESET_AT_START = True                       # start from the standard parameters (originals are backed up)
RESTORE_AT_END = False                      # True: put the original parameter and meal files back at the end

COLUMNS = ['fit counter', 'RMSE', 'MARD', 'absolute bias', 'within 20/20', 'RMSE skill vs standard',
           'RMSE skill vs persistence', '80% prediction band coverage', 'verdict']


# ----------------------------------------------------------------------------------------------------------------------
def quiet(fn, **kwargs):
    """ Run fn without printing its (long) output. """
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(**kwargs)


def paths():
    store = Path(fp.parameter_dir) / f'parameters_patient{PATIENT}.csv'
    meal_file = Path(fp.parameter_dir) / 'meal_parameters' / f'meal_parameters_patient{PATIENT}.csv'
    return store, meal_file


def backup_of(path):
    return path.with_name(path.name + '.before_learning_curve')


def read_counter(store_path):
    df = pd.read_csv(store_path, sep=';', header=None, names=['parameter', 'value'], dtype={'parameter': str})
    row = df[df['parameter'] == 'fit_counter']
    return int(round(float(row['value'].iloc[0]))) if len(row) else 0


def reset_state():
    """ Back up the patient files once, then start from the standard parameters (keeping the patient weight). """
    store_path, meal_path = paths()
    for path in (store_path, meal_path):
        if path.exists() and not backup_of(path).exists():
            shutil.copy(path, backup_of(path))
    current = pd.read_csv(store_path, sep=';', header=None, names=['parameter', 'value'], dtype={'parameter': str})
    weight = float(current.loc[current['parameter'] == 'w', 'value'].iloc[0])
    standard = pd.read_csv(Path(fp.parameter_dir) / 'parameters_standard.csv', sep=';', header=None,
                           names=['parameter', 'value'], dtype={'parameter': str})
    standard.loc[standard['parameter'] == 'w', 'value'] = weight
    standard['value'] = standard['value'].map(lambda v: f'{float(v):.10g}')
    standard.to_csv(store_path, sep=';', header=False, index=False)
    if meal_path.exists():
        meal_path.unlink()                  # validation must only see meals of the days fitted so far


def restore_state():
    for path in paths():
        if backup_of(path).exists():
            shutil.copy(backup_of(path), path)
        elif path.exists() and path == paths()[1]:
            path.unlink()                   # there was no meal file before the run


def validate_step(counter):
    """Validate the current parameters and return one CSV row."""
    row = {c: np.nan for c in COLUMNS}
    row['fit counter'] = counter

    try:
        r = quiet(
            vp.validate,
            patient=PATIENT,
            days=VALIDATION_DAYS,
            n_samples=N_SAMPLES
        )
    except (ValueError, FileNotFoundError) as exc:
        row['verdict'] = f'not evaluated: {exc}'
        return row

    p = r['pooled']

    row.update({
        'RMSE': p['rmse'],
        'MARD': p['mard'],
        'absolute bias': abs(p['bias']),
        'within 20/20': p['within_20_20'],
        'RMSE skill vs standard': r['skill_standard'] * 100,
        'RMSE skill vs persistence': r['skill_persistence'] * 100,
        '80% prediction band coverage': (
            r['coverage'] if r['coverage'] is not None else np.nan
        ),
        'verdict': r['verdict'],
    })

    return row


def main():
    if FIT_DAYS != sorted(FIT_DAYS):
        raise ValueError('FIT_DAYS must be in ascending order.')
    overlap = sorted(set(FIT_DAYS) & set(VALIDATION_DAYS))
    if overlap:
        print(f'WARNING: days {overlap} are in FIT_DAYS and VALIDATION_DAYS; their validation is in-sample.')
    store_path, _ = paths()
    if RESET_AT_START:
        reset_state()
        print('Parameters reset to the standard values (originals backed up).')

    rows = []
    for day in FIT_DAYS:
        before = read_counter(store_path)
        print(f'Fitting day {day} ...')
        quiet(fp.main, patient=PATIENT, days=[day])
        counter = read_counter(store_path)
        if counter == before:
            print(f'  day {day} was not fitted (no valid data or already included): no row written')
            continue
        print(f'  fit counter {counter}, validating on {len(VALIDATION_DAYS)} day(s) ...')
        rows.append(validate_step(counter))
        pd.DataFrame(rows, columns=COLUMNS).round(2).to_csv(OUTPUT_CSV, sep=CSV_SEP, index=False)
        last = rows[-1]
        print(f'  RMSE {last["RMSE"]:.1f} mg/dl, MARD {last["MARD"]:.1f} %, verdict: {last["verdict"]}')

    print(f'\nResults written to {OUTPUT_CSV}')
    if RESTORE_AT_END:
        restore_state()
        print('Original parameter and meal files restored.')


if __name__ == '__main__':
    main()
