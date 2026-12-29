"""
Personalize the Deichmann T1D exercise model with lmfit:

Input:   
Per day and patient, three CSV files are expected for a patient:
    data_patient<N>_day<M>.csv   columns: time [min], Glc [mg/dl]
    input_patient<N>_day<M>.csv  columns: time, u [muU/min], ub [muU/min], AC [counts/min], PA, meal [mg/min]
    parameters_patient<N>.csv   columns: parameter, value

Usage:
    python fit_patient.py                       # fit all days that have not been processed yet
    python fit_patient.py --days 1 2 etc.       # fit specific days (days already included are skipped)
    python fit_patient.py --force --days 2      # refit a day that was already included (counts again!)
    python fit_patient.py --plot                # collect a figure per day and show them all at the end
    python fit_patient.py --verbose             # print the full lmfit report for every day

Output:

"""
import argparse
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lmfit import Parameters, minimize, fit_report
from scipy.stats import qmc

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Settings
PATIENT = 2314

# Directories
def data_dir(patient):
    return str(PROJECT_ROOT) +'/data/processed/data_patients/patient' + str(patient)
parameter_dir = str(PROJECT_ROOT) +'/parameters'
model_dir = str(PROJECT_ROOT) + '/glucose prediction'

sys.path.insert(0, model_dir)
import functions.PAmodel as GIM

# Time windows [min] that are left out of the fit (e.g. unexplained glucose excursions), per day.
EXCLUDE = {}

STD_GB = 120.0                                      # basal glucose of the standard model [mg/dl]
STD_MEAL = {'f': 1.0, 'tau_m': 40.0}                # default meal parameters of the original model

# lmfit bounds: (min, max) for each fitted parameter
BOUNDS = {
    'p1': (0.00000000001, 10.0),                    # relative bound: p1 allowed between 0.00000000001x and 10x their standard value
    'p3': (0.1, 10.0),                              # relative bound: p3 allowed between 0.1x and 10x their standard value
    'Gb': (20, 250),                                # basal glucose [mg/dl]
    'f': (0.1, 3.0),                                # CHO fraction absorbed [-] (scaling factor)
    'tau_m': (10, 150),                             # time of maximum glucose appearance [min]
}

W_MIN = 0.0                                         # minimum effect a new parameter fit can have
MAX_NFEV = 40                                       # max. number of iterations per fit (is only used in case of per-meal fits)
LHS_N_POINTS = 100                                  # number of Latin-hypercube starting points evaluated
LHS_N_STARTS = 5                                    # number of best LHS points sent to the local optimizer

# Parameter files
def load_params(path):
    # Standard function for reading the csv files
    return pd.read_csv(path, header=None, dtype={0: str}, delimiter=';').set_index(0).squeeze().to_dict()

def read_store(path):
    return pd.read_csv(path, sep=';', header=None, names=['parameter', 'value'], dtype={'parameter': str})

def get_value(store, name, default=None):
    mask = store['parameter'] == name
    return float(store.loc[mask, 'value'].iloc[0]) if mask.any() else default

def set_value(store, name, value):
    mask = store['parameter'] == name
    if mask.any():
        store.loc[mask, 'value'] = value
    else:
        store.loc[len(store)] = [name, value]

def write_store(store, path):
    out = store.copy()
    out['value'] = out['value'].map(lambda v: f'{float(v):.10g}')
    out.to_csv(path, sep=';', header=False, index=False)

def update_store(store, fitted, day_number):
    # Combine the stored values with this day's fit (running average), then update the counter.
    n = int(round(get_value(store, 'fit_counter', 0)))
    w = max(1.0 / (n + 1), W_MIN)
    for name in ('p1', 'p3'):                       # positive and varying by factors: average in log space
        old = get_value(store, name)
        set_value(store, name, np.exp((1 - w) * np.log(old) + w * np.log(fitted[name])))
    set_value(store, 'Gb', (1 - w) * get_value(store, 'Gb') + w * fitted['Gb'])
    set_value(store, 'fit_counter', n + 1)
    set_value(store, 'last_day', day_number)

# Data handling
def available_days(patient):
    # Day numbers for which both a data and an input file exist, sorted.
    folder = Path((data_dir(patient)))
    days = []
    for f in folder.glob(f'data_patient{patient}_day*.csv'):
        d = int(f.stem.rsplit('day', 1)[1])
        if (folder / f'input_patient{patient}_day{d}.csv').exists():
            days.append(d)
    return sorted(days)

def Ib_from_ub(ub, weight, params_ins):
    # Basal plasma insulin Ib [muU/ml] from basal infusion rate ub [muU/min] (inverse of compute_ub).
    k2, k3, k4, Vi = (params_ins[k] for k in ('k2', 'k3', 'k4', 'Vi'))
    return ub * k2 / ((k2 + k3) * k4 * Vi * weight)

def load_day(patient, day, weight, Ib_file, params_ins):
    # Load glucose data, model inputs and patient parameters of a single day into a dictionary
    data = pd.read_csv(str((data_dir(patient))) + '/data_patient' + str(patient) + '_day' + str(day) + '.csv')
    input = pd.read_csv(str(data_dir(patient)) + '/input_patient' + str(patient) + '_day' + str(day) + '.csv')
    params = pd.read_csv(str(parameter_dir) + '/parameters_patient' + str(patient) + '.csv')
    
    t_all = data['time'].round().astype(int).values
    glucose = data['Glc'].astype(float).values
    assert t_all.max() < len(input), 'glucose data extends beyond the input vectors'

    valid = np.isfinite(glucose)                    # missing CGM readings are NaN
    if not valid.any():
        raise ValueError('no valid glucose readings')

    mask = valid.copy()                             # Data points used for fitting: valid and not excluded
    for start, end in EXCLUDE.get(day, []):
        mask &= ~((t_all >= start) & (t_all < end))
    if not mask.any():
        raise ValueError('no glucose readings left after exclusions')

    first = int(np.flatnonzero(valid)[0])
    t_start = int(t_all[first])

    # Only use measured glucose as G0 if it belongs to minute 0.
    # Otherwise, start the simulation at minute 0 using Gb.
    G0 = float(glucose[first]) if t_start == 0 else None

    if t_start > 0:
        print(
            f'  Note: first valid glucose reading of day {day} is at minute {t_start}; simulation starts at minute 0 using Gb.'
        )

    ub = input['ub'].values.astype(float).copy()
    ub_ref = float(np.median(ub[ub > 0]))      # typical basal rate of the day
    ub[0] = ub_ref                             # the model's start state is built from ub[0]
    Ib = Ib_from_ub(ub_ref, weight, params_ins)

    return {
        'day': day,
        'data': data,
        't_all': t_all,
        'mask': mask,
        't_idx': t_all[mask],
        'G_obs': glucose[mask],
        'AC': input['AC'].values,
        'PA': input['PA'].values,
        'meal': input['meal'].values,
        'u': input['u'].values,
        'ub': ub,
        'weight': weight,
        'Ib': Ib,
        'G0': G0,
        'n_meals': int(np.count_nonzero(input['meal'].values)),
    }

# Model wrapper
def meal_names(n_meals):
    # Names of the meal parameters in time order
    return [f'f_{i + 1}' for i in range(n_meals)], [f'tau_m_{i + 1}' for i in range(n_meals)]

def simulate(values, day, base):
    # Run the model on one day
    # `values`: lmfit Parameters or dictionary with p1, p3, Gb, f and tau_m
    v = values.valuesdict() if hasattr(values, 'valuesdict') else values
    params = dict(base)
    params['p1'], params['p3'] = v['p1'], v['p3']
    f_names, tau_names = meal_names(day['n_meals'])
    params_meal = {'f': [v[k] for k in f_names], 'tau_m': [v[k] for k in tau_names]}
    return GIM.compute_glucose_replay(
        params, [v['Gb'], day['Ib']], day['weight'], day['AC'], day['meal'], day['u'], day['ub'], G0=day['G0'],
        params_meal=params_meal)

def default_meal_values(day, start):
    # Stored p1, p3, Gb with default meal parameters: what the model would predict before this day's fit.
    f_names, tau_names = meal_names(day['n_meals'])
    v = dict(start)
    v.update({k: STD_MEAL['f'] for k in f_names})
    v.update({k: STD_MEAL['tau_m'] for k in tau_names})
    return v

# Fitting
def make_parameters(start, p_std, n_meals):
    # Build the lmfit Parameters. Bounds are set with add(name, value=..., min=..., max=...).
    # p1 and p3 are bounded relative to the standard values (not the stored ones), so that repeated updates cannot drift away step by step. 
    pars = Parameters()
    for name in ('p1', 'p3'):
        lo, hi = BOUNDS[name][0] * p_std[name], BOUNDS[name][1] * p_std[name]
        pars.add(name, value=min(max(start[name], lo), hi), min=lo, max=hi)
    pars.add('Gb', value=min(max(start['Gb'], BOUNDS['Gb'][0]), BOUNDS['Gb'][1]),
             min=BOUNDS['Gb'][0], max=BOUNDS['Gb'][1])
    f_names, tau_names = meal_names(n_meals)
    for k in f_names:
        pars.add(k, value=STD_MEAL['f'], min=BOUNDS['f'][0], max=BOUNDS['f'][1])
    for k in tau_names:
        pars.add(k, value=STD_MEAL['tau_m'], min=BOUNDS['tau_m'][0], max=BOUNDS['tau_m'][1])
    return pars

def residual(pars, day, base):
    G_model = simulate(pars, day, base)['G'].values[day['t_idx']]
    res = G_model - day['G_obs']
    if not np.all(np.isfinite(res)):                # keep the optimizer alive if the ODE solver fails
        res = np.full_like(res, 1e6)
    return res

def lhs_starting_points(day, p_std, n_points=LHS_N_POINTS, seed=None):
    # Generate LHS points over the complete fitted-parameter space.
    # p1 and p3 are sampled logarithmically because their bounds span orders of magnitude;
    # Gb, f and tau_m are sampled linearly.
    f_names, tau_names = meal_names(day['n_meals'])
    names = ['p1', 'p3', 'Gb'] + f_names + tau_names

    p1_bounds = (BOUNDS['p1'][0] * p_std['p1'], BOUNDS['p1'][1] * p_std['p1'])
    p3_bounds = (BOUNDS['p3'][0] * p_std['p3'], BOUNDS['p3'][1] * p_std['p3'])
    bounds = {
        'p1': p1_bounds,
        'p3': p3_bounds,
        'Gb': BOUNDS['Gb'],
        **{name: BOUNDS['f'] for name in f_names},
        **{name: BOUNDS['tau_m'] for name in tau_names},
    }

    unit_samples = qmc.LatinHypercube(d=len(names), seed=seed).random(n=n_points)
    starts = []
    for sample in unit_samples:
        start = {}
        for j, name in enumerate(names):
            lo, hi = bounds[name]
            if name in ('p1', 'p3'):
                start[name] = float(np.exp(np.log(lo) + sample[j] * (np.log(hi) - np.log(lo))))
            else:
                start[name] = float(lo + sample[j] * (hi - lo))
        starts.append(start)
    return starts

def fit_day(patient, day, start, p_std, base):
    # First score 100 LHS points, then run the local optimizer from the five lowest-cost points.
    # The stored daily values are not used as the optimizer's starting point; they remain the
    # reference values used by the running-average update after fitting.
    seed = patient + int(day['day'])
    candidates = lhs_starting_points(day, p_std, seed=seed)
    scored = []
    for candidate in candidates:
        pars = make_parameters(candidate, p_std, day['n_meals'])
        r = residual(pars, day, base)
        cost = float(np.dot(r, r))
        scored.append((cost, candidate))

    best_candidates = sorted(scored, key=lambda item: item[0])[:LHS_N_STARTS]
    results = []
    for initial_cost, candidate in best_candidates:
        pars = make_parameters(candidate, p_std, day['n_meals'])
        result = minimize(residual, pars, args=(day, base), method='least_squares',
                          diff_step=1e-3, x_scale='jac', max_nfev=MAX_NFEV)
        results.append((float(result.chisqr), initial_cost, result))

    # Return the best converged local fit, not simply the best initial LHS point.
    final_cost, initial_cost, best_result = min(results, key=lambda item: item[0])
    best_result.lhs_initial_cost = initial_cost
    best_result.lhs_final_cost = final_cost
    return best_result

def rmse(values, day, base):
    # Root means square error over the data points used for fitting
    G = simulate(values, day, base)['G'].values
    return G, np.sqrt(np.mean((G[day['t_idx']] - day['G_obs']) ** 2))

def warn_bounds(result, label):
    for name, p in result.params.items():
        if p.vary and (p.value <= p.min + 1e-3 * abs(p.min) or p.value >= p.max - 1e-3 * abs(p.max)):
            print(f'  WARNING ({label}): {name} = {p.value:.4g} is at a bound')

# Parameter saving
def save_patient_parameters(path, fitted, day_number):
    # Update p1, p3 and Gb in the patient file with a running average.
    # Update Ib directly (no weighted average).
    # Returns the previous counter and the new stored values.
    store = read_store(path)
    n = int(round(get_value(store, 'fit_counter', 0)))
    w = max(1.0 / (n + 1), W_MIN)
    for name in ('p1', 'p3'):                       # positive and varying by factors: average in log space
        old = get_value(store, name)
        set_value(store, name, np.exp((1 - w) * np.log(old) + w * np.log(fitted[name])))
    set_value(store, 'Gb', (1 - w) * get_value(store, 'Gb') + w * fitted['Gb'])
    if 'Ib' in fitted and np.isfinite(fitted['Ib']) and fitted['Ib'] > 0:
        set_value(store, 'Ib', fitted['Ib'])
    set_value(store, 'fit_counter', n + 1)
    set_value(store, 'last_day', day_number)
    write_store(store, path)
    return n, {name: get_value(store, name) for name in ('p1', 'p3', 'Gb', 'Ib')}

def meal_table(result, day, patient):
    # One row per meal: fitted f and tau_m with CHO amount and timing.
    idx = np.where(day['meal'] != 0)[0]             # same order as f_1, f_2, ...
    rows = []
    for i, t in enumerate(idx, start=1):
        pf, pt = result.params[f'f_{i}'], result.params[f'tau_m_{i}']
        at_bound = any(p.value <= p.min * 1.001 or p.value >= p.max * 0.999 for p in (pf, pt))
        rows.append({'participant': patient,
                     'day': day['day'],
                     'meal_nr': i,
                     't_meal_min': int(t),
                     'CHO_g': day['meal'][t] / 1e3,
                     'f': pf.value,
                     'tau_m': pt.value,
                     'f_stderr': pf.stderr,
                     'tau_m_stderr': pt.stderr,
                     'at_bound': at_bound,
                     })
    return pd.DataFrame(rows)

def save_meal_parameters(new_rows, patient, day_number):
    path = Path(str(parameter_dir) + '/meal_parameters/meal_parameters_patient' + str(patient) + '.csv')
    if path.exists():
        out = pd.read_csv(path, sep=';')
        out = out[out['day'] != day_number]          # rows of the same day are replaced
        if not new_rows.empty:
            out = pd.concat([out, new_rows], ignore_index=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        out = new_rows
        print(f'  Created {path.name}')
    out.sort_values(['day', 'meal_nr']).to_csv(path, sep=';', index=False)

# Plotting
def exercise_periods(day):
    # Marks continuous exercise periods
    pa = (day['PA'] == 1).astype(int)
    edges = np.diff(np.r_[0, pa, 0])
    return list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))

def make_day_figure(patient, day, G_before, G_fit, rmse_before, rmse_fit):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(np.arange(len(G_before)), G_before, '--', color='grey',
            label='stored parameters, default meals (before this day)')
    ax.plot(np.arange(len(G_fit)), G_fit, color='C0', label='fit')
    d = day['data']
    ax.scatter(d['time'][day['mask']], d['Glc'][day['mask']], s=8, color='C3', label='data', zorder=5)
    if (~day['mask']).any():
        ax.scatter(d['time'][~day['mask']], d['Glc'][~day['mask']], s=8, color='lightgrey',
                   label='excluded', zorder=4)
    ax.vlines(np.where(day['meal'] != 0)[0], 0, 20, color='k', lw=1, label='meal')
    for i, (start, end) in enumerate(exercise_periods(day)):
        ax.axvspan(start, end, color='lightgreen', alpha=0.4, zorder=0, label='exercise' if i == 0 else None)
        ax.axvline(start, color='limegreen', lw=1)
        ax.axvline(end, color='limegreen', lw=1)
    ax.set_title(f'Patient {patient}, day {day["day"]}: RMSE {rmse_before:.1f} -> {rmse_fit:.1f} mg/dl', fontsize=9)
    ax.set_xlabel('time [min]')
    ax.set_ylabel('glucose [mg/dl]')
    ax.legend(fontsize=7, loc='upper left')
    fig.tight_layout()
    return fig

# ___________________________________________________________________________________________________________________________________________
def main(patient=PATIENT, days=None, show_plots=False, force=False, verbose=False):
    params_path = Path(str(parameter_dir) + '/parameters_patient' + str(patient) + '.csv')
    parameters_standard = Path(str(parameter_dir) + '/parameters_standard.csv')
    parameters_insulin = Path(str(parameter_dir) + '/parameters_insulin.csv')

    if not params_path.exists():
        raise FileNotFoundError(f'{params_path} not found. It should be a copy of the standard parameter file '
                                f'with the patient weight (w) filled in.')
    if not parameters_standard.exists():
        raise FileNotFoundError(f'{parameters_standard} not found.')
    if not parameters_insulin.exists():
            raise FileNotFoundError(f'{parameters_insulin} not found.')

    params_std = load_params(parameters_standard)
    params_ins = load_params(parameters_insulin)
    store = read_store(params_path)
    last_day = int(get_value(store, 'last_day', 0))

    # Decide which days to process
    if days is None:
        days = [d for d in available_days(patient) if d > last_day]
    else:
        done = [d for d in days if d <= last_day]
        if done and not force:
            print(f'Skipping days {done}: already included (last processed day: {last_day}). Use --force to refit.')
            days = [d for d in days if d > last_day]
    if not days:
        print('No new days to process.')
        return
    days = sorted(days)
    print(f'Patient {patient}: fit_counter = {int(get_value(store, "fit_counter", 0))}, '
          f'processing days {days}')

    figures, summary = [], []
    for d in days:
        store = read_store(params_path)              # re-read: the update of the previous day is in the file
        weight, Ib_file = get_value(store, 'w'), get_value(store, 'Ib')
        print(f'\n--- Day {d} ---')
        try:
            day = load_day(patient, d, weight, Ib_file, params_ins)
            print(f'  {day["n_meals"]} meals, {len(day["t_idx"])} glucose points used')
        except ValueError as exc:                    # day cannot be fitted: no update, fit_counter stays the same
            print(f'  Skipping day {d}: {exc}')
            continue

        base = {k: float(v) for k, v in zip(store['parameter'], store['value'])}   # all model parameters
        start = {k: base[k] for k in ('p1', 'p3', 'Gb', 'Ib')}                     # stored values = start values

        G_before, rmse_before = rmse(default_meal_values(day, start), day, base)
        res = fit_day(patient, day, start, params_std, base)
        if verbose:
            print(fit_report(res))
        warn_bounds(res, f'day {d}')
        fitted = res.params.valuesdict()
        fitted['Ib'] = day['Ib']
        G_fit, rmse_fit = rmse(fitted, day, base)

        # Save: patient parameters (running average, daily Ib, fit_counter + 1) and the per-meal parameters of this day
        n_before, stored = save_patient_parameters(params_path, fitted, d)
        save_meal_parameters(meal_table(res, day, patient), patient, d)

        print(f'  RMSE {rmse_before:.1f} -> {rmse_fit:.1f} mg/dl | fitted p1 {fitted["p1"]:.4g}, '
              f'p3 {fitted["p3"]:.4g}, Gb {fitted["Gb"]:.1f}')
        print(f'  stored (fit_counter {n_before} -> {n_before + 1}): p1 {stored["p1"]:.4g}, '
              f'p3 {stored["p3"]:.4g}, Gb {stored["Gb"]:.1f}, Ib {stored["Ib"]:.1f}')
        summary.append({'day': d, 'RMSE before': rmse_before, 'RMSE fit': rmse_fit,
                        'p1 fit': fitted['p1'], 'p3 fit': fitted['p3'], 'Gb fit': fitted['Gb'],
                        'p1 stored': stored['p1'], 'p3 stored': stored['p3'], 'Gb stored': stored['Gb'], 'Ib stored': stored['Ib']})
        if show_plots:
            figures.append(make_day_figure(patient, day, G_before, G_fit, rmse_before, rmse_fit))

    print('\nSummary')
    print(pd.DataFrame(summary).to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    print(f'\nPatient parameters saved to {params_path}')
    print(f'Meal parameters saved to {'meal_parameters_patient' + str(patient) + '.csv'}')

    if show_plots and figures:
        plt.show()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--days', type=int, nargs='+', default=None, help='day numbers (default: all new days)')
    ap.add_argument('--plot', action='store_true', help='show a figure per day after all fits are done')
    ap.add_argument('--force', action='store_true', help='refit days that were already included')
    ap.add_argument('--verbose', action='store_true', help='print the full lmfit report per day')
    args = ap.parse_args()
    main(days=args.days, show_plots=args.plot, force=args.force, verbose=args.verbose)
