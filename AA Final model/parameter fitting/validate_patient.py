"""
Validation of the personalized parameters of one patient (companion of fit_patient.py).

The stored parameters (p1, p3, Gb in parameters_patient<N>.csv) are used to PREDICT days of data without
refitting anything. By default these are the days that have not been used for fitting yet (day > last_day),
so the test is independent. Because the meal parameters f and tau_m of a new meal are not known in advance,
the typical (median) values of the patient's fitted meals are used, and a prediction band is computed by
drawing (f, tau_m) pairs from the patient's meal file (meal_parameters_patient<N>.csv).

For every validated day the program compares three predictions with the measured glucose:
    model        stored p1, p3, Gb + typical meal parameters
    standard     standard parameters (p1, p3 from the standard file, Gb = 120, f = 1, tau_m = 40)
    persistence  glucose stays at its starting value (the simplest possible 'model')

Reported quality measures (pooled over all validated days):
    RMSE [mg/dl]       typical size of the error
    error reduction    1 - RMSE(model) / RMSE(standard)   -> value of the personalization
    MARD [%]           mean absolute relative difference
    within 20/20 [%]   share of points within 20 mg/dl (reference < 100 mg/dl) or 20 % (reference >= 100 mg/dl)
    band coverage [%]  share of measurements inside the prediction band (nominal: BAND[1] - BAND[0] percent)

The verdict is based on the checks in CRITERIA below. The threshold values are STARTING POINTS that should be
tuned to your data and to the accuracy you need; they are not clinical standards.

Usage:
    python validate_patient.py                  # validate on all days not yet used for fitting
    python validate_patient.py --days 1 2 etc.  # validate on specific days (days already used are in-sample!)
    python validate_patient.py --plot           # show a figure per day at the end
    python validate_patient.py --samples 200    # more samples for the prediction band (slower)
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import fit_patient as fp            # same folder: reuses paths, data loading and the model wrapper

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Settings
BAND = (10, 90)                     # percentiles of the prediction band (nominal coverage: 80 %)
N_SAMPLES = 100                     # simulations per day for the prediction band
MIN_POOL = 1                        # minimum number of fitted meals needed to build the band

CRITERIA = {
    "min_fits": 5,                 # minimum calibration days
    "min_validation_days": 2,      # minimum independent days for a positive verdict
    "min_skill_standard": 0.20,    # >=20% RMSE reduction vs standard model
    "min_skill_persistence": 0.00, # personalized model must beat constant-start glucose
    "max_rmse": 25.0,              # mg/dL; provisional study target
    "max_mard": 25.0,              # %; provisional
    "max_abs_bias": 15.0,          # mg/dL; provisional
    "min_within_20_20": 70.0,      # %; provisional
    "coverage_tolerance": 15.0,    # percentage points around nominal band coverage
    # Optional exercise-specific gate. Keep None until a defensible target is chosen.
    "max_exercise_rmse": None,     # mg/dL, e.g. 30.0 after reviewing your data
}

# Helpers
def load_meal_pool(patient):
    path = Path(str(fp.parameter_dir) + '/meal_parameters/meal_parameters_patient' + str(patient) + '.csv')
    columns = ["participant", "day", "meal_nr", "t_meal_min", "CHO_g",
               "f", "tau_m", "f_stderr", "tau_m_stderr", "at_bound"]
    if not path.exists():
        return pd.DataFrame(columns=columns)
    pool = pd.read_csv(path, sep=";")
    required = {"f", "tau_m"}
    missing = required.difference(pool.columns)
    if missing:
        raise ValueError(f"Meal parameter file {path} is missing columns: {sorted(missing)}")
    pool = pool.replace([np.inf, -np.inf], np.nan).dropna(subset=["f", "tau_m"])
    return pool

def values_with_meals(day, params, f_list, tau_list):
    # Parameter dictionary for fp.simulate: patient parameters plus meal parameters.
    f_names, tau_names = fp.meal_names(day["n_meals"])
    values = dict(params)
    values.update(dict(zip(f_names, f_list)))
    values.update(dict(zip(tau_names, tau_list)))
    return values

def metrics(pred, obs):
    pred = np.asarray(pred, dtype=float)
    obs = np.asarray(obs, dtype=float)
    valid = np.isfinite(pred) & np.isfinite(obs)
    pred, obs = pred[valid], obs[valid]
    if len(obs) == 0:
        return {"n": 0, "rmse": np.nan, "mae": np.nan, "mard": np.nan,
                "bias": np.nan, "within_20_20": np.nan}
    err = pred - obs
    # Relative error is undefined at zero; exclude zero reference values from MARD only.
    nonzero = obs != 0
    mard = float(np.mean(np.abs(err[nonzero] / obs[nonzero])) * 100) if nonzero.any() else np.nan
    within = np.where(obs < 100, np.abs(err) <= 20, np.abs(err) <= 0.2 * obs)
    return {
        "n": int(len(obs)),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "mard": mard,
        "bias": float(np.mean(err)),
        "within_20_20": float(np.mean(within) * 100),
    }

def exercise_metrics(day, prediction):
    # Separate exercise and non-exercise accuracy at the measured glucose timestamps.
    idx = day["t_idx"]
    pa = np.asarray(day["PA"])[idx]
    obs = day["G_obs"]
    pred = np.asarray(prediction)[idx]
    is_exercise = pa > 0
    return metrics(pred[is_exercise], obs[is_exercise]), metrics(pred[~is_exercise], obs[~is_exercise])

def evaluate(n_fits, n_days, pooled, coverage, exercise, in_sample):
    # Apply provisional criteria and return transparent checks plus a cautious verdict.
    c = CRITERIA
    nominal = BAND[1] - BAND[0]
    skill_std = 1 - pooled["rmse"] / pooled["rmse_standard"] if pooled["rmse_standard"] > 0 else np.nan
    skill_per = 1 - pooled["rmse"] / pooled["rmse_persistence"] if pooled["rmse_persistence"] > 0 else np.nan

    checks = [
        ("calibration days", f"{n_fits}", f'>= {c["min_fits"]}', n_fits >= c["min_fits"]),
        ("independent validation days", f"{n_days}", f'>= {c["min_validation_days"]}',
         (not in_sample) and n_days >= c["min_validation_days"]),
        ("RMSE", f'{pooled["rmse"]:.1f} mg/dL', f'<= {c["max_rmse"]:.1f} mg/dL',
         np.isfinite(pooled["rmse"]) and pooled["rmse"] <= c["max_rmse"]),
        ("MARD", f'{pooled["mard"]:.1f} %', f'<= {c["max_mard"]:.1f} %',
         np.isfinite(pooled["mard"]) and pooled["mard"] <= c["max_mard"]),
        ("absolute bias", f'{abs(pooled["bias"]):.1f} mg/dL', f'<= {c["max_abs_bias"]:.1f} mg/dL',
         np.isfinite(pooled["bias"]) and abs(pooled["bias"]) <= c["max_abs_bias"]),
        ("within 20/20", f'{pooled["within_20_20"]:.1f} %',
         f'>= {c["min_within_20_20"]:.1f} %',
         np.isfinite(pooled["within_20_20"]) and pooled["within_20_20"] >= c["min_within_20_20"]),
        ("RMSE skill vs standard", f'{skill_std * 100:.1f} %',
         f'>= {c["min_skill_standard"] * 100:.1f} %',
         np.isfinite(skill_std) and skill_std >= c["min_skill_standard"]),
        ("RMSE skill vs persistence", f'{skill_per * 100:.1f} %',
         f'>= {c["min_skill_persistence"] * 100:.1f} %',
         np.isfinite(skill_per) and skill_per >= c["min_skill_persistence"]),
    ]
    if coverage is not None:
        tol = c["coverage_tolerance"]
        checks.append((f"{nominal}% prediction-band coverage", f"{coverage:.1f} %",
                       f"{nominal - tol:.0f}-{nominal + tol:.0f} %",
                       abs(coverage - nominal) <= tol))
    if c["max_exercise_rmse"] is not None:
        ex_rmse = exercise["rmse"]
        checks.append(("exercise-period RMSE", f"{ex_rmse:.1f} mg/dL",
                       f'<= {c["max_exercise_rmse"]:.1f} mg/dL',
                       np.isfinite(ex_rmse) and ex_rmse <= c["max_exercise_rmse"]))

    # A positive verdict is only possible on unseen days with enough calibration and validation data.
    hard_gates = checks[:2]
    performance_checks = checks[2:]
    failed = sum(not ok for _, _, _, ok in performance_checks)
    if in_sample or n_days < c["min_validation_days"]:
        verdict = "INCONCLUSIVE: independent validation data are insufficient"
    elif n_fits < c["min_fits"]:
        verdict = "INSUFFICIENT CALIBRATION: collect more calibration days"
    elif failed == 0:
        verdict = "MEETS PROVISIONAL CRITERIA: good retrospective patient-level prediction"
    elif failed <= 2:
        verdict = "PARTIALLY MEETS CRITERIA: review failed checks and use caution"
    else:
        verdict = "DOES NOT MEET PROVISIONAL CRITERIA: patient-level prediction is not yet adequate"

    return checks, verdict, skill_std, skill_per

def make_validation_figure(patient, day, G_model, G_std, lo, hi, rmse_model, rmse_std, coverage):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    t = np.arange(len(G_model))
    if lo is not None:
        ax.fill_between(t, lo, hi, color='C0', alpha=0.2, label=f'{BAND[1] - BAND[0]} % band (meal parameter spread)')
    ax.plot(t, G_std, '--', color='grey', label='standard parameters')
    ax.plot(t, G_model, color='C0', label='model (stored parameters, typical meals)')
    d = day['data']
    ax.scatter(d['time'][day['mask']], d['Glc'][day['mask']], s=8, color='C3', label='data', zorder=5)
    if (~day['mask']).any():
        ax.scatter(d['time'][~day['mask']], d['Glc'][~day['mask']], s=8, color='lightgrey',
                   label='excluded', zorder=4)
    ax.vlines(np.where(day['meal'] != 0)[0], 0, 20, color='k', lw=1, label='meal')
    for i, (start, end) in enumerate(fp.exercise_periods(day)):
        ax.axvspan(start, end, color='lightgreen', alpha=0.4, zorder=0, label='exercise' if i == 0 else None)
        ax.axvline(start, color='limegreen', lw=1)
        ax.axvline(end, color='limegreen', lw=1)
    cov = f', band coverage {coverage:.0f} %' if coverage is not None else ''
    ax.set_title(f'Patient {patient}, day {day["day"]}: RMSE model {rmse_model:.1f} vs standard {rmse_std:.1f} mg/dl{cov}',
                 fontsize=9)
    ax.set_xlabel('time [min]')
    ax.set_ylabel('glucose [mg/dl]')
    ax.legend(fontsize=7, loc='upper left')
    fig.tight_layout()
    return fig

# Validation
def validate(patient=fp.PATIENT, days=None, n_samples=N_SAMPLES, seed=0, make_figures=False):
    # Predict selected days using stored parameters; never refits parameters.
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1.")

    params_path = Path(fp.parameter_dir) / f"parameters_patient{patient}.csv"
    if not params_path.exists():
        raise FileNotFoundError(f"{params_path} not found.")
    store = fp.read_store(params_path)
    n_fits = int(round(fp.get_value(store, "fit_counter", 0)))
    last_day = int(fp.get_value(store, "last_day", 0))
    weight, Ib_file = fp.get_value(store, "w"), fp.get_value(store, "Ib")
    parameters_standard = fp.load_params(str(Path(fp.parameter_dir) / "parameters_standard.csv"))
    parameters_insulin = fp.load_params(str(Path(fp.parameter_dir) / "parameters_insulin.csv"))

    base = {k: float(v) for k, v in zip(store["parameter"], store["value"])}
    stored = {k: base[k] for k in ("p1", "p3", "Gb")}
    standard = {
        "p1": float(parameters_standard["p1"]),
        "p3": float(parameters_standard["p3"]),
        "Gb": float(fp.STD_GB),
    }

    if days is None:
        days = [d for d in fp.available_days(patient) if d > last_day]
        if not days:
            raise ValueError(
                f"No unseen days found after last fitted day {last_day}. "
                "Add new days for independent validation, or explicitly pass --days "
                "to run an in-sample diagnostic (not independent validation)."
            )
    days = sorted(set(int(d) for d in days))
    if not days:
        raise ValueError("No validation days were selected.")
    in_sample = any(d <= last_day for d in days)

    pool = load_meal_pool(patient)
    if len(pool):
        f_typ = float(pool["f"].median())
        tau_typ = float(pool["tau_m"].median())
    else:
        f_typ, tau_typ = float(fp.STD_MEAL["f"]), float(fp.STD_MEAL["tau_m"])
    use_band = len(pool) >= MIN_POOL
    rng = np.random.default_rng(seed)

    rows, figures = [], []
    pooled_obs, pooled_model, pooled_std, pooled_per = [], [], [], []
    cover_hits = []
    exercise_pred, exercise_obs = [], []

    for d in days:
        day = fp.load_day(patient, d, weight, Ib_file, parameters_insulin)
        n = day["n_meals"]
        obs, idx = day["G_obs"], day["t_idx"]

        G_model = fp.simulate(
            values_with_meals(day, stored, [f_typ] * n, [tau_typ] * n), day, base
        )["G"].values
        G_std = fp.simulate(
            values_with_meals(day, standard, [fp.STD_MEAL["f"]] * n,
                              [fp.STD_MEAL["tau_m"]] * n), day, base
        )["G"].values
        pred_per = np.full(len(obs), float(day["G0"]), dtype=float)

        lo = hi = None
        coverage = None
        if use_band and n > 0:
            curves = []
            for _ in range(n_samples):
                draw = pool.iloc[rng.integers(0, len(pool), size=n)]
                curve = fp.simulate(
                    values_with_meals(day, stored, draw["f"].to_numpy(), draw["tau_m"].to_numpy()),
                    day, base
                )["G"].values
                curves.append(curve)
            lo, hi = np.percentile(np.asarray(curves), BAND, axis=0)
            inside = (obs >= lo[idx]) & (obs <= hi[idx])
            coverage = float(np.mean(inside) * 100)
            cover_hits.extend(inside.tolist())

        m = metrics(G_model[idx], obs)
        ms = metrics(G_std[idx], obs)
        mp = metrics(pred_per, obs)
        ex, rest = exercise_metrics(day, G_model)
        rows.append({
            "day": d, "points": len(obs),
            "RMSE model": m["rmse"], "MAE model": m["mae"], "bias model": m["bias"],
            "RMSE standard": ms["rmse"], "RMSE persistence": mp["rmse"],
            "MARD %": m["mard"], "within 20/20 %": m["within_20_20"],
            "exercise RMSE": ex["rmse"], "exercise points": ex["n"],
            "non-exercise RMSE": rest["rmse"], "non-exercise points": rest["n"],
            "band coverage %": coverage if coverage is not None else np.nan,
        })

        pooled_obs.extend(obs.tolist())
        pooled_model.extend(G_model[idx].tolist())
        pooled_std.extend(G_std[idx].tolist())
        pooled_per.extend(pred_per.tolist())
        pa = np.asarray(day["PA"])[idx] > 0
        exercise_pred.extend(G_model[idx][pa].tolist())
        exercise_obs.extend(obs[pa].tolist())

        if make_figures:
            figures.append(make_validation_figure(
                patient, day, G_model, G_std, lo, hi, m["rmse"], ms["rmse"], coverage
            ))

    obs_all = np.asarray(pooled_obs)
    pooled = metrics(pooled_model, obs_all)
    pooled["rmse_standard"] = metrics(pooled_std, obs_all)["rmse"]
    pooled["rmse_persistence"] = metrics(pooled_per, obs_all)["rmse"]
    coverage_all = float(np.mean(cover_hits) * 100) if cover_hits else None
    exercise = metrics(exercise_pred, exercise_obs)

    checks, verdict, skill_std, skill_per = evaluate(
        n_fits, len(days), pooled, coverage_all, exercise, in_sample
    )

    notes = []
    lo_b, hi_b = fp.REL_BOUNDS_P
    for name in ("p1", "p3"):
        ratio = stored[name] / float(parameters_standard[name])
        if ratio <= lo_b * 1.05 or ratio >= hi_b * 0.95:
            notes.append(
                f"{name} is near the edge of its allowed range ({ratio:.2f} x standard); "
                "it may not be well determined by the available data."
            )
    if len(pool) == 0:
        notes.append("No fitted meal parameters found: default meal parameters were used; no band was computed.")
    elif not use_band:
        notes.append(f"Only {len(pool)} fitted meals (< {MIN_POOL}): no prediction band was computed.")
    if exercise["n"] == 0:
        notes.append("No glucose measurements fell during labelled exercise periods; exercise accuracy is unavailable.")
    if in_sample:
        notes.append("At least one selected day was used for fitting; results are in-sample and optimistic.")
    notes.append("Thresholds in CRITERIA are provisional research criteria, not clinical standards.")

    return {
        "patient": patient, "days": days, "in_sample": in_sample, "n_fits": n_fits,
        "stored": stored, "standard": standard, "f_typ": f_typ, "tau_typ": tau_typ,
        "n_meals_pool": len(pool), "per_day": pd.DataFrame(rows), "pooled": pooled,
        "coverage": coverage_all, "exercise": exercise,
        "skill_standard": skill_std, "skill_persistence": skill_per,
        "checks": checks, "verdict": verdict, "notes": notes, "figures": figures,
    }

def print_report(r):
    stored, standard, p = r["stored"], r["standard"], r["pooled"]
    kind = "in-sample (includes days used for fitting)" if r["in_sample"] else "unseen days"
    print(f"\nPatient {r['patient']}: calibrated on {r['n_fits']} day(s); "
          f"validated on {r['days']} ({kind})")
    print(f"Stored parameters: p1 = {stored['p1']:.4g} ({stored['p1'] / standard['p1']:.2f} x standard), "
          f"p3 = {stored['p3']:.4g} ({stored['p3'] / standard['p3']:.2f} x standard), "
          f"Gb = {stored['Gb']:.1f} mg/dL")
    print(f"Typical meal parameters: f = {r['f_typ']:.2f}, tau_m = {r['tau_typ']:.0f} min "
          f"(medians from {r['n_meals_pool']} fitted meals)")

    print("\nPer-day performance:")
    print(r["per_day"].to_string(index=False, float_format=lambda v: f"{v:.1f}"))

    print("\nPooled performance across selected days:")
    print(f"  RMSE: {p['rmse']:.1f} mg/dL | MAE: {p['mae']:.1f} mg/dL | bias: {p['bias']:+.1f} mg/dL")
    print(f"  MARD: {p['mard']:.1f} % | within 20/20: {p['within_20_20']:.1f} %")
    print(f"  RMSE standard: {p['rmse_standard']:.1f} | persistence: {p['rmse_persistence']:.1f} mg/dL")
    print(f"  RMSE change vs standard: {r['skill_standard'] * 100:+.1f} % "
          f"(positive means lower error)")
    print(f"  RMSE change vs persistence: {r['skill_persistence'] * 100:+.1f} %")
    ex = r["exercise"]
    print(f"  Exercise-only: n={ex['n']}, RMSE={ex['rmse']:.1f}, MAE={ex['mae']:.1f}, "
          f"bias={ex['bias']:+.1f} mg/dL")
    if r["coverage"] is not None:
        print(f"  Prediction-band coverage: {r['coverage']:.1f} % "
              f"(nominal {BAND[1] - BAND[0]} %)")

    print("\nCriteria (all thresholds are provisional):")
    for name, value, rule, ok in r["checks"]:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {value} (required {rule})")
    for note in r["notes"]:
        print(f"  Note: {note}")
    print(f"\nVERDICT: {r['verdict']}")

# ___________________________________________________________________________________________________________________________________________
def main(patient=fp.PATIENT, days=None, show_plots=False, n_samples=N_SAMPLES, seed=0):
    try:
        result = validate(patient, days, n_samples, seed, make_figures=show_plots)
    except (ValueError, FileNotFoundError) as exc:
        print(exc)
        return None
    print_report(result)
    if show_plots and result["figures"]:
        plt.show()
    return result

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--days', type=int, nargs='+', default=None,
                    help='day numbers to validate on (default: days not yet used for fitting)')
    ap.add_argument('--plot', action='store_true', help='show a figure per day at the end')
    ap.add_argument('--samples', type=int, default=N_SAMPLES, help='simulations per day for the prediction band')
    ap.add_argument('--seed', type=int, default=0, help='random seed of the prediction band')
    args = ap.parse_args()
    main(patient=args.patient, days=args.days, show_plots=args.plot, n_samples=args.samples, seed=args.seed)