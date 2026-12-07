import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import csv

patient = "2309"

# ----------------------------------------------------------------------------------------------
# PATHS
# The script looks upward from its own location for the first folder that contains
# data/processed/T1D-UOM (or data/raw/T1D-UOM). That folder is the project root ("AA Final model").
# If this ever picks the wrong folder, fill in PROJECT_ROOT_OVERRIDE, e.g.
#   PROJECT_ROOT_OVERRIDE = Path(r"C:\Users\20234676\OneDrive - TU Eindhoven\Courses Year 4\Q1\Digital twin\GitHub\digital-twin-demo\AA Final model")
# ----------------------------------------------------------------------------------------------
PROJECT_ROOT_OVERRIDE = None

SCRIPT_DIR = Path(__file__).resolve().parent


def find_project_root() -> Path:
    if PROJECT_ROOT_OVERRIDE is not None:
        return Path(PROJECT_ROOT_OVERRIDE)
    for cand in [SCRIPT_DIR, *SCRIPT_DIR.parents]:
        if (cand / "data" / "processed" / "T1D-UOM").is_dir() or (cand / "data" / "raw" / "T1D-UOM").is_dir():
            return cand
    print("WARNING: no folder with data/processed/T1D-UOM found above the script; "
          "using the parent of the script folder. Set PROJECT_ROOT_OVERRIDE if this is wrong.")
    return SCRIPT_DIR.parent


PROJECT_ROOT = find_project_root()

clean_dir = PROJECT_ROOT / "data" / "processed" / "T1D-UOM"   # cleaned files: UoM<Kind><pid>_clean.csv (Activity, Glucose, Bolus)
raw_dir = PROJECT_ROOT / "data" / "raw" / "T1D-UOM"           # original files, used for everything that is not cleaned yet (Basal, Nutrition, BMI)
output_dir = PROJECT_ROOT / "data" / "processed"

patient_data_dir = output_dir / "data_patients"         # Output location for data_patient[pid]_day[m].csv and input_patient[pid]_day[m].csv
overview_dir = output_dir / "day_overviews"             # Output location for day_overview_patient[pid].csv
parameter_dir = PROJECT_ROOT / "parameters"             # Output location for parameters_patient[pid].csv
standard_parameters_file = parameter_dir / "parameters_standard.csv"    # Input format for parameters_patient[pid].csv

# Timestamp formats that are tried in this order: cleaned files use ISO (2023-10-01 00:04:00),
# the original files use DD/MM/YYYY (01/10/2023 00:04).
DATE_FORMATS = ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M"]
mgdl_per_mmol = 18.0
max_glucose_interpolate = 3            # assuming that glucose changes linearly; maybe we should check the value of three, I just thought it would be a good baseline value
max_basal_hold = pd.Timedelta("24h")   # Pump basal files log a rate when it CHANGES (2304/2308/2309: only 6-8 rows per day, up to 11 h apart), so the last rate stays valid until the next row. 60 min gave 0 usable days for those pumps; with 12 h or more every day passes. Beyond 24 h without a row the rate is treated as unknown.
# Long-acting basal insulin (type L, pen users): the dataset holds ONE DOSE in U per injection, not a rate in U/h.
# Every dose D is spread evenly over 24 h (D/24 U/h from the injection time); doses that overlap in time are added up.
long_acting_duration = pd.Timedelta("24h")
long_acting_same_cycle = pd.Timedelta("18h")   # an injection >= 18 h after the previous one belongs to the next daily cycle: the earlier dose stops when it starts (no doubling). Closer together (e.g. an extra small morning dose) = both doses are added.
long_acting_bridge = pd.Timedelta("3h")   # gap between two doses of at most 3 h (injection a bit late) -> hold last rate; longer gaps (= no injection logged) stay empty
min_coverage = 0.90                    # min fraction of the day covered (glucose (missing = empty), basal (missing =value of neighbour), activity (missing = rest; 1 MET)) -> max of 2,4 hours can be missed. If the fitting quality is bad -> change this value!!

# MET -> CPM anchor points from Table 1 (rest/low/moderate/high boundaries)
MET_anchors = [1.0, 2.0, 3.0, 6.0]
CPM_anchors = [0.0, 1500.0, 2296.0, 5800.0]
PA_MET_threshold = 3.0                 # moderate intensity and up



def met_to_cpm(met):
    """Piecewise-linear MET -> CPM through the category boundaries; extrapolated above 6 MET."""
    met = np.asarray(met, dtype=float)
    cpm = np.interp(met, MET_anchors, CPM_anchors)
    slope = (CPM_anchors[-1] - CPM_anchors[-2]) / (MET_anchors[-1] - MET_anchors[-2])
    return np.where(met > MET_anchors[-1], CPM_anchors[-1] + (met - MET_anchors[-1]) * slope, cpm)


def find_file(roots, kind: str, pid: str) -> Path:
    """
    Finds the file for one data source. A cleaned file (UoM<kind><pid>_clean*.csv) is always preferred;
    if there is none, the original file (UoM<kind><pid>.csv) is used. Searches all subfolders of all roots.
    """
    for label, pattern in (("clean", f"UoM{kind}{pid}_clean*.csv"), ("raw", f"UoM{kind}{pid}.csv")):
        for root in roots:
            if not root.is_dir():
                continue
            hits = sorted(root.rglob(pattern))
            if hits:
                print(f"{kind:10s}[{label:5s}] {hits[0]}")
                if len(hits) > 1:
                    print(f"   WARNING: {len(hits)} files found in {root}, ignoring: {[str(h) for h in hits[1:]]}")
                return hits[0]
    searched = [str(r) for r in roots]
    raise FileNotFoundError(
        f"No file for {kind} of patient {pid}: looked for UoM{kind}{pid}_clean*.csv and UoM{kind}{pid}.csv in {searched}. "
        f"Check the folders (raw_dir / clean_dir) and the patient number.")


def parse_ts(series: pd.Series) -> pd.Series:
    """Try each known timestamp format; fail loudly (with an example) if none fits."""
    for fmt in DATE_FORMATS:
        try:
            return pd.to_datetime(series, format=fmt)
        except (ValueError, TypeError):
            continue
    raise ValueError(f"Unknown timestamp format, example: {series.iloc[0]!r}. Add it to DATE_FORMATS.")


def read(path: Path, ts_col: str, **kw) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", **kw)
    df["t"] = parse_ts(df[ts_col])
    return df.sort_values("t").reset_index(drop=True)


def hold_short_gaps(s: pd.Series, max_gap: int) -> pd.Series:
    """Forward-fill gaps that are at most max_gap samples long; a longer gap stays completely empty."""
    gap_id = s.notna().cumsum()
    gap_len = s.isna().astype(int).groupby(gap_id).transform("sum")
    return s.ffill().where(~(s.isna() & (gap_len > max_gap)), np.nan)


def long_acting_rate(ba: pd.DataFrame, grid: pd.DatetimeIndex) -> pd.Series:
    """
    Basal rate in U/h on the 1-min grid for patients on long-acting insulin.
    An injection of D units acts as D/24 U/h from the injection time for 24 h, but stops earlier when the next daily
    injection (>= `long_acting_same_cycle` later) is given. Doses that are closer together are added up (so an extra,
    smaller dose on the same day is counted too). A gap of at most `long_acting_bridge` between two doses is bridged;
    a longer gap (no injection logged) stays empty, so that day gets a low basal coverage.
    """
    step = ba.basal_dose.values / (long_acting_duration / pd.Timedelta("1h"))      # U/h per dose
    t = pd.DatetimeIndex(ba.t)
    end = t + long_acting_duration
    j = t.searchsorted(t + long_acting_same_cycle)             # first injection at least 18 h after this one
    nxt = t[np.minimum(j, len(t) - 1)]
    end = pd.DatetimeIndex(np.where((j < len(t)) & (nxt < end), nxt, end))          # stop early if that one comes before 24 h
    events = pd.concat([pd.Series(step, index=t.floor("min")),                      # dose starts
                        pd.Series(-step, index=end.floor("min"))])                  # dose ends
    events = events.groupby(level=0).sum().sort_index()
    rate = events.cumsum().reindex(grid, method="ffill").fillna(0.0)
    rate = rate.where(rate > 1e-9, np.nan)                                          # no active dose = unknown
    return hold_short_gaps(rate, int(long_acting_bridge / pd.Timedelta("1min")))


def build_series(roots, pid: str):
    """Return (glucose on 5-min grid, inputs on 1-min grid)."""
    # glucose: several overlapping streams -> mean per 5-min bin
    g = read(find_file(roots, "Glucose", pid), "bg_ts")
    glc = g.groupby(g.t.dt.floor("5min")).value.mean()

    # bolus: sum per minute (file has duplicate timestamps with 0.0 entries)
    bo = read(find_file(roots, "Bolus", pid), "bolus_ts")
    u = bo.groupby(bo.t.dt.floor("min")).bolus_dose.sum()

    # basal: rate (U/h); step function -> hold last value
    ba = read(find_file(roots, "Basal", pid), "basal_ts", usecols=["basal_ts", "basal_dose", "insulin_kind"])
    kinds = ba.insulin_kind.value_counts().to_dict()
    print(f"Basal insulin kinds: {kinds}")
    if set(kinds) not in ({"R"}, {"L"}):
        raise ValueError(f"Basal file of patient {pid} has insulin kinds {kinds}; expected only R (pump, U/h) "
                         f"or only L (long-acting dose, U). Decide how to treat this patient.")
    long_acting = set(kinds) == {"L"}
    ba = ba.drop_duplicates("t", keep="last")[["t", "basal_dose"]]
    if long_acting:
        gaps_h = ba.t.diff().dt.total_seconds().div(3600)
        print(f"   Long-acting insulin: {len(ba)} injections, median interval {gaps_h.median():.1f} h, "
              f"{int((gaps_h > 30).sum())} intervals > 30 h (days without a logged injection). "
              f"Each dose is spread over {long_acting_duration / pd.Timedelta('1h'):.0f} h (dose/24 U/h); doses less than "
              f"{long_acting_same_cycle / pd.Timedelta('1h'):.0f} h apart are added up.")

    # meals: carbs per minute
    n = read(find_file(roots, "Nutrition", pid), "meal_ts")
    meal = n.groupby(n.t.dt.floor("min")).carbs_g.sum()

    # activity: 2 rows per 15 min (e.g. WALKING + SEDENTARY) -> 1 value per slot
    a = read(find_file(roots, "Activity", pid), "activity_ts")
    a["w"] = a.active_time_s.clip(lower=1)
    a["mw"] = a.met * a.w
    slot = a.groupby("t").agg(mw=("mw", "sum"), w=("w", "sum"))
    slot["met"] = slot.mw / slot.w                      # time-weighted mean MET of the 15-min slot

    start = min(glc.index.min(), ba.t.min()).floor("D")
    end = glc.index.max().ceil("D")

    g5 = pd.DataFrame(index=pd.date_range(start, end, freq="5min", inclusive="left"))

    s = glc.reindex(g5.index)
    filled = s.interpolate(limit_area="inside")          # fill everything between two measurements
    gap_id = s.notna().cumsum()                          # number each "measurement + empty cells after it"
    gap_len = s.isna().astype(int).groupby(gap_id).transform("sum")   # length of the gap
    g5["Glc"] = filled.where(~(s.isna() & (gap_len > max_glucose_interpolate)), np.nan)

    grid = pd.date_range(start, end, freq="min", inclusive="left")
    m1 = pd.DataFrame(index=grid)
    m1["u"] = u.reindex(grid)
    m1["meal"] = meal.reindex(grid)
    m1["has_meal_log"] = m1["meal"].notna()
    if long_acting:
        m1["ub"] = long_acting_rate(ba, grid).values                                   # U/h
    else:
        m1["ub"] = pd.merge_asof(pd.DataFrame({"t": grid}), ba, on="t",
                                 direction="backward", tolerance=max_basal_hold).basal_dose.values   # U/h
    m1["MET"] = slot.met.reindex(grid, method="ffill", limit=14)   # slot covers 15 minutes
    return g5, m1


def initialize_patient_parameters(pid: str, weight: float):
    """
    Create a patient-specific parameter file by copying the standard parameters and replacing the standard weight with the patient's weight.
    Existing patient parameter files are NEVER overwritten.
    """
    parameter_dir.mkdir(parents=True, exist_ok=True)

    patient_file = parameter_dir / f"parameters_patient{pid}.csv"

    # Safety check: never overwrite existing patient parameters
    if patient_file.exists():
        print(
            f"WARNING: {patient_file.name} already exists. "
            "Skipping parameter initialization to protect "
            "existing personalized parameters."
        )
        return

    if not standard_parameters_file.exists():
        raise FileNotFoundError(
            f"Standard parameter file not found: "
            f"{standard_parameters_file}"
        )

    # Read the standard parameter file
    with standard_parameters_file.open(
        "r", newline="", encoding="utf-8-sig"
    ) as f:
        rows = list(csv.reader(f, delimiter=";"))

    # Validate the parameter file
    if any(len(row) != 2 for row in rows):
        raise ValueError(
            "Invalid standard parameter file: expected two columns "
            "separated by semicolons."
        )

    weight_rows = [i for i, row in enumerate(rows) if row[0] == "w"]

    if len(weight_rows) != 1:
        raise ValueError(
            "Standard parameter file must contain exactly one 'w' entry."
        )

    # Replace standard weight with patient weight
    rows[weight_rows[0]][1] = f"{float(weight):g}"          # 64.0 -> 64, 88.9 -> 88.9

    # Exclusive file creation: fails if another process has created it since the existence check above.
    try:
        with patient_file.open(
            "x", newline="", encoding="utf-8"
        ) as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerows(rows)

    except FileExistsError:
        print(
            f"WARNING: {patient_file.name} was created by another process. "
            "Skipping to protect existing parameters."
        )
        return

    print(f"Initialized patient parameters: {patient_file}")


def find_weight(roots, pid: str) -> float:
    """Weight (kg) from UoMBMI.csv (original or cleaned)."""
    for root in roots:
        if not root.is_dir():
            continue
        hits = sorted(root.rglob("UoMBMI*.csv"))
        if hits:
            print(f"{'BMI':10s}        {hits[0]}")
            bmi = pd.read_csv(hits[0], encoding="utf-8-sig")
            rows = bmi[bmi.participant_id.str.replace(" ", "") == f"UoM{pid}"]
            if rows.empty:
                raise ValueError(f"Patient {pid} is not in {hits[0].name} (no weight known).")
            return rows.iloc[0].weight_kg
    raise FileNotFoundError(f"UoMBMI.csv not found in {[str(r) for r in roots]}")


def process(roots, pid: str, out: Path):
    g5, m1 = build_series(roots, pid)
    w = find_weight(roots, pid)

    # Create patient-specific output directory
    patient_dir = out / "data_patients" / f"patient{pid}"
    patient_dir.mkdir(parents=True, exist_ok=True)

    # Create day overview directory
    overview_dir = out / "day_overviews"
    overview_dir.mkdir(parents=True, exist_ok=True)

    rows, m = [], 0
    for day, d in m1.groupby(m1.index.floor("D")):
        if len(d) != 1440:
            continue
        gd = g5.loc[day:day + pd.Timedelta("23h59min")]
        cov = dict(
            date=day.date(),
            glc_cov=gd.Glc.notna().mean(),
            basal_cov=d.ub.notna().mean(),
            act_cov=d.MET.notna().mean(),
            n_bolus=int((d.u.fillna(0) > 0).sum()),
            n_meals=int(d.has_meal_log.sum()),
            carbs_g=float(d.meal.fillna(0).sum()),
        )
        reasons = []
        if cov["glc_cov"] < min_coverage: reasons.append("glucose")
        if cov["basal_cov"] < min_coverage: reasons.append("basal")
        if cov["act_cov"] < min_coverage: reasons.append("activity")
        if cov["n_bolus"] == 0: reasons.append("no bolus")
        if cov["n_meals"] == 0 or cov["carbs_g"] == 0: reasons.append("no meals/carbs logged")
        cov["usable"] = not reasons
        cov["excluded_because"] = ", ".join(reasons)
        cov["G0_mgdl"] = round(gd.Glc.dropna().iloc[0] * mgdl_per_mmol, 1) if gd.Glc.notna().any() else np.nan
        cov["warning_few_meals"] = cov["usable"] and cov["n_meals"] < 3

        if cov["usable"]:
            m += 1
            data = pd.DataFrame({"time": np.arange(0, 1440, 5),
                                 "Glc": (gd.Glc * mgdl_per_mmol).round(1).values})
            met = d.MET.fillna(1.0)                      # remaining gaps (<10%) = rest
            ub = d.ub.ffill().bfill().fillna(0)
            inp = pd.DataFrame({
                "time": np.arange(1440),
                "u": (d.u.fillna(0) * 1e6).round(0).values,
                "ub": (ub * 1e6 / 60).round(3).values,
                "AC": met_to_cpm(met).round(1),
                "PA": (met >= PA_MET_threshold).astype(int).values,
                "meal": (d.meal.fillna(0) * 1000).values,
            })
            data.to_csv(patient_dir / f"data_patient{pid}_day{m}.csv", index=False)
            inp.to_csv(patient_dir / f"input_patient{pid}_day{m}.csv", index=False)

        cov["day_M"] = m if cov["usable"] else ""
        rows.append(cov)

    ov = pd.DataFrame(rows)
    ov.round(3).to_csv(overview_dir / f"day_overview_patient{pid}.csv", index=False)

    # Initialize patient parameters (only if they don't already exist)
    initialize_patient_parameters(pid, w)
    return ov


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--patient", default=patient, help="e.g. 2301")
    ap.add_argument("--clean", default=clean_dir, type=Path, help="folder with the cleaned files")
    ap.add_argument("--raw", default=raw_dir, type=Path, help="folder with the original files")
    ap.add_argument("--output", default=output_dir, type=Path)
    args = ap.parse_args()

    print(f"Project root : {PROJECT_ROOT}")
    print(f"Clean data   : {args.clean}  (exists: {args.clean.is_dir()})")
    print(f"Raw data     : {args.raw}  (exists: {args.raw.is_dir()})")
    print(f"Patient      : {args.patient}\n")

    out = args.output
    ov = process([args.clean, args.raw], args.patient, out)
    print(f"\nOutput saved in: {out / 'data_patients' / ('patient' + args.patient)}")
    print(f"{int(ov.usable.sum())} usable days of {len(ov)} calendar days")
    print(ov[~ov.usable].excluded_because.value_counts().to_string())