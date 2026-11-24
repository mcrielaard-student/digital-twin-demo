
import pandas as pd
from pathlib import Path

from data_laden import (
    glucose,
    activity,
    basal,
    bolus,
    carbs,
    bmi,
    metadata
)


# 1. Prepare datasets

datasets = {
    "Glucose": (glucose, "bg_ts"),
    "Activity": (activity, "activity_ts"),
    "Basal": (basal, "basal_ts"),
    "Bolus": (bolus, "bolus_ts"),
    "Carbs": (carbs, "meal_ts"),
    "BMI": (bmi, None),
    "Metadata": (metadata, None)
}

# Make copies and prepare timestamps

prepared = {}

for name, (df, timestamp_col) in datasets.items():

    df = df.copy()

    if "participant_id" not in df.columns:
        raise ValueError(f"{name} has no participant_id column.")

    if timestamp_col is not None:

        if timestamp_col not in df.columns:
            raise ValueError(
                f"{name} has no column called {timestamp_col}."
            )

        df[timestamp_col] = pd.to_datetime(
            df[timestamp_col],
            dayfirst=True,
            errors="coerce"
        )

    prepared[name] = df


# 2. General data quality overview

print("\nDATA QUALITY OVERVIEW")

overview = []

for name, (df, timestamp_col) in datasets.items():

    overview.append({
        "Dataset": name,
        "Rows": len(df),
        "Columns": len(df.columns),
        "Missing cells": df.isna().sum().sum(),
        "Exact duplicates": df.duplicated().sum()
    })

overview_df = pd.DataFrame(overview)

print(overview_df.to_string(index=False))


# 3. Missing values per column

print("\nMISSING VALUES PER COLUMN")

for name, df in prepared.items():

    print(f"\n{name}")

    missing = df.isna().sum()
    missing = missing[missing > 0]

    if missing.empty:
        print("No missing values")
    else:
        print(missing.to_string())


# 4. Duplicate measurements and timestamps

print("\nDUPLICATE CHECK")

duplicate_results = []

for name, (df, timestamp_col) in datasets.items():

    data = prepared[name]

    for participant, group in data.groupby("participant_id"):

        result = {
            "participant_id": participant,
            f"{name}_exact_duplicates": group.duplicated().sum()
        }

        if timestamp_col is not None:

            result[f"{name}_duplicate_timestamps"] = (
                group.duplicated(
                    subset=[timestamp_col]
                ).sum()
            )

            result[f"{name}_missing_timestamps"] = (
                group[timestamp_col].isna().sum()
            )

        duplicate_results.append(result)

duplicate_table = pd.DataFrame(duplicate_results)

print(
    duplicate_table.groupby("participant_id")
    .sum(numeric_only=True)
    .to_string()
)


# 5. Quality per participant

participant_ids = sorted(
    set().union(
        *[
            set(df["participant_id"].dropna().unique())
            for df in prepared.values()
        ]
    )
)

quality_summary = pd.DataFrame(
    index=pd.Index(participant_ids, name="participant_id")
)

for name, (original_df, timestamp_col) in datasets.items():

    df = prepared[name]

    grouped = df.groupby("participant_id")

    quality_summary[f"{name}_rows"] = grouped.size()

    quality_summary[f"{name}_missing_cells"] = (
        grouped.apply(
            lambda group: group.isna().sum().sum()
        )
    )

    quality_summary[f"{name}_exact_duplicates"] = (
        grouped.apply(
            lambda group: group.duplicated().sum()
        )
    )

    if timestamp_col is not None:

        quality_summary[f"{name}_duplicate_timestamps"] = (
            grouped.apply(
                lambda group: group.duplicated(
                    subset=[timestamp_col]
                ).sum()
            )
        )

        quality_summary[f"{name}_missing_timestamps"] = (
            grouped[timestamp_col].apply(
                lambda values: values.isna().sum()
            )
        )


# 6. CGM measurement intervals

glucose_check = prepared["Glucose"].copy()

glucose_check["value"] = pd.to_numeric(
    glucose_check["value"],
    errors="coerce"
)

cgm_results = []

for participant, group in glucose_check.groupby("participant_id"):

    timestamps = (
        group["bg_ts"]
        .dropna()
        .drop_duplicates()
        .sort_values()
    )

    intervals = (
        timestamps.diff().dt.total_seconds() / 60
    ).dropna()

    cgm_results.append({
        "participant_id": participant,

        "CGM_intervals_under_5_min": (
            ((intervals > 0) & (intervals < 5)).sum()
        ),

        "CGM_intervals_5_min": (
            (intervals == 5).sum()
        ),

        "CGM_intervals_over_5_min": (
            (intervals > 5).sum()
        ),

        "CGM_gaps_over_10_min": (
            (intervals > 10).sum()
        ),

        "CGM_gaps_over_15_min": (
            (intervals > 15).sum()
        ),

        "CGM_median_interval_min": intervals.median(),

        "CGM_largest_gap_min": intervals.max()
    })

cgm_summary = pd.DataFrame(cgm_results)

if not cgm_summary.empty:

    quality_summary = quality_summary.join(
        cgm_summary.set_index("participant_id")
    )


# 7. Activity data check

activity_check = prepared["Activity"].copy()

activity_check["activity_type"] = (
    activity_check["activity_type"]
    .astype(str)
    .str.upper()
)

activity_check["duration_s"] = pd.to_numeric(
    activity_check["duration_s"],
    errors="coerce"
)

activity_results = []

for participant, group in activity_check.groupby("participant_id"):

    running = group[
        group["activity_type"].str.contains(
            "RUN", na=False
        )
    ]

    timestamps = (
        group["activity_ts"]
        .dropna()
        .drop_duplicates()
        .sort_values()
    )

    intervals = (
        timestamps.diff().dt.total_seconds() / 60
    ).dropna()

    activity_results.append({
        "participant_id": participant,
        "Running_records": len(running),
        "Running_duration_min": (
            running["duration_s"].sum() / 60
        ),
        "Activity_median_interval_min": intervals.median(),
        "Activity_gaps_over_15_min": (
            intervals > 15
        ).sum()
    })

activity_summary = pd.DataFrame(activity_results)

if not activity_summary.empty:

    quality_summary = quality_summary.join(
        activity_summary.set_index("participant_id")
    )


# 8. Check CGM gaps during running

running_activity = activity_check[
    activity_check["activity_type"].str.contains(
        "RUN", na=False
    )
].copy()

running_activity["run_end"] = (
    running_activity["activity_ts"]
    + pd.to_timedelta(
        running_activity["duration_s"],
        unit="s"
    )
)

running_gap_results = []

for participant, group in glucose_check.groupby("participant_id"):

    group = group.sort_values("bg_ts").copy()

    group["previous_ts"] = group["bg_ts"].shift(1)

    group["gap_min"] = (
        group["bg_ts"] - group["previous_ts"]
    ).dt.total_seconds() / 60

    large_gaps = group[
        group["gap_min"] > 15
    ]

    patient_running = running_activity[
        running_activity["participant_id"] == participant
    ]

    running_gap_count = 0

    for _, gap in large_gaps.iterrows():

        gap_start = gap["previous_ts"]
        gap_end = gap["bg_ts"]

        for _, run in patient_running.iterrows():

            if (
                gap_start < run["run_end"]
                and gap_end > run["activity_ts"]
            ):

                running_gap_count += 1
                break

    running_gap_results.append({
        "participant_id": participant,
        "CGM_gaps_during_running": running_gap_count
    })

running_gap_summary = pd.DataFrame(running_gap_results)

quality_summary = quality_summary.join(
    running_gap_summary.set_index("participant_id")
)


# 9. Display quality per participant

quality_summary = quality_summary.fillna(0)

print("\nQUALITY PER PARTICIPANT")

columns = [
    "Glucose_rows",
    "Glucose_missing_cells",
    "Glucose_exact_duplicates",
    "Glucose_duplicate_timestamps",
    "CGM_gaps_over_10_min",
    "CGM_gaps_over_15_min",
    "Activity_rows",
    "Activity_exact_duplicates",
    "Activity_duplicate_timestamps",
    "Running_records",
    "Basal_rows",
    "Basal_missing_cells",
    "Basal_exact_duplicates",
    "Basal_duplicate_timestamps",
    "Bolus_rows",
    "Bolus_missing_cells",
    "Bolus_exact_duplicates",
    "Bolus_duplicate_timestamps",
    "Carbs_rows",
    "Carbs_missing_cells",
    "Carbs_exact_duplicates",
    "Carbs_duplicate_timestamps",
    "BMI_rows",
    "BMI_missing_cells",
    "Metadata_rows",
    "Metadata_missing_cells",
    "CGM_gaps_during_running"
]

available_columns = [
    col for col in columns
    if col in quality_summary.columns
]

participant_table = quality_summary[
    available_columns
].reset_index()

print(
    participant_table.to_string(
        index=False,
        float_format=lambda x: f"{x:.1f}"
    )
)


# 10. Participants for initial testing

print("\nPARTICIPANTS FOR INITIAL TESTING")

candidates = participant_table[
    (participant_table["Glucose_rows"] > 0) &
    (participant_table["Bolus_rows"] > 0) &
    (participant_table["Carbs_rows"] > 0)
].copy()

candidates = candidates.sort_values(
    by=["CGM_gaps_over_15_min", "Glucose_rows"],
    ascending=[True, False]
)

print(
    candidates[
        [
            "participant_id",
            "Glucose_rows",
            "Bolus_rows",
            "Carbs_rows",
            "CGM_gaps_over_15_min",
            "CGM_gaps_during_running"
        ]
    ].head(5).to_string(index=False)
)


# 11. Save quality reports

project_dir = Path(__file__).resolve().parent.parent

processed_dir = project_dir / "data" / "processed"

processed_dir.mkdir(parents=True, exist_ok=True)

overview_df.to_csv(
    processed_dir / "data_quality_overview.csv",
    index=False
)

participant_table.to_csv(
    processed_dir / "data_quality_per_participant.csv",
    index=False
)

print("\nData quality assessment completed!")
print("Results saved in data/processed.")
