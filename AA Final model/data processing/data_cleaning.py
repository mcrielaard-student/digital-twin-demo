
import pandas as pd
from pathlib import Path

from data_laden import (
    glucose,
    activity,
    bolus
)


# 1. Define output folders

project_dir = Path(__file__).resolve().parent.parent

processed_dir = (
    project_dir / "data" / "processed" / "T1D-UOM"
)


# 2. Function to save data per participant

def save_per_participant(df, prefix, output_folder):

    output_folder.mkdir(parents=True, exist_ok=True)

    for participant, group in df.groupby("participant_id"):

        participant_number = participant.replace("UoM", "")

        filename = f"{prefix}{participant_number}_clean.csv"

        group.to_csv(
            output_folder / filename,
            index=False
        )

    print(f"Saved {df['participant_id'].nunique()} participant files.")


# 3. Clean glucose data

glucose_clean = glucose.copy()

glucose_clean["bg_ts"] = pd.to_datetime(
    glucose_clean["bg_ts"],
    dayfirst=True,
    errors="coerce"
)

glucose_clean["value"] = pd.to_numeric(
    glucose_clean["value"],
    errors="coerce"
)

# Remove rows without a valid timestamp or glucose value

glucose_clean = glucose_clean.dropna(
    subset=["participant_id", "bg_ts", "value"]
)

# Remove exact duplicate measurements

before = len(glucose_clean)

glucose_clean = glucose_clean.drop_duplicates(
    subset=["participant_id", "bg_ts", "value"]
)

exact_duplicates_removed = before - len(glucose_clean)

print("\nGLUCOSE CLEANING")
print("Exact duplicates removed:", exact_duplicates_removed)


# 4. Resolve conflicting glucose measurements

# Find timestamps with multiple different glucose values

conflicting = glucose_clean.duplicated(
    subset=["participant_id", "bg_ts"],
    keep=False
)

conflicting_data = glucose_clean[conflicting].copy()

# Keep measurements without conflicting timestamps

glucose_clean = glucose_clean[~conflicting].copy()

interpolated_values = []
unresolved_conflicts = 0

for (participant, timestamp), group in conflicting_data.groupby(
    ["participant_id", "bg_ts"]
):

    # Get original glucose data for this participant

    patient_data = glucose_clean_original = glucose[
        glucose["participant_id"] == participant
    ].copy()

    patient_data["bg_ts"] = pd.to_datetime(
        patient_data["bg_ts"],
        dayfirst=True,
        errors="coerce"
    )

    patient_data["value"] = pd.to_numeric(
        patient_data["value"],
        errors="coerce"
    )

    patient_data = patient_data.dropna(
        subset=["bg_ts", "value"]
    )

    # Remove the conflicting timestamp itself

    patient_data = patient_data[
        patient_data["bg_ts"] != timestamp
    ]

    # Remove exact duplicate timestamps for the search
    # so the closest surrounding measurement can be selected

    patient_data = patient_data.sort_values("bg_ts")

    before_data = patient_data[
        patient_data["bg_ts"] < timestamp
    ]

    after_data = patient_data[
        patient_data["bg_ts"] > timestamp
    ]

    # Interpolate only if measurements exist before and after

    if not before_data.empty and not after_data.empty:

        previous = before_data.iloc[-1]
        following = after_data.iloc[0]

        total_time = (
            following["bg_ts"] - previous["bg_ts"]
        ).total_seconds()

        elapsed_time = (
            timestamp - previous["bg_ts"]
        ).total_seconds()

        fraction = elapsed_time / total_time

        interpolated_glucose = (
            previous["value"]
            + fraction * (
                following["value"] - previous["value"]
            )
        )

        interpolated_values.append({
            "participant_id": participant,
            "bg_ts": timestamp,
            "value": interpolated_glucose
        })

    else:

        unresolved_conflicts += 1

        print(
            f"Could not interpolate: "
            f"{participant}, {timestamp}"
        )


# Add interpolated glucose measurements

interpolated_df = pd.DataFrame(interpolated_values)

glucose_clean = pd.concat(
    [glucose_clean, interpolated_df],
    ignore_index=True
)

glucose_clean = glucose_clean.sort_values(
    ["participant_id", "bg_ts"]
).reset_index(drop=True)

print("Conflicting timestamps interpolated:", len(interpolated_df))
print("Unresolved conflicting timestamps:", unresolved_conflicts)


# 5. Keep existing CGM gaps

# No interpolation is performed for ordinary missing time intervals.

print("Existing CGM gaps have been left unchanged.")


# 6. Clean activity data

activity_clean = activity.copy()

activity_clean["activity_ts"] = pd.to_datetime(
    activity_clean["activity_ts"],
    dayfirst=True,
    errors="coerce"
)

# Remove exact duplicate rows

before = len(activity_clean)

activity_clean = activity_clean.drop_duplicates()

activity_duplicates_removed = before - len(activity_clean)

activity_clean = activity_clean.sort_values(
    ["participant_id", "activity_ts"]
).reset_index(drop=True)

print("\nACTIVITY CLEANING")
print("Exact duplicate rows removed:", activity_duplicates_removed)


# 7. Clean bolus insulin data

bolus_clean = bolus.copy()

bolus_clean["bolus_ts"] = pd.to_datetime(
    bolus_clean["bolus_ts"],
    dayfirst=True,
    errors="coerce"
)

bolus_clean["bolus_dose"] = pd.to_numeric(
    bolus_clean["bolus_dose"],
    errors="coerce"
)

# Remove zero-dose records if a non-zero dose
# is also registered at the same timestamp

zero_rows_removed = 0

for (participant, timestamp), group in bolus_clean.groupby(
    ["participant_id", "bolus_ts"],
    dropna=False
):

    if len(group) <= 1:
        continue

    doses = group["bolus_dose"]

    has_zero = (doses == 0).any()

    has_nonzero = (
        doses.notna() & (doses != 0)
    ).any()

    if has_zero and has_nonzero:

        zero_indices = group.index[
            group["bolus_dose"] == 0
        ]

        bolus_clean = bolus_clean.drop(
            index=zero_indices
        )

        zero_rows_removed += len(zero_indices)

bolus_clean = bolus_clean.sort_values(
    ["participant_id", "bolus_ts"]
).reset_index(drop=True)

print("\nBOLUS CLEANING")
print("Zero-dose records removed:", zero_rows_removed)


# 8. Save cleaned data per participant

print("\nSAVING CLEANED DATA")

save_per_participant(
    glucose_clean,
    "UoMGlucose",
    processed_dir / "Glucose Data"
)

save_per_participant(
    activity_clean,
    "UoMActivity",
    processed_dir / "Activity Data"
)

save_per_participant(
    bolus_clean,
    "UoMBolus",
    processed_dir / "Insulin Data" / "Bolus Data"
)


# 9. Display cleaning results

print("\nCLEANING SUMMARY")

print(
    f"Glucose: {len(glucose)} -> {len(glucose_clean)} rows"
)

print(
    f"Activity: {len(activity)} -> {len(activity_clean)} rows"
)

print(
    f"Bolus: {len(bolus)} -> {len(bolus_clean)} rows"
)

print("\nCleaned datasets saved in:")
print(processed_dir)

print("\nData cleaning completed!")
