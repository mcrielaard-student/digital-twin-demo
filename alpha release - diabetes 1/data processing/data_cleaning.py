
import pandas as pd
from pathlib import Path

from data_laden import (
    glucose,
    activity,
    bolus
)


# 1. Define output folder

project_dir = Path(__file__).resolve().parent.parent

processed_dir = project_dir / "data" / "processed"

processed_dir.mkdir(parents=True, exist_ok=True)


# 2. Clean glucose data

glucose_clean = glucose.copy()

# Convert timestamps and glucose values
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


# 3. Resolve conflicting glucose measurements

# Check whether multiple different glucose values exist
# for the same participant at the same timestamp

before = len(glucose_clean)

conflicting_timestamps = glucose_clean.duplicated(
    subset=["participant_id", "bg_ts"],
    keep=False
).sum()

# Calculate the mean glucose value for each timestamp
# This creates one glucose value per participant per timestamp

glucose_clean = (
    glucose_clean
    .groupby(
        ["participant_id", "bg_ts"],
        as_index=False
    )
    .agg({"value": "mean"})
)

conflicting_rows_resolved = before - len(glucose_clean)

glucose_clean = glucose_clean.sort_values(
    ["participant_id", "bg_ts"]
).reset_index(drop=True)

print("Rows with conflicting timestamps:", conflicting_timestamps)
print("Rows combined using mean:", conflicting_rows_resolved)


# 4. Keep existing CGM gaps

# No interpolation is performed.
# Missing time intervals remain missing.

print("CGM gaps have been left unchanged.")


# 5. Clean activity data

activity_clean = activity.copy()

# Convert activity timestamps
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


# 6. Clean bolus insulin data

bolus_clean = bolus.copy()

# Convert timestamps and doses
bolus_clean["bolus_ts"] = pd.to_datetime(
    bolus_clean["bolus_ts"],
    dayfirst=True,
    errors="coerce"
)

bolus_clean["bolus_dose"] = pd.to_numeric(
    bolus_clean["bolus_dose"],
    errors="coerce"
)

# Check groups with multiple bolus records
# for the same participant at the same timestamp

zero_rows_removed = 0

for (participant, timestamp), group in bolus_clean.groupby(
    ["participant_id", "bolus_ts"],
    dropna=False
):

    # Only check groups with multiple records
    if len(group) <= 1:
        continue

    # Check whether the group contains both zero and non-zero doses
    doses = group["bolus_dose"]

    has_zero = (doses == 0).any()
    has_nonzero = ((doses.notna()) & (doses != 0)).any()

    # Remove zero-dose records only when a non-zero dose
    # is also registered at the same timestamp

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


# 7. Save cleaned datasets

glucose_clean.to_csv(
    processed_dir / "glucose_clean.csv",
    index=False
)

activity_clean.to_csv(
    processed_dir / "activity_clean.csv",
    index=False
)

bolus_clean.to_csv(
    processed_dir / "bolus_clean.csv",
    index=False
)


# 8. Display cleaning results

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
