
import pandas as pd
from pathlib import Path


# Define project paths

project_dir = Path(__file__).resolve().parent.parent
raw_dir = project_dir / "data" / "raw" / "T1D-UOM"


# Load CSV files from a folder

def load_folder(folder, id_prefix):

    files = sorted(folder.glob("*.csv"))

    if not files:
        raise FileNotFoundError(
            f"No CSV files found in {folder}"
        )

    data_list = []

    for file in files:

        df = pd.read_csv(file)

        # Get participant ID from filename
        participant_id = file.stem.replace(
            id_prefix, "UoM"
        )

        df["participant_id"] = participant_id

        data_list.append(df)

    return pd.concat(
        data_list,
        ignore_index=True
    )


# Load participant data

bmi = pd.read_csv(
    raw_dir / "Demographics" / "UoMBMI.csv"
)

metadata = pd.read_csv(
    raw_dir / "Article Metadata" / "participant_metadata.csv"
)


# Load activity data

activity = load_folder(
    raw_dir / "Activity Data",
    "UoMActivity"
)


# Load glucose data

glucose = load_folder(
    raw_dir / "Glucose Data",
    "UoMGlucose"
)


# Load basal insulin data

basal = load_folder(
    raw_dir / "Insulin Data" / "Basal Data",
    "UoMBasal"
)


# Load bolus insulin data

bolus = load_folder(
    raw_dir / "Insulin Data" / "Bolus Data",
    "UoMBolus"
)


# Load carbohydrate data

carbs = load_folder(
    raw_dir / "Nutrition Data",
    "UoMCarbs"
)


# Standardize participant IDs

def clean_participant_id(df):

    df = df.copy()

    ids = df["participant_id"].astype(str).str.extract(
        r"(\d{4})"
    )[0]

    df["participant_id"] = ids.apply(
        lambda x: f"UoM{x}" if pd.notna(x) else pd.NA
    )

    return df


# Apply to all datasets

glucose = clean_participant_id(glucose)
activity = clean_participant_id(activity)
basal = clean_participant_id(basal)
bolus = clean_participant_id(bolus)
carbs = clean_participant_id(carbs)
bmi = clean_participant_id(bmi)
metadata = clean_participant_id(metadata)


# Check loaded datasets

datasets = {
    "Glucose": glucose,
    "Activity": activity,
    "Basal": basal,
    "Bolus": bolus,
    "Carbs": carbs,
    "BMI": bmi,
    "Metadata": metadata
}

print("\nDATA LOADING OVERVIEW")

for name, df in datasets.items():

    print(
        f"{name}: {len(df)} rows, "
        f"{df['participant_id'].nunique()} participants"
    )

print("\nData loading successful!")
