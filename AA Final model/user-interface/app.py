from datetime import datetime
import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

NUTRITION_COLUMNS = [
    "meal_ts",
    "meal_type",
    "meal_tag",
    "carbs_g",
    "prot_g",
    "fat_g",
    "fibre_g",
]

SIM_SCRIPT_NAME = "glucose_prediction.py"  # Pas aan naar de exacte bestandsnaam van je simulatiescript


def find_nutrition_dir() -> Path:
    """Locate the existing Nutrition Data folder under data/raw/T1D-UOM."""
    here = Path(__file__).resolve().parent
    search_roots = [here, *here.parents]
    candidates = []
    for root in search_roots:
        candidates.append(root / "data" / "raw" / "T1D-UOM" / "Nutrition Data")
        candidates.append(root / "data" / r"raw\T1D-UOM" / "Nutrition Data")

    for cand in candidates:
        if cand.is_dir():
            return cand
    return here.parent / "data" / "raw" / "T1D-UOM" / "Nutrition Data"


def find_sim_script() -> Path | None:
    """Find the Deichmann simulation script near the Streamlit app."""
    here = Path(__file__).resolve().parent
    for cand in [
        here / SIM_SCRIPT_NAME,
        here.parent / SIM_SCRIPT_NAME,
        *here.glob(f"**/{SIM_SCRIPT_NAME}"),
    ]:
        if cand.is_file():
            return cand
    return None


def save_meals_to_uom_csv(meals: list[dict], pid: str, nutrition_dir: Path) -> Path:
    """Append/deduplicate UI meals into Nutrition Data/UoMNutrition<pid>.csv."""
    out_path = nutrition_dir / f"UoMNutrition{pid}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    new_df = pd.DataFrame(meals)[NUTRITION_COLUMNS].copy()
    for col in NUTRITION_COLUMNS:
        new_df[col] = new_df[col].fillna("")

    if out_path.exists():
        old_df = pd.read_csv(out_path, encoding="utf-8-sig", keep_default_na=False)
        for col in NUTRITION_COLUMNS:
            if col not in old_df.columns:
                old_df[col] = ""
        old_df = old_df[NUTRITION_COLUMNS]
        combined = pd.concat([old_df, new_df], ignore_index=True)
    else:
        combined = new_df

    combined = combined.drop_duplicates(
        subset=["meal_ts", "meal_tag", "carbs_g"],
        keep="last",
    )

    sort_ts = pd.to_datetime(combined["meal_ts"], format="%d/%m/%Y %H:%M", errors="coerce")
    combined = (
        combined.assign(_sort_ts=sort_ts)
        .sort_values("_sort_ts", na_position="last")
        .drop(columns=["_sort_ts"])
        .reset_index(drop=True)
    )

    combined.to_csv(out_path, index=False, encoding="utf-8")
    return out_path


def run_simulation_figures(sim_script: Path, pid: str, weight_kg: float) -> list[tuple[int, plt.Figure]]:
    """Load the simulation script without showing plots, override pid/weight, and build figures."""
    orig_show = plt.show
    plt.show = lambda *args, **kwargs: None
    try:
        spec = importlib.util.spec_from_file_location("deichmann_sim", sim_script)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load module spec from {sim_script}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Gebruik het gewicht en eventueel het patiëntnummer uit de UI
        mod.weight = float(weight_kg)
        mod.params["w"] = float(weight_kg)
        param_file = mod.PARAMETER_DIR / f"parameters_patient{pid}.csv"
        if param_file.exists():
            patient_params = (
                pd.read_csv(param_file, sep=";", header=None, names=["parameter", "value"])
                .set_index("parameter")["value"]
                .astype(float)
                .to_dict()
            )
            mod.PATIENT = pid
            mod.params = patient_params.copy()
            mod.params["w"] = float(weight_kg)
            mod.Gb = patient_params["Gb"]
            mod.Ib = patient_params["Ib"]

        results = mod.simulate_all()
        figures: list[tuple[int, plt.Figure]] = []

        for dur, curves in results.items():
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.axhspan(0, 3.9, color="red", alpha=0.15, label="Hypoglycemia zone (<3.9 mmol/L)")
            ax.axhline(3.9, color="red", linestyle="--", linewidth=1.5, label="Hypoglycemia threshold (3.9 mmol/L)")

            for label, g_vals in curves.items():
                ax.plot(np.arange(len(g_vals)), np.asarray(g_vals) / 18.0182, label=label)

            ax.axvspan(mod.pa_start, mod.pa_start + dur, color="grey", alpha=0.2, label="Running")
            ax.set_title(f"Predicted glucose during {dur} min running (patient {pid})")
            ax.set_xlabel("Time (minutes)")
            ax.set_ylabel("Glucose (mmol/L)")
            ax.set_ylim(0, 20)
            ax.margins(x=0)
            ax.grid(alpha=0.3)
            ax.legend()
            fig.tight_layout()
            figures.append((dur, fig))

        return figures
    finally:
        plt.show = orig_show


st.title("T1D Running Advisor")

st.write(
    "Enter your weight and recent meals. "
    "Activity, glucose, and insulin data are retrieved automatically."
)

# 1. Personal information
st.header("Personal information")

pid = st.text_input("Patient ID (pid)", value="2301").strip() or "2301"

weight = st.number_input(
    "Weight (kg)",
    min_value=30.0,
    max_value=200.0,
    value=70.0,
    step=0.5,
)

# 2. Meals
st.header("Meals")

if "meals" not in st.session_state:
    st.session_state["meals"] = []

with st.form("add_meal_form", clear_on_submit=True):
    col1, col2 = st.columns(2)
    with col1:
        meal_date = st.date_input("Date", value=datetime.today().date())
        meal_time = st.time_input(
            "Time",
            value=datetime.now().time().replace(second=0, microsecond=0),
        )
    with col2:
        carbs_g = st.number_input(
            "Carbohydrates (g)",
            min_value=0.0,
            max_value=300.0,
            value=40.0,
            step=1.0,
        )
        meal_tag = st.text_input(
            "Meal description (optional)",
            placeholder="e.g. Oatmeal",
        )

    submitted = st.form_submit_button("Add meal")

    if submitted:
        meal_dt = datetime.combine(meal_date, meal_time)
        st.session_state["meals"].append({
            "meal_ts": meal_dt.strftime("%d/%m/%Y %H:%M"),
            "meal_type": "",
            "meal_tag": meal_tag,
            "carbs_g": carbs_g,
            "prot_g": "",
            "fat_g": "",
            "fibre_g": "",
        })
        st.success(f"Added {carbs_g:.0f} g carbs at {meal_dt.strftime('%d/%m/%Y %H:%M')}")

nutrition_dir = find_nutrition_dir()

if st.session_state["meals"]:
    meals_df = pd.DataFrame(st.session_state["meals"])
    st.subheader("Logged meals")
    st.dataframe(meals_df[["meal_ts", "meal_tag", "carbs_g"]], use_container_width=True)

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        if st.button("Save meals to CSV"):
            try:
                saved_path = save_meals_to_uom_csv(st.session_state["meals"], pid, nutrition_dir)
                resolved_path = saved_path.resolve()
                st.success(f"Saved to: {resolved_path}")
                st.caption(f"File exists: {resolved_path.exists()}")
            except Exception as exc:
                st.error(f"Save failed: {exc}")
    with btn_col2:
        if st.button("Clear meals"):
            st.session_state["meals"] = []
            st.rerun()
else:
    st.info("No meals added yet.")

# 3. Get running advice
if st.button("Get running advice"):
    st.subheader("Your information")
    st.write(f"Patient ID: {pid}")
    st.write(f"Weight: {weight:.1f} kg")
    st.write(f"Logged meals: {len(st.session_state['meals'])}")

    if st.session_state["meals"]:
        total_carbs = sum(m["carbs_g"] for m in st.session_state["meals"])
        st.write(f"Total logged carbohydrates: {total_carbs:.0f} g")
        try:
            saved_path = save_meals_to_uom_csv(st.session_state["meals"], pid, nutrition_dir)
            st.caption(f"Meals synced to: {saved_path.resolve()}")
        except Exception as exc:
            st.error(f"Sync failed: {exc}")

    st.subheader("Running advice")
    st.success("Running is currently recommended.")
    st.write("Recommended duration: 30 minutes")
    st.write("Recommended intensity: Moderate")
    st.write("Estimated hypoglycemia risk: Low")

    st.subheader("Predicted glucose response")
    sim_script = find_sim_script()
    if sim_script is None:
        st.warning(f"Simulation script '{SIM_SCRIPT_NAME}' not found.")
    else:
        with st.spinner("Running glucose simulations..."):
            try:
                figures = run_simulation_figures(sim_script, pid, weight)
                tabs = st.tabs([f"{dur} min" for dur, _ in figures])
                for tab, (_, fig) in zip(tabs, figures):
                    with tab:
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
            except Exception as exc:
                st.error(f"Simulation failed: {exc}")