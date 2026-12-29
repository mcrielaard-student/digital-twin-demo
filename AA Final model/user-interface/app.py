from datetime import datetime
import os

import pandas as pd
import streamlit as st

st.title("T1D Running Advisor")

st.write(
    "Enter your weight and recent meals. "
    "Activity, glucose, and insulin data are retrieved automatically."
)

# 1. Personal information (only weight needed manually)
st.header("Personal information")

weight = st.number_input(
    "Weight (kg)",
    min_value=30.0,
    max_value=200.0,
    value=70.0,
    step=0.5,
)

# 2. Meals (stored in session_state so multiple meals can be added)
st.header("Meals")

if "meals" not in st.session_state:
    st.session_state["meals"] = []

with st.form("add_meal_form", clear_on_submit=True):
    col1, col2 = st.columns(2)
    with col1:
        meal_date = st.date_input("Date", value=datetime.today().date())
        meal_time = st.time_input("Time", value=datetime.now().time().replace(second=0, microsecond=0))
    with col2:
        carbs_g = st.number_input(
            "Carbohydrates (g)",
            min_value=0.0,
            max_value=300.0,
            value=40.0,
            step=1.0,
        )
        meal_tag = st.text_input("Meal description (optional)", placeholder="e.g. Oatmeal")

    submitted = st.form_submit_button("Add meal")

    if submitted:
        meal_dt = datetime.combine(meal_date, meal_time)
        st.session_state["meals"].append({
            "meal_ts": meal_dt.strftime("%d/%m/%Y %H:%M"),
            "meal_type": "",      # Optional: can be filled or left empty
            "meal_tag": meal_tag, # Empty string "" if not filled in
            "carbs_g": carbs_g,
            "prot_g": "",         # Kept empty ("") instead of 0
            "fat_g": "",
            "fibre_g": "",
        })
        st.success(f"Added {carbs_g:.0f} g carbs at {meal_dt.strftime('%d/%m/%Y %H:%M')}")

# Show added meals + clear button
if st.session_state["meals"]:
    meals_df = pd.DataFrame(st.session_state["meals"])
    st.subheader("Logged meals")
    st.dataframe(meals_df[["meal_ts", "meal_tag", "carbs_g"]], use_container_width=True)

    if st.button("Clear meals"):
        st.session_state["meals"] = []
        st.rerun()
else:
    st.info("No meals added yet.")

# 3. Get running advice
if st.button("Get running advice"):
    st.subheader("Your information")
    st.write(f"Weight: {weight:.1f} kg")
    st.write(f"Logged meals: {len(st.session_state['meals'])}")

    if st.session_state["meals"]:
        total_carbs = sum(m["carbs_g"] for m in st.session_state["meals"])
        st.write(f"Total logged carbohydrates: {total_carbs:.0f} g")

    st.subheader("Running advice")
    # Temporary demo output
    # Later this will be replaced by the prediction/advice model
    st.success("Running is currently recommended.")
    st.write("Recommended duration: 30 minutes")
    st.write("Recommended intensity: Moderate")
    st.write("Estimated hypoglycemia risk: Low")

    st.subheader("Predicted glucose response")
    image_path = os.path.join(
        os.path.dirname(__file__),
        "Julia Deichmann running 30 min plot.png",
    )
    if os.path.exists(image_path):
        st.image(
            image_path,
            caption="Demo predicted glucose response during and after running",
            use_container_width=True,
        )
    else:
        st.warning("Demo plot image not found in the script folder.")
