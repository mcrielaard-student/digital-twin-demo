
"""
Personalized running advice based on glucose predictions
from fullday_simulations.py.

1. Simulate all running durations and intensities.
2. Find the minimum predicted glucose and its timing.
3. Select additional carbohydrate amounts based on glucose risk.
4. Re-simulate with additional carbohydrates.
5. Evaluate the new glucose predictions and generate advice.
"""

import numpy as np
import pandas as pd

from fullday_simulations import (
    simulate_all,
    simulate_with_extra_carbs,
    plot_scenarios,
    pa_start,
    intensity
)


# Glucose thresholds in mmol/L
HYPO = 3.9
LOW_GLUCOSE = 5.0
WARNING = 6.9
SAFE = 7.0

# Carbohydrate amounts to test
CARB_OPTIONS_LOW = [10, 15, 20]
CARB_OPTIONS_MODERATE = [10]

# Evaluation period
POST_EVALUATION_WINDOW = 120  # Minutes after running


def get_minimum_glucose(G, dur):
    """
    Find minimum glucose during running and 120 minutes after running.
    Returns minimum glucose, time of minimum and time after running.
    """

    start = pa_start
    end = min(len(G), pa_start + dur + POST_EVALUATION_WINDOW)

    glucose_window = G[start:end] / 18.0182

    min_glucose = np.min(glucose_window)
    min_index = np.argmin(glucose_window)

    min_time = start + min_index
    time_after_running = min_time - pa_start

    return min_glucose, min_time, time_after_running


def classify_glucose(glucose):
    """Classify glucose based on the predicted minimum value."""

    if glucose <= HYPO:
        return "Hypoglycemia predicted"

    elif glucose < LOW_GLUCOSE:
        return "Increased hypo risk"

    elif glucose < SAFE:
        return "Caution zone"

    else:
        return "Safe zone"


def format_time(minutes):
    """Convert simulation minutes into clock time (HH:MM)."""

    hours = int(minutes // 60) % 24
    mins = int(minutes % 60)

    return f"{hours:02d}:{mins:02d}"




def evaluate_scenarios(results):
    """
    Evaluate running scenarios and test additional carbohydrates
    based on the original minimum glucose.
    """

    evaluation = []

    for dur, curves in results.items():

        for label, G in curves.items():

            if label == "rest":
                continue

            # Evaluate original glucose prediction
            original_min, original_time, original_relative_time = (
                get_minimum_glucose(G, dur)
            )

            original_zone = classify_glucose(original_min)

            # Select carbohydrate amounts to test
            if original_min >= SAFE:
                carb_options = []

            elif original_min >= LOW_GLUCOSE:
                carb_options = [10]

            else:
                carb_options = [10, 15, 20]

            # No additional carbohydrates needed
            if not carb_options:

                evaluation.append({
                    "Duration (min)": dur,
                    "Intensity": label,
                    "Original minimum (mmol/L)": round(original_min, 2),
                    "Original minimum time": format_time(original_time),
                    "Minutes after running": original_relative_time,
                    "Original glucose zone": original_zone,
                    "Extra carbs (g)": 0,
                    "New minimum (mmol/L)": "-",
                    "New minimum time": "-",
                    "New glucose zone": "-",
                    "Final advice": (
                        "Original prediction meets the provisional "
                        "7.0 mmol/L model criterion."
                    )
                })

                continue

            # Test each carbohydrate amount separately
            for carbs in carb_options:

                adjusted_G = simulate_with_extra_carbs(
                    duration=dur,
                    ac_level=intensity[label],
                    extra_carbs_mg=carbs * 1000
                )

                # Evaluate new glucose prediction
                new_min, new_time, new_relative_time = (
                    get_minimum_glucose(adjusted_G, dur)
                )

                new_zone = classify_glucose(new_min)

                # Generate final advice based on the new prediction
                if new_min <= HYPO:

                    advice = (
                        f"After {carbs} g fast-acting carbohydrates, "
                        f"hypoglycemia is still predicted "
                        f"({new_min:.1f} mmol/L). Do not start running."
                    )

                elif new_min < LOW_GLUCOSE:

                    advice = (
                        f"After {carbs} g fast-acting carbohydrates, "
                        f"glucose is in the increased hypo risk zone "
                        f"({new_min:.1f} mmol/L)."
                    )

                elif new_min < SAFE:

                    advice = (
                        f"After {carbs} g fast-acting carbohydrates, "
                        f"glucose reaches the caution zone "
                        f"({new_min:.1f} mmol/L)."
                    )

                else:

                    advice = (
                        f"After {carbs} g fast-acting carbohydrates, "
                        f"glucose reaches the safe model zone "
                        f"({new_min:.1f} mmol/L). "
                        "This does not guarantee safety."
                    )

                # Retain original hypoglycemia warning
                if original_min <= HYPO:

                    advice = (
                        "Original prediction indicated hypoglycemia. "
                        + advice
                    )

                # Store every simulation result
                evaluation.append({
                    "Duration (min)": dur,
                    "Intensity": label,
                    "Original minimum (mmol/L)": round(original_min, 2),
                    "Original minimum time": format_time(original_time),
                    "Minutes after running": original_relative_time,
                    "Original glucose zone": original_zone,
                    "Extra carbs (g)": carbs,
                    "New minimum (mmol/L)": round(new_min, 2),
                    "New minimum time": format_time(new_time),
                    "New glucose zone": new_zone,
                    "Final advice": advice
                })

    return pd.DataFrame(evaluation)

if __name__ == '__main__':

    # Generate original glucose predictions
    results = simulate_all()

    # Exclude rest from advice and plots
    running_results = {
        dur: {
            label: G
            for label, G in curves.items()
            if label != "rest"
        }
        for dur, curves in results.items()
    }

    # Display starting glucose
    first = next(iter(running_results.values()))['low intensity']
    start_glucose = first[pa_start] / 18.0182

    print(f"\nStarting glucose: {start_glucose:.1f} mmol/L")

    # Evaluate all running scenarios
    evaluation = evaluate_scenarios(running_results)

    # Display original glucose predictions
    print("\n=== ORIGINAL GLUCOSE PREDICTIONS ===")

    original_table = evaluation.drop_duplicates(
        subset=["Duration (min)", "Intensity"]
    )[
        [
            "Duration (min)",
            "Intensity",
            "Original minimum (mmol/L)",
            "Original minimum time",
            "Original glucose zone"
        ]
    ]

    print(original_table.to_string(index=False))

    # Display predictions after additional carbohydrates
    print("\n=== PREDICTIONS AFTER EXTRA CARBOHYDRATES ===")

    carb_table = evaluation[
        evaluation["Extra carbs (g)"] > 0
    ][
        [
            "Duration (min)",
            "Intensity",
            "Original minimum (mmol/L)",
            "Extra carbs (g)",
            "New minimum (mmol/L)",
            "New minimum time",
            "New glucose zone"
        ]
    ]

    if not carb_table.empty:
        print(carb_table.to_string(index=False))
    else:
        print("No additional carbohydrate simulations were needed.")

    # Display final running advice
    print("\n=== FINAL RUNNING ADVICE ===")

    for (dur, label), group in evaluation.groupby(
        ["Duration (min)", "Intensity"],
        sort=False
    ):

        first_row = group.iloc[0]

        print(f"\nRunning: {dur} min - {label}")
        print(
            f"Original minimum glucose: "
            f"{first_row['Original minimum (mmol/L)']} mmol/L"
        )
        print(
            f"Original zone: "
            f"{first_row['Original glucose zone']}"
        )

        # No additional carbohydrates were simulated
        if first_row["Extra carbs (g)"] == 0:

            print(
                "Recommendation: No additional carbohydrates "
                "simulated. The original prediction meets the "
                "provisional model criterion (at least 7.0 mmol/L)."
            )

        else:

            # Display every carbohydrate simulation
            for _, row in group.iterrows():

                carbs = row["Extra carbs (g)"]
                new_min = row["New minimum (mmol/L)"]
                new_zone = row["New glucose zone"]

                print(
                    f"\nAfter simulating {carbs} g fast-acting carbohydrates:"
                )
                print(f"Predicted minimum: {new_min} mmol/L")
                print(f"Predicted zone: {new_zone}")

                # Advice based on the new predicted zone
                if first_row["Original minimum (mmol/L)"] <= HYPO:

                    print(
                        "Advice: Do not start running. "
                        "Treat the predicted hypoglycemia and reassess. "
                        "The additional carbohydrate simulations "
                        "are exploratory."
                    )

                elif new_min <= HYPO:

                    print(
                        "Advice: Do not start running. "
                        "Hypoglycemia is still predicted."
                    )

                elif new_min < LOW_GLUCOSE:

                    print(
                        "Advice: Do not start running. "
                        "Increased hypoglycemia risk remains."
                    )

                elif new_min < SAFE:

                    print(
                        "Advice: Caution zone. The prediction is "
                        "still below the provisional 7.0 mmol/L "
                        "model criterion."
                    )

                else:

                    print(
                        "Advice: The prediction reaches the "
                        "provisional safe model zone (at least "
                        "7.0 mmol/L). This does not guarantee "
                        "clinical safety."
                    )

    # Plot original glucose predictions
    plot_scenarios(running_results)

