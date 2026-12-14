# **********************************************************************************************************************
#  Copyright © 2022 ETH Zurich, Julia Deichmann, Sara Bachmann, Marie-Anne Burckhardt, Marc Pfister, Gabor Szinnai,
#  Hans-Michael Kaltenbach; D-BSSE; CSB Group
#  All rights reserved. This program and the accompanying materials are made available under the terms of the BSD-3
#  Clause License which accompanies this distribution, and is available at
#  https://gitlab.com/csb.ethz/t1d-exercise-model/-/blob/main/LICENSE
# **********************************************************************************************************************

# This script is used to generate glucose data in full-day simulations using a model of glucose-insulin regulation
# including exercise, meal intake and insulin injections.
# It generates the data for Figure 4 of the following manuscript:
#
# Title:   New model of glucose-insulin regulation characterizes effects of physical activity and facilitates
#          personalized treatment evaluation in children and adults with type 1 diabetes
# Authors: Julia Deichmann, Sara Bachmann, Marie-Anne Burckhardt, Marc Pfister, Gabor Szinnai, Hans-Michael Kaltenbach*
# *Corresponding author:
#          michael.kaltenbach@bsse.ethz.ch
#
# Date:    March 17, 2022
# Author:  Julia Deichmann <julia.deichmann@bsse.ethz.ch>



# Glucoseprediction

import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # make relative paths work from the script folder
 
import functions.PAmodel as GIM
import functions.plot_fct as plot
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

''' Define project paths '''

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
PARAMETER_DIR = PROJECT_DIR / "parameters"


''' Load personalized patient parameters '''

PATIENT = 2301

patient_params = pd.read_csv(
    PARAMETER_DIR / f"parameters_patient{PATIENT}.csv",
    sep=";",
    header=None,
    names=["parameter", "value"]
)

patient_params = patient_params.set_index("parameter")["value"].astype(float).to_dict()

# Personalized basal values
Gb = patient_params["Gb"]                  # basal glucose [mg/dl]
Ib = patient_params["Ib"]                  # basal insulin [muU/ml]
weight = patient_params["w"]               # weight [kg]

# Load all model parameters
params = patient_params.copy()

''' Check loaded parameters '''

print("Patient:", PATIENT)
print("Gb:", Gb)
print("Ib:", Ib)
print("Weight:", weight)
print("p1:", params["p1"])
print("p3:", params["p3"])
 

''' Define scenarios '''

intensity = {'rest': 0, 'low intensity': 2095, 'moderate intensity': 4317}  # Intensity in AC counts: 2095 = 30%, 4317 = 60%, 6539 = 90% VO2max 
duration = [30, 60, 90]                                         # PA duration [min]
pa_start = 600                                                  # timing of PA start [min]

t_meal = [60, 420, 780]                     # timing of meals [min]
D = [4e4, 6e4, 5e4]                         # CHO amount [mg]

 
''' Define model input '''

t_sim = 1441                                # simulation duration [min]
t = np.arange(t_sim)                        # create time points

meal = np.zeros(t_sim)                      # define meal input [mg/min]
meal[t_meal] = D


''' Compute glucose profile '''  
 
def simulate(duration, ac_level, extra_carbs_mg=0.0):
    """Simulate one day with a run of 'duration' minutes at 'ac_level' counts/min
    optionally adds a snack (mg CHO) 10 min before the run. 
    Returns glucose over time [mg/dl]"""
    u = np.zeros(t_sim)                              # insulin input [muU/min]
    AC = np.zeros(t_sim)                             # AC input [counts/min]
    AC[pa_start:pa_start + duration] = ac_level

    m = meal.copy()
    if extra_carbs_mg > 0:
        m[pa_start - 10] += extra_carbs_mg
    # NOTE: if bolus_calc=True also boluses for the snack, the snack's effect is
    # underestimated. Check how PAmodel handles this.       
    model = GIM.compute_glucose_simulation(
        params,
        [Gb, Ib],
        weight,
        AC,
        m,
        u=u,
        bolus_calc=True,
        bolus_times=t_meal
    )
    return np.asarray(model['G'])
 
 
def simulate_all():
    """Simulate every duration x intensity combination.
 
    Returns {duration: {intensity_label: glucose_array}}.
    """
    return {dur: {label: simulate(dur, ac) for label, ac in intensity.items()}
            for dur in duration}
 
def simulate_with_extra_carbs(duration, ac_level, extra_carbs_mg):
    """
    Simulate glucose with additional carbohydrates.

    extra_carbs_mg: Additional carbohydrates in mg.
    """

    return simulate(
        duration,
        ac_level,
        extra_carbs_mg=extra_carbs_mg
    )


def plot_scenarios(results):
    """Plot glucose predictions with a visible hypoglycemia zone."""

    HYPO = 3.9  # mmol/L

    for dur, curves in results.items():

        fig, ax = plt.subplots(figsize=(12, 6))

        # Hypoglycemia zone
        ax.axhspan(
            0,
            HYPO,
            color="red",
            alpha=0.15,
            label="Hypoglycemia zone (<3.9 mmol/L)"
        )

        # Hypoglycemia threshold
        ax.axhline(
            HYPO,
            color="red",
            linestyle="--",
            linewidth=1.5,
            label="Hypoglycemia threshold (3.9 mmol/L)"
        )

        # Plot glucose predictions
        for label, G in curves.items():
            ax.plot(
                np.arange(len(G)),
                G / 18.0182,
                label=label
            )

        # Running period
        ax.axvspan(
            pa_start,
            pa_start + dur,
            color="grey",
            alpha=0.2,
            label="Running"
        )

        ax.set_title(f"Predicted glucose during {dur} min running")
        ax.set_xlabel("Time (minutes)")
        ax.set_ylabel("Glucose (mmol/L)")

        ax.set_ylim(0, 20)

        # Remove horizontal whitespace
        ax.margins(x=0)

        ax.grid(alpha=0.3)
        ax.legend()

        plt.tight_layout()
        plt.show()

 
 
if __name__ == '__main__':
    plot_scenarios(simulate_all())