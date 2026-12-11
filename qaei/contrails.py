"""Set 3: contrails, basic method (Tutorials 3 and 4).

We use the energy forcing (EF) pre-computed with pyContrails (CoCiP) for one flight per day in 2019
(files QAEI_Contrails/<route>_MM.npz, one per month). The return flight is assumed to have the
same EF as the outbound flight.
"""
import os

import numpy as np

from . import config as C


# Reads the 12 monthly files. Returns the list of the 12 EF arrays (J per flight) and the
# route length (km).
def load_contrail_data(data_path, data_name):
    folder = os.path.join(data_path, "QAEI_Contrails")
    ef_months = []
    for month in range(1, 13):
        name = data_name + "_" + str(month).zfill(2) + ".npz"
        f = np.load(os.path.join(folder, name), allow_pickle=True)
        ef_months.append(np.array(f["ef"], dtype=float))
        distance_km = float(f["distance_in_km"])
    return ef_months, distance_km


# Energy forcing (J) -> kg of CO2 with the same GWP100 (Tutorial 4):
# EF is spread over the Earth and over one year to give a forcing in W m-2 yr,
# multiplied by the efficacy ERF/RF, and divided by the AGWP100 of 1 kg of CO2.
def ef_to_co2eq_kg(ef_j):
    return ef_j * C.CONTRAIL_ERF_RF / (C.AGWP100_CO2 * C.A_EARTH * C.SECONDS_PER_YEAR)


# Contrail results for one year. ef_factor multiplies the EF (0.80 for SAF, 1 for BAU).
def contrail_impact(data_path, data_name, flights_per_year, ef_factor=1.0):
    ef_months, distance_km = load_contrail_data(data_path, data_name)
    ef = np.concatenate(ef_months) * ef_factor      # one value per flight of 2019
    n = len(ef)
    mean_ef = float(np.mean(ef))
    annual_ef = mean_ef * flights_per_year
    return {
        "mean_ef_per_flight_j": mean_ef,
        "mean_ef_per_km_j": mean_ef / distance_km,
        "annual_ef_j": annual_ef,
        "co2eq_kg": float(ef_to_co2eq_kg(annual_ef)),
        "frac_cooling": np.sum(ef < 0) / n,
        "frac_warming": np.sum(ef > 0) / n,
        "frac_none": np.sum(ef == 0) / n,
        "ef_factor": ef_factor,
    }
