"""Set 3: contrails, basic method (Tutorials 3 and 4).

We use the energy forcing (EF) pre-computed with pyContrails (CoCiP) for one flight per day in 2019
(files QAEI_Contrails/<route>_MM.npz, one per month). The return flight is assumed to have the
same EF as the outbound flight. Winter = November to January (used for the SAF case of the report).
"""
import os

import numpy as np

from . import config as C


WINTER_MONTHS = [11, 12, 1]


def load_monthly_ef(data_path, data_name):
    folder = os.path.join(data_path, "QAEI_Contrails")
    ef_months = []
    for month in range(1, 13):
        name = data_name + "_" + str(month).zfill(2) + ".npz"
        f = np.load(os.path.join(folder, name), allow_pickle=True)
        ef_months.append(np.array(f["ef"], dtype=float))
        distance_km = float(f["distance_in_km"])
    return ef_months, distance_km


def ef_to_co2eq_kg(ef_j):
    return ef_j * C.CONTRAIL_ERF_RF / (C.AGWP100_CO2 * C.A_EARTH * C.SECONDS_PER_YEAR)


def contrail_impact(data_path, data_name, flights_per_year, ef_factor=1.0):
    ef_months, distance_km = load_monthly_ef(data_path, data_name)
    ef = np.concatenate(ef_months) * ef_factor
    n = len(ef)
    mean_ef = float(np.mean(ef))
    annual_ef = mean_ef * flights_per_year

    days_per_month = []
    monthly_mean_ef = []
    ef_winter = []
    for month in range(1, 13):
        days_per_month.append(len(ef_months[month - 1]))
        monthly_mean_ef.append(np.mean(ef_months[month - 1]) * ef_factor)
        if month in WINTER_MONTHS:
            ef_winter.append(ef_months[month - 1] * ef_factor)
    ef_winter = np.concatenate(ef_winter)
    winter_flights = len(ef_winter) * flights_per_year / C.DAYS_PER_YEAR
    winter_ef = np.mean(ef_winter) * winter_flights
    return {
        "mean_ef_per_flight_j": mean_ef,
        "mean_ef_per_km_j": mean_ef / distance_km,
        "annual_ef_j": annual_ef,
        "co2eq_kg": float(ef_to_co2eq_kg(annual_ef)),
        "frac_cooling": np.sum(ef < 0) / n,
        "frac_warming": np.sum(ef > 0) / n,
        "frac_none": np.sum(ef == 0) / n,
        "ef_factor": ef_factor,
        "days_per_month": days_per_month,
        "monthly_mean_ef_j": monthly_mean_ef,
        "winter_flights": winter_flights,
        "winter_flight_share": winter_flights / flights_per_year,
        "winter_ef_share": winter_ef / annual_ef,
    }
