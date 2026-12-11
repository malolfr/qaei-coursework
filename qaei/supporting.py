"""Numbers and figures quoted in the report that the specification does not ask for.

Basic method only. The numbers go to an extra section at the end of numerical.dat (route, darkness,
contrails by season, PM2.5 exposure in Asia, cost per flight) and of numerical_SAF.dat (benefit-cost
of the SAF switch, year-round and November-January only, with the sensitivity cases of Table B3).
The figure Damage.png is Figure B1 of the report.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import config as C
from .advanced import SCC_BY_RATE
from .contrails import WINTER_MONTHS
from .datfile import write_note, write_section, write_value
from .emissions import GRID_DZ, breguet_fuel, grid_mission
from .impact import adult_population

DEPARTURE_HOUR_UTC = 9.0         # coursework specification: every simulated flight takes off at 09:00 UTC
ASIA_LON = (60.0, 150.0)         # assumption: South and East Asia box, deg E
ASIA_LAT = (-10.0, 55.0)         # deg N
LIFE_CYCLE_CO2_SAVING = 0.5      # assumption: sensitivity case, SAF saves 50 % of the life-cycle CO2


def solar_elevation(lat, lon, day_of_year, hour_utc):
    # NOAA Global Monitoring Laboratory, "General solar position calculations"
    g = 2 * np.pi / 365 * (day_of_year - 1 + (hour_utc - 12) / 24)
    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                       - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    solar_time = hour_utc * 60 + eqtime + 4 * lon
    hour_angle = np.radians(solar_time / 4 - 180)
    lat_rad = np.radians(lat)
    cos_zenith = np.sin(lat_rad) * np.sin(decl) + np.cos(lat_rad) * np.cos(decl) * np.cos(hour_angle)
    cos_zenith = np.clip(cos_zenith, -1.0, 1.0)
    return 90 - np.degrees(np.arccos(cos_zenith))


def darkness_share(flight, days_per_month):
    n = len(flight["track_lat"])
    elapsed_h = flight["cruise_time_s"] / 3600 * (np.arange(n) + 0.5) / n
    hour_utc = DEPARTURE_HOUR_UTC + elapsed_h
    dark_year = []
    dark_winter = []
    day_of_year = 0
    for month in range(1, 13):
        for day in range(days_per_month[month - 1]):
            day_of_year += 1
            elevation = solar_elevation(flight["track_lat"], flight["track_lon"], day_of_year, hour_utc)
            dark = np.sum(elevation < 0) / n
            dark_year.append(dark)
            if month in WINTER_MONTHS:
                dark_winter.append(dark)
    return np.mean(dark_year), np.mean(dark_winter)


def asia_exposure(comp, gc):
    pop30 = adult_population(gc["population"])
    lon = gc["lon"] % 360.0
    lat = gc["lat"]
    asia = (lon >= ASIA_LON[0]) & (lon <= ASIA_LON[1]) & (lat >= ASIA_LAT[0]) & (lat <= ASIA_LAT[1])
    exposure = pop30 * comp["d_pm_sfc_ugm3"]
    share = np.sum(exposure[asia]) / np.sum(exposure)
    pm_base = gc["base"]["mean_sfc_PM"].astype(np.float64)
    pm_base_asia = np.sum(pop30[asia] * pm_base[asia]) / np.sum(pop30[asia])
    return share, pm_base_asia


def write_cost_per_flight(f, airline, res):
    flights = res["annual"]["flights"]
    passengers = airline["seats"] * airline["load_factor"]
    total = res["value"]["total_usd"]
    write_value(f, "Environmental cost per flight", total / flights, "USD")
    write_value(f, "Environmental cost per passenger", total / (flights * passengers), "USD",
                f"{passengers:.1f} passengers per flight")


def write_bau_section(f, airline, res, gc):
    flight = res["flight"]
    ctr = res["contrail"]
    write_section(f, "Supporting figures for the report (not required by the specification)")

    empty_mass = airline["mtow"] - C.PAX_MASS * airline["seats"] - airline["fuel_capacity"]
    payload = C.PAX_MASS * airline["seats"] * airline["load_factor"]
    reserve = C.RESERVE_TIME_H * 3600 * flight["fuel_kg"] / flight["cruise_time_s"]
    fuel_no_reserve = breguet_fuel(airline["l_over_d"], flight["distance_m"], empty_mass + payload)
    write_value(f, "Operating empty mass", empty_mass, "kg", "MTOW - 100 kg x seats - fuel capacity")
    write_value(f, "Payload", payload, "kg")
    write_value(f, "Reserve fuel at landing", reserve, "kg", f"{60 * C.RESERVE_TIME_H:.0f} min of cruise")
    write_value(f, "Fuel change without the reserve", 100 * (fuel_no_reserve / flight["fuel_kg"] - 1), "%")

    grid, lon_edges, lat_edges = grid_mission(flight, res["annual"]["flights"])
    column = grid.sum(axis=0)
    k = int(np.floor(flight["altitude_m"] / GRID_DZ))
    write_value(f, "Highest latitude of the route", np.max(flight["track_lat"]), "deg N")
    write_value(f, "Grid cells with fuel burn (1 x 1 deg)", np.count_nonzero(column), "cells")
    write_value(f, "Layer of the 100 m grid with fuel burn", f"{k * GRID_DZ / 1e3:.1f}-{(k + 1) * GRID_DZ / 1e3:.1f}", "km")

    dark_year, dark_winter = darkness_share(flight, ctr["days_per_month"])
    write_value(f, "Share of the cruise flown in darkness, year", 100 * dark_year, "%",
                "sun below the horizon, take-off 09:00 UTC")
    write_value(f, "Share of the cruise flown in darkness, Nov-Jan", 100 * dark_winter, "%")
    write_value(f, "Mean contrail EF per flight, November", ctr["monthly_mean_ef_j"][10], "J")
    write_value(f, "Mean contrail EF per flight, August", ctr["monthly_mean_ef_j"][7], "J")
    write_value(f, "Flights in Nov-Jan", ctr["winter_flights"], "flights/yr")
    write_value(f, "Share of the annual contrail EF in Nov-Jan", 100 * ctr["winter_ef_share"], "%")

    share, pm_base_asia = asia_exposure(res["comp"], gc)
    write_value(f, "Share of the adult PM2.5 exposure in South and East Asia", 100 * share, "%",
                f"{ASIA_LON[0]:.0f}-{ASIA_LON[1]:.0f} E, {-ASIA_LAT[0]:.0f} S-{ASIA_LAT[1]:.0f} N")
    write_value(f, "Population-weighted baseline PM2.5 in that region", pm_base_asia, "ug/m3")
    write_cost_per_flight(f, airline, res)


def saf_balance(bau, saf, flight_share, ef_share):
    vb = bau["value"]
    vs = saf["value"]
    extra_fuel = (saf["fuel_cost"] - bau["fuel_cost"]) * flight_share
    contrail = (vb["contrail_usd"] - vs["contrail_usd"]) * ef_share
    nox_climate = (vb["nox_usd"] - vs["nox_usd"]) * flight_share
    air_quality = (vb["air_quality_usd"] - vs["air_quality_usd"]) * flight_share
    other = nox_climate + air_quality

    b = {"extra_fuel": extra_fuel, "contrail": contrail, "other": other}
    b["net"] = contrail + other - extra_fuel
    b["bc"] = (contrail + other) / extra_fuel

    contrail_15 = vb["contrail_usd"] * ef_share * (1 - C.SAF_CONTRAIL_EF_FACTOR_RANGE[1])
    b["bc_ef_15"] = (contrail_15 + other) / extra_fuel
    scc_ratio = SCC_BY_RATE[0.025] / C.SCC_USD_PER_TCO2
    b["bc_rate_25"] = ((contrail + nox_climate) * scc_ratio + air_quality) / extra_fuel
    price_ratio = C.JET_FUEL_USD_PER_BBL_HIGH / C.JET_FUEL_USD_PER_BBL
    b["bc_fuel_high"] = (contrail + other) / (extra_fuel * price_ratio)
    scc_ratio = SCC_BY_RATE[0.015] / C.SCC_USD_PER_TCO2
    b["bc_rate_15"] = ((contrail + nox_climate) * scc_ratio + air_quality) / extra_fuel
    co2_saved = vb["co2_usd"] * flight_share * LIFE_CYCLE_CO2_SAVING
    b["bc_life_cycle"] = (contrail + other + co2_saved) / extra_fuel
    b["bc_ef_unchanged"] = other / extra_fuel
    return b


def write_saf_section(f, airline, runs):
    bau = runs["BAU"]
    ctr = bau["contrail"]
    periods = [("year-round", 1.0, 1.0),
               ("Nov-Jan only", ctr["winter_flight_share"], ctr["winter_ef_share"])]

    write_section(f, "Supporting figures for the report (not required by the specification)")
    write_cost_per_flight(f, airline, runs["SAF"])
    write_section(f, "SAF switch: benefit-cost (basic method, not required by the specification)")
    write_note(f, "Benefit-cost ratio (B/C) = damage avoided / extra fuel cost; SAF price = 2 x Jet A-1.")
    for name, flight_share, ef_share in periods:
        b = saf_balance(bau, runs["SAF"], flight_share, ef_share)
        write_value(f, f"Extra fuel cost, {name}", b["extra_fuel"], "USD/yr")
        write_value(f, f"Contrail damage avoided, {name}", b["contrail"], "USD/yr")
        write_value(f, f"NOx climate and air-quality damage avoided, {name}", b["other"], "USD/yr")
        write_value(f, f"Net balance, {name}", b["net"], "USD/yr")
        write_value(f, f"B/C, {name}", b["bc"], "-")
        write_value(f, f"B/C with contrail EF -15 %, {name}", b["bc_ef_15"], "-")
        write_value(f, f"B/C at 2.5 % discount rate, {name}", b["bc_rate_25"], "-")
        write_value(f, f"B/C at 2026 fuel price, {name}", b["bc_fuel_high"], "-",
                    f"{C.JET_FUEL_USD_PER_BBL_HIGH:.0f} USD/bbl")
        write_value(f, f"B/C at 1.5 % discount rate, {name}", b["bc_rate_15"], "-")
        write_value(f, f"B/C with life-cycle CO2 -50 %, {name}", b["bc_life_cycle"], "-")
        write_value(f, f"B/C if SAF leaves the contrail EF unchanged, {name}", b["bc_ef_unchanged"], "-")
        lowest = min(b["bc"], b["bc_ef_15"], b["bc_rate_25"], b["bc_fuel_high"])
        write_value(f, f"Break-even SAF price, {name}", 1 + b["bc"], "x Jet A-1 price")
        write_value(f, f"Break-even SAF price, worst case, {name}", 1 + lowest, "x Jet A-1 price",
                    "lowest over EF -15 %, 2.5 % rate, 2026 fuel price")


TEXT = "#191919"
AXIS = "#666666"
FUEL_GREY = "#a6a6a6"
SEGMENTS = [
    ("co2_usd", "Climate, CO$_2$", "#257de0"),
    ("nox_usd", "Climate, NOx", "#f47230"),
    ("contrail_usd", "Climate, contrails", "#00b894"),
    ("o3_usd", "Air quality, O$_3$", "#f2a600"),
    ("pm_usd", "Air quality, PM$_{2.5}$", "#ee7fac"),
]


def plot_damage(out_dir, runs):
    fig, ax = plt.subplots(figsize=(6.7, 1.42), dpi=300)
    rows = [("BAU", "BAU (Jet A-1)"), ("SAF", "SAF")]
    for row in range(len(rows)):
        key, label = rows[row]
        v = runs[key]["value"]
        y = len(rows) - 1 - row
        left = 0.0
        for name, legend, color in SEGMENTS:
            width = v[name] / 1e6
            ax.barh(y, width, left=left, height=0.62, color=color, edgecolor="white", linewidth=1.0,
                    label=legend if row == 0 else None)
            if width > 4:
                ink = "#0b0b0b" if color == "#f2a600" else "white"
                ax.text(left + width / 2, y, f"{width:.1f}", ha="center", va="center", fontsize=7, color=ink)
            left += width
        fuel = runs[key]["fuel_cost"] / 1e6
        ax.barh(y, fuel, left=left, height=0.62, color=FUEL_GREY, edgecolor="white", linewidth=1.0,
                label="Fuel cost" if row == 0 else None)
        ax.text(left + fuel / 2, y, f"{fuel:.1f}", ha="center", va="center", fontsize=7, color="#0b0b0b")
        ax.text(left + fuel + 0.8, y, f"{left + fuel:.1f}", ha="left", va="center", fontsize=7.5, color=TEXT)

    ax.set_yticks([1, 0])
    ax.set_yticklabels([rows[0][1], rows[1][1]], fontsize=8, color=TEXT)
    ax.set_xlabel("M USD2024 per year (basic method); end of each bar = damage + fuel cost",
                  fontsize=7.5, color=AXIS)
    ax.tick_params(axis="x", labelsize=7.5, colors=AXIS)
    ax.tick_params(axis="y", length=0)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.set_xlim(0, 92)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=6, fontsize=7, frameon=False,
              handlelength=1.0, handletextpad=0.4, columnspacing=1.0)
    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(out_dir, "Damage.png"))
    plt.close(fig)
