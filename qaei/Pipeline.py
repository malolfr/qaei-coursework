"""Runs the whole chain (emissions -> composition -> contrails -> impact -> valuation) for the two
fuel scenarios, then writes the results: numerical.dat, numerical_SAF.dat and the maps
Fuelburn.png, Ozone.png and PM.png."""
import os
import warnings

import cartopy.crs as ccrs
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import griddata

from . import advanced
from . import config as C
from .composition import process_atmos
from .contrails import contrail_impact
from .datfile import write_header, write_note, write_section, write_value
from .emissions import annual_totals, basic_flight_emissions, grid_mission, latlon_cell_area
from .impact import climate_impact, health_impact, monetize_impacts

# shapely prints this warning when cartopy draws the coastlines; it has no effect on the maps
warnings.filterwarnings("ignore", message="invalid value encountered in create_collection")


# ======================================================================== impact chain

# Full chain for one fuel scenario. adv = None for the basic method, or the set-up of the
# advanced method (advanced.setup).
def evaluate(airline, gc, data_path, scenario, adv=None):
    flight = basic_flight_emissions(airline, scenario)
    annual = annual_totals(flight, airline)
    comp = process_atmos(gc, annual["nox_kg"])

    if scenario["key"] == "SAF":
        ef_factor = C.SAF_CONTRAIL_EF_FACTOR
    else:
        ef_factor = 1.0
    contrail = contrail_impact(data_path, airline["data_name"], annual["flights"], ef_factor)

    if adv is None:
        health = health_impact(comp, gc["population"])
        climate = climate_impact(annual, contrail)
        value = monetize_impacts(climate, health)
    else:
        health, climate, value = advanced.assess(adv, annual, comp, contrail["annual_ef_j"])

    fuel_cost = annual["fuel_kg"] * C.JET_FUEL_PRICE_USD_PER_KG * scenario["fuel_price_factor"]
    seat_km = flight["distance_m"] / 1e3 * airline["seats"] * annual["flights"]
    return {"scenario": scenario, "flight": flight, "annual": annual, "comp": comp,
            "contrail": contrail, "health": health, "climate": climate, "value": value,
            "fuel_cost": fuel_cost, "seat_km": seat_km}


# ======================================================================== numerical.dat

# Labels of the basic method (the advanced method has its own, see advanced.labels).
BASIC_LABELS = {
    "climate_section": "Climate (GWP100)",
    "nox_note": f"GWP100 = {C.GWP100_NOX}",
    "metric_note": "Climate metric: GWP100.",
}


# Writes the sections common to both methods in the open file f.
def write_numerical(f, airline, res, method, labels):
    scenario = res["scenario"]
    flight = res["flight"]
    a = res["annual"]
    comp = res["comp"]
    ctr = res["contrail"]
    h = res["health"]
    cl = res["climate"]
    v = res["value"]

    write_header(f, f"QAEI coursework - {airline['label']}: {airline['aircraft']}, "
                    f"{airline['origin']}-{airline['destination']}, one round trip per day | "
                    f"method: {method} | scenario: {scenario['label']}")
    write_note(f, f"Flights per year: {a['flights']:.1f} (2 x {C.DAYS_PER_YEAR} days); cruise emissions only.")
    write_note(f, f"Monetary values in {C.CURRENCY}. {labels['metric_note']}")

    write_section(f, "Emissions (one year, cruise only)")
    write_value(f, "Total fuel burn", a["fuel_kg"], "kg fuel")
    write_value(f, "Total CO2 emissions", a["co2_kg"], "kg CO2", "3.16 kg CO2 per kg fuel")
    write_value(f, "Total NOx emissions", a["nox_kg"], "kg NOx", "NO2 mass basis")
    write_value(f, "Total nvPM number emissions", a["nvpm_number"], "particles")
    write_value(f, "Total nvPM mass emissions", a["nvpm_mass_kg"], "kg")
    write_value(f, "Fuel burn per flight", flight["fuel_kg"], "kg fuel")
    write_value(f, "Cruise distance per flight", flight["distance_m"] / 1e3, "km")
    write_value(f, "Cruise time per flight", flight["cruise_time_s"] / 3600, "h")
    write_value(f, "Mean cruise EI NOx", flight["ei_nox_g_per_kg"], "g/kg")
    write_value(f, "Mean cruise EI nvPM mass", flight["ei_nvpm_mass_mg_per_kg"], "mg/kg")
    write_value(f, "Mean cruise EI nvPM number", flight["ei_nvpm_number_per_kg"], "1/kg")

    write_section(f, "Composition")
    write_value(f, "NOx scaling factor vs GEOS-Chem case (28.1 Gg)", comp["scale"], "-")
    write_value(f, "Total change in global ozone", comp["d_o3_global_kg"] / 1e9, "Tg O3")
    write_value(f, "Area-mean change in ozone column", comp["column_mean_du"] * 1e3, "mDU")
    write_value(f, "Population-weighted change in surface ozone", comp["pw_o3_ppbv"] * 1e3, "pptv")
    write_value(f, "Population-weighted change in surface PM2.5", comp["pw_pm_ugm3"] * 1e3, "ng/m3")

    write_section(f, "Health")
    write_value(f, "Ozone mortalities worldwide", h["o3_deaths"], "deaths/yr")
    write_value(f, "PM2.5 mortalities worldwide", h["pm_deaths"], "deaths/yr")
    write_value(f, "Total air-quality mortalities worldwide", h["o3_deaths"] + h["pm_deaths"], "deaths/yr")

    write_section(f, labels["climate_section"])
    write_value(f, "Climate impact of CO2", cl["co2_t"], "tCO2")
    write_value(f, "Climate impact of NOx", cl["nox_co2eq_t"], "tCO2eq", labels["nox_note"])
    write_value(f, "Climate impact due to NOx and CO2", cl["co2_nox_t"], "tCO2eq")
    write_value(f, "Climate impact due to contrails", cl["contrail_co2eq_t"], "tCO2eq")
    write_value(f, "Total climate impact", cl["total_t"], "tCO2eq")

    write_section(f, "Contrails")
    write_value(f, "Annual contrail energy forcing", ctr["annual_ef_j"], "J")
    write_value(f, "Mean contrail energy forcing per flight", ctr["mean_ef_per_flight_j"], "J")
    write_value(f, "Mean contrail energy forcing per km flown", ctr["mean_ef_per_km_j"], "J/km")
    write_value(f, "Fraction of flights with net cooling contrail", 100 * ctr["frac_cooling"], "%")
    write_value(f, "Fraction of flights with net warming contrail", 100 * ctr["frac_warming"], "%")
    write_value(f, "Fraction of flights without persistent contrail", 100 * ctr["frac_none"], "%")
    if ctr["ef_factor"] != 1.0:
        write_note(f, f"Contrail EF scaled by {ctr['ef_factor']} for the fuel scenario (see report).")

    write_section(f, f"Monetary value of environmental impacts ({C.CURRENCY})")
    write_value(f, "Climate cost: CO2", v["co2_usd"], "USD")
    write_value(f, "Climate cost: NOx", v["nox_usd"], "USD")
    write_value(f, "Climate cost: contrails", v["contrail_usd"], "USD")
    write_value(f, "Climate cost: total", v["climate_usd"], "USD", f"SCC = {v['scc_usd_per_t']:.0f} USD/tCO2")
    write_value(f, "Air-quality cost: ozone", v["o3_usd"], "USD")
    write_value(f, "Air-quality cost: PM2.5", v["pm_usd"], "USD")
    write_value(f, "Air-quality cost: total", v["air_quality_usd"], "USD", f"VSL = {v['vsl_usd'] / 1e6:.1f} M USD")
    write_value(f, "Total environmental cost", v["total_usd"], "USD")
    write_value(f, "Environmental cost per available seat-km", v["total_usd"] / res["seat_km"], "USD/ASK")
    write_value(f, "Share of climate in environmental cost", 100 * v["climate_usd"] / v["total_usd"], "%")
    write_value(f, "Annual fuel cost (for SAF comparison)", res["fuel_cost"], "USD",
                f"{C.JET_FUEL_USD_PER_BBL:.0f} USD/bbl x {scenario['fuel_price_factor']:g}")


# ======================================================================== maps

# Field on the cubed-sphere grid -> regular 0.5 deg x 0.5 deg grid. Each new cell takes the value
# of the nearest cubed-sphere cell (griddata with method="nearest").
def cs_to_latlon(field, cs_lat, cs_lon, res=0.5):
    lon_edges = np.arange(-180.0, 180.0 + res, res)
    lat_edges = np.arange(-90.0, 90.0 + res, res)
    lon_centres = (lon_edges[1:] + lon_edges[:-1]) / 2
    lat_centres = (lat_edges[1:] + lat_edges[:-1]) / 2
    LON, LAT = np.meshgrid(lon_centres, lat_centres)

    cs_lon_180 = (cs_lon.ravel() + 180.0) % 360.0 - 180.0     # GEOS-Chem longitudes go from 0 to 360
    points = np.column_stack([cs_lon_180, cs_lat.ravel()])
    data = griddata(points, field.ravel(), (LON, LAT), method="nearest")
    return lon_edges, lat_edges, data


# Coastlines and labelled grid lines (left and bottom only) on a cartopy map.
def decorate_map(ax, coast_color="black"):
    ax.coastlines(linewidth=0.6, color=coast_color)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="grey", alpha=0.5)
    gl.top_labels = False
    gl.right_labels = False


# Fuelburn.png: fuel burned per km2 in each 1 x 1 deg cell, on a world map and on a zoom of the route.
def plot_fuelburn(grid_2d, lon_edges, lat_edges, route_lat, route_lon, path, title):
    # cell area in km2: one value per latitude row, so it is reshaped as a column
    area_km2 = latlon_cell_area(lat_edges, lon_edges[1] - lon_edges[0]) / 1e6
    density = grid_2d / area_km2.reshape(-1, 1)
    density = np.where(density > 0, density, np.nan)      # empty cells are not drawn
    vmax = np.nanmax(density)

    # zoom window: the route +- 8 deg, rounded outwards to a multiple of 5 deg
    lon0 = max(-180.0, 5 * np.floor((route_lon.min() - 8) / 5))
    lon1 = min(180.0, 5 * np.ceil((route_lon.max() + 8) / 5))
    lat0 = max(-90.0, 5 * np.floor((route_lat.min() - 8) / 5))
    lat1 = min(90.0, 5 * np.ceil((route_lat.max() + 8) / 5))

    pc = ccrs.PlateCarree()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 10), subplot_kw={"projection": pc},
                                   gridspec_kw={"height_ratios": [1.0, 0.75]})
    ax1.set_global()
    ax2.set_extent([lon0, lon1, lat0, lat1], crs=pc)
    for ax in [ax1, ax2]:
        decorate_map(ax, coast_color="0.45")      # grey coastlines, so the coloured cells stand out
        im = ax.pcolormesh(lon_edges, lat_edges, density, cmap="plasma", vmin=0.0, vmax=vmax, transform=pc)

    # route and zoom window on the world map only (in the zoom, the coloured cells show the route)
    ax1.plot(route_lon, route_lat, color="k", lw=0.8, ls="--", transform=ccrs.Geodetic())
    ax1.plot([lon0, lon1, lon1, lon0, lon0], [lat0, lat0, lat1, lat1, lat0], color="0.2", lw=0.8, transform=pc)

    ax1.set_title(title, fontsize=11)
    ax2.set_title("Zoom on the route (same colour scale)", fontsize=10)
    cb = fig.colorbar(im, ax=[ax1, ax2], orientation="horizontal", pad=0.05, shrink=0.8, aspect=40)
    cb.set_label("Annual fuel burned per 1°×1° cell (kg km$^{-2}$)")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# Ozone.png and PM.png: map of a cubed-sphere field, with a colour scale centred on zero.
def plot_cs_field(field, cs_lat, cs_lon, route_lat, route_lon, path, label, title):
    lon_edges, lat_edges, data = cs_to_latlon(field, cs_lat, cs_lon)
    vmax = np.nanmax(np.abs(data))

    fig, ax = plt.subplots(1, 1, figsize=(11, 6.2), subplot_kw={"projection": ccrs.PlateCarree()})
    ax.set_global()
    decorate_map(ax)
    im = ax.pcolormesh(lon_edges, lat_edges, data, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       transform=ccrs.PlateCarree())
    ax.plot(route_lon, route_lat, color="k", lw=0.8, ls="--", transform=ccrs.Geodetic())
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.07, shrink=0.8)
    cb.set_label(label)
    ax.set_title(title, fontsize=11)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# The three maps of the BAU scenario.
def make_maps(out_dir, airline, res, gc, method):
    flight = res["flight"]
    a = res["annual"]
    comp = res["comp"]

    grid, lon_edges, lat_edges = grid_mission(flight, a["flights"])
    column = grid.sum(axis=0)          # sum over the altitude levels
    route_lat = flight["track_lat"]
    route_lon = (flight["track_lon"] + 180.0) % 360.0 - 180.0
    tag = (f"{airline['aircraft']}, {airline['origin']}-{airline['destination']}, "
           f"1 round trip/day ({method})")

    plot_fuelburn(column, lon_edges, lat_edges, route_lat, route_lon,
                  os.path.join(out_dir, "Fuelburn.png"),
                  f"Annual cruise fuel burn: {a['fuel_kg'] / 1e6:.2f} Gg\n{tag}")
    plot_cs_field(comp["d_o3_sfc_vmr"] * 1e12, gc["lat"], gc["lon"], route_lat, route_lon,
                  os.path.join(out_dir, "Ozone.png"),
                  "Change in annual-mean surface O$_3$ mixing ratio (pptv)",
                  f"Surface ozone change\n{tag}")
    plot_cs_field(comp["d_pm_sfc_ugm3"] * 1e3, gc["lat"], gc["lon"], route_lat, route_lon,
                  os.path.join(out_dir, "PM.png"),
                  "Change in annual-mean surface PM$_{2.5}$ (ng m$^{-3}$)",
                  f"Surface PM$_{{2.5}}$ change\n{tag}")


# ======================================================================== one method, two scenarios

FILE_NAMES = {"BAU": "numerical.dat", "SAF": "numerical_SAF.dat"}


# Runs BAU and SAF with the basic method (adv = None) or the advanced method, and writes the
# outputs in out_dir. Returns the results of the two scenarios and the Monte Carlo (None for
# the basic method).
def run_method(airline, gc, data_path, out_dir, method, adv=None):
    os.makedirs(out_dir, exist_ok=True)
    runs = {}
    for key in ["BAU", "SAF"]:
        runs[key] = evaluate(airline, gc, data_path, C.SCENARIOS[key], adv)

    mc = None
    labels = BASIC_LABELS
    if adv is not None:
        extra_fuel_cost = runs["SAF"]["fuel_cost"] - runs["BAU"]["fuel_cost"]
        mc = advanced.monte_carlo(adv, runs["BAU"], runs["SAF"], extra_fuel_cost)
        labels = advanced.labels(adv)

    for key in ["BAU", "SAF"]:
        with open(os.path.join(out_dir, FILE_NAMES[key]), "w", encoding="utf-8") as f:
            write_numerical(f, airline, runs[key], method, labels)
            if adv is not None:
                advanced.write_extra_sections(f, key, adv, mc, runs[key])

    make_maps(out_dir, airline, runs["BAU"], gc, method)
    if adv is not None:
        advanced.plot_uncertainty(out_dir, adv, mc, runs["BAU"])
    return runs, mc
