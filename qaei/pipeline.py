"""Runs the whole chain (emissions -> composition -> contrails -> impact -> valuation) for the two
fuel scenarios, then writes the results: numerical.dat, numerical_SAF.dat and the maps
Fuelburn.png, Ozone.png and PM.png. The basic method also writes the two report figures Damage.png
(Figure B1) and Ozone_PM.png (Figure B2)."""
import os
import warnings

import cartopy.crs as ccrs
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.interpolate import griddata

from . import advanced
from . import config as C
from . import supporting
from .composition import process_atmos
from .contrails import contrail_impact
from .datfile import write_header, write_note, write_section, write_value
from .emissions import annual_totals, basic_flight_emissions, grid_mission, latlon_cell_area
from .impact import climate_impact, health_impact, monetize_impacts

warnings.filterwarnings("ignore", message="invalid value encountered in create_collection")

FILE_NAMES = {"BAU": "numerical.dat", "SAF": "numerical_SAF.dat"}
BASIC_LABELS = {
    "climate_section": "Climate (GWP100)",
    "nox_note": f"GWP100 = {C.GWP100_NOX}",
    "metric_note": "Climate metric: GWP100.",
}


def wrap_lon(lon):
    return (lon + 180.0) % 360.0 - 180.0


def evaluate(airline, gc, data_path, scenario, adv=None):
    flight = basic_flight_emissions(airline, scenario)
    annual = annual_totals(flight, airline)
    comp = process_atmos(gc, annual["nox_kg"])
    ef_factor = scenario["contrail_ef_factor"]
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


def cs_to_latlon(field, cs_lat, cs_lon, res=0.5):
    lon_edges = np.arange(-180.0, 180.0 + res, res)
    lat_edges = np.arange(-90.0, 90.0 + res, res)
    lon_centres = (lon_edges[1:] + lon_edges[:-1]) / 2
    lat_centres = (lat_edges[1:] + lat_edges[:-1]) / 2
    LON, LAT = np.meshgrid(lon_centres, lat_centres)
    points = np.column_stack([wrap_lon(cs_lon.ravel()), cs_lat.ravel()])
    data = griddata(points, field.ravel(), (LON, LAT), method="nearest")
    return lon_edges, lat_edges, data


def decorate_map(ax, coast_color="black"):
    ax.coastlines(linewidth=0.6, color=coast_color)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="grey", alpha=0.5)
    gl.top_labels = False
    gl.right_labels = False


def plot_fuelburn(grid_2d, lon_edges, lat_edges, route_lat, route_lon, path, title):
    area_km2 = latlon_cell_area(lat_edges, lon_edges[1] - lon_edges[0]) / 1e6
    density = grid_2d / area_km2.reshape(-1, 1)
    density = np.where(density > 0, density, np.nan)
    vmax = np.nanmax(density)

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
        decorate_map(ax, coast_color="0.45")
        im = ax.pcolormesh(lon_edges, lat_edges, density, cmap="plasma", vmin=0.0, vmax=vmax, transform=pc)

    ax1.plot(route_lon, route_lat, color="k", lw=0.8, ls="--", transform=ccrs.Geodetic())
    ax1.plot([lon0, lon1, lon1, lon0, lon0], [lat0, lat0, lat1, lat1, lat0], color="0.2", lw=0.8, transform=pc)
    ax1.set_title(title, fontsize=11)
    ax2.set_title("Zoom on the route (same colour scale)", fontsize=10)
    cb = fig.colorbar(im, ax=[ax1, ax2], orientation="horizontal", pad=0.05, shrink=0.8, aspect=40)
    cb.set_label("Annual fuel burned per 1°×1° cell (kg km$^{-2}$)")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_cs_field(field, cs_lat, cs_lon, route_lat, route_lon, path, label, title):
    lon_edges, lat_edges, data = cs_to_latlon(field, cs_lat, cs_lon)
    vmax = np.nanmax(np.abs(data))

    pc = ccrs.PlateCarree()
    fig, ax = plt.subplots(1, 1, figsize=(11, 6.2), subplot_kw={"projection": pc})
    ax.set_global()
    decorate_map(ax)
    im = ax.pcolormesh(lon_edges, lat_edges, data, cmap="RdBu_r", vmin=-vmax, vmax=vmax, transform=pc)
    ax.plot(route_lon, route_lat, color="k", lw=0.8, ls="--", transform=ccrs.Geodetic())
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.07, shrink=0.8)
    cb.set_label(label)
    ax.set_title(title, fontsize=11)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ozone_pm(out_dir, res, gc):
    comp = res["comp"]
    flight = res["flight"]
    route_lon = wrap_lon(flight["track_lon"])
    panels = [
        (comp["d_o3_sfc_vmr"] * 1e12, "(a) Surface O$_3$ change (pptv)"),
        (comp["d_pm_sfc_ugm3"] * 1e3, "(b) Surface PM$_{2.5}$ change (ng m$^{-3}$)"),
    ]

    pc = ccrs.PlateCarree()
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.05), dpi=300, subplot_kw={"projection": pc})
    for n in range(2):
        field, title = panels[n]
        ax = axes[n]
        lon_edges, lat_edges, data = cs_to_latlon(field, gc["lat"], gc["lon"])
        vmax = np.nanmax(np.abs(data))
        ax.set_global()
        ax.coastlines(linewidth=0.4, color="0.3")
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="grey", alpha=0.5,
                          xlocs=np.arange(-180, 181, 60), ylocs=np.arange(-90, 91, 30))
        gl.top_labels = False
        gl.right_labels = False
        gl.xlabel_style = {"size": 6}
        gl.ylabel_style = {"size": 6}
        im = ax.pcolormesh(lon_edges, lat_edges, data, cmap="RdBu_r", vmin=-vmax, vmax=vmax, transform=pc)
        ax.plot(route_lon, flight["track_lat"], color="k", lw=0.7, ls="--", transform=ccrs.Geodetic())
        ax.set_title(title, fontsize=7.5, loc="left")
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.12, shrink=0.85, aspect=30)
        cb.locator = MaxNLocator(nbins=4, symmetric=True)
        cb.update_ticks()
        cb.ax.tick_params(labelsize=6)
    fig.savefig(os.path.join(out_dir, "Ozone_PM.png"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def make_maps(out_dir, airline, res, gc, method):
    flight = res["flight"]
    a = res["annual"]
    comp = res["comp"]
    grid, lon_edges, lat_edges = grid_mission(flight, a["flights"])
    column = grid.sum(axis=0)
    route_lat = flight["track_lat"]
    route_lon = wrap_lon(flight["track_lon"])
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
                advanced.write_extra_sections(f, key, adv, mc, runs)
            elif key == "BAU":
                supporting.write_bau_section(f, airline, runs[key], gc)
            else:
                supporting.write_saf_section(f, airline, runs)

    make_maps(out_dir, airline, runs["BAU"], gc, method)
    if adv is not None:
        advanced.plot_uncertainty(out_dir, adv, mc, runs["BAU"])
    else:
        supporting.plot_damage(out_dir, runs)
        plot_ozone_pm(out_dir, runs["BAU"], gc)
    return runs, mc
