"""Set 4: impact, basic method (Tutorials 2 and 4).

Climate: CO2 mass, NOx GWP100 (Lee et al., 2021) and contrail GWP100 (from the energy forcing),
valued with the US EPA social cost of carbon (SCC).
Health: log-linear concentration-response functions (EPA for PM2.5, Jerrett et al. 2009 for ozone)
on the gridded population, valued with the US value of a statistical life (VSL).
"""
import numpy as np

from . import config as C


# ======================================================================== health

# Number of adults (30+) in each grid cell: the 2015 population of the input file is rescaled to
# the 8.2 bn people of Tutorial 4, then multiplied by the 65 % of adults.
def adult_population(population):
    scale = C.POP_TOTAL_NOW / np.sum(population)
    return population * scale * C.FRAC_POP_30PLUS


# Deaths per year from a log-linear function: in each cell,
# deaths = adults x baseline death rate x (RR - 1), with RR = exp(beta x change of concentration).
def deaths_loglinear(delta, pop30, baseline_rate, beta):
    return float(np.sum(pop30 * baseline_rate * (np.exp(beta * delta) - 1)))


def health_impact(comp, population):
    pop30 = adult_population(population)
    beta_pm = np.log(C.PM_RR_PER_UGM3)           # per ug/m3
    beta_o3 = np.log(C.O3_RR_PER_10PPB) / 10.0   # per ppbv
    pm_deaths = deaths_loglinear(comp["d_pm_sfc_ugm3"], pop30, C.PM_ALLCAUSE_RATE_30PLUS, beta_pm)
    o3_deaths = deaths_loglinear(comp["d_o3_sfc_vmr"] * 1e9, pop30, C.O3_RESP_RATE, beta_o3)
    return {"o3_deaths": o3_deaths, "pm_deaths": pm_deaths}


# ======================================================================== climate

# Climate impacts in tonnes of CO2 or CO2-equivalent (also used by the advanced method).
def climate_totals(co2_t, nox_co2eq_t, contrail_co2eq_t):
    return {
        "co2_t": co2_t,
        "nox_co2eq_t": nox_co2eq_t,
        "contrail_co2eq_t": contrail_co2eq_t,
        "co2_nox_t": co2_t + nox_co2eq_t,
        "total_t": co2_t + nox_co2eq_t + contrail_co2eq_t,
    }


# Basic method: CO2 counts as itself, NOx with its GWP100, contrails with the GWP100 of their EF.
def climate_impact(annual, contrail):
    co2_t = annual["co2_kg"] / 1e3
    nox_t = annual["nox_kg"] * C.GWP100_NOX / 1e3
    contrail_t = contrail["co2eq_kg"] / 1e3
    return climate_totals(co2_t, nox_t, contrail_t)


# ======================================================================== valuation

# Costs in USD (also used by the advanced method). Climate tonnes x SCC, deaths x VSL.
def valuation_totals(climate, health, vsl, scc):
    v = {
        "co2_usd": climate["co2_t"] * scc,
        "nox_usd": climate["nox_co2eq_t"] * scc,
        "contrail_usd": climate["contrail_co2eq_t"] * scc,
        "o3_usd": health["o3_deaths"] * vsl,
        "pm_usd": health["pm_deaths"] * vsl,
        "vsl_usd": vsl,
        "scc_usd_per_t": scc,
    }
    v["climate_usd"] = v["co2_usd"] + v["nox_usd"] + v["contrail_usd"]
    v["air_quality_usd"] = v["o3_usd"] + v["pm_usd"]
    v["total_usd"] = v["climate_usd"] + v["air_quality_usd"]
    return v


# Basic method: Tutorial 4 VSL (17.0 M USD) and SCC at 2 % (226 USD per t CO2).
def monetize_impacts(climate, health):
    return valuation_totals(climate, health, C.vsl_usd(), C.SCC_USD_PER_TCO2)
