"""Set 4 (impact): advanced method.

Emissions, composition and contrail energy forcing are taken from the basic method (Sets 1 to 3).
The advanced method changes the impact and valuation step. The file has four parts.

1. Climate: simple temperature-response model (in the spirit of OpenAirClim).
   One year of emissions -> radiative forcing over time -> global-mean temperature change ->
   damage-equivalent CO2, computed with the discount rate of the social cost of carbon:
       DE_X(r) = int dT_X(t) exp(-rt) dt / int dT_CO2,1kg(t) exp(-rt) dt
   CO2: impulse response of Joos et al. (2013), radiative efficiency 1.37e-5 W m-2 ppb-1.
   NOx: short-lived ozone (34.4 mW m-2 per Tg N/yr, lifetime 0.25 yr) and methane terms (12.4 yr),
        calibrated on the GWP100 of Lee et al. (2021): 114 per kg N, or 34.7 per kg NO2.
   Contrails: annual energy forcing x ERF/RF (0.42), as a pulse at t = 0.
   Temperature: IPCC AR5 impulse response (Myhre et al., 2013), c = (0.631, 0.429) K/(W m-2),
        d = (8.4, 409.5) yr.
2. Health: non-linear exposure-response functions.
   PM2.5: GEMM NCD+LRI (Burnett et al., 2018), HR(z) = exp(theta T(z)), z = max(0, PM2.5 - 2.4),
        with the slope taken at the baseline PM2.5 of each cell (the curve is concave).
   Ozone: GBD log-linear COPD function, RR = 1.06 (1.03-1.10) per 10 ppb above the minimum-risk
        level TMREL, uniform between 29.1 and 35.7 ppb.
   Baseline death rate: 0.7 %/yr all causes (8.2 bn people, 65 % adults), split between causes with
        the WHO 2019 shares.
3. Central estimate and Monte Carlo. The random parameters are the discount rate (1.5, 2 or 2.5 %),
   the SCC, the VSL, the GEMM and ozone risk functions, the NOx and contrail forcing and the SAF
   contrail reduction. BAU and SAF use the same random draws.
4. Outputs: extra sections of numerical.dat and the figure Uncertainty.png.

The comments give the origin of each parameter: "Source:" (publication), "Tutorial" (value of the
basic method, kept), "Course data" (QAEI input files) or "Assumption:" (our own choice).
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import config as C
from .datfile import write_note, write_section, write_value
from .impact import (adult_population, climate_impact, climate_totals, health_impact,
                     monetize_impacts, valuation_totals)


# ======================================================================== 1. climate: temperature response
# Goal: express the climate effect of NOx and contrails as the mass of CO2 that gives the same
# DISCOUNTED damage (damage-equivalent, DE). The basic method uses GWP100: it gives the same weight to
# every year up to 100 years, then zero. The SCC that converts tonnes to dollars discounts the damage
# by exp(-rt). Here both steps use the same weighting in time, exp(-rt) with the rate r of the SCC.
# Steps: C1 CO2 left in the air, C2 CO2 forcing, C3 NOx forcing, C4 contrail forcing,
# C5 temperature response, C6 discounting, C7 check against Lee et al. (2021).

# Time axis. Assumption: step of 0.05 yr, horizon of 500 yr. After 500 yr the discount factor is
# below 1e-3 even at 1.5 %, so the integrals can stop there.
DT = 0.05
T_END = 500.0
TIME = np.arange(0.0, T_END + DT, DT)

# C1. Fraction of a CO2 pulse still in the air: A0 + sum of A_i exp(-t / TAU_i), TAU in years.
# Source: Joos et al. (2013), multi-model fit used in IPCC AR5. A0 = 21.7 % stays for millennia.
JOOS_A0 = 0.2173
JOOS_A = [0.2240, 0.2824, 0.2763]
JOOS_TAU = [394.4, 36.54, 4.304]

# C2. Radiative efficiency of CO2: 1.37e-5 W m-2 per ppb (Source: IPCC AR5, Myhre et al., 2013),
# divided by the mass of 1 ppb of CO2, 7.783e9 kg (2.123 Gt C per ppm x 44/12).
RE_CO2_PER_KG = 1.37e-5 / 7.783e9          # W m-2 per kg of CO2 in the atmosphere

# C5. Temperature response to a forcing pulse, with two boxes: upper ocean (8.4 yr) and deep ocean
# (409.5 yr). TEMP_C are sensitivities in K per W m-2, TEMP_D are time constants in years.
# Source: IPCC AR5 (Myhre et al., 2013), from Boucher and Reddy (2008).
TEMP_C = [0.631, 0.429]
TEMP_D = [8.4, 409.5]

# C3. NOx forcing is split into two pulses of opposite sign.
# Short-lived ozone (warming). Assumption: lifetime of 0.25 yr. The temperature reacts over years,
# so the exact value has little effect.
TAU_O3 = 0.25
# Methane terms (cooling): less CH4, so less long-term ozone and less stratospheric water vapour.
# Assumption: these terms all decay with the CH4 lifetime, so they are put in one pulse.
TAU_CH4 = 12.4                               # Source: CH4 perturbation lifetime, IPCC AR5
O3_SHORT_PER_KGN = 34.4e-3 / 1e9             # Source: Lee et al. (2021), 34.4 mW m-2 per Tg N/yr
GWP100_NOX_PER_KGN = 114.0                   # Source: Lee et al. (2021), net NOx GWP100 per kg N
N_TO_NO2 = 46.0 / 14.0                       # molar masses: per kg N -> per kg NO2


# C1. Fraction of a CO2 pulse left in the air after t years.
def co2_fraction_left(t):
    f = JOOS_A0
    for i in range(3):
        f = f + JOOS_A[i] * np.exp(-t / JOOS_TAU[i])
    return f


# C5. Temperature change (K) after t years, for a forcing of 1 W m-2 applied during 1 year.
def temperature_kernel(t):
    k = 0.0
    for j in range(2):
        k = k + TEMP_C[j] / TEMP_D[j] * np.exp(-t / TEMP_D[j])
    return k


# C5. Temperature change for a forcing time series: convolution of the forcing with the kernel.
def temperature_change(rf):
    kernel = temperature_kernel(TIME)
    return np.convolve(rf, kernel)[:len(TIME)] * DT


# C2. Forcing (W m-2) of 1 kg of CO2 emitted at t = 0.
def rf_co2_1kg():
    return RE_CO2_PER_KG * co2_fraction_left(TIME)


# Forcing pulse that decays as exp(-t / tau) and whose integral over time is "integral".
def exp_pulse(integral, tau):
    return integral / tau * np.exp(-TIME / tau)


# Integral of x(t) from 0 to "years" (trapezoidal rule).
def integral_up_to(x, years):
    keep = TIME <= years
    return np.trapezoid(x[keep], TIME[keep])


# C3. Forcing of 1 kg of N emitted as NOx: ozone pulse and methane pulse.
# The ozone pulse comes from Lee et al. (2021). The size of the methane pulse is CALIBRATED (our
# choice): the 100-yr integral of the NOx forcing, divided by the one of CO2, must equal the GWP100
# of Lee et al. (2021). With GWP100 as the metric we would get the basic method back; only the
# weighting in time is different. The methane integral comes out negative (cooling), -2.4e-11 W m-2 yr.
def nox_forcing_per_kgN():
    agwp100_co2 = integral_up_to(rf_co2_1kg(), 100)      # 9.2e-14 W m-2 yr per kg with this model
    target = GWP100_NOX_PER_KGN * agwp100_co2              # 100-yr integral that NOx must reach
    o3 = exp_pulse(O3_SHORT_PER_KGN, TAU_O3)
    # Methane integral that closes the GWP100. Only the part 1 - exp(-100 / TAU_CH4) of an
    # exponential pulse falls before 100 years.
    ch4_integral = (target - integral_up_to(o3, 100)) / (1.0 - np.exp(-100.0 / TAU_CH4))
    ch4 = exp_pulse(ch4_integral, TAU_CH4)
    return o3, ch4


# C4. Forcing of 1 J of contrail energy forcing.
# Assumption: contrails last a few hours, so all the forcing goes in the first time step (a pulse).
# The energy is spread over the Earth's area and over one year to give W m-2.
# The efficacy ERF/RF = 0.42 (Tutorial 3, Lee et al., 2021) is applied later, in climate().
def rf_contrail_1J():
    rf = np.zeros(len(TIME))
    rf[0] = 1.0 / (C.A_EARTH * C.SECONDS_PER_YEAR) / DT
    return rf


# C7. Check of the climate model: NOx GWP and GTP at 20, 50 and 100 years.
# Only GWP100 is calibrated, so GWP20 and GWP50 are an independent test (610 and 205 per kg N,
# against 619 and 205 in Lee et al., 2021). The values are written in numerical.dat.
def metrics_check():
    co2 = rf_co2_1kg()
    o3, ch4 = nox_forcing_per_kgN()
    nox = o3 + ch4
    dT_co2 = temperature_change(co2)
    dT_nox = temperature_change(nox)
    out = {}
    for h in [20, 50, 100]:
        i = int(round(h / DT))
        out[f"GWP{h}"] = integral_up_to(nox, h) / integral_up_to(co2, h)
        out[f"GTP{h}"] = dT_nox[i] / dT_co2[i]
    return out


# C6. Discounted integral: the year t has the weight exp(-r t), as in the SCC.
def discounted_integral(x, r):
    return np.trapezoid(x * np.exp(-r * TIME), TIME)


# Temperature change (K) for four unit pulses: 1 kg CO2, 1 kg N of NOx (ozone part and methane
# part) and 1 J of contrail EF. Computed once, then reused for every scenario and every draw.
def build_climate_model():
    o3, ch4 = nox_forcing_per_kgN()
    return {
        "dT_co2": temperature_change(rf_co2_1kg()),
        "dT_nox_o3": temperature_change(o3),
        "dT_nox_ch4": temperature_change(ch4),
        "dT_contrail": temperature_change(rf_contrail_1J()),
    }


# C6. Damage-equivalent factors at the rate r: discounted warming of one unit of X divided by the
# discounted warming of 1 kg of CO2. NOx in kg CO2 per kg NO2, contrails in kg CO2 per J of EF.
def damage_equivalents(model, r):
    co2 = discounted_integral(model["dT_co2"], r)
    return {
        "nox_o3": discounted_integral(model["dT_nox_o3"], r) / co2 / N_TO_NO2,
        "nox_ch4": discounted_integral(model["dT_nox_ch4"], r) / co2 / N_TO_NO2,
        "contrail": discounted_integral(model["dT_contrail"], r) / co2,
    }


# ======================================================================== 2. health: GEMM (PM2.5) and GBD (ozone)
# Goal: the basic method uses log-linear functions with the same slope everywhere. Here we use the
# exposure-response functions of recent global studies:
#  - for PM2.5, the risk of one more ug/m3 depends on the pollution already there (GEMM);
#  - ozone only acts above a minimum-risk level, and only on COPD deaths (GBD 2019).
# The population (8.2 bn, 65 % aged 30+) and the all-cause death rate (0.7 %/yr) are KEPT from
# Tutorial 4, so the difference with the basic method comes from the shape of the curves only.
# Steps: H1 adult population, H2 baseline rate by cause, H3 PM2.5 (GEMM), H4 ozone (GBD).

# H3. GEMM for non-communicable diseases and lower respiratory infections (NCD+LRI), adults 25+.
# Source: Burnett et al. (2018, PNAS), fit with the Chinese cohort. No risk below 2.4 ug/m3.
GEMM_THETA = 0.143
GEMM_THETA_SE = 0.01807        # standard error of theta
GEMM_ALPHA = 1.6
GEMM_MU = 15.5
GEMM_NU = 36.8
GEMM_CF = 2.4                  # ug/m3

# H4. Ozone and COPD deaths. Source: GBD 2019 Risk Factors Collaborators (2020, Lancet).
# RR = 1.06 per 10 ppb (95 % interval 1.03 to 1.10) above a minimum-risk level (TMREL) drawn
# uniformly between 29.1 and 35.7 ppb.
O3_RR10 = 1.06
O3_RR10_LO = 1.03
O3_RR10_HI = 1.10
TMREL_LO = 29.1
TMREL_HI = 35.7
TMREL_CENTRAL = (TMREL_LO + TMREL_HI) / 2      # 32.4 ppb

# H2. Share of each cause in world deaths, used to split the all-cause rate of the basic method.
# Source: WHO (2020), fact sheet of 9 December 2020, Global Health Estimates 2019: 55.4 M deaths, 74 % from NCDs, 2.6 M from lower
# respiratory infections, about 3.3 M from COPD. Assumption: the same shares in every grid cell.
DEATHS_2019 = 55.4e6
SHARE_NCD_LRI = (0.74 * DEATHS_2019 + 2.6e6) / DEATHS_2019      # 0.787
SHARE_COPD = 3.3e6 / DEATHS_2019                                  # 0.060


# H3. Slope dT/dz of the GEMM curve.
# The curve is T(z) = ln(1 + z/alpha) * w(z), with the logistic weight w(z) = 1 / (1 + exp(-(z - mu)/nu)).
# Product rule: dT/dz = w / (alpha + z) + ln(1 + z/alpha) * dw/dz, with dw/dz = w (1 - w) / nu.
def gemm_slope(z):
    w = 1.0 / (1.0 + np.exp(-(z - GEMM_MU) / GEMM_NU))
    dw_dz = w * (1.0 - w) / GEMM_NU
    return w / (GEMM_ALPHA + z) + np.log(1.0 + z / GEMM_ALPHA) * dw_dz


# H3. PM2.5 deaths per year.
# The route adds about 1e-5 ug/m3 per cell, so the change of ln(HR) is the slope of the curve at the
# baseline PM2.5 of the cell (Course data: GEOS-Chem baseline run) times the change. Where the air is
# already polluted (most of Asia), this slope is small.
# Deaths = adults x baseline rate x attributable fraction (1 - 1/HR), as in the GBD.
# Assumption: GEMM is fitted for adults aged 25+; we apply it to the 30+ population of the basic method.
def pm_deaths_gemm(pm_base, d_pm, pop30, theta):
    z0 = np.maximum(0.0, pm_base - GEMM_CF)
    d_ln_hr = theta * gemm_slope(z0) * d_pm
    d_ln_hr = np.where(pm_base + d_pm > GEMM_CF, d_ln_hr, 0.0)   # no effect below 2.4 ug/m3
    rate = C.PM_ALLCAUSE_RATE_30PLUS * SHARE_NCD_LRI              # H2: 0.7 %/yr x NCD+LRI share
    return float(np.sum(pop30 * rate * (1.0 - np.exp(-d_ln_hr))))


# H4. Ozone deaths per year: log-linear function applied only to the ozone above the TMREL, before
# and after adding the ozone of the route.
# The course data give the annual-mean ozone, while the GBD uses the mean of the daily 8-h maximum
# over the peak season. offset_ppb allows a shift between the two (see calibrate_o3_offset; it is 0
# for the QAEI baseline run).
def o3_deaths_gbd(o3_base_ppb, d_o3_ppb, pop30, rr10, tmrel, offset_ppb):
    beta = np.log(rr10) / 10.0                    # per ppb
    o3_before = o3_base_ppb + offset_ppb
    excess_before = np.maximum(0.0, o3_before - tmrel)
    excess_after = np.maximum(0.0, o3_before + d_o3_ppb - tmrel)
    rate = C.PM_ALLCAUSE_RATE_30PLUS * SHARE_COPD   # H2: 0.7 %/yr x COPD share
    return float(np.sum(pop30 * rate * (1.0 - np.exp(-beta * (excess_after - excess_before)))))


# H4. Smallest shift of the annual-mean ozone that puts 90 % of the adults above 32.4 ppb, the share
# given by Turnock et al. (2025) for the GBD ozone metric.
# The cells are sorted by ozone and the population is summed in this order: the result is the ozone
# level below which 10 % of the adults live. The QAEI baseline already meets the condition, so the
# shift is 0.
def calibrate_o3_offset(o3_base, pop30):
    order = np.argsort(o3_base.ravel())
    o3_sorted = o3_base.ravel()[order]
    pop_fraction = np.cumsum(pop30.ravel()[order]) / np.sum(pop30)
    o3_10_percent = np.interp(0.10, pop_fraction, o3_sorted)
    return max(0.0, TMREL_CENTRAL - o3_10_percent)


# ======================================================================== 3. central estimate and Monte Carlo
# Goal: put the two blocks together, value them in dollars, then repeat the calculation with the
# uncertain parameters drawn at random (Monte Carlo). This gives a range for the cost and the
# probability that SAF pays for itself.

# Valuation. Source: US EPA (2023), SCC of 2020 emissions in USD2020: 340 / 190 / 120 per t CO2 at
# 1.5 / 2.0 / 2.5 %. Tutorial 4 uses 226 USD2024 at 2 %, so the three values are multiplied by
# 226/190 (assumption: same ratio between the rates in USD2024). This gives 404 / 226 / 143 USD per t.
# The climate metric (step C6) uses the same rate as the SCC: this is the idea of the method.
RATES = [0.015, 0.020, 0.025]
SCC_BY_RATE = {
    0.015: 340.0 * C.SCC_USD_PER_TCO2 / 190.0,
    0.020: 190.0 * C.SCC_USD_PER_TCO2 / 190.0,
    0.025: 120.0 * C.SCC_USD_PER_TCO2 / 190.0,
}
CENTRAL_RATE = 0.020              # central EPA (2023) rate, as in Tutorial 4

# Monte Carlo distributions (used in sample_parameters):
# VSL. Source: US EPA (2014), Weibull fit to 26 studies; its mean is set to the Tutorial 4 value.
VSL_WEIBULL_SHAPE = 1.51
# NOx forcing. Assumption: lognormal multipliers on the ozone and methane forcing. The widths come
# from the uncertainty ranges of Lee et al. (2021). The two draws are correlated because both terms
# come from the same NOx chemistry.
NOX_O3_SIGMA = 0.26
NOX_CH4_SIGMA = 0.30
NOX_RHO = 0.74
# Contrail forcing. Source: Lee et al. (2021), contrail cirrus ERF 57.4 mW m-2, 5-95 % range 17-98,
# so a relative standard deviation of (98 - 17) / (2 x 1.645) / 57.4 = 0.43. Assumption: normal law.
CONTRAIL_ERF_REL_SD = 0.43


# Set-up, done once: climate model (C1 to C5), adult population (H1), baseline PM2.5 and ozone
# (Course data: GEOS-Chem baseline run, ozone in ppb), ozone offset (H4) and damage-equivalent
# factors at the three rates (C6). The seed fixes the random draws: every run gives the same numbers.
def setup(gc, n_mc=2000, seed=2026):
    adv = {
        "gc": gc,
        "n_mc": n_mc,
        "seed": seed,
        "pop30": adult_population(gc["population"]),
        "pm_base": gc["base"]["mean_sfc_PM"].astype(np.float64),
        "o3_base": gc["base"]["mean_sfc_O3"].astype(np.float64) * 1e9,
    }
    adv["o3_offset"] = calibrate_o3_offset(adv["o3_base"], adv["pop30"])

    model = build_climate_model()
    adv["de"] = {}
    for r in RATES:
        adv["de"][r] = damage_equivalents(model, r)

    # central estimate: every uncertain parameter at its central value, 2 % discount rate
    adv["central"] = {
        "rate": CENTRAL_RATE,
        "theta": GEMM_THETA,
        "rr10_o3": O3_RR10,
        "tmrel": TMREL_CENTRAL,
        "f_o3": 1.0,
        "f_ch4": 1.0,
        "f_contrail": 1.0,
        "vsl": C.vsl_usd(),
    }
    return adv


# Health block (H1 to H4) for the parameters p.
def health(adv, comp, p):
    pm = pm_deaths_gemm(adv["pm_base"], comp["d_pm_sfc_ugm3"], adv["pop30"], p["theta"])
    o3 = o3_deaths_gbd(adv["o3_base"], comp["d_o3_sfc_vmr"] * 1e9, adv["pop30"],
                       p["rr10_o3"], p["tmrel"], adv["o3_offset"])
    return {"o3_deaths": o3, "pm_deaths": pm}


# Climate block (t CO2eq). CO2 counts as itself (DE = 1). NOx and contrails are converted with the
# damage-equivalent factors at the chosen rate. f_o3, f_ch4 and f_contrail are the Monte Carlo
# multipliers on the forcing (1 for the central estimate).
def climate(adv, annual, ef_annual_j, p):
    de = adv["de"][p["rate"]]
    co2_t = annual["co2_kg"] / 1e3
    nox_t = annual["nox_kg"] * (p["f_o3"] * de["nox_o3"] + p["f_ch4"] * de["nox_ch4"]) / 1e3
    contrail_t = ef_annual_j * C.CONTRAIL_ERF_RF * p["f_contrail"] * de["contrail"] / 1e3
    return climate_totals(co2_t, nox_t, contrail_t)


# Health and climate blocks, valued with the VSL and with the SCC at the same discount rate.
# Without p, the central values are used.
def assess(adv, annual, comp, ef_annual_j, p=None):
    if p is None:
        p = adv["central"]
    h = health(adv, comp, p)
    cl = climate(adv, annual, ef_annual_j, p)
    v = valuation_totals(cl, h, p["vsl"], SCC_BY_RATE[p["rate"]])
    return h, cl, v


# Labels written in numerical.dat for the advanced method.
def labels(adv):
    de = adv["de"][CENTRAL_RATE]
    return {
        "climate_section": "Climate (temperature response, damage-equivalent CO2 at 2 %)",
        "nox_note": f"{de['nox_o3'] + de['nox_ch4']:.1f} kgCO2e/kgNOx (GWP100 basic: {C.GWP100_NOX})",
        "metric_note": "Climate metric: discounted temperature response (2 %), relative to CO2.",
    }


# Draws n_mc sets of uncertain parameters. Law and origin of each one:
#  rate          1.5, 2 or 2.5 %, each with probability 1/3 (rates: EPA 2023; equal weights: assumption)
#  theta         normal with the GEMM standard error (Burnett et al., 2018)
#  rr10_o3       lognormal with 95 % between 1.03 and 1.10 (GBD 2019; lognormal shape: assumption)
#  tmrel         uniform between 29.1 and 35.7 ppb (GBD 2019)
#  f_o3, f_ch4   correlated lognormal multipliers on the NOx forcing (see NOX_* above)
#  f_contrail    normal multiplier on the contrail ERF, kept above 0.05 (see CONTRAIL_ERF_REL_SD)
#  vsl           Weibull (EPA 2014) with the Tutorial 4 mean
#  saf_contrail  uniform between 0.80 and 0.85: SAF lowers the contrail EF by 20 % (Burkhardt et al.,
#                2018) to 15 % (Bock and Burkhardt, 2019); uniform law: assumption
# Not drawn: emissions, GEOS-Chem responses, BAU contrail EF, population, death rate, cause shares.
# The order of the draws below must not change, otherwise the random numbers change.
def sample_parameters(adv):
    n = adv["n_mc"]
    rng = np.random.default_rng(adv["seed"])
    z = rng.standard_normal((n, 2))       # two standard normal draws, for f_o3 and f_ch4
    s = {}
    s["rate"] = rng.choice(np.array(RATES), n)
    s["theta"] = rng.normal(GEMM_THETA, GEMM_THETA_SE, n)
    # 95 % interval of ln(RR) -> standard deviation = (ln(hi) - ln(lo)) / (2 x 1.96)
    sd_log_rr = (np.log(O3_RR10_HI) - np.log(O3_RR10_LO)) / (2 * 1.96)
    s["rr10_o3"] = np.exp(rng.normal(np.log(O3_RR10), sd_log_rr, n))
    s["tmrel"] = rng.uniform(TMREL_LO, TMREL_HI, n)
    # methane draw correlated with the ozone draw (correlation NOX_RHO)
    z_ch4 = NOX_RHO * z[:, 0] + np.sqrt(1 - NOX_RHO ** 2) * z[:, 1]
    s["f_o3"] = np.exp(NOX_O3_SIGMA * z[:, 0])
    s["f_ch4"] = np.exp(NOX_CH4_SIGMA * z_ch4)
    s["f_contrail"] = np.maximum(rng.normal(1.0, CONTRAIL_ERF_REL_SD, n), 0.05)
    # Weibull: mean = scale x Gamma(1 + 1/shape), so the scale is chosen to give a mean of 17.0 M USD
    vsl_scale = C.vsl_usd() / math.gamma(1 + 1 / VSL_WEIBULL_SHAPE)
    s["vsl"] = vsl_scale * rng.weibull(VSL_WEIBULL_SHAPE, n)
    s["saf_contrail"] = rng.uniform(C.SAF_CONTRAIL_EF_FACTOR_RANGE[0], C.SAF_CONTRAIL_EF_FACTOR_RANGE[1], n)
    return s


# Stores the results of draw i in the arrays of "out".
def save_draw(out, i, h, cl, v):
    out["total"][i] = v["total_usd"]
    out["climate"][i] = v["climate_usd"]
    out["air_quality"][i] = v["air_quality_usd"]
    out["contrail"][i] = v["contrail_usd"]
    out["climate_t"][i] = cl["total_t"]
    out["nox_t"][i] = cl["nox_co2eq_t"]
    out["contrail_t"][i] = cl["contrail_co2eq_t"]
    out["pm_deaths"][i] = h["pm_deaths"]
    out["o3_deaths"][i] = h["o3_deaths"]


# Monte Carlo for BAU and SAF. Both scenarios use the SAME draws, so the SAF benefit is not blurred
# by the noise of two different samples. The SAF contrail EF is the BAU EF times the sampled
# reduction. Benefit-cost ratio = avoided damage / extra fuel cost.
def monte_carlo(adv, res_bau, res_saf, extra_fuel_cost):
    s = sample_parameters(adv)
    n = adv["n_mc"]
    bau = {}
    saf = {}
    for name in ["total", "climate", "air_quality", "contrail", "climate_t", "nox_t", "contrail_t",
                 "pm_deaths", "o3_deaths"]:
        bau[name] = np.zeros(n)
        saf[name] = np.zeros(n)
    ef_bau = res_bau["contrail"]["annual_ef_j"]

    for i in range(n):
        # parameters of draw number i
        p = {}
        for name in s:
            p[name] = s[name][i]
        p["rate"] = float(p["rate"])

        h, cl, v = assess(adv, res_bau["annual"], res_bau["comp"], ef_bau, p)
        save_draw(bau, i, h, cl, v)
        h, cl, v = assess(adv, res_saf["annual"], res_saf["comp"], ef_bau * p["saf_contrail"], p)
        save_draw(saf, i, h, cl, v)

    benefit = bau["total"] - saf["total"]
    return {"samples": s, "BAU": bau, "SAF": saf, "benefit": benefit,
            "bc": benefit / extra_fuel_cost, "extra_fuel_cost": extra_fuel_cost}


# Mean, median, 5th and 95th percentiles (90 % range) of a sample.
def stats(x):
    return {"mean": np.mean(x), "median": np.median(x),
            "p05": np.percentile(x, 5), "p95": np.percentile(x, 95)}


# ======================================================================== 4. outputs: numerical.dat and Uncertainty.png

# Names of the Monte Carlo parameters in numerical.dat (saf_contrail has no effect on BAU, so it is
# left out of the variance shares).
PARAM_LABELS = {
    "rate": "discount rate (SCC and climate metric)",
    "vsl": "value of a statistical life",
    "theta": "GEMM PM2.5 risk coefficient",
    "rr10_o3": "ozone COPD relative risk",
    "tmrel": "ozone minimum-risk level",
    "f_o3": "NOx short-term O3 forcing",
    "f_ch4": "NOx CH4-related forcing",
    "f_contrail": "contrail cirrus ERF",
}


# Basic-method results (impact.py) for the same scenario, used in the comparison section.
def basic_central(res, population):
    h = health_impact(res["comp"], population)
    cl = climate_impact(res["annual"], res["contrail"])
    return h, cl, monetize_impacts(cl, h)


# Rank of each value (0 for the smallest). Equal values get different ranks, in their order in x.
def ranks(x):
    order = np.argsort(x, kind="stable")
    r = np.zeros(len(x))
    r[order] = np.arange(len(x))
    return r


# Share of the variance of the total cost explained by each parameter: squared Spearman rank
# correlation, divided by the sum over all parameters.
# Assumption: this approximation ignores interactions (a Sobol analysis would include them), but it
# is enough to rank the parameters.
def variance_shares(samples, y):
    names = list(PARAM_LABELS.keys())
    rho2 = np.zeros(len(names))
    for k in range(len(names)):
        rho = np.corrcoef(ranks(samples[names[k]]), ranks(y))[0, 1]
        rho2[k] = rho ** 2
    return names, rho2 / np.sum(rho2)


# Writes the mean of a Monte Carlo sample, with the 5-95 % range in the comment.
def write_mean_and_range(f, label, x, unit):
    s = stats(x)
    write_value(f, label, s["mean"], unit, f"5-95 %: {s['p05']:.3g} to {s['p95']:.3g}")


# Ratio a / b written as a comment, for example "x1.28".
def ratio_text(a, b):
    return f"x{a / b:.2f}"


# Extra sections of numerical.dat for the scenario "key" (BAU or SAF):
#  - advanced against basic method (central values);
#  - Monte Carlo ranges;
#  - BAU file: share of the variance and parameters of the method;
#  - SAF file: benefit-cost of the switch to SAF, year-round and November-January only.
def write_extra_sections(f, key, adv, mc, runs):
    res = runs[key]
    hb, clb, vb = basic_central(res, adv["gc"]["population"])
    h = res["health"]
    cl = res["climate"]
    v = res["value"]

    write_section(f, "Advanced vs basic method (central estimates)")
    write_value(f, "PM2.5 mortalities - basic (EPA log-linear)", hb["pm_deaths"], "deaths/yr")
    write_value(f, "PM2.5 mortalities - advanced (GEMM NCD+LRI)", h["pm_deaths"], "deaths/yr",
                ratio_text(h["pm_deaths"], hb["pm_deaths"]))
    write_value(f, "Ozone mortalities - basic (Jerrett 2009)", hb["o3_deaths"], "deaths/yr")
    write_value(f, "Ozone mortalities - advanced (GBD COPD > TMREL)", h["o3_deaths"], "deaths/yr",
                ratio_text(h["o3_deaths"], hb["o3_deaths"]))
    write_value(f, "NOx climate impact - basic (GWP100)", clb["nox_co2eq_t"], "tCO2eq")
    write_value(f, "NOx climate impact - advanced", cl["nox_co2eq_t"], "tCO2eq",
                ratio_text(cl["nox_co2eq_t"], clb["nox_co2eq_t"]))
    write_value(f, "Contrail climate impact - basic (GWP100)", clb["contrail_co2eq_t"], "tCO2eq")
    write_value(f, "Contrail climate impact - advanced", cl["contrail_co2eq_t"], "tCO2eq",
                ratio_text(cl["contrail_co2eq_t"], clb["contrail_co2eq_t"]))
    write_value(f, "Total environmental cost - basic", vb["total_usd"], "USD")
    write_value(f, "Total environmental cost - advanced (central)", v["total_usd"], "USD",
                ratio_text(v["total_usd"], vb["total_usd"]))

    d = mc[key]
    write_section(f, "Monte Carlo uncertainty (advanced method)")
    write_note(f, f"N = {adv['n_mc']} samples; columns: mean, then 5th-95th percentile range")
    write_mean_and_range(f, "Total environmental cost - mean", d["total"], "USD")
    write_mean_and_range(f, "Climate cost - mean", d["climate"], "USD")
    write_mean_and_range(f, "Air-quality cost - mean", d["air_quality"], "USD")
    write_mean_and_range(f, "Climate impact (CO2 + NOx + contrails) - mean", d["climate_t"], "tCO2eq")
    write_mean_and_range(f, "Climate impact of NOx - mean", d["nox_t"], "tCO2eq")
    write_mean_and_range(f, "Climate impact of contrails - mean", d["contrail_t"], "tCO2eq")
    write_mean_and_range(f, "PM2.5 mortalities - mean", d["pm_deaths"], "deaths/yr")
    write_mean_and_range(f, "Ozone mortalities - mean", d["o3_deaths"], "deaths/yr")
    write_mean_and_range(f, "Environmental cost per ASK - mean", d["total"] / res["seat_km"], "USD/ASK")

    if key == "BAU":
        write_section(f, "Contribution to the variance of the total cost (rank correlation)")
        names, shares = variance_shares(mc["samples"], d["total"])
        order = np.flip(np.argsort(shares))       # largest share first
        for k in order:
            write_value(f, PARAM_LABELS[names[k]], 100 * shares[k], "%")
        write_section(f, "Advanced method parameters")
        write_parameters(f, adv)
    else:
        b = mc["benefit"]
        bc = mc["bc"]
        extra = mc["extra_fuel_cost"]
        extra_high = extra * C.JET_FUEL_USD_PER_BBL_HIGH / C.JET_FUEL_USD_PER_BBL   # at 152 USD/bbl
        write_section(f, "SAF switch: benefit-cost (Monte Carlo)")
        write_value(f, "Extra fuel cost of SAF", extra, "USD/yr", f"{C.JET_FUEL_USD_PER_BBL:.0f} USD/bbl, 2x price")
        write_mean_and_range(f, "Environmental benefit - mean", b, "USD/yr")
        write_mean_and_range(f, "Benefit-cost ratio - mean", bc, "-")
        write_value(f, "Benefit-cost ratio - median", np.median(bc), "-")
        prob = np.sum(bc > 1) / len(bc)
        prob_high = np.sum(b > extra_high) / len(b)
        write_value(f, "Probability that benefit > cost", 100 * prob, "%")
        write_value(f, "Probability that benefit > cost at 152 USD/bbl", 100 * prob_high, "%")
        write_value(f, "Break-even SAF price premium (median)", 100 * np.median(b) / extra, "% of jet fuel price")
        write_winter_saf(f, mc, runs["BAU"], res)


# SAF used only on the November-January departures (report, Part B3). Each sample's benefit is split
# into its contrail part, scaled by the winter share of the annual contrail EF, and the rest (NOx and
# air quality), scaled by the winter share of the flights. The extra fuel cost scales with the flights.
def winter_bc(contrail_benefit, other_benefit, extra_fuel_cost, contrail):
    flight_share = contrail["winter_flight_share"]
    ef_share = contrail["winter_ef_share"]
    benefit = contrail_benefit * ef_share + other_benefit * flight_share
    return benefit / (extra_fuel_cost * flight_share)


def write_winter_saf(f, mc, res_bau, res_saf):
    extra = mc["extra_fuel_cost"]
    contrail = res_bau["contrail"]
    vb = res_bau["value"]
    vs = res_saf["value"]
    contrail_benefit = vb["contrail_usd"] - vs["contrail_usd"]
    other_benefit = (vb["total_usd"] - vb["contrail_usd"]) - (vs["total_usd"] - vs["contrail_usd"])
    write_value(f, "Benefit-cost ratio - central, year-round", (contrail_benefit + other_benefit) / extra, "-")
    write_value(f, "Benefit-cost ratio - central, Nov-Jan only",
                winter_bc(contrail_benefit, other_benefit, extra, contrail), "-")

    contrail_benefit = mc["BAU"]["contrail"] - mc["SAF"]["contrail"]
    other_benefit = mc["benefit"] - contrail_benefit
    bc = winter_bc(contrail_benefit, other_benefit, extra, contrail)
    write_mean_and_range(f, "Benefit-cost ratio, Nov-Jan only - mean", bc, "-")
    prob = np.sum(bc > 1) / len(bc)
    write_value(f, "Probability that benefit > cost, Nov-Jan only", 100 * prob, "%")


# Parameters and checks of the method: damage-equivalents at the three rates, GWP/GTP check (C7),
# baseline PM2.5 and GEMM slope seen by the population, baseline ozone, ozone offset, cause shares.
def write_parameters(f, adv):
    for r in RATES:
        de = adv["de"][r]
        write_value(f, f"Damage-equivalent of NOx at {100 * r:.1f} %", de["nox_o3"] + de["nox_ch4"],
                    "kgCO2e/kgNOx", f"SCC {SCC_BY_RATE[r]:.0f} USD/t")
        # ratio to the contrail GWP100 of the basic method (contrails.ef_to_co2eq_kg)
        write_value(f, f"Damage-equivalent of contrails at {100 * r:.1f} %",
                    de["contrail"] * C.AGWP100_CO2 * C.A_EARTH * C.SECONDS_PER_YEAR, "x GWP100")

    m = metrics_check()
    write_value(f, "Temperature model check: NOx GWP20 / GTP20", f"{m['GWP20']:.0f} / {m['GTP20']:.0f}",
                "per kg N", "Lee et al. 2021: 619 / -222")
    write_value(f, "Temperature model check: NOx GWP50 / GTP50", f"{m['GWP50']:.0f} / {m['GTP50']:.0f}",
                "per kg N", "Lee et al. 2021: 205 / -69")
    write_value(f, "Temperature model check: NOx GWP100 / GTP100", f"{m['GWP100']:.0f} / {m['GTP100']:.0f}",
                "per kg N", "Lee et al. 2021: 114 / 13 (GWP100 calibrated)")

    pop30 = adv["pop30"]
    slope = GEMM_THETA * gemm_slope(np.maximum(0.0, adv["pm_base"] - GEMM_CF))
    write_value(f, "Population-weighted baseline PM2.5", np.sum(pop30 * adv["pm_base"]) / np.sum(pop30), "ug/m3")
    write_value(f, "Population-weighted GEMM slope d(lnHR)/dPM", np.sum(pop30 * slope) / np.sum(pop30),
                "per ug/m3", f"basic: ln(1.01) = {np.log(C.PM_RR_PER_UGM3):.4f}")
    write_value(f, "Population-weighted baseline O3 (annual mean)", np.sum(pop30 * adv["o3_base"]) / np.sum(pop30), "ppbv")
    write_value(f, "Offset annual mean -> peak-season MDA8 (calibrated)", adv["o3_offset"], "ppbv",
                "90 % of people above 32.4 ppb")
    write_value(f, "Cause share of baseline deaths: NCD+LRI / COPD", f"{SHARE_NCD_LRI:.3f} / {SHARE_COPD:.3f}",
                "-", "WHO 2019")


# ------------------------------------------------------------------------ figure
INK = "#191919"        # text and lines
INK2 = "#666666"       # axes
GRID = "#e4e4e4"       # grid lines
BLUE = "#257de0"       # histogram bars


# Light style: no top and right axes, grey horizontal grid lines.
def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK2)
    ax.spines["bottom"].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


# Uncertainty.png (Figure A1 of the report): (a) total cost of BAU, (b) SAF benefit-cost ratio.
def plot_uncertainty(out_dir, adv, mc, res_bau):
    hb, clb, vb = basic_central(res_bau, adv["gc"]["population"])
    basic_total = vb["total_usd"] / 1e6
    central_total = res_bau["value"]["total_usd"] / 1e6
    total = mc["BAU"]["total"] / 1e6
    bc = mc["bc"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.2), dpi=200)

    # (a) histogram of the total cost, with the basic and the central advanced values
    ax1.hist(total, bins=60, color=BLUE, edgecolor="white", linewidth=0.4)
    ymax = ax1.get_ylim()[1] * 1.12
    ax1.set_ylim(0, ymax)
    ax1.axvline(basic_total, color=INK, lw=1, ls="--")
    ax1.text(basic_total, 0.97 * ymax, f"basic: {basic_total:.0f} ",
             fontsize=7, color=INK, va="top", ha="right")
    ax1.axvline(central_total, color=INK, lw=1, ls="-")
    ax1.text(central_total, 0.97 * ymax, f" advanced (central): {central_total:.0f}",
             fontsize=7, color=INK, va="top", ha="left")
    p05 = np.percentile(total, 5)
    p95 = np.percentile(total, 95)
    ax1.set_title(f"(a) BAU environmental cost, M USD/yr (90 % range {p05:.0f}-{p95:.0f})",
                  fontsize=8.5, color=INK, loc="left")
    ax1.set_xlabel("Total environmental cost (M USD2024 per year)", fontsize=8, color=INK2)
    ax1.set_ylabel("Monte Carlo samples", fontsize=8, color=INK2)
    clean_axes(ax1)

    # (b) histogram of the benefit-cost ratio, with the break-even line B/C = 1
    ax2.hist(bc, bins=60, color=BLUE, edgecolor="white", linewidth=0.4)
    ymax = ax2.get_ylim()[1] * 1.12
    ax2.set_ylim(0, ymax)
    ax2.axvline(1.0, color=INK, lw=1, ls="--")
    ax2.text(1.0, 0.99 * ymax, "break-even (B/C = 1) ", fontsize=7, color=INK, va="top", ha="right")
    prob_bc = np.sum(bc > 1) / len(bc)
    ax2.set_title(f"(b) SAF benefit/cost ratio (P[B/C > 1] = {100 * prob_bc:.0f} %)",
                  fontsize=8.5, color=INK, loc="left")
    ax2.set_xlabel("Environmental benefit / extra fuel cost (-)", fontsize=8, color=INK2)
    clean_axes(ax2)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "Uncertainty.png"))
    plt.close(fig)
