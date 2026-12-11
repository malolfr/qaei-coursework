"""Input data of the problem: airports, engines, aircraft, constants and fuel scenarios.

Aircraft, engine and airport data come from the data cards of QAEI Tutorial 1.
The LTO arrays are in the order take-off (100 %), climb-out (85 %), approach (30 %), idle (7 %).
"""


# Converts degrees, minutes, seconds to decimal degrees (south and west are negative).
def dms(d, m, s, hemi):
    value = d + m / 60.0 + s / 3600.0
    if hemi == "S" or hemi == "W":
        value = -value
    return value


# (latitude, longitude) of each airport in degrees
AIRPORTS = {
    "STN": (dms(51, 53, 6, "N"), dms(0, 14, 6, "E")),
    "BER": (dms(52, 22, 0, "N"), dms(13, 30, 12, "E")),
    "LAX": (dms(33, 56, 33, "N"), dms(118, 24, 29, "W")),
    "JMK": (dms(37, 26, 6, "N"), dms(25, 20, 53, "E")),
    "LHR": (dms(51, 28, 39, "N"), dms(0, 27, 41, "W")),
    "BOS": (dms(42, 21, 47, "N"), dms(71, 0, 23, "W")),
}


# Engine data from the ICAO emissions databank (Tutorial 1 data cards).
#   fuel_flow       fuel flow of one engine at the 4 LTO points, kg/s
#   ei_nox          g of NOx (as NO2) per kg of fuel
#   ei_nvpm_mass    mg of soot per kg of fuel
#   ei_nvpm_number  soot particles per kg of fuel
LEAP_1B = {
    "name": "CFM International LEAP-1B27 (TAPS II)",
    "fuel_flow": [1.014, 0.826, 0.273, 0.095],
    "ei_nox": [55.26, 23.26, 11.59, 4.59],
    "ei_nvpm_mass": [0.0, 0.0, 3.2, 0.2],
    "ei_nvpm_number": [2.80e10, 2.62e10, 1.11e14, 2.00e13],
}
BR725 = {
    "name": "Rolls-Royce Deutschland BR700-725A1-12 (Z-ring)",
    "fuel_flow": [0.789, 0.650, 0.221, 0.085],
    "ei_nox": [16.92, 13.32, 7.81, 3.38],
    "ei_nvpm_mass": [216.7, 227.3, 20.8, 22.4],
    "ei_nvpm_number": [1.13e15, 1.65e15, 1.09e15, 1.34e15],
}
PW1100G = {
    "name": "Pratt & Whitney PW1130G-JM (TALON X)",
    "fuel_flow": [1.023, 0.839, 0.279, 0.099],
    "ei_nox": [28.88, 22.01, 10.79, 5.74],
    "ei_nvpm_mass": [37.7, 31.4, 0.4, 2.7],
    "ei_nvpm_number": [3.12e14, 4.01e14, 4.07e13, 3.25e14],
}


# The three airlines of the coursework (Tutorial 1 data cards). Masses in kg.
# data_name is the name of the route in the QAEI input files.
# cruise_altitude_ft is our choice of cruise altitude for the basic method.
AIRLINES = {
    "budget": {
        "label": "Budget airline", "aircraft": "Boeing 737 MAX 8",
        "engine": LEAP_1B, "n_engines": 2,
        "origin": "STN", "destination": "BER", "data_name": "EUR",
        "load_factor": 0.99, "seats": 178, "round_trips_per_day": 1,
        "mtow": 82.6e3, "fuel_capacity": 20.7e3, "l_over_d": 18.0,
        "cruise_mach": 0.79, "cruise_altitude_ft": 37000,
    },
    "premium": {
        "label": "Premium (charter) airline", "aircraft": "Gulfstream G650ER",
        "engine": BR725, "n_engines": 2,
        "origin": "LAX", "destination": "JMK", "data_name": "LONG",
        "load_factor": 0.60, "seats": 19, "round_trips_per_day": 1,
        "mtow": 47.0e3, "fuel_capacity": 21.9e3, "l_over_d": 17.0,
        # FL428 is the middle of GEOS-Chem level 32 (163.7 hPa)
        "cruise_mach": 0.88, "cruise_altitude_ft": 42800,
    },
    "legacy": {
        "label": "Legacy airline", "aircraft": "Airbus A321neo",
        "engine": PW1100G, "n_engines": 2,
        "origin": "LHR", "destination": "BOS", "data_name": "ATLANTIC",
        "load_factor": 0.80, "seats": 206, "round_trips_per_day": 1,
        "mtow": 97.0e3, "fuel_capacity": 26.3e3, "l_over_d": 20.0,
        "cruise_mach": 0.78, "cruise_altitude_ft": 35000,
    },
}

DEFAULT_AIRLINE = "premium"


# ======================================================================== physical constants
G0 = 9.80665                 # m/s2
R_EARTH = 6.371e6            # m, mean radius (gives the 11,237 km of the QAEI contrail files)
A_EARTH = 5.1e14             # m2 (Tutorial 4)
R_AIR = 287.05               # J/(kg K)
GAMMA_AIR = 1.4
P_SL = 101325.0              # Pa
T_SL = 288.15                # K
M_AIR = 28.97e-3             # kg/mol
M_O3 = 48.0e-3               # kg/mol

DAYS_PER_YEAR = 365.25                 # Tutorial 2 (also used for the NOx total of the input data)
SECONDS_PER_YEAR = 365 * 24 * 3600     # Tutorial 4, contrail GWP conversion

# ======================================================================== Set 1: emissions
LHV_FUEL = 43.2e6            # J/kg (Tutorial 1)
ETA_OVERALL = 0.30           # overall efficiency in the Breguet equation (Tutorial 1)
PAX_MASS = 100.0             # kg per passenger with baggage (Tutorial 1)
RESERVE_TIME_H = 0.75        # our assumption: 45 min of cruise fuel left at landing
EI_CO2 = 3.16                # kg CO2 per kg fuel (Tutorial 1)
EI_H2O = 1.24                # kg H2O per kg fuel (Tutorial 1)

# BFFM2 installation factors on the ICAO fuel flows [take-off, climb-out, approach, idle]
BFFM2_INSTALLATION = [1.010, 1.013, 1.020, 1.100]
CRUISE_RH = 0.60             # relative humidity used in the BFFM2 humidity correction

# ======================================================================== Set 2: composition
REFERENCE_NOX_KG = 28.1e6    # kg of NO2 per year emitted in each GEOS-Chem case run

# ======================================================================== Sets 3 and 4: climate (Tutorials 2 and 4)
GWP100_NOX = 34.7            # kg CO2eq per kg NOx (as NO2), Lee et al. (2021)
AGWP100_CO2 = 8.8e-14        # W m-2 yr per kg CO2
CONTRAIL_ERF_RF = 0.42       # contrail efficacy ERF/RF, Lee et al. (2021)

# ======================================================================== Set 4: health (Tutorial 4)
POP_TOTAL_NOW = 8.2e9                # world population
FRAC_POP_30PLUS = 0.65               # share of the population aged 30 and over
PM_ALLCAUSE_RATE_30PLUS = 0.007      # all-cause death rate of adults, per year
PM_RR_PER_UGM3 = 1.01                # EPA: +1 % deaths per +1 ug/m3 of PM2.5
O3_RESP_RATE = 490e-6                # respiratory death rate, per year
O3_RR_PER_10PPB = 1.14               # Jerrett et al. (2009): +14 % per +10 ppbv of ozone

# ======================================================================== Set 4: valuation (Tutorial 4), USD of 2024
VSL_US_2006 = 7.4e6
VSL_DEFLATOR_RATIO = 1.49            # price index 2024 / 2006
VSL_GDP_RATIO = 1.86                 # GDP per capita 2024 / 2006
VSL_INCOME_ELASTICITY = 0.7
SCC_USD_PER_TCO2 = 226.0             # US EPA (2023), 2 % discount rate
CURRENCY = "USD2024"


# Value of a statistical life in USD2024, updated from 2006 as in Tutorial 4 (17.0 M USD).
def vsl_usd():
    return VSL_US_2006 * VSL_DEFLATOR_RATIO * VSL_GDP_RATIO ** VSL_INCOME_ELASTICITY


# ======================================================================== fuel scenarios
# The factors multiply the BAU emission indices and the fuel price.
SCENARIOS = {
    "BAU": {"key": "BAU", "label": "Business as usual (conventional Jet A-1)",
            "nvpm_factor": 1.0, "nox_factor": 1.0, "fuel_price_factor": 1.0},
    "SAF": {"key": "SAF", "label": "Sulphur-free SAF: -50 % particles, -5 % NOx, 2x fuel price",
            "nvpm_factor": 0.5, "nox_factor": 0.95, "fuel_price_factor": 2.0},
}

# Jet fuel price: IATA average for 2024 (99 USD per barrel), the same year as the valuation.
# One barrel is 158.987 L and the fuel density is 0.80 kg/L.
JET_FUEL_USD_PER_BBL = 99.0
JET_FUEL_USD_PER_BBL_HIGH = 152.0     # IATA forecast for 2026, used as a sensitivity case
KG_PER_BBL = 158.987 * 0.80
JET_FUEL_PRICE_USD_PER_KG = JET_FUEL_USD_PER_BBL / KG_PER_BBL

# Contrails with SAF. With half the soot particles, the contrails form half as many ice crystals.
# Burkhardt et al. (2018) find that this lowers the contrail cirrus forcing by about 20 %, and
# Bock and Burkhardt (2019) by about 15 %. The pre-computed energy forcing is multiplied by 0.80
# (central value) and by a factor between 0.80 and 0.85 in the Monte Carlo.
SAF_CONTRAIL_EF_FACTOR = 0.80
SAF_CONTRAIL_EF_FACTOR_RANGE = (0.80, 0.85)
