"""Set 1: emissions, basic method (Tutorials 1 and 2).

The aircraft flies the great circle between the two airports at constant altitude and Mach number.
Cruise fuel comes from the Breguet range equation. The NOx and nvPM emission indices come from the
Boeing Fuel Flow Method 2 (BFFM2). The fuel burned is then placed on a 1 deg x 1 deg x 100 m grid.
"""
import numpy as np

from . import config as C

FT_TO_M = 0.3048


# ======================================================================== geometry and atmosphere

# Great-circle distance (m) between two (lat, lon) points in degrees, haversine formula.
def great_circle_distance(origin, destination):
    lat1, lon1 = np.radians(origin)
    lat2, lon2 = np.radians(destination)
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * C.R_EARTH * np.arcsin(np.sqrt(h))


# Points on the great circle at the fractions f (0 = origin, 1 = destination) of the route.
# Each airport is turned into a unit vector (x, y, z); the point at fraction f is the weighted sum
# A * P1 + B * P2 (spherical interpolation), converted back to latitude and longitude.
def great_circle_points(origin, destination, f):
    lat1, lon1 = np.radians(origin)
    lat2, lon2 = np.radians(destination)
    x1, y1, z1 = np.cos(lat1) * np.cos(lon1), np.cos(lat1) * np.sin(lon1), np.sin(lat1)
    x2, y2, z2 = np.cos(lat2) * np.cos(lon2), np.cos(lat2) * np.sin(lon2), np.sin(lat2)
    sigma = great_circle_distance(origin, destination) / C.R_EARTH   # angle between the airports
    A = np.sin((1 - f) * sigma) / np.sin(sigma)
    B = np.sin(f * sigma) / np.sin(sigma)
    x = A * x1 + B * x2
    y = A * y1 + B * y2
    z = A * z1 + B * z2
    lat = np.degrees(np.arctan2(z, np.sqrt(x ** 2 + y ** 2)))
    lon = np.degrees(np.arctan2(y, x))
    return lat, lon


# International Standard Atmosphere: temperature (K), pressure (Pa) and speed of sound (m/s)
# at altitude h (m). Lapse rate of 6.5 K/km up to 11 km, then constant temperature.
def isa(h):
    exponent = C.G0 / (0.0065 * C.R_AIR)
    if h <= 11000.0:
        T = C.T_SL - 0.0065 * h
        p = C.P_SL * (T / C.T_SL) ** exponent
    else:
        T = C.T_SL - 0.0065 * 11000.0
        p11 = C.P_SL * (T / C.T_SL) ** exponent
        p = p11 * np.exp(-C.G0 * (h - 11000.0) / (C.R_AIR * T))
    a = np.sqrt(C.GAMMA_AIR * C.R_AIR * T)
    return T, p, a


# Specific humidity (kg/kg) for a relative humidity over liquid water.
# Saturation pressure from the Magnus formula used in the tutorials.
def specific_humidity(T, p, rh_liquid):
    e_sat = 611.2 * np.exp((17.62 * T - 4812.9) / (T - 30.03))
    e = rh_liquid * e_sat
    return 0.622 * e / (p - 0.378 * e)


# Area (m2) of the cells of a latitude-longitude grid, one value per latitude band.
def latlon_cell_area(lat_edges_deg, dlon_deg):
    phi = np.radians(lat_edges_deg)
    return C.R_EARTH ** 2 * np.radians(dlon_deg) * (np.sin(phi[1:]) - np.sin(phi[:-1]))


# ======================================================================== cruise fuel (Breguet)

# Fuel (kg) burned over a distance, for a given mass at the end of the cruise (Breguet range equation).
def breguet_fuel(l_over_d, distance_m, landing_mass_kg):
    c = C.G0 / (l_over_d * C.LHV_FUEL * C.ETA_OVERALL)
    return landing_mass_kg * (np.exp(c * distance_m) - 1.0)


# Cruise fuel of one flight (kg).
# The landing mass contains the reserve fuel, and the reserve depends on the fuel flow, so the
# calculation is repeated until the reserve stops changing.
def cruise_fuel(airline, distance_m, cruise_time_s):
    empty_mass = airline["mtow"] - C.PAX_MASS * airline["seats"] - airline["fuel_capacity"]
    payload = C.PAX_MASS * airline["seats"] * airline["load_factor"]
    reserve = 0.0
    for iteration in range(50):
        landing_mass = empty_mass + payload + reserve
        fuel = breguet_fuel(airline["l_over_d"], distance_m, landing_mass)
        new_reserve = C.RESERVE_TIME_H * 3600.0 * fuel / cruise_time_s
        if abs(new_reserve - reserve) < 1e-6:
            break
        reserve = new_reserve

    if landing_mass + fuel > airline["mtow"]:
        print("Warning: the take-off mass is above the MTOW")
    if fuel + reserve > airline["fuel_capacity"]:
        print("Warning: the fuel needed is above the fuel capacity")
    return float(fuel)


# ======================================================================== emission indices (BFFM2)

# Interpolation in log-log space between the 4 ICAO points.
# np.interp needs increasing x values; the ICAO fuel flows go from take-off (largest) to idle,
# so the arrays are reversed. Zero values are replaced by 1e-30 to allow the logarithm.
def loglog_interp(x, xp, fp):
    log_xp = np.log(np.array(xp)[::-1])
    log_fp = np.log(np.maximum(np.array(fp)[::-1], 1e-30))
    return np.exp(np.interp(np.log(x), log_xp, log_fp))


# BFFM2 at cruise. Returns EI NOx (g/kg), EI nvPM mass (mg/kg) and EI nvPM number (1/kg).
#   1. the cruise fuel flow of one engine is converted to the equivalent sea-level fuel flow;
#   2. the sea-level emission indices are read from the ICAO data at this fuel flow;
#   3. EI NOx is corrected back to cruise conditions (pressure, temperature and humidity).
def bffm2_cruise_ei(engine, ff_cruise, T, p, mach, q):
    theta = T / C.T_SL
    delta = p / C.P_SL
    ff_sea_level = ff_cruise * theta ** 3.8 / delta * np.exp(0.2 * mach ** 2)
    ff_icao = np.array(engine["fuel_flow"]) * np.array(C.BFFM2_INSTALLATION)

    ei_nox_sea_level = loglog_interp(ff_sea_level, ff_icao, engine["ei_nox"])
    humidity_factor = np.exp(-19.0 * (q - 0.0063))
    ei_nox = ei_nox_sea_level * np.sqrt(delta ** 1.02 / theta ** 3.3) * humidity_factor

    # nvPM: no altitude correction in the basic method
    ei_nvpm_mass = loglog_interp(ff_sea_level, ff_icao, engine["ei_nvpm_mass"])
    ei_nvpm_number = loglog_interp(ff_sea_level, ff_icao, engine["ei_nvpm_number"])
    return float(ei_nox), float(ei_nvpm_mass), float(ei_nvpm_number)


# ======================================================================== emissions of one flight

# Emissions of ONE flight with the basic method. The result is a dictionary.
# The route is cut into n_track segments of equal length; each segment burns the same fuel,
# placed at the middle of the segment (track_lat, track_lon, track_fuel_kg).
def basic_flight_emissions(airline, scenario, n_track=2000):
    origin = C.AIRPORTS[airline["origin"]]
    destination = C.AIRPORTS[airline["destination"]]
    altitude = airline["cruise_altitude_ft"] * FT_TO_M
    mach = airline["cruise_mach"]

    # cruise: distance, speed and time
    distance = float(great_circle_distance(origin, destination))
    T, p, a = isa(altitude)
    speed = mach * a
    cruise_time = distance / speed

    fuel = cruise_fuel(airline, distance, cruise_time)

    # emission indices at the mean cruise fuel flow of one engine
    q = specific_humidity(T, p, C.CRUISE_RH)
    ff_engine = fuel / cruise_time / airline["n_engines"]
    ei_nox, ei_nvpm_mass, ei_nvpm_number = bffm2_cruise_ei(airline["engine"], ff_engine, T, p, mach, q)

    # fuel scenario (SAF changes the NOx and particle emissions)
    ei_nox = ei_nox * scenario["nox_factor"]
    ei_nvpm_mass = ei_nvpm_mass * scenario["nvpm_factor"]
    ei_nvpm_number = ei_nvpm_number * scenario["nvpm_factor"]

    # middle of each segment, at the fractions 0.5/n, 1.5/n, ..., (n - 0.5)/n of the route
    f = (np.arange(n_track) + 0.5) / n_track
    track_lat, track_lon = great_circle_points(origin, destination, f)

    return {
        "distance_m": distance,
        "cruise_time_s": cruise_time,
        "fuel_kg": fuel,
        "co2_kg": C.EI_CO2 * fuel,
        "h2o_kg": C.EI_H2O * fuel,
        "nox_kg": fuel * ei_nox / 1e3,
        "nvpm_mass_kg": fuel * ei_nvpm_mass / 1e6,
        "nvpm_number": fuel * ei_nvpm_number,
        "ei_nox_g_per_kg": ei_nox,
        "ei_nvpm_mass_mg_per_kg": ei_nvpm_mass,
        "ei_nvpm_number_per_kg": ei_nvpm_number,
        "track_lat": track_lat,
        "track_lon": track_lon,
        "track_alt_m": np.full(n_track, altitude),
        "track_fuel_kg": np.full(n_track, fuel / n_track),
    }


# One year of flights: number of flights and total emissions.
def annual_totals(flight, airline):
    n_flights = 2 * airline["round_trips_per_day"] * C.DAYS_PER_YEAR
    annual = {"flights": n_flights}
    for key in ["fuel_kg", "co2_kg", "h2o_kg", "nox_kg", "nvpm_mass_kg", "nvpm_number"]:
        annual[key] = n_flights * flight[key]
    return annual


# ======================================================================== 3D grid of the fuel burn

GRID_DLON = 1.0       # deg
GRID_DLAT = 1.0       # deg
GRID_DZ = 100.0       # m
GRID_ZTOP = 16000.0   # m


# Annual fuel burn (kg) in each cell of the 1 deg x 1 deg x 100 m grid.
# grid[k, j, i] is the cell of altitude index k, latitude index j and longitude index i.
def grid_mission(flight, n_flights):
    lon_edges = np.arange(-180.0, 180.0 + GRID_DLON, GRID_DLON)
    lat_edges = np.arange(-90.0, 90.0 + GRID_DLAT, GRID_DLAT)
    z_edges = np.arange(0.0, GRID_ZTOP + GRID_DZ, GRID_DZ)
    grid = np.zeros((len(z_edges) - 1, len(lat_edges) - 1, len(lon_edges) - 1))

    for n in range(len(flight["track_fuel_kg"])):
        lon = (flight["track_lon"][n] + 180.0) % 360.0 - 180.0     # longitude between -180 and 180
        i = int(np.floor((lon + 180.0) / GRID_DLON))
        j = int(np.floor((flight["track_lat"][n] + 90.0) / GRID_DLAT))
        k = int(np.floor(flight["track_alt_m"][n] / GRID_DZ))
        grid[k, j, i] += flight["track_fuel_kg"][n] * n_flights

    return grid, lon_edges, lat_edges
