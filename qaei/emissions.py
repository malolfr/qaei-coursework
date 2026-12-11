"""Set 1: emissions, basic method (Tutorials 1 and 2).

The aircraft flies the great circle between the two airports at constant altitude and Mach number.
Cruise fuel comes from the Breguet range equation. The NOx and nvPM emission indices come from the
Boeing Fuel Flow Method 2 (BFFM2). The fuel burned is then placed on a 1 deg x 1 deg x 100 m grid.
"""
import numpy as np

from . import config as C

FT_TO_M = 0.3048
GRID_DLON = 1.0       # deg
GRID_DLAT = 1.0       # deg
GRID_DZ = 100.0       # m
GRID_ZTOP = 16000.0   # m


def great_circle_distance(origin, destination):
    lat1, lon1 = np.radians(origin)
    lat2, lon2 = np.radians(destination)
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * C.R_EARTH * np.arcsin(np.sqrt(h))


def great_circle_points(origin, destination, f):
    lat1, lon1 = np.radians(origin)
    lat2, lon2 = np.radians(destination)
    x1 = np.cos(lat1) * np.cos(lon1)
    y1 = np.cos(lat1) * np.sin(lon1)
    z1 = np.sin(lat1)
    x2 = np.cos(lat2) * np.cos(lon2)
    y2 = np.cos(lat2) * np.sin(lon2)
    z2 = np.sin(lat2)

    sigma = great_circle_distance(origin, destination) / C.R_EARTH
    A = np.sin((1 - f) * sigma) / np.sin(sigma)
    B = np.sin(f * sigma) / np.sin(sigma)
    x = A * x1 + B * x2
    y = A * y1 + B * y2
    z = A * z1 + B * z2

    lat = np.degrees(np.arctan2(z, np.sqrt(x ** 2 + y ** 2)))
    lon = np.degrees(np.arctan2(y, x))
    return lat, lon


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


def specific_humidity(T, p, rh_liquid):
    e_sat = 611.2 * np.exp((17.62 * T - 4812.9) / (T - 30.03))
    e = rh_liquid * e_sat
    return 0.622 * e / (p - 0.378 * e)


def latlon_cell_area(lat_edges_deg, dlon_deg):
    phi = np.radians(lat_edges_deg)
    return C.R_EARTH ** 2 * np.radians(dlon_deg) * (np.sin(phi[1:]) - np.sin(phi[:-1]))


def breguet_fuel(l_over_d, distance_m, landing_mass_kg):
    c = C.G0 / (l_over_d * C.LHV_FUEL * C.ETA_OVERALL)
    return landing_mass_kg * (np.exp(c * distance_m) - 1.0)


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


def loglog_interp(x, xp, fp):
    log_xp = np.log(np.flip(xp))
    log_fp = np.log(np.maximum(np.flip(fp), 1e-30))
    return np.exp(np.interp(np.log(x), log_xp, log_fp))


def bffm2_cruise_ei(engine, ff_cruise, T, p, mach, q):
    theta = T / C.T_SL
    delta = p / C.P_SL
    ff_sea_level = ff_cruise * theta ** 3.8 / delta * np.exp(0.2 * mach ** 2)
    ff_icao = np.array(engine["fuel_flow"]) * np.array(C.BFFM2_INSTALLATION)

    ei_nox_sea_level = loglog_interp(ff_sea_level, ff_icao, engine["ei_nox"])
    humidity_factor = np.exp(-19.0 * (q - 0.0063))
    ei_nox = ei_nox_sea_level * np.sqrt(delta ** 1.02 / theta ** 3.3) * humidity_factor
    ei_nvpm_mass = loglog_interp(ff_sea_level, ff_icao, engine["ei_nvpm_mass"])
    ei_nvpm_number = loglog_interp(ff_sea_level, ff_icao, engine["ei_nvpm_number"])
    return float(ei_nox), float(ei_nvpm_mass), float(ei_nvpm_number)


def basic_flight_emissions(airline, scenario, n_track=2000):
    origin = C.AIRPORTS[airline["origin"]]
    destination = C.AIRPORTS[airline["destination"]]
    altitude = airline["cruise_altitude_ft"] * FT_TO_M
    mach = airline["cruise_mach"]

    distance = float(great_circle_distance(origin, destination))
    T, p, a = isa(altitude)
    speed = mach * a
    cruise_time = distance / speed
    fuel = cruise_fuel(airline, distance, cruise_time)

    q = specific_humidity(T, p, C.CRUISE_RH)
    ff_engine = fuel / cruise_time / airline["n_engines"]
    ei_nox, ei_nvpm_mass, ei_nvpm_number = bffm2_cruise_ei(airline["engine"], ff_engine, T, p, mach, q)
    ei_nox = ei_nox * scenario["nox_factor"]
    ei_nvpm_mass = ei_nvpm_mass * scenario["nvpm_factor"]
    ei_nvpm_number = ei_nvpm_number * scenario["nvpm_factor"]

    f = (np.arange(n_track) + 0.5) / n_track
    track_lat, track_lon = great_circle_points(origin, destination, f)

    return {
        "distance_m": distance,
        "cruise_time_s": cruise_time,
        "altitude_m": altitude,
        "fuel_kg": fuel,
        "co2_kg": C.EI_CO2 * fuel,
        "nox_kg": fuel * ei_nox / 1e3,
        "nvpm_mass_kg": fuel * ei_nvpm_mass / 1e6,
        "nvpm_number": fuel * ei_nvpm_number,
        "ei_nox_g_per_kg": ei_nox,
        "ei_nvpm_mass_mg_per_kg": ei_nvpm_mass,
        "ei_nvpm_number_per_kg": ei_nvpm_number,
        "track_lat": track_lat,
        "track_lon": track_lon,
    }


def annual_totals(flight, airline):
    n_flights = 2 * airline["round_trips_per_day"] * C.DAYS_PER_YEAR
    annual = {"flights": n_flights}
    for key in ["fuel_kg", "co2_kg", "nox_kg", "nvpm_mass_kg", "nvpm_number"]:
        annual[key] = n_flights * flight[key]
    return annual


def grid_mission(flight, n_flights):
    lon_edges = np.arange(-180.0, 180.0 + GRID_DLON, GRID_DLON)
    lat_edges = np.arange(-90.0, 90.0 + GRID_DLAT, GRID_DLAT)
    z_edges = np.arange(0.0, GRID_ZTOP + GRID_DZ, GRID_DZ)
    grid = np.zeros((len(z_edges) - 1, len(lat_edges) - 1, len(lon_edges) - 1))

    n_points = len(flight["track_lat"])
    fuel_per_point = flight["fuel_kg"] / n_points * n_flights
    k = int(np.floor(flight["altitude_m"] / GRID_DZ))
    for n in range(n_points):
        lon = (flight["track_lon"][n] + 180.0) % 360.0 - 180.0
        i = int(np.floor((lon + 180.0) / GRID_DLON))
        j = int(np.floor((flight["track_lat"][n] + 90.0) / GRID_DLAT))
        grid[k, j, i] += fuel_per_point
    return grid, lon_edges, lat_edges
