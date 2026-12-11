"""Set 2: composition, basic method (Tutorial 2).

The QAEI GEOS-Chem runs (C48 cubed-sphere grid) give the annual-mean atmosphere with 28.1 Gg/yr of
NOx emitted along the route ('<route>_data_v2.npz') and without it ('base_data_v2.npz').
We assume the response is linear in the NOx emitted, so the change caused by the airline is
(case - base) x (airline NOx / 28.1 Gg).

The functions are those of Tutorial 2. The coursework files give ozone as a mass per cell (kg), so it
is first converted to a mixing ratio (mol/mol) with the air mass of the cell.
"""
import os

import numpy as np
import xarray as xr

from . import config as C


def read_nc(path, variable):
    ds = xr.open_dataset(path)
    values = np.array(ds[variable].values, dtype=float)
    ds.close()
    return values


def load_gc(data_path, data_name):
    folder = os.path.join(data_path, "GC_Output")
    case = dict(np.load(os.path.join(folder, data_name.lower() + "_data_v2.npz")))
    base = dict(np.load(os.path.join(folder, "base_data_v2.npz")))
    grid_file = os.path.join(folder, "c48_grid.nc4")
    pop = read_nc(os.path.join(folder, "Population_2015_c48.nc"), "pop")
    return {
        "case": case,
        "base": base,
        "lat": read_nc(grid_file, "lat"),
        "lon": read_nc(grid_file, "lon"),
        "area": np.array(case["cs_area"], dtype=float),
        "population": pop.reshape(6, 48, 48),
    }


def mass_to_vv(mass_kg, air_kg, mol_mass):
    return (mass_kg / mol_mass) / (air_kg / C.M_AIR)


def calc_burden(vv, air, mol_mass):
    return float(np.sum(vv * air / C.M_AIR * mol_mass))


def calc_column(vv, air, area):
    mol = vv * air / C.M_AIR
    return np.sum(mol, axis=0) / area / 4.4615e-4


def weighted_mean(field, weights):
    return float(np.sum(weights * field) / np.sum(weights))


def process_atmos(gc, nox_kg_per_year):
    case = gc["case"]
    base = gc["base"]
    area = gc["area"]
    pop = gc["population"]
    scale = nox_kg_per_year / C.REFERENCE_NOX_KG

    air_case = case["mean_global_air_mass"].astype(np.float64)
    air_base = base["mean_global_air_mass"].astype(np.float64)
    vv_case = mass_to_vv(case["mean_global_O3"].astype(np.float64), air_case, C.M_O3)
    vv_base = mass_to_vv(base["mean_global_O3"].astype(np.float64), air_base, C.M_O3)

    d_o3_burden = (calc_burden(vv_case, air_case, C.M_O3) - calc_burden(vv_base, air_base, C.M_O3)) * scale
    d_column = (calc_column(vv_case, air_case, area) - calc_column(vv_base, air_base, area)) * scale
    d_o3_sfc = (case["mean_sfc_O3"] - base["mean_sfc_O3"]) * scale
    d_pm = (case["mean_sfc_PM"].astype(np.float64) - base["mean_sfc_PM"].astype(np.float64)) * scale

    return {
        "scale": scale,
        "d_o3_global_kg": d_o3_burden,
        "d_o3_sfc_vmr": d_o3_sfc,
        "d_pm_sfc_ugm3": d_pm,
        "pw_o3_ppbv": weighted_mean(d_o3_sfc * 1e9, pop),
        "pw_pm_ugm3": weighted_mean(d_pm, pop),
        "column_mean_du": weighted_mean(d_column, area),
    }
