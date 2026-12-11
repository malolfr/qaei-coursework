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


# ======================================================================== reading the data

# Reads some variables of a netCDF file and returns them in a dictionary of numpy arrays.
def read_nc(path, variables):
    ds = xr.open_dataset(path)
    data = {}
    for v in variables:
        data[v] = ds[v].values
    ds.close()
    return data


# Reads the GEOS-Chem results (route case and baseline), the grid and the population.
# Every field is on the cubed-sphere grid: 6 faces of 48 x 48 cells.
def load_gc(data_path, data_name):
    folder = os.path.join(data_path, "GC_Output")
    case = dict(np.load(os.path.join(folder, data_name.lower() + "_data_v2.npz")))
    base = dict(np.load(os.path.join(folder, "base_data_v2.npz")))
    grid = read_nc(os.path.join(folder, "c48_grid.nc4"), ["lat", "lon"])
    pop = read_nc(os.path.join(folder, "Population_2015_c48.nc"), ["pop"])["pop"]
    return {
        "case": case,
        "base": base,
        "lat": np.array(grid["lat"], dtype=float),
        "lon": np.array(grid["lon"], dtype=float),
        "area": np.array(case["cs_area"], dtype=float),
        "population": np.array(pop, dtype=float).reshape(6, 48, 48),
    }


# ======================================================================== Tutorial 2 functions

# Mass of a gas (kg) -> mixing ratio (mol of gas per mol of air).
def mass_to_vv(mass_kg, air_kg, mol_mass):
    return (mass_kg / mol_mass) / (air_kg / C.M_AIR)


# Total mass (kg) of a gas in the atmosphere, from its mixing ratio.
def calc_burden(vv, air, mol_mass):
    return float(np.sum(vv * air / C.M_AIR * mol_mass))


# Column of a gas in Dobson units (1 DU = 4.4615e-4 mol/m2), summed over the vertical levels.
def calc_column(vv, air, area):
    mol = vv * air / C.M_AIR
    return np.sum(mol, axis=0) / area / 4.4615e-4


# Population-weighted mean of a surface field.
def calc_exposure(concentration, population):
    return float(np.sum(population * concentration) / np.sum(population))


# Area-weighted mean of a surface field.
def area_mean(field, area):
    return float(np.sum(field * area) / np.sum(area))


# ======================================================================== response to the airline NOx

def process_atmos(gc, nox_kg_per_year):
    case = gc["case"]
    base = gc["base"]
    area = gc["area"]
    pop = gc["population"]
    scale = nox_kg_per_year / C.REFERENCE_NOX_KG

    # 3D ozone: mass (kg) -> mixing ratio (mol/mol), as in the tutorial
    air_case = case["mean_global_air_mass"].astype(np.float64)
    air_base = base["mean_global_air_mass"].astype(np.float64)
    vv_case = mass_to_vv(case["mean_global_O3"].astype(np.float64), air_case, C.M_O3)
    vv_base = mass_to_vv(base["mean_global_O3"].astype(np.float64), air_base, C.M_O3)

    # change of the total ozone mass (kg) and of the ozone column (DU), scaled to the airline NOx
    d_o3_burden = (calc_burden(vv_case, air_case, C.M_O3) - calc_burden(vv_base, air_base, C.M_O3)) * scale
    d_column = (calc_column(vv_case, air_case, area) - calc_column(vv_base, air_base, area)) * scale

    # change of surface ozone (mol/mol) and surface PM2.5 (ug/m3)
    d_o3_sfc = (case["mean_sfc_O3"] - base["mean_sfc_O3"]) * scale
    d_pm = (case["mean_sfc_PM"].astype(np.float64) - base["mean_sfc_PM"].astype(np.float64)) * scale

    return {
        "scale": scale,
        "d_o3_global_kg": d_o3_burden,
        "d_o3_column_du": d_column,
        "d_o3_sfc_vmr": d_o3_sfc,
        "d_pm_sfc_ugm3": d_pm,
        "pw_o3_ppbv": calc_exposure(d_o3_sfc * 1e9, pop),
        "pw_pm_ugm3": calc_exposure(d_pm, pop),
        "column_mean_du": area_mean(d_column, area),
    }
