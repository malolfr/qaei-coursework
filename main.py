"""QAEI coursework 2026: airline impact assessment beyond CO2.

Usage:  python main.py path/to/data [--airline premium|budget|legacy] [--basic-only] [--mc N] [--out DIR]

path/to/data must contain the folders Emissions, GC_Output and QAEI_Contrails of the QAEI input data.
The results go to Results_Basic and Results_Advanced.
Basic: basic methods of Sets 1 to 4. Advanced: advanced method of Set 4 (impact), applied to the
emissions, composition and contrail results of the basic method.
"""
import argparse
import os
import time

import numpy as np

from qaei import config as C
from qaei.advanced import setup
from qaei.composition import load_gc
from qaei.pipeline import run_method


def print_summary(res, method):
    a = res["annual"]
    total = res["value"]["total_usd"]
    print(f"   fuel {a['fuel_kg'] / 1e6:.2f} Gg | NOx {a['nox_kg'] / 1e3:.1f} t | "
          f"nvPM {a['nvpm_number']:.2e} | total cost {total / 1e6:.1f} M USD ({method}, BAU)")


def main():
    parser = argparse.ArgumentParser(description="QAEI coursework 2026: airline impact assessment beyond CO2")
    parser.add_argument("data_path", help="folder with Emissions/, GC_Output/, QAEI_Contrails/")
    parser.add_argument("--airline", default=C.DEFAULT_AIRLINE, choices=["budget", "premium", "legacy"])
    parser.add_argument("--basic-only", action="store_true", help="skip the advanced method")
    parser.add_argument("--out", default=".", help="where to create Results_Basic/ and Results_Advanced/")
    parser.add_argument("--mc", type=int, default=5000, help="number of Monte Carlo samples")
    args = parser.parse_args()

    airline = C.AIRLINES[args.airline]
    t0 = time.time()
    print(f"QAEI assessment: {airline['label']} - {airline['aircraft']}, "
          f"{airline['origin']}-{airline['destination']}")
    gc = load_gc(args.data_path, airline["data_name"])

    print("[1/2] Basic methods ...")
    runs, mc = run_method(airline, gc, args.data_path, os.path.join(args.out, "Results_Basic"), "basic")
    print_summary(runs["BAU"], "basic")

    if not args.basic_only:
        print("[2/2] Advanced method (Set 4 - Impact: GEMM/GBD health functions, temperature-response "
              "climate metric, Monte Carlo valuation) ...")
        adv = setup(gc, n_mc=args.mc)
        runs, mc = run_method(airline, gc, args.data_path, os.path.join(args.out, "Results_Advanced"),
                              "advanced", adv)
        print_summary(runs["BAU"], "advanced")
        total = mc["BAU"]["total"]
        mean = np.mean(total) / 1e6
        p05 = np.percentile(total, 5) / 1e6
        p95 = np.percentile(total, 95) / 1e6
        bc_median = np.median(mc["bc"])
        prob_bc = np.sum(mc["bc"] > 1) / len(mc["bc"])
        print(f"   Monte Carlo ({args.mc} samples): total cost {mean:.1f} M USD "
              f"(90 % range {p05:.1f}-{p95:.1f}); SAF benefit/cost {bc_median:.2f} "
              f"(P[B/C > 1] = {100 * prob_bc:.0f} %)")

    print(f"Done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
