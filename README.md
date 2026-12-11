# QAEI coursework 2026: airline impact assessment beyond CO₂

Premium (charter) airline: Gulfstream G650ER (2 × Rolls-Royce BR725) from Los Angeles (LAX) to Mykonos (JMK),
one round trip per day, load factor 60 %. Name of the route in the QAEI data: `LONG`.

## Run

```bash
conda env create -f environment.yml
```

```bash
conda activate qaei
```

```bash
python main.py path/to/data
```

`path/to/data` contains the folders `Emissions/`, `GC_Output/` and `QAEI_Contrails/`.

Options: `--airline budget|premium|legacy` (default `premium`), `--basic-only`, `--mc N` (number of Monte Carlo
samples, default 5000, fixed seed), `--out DIR`. A run takes about 5 s.

| Folder | Content |
|---|---|
| `Results_Basic/` | `numerical.dat` (BAU), `numerical_SAF.dat` (SAF scenario, Part B of the report), `Fuelburn.png`, `Ozone.png`, `PM.png`; the `.dat` files end with the other numbers quoted in the report (SAF benefit-cost of Table B3, darkness, winter contrails, PM2.5 exposure in Asia), and `Damage.png` and `Ozone_PM.png` are Figures B1 and B2 |
| `Results_Advanced/` | the same files with the advanced impact method; the `.dat` files have extra sections (comparison with the basic method, Monte Carlo uncertainty), and `Uncertainty.png` is Figure A1 of the report |

## Methods

Sets 1 to 4 use the basic methods. Set 4 (impact) also has an advanced method: it takes the emissions,
composition and contrail energy forcing of the basic method and changes the impact and valuation step.

| Module | Set | Method |
|---|---|---|
| `qaei/config.py` | | airlines, aircraft, engines and airports (Tutorial 1 data cards), constants, fuel scenarios |
| `qaei/emissions.py` | 1 basic | great circle, cruise only (ISA, FL428, M0.88), Breguet (L/D = 17, η = 0.30), BFFM2 for NOx and nvPM, 1° × 1° × 100 m grid |
| `qaei/composition.py` | 2 basic | reading of the netCDF/npz files; linear scaling of the QAEI GEOS-Chem C48 response (28.1 Gg NOx case minus baseline) |
| `qaei/contrails.py` | 3 basic | pre-computed pyContrails/CoCiP energy forcing, GWP100 conversion (ERF/RF = 0.42) |
| `qaei/impact.py` | 4 basic | GWP100 (NOx = 34.7), log-linear functions of the EPA (PM2.5) and of Jerrett et al. 2009 (O₃), VSL and SCC |
| `qaei/advanced.py` | 4 advanced | (1) temperature-response model: CO₂ impulse response of Joos et al. (2013), NOx short-term O₃ and CH₄ terms (Lee et al., 2021), contrail pulse, AR5 temperature response, damage-equivalent CO₂ at the discount rate of the SCC; (2) GEMM NCD+LRI for PM2.5 (Burnett et al., 2018) and GBD COPD function for ozone above the TMREL; (3) central estimate and Monte Carlo; (4) extra `.dat` sections and `Uncertainty.png` |
| `qaei/pipeline.py` | | impact chain for BAU and SAF, writing of `numerical.dat`, cartopy maps |
| `qaei/supporting.py` | | numbers and Figure B1 of the report that the specification does not ask for |
| `qaei/datfile.py` | | functions that write one line of `numerical.dat` |

The SAF scenario (no sulphur, −50 % particles, −5 % NOx, fuel price × 2) is written to `numerical_SAF.dat`.
For SAF the pre-computed contrail energy forcing is multiplied by 0.80 in the central case, and by a factor
between 0.80 and 0.85 in the Monte Carlo (Burkhardt et al., 2018; Bock and Burkhardt, 2019).
