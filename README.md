# beeball-thermostat

Code for the heat balance of the defensive honeybee ball ("bee-balling") around a hornet: an analytically solvable
model, fitted to digitised field records, showing that the ball is a thermostat with a slowly drifting set point and
that the dying hornet heats itself.

Accompanies the manuscript *Are hornet-killing bee balls thermostats? A solvable heat-balance model fitted to
field records* (in preparation).

## Contents

```
src/beeball/    the model as a Python package
  params.py       parameters (radius, heat capacity, conductivity, h, bee mass) and derived quantities
  sphere.py       eigenvalues, series solutions for the conducting sphere, local thermostat, finite volumes
  lumped.py       well-mixed ball: fixed power, proportional and saturated thermostats, closed forms
  hornet.py       lumped hornet with a Gaussian burst of its own heat
  fitting.py      multistart least squares, standard errors, AIC/BIC
  data.py         readers for the digitised records
scripts/        the pipeline, run in numerical order
data/           inputs: digitised records and published plateau temperatures (see data/README.md)
```

Outputs are not stored in the repository: running the pipeline creates `results/`, `figures/` and `tex/`.

## Run

Python 3.9 or later.

```bash
python -m pip install -r requirements.txt
make            # same as: make analysis figures numbers  (about 10 minutes: the hornet fits and the regulation schemes take ~4-5 each)
```

| Script | Does | Output |
|---|---|---|
| `01_digitize_hosono.py PDF` | digitise Hosono et al. 2017 Fig. 2 (needs the publisher's PDF and poppler's `pdfimages`) | `data/digitized/hosono2017_fig2.csv` |
| `02_digitize_ono.py PDF` | digitise Ono et al. 1987 Fig. 2 | `data/digitized/ono1987_fig2.csv` |
| `05_heat_transfer_coefficient.py` | h from Churchill's correlation plus radiation | `results/h_estimate.csv` |
| `10_verify.py` | series against finite volumes and closed forms; convergence | `results/verification.csv`, `results/series_convergence.csv` |
| `20_fit_ball.py` | fixed-power and thermostat models fitted to the two ball records | `results/ball_fits.csv` and others |
| `25_regulation_schemes.py` | four spatial schemes of heat production (local, central, two zones, core) fitted to the centre records (~5 min) | `results/regulation_schemes*.csv` |
| `22_model_checks.py` | model checks that do not assume independent errors: residual autocorrelation and AIC with an effective number of points; hold-out prediction (fit up to 15, 20 or 25 min, predict the rest) (~2 min) | `results/aic_*.csv`, `holdout_*.csv` |
| `26_two_mode.py` | alternative heating rule with two modes (high, then maintenance once the local temperature reaches a threshold, no return), well-mixed and local versions, with hold-out test, grid check and a fit with κ free; paper appendix "A two-mode heating rule" (~10 min) | `results/two_mode_*.csv` |
| `30_fit_hornet.py` | maximum-principle test, hornet fits, joint ball + hornet fit | `results/hornet_*.csv`, `results/joint_*.csv` |
| `40_thermostat_section.py` | per-bee powers, unregulated counterfactual, literature tests, boundary layer | `results/thermostat_numbers.json` and CSVs |
| `50_figures.py` | all figures | `figures/*.png` |
| `55_graphical_abstract_data.py` | data for the graphical abstract | `tex/graphical_abstract/ga_*.csv` |
| `60_numbers_tex.py` | LaTeX macros for every number quoted in the manuscript | `tex/numbers.tex` |
| `61_tables_tex.py` | LaTeX tables of every fitted parameter | `tex/tables/*.tex` |

The digitised CSVs are included, so steps 01-02 are only needed to redo the digitisation. Figures use the
TeX Gyre Pagella font when it is installed and DejaVu Serif otherwise.

## Main parameters

| Symbol | Value | Source |
|---|---|---|
| volumetric heat capacity ρc | 1.20 × 10⁶ J m⁻³ K⁻¹ (360 kg m⁻³ × 3340 J kg⁻¹ K⁻¹) | Basak et al. 1996, Table 3 |
| conductivity k | 0.20 W m⁻¹ K⁻¹ | Basak et al. 1996 |
| heat-transfer coefficient h | 11 W m⁻² K⁻¹ (10.9-12.8) | Churchill 1983 + radiation |
| ball radius b | 3.0 cm (Hosono, not reported; 2.0-3.4 explored), 2.55 cm (Ono, 250 bees) | |
| bee mass | 0.1 g | Esch 1960 |

## Data

The digitised values come from published figures: Hosono et al. 2017, *Entomological Science* 20:163-167,
doi:10.1111/ens.12248, and Ono et al. 1987, *Experientia* 43:1031-1034, doi:10.1007/BF01952231. Cite those papers
when using them. The publishers' PDFs are not included.

## Licence

Not chosen yet.
