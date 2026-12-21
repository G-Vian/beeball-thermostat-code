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
figures_src/    LaTeX (TikZ) source of the schematic figure of the ball and the model
```

Outputs are not stored in the repository: running the pipeline creates `results/`, `figures/` and `tex/`.

## Run

Python 3.9 or later.

```bash
python -m pip install -r requirements.txt
make            # same as: make analysis figures numbers check  (about 50 minutes on one core; see the times below)
```

| Script | Does | Output |
|---|---|---|
| `01_digitize_hosono.py PDF` | digitise Hosono et al. 2017 Fig. 2 (needs the publisher's PDF and poppler's `pdfimages`) | `data/digitized/hosono2017_fig2.csv` |
| `02_digitize_ono.py PDF` | digitise Ono et al. 1987 Fig. 2 | `data/digitized/ono1987_fig2.csv` |
| `03_thermography_hosono.py IMAGE OUT.png` | surface temperature of the balls in the thermographs of Hosono et al. 2017, Fig. 3, read against the colour bar of each panel (needs the figure extracted from the publisher's PDF, e.g. `pdfimages -f 4 -l 4 -all hosono2017.pdf f3`); outlines of the balls drawn by hand | statistics on screen, `OUT.png` with the outlines |
| `05_heat_transfer_coefficient.py` | h from Churchill's correlation plus radiation | `results/h_estimate.csv` |
| `10_verify.py` | series against finite volumes and closed forms; convergence | `results/verification.csv`, `results/series_convergence.csv` |
| `20_fit_ball.py` | fixed-power and thermostat models fitted to the two ball records (~4 min) | `results/ball_fits.csv` and others |
| `25_regulation_schemes.py` | four spatial schemes of heat production (local, central, two zones, core) fitted to the centre records (~12 min) | `results/regulation_schemes*.csv` |
| `22_model_checks.py` | model checks that do not assume independent errors: residual autocorrelation and AIC with an effective number of points; hold-out prediction (fit up to 15, 20 or 25 min, predict the rest) (~8 min) | `results/aic_*.csv`, `holdout_*.csv` |
| `26_two_mode.py` | alternative heating rule with two modes (high, then maintenance once the local temperature reaches a threshold, no return), well-mixed and local versions, with hold-out test, grid check, sensitivity to the spread of the thresholds and to the bound on a_H, and a fit with κ free; paper appendix "A two-mode heating rule" (~20 min) | `results/two_mode_*.csv` |
| `27_on_off_bees.py` | on-off bees with different switch-off temperatures and finite endurance, compared with the drifting thermostat; paper appendix "A candidate mechanism for the drift" (~5 min) | statistics on screen, `figures/fig_on_off_bees.pdf` |
| `30_fit_hornet.py` | maximum-principle test, hornet fits, joint ball + hornet fit (~3 min) | `results/hornet_*.csv`, `results/joint_*.csv` |
| `40_thermostat_section.py` | per-bee powers, unregulated counterfactual, literature tests, boundary layer | `results/thermostat_numbers.json` and CSVs |
| `50_figures.py` | all figures | `figures/*.png`, `figures/fig1_ball_thermostat.pdf` |
| `55_graphical_abstract_data.py` | data for the graphical abstract | `tex/graphical_abstract/ga_*.csv` |
| `60_numbers_tex.py` | LaTeX macros for every number quoted in the manuscript | `tex/numbers.tex` |
| `61_tables_tex.py` | LaTeX tables of every fitted parameter | `tex/tables/*.tex` |
| `63_compare_numbers.py REF [NEW] [TEX ...]` | lists the macros that differ between two versions of `numbers.tex` (for example the manuscript's and a fresh run); macros used in the given LaTeX files are marked | report on screen; exit code 1 if a used macro differs |
| `62_check_equations.py` | symbolic check (SymPy) of the equations of the main text and appendices, of the units in the table of symbols and of 20 numbers of the text recomputed from the parameters; checks the algebra, not the assumptions of the model (a few seconds) | report on screen; exit code 1 if any check fails |

The digitised CSVs are included, so steps 01-03 are only needed to redo the digitisation. The schematic figure is
compiled in `figures_src/` with `latexmk -pdf fig_system.tex`. Figures use the
TeX Gyre Pagella font when it is installed and DejaVu Serif otherwise.

## Reproducibility

Several fits have more than one local minimum, and with few random starting points the best fit found can depend
on the versions of numpy and scipy. The pipeline is written so that it does not:

- the single-temperature models (`20`, and the hold-out fits in `22`) use 64 random starts;
- the four spatial schemes (`25`) start from eight informed points (twelve for the core scheme), on both sides of
  the two minima these fits have, plus eight random ones, and the best fit is then polished with ODE tolerances of
  1e-9 instead of 1e-6, so that the noise of the solver does not move the optimum;
- the local version of the two-mode rule (`26`) is fitted by a deterministic grid and compass search that uses no
  random numbers and no scipy optimiser; the thresholds of the bees in a shell are spread over 0.2 K so that the
  fitted curve is a continuous function of the parameters (with a single sharp threshold the misfit jumps between
  neighbouring parameter values);
- hornet time constants are reported to two significant figures (their standard errors are 3-30 s).

To check that the results do not depend on the random starts, rerun with another seed or with more starts, for
example `BEEBALL_SEED_OFFSET=100 make analysis numbers` or `BEEBALL_EXTRA_STARTS=8 make analysis numbers`, and
compare: `python scripts/63_compare_numbers.py old/numbers.tex tex/numbers.tex`. Runs with seed offsets 0 and 100
gave identical `tex/numbers.tex` files (all 624 macros).

Parameters that the data do not identify are written as "n.i." in `numbers.tex`: the ceiling `a` of the saturated
thermostat (M2) for the *A. cerana* record, which the fitted output never reaches (the fit equals that of the linear
law M3), and any parameter whose standard error exceeds its value (the gain `mu` of the fixed set point M1 for the
*A. mellifera* record). The tables in `tex/tables/` show the values at which the optimiser stopped. Two onset powers
of the spatial schemes (local and two-zone schemes, *A. cerana*) lie within 0.01 mW of a rounding boundary (59.5
and 62.5 mW), so on another machine they may differ by 1 mW in the last digit.

Tested with Python 3.13, numpy 2.5, scipy 1.18, pandas 3.0 and matplotlib 3.11.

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
