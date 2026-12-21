# Data

## digitized/hosono2017_fig2.csv
Hosono, Nakamura & Ono (2017) *Entomological Science* 20:163-167, Fig. 2. *Apis mellifera* x *Vespa simillima xanthoptera*.

| column | meaning |
|---|---|
| source | `Hosono2017_Fig2A` natural ball; `..2B` ball broken by force at the hornet's peak; `..2C` hornet alone in a glass bottle at ~45 degC |
| series | `thorax` sensor inside the hornet thorax (blue in the paper); `ball` sensor mounted on the side of the thorax, next to the bees (orange; bottle air in panel C); `air` ambient (grey) |
| t_min, T_C | time (min) and temperature (degC) |

Panel C: the hornet enters the bottle at ~1.2 min and the bottle is opened again after ~9.4 min.
Phase bar of panel A: heating 2.2-6.4 min, heat-retaining 6.4-33.0 min, break-up 33.0-44.4 min.

## digitized/hosono2017_fig2A_ball_redigitized.csv
The ball series of Hosono Fig. 2A digitised again for the appendix on on-off bees (`scripts/27_on_off_bees.py`).
Column `source`: 0 point visible in the figure, 1 point overlapped by another curve, 2 interpolated.

## digitized/ono1987_fig2.csv
Ono, Okada & Sasaki (1987) *Experientia* 43:1031-1034, Fig. 2. *Apis cerana japonica* x *V. simillima xanthoptera*,
ball of ~250 workers. Series `ball` (inside the ball), `colony_centre`, `air`.

## manual/
The two series of Hosono Fig. 2A digitised by hand (WebPlotDigitizer) in version 1 of the project; kept to check the
automatic digitisation (median difference 0.31 K ball, 0.47 K thorax; the manual thorax series is shifted by +0.3 min).

## literature/plateau_temperatures.csv
Maximum ball temperatures from Ono et al. 1987, Sugahara et al. 2012, Abrol 2006, Hosono et al. 2017 and Arca et al. 2014,
as printed in those papers (column `source_location` says where).
