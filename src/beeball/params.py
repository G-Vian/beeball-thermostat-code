"""Physical parameters of the defensive bee ball, with their sources.

All quantities in SI units unless the name says otherwise.

Key correction (v2): the volumetric heat capacity of the ball is
rho*c = 360 kg/m^3 * 3340 J/(kg K) ~ 1.20e6 J/(m^3 K).
Basak et al. (1996, Table 3) report C_s = 1280, 1850, 1110, 1450 kJ m^-3 K^-1
for four swarms; their mean (1422.5) was propagated by a 2021 student report
as "1422.5 J/(kg K)", i.e. a volumetric quantity read as a specific one.
Dividing each C_s by the swarm's bulk density gives 3.34 kJ/(kg K), the tissue
value quoted by Heinrich (1993).
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class BallParams:
    # geometry
    b: float = 0.03            # m, ball radius (Sugahara et al. 2012: ~6 cm diameter, A. cerana x V. mandarinia)
    # bulk properties of the ball
    rho_bulk: float = 360.0    # kg/m^3, bee mass per ball volume (Basak 1996 range 332-552)
    c_tissue: float = 3340.0   # J/(kg K), insect tissue (Heinrich 1993; Basak 1996 Table 3: C_s/rho = 3.34 kJ/kg/K)
    k: float = 0.20            # W/(m K), static conductivity of a packed (dead) swarm (Basak 1996, range 0.15-0.25)
    h: float = 11.0            # W/(m^2 K), convection + radiation (Basak 1996 ~10-11; Churchill correlation + radiation 11-12)
    # individual bee
    m_bee: float = 1.0e-4      # kg (Esch 1960: "Gewicht einer Biene etwa 0,1 g")

    @property
    def rhoc(self) -> float:
        """Volumetric heat capacity of the ball, J/(m^3 K)."""
        return self.rho_bulk * self.c_tissue

    @property
    def alpha(self) -> float:
        """Thermal diffusivity, m^2/s."""
        return self.k / self.rhoc

    @property
    def Bi(self) -> float:
        """Biot number hb/k."""
        return self.h * self.b / self.k

    @property
    def kappa(self) -> float:
        """Lumped loss rate 3h/(b rho c), 1/s."""
        return 3.0 * self.h / (self.b * self.rhoc)

    @property
    def n_bees_per_m3(self) -> float:
        return self.rho_bulk / self.m_bee

    def n_bees(self) -> float:
        """Number of bees in a ball of radius b."""
        from math import pi
        return self.n_bees_per_m3 * 4.0 / 3.0 * pi * self.b ** 3

    def power_per_bee(self, rate_K_per_s: float) -> float:
        """Per-bee power (W) for a volumetric heating rate g/(rho c) in K/s.

        P_bee = g / n_b = (g / rho c) * c_tissue * m_bee: independent of the
        bulk density and of the radius.
        """
        return rate_K_per_s * self.c_tissue * self.m_bee


# Values used by the original notebook (kept for the change log)
NOTEBOOK_V1 = dict(b=0.05, k=0.33, alpha_factor=1.95343e-6 * 10, k_air=2.6e-2, h=10.0,
                   g=15950.0, note="alpha = k*1.95343e-6*10, i.e. rho*c = 1/(1.95343e-6*10) = 51,192 J/m^3/K; "
                                   "1/1.95343e-6 = 511,920 = 360*1422; h/k_air used in the BC")

# Reference physiological powers per bee (W)
PHYSIOLOGY = {
    "Esch 1960, pre-flight warm-up (0.5 cal/min)": 0.5 * 4.184 / 60,
    "Esch 1960, heat in flight (0.69 cal/min)": 0.69 * 4.184 / 60,
    "Stabentheiner et al. 2012, forager (~150 uL O2/min)": 150e-3 * 21.117 / 60,
}
