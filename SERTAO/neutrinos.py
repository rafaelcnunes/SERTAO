"""
Cosmological neutrinos: background density from the Fermi-Dirac phase space.

After decoupling, each species keeps a Fermi-Dirac distribution in the
comoving momentum q. With x = q / (k_B T_nu0) and y = m a / (k_B T_nu0),

    rho(a) ∝ a^-4 I_rho(y),    I_rho(y) = ∫ x^2 sqrt(x^2 + y^2) / (e^x + 1) dx
    P(a)   ∝ a^-4 I_P(y),      I_P(y)   = 1/3 ∫ x^4 / sqrt(x^2 + y^2) / (e^x + 1) dx

Evaluation (relative error < 1e-7 in rho, < 1e-6 in P, for any y):

    y < 1e-2          early times, relativistic series      rho ∝ a^-4
    1e-2 <= y <= 1e2  spline of the Gauss-Legendre integral (tabulated once)
    y > 1e2           late times, non-relativistic series   rho ∝ a^-3

Temperature: T_nu0 = (4/11)^(1/3) (N_eff/3)^(1/4) T_CMB, N_eff being shared
equally among the species. Early times then give exactly N_eff massless
species, and late times omega_nu = sum(m) / 93.04 eV for N_eff = 3.044.

Densities are returned in physical units, omega = Omega h^2, which do not
depend on H0.
"""

from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import zeta

# ── Constants ─────────────────────────────────────────────────────
T_CMB          = 2.7255                    # K
K_B            = 8.617333262e-5            # eV/K
OMEGA_GAMMA_H2 = 2.4728e-5                 # photons today, for T_CMB above
T_NU_RATIO     = (4.0 / 11.0)**(1.0 / 3.0)  # T_nu/T_gamma, instant decoupling

# Baseline (Planck 2018): one massive species with 0.06 eV, two massless
SUM_M_FID = 0.06                           # eV
NEFF_FID  = 3.044

# Mass splittings [eV^2], NuFIT 6.0
DM2_21    = 7.49e-5
DM2_31_NO = 2.513e-3
DM2_32_IO = -2.484e-3

# ── Phase-space integrals ─────────────────────────────────────────
_Y_REL, _Y_NR = 1e-2, 1e2


def _fd_moment(n):
    """∫ x^n / (e^x + 1) dx for integer n >= 1."""
    return (1.0 - 2.0**(-n)) * float(np.prod(np.arange(1, n + 1.0))) * zeta(n + 1)


_M1, _M2, _M3, _M4, _M6, _M8 = (_fd_moment(n) for n in (1, 2, 3, 4, 6, 8))


def _tabulate():
    """ln I_rho and ln I_P as splines of ln y, by Gauss-Legendre panels."""
    t, w = np.polynomial.legendre.leggauss(40)
    edges = np.array([0.0, 0.1, 1.0, 10.0, 40.0, 80.0])
    half  = 0.5 * np.diff(edges)[:, None]
    x  = (edges[:-1, None] + half * (1.0 + t)).ravel()
    wf = (half * w).ravel() / (np.exp(x) + 1.0)

    # Slightly wider than [Y_REL, Y_NR] to keep spline edges out of use
    lny = np.linspace(np.log(0.5 * _Y_REL), np.log(2.0 * _Y_NR), 500)
    e   = np.sqrt(x**2 + np.exp(2.0 * lny)[:, None])
    return (CubicSpline(lny, np.log((x**2 * e) @ wf)),
            CubicSpline(lny, np.log((x**4 / e) @ wf / 3.0)))


_LN_RHO, _LN_P = _tabulate()


def _piecewise(y, rel, spline, nonrel):
    y = np.asarray(y, dtype=float)
    out = np.empty_like(y)
    lo, hi = y < _Y_REL, y > _Y_NR
    mid = ~(lo | hi)
    out[lo]  = rel(y[lo])
    out[mid] = np.exp(spline(np.log(y[mid])))
    out[hi]  = nonrel(y[hi])
    return out


def fermi_dirac_rho(y):
    """I_rho(y) = ∫ x^2 sqrt(x^2 + y^2) / (e^x + 1) dx."""
    return _piecewise(
        y,
        lambda y: _M3 + 0.5 * _M1 * y**2,
        _LN_RHO,
        lambda y: _M2 * y + _M4 / (2.0 * y) - _M6 / (8.0 * y**3),
    )


def fermi_dirac_p(y):
    """I_P(y) = 1/3 ∫ x^4 / sqrt(x^2 + y^2) / (e^x + 1) dx."""
    return _piecewise(
        y,
        lambda y: (_M3 - 0.5 * _M1 * y**2) / 3.0,
        _LN_P,
        lambda y: (_M4 / y - _M6 / (2.0 * y**3) + 3.0 * _M8 / (8.0 * y**5)) / 3.0,
    )


# ── Mass configurations ───────────────────────────────────────────

def _normal(m):
    return m, np.sqrt(m**2 + DM2_21), np.sqrt(m**2 + DM2_31_NO)


def _inverted(m):
    m2 = np.sqrt(m**2 - DM2_32_IO)
    return np.sqrt(m2**2 - DM2_21), m2, m


_HIERARCHY = {"normal": _normal, "inverted": _inverted}


MASS_CONFIGS = ("single", "degenerate", "normal", "inverted")


def minimum_sum(config):
    """Smallest sum of masses [eV] allowed by a mass configuration."""
    return float(sum(_HIERARCHY[config](0.0))) if config in _HIERARCHY else 0.0


def neutrino_masses(sum_m, config="degenerate"):
    """
    Three masses (m1, m2, m3) [eV] adding up to `sum_m`.

    'degenerate'  three equal masses
    'single'      one massive + two massless (Planck baseline)
    'normal'      normal ordering, with the measured splittings
    'inverted'    inverted ordering, with the measured splittings

    Raises ValueError if `sum_m` is below the minimum of the ordering.
    """
    if not sum_m >= 0.0:
        raise ValueError(f"sum_m must be >= 0, got {sum_m}")
    if config == "degenerate":
        return (sum_m / 3.0,) * 3
    if config == "single":
        return (sum_m, 0.0, 0.0)
    if config not in _HIERARCHY:
        raise ValueError(f"Unknown neutrino configuration {config!r}. "
                         "Use 'degenerate', 'single', 'normal' or 'inverted'.")
    masses = _HIERARCHY[config]
    if sum_m < minimum_sum(config):
        raise ValueError(f"sum_m = {sum_m} eV is below the minimum of the "
                         f"{config} ordering ({minimum_sum(config):.4f} eV)")
    lightest = brentq(lambda m: sum(masses(m)) - sum_m, 0.0, sum_m, xtol=1e-15)
    return tuple(float(m) for m in masses(lightest))


# ── Neutrino background ───────────────────────────────────────────

class Neutrinos:
    """
    Background density and equation of state for given masses [eV].

    N_eff is shared equally among the species. All methods accept scalar or
    array z.
    """

    def __init__(self, masses, N_eff=NEFF_FID):
        masses = np.atleast_1d(np.asarray(masses, dtype=float))
        if not (np.all(np.isfinite(masses)) and np.all(masses >= 0.0)):
            raise ValueError(f"Invalid neutrino masses: {masses}")
        if not N_eff > 0.0:
            raise ValueError(f"N_eff must be > 0, got {N_eff}")

        self.masses = masses
        self.N_eff  = float(N_eff)
        self.T_nu0  = T_NU_RATIO * (N_eff / 3.0)**0.25 * T_CMB * K_B    # eV

        # Equal masses are evaluated only once
        m, self._count = np.unique(masses, return_counts=True)
        self._y0   = m / self.T_nu0
        self._norm = (7.0 / 8.0 * T_NU_RATIO**4 * OMEGA_GAMMA_H2
                      * self.N_eff / len(masses) / _M3)
        self.omega_nu0 = float(self.omega_nu(0.0))

    def _sum(self, integral, z):
        zp1 = 1.0 + np.asarray(z, dtype=float)
        out = self._norm * zp1**4 * (integral(self._y0 / zp1[..., None]) @ self._count)
        return out if out.ndim else float(out)

    def omega_nu(self, z):
        """rho_nu(z) / rho_crit,0 * h^2, summed over species."""
        return self._sum(fermi_dirac_rho, z)

    def w(self, z):
        """Equation of state P_nu / rho_nu."""
        return self._sum(fermi_dirac_p, z) / self.omega_nu(z)


@lru_cache(maxsize=512)
def get_neutrinos(sum_m=SUM_M_FID, N_eff=NEFF_FID, config="single"):
    """Cached Neutrinos built from the sum of the masses."""
    return Neutrinos(neutrino_masses(sum_m, config), N_eff)


def light_species(z, p):
    """
    Photons + neutrinos in units of today's critical density.

    Reads H0 and, optionally, 'sum_m' [eV], 'Neff' and 'nu_masses' (see
    neutrino_masses) from `p`; the defaults are the Planck baseline. Returns
    (value at z, value today); the second closes the energy budget.
    """
    h2 = (p["H0"] / 100.0)**2
    nu = get_neutrinos(float(p.get("sum_m", SUM_M_FID)),
                       float(p.get("Neff", NEFF_FID)),
                       p.get("nu_masses", "single"))
    return ((OMEGA_GAMMA_H2 * (1.0 + z)**4 + nu.omega_nu(z)) / h2,
            (OMEGA_GAMMA_H2 + nu.omega_nu0) / h2)
