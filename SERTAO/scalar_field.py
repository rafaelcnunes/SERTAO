"""
Quintessence: canonical scalar field with matter, photons and neutrinos.

With N = ln a, E = H/H0, the field phi in reduced Planck masses and
q = (dphi/dt) / H0, the Klein-Gordon and Friedmann equations are

    dphi/dN = q / E
    dq/dN   = -3 q - 3 alpha V'(phi) / E
    E^2     = Omega_m a^-3 + Omega_gamma+nu(a) + q^2/6 + alpha V(phi)

and the field has, in units of today's critical density,

    rho = q^2/6 + alpha V,    P = q^2/6 - alpha V,    d rho/dN = -q^2.

Thawing initial conditions: Hubble friction holds the field at phi_ini until
late times, so potentials are parametrised by their initial slope
lambda = |V'/V|. The amplitude alpha is not free: it is solved for so that the
universe is flat today, E(z=0) = 1.

Not every (lambda, potential) has a solution. For steep potentials the field
rolls down before it can dominate, and Omega_phi today has a maximum below the
required value. Much larger amplitudes can reach it again after the field has
crossed the minimum of V and oscillates; that is no longer a thawing dark
energy and is not considered a solution here.

New potential: subclass Potential, set `lam` and `phi_ini`, and return
(V, V') from __call__, with V(phi_ini) = 1.
"""

import math

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from SERTAO.neutrinos import light_species


# ── Potentials ────────────────────────────────────────────────────

class Potential:
    """V(phi), with V(phi_ini) = 1 and |V'(phi_ini)| = lam."""

    def __init__(self, lam, phi_ini):
        if not lam > 0.0:
            raise ValueError(f"The initial slope must be > 0, got {lam}")
        self.lam     = float(lam)
        self.phi_ini = float(phi_ini)

    def __call__(self, phi):
        """Return (V, dV/dphi)."""
        raise NotImplementedError


class ExponentialPotential(Potential):
    """V ∝ exp(-lam phi). The slope is constant."""

    def __init__(self, lam):
        super().__init__(lam, 0.0)

    def __call__(self, phi):
        V = math.exp(-self.lam * phi)
        return V, -self.lam * V


class PowerLawPotential(Potential):
    """V ∝ |phi|^n, n > 1. The field starts at phi = n/lam and rolls to 0."""

    def __init__(self, n, lam):
        if not n > 1.0:
            raise ValueError(f"PowerLawPotential requires n > 1, got {n}")
        self.n = float(n)
        super().__init__(lam, n / lam if lam else 0.0)

    def __call__(self, phi):
        x = abs(phi) / self.phi_ini
        d = self.lam * x**(self.n - 1.0)
        return x**self.n, math.copysign(d, phi)


class PNGBPotential(Potential):
    """V ∝ 1 + cos(phi/f)  (pseudo-Nambu-Goldstone boson)."""

    def __init__(self, f, lam):
        if not f > 0.0:
            raise ValueError(f"PNGBPotential requires f > 0, got {f}")
        self.f = float(f)
        super().__init__(lam, 2.0 * f * math.atan(lam * f))
        self._norm = 1.0 / (1.0 + math.cos(self.phi_ini / f))

    def __call__(self, phi):
        t = phi / self.f
        return (self._norm * (1.0 + math.cos(t)),
                -self._norm * math.sin(t) / self.f)


# ── Background solution ───────────────────────────────────────────

class Quintessence:
    """
    Flat universe with a quintessence field.

    Parameters
    ----------
    potential : Potential
    p : dict with H0, Omega_cdm, Omega_b and optionally sum_m, Neff
    nu_config : neutrino mass configuration (see SERTAO.neutrinos)

    H(z) is accurate to 1e-5 over the priors of theory_models/scalar_field_run,
    and to 2e-4 for exponentials with lam ~ 1.9, where alpha can be > 100.

    Raises ValueError if no amplitude of the potential gives a flat universe,
    e.g. when the potential is so steep that the field never dominates.
    """

    _Z_INI = 100.0    # rho_phi/rho_m ~ 1e-6: the field is still frozen
    _STEPS = 100
    _TOL   = 1e-11    # on Omega_phi today

    def __init__(self, potential, p, nu_config="single"):
        self.potential = potential
        self.p         = dict(p)
        self.nu_config = nu_config
        self.H0        = p["H0"]
        self.Omega_m   = p["Omega_cdm"] + p["Omega_b"]

        self._target = float(1.0 - self.Omega_m
                             - light_species(0.0, p, nu_config)[1])
        if not self._target > 0.0:
            raise ValueError("No dark energy left in a flat universe: "
                             f"Omega_phi = {self._target:.4f}")

        # Matter + radiation at the nodes and midpoints of the RK4 steps
        self._N  = np.linspace(-math.log1p(self._Z_INI), 0.0, 2 * self._STEPS + 1)
        self._bg = self._matter_radiation(np.expm1(-self._N)).tolist()

        self.alpha = self._find_amplitude()
        phi, q = map(np.array, self._integrate(self.alpha))
        V, dV  = np.array([potential(x) for x in phi]).T
        if np.any(dV * dV[0] <= 0.0):
            raise ValueError("Flatness is only reached after the field has "
                             "crossed the minimum of the potential")
        self._interpolate(phi, q, V, dV)

    # ── Solution ──────────────────────────────────────────────────

    def _matter_radiation(self, z):
        return (self.Omega_m * (1.0 + z)**3
                + light_species(z, self.p, self.nu_config)[0])

    def _integrate(self, alpha):
        """RK4 from z = _Z_INI to today. Returns the lists phi, q."""
        pot, bg, sqrt = self.potential, self._bg, math.sqrt
        h = self._N[2] - self._N[0]

        def rhs(phi, q, rho):
            V, dV = pot(phi)
            E = sqrt(rho + q * q / 6.0 + alpha * V)
            return q / E, -3.0 * (q + alpha * dV / E)

        # Slow-roll solution in matter domination, q ∝ a^(3/2)
        phi = pot.phi_ini
        q   = -2.0 / 3.0 * alpha * pot(phi)[1] / sqrt(bg[0])
        phis, qs = [phi], [q]
        for i in range(0, 2 * self._STEPS, 2):
            f1, g1 = rhs(phi, q, bg[i])
            f2, g2 = rhs(phi + 0.5 * h * f1, q + 0.5 * h * g1, bg[i + 1])
            f3, g3 = rhs(phi + 0.5 * h * f2, q + 0.5 * h * g2, bg[i + 1])
            f4, g4 = rhs(phi + h * f3, q + h * g3, bg[i + 2])
            phi += h * (f1 + 2.0 * (f2 + f3) + f4) / 6.0
            q   += h * (g1 + 2.0 * (g2 + g3) + g4) / 6.0
            phis.append(phi)
            qs.append(q)
        return phis, qs

    def _excess(self, alpha):
        """Omega_phi today minus the value required by flatness."""
        phi, q = self._integrate(alpha)
        return q[-1]**2 / 6.0 + alpha * self.potential(phi[-1])[0] - self._target

    def _find_amplitude(self):
        """
        Smallest alpha with Omega_phi(z=0) equal to the target.

        The energy density only decreases, so alpha >= target. The excess is
        concave in alpha up to its root or maximum (checked numerically for
        the potentials above), hence secant steps from below approach the root
        without crossing it. If there is no root they stop at a slope <= 0 or
        jump to the oscillating branch, which __init__ rejects.
        """
        a0, a1 = 0.99 * self._target, self._target
        g0, g1 = self._excess(a0), self._excess(a1)
        try:
            for _ in range(60):
                if abs(g1) < self._TOL:
                    return a1
                slope = (g1 - g0) / (a1 - a0)
                if not slope > 0.0:
                    break
                a0, g0 = a1, g1
                a1 -= g1 / slope
                g1  = self._excess(a1)
        except OverflowError:       # nearly flat slope: a1 out of range
            pass
        raise ValueError("The field cannot reach the dark energy density "
                         "required by flatness")

    def _interpolate(self, phi, q, V, dV):
        """Hermite splines in N, using the exact derivatives."""
        N, bg = self._N[::2], np.array(self._bg[::2])
        rho = q**2 / 6.0 + self.alpha * V
        E   = np.sqrt(bg + rho)
        self._phi = CubicHermiteSpline(N, phi, q / E)
        self._q   = CubicHermiteSpline(N, q, -3.0 * (q + self.alpha * dV / E))
        self._rho = CubicHermiteSpline(N, rho, -q**2)

    # ── Background quantities (scalar or array z >= 0) ────────────

    def _eval(self, spline, z):
        """Beyond _Z_INI the field is frozen."""
        return spline(-np.log1p(np.minimum(z, self._Z_INI)))[()]

    def phi(self, z):
        """Field value in reduced Planck masses."""
        return self._eval(self._phi, z)

    def rho_phi(self, z):
        """rho_phi(z) in units of TODAY's critical density."""
        return self._eval(self._rho, z)

    def w_phi(self, z):
        """Equation of state P_phi / rho_phi."""
        return self._eval(self._q, z)**2 / (3.0 * self.rho_phi(z)) - 1.0

    def _E2(self, z):
        return self._matter_radiation(z) + self.rho_phi(z)

    def Omega_phi(self, z):
        """Density parameter rho_phi(z) / rho_crit(z)."""
        return self.rho_phi(z) / self._E2(z)

    def H(self, z):
        """Hubble rate in km/s/Mpc."""
        return self.H0 * np.sqrt(self._E2(z))
