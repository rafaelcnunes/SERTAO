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
total density today is the critical one, E(z=0) = 1.

Not every (lambda, potential) has a solution. For steep potentials the field
rolls down before it can dominate, and Omega_phi today has a maximum below the
required value. Much larger amplitudes can reach it again after the field has
crossed the minimum of V and oscillates; that is no longer a thawing dark
energy and is not considered a solution here.

New potential: subclass Potential, set `lam` and `phi_ini`, and return
(V, V') from __call__, with V(phi_ini) = 1. That is enough. To make it as fast
as the potentials below (~10 times), write it instead as a function of
(phi, args) decorated with @compiled, and set `kernel` and `args`.
"""

import math

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from SERTAO.neutrinos import light_species

try:
    from numba import njit
    compiled = njit(error_model="numpy")
except ImportError:                       # same results, ~10 times slower
    def compiled(function):
        return function


# ── Potentials ────────────────────────────────────────────────────

class Potential:
    """V(phi), with V(phi_ini) = 1 and |V'(phi_ini)| = lam."""

    kernel = None       # compiled function (phi, args) -> (V, dV/dphi)
    args   = ()         # tuple of floats

    def __init__(self, lam, phi_ini):
        if not lam > 0.0:
            raise ValueError(f"The initial slope must be > 0, got {lam}")
        self.lam     = float(lam)
        self.phi_ini = float(phi_ini)

    def __call__(self, phi):
        """Return (V, dV/dphi)."""
        if self.kernel is None:
            raise NotImplementedError
        return self.kernel(float(phi), self.args)


@compiled
def _exponential(phi, args):
    lam, = args
    V = math.exp(-lam * phi)
    return V, -lam * V


@compiled
def _power_law(phi, args):
    n, lam, phi_ini = args
    x = abs(phi) / phi_ini
    return x**n, math.copysign(lam * x**(n - 1.0), phi)


@compiled
def _pngb(phi, args):
    f, norm = args
    t = phi / f
    return norm * (1.0 + math.cos(t)), -norm * math.sin(t) / f


class ExponentialPotential(Potential):
    """V ∝ exp(-lam phi). The slope is constant."""

    kernel = staticmethod(_exponential)

    def __init__(self, lam):
        super().__init__(lam, 0.0)
        self.args = (self.lam,)


class PowerLawPotential(Potential):
    """V ∝ |phi|^n, n > 1. The field starts at phi = n/lam and rolls to 0."""

    kernel = staticmethod(_power_law)

    def __init__(self, n, lam):
        if not n > 1.0:
            raise ValueError(f"PowerLawPotential requires n > 1, got {n}")
        self.n = float(n)
        super().__init__(lam, n / lam if lam else 0.0)
        self.args = (self.n, self.lam, self.phi_ini)


class PNGBPotential(Potential):
    """V ∝ 1 + cos(phi/f)  (pseudo-Nambu-Goldstone boson)."""

    kernel = staticmethod(_pngb)

    def __init__(self, f, lam):
        if not f > 0.0:
            raise ValueError(f"PNGBPotential requires f > 0, got {f}")
        self.f = float(f)
        super().__init__(lam, 2.0 * f * math.atan(lam * f))
        self.args = (self.f, 1.0 / (1.0 + math.cos(self.phi_ini / f)))


# ── Background solution ───────────────────────────────────────────

def _rk4(potential, args, phi, alpha, h, bg):
    """
    Integrate the field over the grid of `bg` (matter + radiation at the nodes
    and midpoints of the steps). Returns phi, q, V and V' at the nodes.
    """
    n   = (len(bg) - 1) // 2
    out = np.empty((4, n + 1))

    # Slow-roll solution in matter domination, q ∝ a^(3/2)
    V, dV = potential(phi, args)
    q = -2.0 / 3.0 * alpha * dV / math.sqrt(bg[0])
    out[0, 0], out[1, 0], out[2, 0], out[3, 0] = phi, q, V, dV

    for i in range(n):
        f1 = f2 = f3 = g1 = g2 = g3 = 0.0
        for k in range(4):
            # Stage k: position, and matter + radiation at the same time
            if k == 0:
                x, y, rho = phi, q, bg[2*i]
            elif k == 1:
                x, y, rho = phi + 0.5*h*f1, q + 0.5*h*g1, bg[2*i + 1]
            elif k == 2:
                x, y, rho = phi + 0.5*h*f2, q + 0.5*h*g2, bg[2*i + 1]
            else:
                x, y, rho = phi + h*f3, q + h*g3, bg[2*i + 2]
            V, dV = potential(x, args)
            E  = math.sqrt(rho + y*y/6.0 + alpha*V)
            fk = y / E
            gk = -3.0 * (y + alpha*dV/E)
            if k == 0:
                f1, g1 = fk, gk
            elif k == 1:
                f2, g2 = fk, gk
            elif k == 2:
                f3, g3 = fk, gk
        phi += h * (f1 + 2.0*(f2 + f3) + fk) / 6.0
        q   += h * (g1 + 2.0*(g2 + g3) + gk) / 6.0
        V, dV = potential(phi, args)
        out[0, i+1], out[1, i+1], out[2, i+1], out[3, i+1] = phi, q, V, dV
    return out


_rk4_compiled = compiled(_rk4)


class Quintessence:
    """
    Universe with a quintessence field, matter, radiation and curvature.

    Parameters
    ----------
    potential : Potential
    p : dict with H0, Omega_cdm, Omega_b and optionally Omega_k, sum_m, Neff
        and nu_masses (see SERTAO.neutrinos)

    H(z) is accurate to 1e-5 over the priors of theory_models/scalar_field_run,
    and to 2e-4 for exponentials with lam ~ 1.9, where alpha can be > 100.

    Raises ValueError if no amplitude of the potential gives H(z=0) = H0,
    e.g. when the potential is so steep that the field never dominates.
    """

    _Z_INI = 100.0    # rho_phi/rho_m ~ 1e-6: the field is still frozen
    _STEPS = 100
    _TOL   = 1e-11    # on Omega_phi today

    def __init__(self, potential, p):
        self.potential = potential
        self.p         = dict(p)
        self.H0        = p["H0"]
        self.Omega_m   = p["Omega_cdm"] + p["Omega_b"]
        self.Omega_k   = p.get("Omega_k", 0.0)

        self._target = float(1.0 - self.Omega_m - self.Omega_k
                             - light_species(0.0, p)[1])
        if not self._target > 0.0:
            raise ValueError("No dark energy left: "
                             f"Omega_phi = {self._target:.4f}")

        # Matter + radiation + curvature at the nodes and midpoints of the RK4 steps
        self._N  = np.linspace(-math.log1p(self._Z_INI), 0.0, 2 * self._STEPS + 1)
        self._bg = self._other_terms(np.expm1(-self._N))

        self.alpha = self._find_amplitude()
        phi, q, V, dV = self._integrate(self.alpha)
        if np.any(dV * dV[0] <= 0.0):
            raise ValueError("H(z=0) = H0 is only reached after the field has "
                             "crossed the minimum of the potential")
        self._interpolate(phi, q, V, dV)

    # ── Solution ──────────────────────────────────────────────────

    def _other_terms(self, z):
        """Matter + radiation + curvature in E^2(z)."""
        return (self.Omega_m * (1.0 + z)**3 + self.Omega_k * (1.0 + z)**2
                + light_species(z, self.p)[0])

    def _integrate(self, alpha):
        """RK4 from z = _Z_INI to today: arrays phi, q, V and V'."""
        pot, h = self.potential, self._N[2] - self._N[0]
        if pot.kernel is None:
            return _rk4(lambda phi, _: pot(phi), (), pot.phi_ini, alpha, h, self._bg)
        return _rk4_compiled(pot.kernel, pot.args, pot.phi_ini, alpha, h, self._bg)

    def _excess(self, alpha):
        """Omega_phi today minus the value required by H(z=0) = H0."""
        _, q, V, _ = self._integrate(alpha)
        return q[-1]**2 / 6.0 + alpha * V[-1] - self._target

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
                         "required by H(z=0) = H0")

    def _interpolate(self, phi, q, V, dV):
        """Nodal values and exact derivatives in N, for Hermite splines."""
        rho = q**2 / 6.0 + self.alpha * V
        E   = np.sqrt(self._bg[::2] + rho)
        self._nodes = {
            "phi": (phi, q / E),
            "q":   (q, -3.0 * (q + self.alpha * dV / E)),
            "rho": (rho, -q**2),
        }
        self._splines = {}

    # ── Background quantities (scalar or array z >= 0) ────────────

    def _eval(self, name, z):
        """Beyond _Z_INI the field is frozen."""
        if name not in self._splines:
            self._splines[name] = CubicHermiteSpline(self._N[::2], *self._nodes[name])
        return self._splines[name](-np.log1p(np.minimum(z, self._Z_INI)))[()]

    def phi(self, z):
        """Field value in reduced Planck masses."""
        return self._eval("phi", z)

    def rho_phi(self, z):
        """rho_phi(z) in units of TODAY's critical density."""
        return self._eval("rho", z)

    def w_phi(self, z):
        """Equation of state P_phi / rho_phi."""
        return self._eval("q", z)**2 / (3.0 * self.rho_phi(z)) - 1.0

    def _E2(self, z):
        return self._other_terms(z) + self.rho_phi(z)

    def Omega_phi(self, z):
        """Density parameter rho_phi(z) / rho_crit(z)."""
        return self.rho_phi(z) / self._E2(z)

    def H(self, z):
        """Hubble rate in km/s/Mpc."""
        return self.H0 * np.sqrt(self._E2(z))
