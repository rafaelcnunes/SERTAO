from functools import lru_cache

import numpy as np

from SERTAO.neutrinos import NEFF_FID, OMEGA_GAMMA_H2, SUM_M_FID

# Planck 2018 baryon density 
_OMEGA_B_PLANCK = 0.04930

_GAUSS_LEGENDRE = np.polynomial.legendre.leggauss(64)


@lru_cache(maxsize=8)
def _chebyshev(n, length):
    """
    Chebyshev collocation on [-length, 0]: nodes, derivative matrix and the
    matrix that turns nodal values into Chebyshev coefficients.
    """
    k = np.arange(n)
    x = -np.cos(np.pi * k / (n - 1))
    c = (-1.0)**k
    c[[0, -1]] *= 2.0
    D  = np.outer(c, 1.0 / c) / (x[:, None] - x + np.eye(n))
    D -= np.diag(D.sum(axis=1))
    T  = np.cos(np.outer(np.pi - np.pi * k / (n - 1), k))
    return 0.5 * length * (x - 1.0), 2.0 / length * D, np.linalg.inv(T)


class GenericCosmology:
    """
    Generic cosmological class.

    Omega_m is cold dark matter + baryons. Massive neutrinos enter through
    H(z); omega_nu = sum(m_nu)/93.14 eV is their non-relativistic density
    today, needed only by the compressed CMB likelihood.
    """

    c       = 299792.458   # km/s
    Z_GRID  = 4.0          # distances are tabulated up to this redshift
    N_GRID  = 200          # Simpson panels, uniform in ln(1+z)

    # ======================================================
    # Initialisation
    # ======================================================

    def __init__(
        self,
        H_of_z,
        H0,
        Omega_m,
        Omega_b=None,
        sigma8_0=0.8,
        Neff=3.044,
        omega_nu=0.0,
        Omega_k=0.0,
    ):
        if not callable(H_of_z):
            raise TypeError("H_of_z must be a callable H(z) in km/s/Mpc.")

        self.H       = H_of_z
        self.H0      = H0
        self.h       = H0 / 100.0

        self.Omega_m = Omega_m
        self.Omega_k = Omega_k      # geometry only: H_of_z must include it

        self.Omega_b = Omega_b if Omega_b is not None else _OMEGA_B_PLANCK

        self.sigma8_0 = sigma8_0
        self.Neff     = Neff

        self.omega_m = self.Omega_m * self.h**2
        self.omega_b = self.Omega_b * self.h**2
        self.omega_nu = omega_nu

        # Filled on first use
        self._distance_grid = None
        self._growth        = None

    # ======================================================
    # Distance grid
    # ======================================================

    def _H_grid(self, z):
        """H on an array of z; falls back to a loop if H only takes scalars."""
        try:
            H = np.asarray(self.H(z), dtype=float)
            if H.shape == z.shape:
                return H
        except (TypeError, ValueError):
            pass
        return np.array([self.H(zi) for zi in z], dtype=float)

    def distance_grid(self):
        """
        Comoving distance D and its derivative d = c (1+z) / H at the edges
        x = ln(1+z) of the panels, by Simpson's rule. Returns (step, D, d).

        Relative error < 2e-6 for the models in theory_models/. H is not
        finite where the model is unphysical, and neither is the grid.
        """
        if self._distance_grid is None:
            x = np.linspace(0.0, np.log1p(self.Z_GRID), 2 * self.N_GRID + 1)
            H = self._H_grid(np.expm1(x))
            d = np.where(np.isfinite(H), self.c * np.exp(x) / H, np.nan)
            panel = (d[:-2:2] + 4.0 * d[1::2] + d[2::2]) * x[2] / 6.0
            D = np.concatenate([[0.0], np.cumsum(panel)])
            self._distance_grid = x[2], D, d[::2]
        return self._distance_grid

    def _distance_above_grid(self, x):
        """Gauss-Legendre in ln(1+z), from the end of the grid to x."""
        t, w = _GAUSS_LEGENDRE
        x0   = np.log1p(self.Z_GRID)
        half = 0.5 * (x - x0)
        u    = x0 + half[:, None] * (1.0 + t)
        H    = self._H_grid(np.expm1(u.ravel())).reshape(u.shape)
        return self.distance_grid()[1][-1] + half * ((self.c * np.exp(u) / H) @ w)

    # ======================================================
    # Cosmological distances
    # ======================================================

    def _interpolate(self, x):
        """
        D and dD/dx at x = ln(1+z) inside the grid, by cubic Hermite
        interpolation: the derivative at the nodes is known exactly.
        """
        step, D, d = self.distance_grid()
        i = np.minimum((x / step).astype(int), self.N_GRID - 1)
        t = x / step - i
        dD, a, b = D[i + 1] - D[i], step * d[i], step * d[i + 1]
        p, q = 3.0*dD - 2.0*a - b, a + b - 2.0*dD
        return (D[i] + t * (a + t * (p + t * q)),
                (a + t * (2.0*p + 3.0*t * q)) / step)

    def comoving_distance(self, z):
        """Line-of-sight comoving distance in Mpc, for any curvature."""
        x   = np.log1p(np.atleast_1d(np.asarray(z, dtype=float)))
        Dc  = self._interpolate(x)[0]
        far = x > np.log1p(self.Z_GRID)
        if np.any(far):
            Dc[far] = self._distance_above_grid(x[far])
        return float(Dc[0]) if Dc.size == 1 else Dc

    def DM(self, z):
        """
        Transverse comoving distance in Mpc, with x = sqrt(|Omega_k|) H0 D_C / c:

            D_M = D_C sinh(x)/x  (Omega_k > 0),   D_C sin(x)/x  (Omega_k < 0)

        nan beyond the antipode of a closed universe (x >= pi).
        """
        Dc = self.comoving_distance(z)
        if self.Omega_k == 0.0:
            return Dc
        x = np.sqrt(abs(self.Omega_k)) * self.H0 / self.c * np.asarray(Dc)
        if self.Omega_k > 0.0:
            ratio = np.sinh(x) / np.where(x > 0.0, x, 1.0)
        else:
            ratio = np.where(x < np.pi, np.sin(x), np.nan) / np.where(x > 0.0, x, 1.0)
        DM = Dc * np.where(x > 0.0, ratio, 1.0)
        return float(DM) if np.ndim(Dc) == 0 else DM

    def DL(self, z):
        """Luminosity distance in Mpc."""
        DL = (1.0 + np.asarray(z, dtype=float)) * self.DM(z)
        return float(DL.item()) if np.size(DL) == 1 else DL

    def DA(self, z):
        """Angular diameter distance in Mpc."""
        DA = self.DM(z) / (1.0 + np.asarray(z, dtype=float))
        return float(DA.item()) if np.size(DA) == 1 else DA

    def distance_modulus(self, z):
        return 5.0 * np.log10(self.DL(z)) + 25.0

    # ======================================================
    # BAO distances
    # ======================================================

    def DH(self, z):
        """Hubble distance  c / H(z)."""
        z   = np.atleast_1d(np.asarray(z, dtype=float))
        DH  = self._interpolate(np.log1p(z))[1] / (1.0 + z)
        far = z > self.Z_GRID
        if np.any(far):
            DH[far] = self.c / self._H_grid(z[far])
        return float(DH[0]) if DH.size == 1 else DH

    def DV(self, z):
        """Volume-averaged BAO distance."""
        z  = np.atleast_1d(np.asarray(z, dtype=float))
        DM = self.DM(z)
        DH = self.DH(z)
        DV = (DM**2 * z * DH) ** (1.0 / 3.0)
        return float(DV[0]) if DV.size == 1 else DV

    # ======================================================
    # Sound horizon
    # ======================================================

    def drag_redshift(self):
        """
        Redshift of the baryon drag epoch.

        Fit to CLASS 3.4.1 in terms of omega_b, N_eff (through the helium
        abundance) and the expansion rate at that epoch. Using H(z) instead of
        omega_m makes it valid also for a modified early expansion.
        """
        x = np.log(self.omega_b / 0.0224)
        y = np.log(self._H_grid(np.array([1060.0]))[0] / 1.5135e6)
        n = self.Neff / 3.044 - 1.0
        return np.exp(6.966335
                      + x * (0.045897 + 0.004794*x - 0.016690*y - 0.000687*n)
                      + y * (0.027077 + 0.012749*y + 0.001829*n)
                      + 0.001051*n)

    def rd_sound_horizon(self):
        """
        Comoving sound horizon at the drag epoch (Mpc).

        Relative difference from CLASS: 2e-5 near the Planck cosmology,
        < 6e-4 for 0.007 < omega_b < 0.033, 0.03 < omega_m < 0.45 and
        2 < N_eff < 4.5.
        """
        return self.sound_horizon(self.drag_redshift())

    def decoupling_redshift(self):
        """
        Redshift z* where the optical depth of the photons, without
        reionization, is 1.

        Fit to CLASS 3.4.1 (HyRec) in the same variables as drag_redshift.
        """
        x = np.log(self.omega_b / 0.0224)
        y = np.log(self._H_grid(np.array([1090.0]))[0] / 1.56e6)
        n = self.Neff / 3.044 - 1.0
        return np.exp(6.993739
                      + x * (-0.028746 + 0.014128*x - 0.031423*y - 0.001210*n)
                      + y * (0.031438 + 0.015851*y - 0.000053*n)
                      + 0.001286*n)

    def theta_star(self):
        """
        Angle of the sound horizon at decoupling, r_s(z*) / D_M(z*).

        Relative difference from CLASS: < 2e-5 for 0.0202 < omega_b < 0.0245,
        0.12 < omega_m < 0.16 and N_eff = 3.044; < 3e-5 there for 2 < N_eff < 4.5
        and sum(m_nu) up to 0.6 eV; ~1e-3 at the edges of the priors.
        """
        z = self.decoupling_redshift()
        return self.sound_horizon(z) / self.DM(z)

    def sound_horizon(self, z):
        """
        Comoving sound horizon at z (Mpc):  int_z^inf c_s dz' / H(z').

        With a = 1/(1+z), the integrand c_s / (a^2 H) is smooth down to a = 0,
        provided that H(z) includes photons and neutrinos; ValueError if not.
        """
        x, w  = _GAUSS_LEGENDRE
        a_max = 1.0 / (1.0 + z)
        a     = 0.5 * a_max * (1.0 + x)
        R     = 0.75 * self.omega_b / OMEGA_GAMMA_H2 * a      # baryon loading
        c_s   = self.c / np.sqrt(3.0 * (1.0 + R))
        H     = self._H_grid(1.0 / a - 1.0)

        # The first node is at z ~ 10^6, where only radiation matters
        photons_and_neutrinos = OMEGA_GAMMA_H2 * (1.0 + 0.2271 * self.Neff)
        if a[0]**4 * (H[0] / 100.0)**2 < 0.8 * photons_and_neutrinos:
            raise ValueError("the sound horizon needs H(z) with radiation: add "
                             "photons and neutrinos with "
                             "SERTAO.neutrinos.light_species")
        return float(0.5 * a_max * (w @ (c_s / (a**2 * H))))

    # ======================================================
    # Linear growth
    # ======================================================

    _GROWTH_Z_INI = 100.0
    _GROWTH_NODES = 48

    def _solve_growth(self):
        """
        Solve the linear growth equation for a smooth (non-clustering)
        background in GR, with E = H/H0 and N = ln a:

            d/dN [a^2 E dD/dN] = 3/2 Omega_m D / (a E)

        In this form dlnH/dlna does not appear, so no assumption is made on
        the dark energy equation of state or on the radiation content. Only
        cdm + baryons source the growth.

        With D = a g and e = a^(3/2) E, all terms are of order one:

            (d/dN + 3/2) [e (g + g')] = 3/2 Omega_m g / e,    f = 1 + g'/g

        The equation is linear and is solved by Chebyshev collocation. The
        number of nodes is doubled until the series has converged, which only
        matters for sharp features in H(z).
        """
        length = np.log1p(self._GROWTH_Z_INI)
        for n in self._GROWTH_NODES * np.array([1, 2, 4]):
            N, D, to_series = _chebyshev(int(n), length)
            a = np.exp(N)
            e = a**1.5 * self._H_grid(np.expm1(-N)) / self.H0
            if not np.all(np.isfinite(e)):
                self._growth = np.full((2, 1), np.nan)
                return
            source = 1.5 * self.Omega_m / e        # modified gravity: * mu(a)

            I = np.eye(len(N))
            A = (D + 1.5 * I) @ (e[:, None] * (D + I)) - np.diag(source)
            b = np.zeros(len(N))
            # Growing mode at the initial redshift, f ~ Omega_m(a)^0.55
            A[0], b[0] = I[0], 1.0
            A[1], b[1] = D[0], (self.Omega_m / e[0]**2)**0.55 - 1.0

            g = np.linalg.solve(A, b)
            series = np.array([to_series @ (g / g[-1]), to_series @ (1.0 + D @ g / g)])
            tail   = np.abs(series[:, -4:]).max(axis=1)
            if np.all(tail < 1e-7 * np.abs(series).max(axis=1)):
                break
        self._growth = series

    def _growth_at(self, i, z):
        """Chebyshev series i (0: D/a, 1: f), z clipped to the solved range."""
        if self._growth is None:
            self._solve_growth()
        z = np.clip(z, 0.0, self._GROWTH_Z_INI)
        x = 1.0 - 2.0 * np.log1p(z) / np.log1p(self._GROWTH_Z_INI)
        c = self._growth[i]
        T = np.cos(np.multiply.outer(np.arccos(np.clip(x, -1.0, 1.0)), np.arange(len(c))))
        return (T @ c)[()]

    def growth_factor(self, z):
        """Linear growth factor D(z), normalised to D(z=0) = 1."""
        a = 1.0 / (1.0 + np.clip(z, 0.0, self._GROWTH_Z_INI))
        return a * self._growth_at(0, z)

    def growth_rate(self, z):
        """Linear growth rate f(z) = d ln D / d ln a."""
        return self._growth_at(1, z)

    def sigma8(self, z):
        """sigma8(z) = sigma8_0 * D(z)."""
        return self.sigma8_0 * self.growth_factor(z)

    def fsigma8(self, z):
        """f(z) * sigma8(z)."""
        return self.growth_rate(z) * self.sigma8(z)

    # ======================================================
    # Utility
    # ======================================================

    def Omega_m_z(self, z):
        """Matter density parameter at redshift z."""
        return self.Omega_m * (1.0 + z)**3 * (self.H0 / self.H(z))**2


# ======================================================================
# ScalarFieldCosmology
# ======================================================================

class ScalarFieldCosmology(GenericCosmology):
    """
    GenericCosmology interface (distances, growth, r_d) for a solved
    SERTAO.scalar_field.Quintessence, from which H0, Omega_m, Omega_k and the
    neutrino parameters are taken.

    The field does not cluster, so growth only depends on H(z).
    """

    def __init__(self, scalar, Omega_b=None, sigma8_0=0.8):
        self.scalar = scalar
        super().__init__(
            H_of_z=scalar.H,
            H0=scalar.H0,
            Omega_m=scalar.Omega_m,
            Omega_b=Omega_b,
            sigma8_0=sigma8_0,
            Neff=scalar.p.get("Neff", NEFF_FID),
            omega_nu=scalar.p.get("sum_m", SUM_M_FID) / 93.14,
            Omega_k=scalar.Omega_k,
        )
