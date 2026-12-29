import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline

from SERTAO.neutrinos import NEFF_FID, OMEGA_GAMMA_H2, SUM_M_FID

# Planck 2018 baryon density 
_OMEGA_B_PLANCK = 0.04930

_GAUSS_LEGENDRE = np.polynomial.legendre.leggauss(64)

class GenericCosmology:
    """
    Generic cosmological class.

    Omega_m is cold dark matter + baryons. Massive neutrinos enter through
    H(z); omega_nu = sum(m_nu)/93.14 eV is their non-relativistic density
    today, needed only by the compressed CMB likelihood.
    """

    c       = 299792.458   # km/s
    Z_PIVOT = 4.0          # segment boundary
    NZ_LOW  = 1_000        # points in [0, Z_PIVOT]
    NZ_HIGH = 5_000        # points in [Z_PIVOT, z_max] for CMB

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
    ):
        if not callable(H_of_z):
            raise TypeError("H_of_z must be a callable H(z) in km/s/Mpc.")

        self.H       = H_of_z
        self.H0      = H0
        self.h       = H0 / 100.0

        self.Omega_m = Omega_m

        self.Omega_b = Omega_b if Omega_b is not None else _OMEGA_B_PLANCK

        self.sigma8_0 = sigma8_0
        self.Neff     = Neff

        self.omega_m = self.Omega_m * self.h**2
        self.omega_b = self.Omega_b * self.h**2
        self.omega_nu = omega_nu

        # Internal caches — populated on first use
        self._distance_cache = None
        self._z_cache_max    = None

    # ======================================================
    # Distance cache — two-segment grid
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

    def _build_distance_cache(self, z_max):
        """
        Build (or extend) the distance interpolation grid.

        Uses a two-segment strategy: dense for z < Z_PIVOT,
        sparser for z in [Z_PIVOT, z_max] if needed.
        The cache is reused across calls until z_max exceeds
        the previously stored maximum.
        """
        if self._distance_cache is not None and z_max <= self._z_cache_max:
            return

        z_max = max(z_max, 1e-3)   # guard against z_max = 0

        # --------------------------------------------------
        # Segment 1: [0, min(z_max, Z_PIVOT)]
        # --------------------------------------------------
        z1_max = min(z_max, self.Z_PIVOT)
        z1     = np.linspace(0.0, z1_max, self.NZ_LOW)
        H1     = self._H_grid(z1).copy()
        H1[~np.isfinite(H1)] = np.inf
        Dc1    = cumulative_trapezoid(self.c / H1, z1, initial=0.0)

        if z_max <= self.Z_PIVOT:
            z_grid  = z1
            H_grid  = H1
            Dc_grid = Dc1
        else:
            # --------------------------------------------------
            # Segment 2: [Z_PIVOT, z_max]  — sparser, smooth
            # --------------------------------------------------
            z2  = np.linspace(self.Z_PIVOT, z_max, self.NZ_HIGH)
            H2  = self._H_grid(z2).copy()
            H2[~np.isfinite(H2)] = np.inf
            dDc = cumulative_trapezoid(self.c / H2, z2, initial=0.0)

            # Stitch: segment 2 starts exactly where segment 1 ended
            z_grid  = np.concatenate([z1,            z2[1:]])
            H_grid  = np.concatenate([H1,            H2[1:]])
            Dc_grid = np.concatenate([Dc1, Dc1[-1] + dDc[1:]])

        self._distance_cache = {
            "z":  z_grid,
            "Dc": Dc_grid,
            "H":  H_grid,
        }
        self._z_cache_max = z_max

    # ======================================================
    # Cosmological distances
    # ======================================================

    def comoving_distance(self, z):
        z     = np.atleast_1d(np.asarray(z, dtype=float))
        z_max = 1.05 * float(np.max(z))
        self._build_distance_cache(z_max)
        Dc = np.interp(z, self._distance_cache["z"], self._distance_cache["Dc"])
        return float(Dc[0]) if Dc.size == 1 else Dc

    def DL(self, z):
        z  = np.atleast_1d(np.asarray(z, dtype=float))
        Dc = self.comoving_distance(z)
        DL = (1.0 + z) * Dc
        return float(DL[0]) if DL.size == 1 else DL

    def DA(self, z):
        z  = np.atleast_1d(np.asarray(z, dtype=float))
        Dc = self.comoving_distance(z)
        DA = Dc / (1.0 + z)
        return float(DA[0]) if DA.size == 1 else DA

    def distance_modulus(self, z):
        return 5.0 * np.log10(self.DL(z)) + 25.0

    # ======================================================
    # BAO distances
    # ======================================================

    def DM(self, z):
        """Comoving angular diameter distance (= comoving distance, flat)."""
        return self.comoving_distance(z)

    def DH(self, z):
        """Hubble distance  c / H(z).  Uses the cached H grid."""
        z     = np.atleast_1d(np.asarray(z, dtype=float))
        z_max = 1.05 * float(np.max(z))
        self._build_distance_cache(z_max)
        H_val = np.interp(z, self._distance_cache["z"], self._distance_cache["H"])
        DH    = self.c / H_val
        return float(DH[0]) if DH.size == 1 else DH

    def DV(self, z):
        """Volume-averaged BAO distance."""
        z  = np.atleast_1d(np.asarray(z, dtype=float))
        DM = self.DM(z)
        DH = self.DH(z)
        DV = (DM**2 * z * DH) ** (1.0 / 3.0)
        return float(DV[0]) if DV.size == 1 else DV

    # ======================================================
    # Sound horizon (fitting formula)
    # ======================================================

    def rd_sound_horizon(self):
        """
        Comoving sound horizon at the drag epoch (Mpc). Fitting formula calibrated against CLASS/CAMB.
        """
        return (
            147.05
            * (self.omega_m / 0.1432) ** (-0.23)
            * (self.Neff    / 3.044)  ** (-0.10)
            * (self.omega_b / 0.02236) ** (-0.13)
        )

    def sound_horizon(self, z):
        """
        Comoving sound horizon at z (Mpc):  int_z^inf c_s dz' / H(z').

        H(z) must include photons and neutrinos. With a = 1/(1+z), the
        integrand c_s / (a^2 H) is smooth down to a = 0.
        """
        x, w  = _GAUSS_LEGENDRE
        a_max = 1.0 / (1.0 + z)
        a     = 0.5 * a_max * (1.0 + x)
        R     = 0.75 * self.omega_b / OMEGA_GAMMA_H2 * a      # baryon loading
        c_s   = self.c / np.sqrt(3.0 * (1.0 + R))
        H     = self._H_grid(1.0 / a - 1.0)
        return float(0.5 * a_max * (w @ (c_s / (a**2 * H))))

    # ======================================================
    # Linear growth
    # ======================================================

    _GROWTH_Z_INI = 100.0
    _GROWTH_STEPS = 400

    def _precompute_growth_grid(self):
        """
        Solve the linear growth equation for a smooth (non-clustering)
        background in GR, with E = H/H0:

            d/da [a^3 E dD/da] = 3/2 Omega_m D / (a^2 E)

        In this form dlnH/dlna does not appear, so no assumption is made on
        the dark energy equation of state or on the radiation content. Only
        cdm + baryons source the growth. In N = ln a, with P = a^3 E dD/da:

            dD/dN = P / (a^2 E),    dP/dN = 3/2 Omega_m D / (a E),
            f     = dlnD/dlna = P / (a^2 E D)

        The system is linear, hence a fixed-step RK4 with H evaluated once on
        the whole grid.
        """
        n = self._GROWTH_STEPS
        N = np.linspace(-np.log1p(self._GROWTH_Z_INI), 0.0, 2 * n + 1)
        a = np.exp(N)
        E = self._H_grid(1.0 / a - 1.0) / self.H0
        A = (1.0 / (a**2 * E)).tolist()               # dD/dN = A P
        B = (1.5 * self.Omega_m / (a * E)).tolist()   # dP/dN = B D
        h = N[2] - N[0]

        # Growing mode, f ~ Omega_m(a)^0.55
        Om_ini = self.Omega_m / (a[0]**3 * E[0]**2)
        D, P   = a[0], a[0] * Om_ini**0.55 * a[0]**2 * E[0]

        Ds, Ps = [D], [P]
        for i in range(0, 2 * n, 2):
            A0, A1, A2 = A[i:i + 3]
            B0, B1, B2 = B[i:i + 3]
            d1, p1 = A0 * P,                  B0 * D
            d2, p2 = A1 * (P + 0.5 * h * p1), B1 * (D + 0.5 * h * d1)
            d3, p3 = A1 * (P + 0.5 * h * p2), B1 * (D + 0.5 * h * d2)
            d4, p4 = A2 * (P + h * p3),       B2 * (D + h * d3)
            D += h * (d1 + 2 * d2 + 2 * d3 + d4) / 6
            P += h * (p1 + 2 * p2 + 2 * p3 + p4) / 6
            Ds.append(D)
            Ps.append(P)

        D, P = np.array(Ds), np.array(Ps)
        f    = P * np.array(A[::2]) / D
        if not (np.all(np.isfinite(D)) and np.all(np.isfinite(f))):
            self._D_interp = self._f_interp = lambda N: np.full(np.shape(N), np.nan)
            return
        self._D_interp = CubicSpline(N[::2], D / D[-1])
        self._f_interp = CubicSpline(N[::2], f)

    def _growth_N(self, z):
        """ln a, clipped to the range covered by the growth solution."""
        if not hasattr(self, "_D_interp"):
            self._precompute_growth_grid()
        return -np.log1p(np.clip(z, 0.0, self._GROWTH_Z_INI))

    def growth_factor(self, z):
        """Linear growth factor D(z), normalised to D(z=0) = 1."""
        N = self._growth_N(z)
        return self._D_interp(N)

    def growth_rate(self, z):
        """Linear growth rate f(z) = d ln D / d ln a."""
        N = self._growth_N(z)
        return self._f_interp(N)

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
    SERTAO.scalar_field.Quintessence, from which H0, Omega_m and the neutrino
    parameters are taken.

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
        )
