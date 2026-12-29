# ============================================================
# "BBN" prior on the physical baryon density
# omega_b = Omega_b h^2 = 0.02237 +- 0.00015
# Planck 2018, TT,TE,EE+lowE+lensing (arXiv:1807.06209, Table 2)
# ============================================================


class BBNLikelihood:
    """
    Gaussian prior on omega_b = Omega_b h^2.

    Despite the name, the default is the value of Planck 2018, not a
    measurement of the primordial abundances.
    """

    def __init__(self, omega_b_h2_mean=0.02237, omega_b_h2_std=0.00015):
        self.omega_b_h2_mean = omega_b_h2_mean
        self.omega_b_h2_std  = omega_b_h2_std

    def loglkl(self, H0, Omega_b):
        """Return (logL, omega_b)."""
        omega_b_h2 = Omega_b * (H0 / 100.0)**2
        chi2 = ((omega_b_h2 - self.omega_b_h2_mean) / self.omega_b_h2_std)**2
        return -0.5 * chi2, omega_b_h2
