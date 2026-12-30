# ============================================================
# Acoustic priors from the CMB
# arXiv:2611.33334, https://github.com/JiangJQ2000/CMBAcousticPrior
# ============================================================
#
# Observable vector: (theta*, omega_b, omega_bc)
#
# theta*    = r_s(z*) / D_M(z*)      [angle of the sound horizon]
# omega_b   = Omega_b h^2
# omega_bc  = omega_b + omega_cdm    [without neutrinos]
#
# The late-time effects (lensing and integrated Sachs-Wolfe) were
# marginalised before the compression. The priors are therefore valid
# for free neutrino masses, curvature and any late dark energy, and
# carry no information on sigma8.
#
# They assume standard physics until recombination, with N_eff = 3.044,
# and dark matter that evolves as (1+z)^3 after it.
# ============================================================

import os

import numpy as np


class CMBAcousticLikelihood:
    """
    Gaussian likelihood of (theta*, omega_b, omega_bc).
    """

    FILES = {
        "CMB_PR4":         "PR4.txt",           # Planck PR4
        "CMB_PR4_ACT_SPT": "PR4_ACT_SPT.txt",   # + ACT DR6 + SPT-3G D1
    }

    def __init__(self, name, data_dir):
        table = np.loadtxt(os.path.join(data_dir, "CMB_acoustic", self.FILES[name]))
        self.data    = table[0]
        self.cov     = table[1:]
        self.inv_cov = np.linalg.inv(self.cov)

    def get_theory_vector(self, cosmo):
        """(theta*, omega_b, omega_bc) for a given cosmology."""
        return np.array([cosmo.theta_star(), cosmo.omega_b, cosmo.omega_m])

    def loglike(self, cosmo):
        """
        Returns
        -------
        logL : float   -0.5 * chi^2
        chi2 : float
        """
        delta = self.get_theory_vector(cosmo) - self.data
        chi2  = float(delta @ self.inv_cov @ delta)
        return -0.5 * chi2, chi2
