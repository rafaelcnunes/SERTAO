"""
Flat LCDM + massive neutrinos + optional free N_eff.
"""

import numpy as np
from SERTAO.neutrinos import light_species, minimum_sum

# ================================================================
# Parameters of the model, with default priors
# ================================================================

NU_CONFIG = 'degenerate'   # 'degenerate' | 'single' | 'normal' | 'inverted'

PRIORS = {
    'H0':        (40.0, 90.0),
    'Omega_cdm': (0.10, 0.50),
    'Omega_b':   (0.02, 0.06),
    'sum_m':     (max(0.06, minimum_sum(NU_CONFIG)), 0.60),   # eV
}

# ================================================================
# H(z) model
# ================================================================

def H_model(z, p):
    """
    H²(z) = H0² [Ω_m(1+z)³ + Ω_γ(1+z)⁴ + Ω_ν(z) + Ω_Λ]

    Ω_m is cdm + baryons; Ω_ν(z) comes from the Fermi-Dirac integral.
    """
    H0      = p['H0']
    Omega_m = p['Omega_cdm'] + p['Omega_b']
    light, light0 = light_species(z, p, NU_CONFIG)      # photons + neutrinos
    Omega_L = 1.0 - Omega_m - light0
    H2 = Omega_m*(1+z)**3 + light + Omega_L
    if np.ndim(H2) == 0:
        return np.nan if H2 <= 0.0 else H0 * np.sqrt(H2)
    return H0 * np.sqrt(np.where(H2 > 0.0, H2, np.nan))
