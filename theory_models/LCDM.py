"""
LCDM with photons, neutrinos and curvature.

Usage via run.py
----------------
    python run.py --model LCDM
    mpirun -np 4 python run.py --model LCDM
"""

import numpy as np
from SERTAO.neutrinos import light_species

# ================================================================
# Parameters of the model, with default priors
# ================================================================

PRIORS = {
    'H0':        (40.0, 90.0),
    'Omega_cdm': (0.10, 0.50),
    'Omega_b':   (0.02, 0.08),
}

# ================================================================
# H(z) model
# ================================================================

def H_model(z, p):
    """
    H²(z) = H0² [Ω_m(1+z)³ + Ω_k(1+z)² + Ω_γ(1+z)⁴ + Ω_ν(z) + Ω_Λ]

    Ω_m is cdm + baryons; Ω_Λ closes the budget, so that H(0) = H0.
    """
    H0      = p['H0']
    Omega_m = p['Omega_cdm'] + p['Omega_b']
    light, light0 = light_species(z, p)      # photons + neutrinos
    Omega_k = p.get('Omega_k', 0.0)
    Omega_L = 1.0 - Omega_m - Omega_k - light0
    H2 = Omega_m*(1+z)**3 + Omega_k*(1+z)**2 + light + Omega_L
    if np.ndim(H2) == 0:
        return np.nan if H2 <= 0.0 else H0 * np.sqrt(H2)
    return H0 * np.sqrt(np.where(H2 > 0.0, H2, np.nan))
