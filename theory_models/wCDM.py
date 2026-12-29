"""
wCDM: LCDM with a constant dark energy equation of state w ≠ -1.
Usage via run.py
----------------
    python run.py --model wCDM
    mpirun -np 4 python run.py --model wCDM
"""

import numpy as np
from SERTAO.neutrinos import light_species

# ================================================================
# Parameters of the model, with default priors
# ================================================================

PRIORS = {
    'H0':        (40.0, 90.0),
    'Omega_cdm': (0.10, 0.50),
    'Omega_b':   (0.02, 0.06),
    'w0':        (-3.0,  1.0),  
}

# ================================================================
# H(z) model
# ================================================================

def H_model(z, p):
    """
    Hubble rate for wCDM + photons + neutrinos.

    H²(z) = H0² [Ω_m(1+z)³ + Ω_k(1+z)² + Ω_γ(1+z)⁴ + Ω_ν(z) + Ω_DE0·(1+z)^{3(1+w0)}]

    The DE density factor (1+z)^{3(1+w0)} is exact for constant w.
    No numerical integration needed.
    """
    H0      = p['H0']
    Omega_m = p['Omega_cdm'] + p['Omega_b']
    light, light0 = light_species(z, p)      # photons + neutrinos
    w0      = p['w0']

    # Omega_DE closes the budget, so that H(0) = H0
    Omega_k   = p.get('Omega_k', 0.0)
    Omega_DE0 = 1.0 - Omega_m - Omega_k - light0

    # Guard: unphysical energy budget
    if Omega_DE0 <= 0.0:
        return np.nan

    # DE density factor: (1+z)^{3(1+w0)}
    # For w0 = -1 this reduces to 1 (cosmological constant).
    f_DE = (1.0 + z) ** (3.0 * (1.0 + w0))

    H2 = (
        Omega_m   * (1.0 + z)**3
        + Omega_k * (1.0 + z)**2
        + light
        + Omega_DE0 * f_DE
    )

    if np.ndim(H2) == 0:
        return np.nan if H2 <= 0.0 else H0 * np.sqrt(H2)
    return H0 * np.sqrt(np.where(H2 > 0.0, H2, np.nan))
