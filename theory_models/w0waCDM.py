"""
w0waCDM: LCDM with a dynamical dark energy equation of state
following the Chevallier–Polarski–Linder (CPL) parametrisation.

Usage via run.py
----------------
    python run.py --model w0waCDM
    mpirun -np 4 python run.py --model w0waCDM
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
    'wa':        (-3.0,  2.0),   
}

# ================================================================
# H(z) model — CPL parametrisation
# ================================================================

def H_model(z, p):
    """
    Hubble rate for w0waCDM (CPL)
    Limits:
        z → 0 :  f_DE → 1                      (by construction)
        wa = 0 :  f_DE → (1+z)^{3(1+w0)}       (wCDM)
        w0=-1, wa=0 : f_DE → 1                  (ΛCDM)
        z → ∞ :  f_DE → (1+z)^{3(1+w0+wa)}    (early-time behaviour)
    """
    H0      = p['H0']
    Omega_m = p['Omega_cdm'] + p['Omega_b']
    light, light0 = light_species(z, p)      # photons + neutrinos
    w0      = p['w0']
    wa      = p['wa']

    # Omega_DE closes the budget, so that H(0) = H0
    Omega_k   = p.get('Omega_k', 0.0)
    Omega_DE0 = 1.0 - Omega_m - Omega_k - light0

    # Guard: unphysical energy budget
    if Omega_DE0 <= 0.0:
        return np.nan

    # CPL dark energy density factor (exact closed form)
    #   (1+z)^{3(1+w0+wa)} · exp(−3·wa·z/(1+z))
    exponent_power = 3.0 * (1.0 + w0 + wa)
    exponent_exp   = -3.0 * wa * z / (1.0 + z)

    f_DE = (1.0 + z)**exponent_power * np.exp(exponent_exp)

    H2 = (
        Omega_m     * (1.0 + z)**3
        + Omega_k   * (1.0 + z)**2
        + light
        + Omega_DE0 * f_DE
    )

    if np.ndim(H2) == 0:
        return np.nan if H2 <= 0.0 else H0 * np.sqrt(H2)
    return H0 * np.sqrt(np.where(H2 > 0.0, H2, np.nan))
