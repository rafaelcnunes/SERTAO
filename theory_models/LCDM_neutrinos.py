"""
Flat LCDM + massive neutrinos + optional free N_eff.
"""

import numpy as np
from SERTAO.neutrinos import light_species, minimum_sum

# ================================================================
# 1. Datasets
# ================================================================

DATASETS = ['CC', 'BAO_DESI_DR2', 'BBN', 'CMB θ*']

# DATASETS = ['Pantheon+', 'BAO_DESI_DR2', 'BBN']
# DATASETS = ['Pantheon+', 'BAO_DESI_DR2', 'BBN', 'CMB θ*']
# DATASETS = ['Pantheon+SHOES', 'BAO_DESI_DR2', 'BBN']
# DATASETS = ['Union3',    'BAO_DESI_DR2', 'BBN']
# DATASETS = ['DES_Dovekie', 'BAO_DESI_DR2', 'BBN']  # DES-Dovekie (M marginalized)
# DATASETS = ['RSD',       'BAO_DESI_DR2', 'BBN']

ANALYSIS_NAME = "LCDM_neutrinos"

# ================================================================
# 2. Neutrino configuration
# ================================================================

SAMPLE_NU_MASS = True       # True → sample Σmν; False → fix it
SUM_M_FIXED    = 0.06       # eV  (used when SAMPLE_NU_MASS = False)

SAMPLE_NEFF    = False      # True → sample N_eff; False → fix it
NEFF_FIXED     = 3.044      # SM prediction

NU_CONFIG      = 'degenerate'   # 'degenerate' | 'single' | 'normal' | 'inverted'

# Values used by the engine (H(z), r_d, CMB) for whatever is not sampled
FIXED_PARAMS = {'sum_m': SUM_M_FIXED, 'Neff': NEFF_FIXED}

# ================================================================
# 3. Priors
# ================================================================

PRIORS = {
    'H0':        (40.0, 90.0),
    'Omega_cdm': (0.10, 0.50),
    'Omega_b':   (0.02, 0.06),
}

if SAMPLE_NU_MASS:
    PRIORS['sum_m'] = (max(0.06, minimum_sum(NU_CONFIG)), 0.60)

if SAMPLE_NEFF:
    PRIORS['Neff'] = (1.0, 5.0)

use_pp = any(d in DATASETS for d in ('Pantheon+', 'Pantheon+SHOES'))
use_u3 = 'Union3' in DATASETS

if sum([use_pp, use_u3, 'DES_Dovekie' in DATASETS]) > 1:
    raise ValueError("Pantheon+/SHOES, Union3 and DES_Dovekie cannot be used simultaneously.")
if use_pp:
    PRIORS['M_B']  = (-21.0, -18.0)
if use_u3:
    PRIORS['Mcal'] = (-20.0, -17.0)
if any(d in DATASETS for d in ('RSD', 'f', 'FS_DESI')):
    PRIORS['sigma8'] = (0.5, 1.0)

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
