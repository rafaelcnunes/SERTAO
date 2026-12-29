"""
Flat LCDM with photons and neutrinos (one species with 0.06 eV, N_eff = 3.044).
Usage via run.py
----------------
    python run.py --model LCDM
    mpirun -np 4 python run.py --model LCDM
"""

import numpy as np
from SERTAO.neutrinos import light_species

# ================================================================
# Datasets
# ================================================================
DATASETS = ['DES_Dovekie', 'BAO_DESI_DR2', 'BBN'] 

#DATASETS = ['BAO_DESI_DR2', 'BBN']

# Other common combinations:
#DATASETS = ['Pantheon+', 'BAO_DESI_DR2', 'BBN']
# DATASETS = ['Pantheon+', 'BAO_DESI_DR2', 'BBN', 'CMB θ*']
# DATASETS = ['Pantheon+SHOES', 'BAO_DESI_DR2', 'BBN']
# DATASETS = ['Union3',    'BAO_DESI_DR2', 'BBN']
#DATASETS = ['DES_Dovekie', 'BAO_DESI_DR2', 'BBN']  # DES-Dovekie (M marginalized)
#DATASETS = ['CC',        'BAO_DESI_DR2', 'BBN', 'CMB θ*']
#DATASETS = ['RSD',       'BAO_DESI_DR2', 'BBN']

#DATASETS = ['FS_DESI', 'BBN']

ANALYSIS_NAME = "LCDM"

# ================================================================
# Priors
# ================================================================

PRIORS = {
    'H0':        (40.0, 90.0),
    'Omega_cdm': (0.10, 0.50),
    'Omega_b':   (0.02, 0.08),
}

use_pp = any(d in DATASETS for d in ('Pantheon+', 'Pantheon+SHOES'))
use_u3 = 'Union3' in DATASETS

if sum([use_pp, use_u3, 'DES_Dovekie' in DATASETS]) > 1:
    raise ValueError("Pantheon+/SHOES, Union3 and DES_Dovekie cannot be used simultaneously.")
if use_pp:
    PRIORS['M_B'] = (-21.0, -18.0)
if use_u3:
    PRIORS['Mcal'] = (-20.0, -17.0)
if any(d in DATASETS for d in ('RSD', 'f', 'FS_DESI')):
    PRIORS['sigma8'] = (0.5, 1.0)
# DES_Dovekie: M is analytically marginalized. No Mcal nuisance parameter needed in PRIORS

# ================================================================
# H(z) model
# ================================================================

def H_model(z, p):
    H0      = p['H0']
    Omega_m = p['Omega_cdm'] + p['Omega_b']
    light, light0 = light_species(z, p)      # photons + neutrinos
    Omega_L = 1.0 - Omega_m - light0
    H2 = Omega_m*(1+z)**3 + light + Omega_L
    if np.ndim(H2) == 0:
        return np.nan if H2 <= 0.0 else H0 * np.sqrt(H2)
    return H0 * np.sqrt(np.where(H2 > 0.0, H2, np.nan))
