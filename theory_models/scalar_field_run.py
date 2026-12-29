"""
theory_models/scalar_field_run.py
----------------------------------
Quintessence scalar field — power-law potential V(φ) ∝ φⁿ.

Free parameters
---------------
H0, Omega_cdm, Omega_b   — background cosmology
lambda_phi               — initial slope λ = Mpl |V,φ/V|; the field starts
                           frozen at φ = n/λ and thaws towards φ = 0
n_pot                    — potential exponent n

Usage
-----
    python run.py --model scalar_field_run
    mpirun -np 4 python run.py --model scalar_field_run
"""

from functools import lru_cache

import numpy as np

from SERTAO.scalar_field import PowerLawPotential, Quintessence

# ================================================================
# Parameters of the model, with default priors
# ================================================================

PRIORS = {
    'H0':         (40.0, 90.0),
    'Omega_cdm':  (0.10, 0.50),
    'Omega_b':    (0.02, 0.06),
    'lambda_phi': (0.01, 2.0),   # initial slope λ
    'n_pot':      (1.1,  6.0),   # potential exponent n > 1
}

# ================================================================
# H(z) model
#
# The amplitude of the potential is not a parameter: it is fixed by
# the condition H(z=0) = H0.
# ================================================================

@lru_cache(maxsize=16)
def _solve(lam, n, H0, Omega_cdm, Omega_b, others):
    """Field solution for one point, or None if it is unphysical."""
    p = dict(others, H0=H0, Omega_cdm=Omega_cdm, Omega_b=Omega_b)
    try:
        return Quintessence(PowerLawPotential(n, lam), p)
    except ValueError:
        return None


def H_model(z, p):
    """H(z) for quintessence + matter + photons + neutrinos + curvature."""
    others = tuple((k, p[k]) for k in ('Omega_k', 'sum_m', 'Neff', 'nu_masses')
                   if k in p)
    sol = _solve(float(p['lambda_phi']), float(p['n_pot']), float(p['H0']),
                 float(p['Omega_cdm']), float(p['Omega_b']), others)
    if sol is None:
        return np.full(np.shape(z), np.nan)[()]
    return sol.H(z)
