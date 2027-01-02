# ============================================================
# Pantheon+ likelihood
# arXiv:2202.04077
# ============================================================

import os

import numpy as np
import pandas as pd
import scipy.linalg as la

from likelihoods.compressed_sne import CompressedSNe


class PantheonPlusLikelihood:
    """
    Pantheon+ supernovae: the 1590 light curves with z > 0.01.

    M_B is a free parameter, degenerate with H0. Ten of the light curves are
    also SH0ES calibrators; here their distance is the one of the model.

    Parameters
    ----------
    data_dir    : SERTAO data directory
    use_sys_cov : statistical + systematic covariance (True) or statistical
    z_min       : supernovae with zHD <= z_min are discarded
    compress    : evaluate chi2 with CompressedSNe (error < 0.005) instead of
                  the full covariance
    """

    # True: also keep the 77 calibrators at any redshift, with their Cepheid distance
    CALIBRATORS = False

    def __init__(self, data_dir='.', use_sys_cov=True, z_min=0.01, compress=True):
        folder = os.path.join(data_dir, 'Pantheon_plus')
        table = pd.read_csv(os.path.join(folder, 'Pantheon+SH0ES.dat'), sep=r'\s+')
        calibrator = table['IS_CALIBRATOR'].to_numpy(bool) & self.CALIBRATORS
        mask       = (table['zHD'].to_numpy(float) > z_min) | calibrator

        table = table[mask]
        self.zHD              = table['zHD'].to_numpy(float)
        self.zHEL             = table['zHEL'].to_numpy(float)
        self.m_b_corr         = table['m_b_corr'].to_numpy(float)
        self.cepheid_distance = table['CEPH_DIST'].to_numpy(float)
        self.is_calibrator    = calibrator[mask]
        self.n_sne            = len(table)

        name  = 'STAT+SYS' if use_sys_cov else 'STATONLY'
        cov   = np.fromfile(os.path.join(folder, f'Pantheon+SH0ES_{name}.cov'), sep=' ')
        n     = int(cov[0])
        if n != len(mask) or cov.size != n * n + 1:
            raise ValueError(f"Pantheon+ covariance: {cov.size - 1} elements "
                             f"for {len(mask)} supernovae")
        self.C          = cov[1:].reshape(n, n)[np.ix_(mask, mask)]
        self.C_cholesky = la.cholesky(self.C, lower=True)

        self.compress = compress
        fixed = np.where(self.is_calibrator, self.cepheid_distance, 25.0)
        self._compressed = CompressedSNe(self.zHD, self.zHEL, self.m_b_corr - fixed,
                                         self._whiten, ~self.is_calibrator)

    def _whiten(self, x):
        return la.solve_triangular(self.C_cholesky, x, lower=True, check_finite=False)

    # ── Theory and likelihood ─────────────────────────────────────

    def calculate_mu_theory(self, cosmo):
        """Distance moduli: 5 log10[(1+zHEL) D_M(zHD)] + 25, or Cepheids."""
        mu  = self.cepheid_distance.copy()
        sel = ~self.is_calibrator
        mu[sel] = 5.0 * np.log10((1.0 + self.zHEL[sel]) * cosmo.DM(self.zHD[sel])) + 25.0
        return mu

    def loglkl_full(self, cosmo, M_B):
        """(logL, chi2) with the full covariance matrix."""
        r = self._whiten(self.get_residuals(cosmo, M_B))
        chi2 = float(r @ r)
        return -0.5 * chi2, chi2

    def loglkl(self, cosmo, M_B):
        """(logL, chi2) for the absolute magnitude M_B."""
        if not self.compress:
            return self.loglkl_full(cosmo, M_B)
        r = self._compressed.residuals(cosmo, M_B)
        chi2 = float(r @ r)
        return -0.5 * chi2, chi2

    # ── Diagnostics ───────────────────────────────────────────────

    def get_residuals(self, cosmo, M_B):
        """m_b_corr - mu_theory - M_B."""
        return self.m_b_corr - self.calculate_mu_theory(cosmo) - M_B

    def get_data(self):
        """(zHD, m_b_corr, error) for plotting."""
        return self.zHD, self.m_b_corr, np.sqrt(np.diag(self.C))
