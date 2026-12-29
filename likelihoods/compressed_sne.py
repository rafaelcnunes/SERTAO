# ============================================================
# Exact-to-0.005 compression of a supernova chi2
# ============================================================

import numpy as np
import scipy.linalg as la
from scipy.interpolate import CubicSpline


class CompressedSNe:
    """
    chi2 of a supernova sample from the distances at a few redshifts.

    The residuals are  y - mu(z) - M,  and  s(z) = 5 log10(D_M / z)  is a
    smooth function, given to high accuracy by the cubic spline through its
    values s_k at `nodes` redshifts, uniform in ln(1+z):  s(z_i) = B_ik s_k.
    The residuals are then linear in (1, s_k, M), and with C^-1 = W^T W

        chi2 = |W (y0 - B s - M)|^2 = |R (1, s, M)|^2,

    where R is a small triangular matrix from a QR decomposition done once.
    The cost per evaluation no longer depends on the number of supernovae.

    Nothing is assumed about the cosmology, except that s(z) has no features
    narrower than ~0.03 in ln(1+z). The likelihoods keep the full covariance
    for models where it may fail (compress=False).

    Parameters
    ----------
    z, zhel  : CMB-frame and heliocentric redshifts
    y        : magnitudes or distance moduli, minus 25
    whiten   : function X -> W X, applied to matrices with one row per SN
    distance : bool array, False for objects of known distance (calibrators),
               whose modulus must already be subtracted from y
    """

    def __init__(self, z, zhel, y, whiten, distance=None, nodes=60):
        use = np.ones(len(z), bool) if distance is None else distance
        x   = np.log1p(z[use])
        xk  = np.linspace(x.min(), x.max(), nodes)
        self.z = np.expm1(xk)

        y0, B = np.array(y, dtype=float), np.zeros((len(z), nodes))
        y0[use] -= 5.0 * np.log10((1.0 + zhel[use]) * z[use])
        B[use]   = CubicSpline(xk, np.eye(nodes))(x)

        columns = np.column_stack([y0, -B, -np.ones(len(z))])
        self.R  = la.qr(whiten(columns), mode="r")[0][:nodes + 2]
        self.offset = -self.R[:, -1]          # whitened unit offset

    def residuals(self, cosmo, M):
        """Whitened residual vector r, with chi2 = r.r"""
        s = 5.0 * np.log10(cosmo.DM(self.z) / self.z)
        return self.R @ np.concatenate([[1.0], s, [M]])
