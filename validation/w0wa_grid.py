"""
w0waCDM with DESI DR2 BAO, alone and with Pantheon+, integrated on a grid
instead of sampled.

    python validation/w0wa_grid.py        # ~20 s

These posteriors have long tails cut by the prior (w0 + wa < 0, wa > -3), which
makes them the hardest cases of desi_dr2.py for a sampler. The grid has no
sampling noise: it checks the data and the method, and gives the answer that a
run should find.

Priors of arXiv:2503.14738: uniform in Omega_m, h r_d, w0, wa and M_B. The data
depend on h r_d only through a scale, and on M_B through an offset, which are
integrated at each point.
"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from likelihoods.BAO_DESI import DESIBAOLikelihood
from likelihoods.PP import PantheonPlusLikelihood
from SERTAO.neutrinos import light_species

PUBLISHED = {
    "BAO": {"Omega_m": "0.352 +0.041 -0.018", "w0": "-0.48 +0.35 -0.17",
            "wa": "< -1.34"},
    "BAO + Pantheon+": {"Omega_m": "0.298 +0.025 -0.011",
                        "w0": "-0.888 +0.055 -0.064", "wa": "-0.17 +0.46 -0.46"},
}
H0 = 68.0                                   # only sets the radiation density
OMEGA_NU = 0.06 / 93.14 / (H0 / 100.0)**2   # included in Omega_m by DESI


def E(z, light, light0, Omega_m, w0, wa):
    """H(z)/H0 of theory_models/w0waCDM.py, for arrays of parameters."""
    f = (1 + z)**(3 * (1 + w0 + wa)) * np.exp(-3 * wa * z / (1 + z))
    return np.sqrt(Omega_m * (1 + z)**3 + light + (1 - Omega_m - light0) * f)


def posterior(bao, Omega_m, w0, wa):
    """Posterior density at every point of the grid Omega_m x w0 x wa."""
    z, row = np.unique(bao.z, return_inverse=True)
    x, w   = np.polynomial.legendre.leggauss(20)
    log_z  = np.log1p(z)[:, None]
    nodes  = np.expm1(log_z * (x + 1.0) / 2.0)
    w      = w * log_z / 2.0 * (1.0 + nodes)
    light_nodes, light0 = light_species(nodes, {"H0": H0})
    light_z = light_species(z, {"H0": H0})[0]

    W0, WA = np.meshgrid(w0, wa, indexing="ij")

    P = np.zeros((len(Omega_m),) + W0.shape)
    t = np.linspace(-6.0, 6.0, 49)
    for i, Om in enumerate(Omega_m - OMEGA_NU):
        with np.errstate(all="ignore"):
            DM = np.sum(w / E(nodes, light_nodes, light0, Om, W0[..., None, None],
                              WA[..., None, None]), axis=-1)
            DH = 1.0 / E(z, light_z, light0, Om, W0[..., None], WA[..., None])
            DV = (z * DM**2 * DH)**(1.0 / 3.0)
            v  = np.stack([DV, DM, DH], axis=-2)[..., bao._which, row]
            # chi2 is a parabola in A = c / (100 h r_d); a uniform prior on
            # h r_d is dA / A^2
            vv   = np.einsum("...i,ij,...j", v, bao.invcov, v)
            vd   = v @ bao.invcov @ bao.data
            chi2 = bao.data @ bao.invcov @ bao.data - vd**2 / vv
            s    = 1.0 / np.sqrt(vv)
            A    = (vd / vv)[..., None] + s[..., None] * t
            area = s * np.sum(np.where(A > 0, np.exp(-t**2 / 2) / A**2, 0.0), axis=-1)
            p    = np.exp(-0.5 * (chi2 - 5.0)) * area
        P[i] = np.where((W0 + WA < 0.0) & np.isfinite(p), p, 0.0)
    return P


def supernova_chi2(sne, Omega_m, w0, wa):
    """chi2 of Pantheon+ at every point of the grid, at the best M_B."""
    x, w   = np.polynomial.legendre.leggauss(10)
    z      = sne._compressed.z
    log_z  = np.log1p(z)[:, None]
    nodes  = np.expm1(log_z * (x + 1.0) / 2.0)
    w      = w * log_z / 2.0 * (1.0 + nodes)
    light, light0 = light_species(nodes, {"H0": H0})
    W0, WA = np.meshgrid(w0, wa, indexing="ij")

    # Residuals R (1, s, M_B), without the component along the offset M_B
    R    = sne._compressed.R
    unit = R[:, -1] / np.linalg.norm(R[:, -1])
    R    = R[:, :-1] - np.outer(unit, unit @ R[:, :-1])
    chi2 = np.zeros((len(Omega_m),) + W0.shape)
    for i, Om in enumerate(Omega_m - OMEGA_NU):
        with np.errstate(all="ignore"):
            DM = np.sum(w / E(nodes, light, light0, Om, W0[..., None, None],
                              WA[..., None, None]), axis=-1)
            s  = 5.0 * np.log10(DM / z)
        chi2[i] = np.sum((R[:, 0] + s @ R[:, 1:].T)**2, axis=-1)
    return np.where(np.isfinite(chi2), chi2, np.inf)


def trapezoid(P):
    """Weights of the trapezoidal rule: half at the edges."""
    for axis in range(P.ndim):
        w = np.ones(P.shape[axis])
        w[[0, -1]] = 0.5
        P = P * w.reshape([-1 if k == axis else 1 for k in range(P.ndim)])
    return P


def marginal(x, P, axis):
    """Mean, standard deviation and 68% upper limit of one parameter."""
    y    = P.sum(tuple(k for k in range(P.ndim) if k != axis))
    y    = y / y.sum()
    mean = np.sum(x * y)
    return mean, np.sqrt(np.sum((x - mean)**2 * y)), np.interp(
        0.68, np.cumsum(y) - y / 2.0, x)


def grid(n=1, supernovae=False):
    """{parameter: (mean, standard deviation, 68% upper limit)}."""
    data = os.path.join(ROOT, "data")
    if supernovae:
        axes = {"Omega_m": np.linspace(0.02, 0.45, 43 * n + 1),
                "w0":      np.linspace(-1.2, -0.55, 26 * n + 1),
                "wa":      np.linspace(-3.0, 1.2, 42 * n + 1)}
    else:
        axes = {"Omega_m": np.linspace(0.01, 0.61, 60 * n + 1),
                "w0":      np.linspace(-3.0, 1.0, 80 * n + 1),
                "wa":      np.linspace(-3.0, 2.0, 50 * n + 1)}
    P = posterior(DESIBAOLikelihood("DR2", data), *axes.values())
    if supernovae:
        chi2 = supernova_chi2(PantheonPlusLikelihood(data), *axes.values())
        P    = P * np.exp(-0.5 * (chi2 - chi2.min()))
    P = trapezoid(P)
    return {k: marginal(x, P, i) for i, (k, x) in enumerate(axes.items())}


if __name__ == "__main__":
    for data, published in PUBLISHED.items():
        print(f"  {data:<17} {'DESI DR2':<22} {'grid: mean':>10} {'std':>7} {'68% <':>7}")
        for k, (mean, std, limit) in grid(2, "Pantheon+" in data).items():
            print(f"  {k:<17} {published[k]:<22} {mean:10.3f} {std:7.3f} {limit:7.2f}")
        print()
