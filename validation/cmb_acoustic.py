"""
The acoustic priors of the CMB with DESI DR2 BAO, integrated on a grid instead
of sampled, against arXiv:2611.33334 (w0waCDM). The same is done for the sum of
the neutrino masses, as a reference for the runs of
configs/examples/cmb_pr4_act_spt.yaml.

    python validation/cmb_acoustic.py        # ~10 s

Priors of the paper: uniform in theta*, omega_b, omega_c, w0 and wa, with
w0 + wa < 0. The error of theta* (0.02%) is negligible for BAO: H0 follows from
theta*, and the grid covers omega_b, omega_bc and the parameters of the model.
"""

import contextlib
import io
import os
import sys

import numpy as np
from scipy.interpolate import CubicSpline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from likelihoods.BAO_DESI import DESIBAOLikelihood
from likelihoods.CMB_acoustic import CMBAcousticLikelihood
from SERTAO.cosmology import GenericCosmology
from SERTAO.neutrinos import light_species

DATA = os.path.join(ROOT, "data")
C    = 2997.92458                                     # c / (100 km/s/Mpc)

# arXiv:2611.33334, Section VI: PR4 + ACT DR6 + SPT-3G D1 with DESI DR2
PUBLISHED = {"w0": (-0.491, 0.208, 0.242), "wa": (-1.465, 0.561, 0.721)}


def light(z, sum_m, masses):
    """Photons and neutrinos: Omega h^2 at z and today."""
    return light_species(z, {"H0": 100.0, "sum_m": sum_m, "nu_masses": masses})


def comoving_distances(z, w_bc, h, w0, wa, sum_m, masses, n):
    """D_M(z) in Mpc, for arrays h, w0, wa. Flat universe."""
    x, w  = np.polynomial.legendre.leggauss(n)
    log_z = np.log1p(z)[:, None]
    nodes = np.expm1(log_z * (x + 1.0) / 2.0)
    w     = w * log_z / 2.0 * (1.0 + nodes)
    return C * np.sum(w / E(nodes, w_bc, h[..., None, None], w0[..., None, None],
                            wa[..., None, None], sum_m, masses), axis=-1)


def E(z, w_bc, h, w0, wa, sum_m, masses):
    """H(z) in units of 100 km/s/Mpc."""
    l, l0 = light(z, sum_m, masses)
    f     = np.exp(3 * (1 + w0 + wa) * np.log1p(z) - 3 * wa * z / (1 + z))
    return np.sqrt(w_bc * (1 + z)**3 + l + (h**2 - w_bc - l0) * f)


def early_universe(w_b, w_bc, sum_m, masses):
    """z*, r_s(z*) and r_d, where dark energy is negligible."""
    def H(z):
        return 100.0 * np.sqrt(w_bc * (1 + z)**3 + light(z, sum_m, masses)[0])
    c = GenericCosmology(H, H0=100.0, Omega_m=w_bc, Omega_b=w_b)
    z = c.decoupling_redshift()
    return z, c.sound_horizon(z), c.rd_sound_horizon()


def posterior(cmb, bao, w0, wa, sum_m=0.06, masses="single", n_bc=9, n_b=3):
    """
    -> (density, h), both with the shape of w0, for the broadcast arrays w0, wa.
    Integrated over omega_b and omega_bc, h is the posterior mean.
    """
    w0, wa = np.broadcast_arrays(w0, wa)
    z, row = np.unique(bao.z, return_inverse=True)
    # omega_bc on a uniform grid; omega_b and theta* follow the prior
    cov  = cmb.cov[1:, 1:]
    s_bc = np.sqrt(cov[1, 1])
    s_b  = np.sqrt(cov[0, 0] - cov[0, 1]**2 / cov[1, 1])
    t_b, p_b = np.polynomial.hermite_e.hermegauss(n_b)
    P, Ph = np.zeros(w0.shape), np.zeros(w0.shape)
    for t in np.linspace(-4.0, 4.0, n_bc):
        for u, p in zip(t_b, p_b):
            w_bc  = cmb.data[2] + t * s_bc
            w_b   = cmb.data[1] + cov[0, 1] / cov[1, 1] * t * s_bc + u * s_b
            theta = cmb.data[0] + cmb.cov[0, 1:] @ np.linalg.solve(
                cov, [w_b - cmb.data[1], w_bc - cmb.data[2]])
            z_star, r_star, r_d = early_universe(w_b, w_bc, sum_m, masses)
            target = r_star / theta
            with np.errstate(all="ignore"):
                # Secant method for h
                D  = lambda h: comoving_distances(np.array([z_star]), w_bc, h, w0, wa,
                                                  sum_m, masses, 48)[..., 0]
                h0, h1 = np.full(w0.shape, 0.66), np.full(w0.shape, 0.68)
                f0, f1 = D(h0) / target - 1.0, D(h1) / target - 1.0
                for _ in range(6):
                    step = np.where(f1 == f0, 0.0, f1 * (h1 - h0) / (f1 - f0))
                    h0, f0 = h1, f1
                    h1 = np.clip(h1 - step, 0.4, 1.2)
                    f1 = D(h1) / target - 1.0
                DM = comoving_distances(z, w_bc, h1, w0, wa, sum_m, masses, 16)
                DH = C / E(z, w_bc, h1[..., None], w0[..., None], wa[..., None],
                           sum_m, masses)
                DV = (z * DM**2 * DH)**(1.0 / 3.0)
                d  = np.stack([DV, DM, DH], axis=-2)[..., bao._which, row] / r_d - bao.data
                L  = np.exp(-0.5 * (np.einsum("...i,ij,...j", d, bao.invcov, d) + t**2)) * p
            L   = np.where(np.isfinite(L) & (np.abs(f1) < 1e-6) & (w0 + wa < 0.0), L, 0.0)
            P  += L
            Ph += L * h1
    return P, Ph / np.where(P > 0, P, 1.0)


def dark_energy(name, n=1):
    """GetDist samples of w0 and wa: the points of the grid with their weights."""
    from getdist import MCSamples
    W0, WA = np.meshgrid(np.linspace(-1.6, 0.9, 50 * n + 1),
                         np.linspace(-3.0, 2.0, 50 * n + 1), indexing="ij")
    P, h = posterior(CMBAcousticLikelihood(name, DATA), DESIBAOLikelihood("DR2", DATA),
                     W0, WA)
    P[:, [0, -1]] *= 0.5                              # trapezoidal rule
    keep = P > 1e-10 * P.max()
    with contextlib.redirect_stdout(io.StringIO()):
        return MCSamples(samples=np.array([W0[keep], WA[keep], 100 * h[keep]]).T,
                         weights=P[keep], names=["w0", "wa", "H0"],
                         ranges={"wa": (-3.0, 2.0)}, sampler="nested")


def neutrino_mass(name, masses="degenerate"):
    """95% upper limit on sum(m_nu) in LCDM, uniform prior sum(m_nu) > 0."""
    cmb, bao = CMBAcousticLikelihood(name, DATA), DESIBAOLikelihood("DR2", DATA)
    m = np.linspace(0.0, 0.40, 17)
    P = [posterior(cmb, bao, np.array([-1.0]), np.array([0.0]), x, masses)[0][0]
         for x in m]
    F = CubicSpline(m, P).antiderivative()
    x = np.linspace(m[0], m[-1], 2001)
    return np.interp(0.95, F(x) / F(x[-1]), x)


if __name__ == "__main__":
    for name in ("CMB_PR4_ACT_SPT", "CMB_PR4"):
        s     = dark_energy(name)
        stats = s.getMargeStats()
        print(f"\n{name} + BAO_DESI_DR2, w0waCDM")
        for k in ("w0", "wa", "H0"):
            q, line = stats.parWithName(k), ""
            lim     = q.limits[0]
            if name == "CMB_PR4_ACT_SPT" and k in PUBLISHED:
                mean, up, down = PUBLISHED[k]
                line = (f"   published {mean} +{up} -{down}"
                        f"   ({(q.mean - mean) / (0.5 * (up + down)):+.2f} sigma)")
            print(f"  {k:<3} {q.mean:7.3f} +{lim.upper - q.mean:.3f} "
                  f"-{q.mean - lim.lower:.3f}{line}")
        print(f"{name} + BAO_DESI_DR2, LCDM: sum(m_nu) < {neutrino_mass(name):.3f} eV (95%)")
