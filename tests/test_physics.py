"""
Physics validation for SERTAO.

Unlike test_likelihoods.py (finite values, sensitivity), every test here
compares SERTAO against an independent reference: direct numerical
integration, an exact ODE, CLASS (skipped if not installed) or published
results.

Run
---
    python tests/test_physics.py
    python -m pytest tests/test_physics.py
"""

import os
import pickle
import sys
import warnings

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, ROOT)

PLANCK = {"H0": 67.36, "Omega_cdm": 0.12 / 0.6736**2,
          "Omega_b": 0.02237 / 0.6736**2}


class Skip(Exception):
    pass


def _need_class():
    """The Class of classy; skips the test if it is not installed."""
    try:
        from classy import Class
    except ImportError:
        if "pytest" in sys.modules:
            import pytest
            pytest.skip("classy not installed")
        raise Skip("classy not installed")
    return Class


def _class(**extra):
    """CLASS with the Planck baseline; `extra` overrides or adds parameters."""
    c = _need_class()()
    c.set({"h": 0.6736, "omega_b": 0.02237, "omega_cdm": 0.12, **extra})
    c.compute()
    return c


def _raises(exc, fn, *args, **kw):
    try:
        fn(*args, **kw)
    except exc:
        return
    raise AssertionError(f"{exc.__name__} not raised")


def _cosmo(model, p, **kw):
    from SERTAO.cosmology import GenericCosmology
    return GenericCosmology(lambda z: model.H_model(z, p), H0=p["H0"],
                            Omega_m=p["Omega_cdm"] + p["Omega_b"],
                            Omega_b=p["Omega_b"], **kw)


# ================================================================
# 1. Neutrinos: Fermi-Dirac phase space
# ================================================================

def _exact_rho(y):
    f = lambda x: x**2 * np.sqrt(x**2 + y**2) / (np.exp(x) + 1)
    return sum(quad(f, a, b, epsabs=0, epsrel=1e-12, limit=400)[0]
               for a, b in ((0, 1), (1, 10), (10, 80)))


def _exact_p(y):
    f = lambda x: x**4 / np.sqrt(x**2 + y**2) / (np.exp(x) + 1) / 3
    return sum(quad(f, a, b, epsabs=0, epsrel=1e-12, limit=400)[0]
               for a, b in ((0, 1), (1, 10), (10, 80)))


# Spans both asymptotic regimes and both matching points
_Y = np.concatenate([np.logspace(-5, 6, 45),
                     [0.0099, 0.0101, 99.0, 101.0]])


def test_nu_energy_density_matches_direct_integration():
    from SERTAO.neutrinos import fermi_dirac_rho
    ref = np.array([_exact_rho(y) for y in _Y])
    assert np.max(np.abs(fermi_dirac_rho(_Y) / ref - 1)) < 1e-7


def test_nu_pressure_matches_direct_integration():
    from SERTAO.neutrinos import fermi_dirac_p
    ref = np.array([_exact_p(y) for y in _Y])
    assert np.max(np.abs(fermi_dirac_p(_Y) / ref - 1)) < 1e-6


def test_nu_massless_limit_is_radiation():
    from SERTAO.neutrinos import Neutrinos, OMEGA_GAMMA_H2
    nu = Neutrinos((0.0, 0.0, 0.0), N_eff=3.044)
    z = np.array([0.0, 1.0, 1090.0, 1e6])
    ref = 7 / 8 * (4 / 11)**(4 / 3) * 3.044 * OMEGA_GAMMA_H2 * (1 + z)**4
    assert np.allclose(nu.omega_nu(z), ref, rtol=1e-12)
    assert np.allclose(nu.w(z), 1 / 3, rtol=1e-12)


def test_nu_early_time_limit_gives_neff():
    """Massive neutrinos must be N_eff massless species at early times."""
    from SERTAO.neutrinos import Neutrinos
    for N in (2.0, 3.044, 4.5):
        m = Neutrinos((0.1, 0.1, 0.1), N_eff=N)
        r = Neutrinos((0.0, 0.0, 0.0), N_eff=N)
        assert abs(m.omega_nu(1e7) / r.omega_nu(1e7) - 1) < 1e-6


def test_nu_late_time_limit_is_matter():
    from SERTAO.neutrinos import Neutrinos
    nu = Neutrinos((0.2, 0.2, 0.2))
    assert abs(nu.omega_nu0 / (0.6 / 93.04) - 1) < 2e-3
    assert nu.w(0.0) < 1e-4
    assert abs(nu.omega_nu(1.0) / nu.omega_nu0 / 8 - 1) < 1e-4


def test_nu_energy_conservation():
    """d ln rho / d ln(1+z) = 3 (1 + w) at all epochs."""
    from SERTAO.neutrinos import Neutrinos
    nu = Neutrinos((0.0, 0.009, 0.05))
    lx = np.linspace(0, np.log(1e6), 400)
    h = 1e-3
    slope = (np.log(nu.omega_nu(np.exp(lx + h) - 1))
             - np.log(nu.omega_nu(np.exp(lx - h) - 1))) / (2 * h)
    assert np.max(np.abs(slope - 3 * (1 + nu.w(np.exp(lx) - 1)))) < 1e-5


def test_nu_density_matches_class():
    from SERTAO.neutrinos import Neutrinos, T_NU_RATIO
    for masses in ((0.02, 0.02, 0.02), (0.06, 0.0, 0.0), (0.2, 0.2, 0.2)):
        massive = [m for m in masses if m > 0]
        T = T_NU_RATIO * (3.044 / 3)**0.25
        n_ur = (3 - len(massive)) * 3.044 / 3
        c = _class(N_ur=n_ur, N_ncdm=len(massive),
                   m_ncdm=",".join(map(str, massive)),
                   T_ncdm=",".join([str(T)] * len(massive)),
                   tol_ncdm_bg=1e-8)
        bg = c.get_background()
        nu = Neutrinos(masses, N_eff=3.044)
        z = bg["z"]
        rho = sum(bg[f"(.)rho_ncdm[{i}]"] for i in range(len(massive)))
        rho = rho + bg.get("(.)rho_ur", 0.0)
        sel = z < 1e6
        ref = (rho / bg["(.)rho_crit"][-1] * 0.6736**2)[sel]
        assert np.max(np.abs(nu.omega_nu(z[sel]) / ref - 1)) < 1e-4, masses


def test_nu_mass_configurations_preserve_the_sum():
    from SERTAO.neutrinos import neutrino_masses
    for cfg in ("degenerate", "single", "normal", "inverted"):
        for s in (0.12, 0.3, 0.6):
            m = neutrino_masses(s, cfg)
            assert len(m) == 3 and abs(sum(m) - s) < 1e-10, (cfg, s, m)


def test_nu_hierarchies_reproduce_oscillation_splittings():
    from SERTAO.neutrinos import neutrino_masses, DM2_21, DM2_31_NO, DM2_32_IO
    m1, m2, m3 = neutrino_masses(0.15, "normal")
    assert np.allclose([m2**2 - m1**2, m3**2 - m1**2], [DM2_21, DM2_31_NO], rtol=1e-8)
    m1, m2, m3 = neutrino_masses(0.15, "inverted")
    assert np.allclose([m2**2 - m1**2, m3**2 - m2**2], [DM2_21, DM2_32_IO], rtol=1e-8)


def test_nu_rejects_unphysical_input():
    from SERTAO.neutrinos import neutrino_masses, Neutrinos
    _raises(ValueError, neutrino_masses, 0.05, "normal")     # below NO minimum
    _raises(ValueError, neutrino_masses, 0.09, "inverted")   # below IO minimum
    _raises(ValueError, neutrino_masses, -0.1, "degenerate")
    _raises(ValueError, neutrino_masses, 0.1, "unknown")
    _raises(ValueError, Neutrinos, (0.02,) * 3, N_eff=0.0)


# ================================================================
# 2. Background: every standard model carries neutrinos
# ================================================================

def test_models_H_matches_class():
    from theory_models import LCDM, wCDM, w0waCDM, LCDM_neutrinos
    from SERTAO.neutrinos import T_NU_RATIO
    base = dict(N_ur=2 * 3.044 / 3, N_ncdm=1, m_ncdm=0.06,
                T_ncdm=T_NU_RATIO * (3.044 / 3)**0.25, tol_ncdm_bg=1e-8)
    fld = dict(base, Omega_Lambda=0, use_ppf="yes")
    deg = dict(base, N_ur=0, m_ncdm=0.02, deg_ncdm=3)
    cases = [(LCDM, {}, base), (LCDM_neutrinos, {"sum_m": 0.06, "nu_masses": "degenerate"}, deg),
             (wCDM, {"w0": -0.8}, dict(fld, w0_fld=-0.8, wa_fld=0)),
             (w0waCDM, {"w0": -0.75, "wa": -0.9},
              dict(fld, w0_fld=-0.75, wa_fld=-0.9))]
    z = np.array([0.0, 0.3, 1.0, 2.33, 10.0, 100.0, 1090.0])
    for model, extra, cl in cases:
        c = _class(**cl)
        H = np.array([c.Hubble(zi) for zi in z]) * 299792.458
        got = model.H_model(z, {**PLANCK, **extra})
        assert np.max(np.abs(got / H - 1)) < 1e-4, model.__name__
        scalar = [model.H_model(zi, {**PLANCK, **extra}) for zi in z]
        assert np.allclose(scalar, got, rtol=1e-12), model.__name__


def test_models_are_flat():
    from theory_models import LCDM, wCDM, w0waCDM, LCDM_neutrinos
    p = {**PLANCK, "w0": -0.7, "wa": -1.0, "sum_m": 0.4, "Neff": 3.5}
    for m in (LCDM, wCDM, w0waCDM, LCDM_neutrinos):
        assert abs(m.H_model(0.0, p) / p["H0"] - 1) < 1e-12, m.__name__


def test_models_pickle():
    """dynesty checkpoints pickle H_model."""
    from theory_models import LCDM, LCDM_neutrinos
    p = {**PLANCK, "sum_m": 0.1}
    for m in (LCDM, LCDM_neutrinos):
        f = pickle.loads(pickle.dumps(m.H_model))
        assert f(1.0, p) == m.H_model(1.0, p)


def test_distance_grid_handles_scalar_only_H():
    """README-style models using max(H2, 0.0) only accept scalar z."""
    from SERTAO.cosmology import GenericCosmology
    scalar = lambda z: 70 * np.sqrt(max(0.3 * (1 + z)**3 + 0.7, 0.0))
    vector = lambda z: 70 * np.sqrt(0.3 * (1 + z)**3 + 0.7)
    a, b = (GenericCosmology(H, 70, 0.3) for H in (scalar, vector))
    for z in (0.5, 2.33, 1090.0):
        assert abs(a.DM(z) / b.DM(z) - 1) < 1e-13


def test_engine_fixed_neutrino_parameters_reach_H_and_rd():
    """Fixed parameters must reach H_model and r_d through the engine."""
    from SERTAO.engine import LikelihoodEngine
    from theory_models import LCDM
    pr = {k: (0, 1) for k in PLANCK}
    th = list(PLANCK.values())
    ref = LikelihoodEngine(["BAO_DESI_DR2"], DATA).log_likelihood(th, pr, LCDM.H_model)
    for fixed in ({"Neff": 4.0}, {"sum_m": 0.5}):
        e = LikelihoodEngine(["BAO_DESI_DR2"], DATA, fixed_params=fixed)
        assert abs(e.log_likelihood(th, pr, LCDM.H_model) - ref) > 0.1, fixed


# ================================================================
# 3. CMB
# ================================================================

def test_cmb_distance_matches_class():
    from theory_models import LCDM
    c = _class(N_ur=2.0328, N_ncdm=1, m_ncdm=0.06)
    ref = c.angular_distance(1090.0) * 1091.0
    assert abs(_cosmo(LCDM, PLANCK).DM(1090.0) / ref - 1) < 2e-4


def test_cmb_planck_cosmology_fits_compressed_cmb():
    """Planck 2018 best fit must be a good fit (3 data points)."""
    from SERTAO.engine import LikelihoodEngine
    from theory_models import LCDM, wCDM, w0waCDM, LCDM_neutrinos
    e = LikelihoodEngine(["CMB θ*"], DATA)
    for m, extra in ((LCDM, {}), (wCDM, {"w0": -1.0}),
                     (w0waCDM, {"w0": -1.0, "wa": 0.0}),
                     (LCDM_neutrinos, {"sum_m": 0.06})):
        e.clear_cache()
        p = {**PLANCK, **extra}
        chi2 = -2 * e.log_likelihood(list(p.values()), {k: 0 for k in p}, m.H_model)
        assert chi2 < 6.0, (m.__name__, chi2)


def test_sound_horizon_matches_class():
    """r_s(z*) must follow the cosmology, radiation and dark energy."""
    from SERTAO.cosmology import GenericCosmology
    from SERTAO.neutrinos import T_NU_RATIO
    from theory_models import w0waCDM
    for wb, wc, Neff, w0, wa in ((0.02237, 0.12, 3.044, -1.0, 0.0),
                                 (0.02237, 0.13, 3.044, -1.0, 0.0),
                                 (0.02237, 0.11, 3.044, -1.0, 0.0),
                                 (0.02600, 0.12, 3.044, -1.0, 0.0),
                                 (0.02237, 0.12, 4.000, -1.0, 0.0),
                                 (0.02237, 0.12, 3.044, -0.6, -1.2)):
        c = _class(omega_b=wb, omega_cdm=wc, N_ur=2 * Neff / 3, N_ncdm=1,
                   m_ncdm=0.06, T_ncdm=T_NU_RATIO * (Neff / 3)**0.25,
                   Omega_Lambda=0, w0_fld=w0, wa_fld=wa, use_ppf="yes")
        b = c.get_background()
        ref = np.interp(1090.0, b["z"][::-1], b["comov.snd.hrz."][::-1])
        q = {"H0": 67.36, "Omega_cdm": wc / 0.6736**2, "Omega_b": wb / 0.6736**2,
             "Neff": Neff, "w0": w0, "wa": wa}
        got = _cosmo(w0waCDM, q).sound_horizon(1090.0)
        assert abs(got / ref - 1) < 1e-4, (wb, wc, Neff, w0, wa, got, ref)
        scalar = GenericCosmology(lambda z: float(w0waCDM.H_model(float(z), q)),
                                  67.36, 0.3, Omega_b=wb / 0.6736**2)
        assert abs(scalar.sound_horizon(1090.0) / got - 1) < 1e-12


def test_drag_sound_horizon_matches_class():
    """r_d from CLASS 3.4.1 (thermodynamics rs_d, one massive neutrino).
    The last three have dark energy in the early universe, up to 6% of H^2."""
    from theory_models import w0waCDM
    planck = (0.02237, 0.14237, 3.044, 0.6736, 0.06)
    for (wb, wm, Neff, h, sum_m), w0, wa, ref, tol in (
            (planck, -1.0, 0.0, 147.107, 3e-5),
            ((0.022440, 0.143159, 3.044, 0.8642, 0.06), -1.0, 0.0, 146.840, 3e-5),
            ((0.021602, 0.149458, 3.044, 0.6210, 0.06), -1.0, 0.0, 145.917, 3e-5),
            ((0.008158, 0.038664, 2.9915, 0.5276, 0.06), -1.0, 0.0, 212.688, 6e-4),
            ((0.032009, 0.281785, 4.4463, 0.6918, 0.06), -1.0, 0.0, 111.376, 6e-4),
            ((0.022149, 0.140630, 2.5295, 0.6755, 0.30), -1.0, 0.0, 150.295, 6e-4),
            ((0.010954, 0.369486, 3.6219, 0.7444, 0.30), -1.0, 0.0, 116.686, 6e-4),
            (planck, -0.9, 0.80, 146.371, 3e-5),
            (planck, -1.0, 0.90, 146.560, 3e-5),
            (planck, -0.8, 0.75, 144.476, 3e-5)):
        q = {"H0": 100 * h, "Omega_cdm": (wm - wb) / h**2, "Omega_b": wb / h**2,
             "Neff": Neff, "sum_m": sum_m, "w0": w0, "wa": wa}
        got = _cosmo(w0waCDM, q).rd_sound_horizon()
        assert abs(got / ref - 1) < tol, (wb, wm, Neff, w0, wa, got, ref)


def test_sound_horizon_requires_radiation():
    """Without photons and neutrinos in H(z), r_s would be silently wrong."""
    from SERTAO.cosmology import GenericCosmology
    from SERTAO.neutrinos import OMEGA_GAMMA_H2
    for photons in (0.0, OMEGA_GAMMA_H2 / 0.49):
        c = GenericCosmology(lambda z: 70 * np.sqrt(0.3 * (1 + z)**3 + 0.7
                                                    + photons * (1 + z)**4), 70, 0.3)
        for f in (c.rd_sound_horizon, lambda: c.sound_horizon(1090.0)):
            try:
                f()
            except ValueError as e:
                assert "radiation" in str(e)
            else:
                raise AssertionError(photons)
    nan = GenericCosmology(lambda z: np.full(np.shape(z), np.nan), 70, 0.3)
    assert np.isnan(nan.rd_sound_horizon())             # rejected by the engine


def test_cmb_lcdm_constraints_match_planck():
    """Planck 2018 (TT,TE,EE+lowE+lensing): H0 = 67.36 +- 0.54,
    Omega_m = 0.3153 +- 0.0073."""
    from likelihoods.CMBTheta import CMBThetaLikelihood
    from theory_models import LCDM
    cmb = CMBThetaLikelihood()

    def chi2(t):
        p = {"H0": t[0], "Omega_b": t[2] / (t[0] / 100)**2}
        p["Omega_cdm"] = t[1] - p["Omega_b"] - 0.06 / 93.14 / (t[0] / 100)**2
        return cmb.loglike(_cosmo(LCDM, p, omega_nu=0.06 / 93.14))[1]

    r = minimize(chi2, [67.3, 0.315, 0.0224], method="Nelder-Mead",
                 options=dict(xatol=1e-7, fatol=1e-8, maxiter=4000))
    s = np.array([0.05, 5e-4, 2e-5]); E = np.diag(s)
    F = np.array([[(chi2(r.x + E[i] + E[j]) - chi2(r.x + E[i] - E[j])
                    - chi2(r.x - E[i] + E[j]) + chi2(r.x - E[i] - E[j]))
                   / (8 * s[i] * s[j]) for j in range(3)] for i in range(3)])
    err = np.sqrt(np.diag(np.linalg.inv(F)))
    assert abs(r.x[0] - 67.36) < 0.27 and abs(r.x[1] - 0.3153) < 0.0037, r.x
    assert abs(err[0] / 0.54 - 1) < 0.15 and abs(err[1] / 0.0073 - 1) < 0.15, err


def test_hybrid_default_background_has_radiation():
    _need_class()
    from SERTAO.hybrid_cosmology import HybridCosmology
    from likelihoods.CMBTheta import CMBThetaLikelihood
    from theory_models import LCDM
    p = {k: PLANCK[k] for k in ("H0", "Omega_b", "Omega_cdm")}
    c = HybridCosmology(**p, sigma8=0.81)
    z = np.array([0.0, 1.0, 1090.0])
    assert np.allclose(c.H(z), LCDM.H_model(z, p), rtol=1e-12)
    assert CMBThetaLikelihood().loglike(c)[1] < 6.0


# theta* = r_s(z*) / D_M(z*) of CLASS 3.4.1, without reionization, as in the
# acoustic priors: (omega_b, omega_bc, Neff, h, sum_m), Omega_k, w0, wa
THETA_STAR = (
    ((0.022461, 0.140588, 3.0440, 0.6800, 0.06), 0.0, -1.0, 0.0, 1089.6018, 1.0409315e-2),
    ((0.021475, 0.148973, 3.0440, 0.5307, 0.06), 0.0, -1.0, 0.0, 1091.8122, 1.0063619e-2),
    ((0.023253, 0.133870, 3.0440, 0.6353, 0.06), 0.0, -1.0, 0.0, 1087.9368, 1.0172227e-2),
    ((0.022346, 0.141708, 2.9121, 0.8786, 0.60), 0.0, -1.0, 0.0, 1090.0091, 1.1160967e-2),
    ((0.022408, 0.141672, 2.4024, 0.6623, 0.30), 0.0, -1.0, 0.0, 1089.1862, 1.0655880e-2),
    ((0.022381, 0.141765, 4.1244, 0.7317, 0.06), 0.0, -1.0, 0.0, 1090.9028, 1.0213922e-2),
    ((0.022440, 0.141000, 3.0440, 0.6800, 0.06), 0.02, -1.0, 0.0, 1089.6697, 1.0129813e-2),
    ((0.022440, 0.141000, 3.0440, 0.6800, 0.06), 0.0, -0.5, -1.5, 1089.6687, 1.0515666e-2),
)


def _theta_star_cosmo(point, Omega_k, w0, wa):
    from theory_models import w0waCDM
    wb, wbc, Neff, h, sum_m = point
    q = {"H0": 100 * h, "Omega_cdm": (wbc - wb) / h**2, "Omega_b": wb / h**2,
         "Neff": Neff, "sum_m": sum_m, "Omega_k": Omega_k, "w0": w0, "wa": wa}
    return _cosmo(w0waCDM, q, Omega_k=Omega_k, Neff=Neff, omega_nu=sum_m / 93.14), q


def test_acoustic_angle_matches_class():
    """The error in theta* must be small compared with the CMB error, 2.0e-4."""
    for *x, z_star, theta_star in THETA_STAR:
        c, _ = _theta_star_cosmo(*x)
        assert abs(c.decoupling_redshift() - z_star) < 0.06, (x, c.decoupling_redshift())
        assert abs(c.theta_star() / theta_star - 1) < 0.15 * 2.0e-4, (x, c.theta_star())


def test_cmb_acoustic_priors_are_the_published_ones():
    """Table of arXiv:2611.33334: 100 theta*, omega_b and omega_bc."""
    from likelihoods.CMB_acoustic import CMBAcousticLikelihood
    for name, mean, sigma in (
            ("CMB_PR4_ACT_SPT", (1.04100, 0.022440, 0.1410), (0.00021, 0.000099, 0.0011)),
            ("CMB_PR4",         (1.04107, 0.022263, 0.1412), (0.00026, 0.000158, 0.0013))):
        lik = CMBAcousticLikelihood(name, DATA)
        unit = np.array([100.0, 1.0, 1.0])
        assert np.allclose(lik.data * unit, mean, rtol=0, atol=(6e-6, 6e-7, 6e-5)), name
        assert np.allclose(np.sqrt(np.diag(lik.cov)) * unit, sigma, rtol=0.04), name
        assert np.allclose(lik.cov, lik.cov.T) and np.all(np.linalg.eigvalsh(lik.cov) > 0)


def test_cmb_acoustic_chi2_matches_class():
    """chi2 with theta* of CLASS, through the engine and with free neutrinos."""
    from SERTAO.engine import LikelihoodEngine
    from likelihoods.CMB_acoustic import CMBAcousticLikelihood
    from theory_models import w0waCDM
    for name in ("CMB_PR4_ACT_SPT", "CMB_PR4"):
        lik    = CMBAcousticLikelihood(name, DATA)
        engine = LikelihoodEngine([name], DATA)
        for *x, _, theta_star in THETA_STAR:
            c, q = _theta_star_cosmo(*x)
            d    = np.array([theta_star, x[0][0], x[0][1]]) - lik.data
            ref  = d @ np.linalg.solve(lik.cov, d)
            # 0.15 sigma in theta*, propagated to chi2
            tol  = 0.6 * np.sqrt(ref) + 0.1
            assert abs(lik.loglike(c)[1] - ref) < tol, (name, x, lik.loglike(c)[1], ref)
            lnL = engine.log_likelihood(list(q.values()), {k: 0 for k in q}, w0waCDM.H_model)
            assert np.isclose(-2 * lnL, lik.loglike(c)[1], rtol=1e-10)


def test_cmb_datasets_cannot_be_combined():
    """All of them contain the Planck spectra."""
    from itertools import combinations
    from SERTAO.engine import LikelihoodEngine as E
    for pair in combinations(("CMB θ*", "CMB_PR4", "CMB_PR4_ACT_SPT"), 2):
        try:
            E(["CC", *pair], DATA)
        except ValueError as exc:
            assert all(d in str(exc) for d in pair) and "Planck" in str(exc), str(exc)
        else:
            raise AssertionError(f"{pair} was accepted")


def _hybrid(H_of_z=None, **class_params):
    try:
        from SERTAO.hybrid_cosmology import HybridCosmology
    except ImportError:
        _class()                                   # skips the test
    return HybridCosmology(H_of_z, **{k: PLANCK[k] for k in PLANCK}, sigma8=0.81,
                           class_params={"P_k_max_1/Mpc": 5.0, "z_max_pk": 2.0,
                                         "output": "mPk,mTk", **class_params})


def test_hybrid_sigma_and_transfer_functions():
    c = _hybrid()
    R8 = 8.0 / c.h
    assert abs(c.sigma_R(R8) / 0.81 - 1) < 1e-4 and abs(c.sigma8_CLASS / 0.81 - 1) < 1e-4
    assert abs(c.sigma_R(R8, 1.0) / (0.81 * c.growth_factor(1.0)) - 1) < 5e-3
    M8 = 4 / 3 * np.pi * R8**3 * 2.77536627e11 * c.Omega_m * c.h**2
    assert abs(c.sigmaM(M8) / 0.81 - 1) < 1e-4

    # k in 1/Mpc, z respected: delta_m^2 follows P(k, z)
    T = [c.T_k(0.05, z)["d_m"] for z in (0.0, 1.0)]
    P = [c.Pk_linear(0.05, z) for z in (0.0, 1.0)]
    assert abs((T[1] / T[0])**2 / (P[1] / P[0]) - 1) < 1e-3
    k = np.array([0.01, 0.1])
    d = c.T_k(k)["d_m"]
    primordial = (k[1] / k[0])**(c.class_cosmo.n_s() - 4)
    assert abs((d[1] / d[0])**2 * primordial / np.divide(*c.Pk_linear(k)[::-1]) - 1) < 1e-2
    c.close_class()


def test_hybrid_warns_when_class_has_another_background():
    from theory_models import wCDM
    H = lambda z: wCDM.H_model(z, {**PLANCK, "w0": -0.8})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _hybrid(H).close_class()
    assert any("H(z)" in str(x.message) and "w0_fld" in str(x.message) for x in w), w
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _hybrid().close_class()
        c = _hybrid(H, Omega_Lambda=0, w0_fld=-0.8, wa_fld=0)
    assert abs(c.class_cosmo.Hubble(1.0) * 299792.458 / c.H(1.0) - 1) < 2e-3
    c.close_class()


# ================================================================
# 4. Growth
# ================================================================

def _exact_growth(H, Om, H0, z):
    """D'' + (2 + dlnH/dlna) D' = 3/2 Om(a) D with numerical dlnH/dlna."""
    lnH = lambda N: np.log(H(np.exp(-N) - 1))
    def rhs(N, y):
        d = (lnH(N + 1e-4) - lnH(N - 1e-4)) / 2e-4
        Oma = Om * np.exp(-3 * N) * (H0 / H(np.exp(-N) - 1))**2
        return [y[1], -(2 + d) * y[1] + 1.5 * Oma * y[0]]
    N0 = -np.log(101.0)
    zz = np.append(z, 0.0)
    s = solve_ivp(rhs, [N0, 0.0], [1.0, 1.0], dense_output=True,
                  method="DOP853", rtol=1e-9, atol=1e-12)
    D, dD = s.sol(-np.log(1 + zz))
    return D[:-1] / D[-1], dD[:-1] / D[:-1]


def test_growth_matches_exact_ode_for_any_w():
    from theory_models import wCDM, w0waCDM
    z = np.array([0.0, 0.3, 0.7, 1.5, 3.0])
    for m, extra in ((wCDM, {"w0": -1.0}), (wCDM, {"w0": -0.8}),
                     (wCDM, {"w0": -0.5}), (wCDM, {"w0": -1.5}),
                     (w0waCDM, {"w0": -0.75, "wa": -0.9}),
                     (w0waCDM, {"w0": -0.4, "wa": -1.8})):
        p = {**PLANCK, **extra}
        c = _cosmo(m, p, sigma8_0=1.0)
        D, f = _exact_growth(c.H, c.Omega_m, c.H0, z)
        assert np.max(np.abs(c.growth_factor(z) / D - 1)) < 2e-4, extra
        assert np.max(np.abs(c.growth_rate(z) / f - 1)) < 5e-4, extra


def test_growth_matches_analytic_solutions():
    """EdS: D = a, f = 1. Matter + curvature-like fluid (w = -1/3):
    the smooth-fluid ODE has a hypergeometric growing mode."""
    from scipy.special import hyp2f1
    from SERTAO.cosmology import GenericCosmology
    z = np.array([0.0, 0.5, 2.0, 5.0]); a = 1 / (1 + z)
    eds = GenericCosmology(lambda x: 70 * (1 + x)**1.5, 70, 1.0)
    assert np.allclose(eds.growth_factor(z), a, rtol=1e-6)
    assert np.allclose(eds.growth_rate(z), 1.0, rtol=1e-6)
    for w in (-1 / 3, -0.6, -1.0, -1.4):
        H = lambda x: 70 * np.sqrt(0.3 * (1 + x)**3 + 0.7 * (1 + x)**(3 * (1 + w)))
        g = lambda a: a * hyp2f1(-1 / (3 * w), (w - 1) / (2 * w),
                                 1 - 5 / (6 * w), -0.7 / 0.3 * a**(-3 * w))
        c = GenericCosmology(H, 70, 0.3)
        assert np.allclose(c.growth_factor(z), g(a) / g(1.0), rtol=1e-4), w


def test_growth_matches_class_wcdm():
    from theory_models import wCDM
    c = _class(N_ur=3.044, Omega_Lambda=0, w0_fld=-0.8, wa_fld=0, use_ppf="yes")
    p = {**PLANCK, "w0": -0.8, "sum_m": 0.0}
    s = _cosmo(wCDM, p)
    for z in (0.0, 0.5, 1.0):
        assert abs(s.growth_rate(z) / c.scale_independent_growth_factor_f(z) - 1) < 2e-3
        assert abs(s.growth_factor(z) / c.scale_independent_growth_factor(z) - 1) < 2e-3


def test_shapefit_is_unity_at_its_fiducial():
    from likelihoods.FS_DESI import FSDESILikelihood
    from theory_models import LCDM
    fs = FSDESILikelihood(DATA)
    t = fs.get_theory_vector(fs.fiducial_cosmology()).reshape(6, 4)
    assert np.allclose(t, [1, 1, 1, 0], atol=1e-10)
    # DESI fiducial distances quoted with the data (computed with CLASS)
    ref = np.array([8.06588767, 12.82624806, 16.45886836,
                    19.73458207, 24.43046922, 26.02780039])
    assert np.max(np.abs(fs._DV_fid / fs._RD_FID / ref - 1)) < 3e-3


def test_shapefit_alcock_paczynski_is_DH_over_DM():
    """q_ap = q_par/q_per = (DH/DM)/(DH/DM)_fid, as in desilike: it does not depend
    on H0 or r_d. Far from the fiducial, where a wrong ratio is not 1."""
    from likelihoods.FS_DESI import FSDESILikelihood
    from theory_models import LCDM

    fs  = FSDESILikelihood(DATA)
    fid = fs.fiducial_cosmology()
    z   = fs.z_eff

    def theory(H0, Omega_cdm):
        c = _cosmo(LCDM, {**PLANCK, "H0": H0, "Omega_cdm": Omega_cdm, "sigma8": 0.81})
        return c, fs.get_theory_vector(c).reshape(-1, 4)

    for H0, Omega_cdm in ((60.0, 0.20), (75.0, 0.26), (67.0, 0.35)):
        c, t = theory(H0, Omega_cdm)
        s    = c.rd_sound_horizon() / fid.rd_sound_horizon()
        par, per = c.DH(z) / fid.DH(z) / s, c.DM(z) / fid.DM(z) / s
        assert np.allclose(t[:, 0], (par * per**2)**(1/3), rtol=1e-6)
        assert np.allclose(t[:, 1], par / per, rtol=1e-6), (H0, Omega_cdm)
    assert np.allclose(theory(60.0, 0.25)[1][:, 1], theory(80.0, 0.25)[1][:, 1], rtol=2e-3)


def test_shapefit_distances_agree_with_the_bao_of_the_same_release():
    """The definitions of q_iso and q_ap are those of the data: the DM/r_d and DH/r_d
    of the DESI DR1 BAO, from the same galaxies, give the measured values."""
    from likelihoods.BAO_DESI import DESIBAOLikelihood
    from likelihoods.FS_DESI import FSDESILikelihood

    fs, bao = FSDESILikelihood(DATA), DESIBAOLikelihood("DR1", DATA)
    fid     = fs.fiducial_cosmology()
    rd      = fid.rd_sound_horizon()
    data, n = fs.data.reshape(-1, 4), 0
    for i, z in enumerate(fs.z_eff):
        near = {str(q): v for q, v, zb in zip(bao.quantity, bao.data, bao.z)
                if abs(zb - z) < 0.02}
        if "DM" not in near:
            continue
        ratio = (near["DH"] / near["DM"]) / (fid.DH(z) / fid.DM(z))
        iso   = ((near["DM"]**2 * near["DH"])
                 / (fid.DM(z)**2 * fid.DH(z) / rd**3))**(1/3)
        assert abs(data[i, 0] - iso) < 0.015, (z, data[i, 0], iso)
        assert abs(data[i, 1] - ratio) < 0.05, (z, data[i, 1], ratio)
        n += 1
    assert n == 4


def test_shapefit_slope_and_amplitude_match_class():
    """
    dm = m - m_fid and df = f sqrt(A_p) / fid, with the model at k_p/s and
    s = r_d/r_d,fid (arXiv:2106.07641 and desilike, which made the data).
    Reference: the no-wiggle spectrum of CLASS. De-wiggling methods differ by
    ~10% in dm, far below the data errors (sigma > 0.05 per tracer).
    """
    from likelihoods.FS_DESI import FSDESILikelihood
    from theory_models import LCDM
    fs, kp, d = FSDESILikelihood(DATA), 0.03 * 0.6736, 0.05

    def reference(wb, wc, h, rd_fid=None):
        c = _class(h=h, omega_b=wb, omega_cdm=wc, output="mPk", N_ur=2.0328,
                   N_ncdm=1, m_ncdm=0.06, numerical_nowiggle="yes",
                   **{"P_k_max_1/Mpc": 5.0})
        rd = c.rs_drag(); s = rd / (rd_fid or rd)
        P = [c.pk_numerical_nw(kp / s * np.exp(x), 0.0) for x in (-d, 0, d)]
        return rd, np.log(P[2] / P[0]) / (2 * d), np.sqrt(P[1] / s**3) / c.sigma8()

    def theory(wb, wc, h):
        p = {"H0": 100 * h, "Omega_cdm": wc / h**2, "Omega_b": wb / h**2}
        c = _cosmo(LCDM, p, sigma8_0=0.8)
        t = fs.get_theory_vector(c).reshape(6, 4)
        return t[:, 3], t[:, 2] / c.fsigma8(fs.z_eff)

    fid = (0.02237, 0.12, 0.6736)
    rd0, m0, a0 = reference(*fid)
    dm0, r0 = theory(*fid)
    assert np.max(np.abs(dm0)) < 2e-3
    for q in ((0.02237, 0.11, 0.6736), (0.02237, 0.13, 0.6736),
              (0.0215, 0.12, 0.6736), (0.0232, 0.12, 0.6736),
              (0.0223, 0.118, 0.75), (0.0223, 0.118, 0.60)):
        _, m, a = reference(*q, rd_fid=rd0)
        dm, r = theory(*q)
        assert np.allclose(dm - dm0, m - m0, rtol=0.15, atol=5e-4), (q, dm[0], m - m0)
        assert np.allclose(r / r0, a / a0, rtol=0.01), (q, r[0] / r0[0], a / a0)


def test_growth_with_a_sharp_transition():
    """The spectral solution refines itself when H(z) is not smooth."""
    from SERTAO.cosmology import GenericCosmology
    def H(z):
        w_step = 1 + 0.15 * np.tanh((np.log1p(z) - np.log(1.8)) / 0.03)
        return 70 * np.sqrt(0.3 * (1 + z)**3 + 0.7 * w_step / (1 - 0.15))
    H0 = H(0.0)
    c = GenericCosmology(H, H0, 0.3 * (70 / H0)**2)
    z = np.array([0.0, 0.3, 0.8, 1.5])
    D, f = _exact_growth(H, c.Omega_m, H0, z)
    assert np.allclose(c.growth_factor(z), D, rtol=1e-3)
    assert np.allclose(c.growth_rate(z), f, rtol=2e-3)


# ================================================================
# Distances and supernovae
# ================================================================

def _random_points(names, n, seed):
    """Points drawn from the priors of several models."""
    import importlib
    rng = np.random.default_rng(seed)
    for name in names:
        M = importlib.import_module(f"theory_models.{name}")
        lo, hi = np.array(list(M.PRIORS.values())).T
        k = 0
        while k < n:
            p = dict(zip(M.PRIORS, lo + (hi - lo) * rng.random(len(lo))))
            if np.all(np.isfinite(M.H_model(np.array([0.0, 1.0, 50.0]), p))):
                k += 1
                yield name, M, p


def test_distances_match_quadrature():
    z = np.array([0.0101, 0.05, 0.3, 1.0, 2.33, 3.99, 4.01, 20.0, 1090.0])
    for name, M, p in _random_points(("LCDM_neutrinos", "w0waCDM",
                                      "scalar_field_run"), 4, 1):
        c = _cosmo(M, p)
        g = lambda x: c.c * np.exp(x) / float(M.H_model(np.expm1(x), p))
        for zi, D in zip(z, c.DM(z)):
            x = np.log1p(zi)
            cuts = [v for v in (0.3, 1.0, np.log(5.0), 3.0, np.log(101.0)) if v < x]
            edges = [0.0, *cuts, x]
            ref = sum(quad(g, a, b, epsrel=1e-11, epsabs=0, limit=400)[0]
                      for a, b in zip(edges[:-1], edges[1:]))
            assert abs(D / ref - 1) < 2e-6, (name, zi, D / ref - 1, p)
            assert abs(c.DM(zi) / D - 1) < 1e-12           # scalar = array
        assert np.allclose(c.DH(z), c.c / M.H_model(z, p), rtol=2e-6)


def test_compressed_supernovae_match_the_full_covariance():
    """chi2 from ~60 distances against the full data vector, over the priors."""
    from likelihoods.DES_Dovekie import DESDovekieLikelihood
    from likelihoods.PP import PantheonPlusLikelihood
    from likelihoods.PP_SHOES import PantheonPlusSHOESLikelihood
    points = list(_random_points(("LCDM_neutrinos", "w0waCDM",
                                  "scalar_field_run"), 15, 2))
    for cls in (PantheonPlusLikelihood, PantheonPlusSHOESLikelihood,
                DESDovekieLikelihood):
        fast, full = cls(DATA), cls(DATA, compress=False)
        for name, M, p in points:
            c = _cosmo(M, p)
            a, b = fast.loglkl(c, -19.4), full.loglkl(c, -19.4)
            assert np.allclose(a, b, rtol=1e-6, atol=5e-3), (cls.__name__, name, a, b, p)


# ================================================================
# 5. DESI BAO DR1 / DR2
# ================================================================

def _fit_om_hrd(name):
    """Flat LCDM (Omega_m, h r_d): BAO alone, r_d free."""
    from likelihoods.BAO_DESI import DESIBAOLikelihood
    from SERTAO.cosmology import GenericCosmology
    lik = DESIBAOLikelihood(name, DATA)
    def chi2(t):
        Om, hrd = t
        if not 0.05 < Om < 0.9:
            return 1e9
        c = GenericCosmology(lambda z: 100 * np.sqrt(Om * (1 + z)**3 + 1 - Om), 100, Om)
        c.rd_sound_horizon = lambda: hrd
        return lik.loglkl(c)[1]
    r = minimize(chi2, [0.3, 101.0], method="Nelder-Mead",
                 options=dict(xatol=1e-5, fatol=1e-6))
    s = np.array([2e-3, 0.2]); F = np.empty((2, 2)); E = np.diag(s)
    for i in range(2):
        for j in range(2):
            F[i, j] = (chi2(r.x + E[i] + E[j]) - chi2(r.x + E[i] - E[j])
                       - chi2(r.x - E[i] + E[j]) + chi2(r.x - E[i] - E[j])) / (8 * s[i] * s[j])
    return r.x, np.sqrt(np.diag(np.linalg.inv(F))), r.fun


def test_dr2_reproduces_published_lcdm():
    """arXiv:2503.14738: Om = 0.2975 +- 0.0086, h rd = 101.54 +- 0.73."""
    x, s, chi2 = _fit_om_hrd("DR2")
    assert abs(x[0] - 0.2975) < 0.002 and abs(x[1] - 101.54) < 0.15, x
    assert abs(s[0] - 0.0086) < 0.0008 and abs(s[1] - 0.73) < 0.07, s
    assert chi2 < 20


def test_dr1_reproduces_published_lcdm():
    """arXiv:2404.03002: Om = 0.295 +- 0.015, h rd = 101.8 +- 1.3."""
    x, s, chi2 = _fit_om_hrd("DR1")
    assert abs(x[0] - 0.295) < 0.003 and abs(x[1] - 101.8) < 0.3, x
    assert abs(s[0] - 0.015) < 0.0015 and abs(s[1] - 1.3) < 0.13, s


def test_dr2_matches_paper_table():
    """Official data files vs Table IV of arXiv:2503.14738.

    The public covariance has errors up to 6% larger than the table (bin
    LRG3+ELG1); it is the one that reproduces the published LCDM fit.
    """
    from likelihoods.BAO_DESI import DESIBAOLikelihood
    lik = DESIBAOLikelihood("DR2", DATA)
    table = {(0.295, "DV"): (7.942, 0.075), (0.510, "DM"): (13.588, 0.167),
             (0.510, "DH"): (21.863, 0.425), (0.706, "DM"): (17.351, 0.177),
             (0.706, "DH"): (19.455, 0.330), (0.934, "DM"): (21.576, 0.152),
             (0.934, "DH"): (17.641, 0.193), (1.321, "DM"): (27.601, 0.318),
             (1.321, "DH"): (14.176, 0.221), (1.484, "DM"): (30.512, 0.760),
             (1.484, "DH"): (12.817, 0.516), (2.330, "DM"): (38.988, 0.531),
             (2.330, "DH"): (8.632, 0.101)}
    assert len(lik.data) == 13
    err = np.sqrt(np.diag(lik.cov))
    for z, q, d, e in zip(lik.z, lik.quantity, lik.data, err):
        v, s = table[(round(z, 3), q)]
        assert abs(d - v) < 1.5e-3 and abs(e / s - 1) < 0.07, (z, q, d, e)


def test_engine_bao_dataset_names():
    from SERTAO.engine import LikelihoodEngine as E
    assert E(["BAO_DESI_DR1"], DATA).bao_desi.release == "DR1"
    assert E(["BAO_DESI_DR2"], DATA).bao_desi.release == "DR2"
    _raises(ValueError, E, ["BAO_DESI"], DATA)                      # ambiguous
    _raises(ValueError, E, ["BAO_DESI_DR1", "BAO_DESI_DR2"], DATA)  # overlapping


def test_engine_refuses_to_count_desi_bao_twice():
    """The FS_DESI files are ShapeFit + reconstructed BAO."""
    from SERTAO.engine import LikelihoodEngine as E
    from likelihoods.FS_DESI import FSDESILikelihood
    assert all("bao-recon" in f for f in FSDESILikelihood._H5_FILES.values())
    for bao in ("BAO_DESI_DR1", "BAO_DESI_DR2"):
        for data in (["FS_DESI", bao], [bao, "BBN", "FS_DESI"]):
            try:
                E(data, DATA)
            except ValueError as exc:
                assert "FS_DESI" in str(exc) and bao in str(exc), str(exc)
            else:
                raise AssertionError(f"{data} was accepted")
    E(["FS_DESI", "BBN"], DATA, fixed_params={"sigma8": 0.81})


# ================================================================
# 6. Quintessence
# ================================================================

def _potentials():
    from SERTAO.scalar_field import (ExponentialPotential, PNGBPotential,
                                     PowerLawPotential)
    return [ExponentialPotential(0.5), ExponentialPotential(1.5),
            PowerLawPotential(2.0, 0.5), PowerLawPotential(4.0, 1.5),
            PowerLawPotential(1.2, 1.0), PNGBPotential(0.5, 0.5),
            PNGBPotential(1.0, 1.0)]


def _label(pot):
    return type(pot).__name__, vars(pot)


def test_scf_potentials_are_consistent():
    """V(phi_ini) = 1, |V'/V| = lambda there, and V' is the derivative of V."""
    for pot in _potentials():
        V, dV = pot(pot.phi_ini)
        assert abs(V - 1) < 1e-12 and abs(abs(dV) - pot.lam) < 1e-12, _label(pot)
        for phi in pot.phi_ini + np.array([-0.3, 0.1, 0.4]):
            num = (pot(phi + 1e-5)[0] - pot(phi - 1e-5)[0]) / 2e-5
            assert abs(pot(phi)[1] - num) < 1e-7, _label(pot)


def _klein_gordon(pot, q, z, Omega_k=0.0):
    """
    Independent solution: phi'' + (3 + dlnH/dN) phi' + 3 U'/E^2 = 0, with
    dlnH/dN from the pressure of every component and an adaptive integrator
    starting at z = 1000. Returns E(z) and w(z).
    """
    from SERTAO.neutrinos import OMEGA_GAMMA_H2, get_neutrinos
    h2, nu = (PLANCK["H0"] / 100)**2, get_neutrinos()
    Om, alpha = PLANCK["Omega_cdm"] + PLANCK["Omega_b"], q.alpha

    def terms(N, phi, dphi):
        x = np.exp(-N); z = x - 1
        g, n = OMEGA_GAMMA_H2 * x**4 / h2, nu.omega_nu(z) / h2
        V, dV = pot(phi)
        E2 = (Om * x**3 + g + n + Omega_k * x**2 + alpha * V) / (1 - dphi**2 / 6)
        # In dlnH/dN, curvature acts as a component with w = -1/3
        P = (g / 3 + n * nu.w(z) - Omega_k * x**2 / 3
             + E2 * dphi**2 / 6 - alpha * V)
        return E2, P, V, dV

    def rhs(N, y):
        E2, P, _, dV = terms(N, *y)
        return [y[1], -(3 - 1.5 * (1 + P / E2)) * y[1] - 3 * alpha * dV / E2]

    s = solve_ivp(rhs, [-np.log(1001.0), 0.0], [pot.phi_ini, 0.0],
                  method="DOP853", rtol=1e-10, atol=1e-13, dense_output=True)
    E, w = [], []
    for zi in z:
        phi, dphi = s.sol(-np.log1p(zi))
        E2, _, V, _ = terms(-np.log1p(zi), phi, dphi)
        K = E2 * dphi**2 / 6
        E.append(np.sqrt(E2)); w.append((K - alpha * V) / (K + alpha * V))
    return np.array(E), np.array(w)


def test_scf_matches_independent_klein_gordon_solution():
    from SERTAO.scalar_field import Quintessence
    z = np.array([0.0, 0.1, 0.5, 1.0, 2.33, 10.0, 90.0])
    for pot in _potentials():
        q = Quintessence(pot, PLANCK)
        E, w = _klein_gordon(pot, q, z)
        assert np.max(np.abs(q.H(z) / PLANCK["H0"] / E - 1)) < 1e-6, _label(pot)
        assert np.max(np.abs(q.w_phi(z) - w)) < 1e-5, _label(pot)


def test_scf_exponential_matches_class():
    """CLASS native scalar field, V = V0 exp(-lambda phi)."""
    from SERTAO.scalar_field import ExponentialPotential, Quintessence
    z = np.array([0.0, 0.3, 1.0, 2.33, 10.0, 1090.0])
    H0 = 67.36 / 299792.458
    for lam in (0.5, 1.0, 1.5):
        phi = -np.log(3 * H0**2 * 0.685) / lam
        c = _class(N_ur=3.044, Omega_Lambda=0, Omega_fld=0, Omega_scf=-1,
                   attractor_ic_scf="no", scf_tuning_index=2,
                   scf_parameters=f"{lam},0,0,0,{phi},0")
        b = c.get_background()
        q = Quintessence(ExponentialPotential(lam), {**PLANCK, "sum_m": 0.0})
        H = np.array([c.Hubble(zi) for zi in z]) * 299792.458
        assert np.max(np.abs(q.H(z) / H - 1)) < 1e-5, lam
        w = np.interp(z[:4], b["z"][::-1], (b["(.)p_scf"] / b["(.)rho_scf"])[::-1])
        assert np.max(np.abs(q.w_phi(z[:4]) - w)) < 1e-4, lam


def test_scf_thawing_analytic_limit():
    """Scherrer & Sen (2008), eq. for nearly flat potentials:
    1 + w = lambda^2/3 [1/sqrt(O) - (1/O - 1) atanh(sqrt(O))]^2, O = Omega_phi."""
    from SERTAO.scalar_field import PowerLawPotential, Quintessence
    q = Quintessence(PowerLawPotential(2.0, 0.1), PLANCK)
    for z in (0.0, 0.5, 1.0):
        O = q.Omega_phi(z)
        ref = 0.1**2 / 3 * (1 / np.sqrt(O) - (1 / O - 1) * np.arctanh(np.sqrt(O)))**2
        assert abs((1 + q.w_phi(z)) / ref - 1) < 0.02, z


def test_scf_energy_conservation():
    """d ln rho_phi / d ln(1+z) = 3 (1 + w_phi)."""
    from SERTAO.scalar_field import Quintessence
    x, h = np.linspace(0.01, np.log(50.0), 300), 1e-4
    for pot in _potentials():
        q = Quintessence(pot, PLANCK)
        slope = (np.log(q.rho_phi(np.exp(x + h) - 1))
                 - np.log(q.rho_phi(np.exp(x - h) - 1))) / (2 * h)
        assert np.max(np.abs(slope - 3 * (1 + q.w_phi(np.exp(x) - 1)))) < 2e-4, _label(pot)


def test_scf_model_recovers_lcdm():
    from theory_models import LCDM, scalar_field_run
    z = np.array([0.0, 0.5, 2.0, 50.0, 1090.0, 1e6])
    p = {**PLANCK, "lambda_phi": 1e-3, "n_pot": 2.0}
    assert np.allclose(scalar_field_run.H_model(z, p), LCDM.H_model(z, p), rtol=1e-6)


def _thawing_solution_exists(pot, p):
    """Brute-force scan of the amplitude, keeping the field on one side of V=0."""
    from SERTAO.scalar_field import Quintessence

    class Raw(Quintessence):
        def _find_amplitude(self):
            return 1e-6 * self._target      # frozen field, always valid

    r = Raw(pot, p)
    for alpha in r._target * np.geomspace(1.0, 60.0, 200):
        phi, q = r._integrate(alpha)[:2]
        if min(phi) < 0.0:
            return False
        if q[-1]**2 / 6 + alpha * pot(phi[-1])[0] >= r._target:
            return True
    return False


def test_scf_model_is_flat_over_the_prior_or_has_no_solution():
    from SERTAO.scalar_field import PowerLawPotential
    from theory_models import scalar_field_run as M
    rng = np.random.default_rng(0)
    lo, hi = np.array(list(M.PRIORS.values())).T
    z = np.array([0.0, 0.5, 2.0, 1090.0])
    for t in lo + (hi - lo) * rng.random((150, len(lo))):
        p = dict(zip(M.PRIORS, t))
        H = M.H_model(z, p)
        if np.all(np.isnan(H)):
            pot = PowerLawPotential(p["n_pot"], p["lambda_phi"])
            assert not _thawing_solution_exists(pot, p), p
            continue
        assert np.all(np.isfinite(H)) and abs(H[0] / p["H0"] - 1) < 1e-8, p
        assert np.isclose(M.H_model(0.5, p), H[1], rtol=1e-14)


def test_scf_oscillating_solutions_are_rejected():
    """Steep potentials without a thawing solution: flatness is only reached
    with a huge amplitude, after the field has crossed the minimum of V."""
    from SERTAO.scalar_field import PowerLawPotential, Quintessence
    for H0, Oc, Ob, lam, n in ((86.8466, 0.1342, 0.0381, 1.8929, 1.3635),
                               (65.4101, 0.2339, 0.0580, 1.2368, 1.2008),
                               (72.3168, 0.3707, 0.0347, 1.5073, 1.2510),
                               (69.9754, 0.1004, 0.0217, 1.7066, 1.5107)):
        p = {"H0": H0, "Omega_cdm": Oc, "Omega_b": Ob}
        assert not _thawing_solution_exists(PowerLawPotential(n, lam), p)
        _raises(ValueError, Quintessence, PowerLawPotential(n, lam), p)


def test_scf_unphysical_points_are_rejected():
    from SERTAO.engine import LikelihoodEngine
    from SERTAO.scalar_field import (ExponentialPotential, PowerLawPotential,
                                     PNGBPotential, Quintessence)
    from theory_models import scalar_field_run as M
    _raises(ValueError, PowerLawPotential, 1.0, 0.5)
    _raises(ValueError, PowerLawPotential, 2.0, 0.0)
    _raises(ValueError, PNGBPotential, 0.0, 0.5)
    # Steep potential: the field cannot reach Omega_phi = 0.69 today
    _raises(ValueError, Quintessence, ExponentialPotential(6.0), PLANCK)
    # No dark energy left
    p = {"H0": 67.0, "Omega_cdm": 0.96, "Omega_b": 0.0399,
         "lambda_phi": 0.5, "n_pot": 2.0}
    assert np.all(np.isnan(M.H_model(np.array([0.0, 1.0]), p)))
    for data in (["BAO_DESI_DR2"], ["BBN"]):
        e = LikelihoodEngine(data, DATA)
        assert e.log_likelihood(list(p.values()), {k: 0 for k in p}, M.H_model) == -np.inf


def test_scf_potential_defined_in_plain_python():
    """A user potential without a compiled kernel gives the same solution."""
    from SERTAO.scalar_field import (ExponentialPotential, Potential,
                                     Quintessence)
    class Mine(Potential):
        def __call__(self, phi):
            V = np.exp(-self.lam * phi)
            return V, -self.lam * V
    z = np.array([0.0, 0.5, 2.0, 50.0, 1000.0])
    a = Quintessence(Mine(0.9, 0.0), PLANCK)
    b = Quintessence(ExponentialPotential(0.9), PLANCK)
    assert np.allclose(a.H(z), b.H(z), rtol=1e-12)
    assert np.allclose(a.w_phi(z), b.w_phi(z), atol=1e-10)
    assert np.allclose(a.phi(z), b.phi(z), atol=1e-10)


def test_scf_growth_and_cosmology_wrapper():
    from SERTAO.cosmology import ScalarFieldCosmology
    from SERTAO.scalar_field import PowerLawPotential, Quintessence
    from theory_models import scalar_field_run as M
    p = {**PLANCK, "lambda_phi": 1.2, "n_pot": 2.0}
    a = ScalarFieldCosmology(Quintessence(PowerLawPotential(2.0, 1.2), p),
                             Omega_b=p["Omega_b"], sigma8_0=0.8)
    b = _cosmo(M, p, sigma8_0=0.8)
    z = np.array([0.0, 0.5, 1.0, 2.0])
    D, f = _exact_growth(a.H, a.Omega_m, a.H0, z)
    assert np.allclose(a.growth_factor(z), D, rtol=2e-4)
    assert np.allclose(a.growth_rate(z), f, rtol=5e-4)
    assert np.allclose(a.fsigma8(z), b.fsigma8(z), rtol=1e-12)
    assert np.allclose(a.DM(z[1:]), b.DM(z[1:]), rtol=1e-12)
    assert a.rd_sound_horizon() == b.rd_sound_horizon()


# ================================================================
# Supernova data
# ================================================================

def _pantheon():
    import pandas as pd
    t = pd.read_csv(os.path.join(DATA, "Pantheon_plus", "Pantheon+SH0ES.dat"), sep=r"\s+")
    C = np.fromfile(os.path.join(DATA, "Pantheon_plus", "Pantheon+SH0ES_STAT+SYS.cov"), sep=" ")
    return t, C[1:].reshape(len(t), len(t))


def test_pantheon_covariance_has_the_order_of_the_table():
    """
    The covariance file has no names, only an order. Light curves of the same
    supernova from different surveys are correlated: if the rows of the table
    are sorted in another way, this correlation is lost.
    """
    t, C = _pantheon()
    R = C / np.sqrt(np.outer(np.diag(C), np.diag(C)))
    name, r = t["CID"].to_numpy(), {"near": [], "far": []}
    for i in range(len(t)):
        for j in i + 1 + np.flatnonzero(name[i + 1:] == name[i]):
            r["near" if j < 411 else "far"].append(R[i, j])
    assert len(r["near"]) == 140 and len(r["far"]) == 51
    assert np.median(r["near"]) > 0.3 and np.median(r["far"]) > 0.3, (
        np.median(r["near"]), np.median(r["far"]))
    assert t["zHD"].min() > 0.001 and t["IS_CALIBRATOR"].sum() == 77


def test_desi_dr2_w0wa_posterior_matches_published():
    """
    BAO alone in w0waCDM, on a grid, against Table V of arXiv:2503.14738:
    Omega_m = 0.352 (+0.041 -0.018), w0 = -0.48 (+0.35 -0.17), wa < -1.34.
    """
    sys.path.insert(0, os.path.join(ROOT, "validation"))
    import w0wa_grid
    from SERTAO.neutrinos import light_species
    from theory_models import w0waCDM
    p = dict(H0=w0wa_grid.H0, Omega_cdm=0.25, Omega_b=0.05, w0=-0.5, wa=-1.2)
    z = np.array([0.0, 0.3, 1.0, 2.33])
    assert np.allclose(w0wa_grid.E(z, *light_species(z, p), 0.30, -0.5, -1.2),
                       w0waCDM.H_model(z, p) / p["H0"], rtol=1e-12)

    r = w0wa_grid.grid()
    assert abs(r["Omega_m"][0] - 0.352) < 0.1 * 0.030, r
    assert abs(r["w0"][0] + 0.48) < 0.1 * 0.26, r
    assert abs(r["wa"][2] + 1.34) < 0.1 * 0.95, r


def test_pantheon_selection():
    """
    Pantheon+ is every light curve with z > 0.01, as in arXiv:2202.04077, DESI
    and Cobaya. The 10 SH0ES calibrators among them have the distance of the
    model; only Pantheon+SHOES uses the Cepheids.
    """
    from likelihoods.PP import PantheonPlusLikelihood
    from likelihoods.PP_SHOES import PantheonPlusSHOESLikelihood
    from theory_models import LCDM
    c = _curved(LCDM, dict(H0=70.0, Omega_cdm=0.25, Omega_b=0.05), 0.0)
    pp, shoes = PantheonPlusLikelihood(DATA), PantheonPlusSHOESLikelihood(DATA)
    assert (pp.n_sne, shoes.n_sne) == (1590, 1657), (pp.n_sne, shoes.n_sne)
    assert pp.zHD.min() > 0.01 and not pp.is_calibrator.any()
    model = 5 * np.log10((1 + pp.zHEL) * c.DM(pp.zHD)) + 25
    assert np.allclose(pp.calculate_mu_theory(c), model, rtol=1e-12)
    cal = shoes.is_calibrator
    assert cal.sum() == 77
    assert np.array_equal(shoes.calculate_mu_theory(c)[cal], shoes.cepheid_distance[cal])
    for lik in (pp, shoes):                      # the fast evaluation is still exact
        assert abs(lik.loglkl(c, -19.3)[1] - lik.loglkl_full(c, -19.3)[1]) < 0.005


def test_likelihoods_match_cobaya():
    """
    chi2 of Cobaya 3.6.2 + CLASS 3.4.1 (validation/compare_cobaya.py), with
    the absolute magnitude at its best value. Union3 and BAO have the same
    normalisation; DES_Dovekie differs by a constant.
    """
    from likelihoods.PP import PantheonPlusLikelihood
    from SERTAO.engine import LikelihoodEngine
    from theory_models import w0waCDM
    #  H0, omega_cdm, omega_b, Omega_k, w0, wa  ->  BAO DR2, Union3, Dovekie, Pantheon+
    reference = (
        ((67.36, 0.120, 0.02237, 0, -1, 0), (29.7546, 26.3716, 1632.4082, 1403.7363)),
        ((68.5, 0.1175, 0.0223, 0, -1, 0), (10.4760, 28.7569, 1635.7128, 1406.1840)),
        ((66.0, 0.125, 0.0221, 0, -0.7, -1.0), (10.5870, 21.7361, 1641.2190, 1416.6543)),
        ((64.0, 0.128, 0.0224, 0, -0.45, -1.7), (11.2858, 32.1266, 1697.8731, 1471.7605)),
        ((70.0, 0.115, 0.0225, 0, -1.1, 0.2), (13.6357, 39.9040, 1657.9389, 1423.4602)),
        ((67.0, 0.118, 0.0223, 0.05, -1, 0), (18.7066, 24.2193, 1630.9567, 1402.5336)),
        ((69.0, 0.122, 0.0222, -0.05, -0.9, -0.3), (15.7596, 27.2426, 1633.1711, 1404.6689)))
    bao, u3, dov = (LikelihoodEngine([d], DATA, compress_sne=False)
                    for d in ("BAO_DESI_DR2", "Union3", "DES_Dovekie"))
    pp = PantheonPlusLikelihood(DATA)

    def best(residual):                          # minimum over an offset
        one = residual[1] @ residual[1]
        return residual[0] @ residual[0] - (residual[0] @ residual[1])**2 / one

    rows = []
    for (H0, oc, ob, Ok, w0, wa), ref in reference:
        h2 = (H0 / 100)**2
        p  = dict(H0=H0, Omega_cdm=oc / h2, Omega_b=ob / h2, Omega_k=Ok, w0=w0, wa=wa)
        th, pr, H = list(p.values()), {k: 0 for k in p}, w0waCDM.H_model
        c  = _curved(w0waCDM, p, Ok)
        L  = u3.u3
        got = [-2 * bao.log_likelihood(th, pr, H),
               best(np.linalg.solve(L.cov_cholesky, np.column_stack(
                   [L.mu_obs - L.calculate_mu_theory(c, 0.0), np.ones(L.n_sne)])).T),
               -2 * dov.log_likelihood(th, pr, H),
               best(pp._whiten(np.column_stack(
                   [pp.get_residuals(c, 0.0), np.ones(pp.n_sne)])).T)]
        rows.append(np.subtract(got, ref))
    d = np.array(rows)
    assert np.all(np.abs(d[:, 0]) < 0.04), d[:, 0]
    assert np.all(np.abs(d[:, 1]) < 2e-3), d[:, 1]
    assert np.all(np.abs(d[:, 2] - d[:, 2].mean()) < 5e-3), d[:, 2]
    assert np.all(np.abs(d[:, 3]) < 5e-3), d[:, 3]


# ================================================================
# 7. Curvature
# ================================================================

def _curved(model, p, Omega_k, **kw):
    p = {**p, "Omega_k": Omega_k}
    return _cosmo(model, p, Omega_k=Omega_k, **kw)


def test_curved_distances_match_analytic_solutions():
    from SERTAO.cosmology import GenericCosmology
    z, H0 = np.array([0.01, 0.3, 1.0, 2.33, 1090.0]), 70.0
    # Empty universe (Milne), Omega_k = 1
    c = GenericCosmology(lambda z: H0 * (1 + z), H0, 0.3, 0.05, Omega_k=1.0)
    ref = c.c / H0 * np.sinh(np.log1p(z))
    assert np.allclose(c.DM(z), ref, rtol=2e-6)
    # Matter + curvature, open and closed: Mattig's formula
    for Om in (0.3, 1.5):
        H = lambda z: H0 * np.sqrt(Om * (1 + z)**3 + (1 - Om) * (1 + z)**2)
        c = GenericCosmology(H, H0, Om, 0.05, Omega_k=1 - Om)
        ref = (2 * c.c / (H0 * Om**2 * (1 + z))
               * (Om * z + (Om - 2) * (np.sqrt(1 + Om * z) - 1)))
        assert np.allclose(c.DM(z), ref, rtol=2e-5), Om
        assert np.allclose(c.DL(z), (1 + z) * ref, rtol=2e-5)
        assert np.allclose(c.DA(z), ref / (1 + z), rtol=2e-5)
        assert np.allclose(c.DV(z)**3, ref**2 * z * c.DH(z), rtol=5e-5)
        assert np.allclose(c.distance_modulus(z),
                           5 * np.log10((1 + z) * ref) + 25, rtol=1e-5)
        assert abs(c.DM(0.3) / ref[1] - 1) < 2e-5              # scalar z


def test_curvature_is_continuous_at_zero():
    from theory_models import LCDM
    z = np.array([0.1, 1.0, 1090.0])
    flat = _cosmo(LCDM, PLANCK)
    assert np.array_equal(_curved(LCDM, PLANCK, 0.0).DM(z), flat.DM(z))
    for Ok in (1e-10, -1e-10):
        assert np.allclose(_curved(LCDM, PLANCK, Ok).DM(z), flat.DM(z), rtol=1e-8)


def test_beyond_the_antipode_of_a_closed_universe_there_is_no_distance():
    """sin(x) is positive again for x > 2 pi: it must not be used."""
    from SERTAO.cosmology import GenericCosmology
    c = GenericCosmology(lambda z: 70.0 * (1 + z)**0.1, 70.0, 0.3, 0.05, Omega_k=-1.0)
    x = c.comoving_distance(np.array([1.0, 4.0, 8.0])) * 70.0 / c.c
    assert x[0] < np.pi < x[1] < 2 * np.pi < x[2] < 3 * np.pi
    DM = c.DM(np.array([1.0, 4.0, 8.0]))
    assert np.isfinite(DM[0]) and np.all(np.isnan(DM[1:]))


def test_curved_models_match_class():
    from theory_models import LCDM, LCDM_neutrinos, wCDM, w0waCDM
    nu = dict(N_ur=2.0328, N_ncdm=1, m_ncdm=0.06)
    z  = np.array([0.1, 0.51, 1.32, 2.33, 1090.0])
    for M, p, extra in (
            (LCDM, {}, {}),
            (LCDM_neutrinos, {"sum_m": 0.06}, {}),
            (wCDM, {"w0": -0.9}, dict(Omega_Lambda=0, w0_fld=-0.9, wa_fld=0)),
            (w0waCDM, {"w0": -0.8, "wa": -0.7},
             dict(Omega_Lambda=0, w0_fld=-0.8, wa_fld=-0.7, use_ppf="yes"))):
        for Ok in (-0.1, 0.15):
            c = _class(Omega_k=Ok, **nu, **extra)
            s = _curved(M, {**PLANCK, **p}, Ok)
            H = np.array([c.Hubble(x) for x in z]) * s.c
            D = np.array([c.angular_distance(x) * (1 + x) for x in z])
            label = (M.__name__, Ok)
            assert np.allclose(s.H(z), H, rtol=1e-4), label
            assert np.allclose(s.DM(z), D, rtol=2e-4), label
            assert abs(s.rd_sound_horizon() / c.rs_drag() - 1) < 1e-4, label


def test_every_model_accepts_curvature():
    """H(0) = H0 for any Omega_k, and Omega_k = 0 is the flat model."""
    from theory_models import LCDM, LCDM_neutrinos, scalar_field_run, wCDM, w0waCDM
    p = {**PLANCK, "sum_m": 0.06, "Neff": 3.044, "w0": -0.9, "wa": -0.2,
         "lambda_phi": 0.7, "n_pot": 2.0}
    z = np.array([0.0, 0.5, 3.0, 1000.0])
    for M in (LCDM, LCDM_neutrinos, scalar_field_run, wCDM, w0waCDM):
        assert np.array_equal(M.H_model(z, p), M.H_model(z, {**p, "Omega_k": 0.0}))
        for Ok in (-0.2, 0.2):
            H = M.H_model(z, {**p, "Omega_k": Ok})
            assert abs(H[0] / p["H0"] - 1) < 1e-9, M.__name__
            assert abs(H[1] / M.H_model(z, p)[1] - 1) > 0.01, M.__name__


def test_scf_with_curvature():
    """Independent Klein-Gordon solution, and LCDM for a frozen field."""
    from SERTAO.scalar_field import ExponentialPotential, Quintessence
    from theory_models import LCDM
    z = np.array([0.0, 0.1, 0.5, 1.0, 2.33, 10.0, 90.0])
    solved = 0
    for Ok in (-0.15, 0.15):
        p = {**PLANCK, "Omega_k": Ok}
        for pot in _potentials():
            try:
                q = Quintessence(pot, p)
            except ValueError:
                assert not _thawing_solution_exists(pot, p), (Ok, _label(pot))
                continue
            solved += 1
            E, w = _klein_gordon(pot, q, z, Ok)
            assert np.max(np.abs(q.H(z) / p["H0"] / E - 1)) < 2e-6, (Ok, _label(pot))
            assert np.max(np.abs(q.w_phi(z) - w)) < 2e-5, (Ok, _label(pot))
        q = Quintessence(ExponentialPotential(1e-4), p)       # 1 + w ~ lambda^2
        assert np.allclose(q.H(z), LCDM.H_model(z, p), rtol=1e-8)
    assert solved >= 13        # of 14; with Omega_k < 0 more dark energy is needed


def test_growth_in_an_open_universe():
    """Matter + curvature has an analytic growing mode."""
    from SERTAO.cosmology import GenericCosmology
    Om, H0, z = 0.3, 70.0, np.array([0.0, 0.5, 1.0, 3.0])
    H = lambda z: H0 * np.sqrt(Om * (1 + z)**3 + (1 - Om) * (1 + z)**2)
    c = GenericCosmology(H, H0, Om, 0.05, Omega_k=1 - Om)
    def D(z):
        x = (1 / Om - 1) / (1 + z)
        return 1 + 3 / x + 3 * np.sqrt((1 + x) / x**3) * np.log(np.sqrt(1 + x) - np.sqrt(x))
    assert np.allclose(c.growth_factor(z), D(z) / D(0.0), rtol=3e-4)


def test_every_distance_likelihood_sees_the_curvature():
    """Same H(z), different geometry: only the transverse distances change."""
    from SERTAO.cosmology import GenericCosmology
    from SERTAO.engine import LikelihoodEngine
    from theory_models import LCDM
    for data, extra in (("BAO_DESI_DR2", {}), ("BAO_DESI_DR1", {}), ("BAO_2D", {}),
                        ("CMB θ*", {}), ("CMB_PR4", {}), ("CMB_PR4_ACT_SPT", {}),
                        ("FS_DESI", {"sigma8": 0.81}),
                        ("Pantheon+", {"M_B": -19.4}), ("Union3", {"Mcal": -18.0}),
                        ("Pantheon+SHOES", {"M_B": -19.4}), ("DES_Dovekie", {})):
        p = {**PLANCK, **extra}
        pr, th = {k: (0, 1) for k in p}, list(p.values())
        lnL = [LikelihoodEngine([data], DATA, fixed_params={"Omega_k": Ok})
               .log_likelihood(th, pr, lambda z, q: LCDM.H_model(z, {**q, "Omega_k": 0.0}))
               for Ok in (0.0, 0.1)]
        assert np.all(np.isfinite(lnL)) and abs(lnL[1] - lnL[0]) > 0.1, (data, lnL)
    # and the growth and H(z) data do not
    for data in ("CC", "RSD", "f", "BBN"):
        p = {**PLANCK, "sigma8": 0.81}
        pr, th = {k: (0, 1) for k in p}, list(p.values())
        lnL = [LikelihoodEngine([data], DATA, fixed_params={"Omega_k": Ok})
               .log_likelihood(th, pr, lambda z, q: LCDM.H_model(z, {**q, "Omega_k": 0.0}))
               for Ok in (0.0, 0.1)]
        assert lnL[0] == lnL[1], data


def test_neutrino_masses_follow_the_parameters():
    """nu_masses selects the configuration, in every model."""
    from SERTAO.neutrinos import OMEGA_GAMMA_H2, Neutrinos, light_species, neutrino_masses
    from theory_models import LCDM, LCDM_neutrinos, scalar_field_run, wCDM, w0waCDM
    p = {**PLANCK, "sum_m": 0.12, "Neff": 3.044, "w0": -0.9, "wa": -0.2,
         "lambda_phi": 0.7, "n_pot": 2.0}
    z = np.array([0.0, 0.5, 30.0, 300.0])
    H = {}
    for cfg in ("degenerate", "single", "normal", "inverted"):
        ref = Neutrinos(neutrino_masses(0.12, cfg), 3.044).omega_nu(z)
        got = light_species(z, {**p, "nu_masses": cfg})[0] * 0.6736**2
        assert np.allclose(got - OMEGA_GAMMA_H2 * (1 + z)**4, ref, rtol=1e-9), cfg
        for M in (LCDM, LCDM_neutrinos, scalar_field_run, wCDM, w0waCDM):
            H[M.__name__, cfg] = M.H_model(z, {**p, "nu_masses": cfg})
    for M in (LCDM, LCDM_neutrinos, scalar_field_run, wCDM, w0waCDM):
        assert np.array_equal(M.H_model(z, p), H[M.__name__, "single"])     # default
        assert abs(H[M.__name__, "single"][3] / H[M.__name__, "degenerate"][3] - 1) > 1e-5
    _raises(ValueError, light_species, 0.0, {**p, "nu_masses": "wrong"})


def test_scalar_field_cosmology_with_curvature():
    """The curvature of the field solution also curves the distances."""
    from SERTAO.cosmology import GenericCosmology, ScalarFieldCosmology
    from SERTAO.scalar_field import ExponentialPotential, Quintessence
    z = np.array([0.5, 2.0, 1090.0])
    for Ok in (-0.1, 0.0, 0.1):
        q = Quintessence(ExponentialPotential(0.5), {**PLANCK, "Omega_k": Ok})
        c = ScalarFieldCosmology(q, Omega_b=PLANCK["Omega_b"])
        ref = GenericCosmology(q.H, q.H0, q.Omega_m, PLANCK["Omega_b"], Omega_k=Ok)
        assert np.allclose(c.DM(z), ref.DM(z), rtol=1e-12), Ok


# ================================================================
# Use of the library without run.py
# ================================================================

def test_engine_can_be_reused_with_another_model():
    """The cache must not return the value of another H(z) or pre_check."""
    from SERTAO.engine import LikelihoodEngine
    from theory_models import LCDM, wCDM
    theta, names = [68.0, 0.25, 0.05], ("H0", "Omega_cdm", "Omega_b")
    fixed  = {"w0": -0.8}
    fresh  = lambda th, pr, H: LikelihoodEngine(
        ["BAO_DESI_DR2"], DATA, fixed_params=fixed).log_likelihood(th, pr, H)
    priors = dict.fromkeys(names)
    engine = LikelihoodEngine(["BAO_DESI_DR2"], DATA, fixed_params=fixed)
    for M in (LCDM, wCDM, LCDM):
        assert (engine.log_likelihood(theta, priors, M.H_model)
                == fresh(theta, priors, M.H_model)), M.__name__
    assert engine.log_likelihood(theta, priors, LCDM.H_model, lambda p: False) == -np.inf

    # other names for the same numbers
    other = dict.fromkeys(("H0", "Omega_b", "Omega_cdm"))
    assert (engine.log_likelihood(theta, other, LCDM.H_model)
            == fresh(theta, other, LCDM.H_model))

    # the cache still works for repeated calls
    engine.clear_cache()
    n = engine.cache_info["hits"]
    for _ in range(3):
        engine.log_likelihood(theta, priors, wCDM.H_model)
    assert engine.cache_info["hits"] == n + 2


def test_engine_finds_the_data_by_default():
    from SERTAO.engine import LikelihoodEngine
    from theory_models import LCDM
    theta = list(PLANCK.values())
    L = [LikelihoodEngine(["BAO_DESI_DR2", "CC"], **kw).log_likelihood(
            theta, PLANCK, LCDM.H_model) for kw in ({}, {"data_dir": DATA})]
    assert np.isfinite(L[0]) and L[0] == L[1]


def test_fs_desi_rejects_a_vanishing_sound_horizon():
    """Dark energy that grows without limit in the past gives r_d = 0."""
    from SERTAO.engine import LikelihoodEngine
    from theory_models import w0waCDM
    engine = LikelihoodEngine(["FS_DESI"], DATA, fixed_params={"sigma8": 0.8})
    p = {"H0": 102.364, "Omega_cdm": 0.723, "Omega_b": 0.015, "w0": 1.733, "wa": 3.581}
    with np.errstate(all="ignore"):
        assert engine.log_likelihood(list(p.values()), p, w0waCDM.H_model) == -np.inf


def test_hybrid_with_curvature():
    _need_class()
    from SERTAO.hybrid_cosmology import HybridCosmology
    z = np.array([0.5, 2.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")          # same background in CLASS
        h = HybridCosmology(H0=67.36, Omega_b=0.0493, Omega_cdm=0.2644, sigma8=0.81,
                            Omega_k=0.1, class_params={"output": "mPk"})
    D = np.array([h.class_cosmo.angular_distance(x) * (1 + x) for x in z])
    assert np.allclose(h.DM(z), D, rtol=3e-3)
    h.close_class()


# ================================================================

if __name__ == "__main__":
    warnings.simplefilter("ignore")
    fails = 0
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        try:
            fn(); print(f"  PASS  {name}")
        except Skip as e:
            print(f"  SKIP  {name}  ({e})")
        except Exception as e:
            fails += 1; print(f"  FAIL  {name}  -> {type(e).__name__}: {e}")
    print(f"\n  {len(tests)} tests, {fails} failed")
    sys.exit(bool(fails))
