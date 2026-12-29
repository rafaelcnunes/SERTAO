"""
Compares SERTAO with Cobaya + CLASS: r_d and the chi2 of each likelihood, at
fixed cosmologies, with and without curvature.

    pip install cobaya classy
    cobaya-install bao.desi_dr2.desi_bao_all sn.pantheonplus sn.union3 \\
                   sn.desdovekie -p PACKAGES
    python validation/compare_cobaya.py PACKAGES

The distances, r_d and the likelihood codes are independent; the data files
are the public ones in both. The absolute magnitude of the supernovae is at
its best value in both codes.

Pantheon+ varies by about 1 because Cobaya uses 1590 light curves and SERTAO
1580: it leaves out 10 SH0ES calibrators with z > 0.01. With the same light
curves the variation is below 0.02.
"""

import argparse
import logging
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from SERTAO.engine import LikelihoodEngine
from SERTAO.neutrinos import T_NU_RATIO
from theory_models.w0waCDM import H_model

# Cobaya likelihood: (SERTAO dataset, nuisance parameter and a value near the best)
LIKELIHOODS = {
    "bao.desi_dr2.desi_bao_all": ("BAO_DESI_DR2", None),
    "sn.union3":                 ("Union3",       ("Mcal", -18.0)),
    "sn.desdovekie":             ("DES_Dovekie",  None),
    "sn.pantheonplus":           ("Pantheon+",    ("M_B", -19.4)),
}

NAMES = ("H0", "omega_cdm", "omega_b", "Omega_k", "w0_fld", "wa_fld")
POINTS = (
    (67.36, 0.1200, 0.02237,  0.00, -1.00,  0.00),
    (68.50, 0.1175, 0.02230,  0.00, -1.00,  0.00),
    (66.00, 0.1250, 0.02210,  0.00, -0.70, -1.00),
    (64.00, 0.1280, 0.02240,  0.00, -0.45, -1.70),
    (67.50, 0.1190, 0.02240,  0.00, -0.84, -0.62),
    (70.00, 0.1150, 0.02250,  0.00, -1.10,  0.20),
    (67.00, 0.1180, 0.02230,  0.05, -1.00,  0.00),
    (69.00, 0.1220, 0.02220, -0.05, -0.90, -0.30),
)

# One neutrino of 0.06 eV and N_eff = 3.044, as in SERTAO
CLASS = {"Omega_Lambda": 0, "use_ppf": "yes", "N_ur": 2 * 3.044 / 3, "N_ncdm": 1,
         "m_ncdm": 0.06, "T_ncdm": T_NU_RATIO * (3.044 / 3)**0.25,
         "tol_ncdm_bg": 1e-8}


def cobaya_model(packages, likelihoods):
    from cobaya.model import get_model
    wide = {"H0": [20, 150], "omega_cdm": [0.001, 0.99], "omega_b": [0.005, 0.1],
            "Omega_k": [-0.5, 0.5], "w0_fld": [-3, 1], "wa_fld": [-3, 2]}
    return get_model({
        "packages_path": packages,
        "likelihood": {k: None for k in likelihoods},
        "params": {**{k: {"prior": v} for k, v in wide.items()}, "rdrag": None},
        "theory": {"classy": {"stop_at_error": True, "extra_args": CLASS}},
    })


def sertao_chi2(engine, p, nuisance):
    """chi2, at its minimum over the nuisance parameter (a parabola)."""
    def chi2(**extra):
        q = {**p, **extra}
        engine._param_names = None
        return -2.0 * engine.log_likelihood(list(q.values()), dict.fromkeys(q), H_model)
    if nuisance is None:
        return chi2()
    name, x = nuisance
    a, b, c = (chi2(**{name: x + d}) for d in (-1.0, 0.0, 1.0))
    return b - (c - a)**2 / (8.0 * (a + c - 2.0 * b))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("packages", help="packages path of cobaya-install")
    args = parser.parse_args()
    logging.disable(logging.WARNING)

    model   = cobaya_model(args.packages, LIKELIHOODS)
    engines = {k: LikelihoodEngine([d], os.path.join(ROOT, "data"), compress_sne=False)
               for k, (d, _) in LIKELIHOODS.items()}
    bao  = engines["bao.desi_dr2.desi_bao_all"]
    rows = []
    print("Difference in chi2, SERTAO - Cobaya, and relative difference in r_d\n")
    print(f"  {' '.join(f'{n:>9}' for n in NAMES)} |"
          + "".join(f"{d:>14}" for d, _ in LIKELIHOODS.values()) + f"{'r_d':>12}")
    for point in POINTS:
        ref = model.logposterior(dict(zip(NAMES, point)), as_dict=True)
        H0, cdm, b, Ok, w0, wa = point
        h2 = (H0 / 100.0)**2
        p  = {"H0": H0, "Omega_cdm": cdm / h2, "Omega_b": b / h2, "Omega_k": Ok,
              "w0": w0, "wa": wa}
        d  = [sertao_chi2(engines[k], p, nuisance) + 2.0 * float(ref["loglikes"][k])
              for k, (_, nuisance) in LIKELIHOODS.items()]
        rd = bao.derived([list(p.values())], dict.fromkeys(p), H_model)["rd"][0]
        d.append(rd / ref["derived"]["rdrag"] - 1.0)
        rows.append(d)
        print(f"  {' '.join(f'{x:9.5g}' for x in point)} |"
              + "".join(f"{x:14.4f}" for x in d[:-1]) + f"{d[-1]:12.1e}")
    rows = np.array(rows)
    spread = np.max(np.abs(rows - rows.mean(0)), axis=0)
    print("\n  Only differences between points matter for the posterior. Largest "
          "deviation\n  from the mean difference: "
          + ", ".join(f"{d} {s:.4f}" for (d, _), s in zip(LIKELIHOODS.values(), spread)))


if __name__ == "__main__":
    main()
