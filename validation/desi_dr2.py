"""
Reproduces the DESI DR2 constraints of Table V of arXiv:2503.14738.

    python validation/desi_dr2.py                 # all cases, ~10 min with 8 cores
    python validation/desi_dr2.py --list
    python validation/desi_dr2.py w0wa_desi_pp    # one case
    python validation/desi_dr2.py --sampler nautilus     # ~15 min

The setup is the one of the paper: uniform priors on Omega_m, h r_d, Omega_k,
w0 and wa, the condition w0 + wa < 0, one neutrino of 0.06 eV included in
Omega_m and, when BBN is used, omega_b = 0.02218 ± 0.00055. This differs from
the BBN dataset of SERTAO, which has the Planck omega_b.

SERTAO samples H0 and integrates r_d, so for BAO without BBN the points are
reweighted from a uniform prior on H0 to a uniform prior on h r_d.
"""

import argparse
import contextlib
import importlib
import io
import os
import sys
import tempfile

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from likelihoods.BBN import BBNLikelihood
from SERTAO.engine import LikelihoodEngine
from SERTAO.MCMC import run_mcmc

OMEGA_B = 0.049          # irrelevant without BBN: only h r_d matters
W0WA = {"w0": (-3.0, 1.0), "wa": (-3.0, 2.0)}
MB, MCAL = {"M_B": (-21.0, -18.0)}, {"Mcal": (-20.0, -17.0)}

# name: (model, datasets, extra priors, published {parameter: (mean, +, -)})
# An upper limit at 68% is (limit, None, None)
CASES = {
    "lcdm_desi": ("LCDM", ["BAO_DESI_DR2"], {}, {
        "Omega_m": (0.2975, 0.0086, 0.0086), "hrd": (101.54, 0.73, 0.73)}),
    "lcdm_desi_bbn": ("LCDM", ["BAO_DESI_DR2", "BBN"], {}, {
        "Omega_m": (0.2977, 0.0086, 0.0086), "H0": (68.51, 0.58, 0.58)}),
    "curved_desi": ("LCDM", ["BAO_DESI_DR2"], {"Omega_k": (-0.3, 0.3)}, {
        "Omega_m": (0.293, 0.012, 0.012), "Omega_k": (0.025, 0.041, 0.041)}),
    "wcdm_desi": ("wCDM", ["BAO_DESI_DR2"], {"w0": (-3.0, 1.0)}, {
        "Omega_m": (0.2969, 0.0089, 0.0089), "w0": (-0.916, 0.078, 0.078)}),
    "wcdm_desi_pp": ("wCDM", ["BAO_DESI_DR2", "Pantheon+"],
                     {"w0": (-3.0, 1.0), **MB}, {
        "Omega_m": (0.2976, 0.0087, 0.0087), "w0": (-0.914, 0.040, 0.040)}),
    "wcdm_desi_union3": ("wCDM", ["BAO_DESI_DR2", "Union3"],
                         {"w0": (-3.0, 1.0), **MCAL}, {
        "Omega_m": (0.2973, 0.0091, 0.0091), "w0": (-0.866, 0.052, 0.052)}),
    "w0wa_desi": ("w0waCDM", ["BAO_DESI_DR2"], W0WA, {
        "Omega_m": (0.352, 0.041, 0.018), "w0": (-0.48, 0.35, 0.17),
        "wa": (-1.34, None, None)}),
    "w0wa_desi_pp": ("w0waCDM", ["BAO_DESI_DR2", "Pantheon+"], {**W0WA, **MB}, {
        "Omega_m": (0.298, 0.025, 0.011), "w0": (-0.888, 0.055, 0.064),
        "wa": (-0.17, 0.46, 0.46)}),
    "w0wa_desi_union3": ("w0waCDM", ["BAO_DESI_DR2", "Union3"], {**W0WA, **MCAL}, {
        "Omega_m": (0.328, 0.019, 0.014), "w0": (-0.70, 0.11, 0.11),
        "wa": (-0.99, 0.57, 0.57)}),
}


def matter_domination(p):
    return p.get("w0", -1.0) + p.get("wa", 0.0) < 0.0


def run(name, nlive=None, pool=8, sampler="dynesty"):
    """GetDist samples of one case, with the parameters of the paper."""
    from getdist import MCSamples
    model, datasets, extra, _ = CASES[name]
    H_model = importlib.import_module(f"theory_models.{model}").H_model
    bbn     = "BBN" in datasets
    priors  = {"H0": (20.0, 150.0), "Omega_cdm": (0.01, 0.95),
               **({"Omega_b": (0.01, 0.15)} if bbn else {}), **extra}
    engine  = LikelihoodEngine(datasets, os.path.join(ROOT, "data"),
                               fixed_params={} if bbn else {"Omega_b": OMEGA_B})
    if bbn:
        engine.bbn = BBNLikelihood(0.02218, 0.00055)
    with tempfile.TemporaryDirectory() as out, \
            contextlib.redirect_stdout(io.StringIO()):
        options = {"nlive": nlive or 500, "dlogz": 0.05} if sampler == "dynesty" else {
            "nlive": nlive}
        r = run_mcmc(engine, H_model, priors, name, datasets, output_dir=out, pool=pool,
                     pre_check=matter_domination, sampler=sampler, **options)

    keep = r["weights"] > 1e-12 * r["weights"].max()
    x, w = r["samples"][keep], r["weights"][keep]
    p    = dict(zip(r["param_names"], x.T))
    d    = engine.derived(x, priors, H_model)
    p["hrd"]     = p["H0"] / 100.0 * d["rd"]
    p["Omega_m"] = d["Omega_m"] + 0.06 / 93.14 / (p["H0"] / 100.0)**2
    if not bbn:
        # d(h r_d)/dH0 with the other parameters fixed
        i, eps = r["param_names"].index("H0"), 0.01
        lo, hi = x.copy(), x.copy()
        lo[:, i] *= 1.0 - eps
        hi[:, i] *= 1.0 + eps
        hrd = [y[:, i] / 100.0 * engine.derived(y, priors, H_model)["rd"]
               for y in (lo, hi)]
        w = w * (hrd[1] - hrd[0]) / (2.0 * eps * p["H0"])
    names = [k for k in ("Omega_m", "H0", "hrd", "Omega_k", "w0", "wa") if k in p]
    with contextlib.redirect_stdout(io.StringIO()):
        return MCSamples(samples=np.array([p[k] for k in names]).T, weights=w,
                         loglikes=-r["loglikes"][keep], names=names, sampler="nested",
                         ranges={k: v for k, v in priors.items() if k in names})


def summary(name, samples):
    """Lines: parameter, published, this work and difference in sigmas."""
    stats = samples.getMargeStats()
    lines, worst = [], 0.0
    for k, (mean, up, down) in CASES[name][3].items():
        q   = stats.parWithName(k)
        lim = q.limits[0]
        if up is None:
            here = samples.confidence(k, 0.68)
            # An upper limit has no published error: use the width of the posterior
            pull = (here - mean) / q.err
            text = f"< {mean:<18}", f"< {here:.3g}"
        else:
            pull = (q.mean - mean) / (0.5 * (up + down))
            text = (f"{mean} +{up} -{down}",
                    f"{q.mean:.4g} +{lim.upper - q.mean:.2g} -{q.mean - lim.lower:.2g}")
        worst = max(worst, abs(pull))
        lines.append(f"  {name:<17} {k:<8} {text[0]:<24} {text[1]:<26} {pull:+.2f}")
    return "\n".join(lines), worst


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("cases", nargs="*", help="default: all")
    parser.add_argument("--list", action="store_true", help="show the cases")
    parser.add_argument("--sampler", choices=("dynesty", "nautilus"), default="dynesty")
    parser.add_argument("--nlive", type=int, help="default: 500, or 2000 with nautilus")
    parser.add_argument("--pool", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    unknown = [c for c in args.cases if c not in CASES]
    if args.list or unknown:
        print("Cases:", *CASES, sep="\n  ")
        sys.exit(f"unknown: {', '.join(unknown)}" if unknown else 0)

    print(f"  {'case':<17} {'':<8} {'DESI DR2':<24} {'SERTAO':<26} difference/sigma")
    worst = 0.0
    for name in args.cases or CASES:
        text, pull = summary(name, run(name, args.nlive, args.pool, args.sampler))
        worst = max(worst, pull)
        print(text, flush=True)
    print(f"\n  Largest difference: {worst:.2f} sigma")


if __name__ == "__main__":
    main()
