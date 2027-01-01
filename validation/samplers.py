"""
Runs the same analysis with dynesty and with Nautilus, and compares the results.

    python validation/samplers.py                         # six files of configs/, ~10 min
    python validation/samplers.py configs/wCDM.yaml
"""

import argparse
import contextlib
import io
import os
import sys
import tempfile
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from SERTAO.config import load_config, load_model
from SERTAO.engine import LikelihoodEngine
from SERTAO.MCMC import run_mcmc

FILES = ["LCDM", "LCDM_neutrinos", "scalar_field_run", "examples/curvature",
         "examples/rsd", "examples/fs_desi"]


def run(path, sampler, nlive, pool):
    """{parameter: (mean, std)}, log Z, its error, effective samples and time."""
    c = load_config(path, sampler=sampler, nlive=nlive)
    model   = load_model(c.model)
    engine  = LikelihoodEngine(c.datasets, os.path.join(ROOT, "data"), fixed_params=c.fixed,
                               compress_sne=c.compress_sne)
    options = {**c.sampler, "sampler": c.sampler["name"]}
    del options["name"]
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as out, contextlib.redirect_stdout(io.StringIO()):
        r = run_mcmc(engine, model.H_model, c.priors, c.name, c.datasets, output_dir=out,
                     pool=pool, pre_check=getattr(model, "pre_check", None), **options)
    w = r["weights"] / r["weights"].sum()
    m = w @ r["samples"]
    s = np.sqrt(w @ (r["samples"] - m)**2)
    return (dict(zip(r["param_names"], zip(m, s))), r["logZ"], r["logZerr"],
            1 / np.sum(w**2), time.monotonic() - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="*", help="YAML files (default: six of configs/)")
    parser.add_argument("--pool", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    files = args.files or [os.path.join(ROOT, "configs", f"{f}.yaml") for f in FILES]
    worst = 0.0
    for path in files:
        (a, za, ea, na, ta), (b, zb, eb, nb, tb) = (
            run(path, "dynesty", 500, args.pool), run(path, "nautilus", None, args.pool))
        print(f"{os.path.relpath(path, ROOT)}\n  {'':<11} {'dynesty':>22} {'nautilus':>22}  "
              "difference/sigma")
        for k in a:
            pull  = (b[k][0] - a[k][0]) / b[k][1]
            worst = max(worst, abs(pull))
            print(f"  {k:<11} " + " ".join(f"{m:>11.5g} ± {s:<8.3g}" for m, s in (a[k], b[k]))
                  + f"  {pull:+.2f}")
        print(f"  {'log Z':<11} {za:>11.3f} ± {ea:<8.3f} {zb:>11.3f} ± {eb:<8.3f}  "
              f"{(zb - za) / np.hypot(ea, eb):+.2f}")
        print(f"  {'samples':<11} {na:>22,.0f} {nb:>22,.0f}\n  {'time':<11} {ta:>20.0f} s {tb:>20.0f} s\n",
              flush=True)
    print(f"Largest difference of a parameter: {worst:.2f} sigma")


if __name__ == "__main__":
    main()
