"""
Checkpoint / resume and chain output tests for SERTAO.MCMC.

A checkpoint may only be reused by the analysis that created it: same
priors, data, model and sampler settings.

Run
---
    python tests/test_resume.py
    python -m pytest tests/test_resume.py
"""

import contextlib
import io
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import dynesty
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from SERTAO import MCMC
from SERTAO.engine import LikelihoodEngine
from SERTAO.priors import Gaussian, Prior
from SERTAO.samplers import sampler_options
from theory_models.LCDM import H_model

PRIORS = {"H0": (60.0, 80.0), "Omega_b": (0.03, 0.07)}


def H_other(z, p):
    """Same parameters, different physics."""
    return 1.01 * H_model(z, p)


def _run(out, datasets=("BBN", "CC"), priors=PRIORS, H=H_model, fixed=None,
         nlive=40, dlogz=1.0, resume=True, **kw):
    engine = LikelihoodEngine(datasets, os.path.join(ROOT, "data"),
                              fixed_params=fixed)
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        res = MCMC.run_mcmc(engine, H, priors, "T", list(datasets), nlive=nlive,
                            dlogz=dlogz, output_dir=out, resume=resume, **kw)
    res["stdout"] = text.getvalue()
    return res


def _refused(out, word, **change):
    """The run must stop, name the difference and leave all files untouched."""
    read = lambda: {f: open(os.path.join(out, f), "rb").read()
                    for f in sorted(os.listdir(out))}
    before = read()
    try:
        _run(out, **change)
    except MCMC.CheckpointMismatch as exc:
        assert word in str(exc) and "--no-resume" in str(exc), str(exc)
    else:
        raise AssertionError(f"checkpoint accepted after changing {change}")
    assert read() == before, "files modified by a refused run"


def test_finished_run_is_reloaded_unchanged():
    with tempfile.TemporaryDirectory() as out:
        a, b = _run(out), _run(out)
        assert a["logZ"] == b["logZ"]
        assert np.array_equal(a["samples"], b["samples"])


def test_changed_configuration_is_refused():
    with tempfile.TemporaryDirectory() as out:
        _run(out)
        _refused(out, "datasets", datasets=("BBN",))
        _refused(out, "priors", priors={**PRIORS, "H0": (50.0, 80.0)})
        _refused(out, "priors", priors={**PRIORS, "sigma8": (0.5, 1.0)})
        _refused(out, "nlive", nlive=60)
        _refused(out, "likelihood", H=H_other)
        _refused(out, "likelihood", fixed={"Omega_cdm": 0.24})


def test_finished_run_cannot_be_refined_by_resuming():
    """dynesty does nothing when a finished run is resumed."""
    with tempfile.TemporaryDirectory() as out:
        _run(out, dlogz=1.0)
        _refused(out, "dlogz", dlogz=0.1)


def test_no_resume_starts_over():
    with tempfile.TemporaryDirectory() as out:
        _run(out)
        r = _run(out, datasets=("BBN",), resume=False)
        assert "fresh run" in r["stdout"]
        assert _run(out, datasets=("BBN",))["logZ"] == r["logZ"]


def test_interrupted_run_is_continued():
    """Stop a run half way, as a crash would, and resume it."""
    with tempfile.TemporaryDirectory() as out:
        ref = _run(out)
        sampler = MCMC._new_sampler(
            MCMC._SERTAOLikelihood(
                LikelihoodEngine(("BBN", "CC"), os.path.join(ROOT, "data")),
                PRIORS, H_model),
            Prior(PRIORS), 40, "rwalk")
        sampler.run_nested(maxiter=60, add_live=False, print_progress=False)
        partial = np.array(sampler.results.samples)
        path = os.path.join(out, "T_checkpoint_rank0.pkl")
        sampler.save(path)

        _refused(out, "datasets", datasets=("BBN",))
        r = _run(out, dlogz=0.5)          # dlogz may change if not finished
        assert "resuming" in r["stdout"]
        assert len(r["samples"]) > len(partial)
        assert np.array_equal(r["samples"][:60], partial[:60])
        assert abs(r["logZ"] - ref["logZ"]) < 5 * (r["logZerr"] + ref["logZerr"])


def test_workers_share_one_run():
    """pool = n: one chain, resumable with any number of workers."""
    with tempfile.TemporaryDirectory() as out, \
            tempfile.TemporaryDirectory() as serial:
        ref = _run(serial, nlive=100, dlogz=0.1)
        r = _run(out, nlive=100, dlogz=0.1, pool=2)
        assert "2 workers" in r["stdout"]
        assert [f for f in sorted(os.listdir(out)) if f.endswith(".txt")] \
            == ["T_1.txt", "T_logZ.txt"]
        assert abs(r["logZ"] - ref["logZ"]) < 4 * np.hypot(r["logZerr"], ref["logZerr"])
        for i in range(2):
            m = [np.average(x["samples"][:, i], weights=x["weights"]) for x in (r, ref)]
            assert abs(m[0] - m[1]) < 0.5 * np.std(ref["samples"][:, i])
        _refused(out, "datasets", nlive=100, dlogz=0.1, datasets=("BBN",))
        assert _run(out, nlive=100, dlogz=0.1)["logZ"] == r["logZ"]

        # Checkpoint of a serial run, half way, continued by two workers
        path = os.path.join(out, "T_checkpoint_rank0.pkl")
        likelihood = MCMC._SERTAOLikelihood(
            LikelihoodEngine(("BBN", "CC"), os.path.join(ROOT, "data")), PRIORS, H_model)
        s = MCMC._new_sampler(likelihood, Prior(PRIORS), 40, "rwalk")
        s.run_nested(maxiter=60, add_live=False, print_progress=False)
        first = np.array(s.results.samples)
        s.save(path)
        r = _run(out, pool=2)
        assert "resuming" in r["stdout"] and np.array_equal(r["samples"][:60], first[:60])


def test_sampling_method():
    with tempfile.TemporaryDirectory() as out:
        a = _run(out, nlive=100, dlogz=0.1, method="unif")
        assert "unif" in a["stdout"]
        _refused(out, "method", nlive=100, dlogz=0.1, method="rwalk")
        b = _run(out, nlive=100, dlogz=0.1, method="rwalk", resume=False)
        assert abs(a["logZ"] - b["logZ"]) < 4 * np.hypot(a["logZerr"], b["logZerr"])


def test_checkpoint_does_not_store_the_data():
    """The likelihood is rebuilt from the configuration, not unpickled."""
    with tempfile.TemporaryDirectory() as out:
        _run(out)
        with open(os.path.join(out, "T_checkpoint_rank0.pkl"), "rb") as f:
            content = f.read()
        assert b"LikelihoodEngine" not in content and b"HzTable" not in content


def test_independent_runs_are_combined():
    """Four runs give the evidence of one run with four times the live points."""
    runs = []
    with tempfile.TemporaryDirectory() as out:
        for _ in range(4):
            runs.append(_run(out, H=H_partial, nlive=60, dlogz=0.1, resume=False))
    res = [SimpleNamespace(logZ=r["logZ"], logZerr=r["logZerr"]) for r in runs]
    logz, err = MCMC._DynestyRun.combine(res)
    assert MCMC._DynestyRun.combine(res[:1]) == (runs[0]["logZ"], runs[0]["logZerr"])
    assert abs(logz - (-8.0238)) < 4 * err       # exact value, by quadrature
    assert runs[0]["logZerr"] / 2 * 0.8 < err < runs[0]["logZerr"] * 1.2


def test_combined_evidence_with_most_of_the_prior_rejected():
    """merge_runs of dynesty gives log Z + 2.3 here: it forgets the rejected volume."""
    wall, centre, sigma = 0.95, np.array([0.975, 0.5]), np.array([0.0025, 0.05])
    exact = np.log(2 * np.pi) + np.log(sigma).sum()
    def log_likelihood(x):
        return -np.inf if x[0] < wall else -0.5 * np.sum(((x - centre) / sigma)**2)
    runs = []
    for seed in range(6):
        run = MCMC._DynestyRun(None, None, None, None, sampler_options({}))
        run.sampler = dynesty.NestedSampler(log_likelihood, lambda u: u, 2, nlive=200,
                                            rstate=np.random.default_rng(seed))
        run.sampler.run_nested(dlogz=0.1, print_progress=False)
        runs.append(run.result())
    logZ, error = MCMC._DynestyRun.combine(runs)
    assert 0.03 < error < 0.2 and abs(logZ - exact) < 4 * error, (logZ - exact, error)


def test_mpi_reports_the_combined_evidence():
    import shutil
    import subprocess
    if not shutil.which("mpirun"):
        return
    with tempfile.TemporaryDirectory() as out:
        config = os.path.join(out, "c.yaml")
        with open(config, "w") as f:
            f.write("{name: T, model: LCDM, datasets: [BBN, CC], params: "
                    "{H0: [60, 80], Omega_b: [0.03, 0.07], "
                    "Omega_cdm: 0.26, Omega_k: 0, sum_m: 0.06, "
                    "nu_masses: single, Neff: 3.044}}")
        # MPI is already running in this process: do not pass its state on
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("OMPI_", "PMIX_", "PRTE_"))}
        text = subprocess.run(
            ["mpirun", "--oversubscribe", "-np", "2", sys.executable,
             os.path.join(ROOT, "run.py"), config, "--nlive", "40", "--dlogz",
             "1", "--output", out], capture_output=True, text=True, timeout=100,
            check=True, env=env).stdout
        with open(os.path.join(out, "T_logZ.txt")) as f:
            saved = f.read()
        chains = [np.loadtxt(os.path.join(out, f"T_{i}.txt")) for i in (1, 2)]
    each = [float(l.split()[4]) for l in saved.splitlines() if l.startswith("# chain")]
    total = [float(l.split("=")[1]) for l in saved.splitlines() if "=" in l]
    assert len(each) == 2 and len(total) == 2, saved
    assert min(each) - 0.2 < total[0] < max(each) + 0.2
    best = min(c[:, 1].min() for c in chains)            # over all chains
    assert f"= {2 * best:.4f}" in text, (2 * best, text[-900:])


def test_unreadable_checkpoint_is_not_overwritten():
    """It may be a finished run saved by another version of the code."""
    with tempfile.TemporaryDirectory() as out:
        with open(os.path.join(out, "T_checkpoint_rank0.pkl"), "wb") as f:
            f.write(b"not a pickle")
        _refused(out, "cannot be read")
        assert "fresh run" in _run(out, resume=False)["stdout"]


CALLS = []


def _pre_check(p):
    CALLS.append(p["H0"])
    return p["H0"] > 70.0


def test_run_script_uses_the_model_pre_check():
    import types
    import run
    model = types.ModuleType("theory_models.fake_model")
    model.PRIORS, model.H_model, model.pre_check = PRIORS, H_model, _pre_check
    sys.modules[model.__name__] = model
    argv = sys.argv
    with tempfile.TemporaryDirectory() as out:
        config = os.path.join(out, "fake.yaml")
        with open(config, "w") as f:
            f.write("{name: T, model: fake_model, datasets: [BBN, CC], params: "
                    "{H0: [60, 80], Omega_b: [0.03, 0.07], "
                    "Omega_cdm: 0.26, Omega_k: 0, sum_m: 0.06, "
                    "nu_masses: single, Neff: 3.044}}")
        try:
            sys.argv = ["run.py", config, "--nlive", "40", "--dlogz", "1",
                        "--output", out]
            with contextlib.redirect_stdout(io.StringIO()):
                run.main()
        finally:
            sys.argv = argv
            del sys.modules[model.__name__]
        assert CALLS, "pre_check was never called"
        chain = np.loadtxt(os.path.join(out, "T_1.txt"))
        good = chain[:, 1] < 1e10          # -ln L of a rejected point is 1e300
        assert good.any() and np.all(chain[good, 2] > 70.0)


def test_leftover_chains_of_a_larger_run_are_reported():
    with tempfile.TemporaryDirectory() as out:
        open(os.path.join(out, "T_3.txt"), "w").close()
        assert "T_3.txt" in _run(out)["stdout"]
        assert os.path.exists(os.path.join(out, "T_3.txt"))


def H_partial(z, p):
    """LCDM without a solution for H0 < 65."""
    return H_model(z, p) if p["H0"] > 65.0 else np.full(np.shape(z), np.nan)


def test_getdist_reads_the_chains_correctly():
    """Best fit, chi2, means and prior ranges as seen by GetDist, with
    rejected points (logL = -inf) in the chain."""
    from getdist import loadMCSamples
    priors = {"H0": (np.float64(60.0), 80), "Omega_b": (0.03, 0.07)}
    with tempfile.TemporaryDirectory() as out:
        r = _run(out, H=H_partial, priors=priors)
        assert np.any(r["loglikes"] < -1e10), "no rejected point in the chain"
        with contextlib.redirect_stdout(io.StringIO()):
            g = loadMCSamples(os.path.join(out, "T"), no_cache=True)
        best  = int(np.argmax(r["loglikes"]))
        stats = g.getLikeStats()
        assert np.isclose(stats.logLike_sample, -r["loglikes"][best], rtol=1e-6)
        for i, (name, (lo, hi)) in enumerate(priors.items()):
            assert np.isclose(stats.parWithName(name).bestfit_sample,
                              r["samples"][best, i], rtol=1e-6), name
            assert np.isclose(g.mean(name), np.average(r["samples"][:, i],
                                                       weights=r["weights"]), rtol=1e-5)
            assert (g.ranges.getLower(name), g.ranges.getUpper(name)) == (lo, hi), name


def _load_chains(out):
    from getdist import loadMCSamples
    with contextlib.redirect_stdout(io.StringIO()):
        return loadMCSamples(os.path.join(out, "T"), no_cache=True)


def test_derived_parameters_are_in_the_chains():
    """Omega_m, omega_b, S8 and r_d, marked as derived for GetDist."""
    from SERTAO.cosmology import GenericCosmology
    priors = {**PRIORS, "Omega_cdm": (0.2, 0.3), "sigma8": (0.6, 1.0)}
    with tempfile.TemporaryDirectory() as out:
        r = _run(out, ("BBN", "BAO_DESI_DR2", "RSD"), priors, H=H_partial)
        g = _load_chains(out)
        assert "Omega_m" in r["stdout"] and "rd " in r["stdout"]
    assert g.getParamNames().list() == [*priors, "Omega_m", "omega_b", "S8", "rd"]
    assert [p.name for p in g.getParamNames().names if p.isDerived] == [
        "Omega_m", "omega_b", "S8", "rd"]
    p = g.getParams()
    assert np.allclose(p.Omega_m, p.Omega_cdm + p.Omega_b, rtol=1e-6)
    assert np.allclose(p.omega_b, p.Omega_b * (p.H0 / 100)**2, rtol=1e-6)
    assert np.allclose(p.S8, p.sigma8 * np.sqrt(p.Omega_m / 0.3), rtol=1e-6)
    for i in (0, len(p.H0) // 2, -1):
        q = {"H0": p.H0[i], "Omega_cdm": p.Omega_cdm[i], "Omega_b": p.Omega_b[i]}
        c = GenericCosmology(lambda z: H_model(z, q), q["H0"], p.Omega_m[i], q["Omega_b"])
        assert np.isclose(p.rd[i], c.rd_sound_horizon(), rtol=1e-6)


def test_derived_parameters_depend_on_the_analysis():
    """No r_d without data that use it, no S8 without sigma8, and a sampled
    parameter is never replaced by a derived one."""
    with tempfile.TemporaryDirectory() as out:
        _run(out)
        assert _load_chains(out).getParamNames().list() == [*PRIORS, "Omega_m", "omega_b"]
    with tempfile.TemporaryDirectory() as out:
        priors = {**PRIORS, "Omega_m": (0.0, 1.0)}
        _run(out, priors=priors)
        assert _load_chains(out).getParamNames().list() == [*priors, "omega_b"]


def test_prior_transform_has_the_right_quantiles():
    from scipy.stats import norm, truncnorm
    u = np.array([1e-9, 1e-3, 0.16, 0.5, 0.84, 0.999, 1 - 1e-9])
    for prior, ref in (((60.0, 80.0), 60 + 20 * u),
                       (Gaussian(73.0, 1.5), norm(73.0, 1.5).ppf(u)),
                       (Gaussian(0.1, 0.05, 0.0), truncnorm(-2, np.inf, 0.1, 0.05).ppf(u)),
                       (Gaussian(5.0, 2.0, 4.0, 5.5), truncnorm(-0.5, 0.25, 5, 2).ppf(u)),
                       (Gaussian(1.0, 2.0, 1.0), truncnorm(0, np.inf, 1, 2).ppf(u))):
        p = Prior({"a": (0.0, 1.0), "x": prior})
        x = np.array([p(np.array([0.3, ui])) for ui in u])
        assert np.all(x[:, 0] == 0.3) and np.allclose(x[:, 1], ref, rtol=1e-6, atol=1e-12), prior
    for wrong in ((1.0, 0.0), (1.0, -1.0), (1.0, np.nan), (1.0, 1.0, 2.0), (1.0, 1.0, -9.0, 0.0)):
        try:
            Gaussian(*wrong)
        except ValueError:
            continue
        raise AssertionError(f"Gaussian{wrong} accepted")


def test_gaussian_prior_gives_the_analytic_evidence_and_posterior():
    """Gaussian x Gaussian, with the BBN likelihood on omega_b at fixed H0."""
    h2, m, s = 0.7**2, 0.0230, 0.0003                 # prior on omega_b
    d, e = 0.02237, 0.00015                           # BBN likelihood
    for prior in (Gaussian(m / h2, s / h2), Gaussian(m / h2, s / h2, 0.0, 1.0)):
        with tempfile.TemporaryDirectory() as out:
            r = _run(out, ("BBN",), {"Omega_b": prior}, nlive=400, dlogz=0.01,
                     fixed={"H0": 70.0, "Omega_cdm": 0.26})
        # the likelihood is not normalised: L = 1 at the peak
        logZ = (0.5 * np.log(e**2 / (e**2 + s**2)) - 0.5 * (m - d)**2 / (e**2 + s**2))
        assert abs(r["logZ"] - logZ) < 4 * r["logZerr"] + 0.02, (r["logZ"], logZ)
        x   = r["samples"][:, 0] * h2
        var = 1 / (1 / s**2 + 1 / e**2)
        mean = np.average(x, weights=r["weights"])
        assert abs(mean - var * (m / s**2 + d / e**2)) < 0.15 * np.sqrt(var)
        std = np.sqrt(np.average((x - mean)**2, weights=r["weights"]))
        assert abs(std / np.sqrt(var) - 1) < 0.12


def test_run_without_an_mpi_library():
    """
    mpi4py can be installed without an MPI library: importing MPI then raises
    RuntimeError. A single run does not need it. Under mpirun it does, or all
    the processes would write the same files.
    """
    with tempfile.TemporaryDirectory() as tmp:
        os.mkdir(os.path.join(tmp, "mpi4py"))
        open(os.path.join(tmp, "mpi4py", "__init__.py"), "w").close()
        with open(os.path.join(tmp, "mpi4py", "MPI.py"), "w") as f:
            f.write("raise RuntimeError('cannot load MPI library')\n")
        out = os.path.join(tmp, "chains")

        def run(**env):
            return subprocess.run(
                [sys.executable, os.path.join(ROOT, "run.py"),
                 os.path.join(ROOT, "configs", "examples", "cc.yaml"),
                 "--nlive", "25", "--dlogz", "5", "--output", out],
                capture_output=True, text=True, timeout=120,
                env={**os.environ, "PYTHONPATH": tmp, **env})

        r = run(OMPI_COMM_WORLD_SIZE="2")
        assert r.returncode and "mpirun" in r.stderr, r.stderr[-500:]
        assert not os.path.exists(out)
        r = run()
        assert r.returncode == 0 and "Run complete" in r.stdout, r.stderr[-500:]


def test_getdist_reads_the_limits_of_a_gaussian_prior():
    """No limit where the prior has none: GetDist would assume a sharp edge."""
    priors = {"H0": Gaussian(70.0, 2.0), "Omega_b": Gaussian(0.045, 0.002, 0.0)}
    with tempfile.TemporaryDirectory() as out:
        _run(out, priors=priors)
        r = _load_chains(out).ranges
        assert r.getLower("H0") is None and r.getUpper("H0") is None
        assert r.getLower("Omega_b") == 0.0 and r.getUpper("Omega_b") is None
        _refused(out, "priors", priors={**priors, "H0": Gaussian(70.0, 2.5)})
        _refused(out, "priors", priors={**priors, "H0": (60.0, 80.0)})


if __name__ == "__main__":
    fails = 0
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        try:
            fn(); print(f"  PASS  {name}")
        except (Exception, SystemExit) as e:
            fails += 1; print(f"  FAIL  {name}  -> {type(e).__name__}: {e}")
    print(f"\n  {len(tests)} tests, {fails} failed")
    sys.exit(bool(fails))
