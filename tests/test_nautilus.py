"""
Tests of the Nautilus sampler: exact evidences and posteriors, checkpoints,
processes, and the choice of the sampler.

Run
---
    python tests/test_nautilus.py
    python -m pytest tests/test_nautilus.py
"""

import contextlib
import io
import os
import signal
import subprocess
import sys
import tempfile
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from SERTAO import MCMC
from SERTAO.engine import LikelihoodEngine
from SERTAO.nautilus_run import NautilusRun
from SERTAO.priors import Gaussian, Prior
from SERTAO.samplers import sampler_options
from theory_models.LCDM import H_model

PRIORS = {"H0": (60.0, 80.0), "Omega_b": (0.03, 0.07)}
CHECKPOINT = "T_checkpoint_rank0.h5"
PARAMS = ("params: {H0: [60, 80], Omega_b: [0.03, 0.07], Omega_cdm: 0.26, Omega_k: 0, "
          "sum_m: 0.06, nu_masses: single, Neff: 3.044}")


def H_partial(z, p):
    """LCDM without a solution for H0 < 65."""
    return H_model(z, p) if p["H0"] > 65.0 else np.full(np.shape(z), np.nan)


def H_other(z, p):
    """Same parameters, different physics."""
    return 1.01 * H_model(z, p)


def H_never(z, p):
    """A model without any solution."""
    return np.full(np.shape(z), np.nan)


def _engine(datasets=("BBN", "CC"), fixed=None):
    return LikelihoodEngine(datasets, os.path.join(ROOT, "data"), fixed_params=fixed)


def _run(out, datasets=("BBN", "CC"), priors=PRIORS, H=H_model, fixed=None, **kw):
    kw = {"sampler": "nautilus", "nlive": 200, "n_eff": 500, **kw}
    if kw["sampler"] == "dynesty":
        kw = {**kw, "nlive": 40, "n_eff": None, "dlogz": 1.0}
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        res = MCMC.run_mcmc(_engine(datasets, fixed), H, priors, "T", list(datasets),
                            output_dir=out, **kw)
    return {**res, "stdout": text.getvalue()}


def _files(out):
    return {f: open(os.path.join(out, f), "rb").read() for f in sorted(os.listdir(out))}


def _refused(out, word, **change):
    """The run must stop, name the difference and leave all files untouched."""
    before = _files(out)
    try:
        _run(out, **change)
    except MCMC.CheckpointMismatch as exc:
        assert word in str(exc) and "--no-resume" in str(exc), str(exc)
    else:
        raise AssertionError(f"checkpoint accepted after changing {change}")
    assert _files(out) == before, "files modified by a refused run"


def _raises(kind, word, function, *args, **kw):
    try:
        function(*args, **kw)
    except kind as exc:
        assert word in str(exc), str(exc)
    else:
        raise AssertionError(f"accepted: {args} {kw}")


def _script(config, out, *args, **env):
    env = {k: v for k, v in {**os.environ, **env}.items()
           if not k.startswith(("OMPI_", "PMIX_", "PRTE_")) or k in env}
    return subprocess.run([sys.executable, os.path.join(ROOT, "run.py"), config,
                           "--output", out, *args], capture_output=True, text=True,
                          timeout=300, env=env)


# ── Options ───────────────────────────────────────────────────────

def test_options_of_each_sampler():
    assert sampler_options({}) == {"name": "dynesty", "nlive": 300, "dlogz": 0.1,
                                   "method": "rwalk"}
    assert sampler_options({"name": "nautilus"}) == {
        "name": "nautilus", "nlive": 2000, "n_eff": 10000, "f_live": 0.01,
        "discard_exploration": True}
    assert sampler_options({"name": "nautilus", "f_live": "1e-3"})["f_live"] == 1e-3
    for given, word in (({"name": "nautilos"}, "nautilus"),
                        ({"name": "nautilus", "dlogz": 0.1}, "option of dynesty"),
                        ({"name": "nautilus", "method": "unif"}, "option of dynesty"),
                        ({"n_eff": 1000}, "option of nautilus"),
                        ({"name": "nautilus", "neff": 1000}, "n_eff"),
                        ({"name": "nautilus", "n_eff": 3.044}, "neutrinos"),
                        ({"name": "nautilus", "nlive": 20}, "nlive"),
                        ({"name": "nautilus", "f_live": 0}, "f_live"),
                        ({"name": "nautilus", "f_live": 1.5}, "f_live"),
                        ({"name": "nautilus", "discard_exploration": 1}, "true or false"),
                        ({"name": "nautilus", "n_eff": "many"}, "number"),
                        ({"name": "nautilus", "n_eff": float("nan")}, "n_eff"),
                        ({"nlive": True}, "nlive"), ({"dlogz": 0}, "dlogz"),
                        ({"method": "unfi"}, "unif")):
        _raises(ValueError, word, sampler_options, given)


def test_nautilus_needs_two_parameters():
    _raises(ValueError, "2 sampled parameters", sampler_options, {"name": "nautilus"}, 1)
    with tempfile.TemporaryDirectory() as out:
        _raises(ValueError, "2 sampled parameters", _run, out, priors={"H0": (60.0, 80.0)},
                fixed={"Omega_b": 0.049})
        assert not os.listdir(out)


# ── Results ───────────────────────────────────────────────────────

def _exact(H, priors, n=400):
    """Evidence, means and standard deviations by quadrature on a grid."""
    (a, b), (c, d) = priors.values()
    x = [lo + (hi - lo) * (np.arange(n) + 0.5) / n for lo, hi in ((a, b), (c, d))]
    engine = _engine()
    L = np.array([[np.exp(engine.log_likelihood((h, w), priors, H)) for w in x[1]] for h in x[0]])
    m = [np.sum(L.sum(1 - i) * x[i]) / L.sum() for i in (0, 1)]
    s = [np.sqrt(np.sum(L.sum(1 - i) * (x[i] - m[i])**2) / L.sum()) for i in (0, 1)]
    return np.log(L.mean()), m, s


def test_evidence_and_posterior_are_exact():
    """Against quadrature, with a third of the prior rejected (logL = -inf)."""
    for H, n in ((H_partial, 160), (H_model, 160)):
        logZ, mean, std = _exact(H, PRIORS, n)
        with tempfile.TemporaryDirectory() as out:
            r = _run(out, H=H, nlive=500, n_eff=4000)
        assert 0.01 < r["logZerr"] < 0.0165
        assert abs(r["logZ"] - logZ) < 4.5 * r["logZerr"], (r["logZ"], logZ)
        assert np.isclose(r["weights"].sum(), 1.0)
        for i in range(2):
            m = np.average(r["samples"][:, i], weights=r["weights"])
            s = np.sqrt(np.average((r["samples"][:, i] - m)**2, weights=r["weights"]))
            assert abs(m - mean[i]) < 0.08 * std[i] and abs(s / std[i] - 1) < 0.06, (i, m, s)


def test_gaussian_prior_gives_the_analytic_evidence():
    h2, m, s = 0.7**2, 0.0230, 0.0003                 # prior on omega_b
    d, e = 0.02237, 0.00015                           # BBN likelihood
    priors = {"Omega_b": Gaussian(m / h2, s / h2), "Omega_cdm": (0.2, 0.3)}
    with tempfile.TemporaryDirectory() as out:
        r = _run(out, ("BBN",), priors, fixed={"H0": 70.0}, nlive=500, n_eff=4000)
    logZ = 0.5 * np.log(e**2 / (e**2 + s**2)) - 0.5 * (m - d)**2 / (e**2 + s**2)
    assert abs(r["logZ"] - logZ) < 4.5 * r["logZerr"], (r["logZ"], logZ)
    var  = 1 / (1 / s**2 + 1 / e**2)
    mean = np.average(r["samples"][:, 0] * h2, weights=r["weights"])
    assert abs(mean - var * (m / s**2 + d / e**2)) < 0.08 * np.sqrt(var)


def test_a_model_without_solutions_stops():
    """Nautilus alone would never end."""
    with tempfile.TemporaryDirectory() as out:
        _raises(RuntimeError, "no point", _run, out, H=H_never, nlive=100)


def test_getdist_reads_the_chains():
    """Same means and best fit, and the order of the points has no meaning."""
    from getdist import loadMCSamples
    with tempfile.TemporaryDirectory() as out:
        r = _run(out, H=H_partial, n_eff=3000)
        with contextlib.redirect_stdout(io.StringIO()):
            g = loadMCSamples(os.path.join(out, "T"), no_cache=True)
        with open(os.path.join(out, "T_logZ.txt")) as f:
            assert "nautilus" in f.read()
    assert [p.name for p in g.getParamNames().names] == [*PRIORS, "Omega_m", "omega_b"]
    best = int(np.argmax(r["loglikes"]))
    assert np.isclose(g.getLikeStats().logLike_sample, -r["loglikes"][best], rtol=1e-6)
    for i, (name, limits) in enumerate(PRIORS.items()):
        assert np.isclose(g.mean(name), np.average(r["samples"][:, i], weights=r["weights"]),
                          rtol=1e-5)
        assert (g.ranges.getLower(name), g.ranges.getUpper(name)) == limits
        # GetDist finds no correlation between neighbours
        n_eff = 1 / np.sum(r["weights"]**2)
        assert abs(g.getEffectiveSamplesGaussianKDE(i) / n_eff - 1) < 0.1, name


# ── Checkpoints ───────────────────────────────────────────────────

def test_finished_run_is_reloaded_unchanged():
    with tempfile.TemporaryDirectory() as out:
        a = _run(out)
        before = _files(out)[CHECKPOINT]
        b = _run(out)
        assert "finished run" in b["stdout"] and a["logZ"] == b["logZ"]
        assert np.array_equal(a["samples"], b["samples"])
        assert np.array_equal(a["weights"], b["weights"])
        assert _files(out)[CHECKPOINT] == before


def test_finished_run_can_be_refined():
    """More effective samples continue the run, a smaller f_live needs another one."""
    with tempfile.TemporaryDirectory() as out:
        a = _run(out)
        _refused(out, "f_live", f_live=0.001)
        b = _run(out, n_eff=2000)
        assert "resuming" in b["stdout"] and 1 / np.sum(b["weights"]**2) >= 2000
        rows = set(map(tuple, b["samples"]))
        assert all(tuple(x) in rows for x in a["samples"])
        c = _run(out, n_eff=2000, discard_exploration=False, run_config="with exploration")
        assert len(c["samples"]) > len(b["samples"]) and c["results"].n_like == b["results"].n_like
        assert _files(out)["T.config.yaml"] == b"with exploration"     # the chains changed
        d = _run(out, n_eff=2000)
        assert d["logZ"] == b["logZ"]


def test_changed_configuration_is_refused():
    with tempfile.TemporaryDirectory() as out:
        _run(out)
        _refused(out, "datasets", datasets=("BBN",))
        _refused(out, "priors", priors={**PRIORS, "H0": (50.0, 80.0)})
        _refused(out, "priors", priors={**PRIORS, "H0": Gaussian(70.0, 5.0)})
        _refused(out, "nlive", nlive=300)
        _refused(out, "likelihood", H=H_other)
        _refused(out, "likelihood", fixed={"Omega_cdm": 0.24})


def test_changing_the_sampler_is_refused():
    """Both would write the same chains."""
    for first, second in (("nautilus", "dynesty"), ("dynesty", "nautilus")):
        with tempfile.TemporaryDirectory() as out:
            _run(out, sampler=first)
            _refused(out, f"sampler: {first} -> {second}", sampler=second)
            r = _run(out, sampler=second, resume=False)
            assert "fresh run" in r["stdout"] and second in r["stdout"]
            assert len([f for f in os.listdir(out) if "checkpoint" in f]) == 1
            assert _run(out, sampler=second)["logZ"] == r["logZ"]


def test_unreadable_checkpoint_is_not_overwritten():
    import h5py
    with tempfile.TemporaryDirectory() as out:
        path = os.path.join(out, CHECKPOINT)
        with open(path, "wb") as f:
            f.write(b"not an HDF5 file")
        _refused(out, "cannot be read")
        os.remove(path)
        with h5py.File(path, "w") as f:              # of Nautilus, without SERTAO
            f.create_group("sampler")
        _refused(out, "cannot be read")
        assert "fresh run" in _run(out, resume=False)["stdout"]


def test_checkpoint_does_not_store_the_data():
    with tempfile.TemporaryDirectory() as out:
        _run(out)
        content = _files(out)[CHECKPOINT]
        assert b"LikelihoodEngine" not in content and b"HzTable" not in content


class _Stop(Exception):
    pass


def _nautilus(engine, seed, H=H_model):
    likelihood, prior = MCMC._SERTAOLikelihood(engine, PRIORS, H), Prior(PRIORS)
    MCMC._set_current(likelihood, prior)
    options = sampler_options({"name": "nautilus", "nlive": 200, "n_eff": 500})
    return NautilusRun(MCMC._log_likelihood, MCMC._prior_transform, likelihood, prior,
                       options, seed=seed)


def test_interrupted_run_gives_the_same_result():
    """Stopped in the exploration and in the sampling, it continues the same sequence."""
    engine, wait = _engine(), (NautilusRun.SAVE, NautilusRun.STEP)
    NautilusRun.SAVE, NautilusRun.STEP = 0.0, 0.005       # save after each batch
    try:
        with tempfile.TemporaryDirectory() as out:
            ref = _nautilus(engine, seed=5)
            ref.run(os.path.join(out, "ref.h5"))
            ref = ref.result()
            path, stages = os.path.join(out, "a.h5"), []
            for calls in (350, 1000, 0.97 * ref.calls):
                run = _nautilus(engine, seed=5)
                if os.path.exists(path):
                    assert run.restore(path) == [] and not run.finished
                def save(path, run=run, save=run.save):
                    save(path)
                    if run.sampler.n_like >= calls:
                        raise _Stop
                run.save = save
                try:
                    run.run(path)
                except _Stop:
                    stages.append(bool(run.sampler.explored))
            assert stages == [False, False, True]
            run = _nautilus(engine, seed=99)              # the seed comes from the file
            assert run.restore(path) == []
            run.run(path)
            new = run.result()
            assert new.calls == ref.calls and new.logZ == ref.logZ
            assert np.array_equal(new.samples, ref.samples)
    finally:
        NautilusRun.SAVE, NautilusRun.STEP = wait


def test_a_row_can_be_printed_at_any_moment():
    """When the exploration ends there are no samples, and so no log Z yet."""
    step, NautilusRun.STEP = NautilusRun.STEP, 0.005      # a row after each batch
    try:
        with tempfile.TemporaryDirectory() as out:
            run, text = _nautilus(_engine(), seed=2), io.StringIO()
            run.run(os.path.join(out, "a.h5"), out=text, interval=0.0)
    finally:
        NautilusRun.STEP = step
    rows = [l.split() for l in text.getvalue().splitlines()[3:]]
    assert {r[0] for r in rows} == {"explore", "sample"} and len({len(r) for r in rows}) == 1
    first = next(r for r in rows if r[0] == "sample")
    assert first[-3:] == ["-", "-", "0"], first           # log Z, f_live and N_eff
    assert float(rows[-1][-1]) >= 500


def test_failure_while_saving_keeps_the_previous_checkpoint():
    """Nautilus deletes the file before writing the new one."""
    with tempfile.TemporaryDirectory() as out:
        path = os.path.join(out, "a.h5")
        run = _nautilus(_engine(), seed=1)
        run.run(path)
        before = _files(out)["a.h5"]

        def write(filepath, overwrite=False):
            with open(filepath, "wb") as f:
                f.write(b"half a fi")
            raise OSError("No space left on device")
        run.sampler.write = write
        _raises(OSError, "No space", run.save, path)
        assert _files(out)["a.h5"] == before
        assert _nautilus(_engine(), seed=1).restore(path) == []


def test_killed_process_can_always_be_resumed():
    """SIGKILL at any time, with a checkpoint written after each batch."""
    code = ("import sys; sys.path.insert(0, {tests!r}); import test_nautilus as t; "
            "t.NautilusRun.SAVE = 0.0; t.NautilusRun.STEP = 0.005; t._run({out!r})")
    with tempfile.TemporaryDirectory() as out:
        path, calls = os.path.join(out, CHECKPOINT), []
        for wait in (0.5, 0.91, 1.37, 1.13):
            p = subprocess.Popen([sys.executable, "-c", code.format(tests=os.path.dirname(os.path.abspath(__file__)), out=out)],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            old, limit = os.path.getmtime(path) if calls else 0, time.time() + 60
            while p.poll() is None and time.time() < limit and not (
                    os.path.exists(path) and os.path.getmtime(path) > old):
                time.sleep(0.01)
            time.sleep(wait)
            p.send_signal(signal.SIGKILL)
            error = p.communicate()[1]
            assert p.returncode in (-signal.SIGKILL, 0), error[-500:]
            run = _nautilus(_engine(), seed=0)
            assert run.restore(path) == []
            calls.append(run.sampler.n_like)
        assert calls == sorted(calls) and calls[-1] > calls[0]
        assert "Run complete" in _run(out)["stdout"]
        assert not [f for f in os.listdir(out) if "tmp" in f]


# ── Processes ─────────────────────────────────────────────────────

def test_workers_share_one_run():
    with tempfile.TemporaryDirectory() as out, tempfile.TemporaryDirectory() as serial:
        ref = _run(serial, nlive=300, n_eff=2000)
        r = _run(out, nlive=300, n_eff=2000, pool=2)
        assert "2 workers" in r["stdout"]
        assert [f for f in sorted(os.listdir(out)) if f.endswith(".txt")] == [
            "T_1.txt", "T_logZ.txt"]
        assert abs(r["logZ"] - ref["logZ"]) < 5 * np.hypot(r["logZerr"], ref["logZerr"])
        for i in range(2):
            m = [np.average(x["samples"][:, i], weights=x["weights"]) for x in (r, ref)]
            assert abs(m[0] - m[1]) < 0.15 * np.std(ref["samples"][:, i])
        _refused(out, "datasets", nlive=300, n_eff=2000, datasets=("BBN",))
        assert _run(out, nlive=300, n_eff=2000)["logZ"] == r["logZ"]
        more = _run(out, nlive=300, n_eff=3000, pool=3)   # another number of workers
        assert "resuming" in more["stdout"] and 1 / np.sum(more["weights"]**2) >= 3000


def test_combined_evidence_of_independent_runs():
    """Weighted by n_eff. The error is never below the scatter of the runs."""
    from types import SimpleNamespace as R
    combine = NautilusRun.combine
    one = [R(logZ=-3.0, n_eff=10000.0)]
    assert combine(one) == (-3.0, 0.01)
    logZ, err = combine([R(logZ=np.log(1.0), n_eff=1000.0), R(logZ=np.log(1.01), n_eff=3000.0)])
    assert np.isclose(logZ, np.log(1.0075)) and np.isclose(err, 1 / np.sqrt(4000))
    runs = [R(logZ=z, n_eff=10000.0) for z in (-3.1, -3.0, -2.9)]
    assert np.isclose(combine(runs)[1], 0.1 / np.sqrt(3), rtol=0.02)


def test_mpi_reports_the_combined_evidence():
    import shutil
    if not shutil.which("mpirun"):
        return
    with tempfile.TemporaryDirectory() as out:
        config = os.path.join(out, "c.yaml")
        with open(config, "w") as f:
            f.write("{name: T, model: LCDM, datasets: [BBN, CC], " + PARAMS
                    + ", sampler: {name: nautilus, nlive: 200, n_eff: 500}}")
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("OMPI_", "PMIX_", "PRTE_"))}
        text = subprocess.run(
            ["mpirun", "--oversubscribe", "-np", "2", sys.executable,
             os.path.join(ROOT, "run.py"), config, "--output", out],
            capture_output=True, text=True, timeout=300, check=True, env=env).stdout
        with open(os.path.join(out, "T_logZ.txt")) as f:
            saved = f.read()
        chains = [np.loadtxt(os.path.join(out, f"T_{i}.txt")) for i in (1, 2)]
        assert os.path.exists(os.path.join(out, "T_checkpoint_rank1.h5"))
    each  = [float(l.split()[4]) for l in saved.splitlines() if l.startswith("# chain")]
    total = [float(l.split("=")[1]) for l in saved.splitlines() if "=" in l]
    assert len(each) == 2 and each[0] != each[1] and min(each) <= total[0] <= max(each), saved
    assert "2 runs combined" in text
    assert f"= {2 * min(c[:, 1].min() for c in chains):.4f}" in text


# ── run.py ────────────────────────────────────────────────────────

def test_sampler_is_chosen_in_the_command_line():
    with tempfile.TemporaryDirectory() as out:
        config = os.path.join(out, "c.yaml")
        with open(config, "w") as f:
            f.write("{name: T, model: LCDM, datasets: [BBN, CC], " + PARAMS
                    + ", sampler: {nlive: 40, dlogz: 1}}")
        r = _script(config, out, "--sampler", "nautilus", "--nlive", "200", "--n-eff", "500")
        assert r.returncode == 0, r.stderr[-800:]
        assert "options of dynesty" in r.stdout and "nautilus" in r.stdout
        for word in ("explore", "N_eff", "f_live", "Run complete", "H0"):
            assert word in r.stdout, word
        saved = os.path.join(out, "T.config.yaml")
        with open(saved) as f:
            text = f.read()
        assert "name: nautilus" in text and "nlive: 200" in text and "dlogz" not in text
        again = _script(saved, out)                      # the saved file is complete
        assert again.returncode == 0 and "finished run" in again.stdout, again.stderr[-800:]
        r = _script(config, out)                         # back to the one of the file
        assert r.returncode and "sampler: nautilus -> dynesty" in r.stderr
        r = _script(config, out, "--sampler", "nautilus", "--dlogz", "0.5")
        assert r.returncode and "option of dynesty" in r.stderr


def test_without_nautilus_the_message_says_what_to_install():
    """dynesty does not need it."""
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "nautilus.py"), "w") as f:
            f.write("raise ModuleNotFoundError(\"No module named 'nautilus'\", name='nautilus')\n")
        config = os.path.join(ROOT, "configs", "examples", "cc.yaml")
        out    = os.path.join(tmp, "chains")
        r = _script(config, out, "--sampler", "nautilus", PYTHONPATH=tmp)
        assert r.returncode and "pip install nautilus-sampler" in r.stderr, r.stderr[-500:]
        assert "Traceback" not in r.stderr and not os.path.exists(out)
        r = _script(config, out, "--nlive", "25", "--dlogz", "5", PYTHONPATH=tmp)
        assert r.returncode == 0, r.stderr[-500:]


if __name__ == "__main__":
    fails = 0
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        try:
            fn(); print(f"  PASS  {name}", flush=True)
        except (Exception, SystemExit) as e:
            fails += 1; print(f"  FAIL  {name}  -> {type(e).__name__}: {e}", flush=True)
    print(f"\n  {len(tests)} tests, {fails} failed")
    sys.exit(bool(fails))
