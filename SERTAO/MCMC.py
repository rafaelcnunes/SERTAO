"""
Runs of SERTAO: sampler, checkpoints and chains.
----------------------------------
The sampler is dynesty (in this file) or Nautilus (nautilus_run.py); their
options are in samplers.py.

With dynesty, a table is printed every print_interval seconds:

  iter     H0  Omega_cdm  Omega_b     M_B  chi2_eff     logZ  ΔlogZ    calls
  -----------------------------------------------------------------------
   150   67.41     0.2638   0.0493  -19.32    23.87   -12.44  0.821    6,240

Fields: iter = dead points collected; params = values of the ejected
point; chi2_eff = -2 ln L; logZ = running evidence; ΔlogZ = remaining
evidence (stops when < dlogz); calls = total likelihood evaluations.
"""

import numpy as np
import dynesty
import multiprocessing
import os
import re
import sys
import contextlib
import threading
import time
import warnings
from datetime import datetime

from SERTAO.nautilus_run import NautilusRun
from SERTAO.priors import Gaussian, Prior, limits
from SERTAO.samplers import (CHECKPOINTS, METHODS, CheckpointMismatch, Result,
                             checkpoint_differences, effective_samples,
                             sampler_options, some_points)


# ================================================================
# Stdout suppression
# ================================================================

@contextlib.contextmanager
def _suppress_stdout():
    """
    Redirect sys.stdout to /dev/null for the duration of the block.

    IMPORTANT: the _LiveMonitor thread must capture the real stdout
    BEFORE this context manager is entered, otherwise its print()
    calls are also silenced.
    """
    with open(os.devnull, "w") as devnull:
        old, sys.stdout = sys.stdout, devnull
        try:
            yield
        finally:
            sys.stdout = old


# ================================================================
# Likelihood
# ================================================================

class _SERTAOLikelihood:
    """ln L(theta), picklable so that it can be sent to the worker processes."""

    def __init__(self, engine, priors, H_model, pre_check=None, debug=False):
        self._engine    = engine
        self._priors    = priors
        self._H_model   = H_model
        self._pre_check = pre_check
        self._debug     = debug

    def __call__(self, theta):
        return self._engine.log_likelihood(
            theta, self._priors, self._H_model,
            pre_check=self._pre_check, debug=self._debug,
        )


class _Current:
    """
    Likelihood and prior of this process. The samplers only see _log_likelihood
    and _prior_transform, which are pickled by name: neither the checkpoints
    nor the messages to the workers carry the data.
    """
    likelihood = prior = None


def _set_current(likelihood, prior):
    _Current.likelihood, _Current.prior = likelihood, prior


def _log_likelihood(theta):
    return _Current.likelihood(theta)


def _prior_transform(u):
    return _Current.prior(u)


# ================================================================
# Live monitor
# ================================================================

class _LiveMonitor:
    """
    Background thread that prints a live parameter table.

    Fix for stdout suppression
    --------------------------
    _suppress_stdout() swaps sys.stdout to /dev/null while dynesty
    runs.  Any print() inside the thread would therefore be silenced.

    The fix: capture the real stdout object at construction time and
    write directly to it — bypassing whatever sys.stdout points to
    at the moment each row is printed.
    """

    COL_WIDTH = 9

    def __init__(self, sampler, param_names, nlive, dlogz,
                 real_stdout, print_interval=30.0):
        self._sampler       = sampler
        self._param_names   = param_names
        self._nlive         = nlive
        self._dlogz         = dlogz
        self._out           = real_stdout      # captured before suppress
        self._print_interval = print_interval
        self._ndim          = len(param_names)

        self._stop          = threading.Event()
        self._thread        = threading.Thread(target=self._run, daemon=True)
        self._last_print    = 0.0
        self._last_iter     = -1
        self._header_done   = False
        self._t0            = None

    def start(self):
        self._t0 = time.monotonic()
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)

    def print_final(self):
        state = self._read()
        if state is not None:
            self._print_row(*state)

    # ── internals ─────────────────────────────────────────────────

    def _read(self):
        try:
            res   = self._sampler.results
            it    = int(res.niter)
            if it == 0 or it == self._last_iter:
                return None
            params = res.samples[-1]
            logl   = float(res.logl[-1])
            logz   = float(res.logz[-1])

            # Remaining evidence ΔlogZ: estimated from the live points.
            # dynesty computes this internally as:
            #   delta_logz = logaddexp(0, loglmax_live + logvol - logz)
            # where loglmax_live = max logL among current live points,
            # and logvol is the log of the remaining prior volume.
            #
            # res.logzerr is the *uncertainty* on logZ (sqrt(H/nlive)),
            # NOT the remaining evidence — using it caused the ΔlogZ column
            # to show ~0.1–0.4 throughout instead of decaying to the
            # stopping threshold.
            try:
                logvol   = float(res.logvol[-1])
                loglmax  = float(np.max(res.logl[-self._nlive:]))
                dlogz    = float(np.logaddexp(0.0, loglmax + logvol - logz))
            except Exception:
                dlogz = float(res.logzerr[-1])   # fallback

            ncall  = int(np.sum(res.ncall)) if hasattr(res, "ncall") else it
            return it, params, logl, logz, dlogz, ncall
        except Exception:
            return None

    def _write(self, text):
        """Write directly to the real stdout, bypassing any redirect."""
        try:
            self._out.write(text + "\n")
            self._out.flush()
        except Exception:
            pass

    def _header(self):
        w    = self.COL_WIDTH
        sep  = "-" * (9 + self._ndim * (w + 2) + 42)
        names = [p[:w] for p in self._param_names]
        head  = f"{'iter':>8}  " + "  ".join(f"{n:>{w}}" for n in names)
        head += f"  {'chi2_eff':>9}  {'logZ':>8}  {'ΔlogZ':>6}  {'calls':>8}"
        self._write(sep)
        self._write(head)
        self._write(sep)
        self._header_done = True

    def _print_row(self, it, params, logl, logz, dlogz, ncall):
        if not self._header_done:
            self._header()
        w    = self.COL_WIDTH
        chi2 = -2.0 * logl
        row  = f"{it:>8d}  " + "  ".join(f"{v:>{w}.4f}" for v in params)
        row += f"  {chi2:>9.3f}  {logz:>8.4f}  {dlogz:>6.4f}  {ncall:>8,}"
        self._write(row)
        self._last_iter  = it
        self._last_print = time.monotonic()

    def _run(self):
        # First row: as soon as first dead point exists
        while not self._stop.is_set():
            state = self._read()
            if state is not None:
                self._print_row(*state)
                break
            self._stop.wait(0.5)

        # Subsequent rows: every print_interval seconds
        while not self._stop.is_set():
            self._stop.wait(1.0)
            state = self._read()
            if state is None:
                continue
            if time.monotonic() - self._last_print >= self._print_interval:
                self._print_row(*state)


# ================================================================
# GetDist output
# ================================================================

_LATEX = {
    "H0":         r"H_0",
    "Omega_m":    r"\Omega_m",
    "Omega_cdm":  r"\Omega_{\rm cdm}",
    "Omega_b":    r"\Omega_b",
    "Omega_k":    r"\Omega_k",
    "M_B":        r"M_B",
    "Mcal":       r"M_{\rm cal}",
    "sigma8":     r"\sigma_8",
    "Neff":       r"N_{\rm eff}",
    "sum_m":      r"\Sigma m_\nu",
    "lambda_phi": r"\lambda_\phi",
    "n_pot":      r"n_{\rm pot}",
    "w0":         r"w_0",
    "wa":         r"w_a",
    "omega_b":    r"\omega_b",
    "S8":         r"S_8",
    "rd":         r"r_d",
}


def save_getdist(samples, weights, loglikes, priors, derived=None,
                 root_name="LCDM", chain_id=1, output_dir="chains"):
    """
    Save chains in GetDist format: weight | -ln L | params... | derived...

    `derived` is {name: array}; GetDist marks these names with an asterisk.
    Points without a solution (derived = nan), which have zero weight, are left
    out.

    `loglikes` is +ln L; GetDist expects the opposite sign. The limits of the
    priors go to the .ranges file ("N" = no limit), which GetDist uses to
    correct the densities at the prior edges.
    """
    os.makedirs(output_dir, exist_ok=True)
    base = os.path.join(output_dir, f"{root_name}_{chain_id}")
    derived = derived or {}
    table   = np.column_stack([weights, -loglikes, samples, *derived.values()])
    np.savetxt(f"{base}.txt", table[np.all(np.isfinite(table), axis=1)], fmt="%.8e")
    if chain_id == 1:
        with open(os.path.join(output_dir, f"{root_name}.paramnames"), "w") as f:
            for p in priors:
                f.write(f"{p}\t{_LATEX.get(p, p)}\n")
            for p in derived:
                f.write(f"{p}*\t{_LATEX.get(p, p)}\n")
        with open(os.path.join(output_dir, f"{root_name}.ranges"), "w") as f:
            for p, prior in priors.items():
                lo, hi = (float(x) if np.isfinite(x) else "N" for x in limits(prior))
                f.write(f"{p}\t{lo} {hi}\n")
    return base


# ================================================================
# Sampler and checkpoints
# ================================================================

def _new_sampler(likelihood, prior, nlive, method, pool=None, workers=1):
    _set_current(likelihood, prior)
    sampler = dynesty.NestedSampler(
        loglikelihood=_log_likelihood,
        prior_transform=_prior_transform,
        ndim=len(prior.names),
        nlive=nlive,
        bound="multi",
        pool=pool,
        queue_size=workers,
        **METHODS[method],
    )
    sampler.sertao = {                           # saved with the checkpoint
        "priors":   prior.signature(),
        "datasets": list(likelihood._engine.datasets),
        "method":   method,
    }
    return sampler


def _leftover_chains(output_dir, name, size):
    """Chain files <name>_<i>.txt with i > size."""
    pattern = re.compile(re.escape(name) + r"_(\d+)\.txt")
    found = [pattern.fullmatch(f) for f in sorted(os.listdir(output_dir))]
    return [m.group(0) for m in found if m and int(m.group(1)) > size]


class _DynestyRun:
    """One run of dynesty. NautilusRun has the same interface."""

    def __init__(self, log_likelihood, prior_transform, likelihood, prior, options):
        self._likelihood, self._prior, self._options = likelihood, prior, options
        self.sampler, self.finished = None, False
        self.title     = f"Nested Sampling (dynesty, {options['method']})"
        self.stop_text = f"ΔlogZ < {options['dlogz']}"
        self.legend    = f"chi2_eff = -2 ln L  |  ΔlogZ stops at {options['dlogz']}"

    def restore(self, path):
        """Read a checkpoint. Returns its differences with this analysis, or []."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.sampler = sampler = dynesty.NestedSampler.restore(path)
        self.finished = sampler.added_live
        old = getattr(sampler, "sertao", None)
        if old is None:
            return ["it was created by an earlier version of SERTAO"]
        o = self._options
        diffs = checkpoint_differences(
            {**old, "nlive": sampler.nlive}, self._likelihood, self._prior,
            {k: o[k] for k in ("method", "nlive")},
            some_points(np.array(list(sampler.saved_run["v"]) + list(sampler.live_v)),
                        np.array(list(sampler.saved_run["logl"]) + list(sampler.live_logl))))
        reached = old.get("dlogz", o["dlogz"])
        if sampler.added_live and o["dlogz"] < reached:
            diffs.append(f"dlogz: the run is finished (dlogz = {reached}) "
                         f"and cannot be refined to {o['dlogz']}")
        return diffs

    def run(self, path, workers=None, n_workers=1, out=None, interval=30.0):
        """
        Until the end, saving the state in `path`. The table is written in
        `out`, which is not sys.stdout: it is suppressed.
        """
        o, resuming = self._options, self.sampler is not None
        if not resuming:
            self.sampler = _new_sampler(self._likelihood, self._prior, o["nlive"],
                                        o["method"], workers, n_workers)
        elif workers is not None:
            self.sampler.pool, self.sampler.mapper = workers, workers.map
        self.sampler.queue_size = n_workers
        self.sampler.sertao["dlogz"] = o["dlogz"]
        table = None
        if out is not None:
            table = _LiveMonitor(self.sampler, self._prior.names, o["nlive"], o["dlogz"],
                                 real_stdout=out, print_interval=interval)
            table.start()
        with _suppress_stdout():
            self.sampler.run_nested(dlogz=o["dlogz"], print_progress=False,
                                    checkpoint_file=path, resume=resuming)
        if table is not None:
            table.stop()
            table.print_final()                  # always show the last state

    @property
    def raw(self):
        return self.sampler.results

    def result(self):
        res     = self.sampler.results
        weights = np.exp(res.logwt - res.logz[-1])
        return Result(samples=res.samples, weights=weights, loglikes=res.logl,
                      logZ=float(res.logz[-1]), logZerr=float(res.logzerr[-1]),
                      calls=int(np.sum(res.ncall)), n_eff=effective_samples(weights),
                      niter=int(res.niter))

    @staticmethod
    def combine(results):
        """
        (logZ, error) of independent runs: the mean. merge_runs of dynesty forgets
        the volume of the prior without a solution: log Z is 0.2 too high if it is
        80% of the prior, and 1.5 or more if it is 95%.
        """
        logZ  = np.array([r.logZ for r in results])
        error = np.mean([r.logZerr**2 for r in results])**0.5
        if len(results) > 1:
            error = max(error, logZ.std(ddof=1)) / len(results)**0.5
        return float(logZ.mean()), float(error)


_RUNS = {"dynesty": _DynestyRun, "nautilus": NautilusRun}


# ================================================================
# run_mcmc
# ================================================================

def mpi_world():
    """(communicator, rank, size), or (None, 0, 1) if MPI is not available."""
    try:
        from mpi4py import MPI
    except (ImportError, RuntimeError) as exc:   # RuntimeError: no MPI library
        launched = max(int(os.environ.get(v, 1))
                       for v in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE"))
        if launched > 1:                         # they would write the same files
            raise RuntimeError("mpirun needs mpi4py and an MPI library: "
                               f"{exc}") from None
        return None, 0, 1
    comm = MPI.COMM_WORLD
    return comm, comm.Get_rank(), comm.Get_size()


def run_mcmc(
    engine,
    H_model,
    priors: dict,
    analysis_name: str = "LCDM",
    datasets=None,
    nlive: int = None,
    dlogz: float = None,
    output_dir: str = "chains",
    resume: bool = True,
    pre_check=None,
    debug: bool = False,
    print_interval: float = 30.0,
    run_config=None,
    method: str = None,
    pool: int = 1,
    sampler: str = "dynesty",
    n_eff: float = None,
    f_live: float = None,
    discard_exploration: bool = None,
):
    """
    Run an analysis and save GetDist chains.

    Parameters
    ----------
    engine         : LikelihoodEngine
    H_model        : callable  H(z, p) in km/s/Mpc
    priors         : dict  {param: (min, max) or SERTAO.priors.Gaussian}
    analysis_name  : str
    datasets       : list[str], optional
    nlive          : int   live points. Default 300 with dynesty (>= 500 for
                     publication) and 2000 with nautilus
    dlogz          : float dynesty: stopping delta log Z (default 0.1)
    output_dir     : str
    resume         : bool  continue from the checkpoint, if there is one.
                     Raises CheckpointMismatch if it cannot be read or was
                     created by a different analysis; no file is modified.
    pre_check      : callable  pre_check(p) -> bool, False rejects the point
    debug          : bool  print rejection reasons
    print_interval : float  seconds between live-monitor rows (default 30)
    run_config     : str   text saved as <analysis_name>.config.yaml
    method         : str   dynesty: 'rwalk' (default) or 'unif', see METHODS
    pool           : int   processes sharing the evaluations of this run
    sampler        : str   'dynesty' or 'nautilus', see samplers.py
    n_eff          : float nautilus: effective samples of the posterior, at
                     which the run stops (default 10000)
    f_live         : float nautilus: fraction of the evidence in the live
                     points at which the exploration stops (default 0.01)
    discard_exploration : bool  nautilus: do not use the points of the
                     exploration, which give a small bias (default True)

    Under MPI each rank makes an independent run, with its own chain file and
    checkpoint. The evidence and the best fit reported are those of all runs
    together.

    Returns
    -------
    dict  samples, weights, loglikes (+ln L), param_names, logZ, logZerr,
          results, chain_file, chain_id, rank. logZ and logZerr combine all
          MPI ranks; the other entries belong to this rank. results is that of
          dynesty, or the nautilus.Sampler.
    """

    comm, rank, size = mpi_world()
    use_mpi  = size > 1
    chain_id = rank + 1

    # ── Capture real stdout NOW before any suppression ────────────
    # _suppress_stdout() replaces sys.stdout with /dev/null.
    # The monitor thread must hold a reference to the real file object
    # so its writes bypass the redirect.
    real_stdout = sys.stdout

    # ── Setup ─────────────────────────────────────────────────────
    prior_transform = Prior(priors)
    param_names     = prior_transform.names
    given   = {"nlive": nlive, "dlogz": dlogz, "method": method, "n_eff": n_eff,
               "f_live": f_live, "discard_exploration": discard_exploration}
    options = sampler_options({"name": sampler, **{k: v for k, v in given.items()
                                                   if v is not None}}, len(param_names))

    os.makedirs(output_dir, exist_ok=True)
    checkpoints = {k: os.path.join(output_dir, f"{analysis_name}_checkpoint_rank{rank}{ext}")
                   for k, ext in CHECKPOINTS.items()}
    checkpoint_file = checkpoints.pop(sampler)
    evidence_file   = os.path.join(output_dir, f"{analysis_name}_logZ.txt")

    likelihood = _SERTAOLikelihood(engine, priors, H_model, pre_check, debug)

    _set_current(likelihood, prior_transform)

    run = _RUNS[sampler](_log_likelihood, _prior_transform, likelihood,
                         prior_transform, options)

    # ── Restore the checkpoint ────────────────────────────────────
    resuming, diffs = False, []

    others = {k: f for k, f in checkpoints.items() if os.path.exists(f)}
    if resume and others:                        # the chains have the same names
        diffs = [f"sampler: {k} -> {sampler}" for k in others]
    elif resume and os.path.exists(checkpoint_file):
        try:
            diffs, resuming = run.restore(checkpoint_file), True
        except Exception as exc:
            diffs = [f"{checkpoint_file} cannot be read "
                     f"({type(exc).__name__}: {exc})"]
    if use_mpi:                                  # all ranks stop together
        diffs = [d for rank_diffs in comm.allgather(diffs) for d in rank_diffs]
    if diffs:
        raise CheckpointMismatch(
            f"the checkpoint of '{analysis_name}' in {output_dir}/ does not "
            "match this analysis:\n    "
            + "\n    ".join(dict.fromkeys(diffs))
            + "\n  Use --no-resume to discard it and start over, or change "
              "the name or the output folder to keep both."
        )

    for f in others.values():
        os.remove(f)
    finished = run.finished
    workers  = None
    if pool > 1 and not finished:
        # spawn: safe with threads and MPI. The data is sent only once.
        workers = multiprocessing.get_context("spawn").Pool(
            pool, _set_current, (likelihood, prior_transform))

    if rank == 0 and run_config and not finished:
        with open(os.path.join(output_dir, f"{analysis_name}.config.yaml"), "w",
                  encoding="utf-8") as f:
            f.write(run_config)

    # ── Header ────────────────────────────────────────────────────
    if rank == 0:
        status = ("finished run, reloading results" if finished else
                  "resuming" if resuming else "fresh run")
        sep = "=" * 65
        print(sep)
        print("  SERTAO  ·  Cosmological parameter estimation")
        print(sep)
        print(f"  Analysis   : {analysis_name}")
        print(f"  Parameters : {', '.join(param_names)}")
        for name, prior in priors.items():
            if isinstance(prior, Gaussian):
                print(f"               {name}: Gaussian prior, {prior}")
        if datasets:
            print(f"  Datasets   : {', '.join(datasets)}")
        print(f"  Method     : {run.title}")
        print(f"  Live pts   : {options['nlive']}   |   stop {run.stop_text}")
        runs = "1 run" if size == 1 else f"{size} independent runs"
        print(f"  Processes  : {runs}" + (f", {pool} workers each" if pool > 1 and size > 1
                                          else f", {pool} workers" if pool > 1 else ""))
        print(f"  Checkpoint : {status}")
        print(f"  Output     : {output_dir}/")
        print(sep)
        print(f"  Rows every {print_interval:.0f} s  |  {run.legend}")
        leftover = _leftover_chains(output_dir, analysis_name, size)
        if leftover:
            print(f"  WARNING    : {', '.join(leftover)} left by an earlier run with "
                  "more processes.\n               GetDist would combine them with "
                  "the new chains: move them away.")
        print()
        sys.stdout.flush()

    # ── Run ───────────────────────────────────────────────────────
    t0 = datetime.now()

    if not finished:
        try:
            run.run(checkpoint_file, workers, pool,
                    real_stdout if rank == 0 else None, print_interval)
        finally:
            if workers is not None:
                workers.terminate()
                workers.join()

    elapsed = datetime.now() - t0

    # ── Results ───────────────────────────────────────────────────
    res = run.result()

    chain_file = save_getdist(
        samples=res.samples, weights=res.weights, loglikes=res.loglikes,
        priors=priors, derived=engine.derived(res.samples, priors, H_model),
        root_name=analysis_name,
        chain_id=chain_id, output_dir=output_dir,
    )

    # ── Combine the independent runs ──────────────────────────────
    all_res = comm.gather(res) if use_mpi else [res]
    evidence = None
    if rank == 0:
        evidence = run.combine(all_res)
        with open(evidence_file, "w") as f:
            f.write(f"# Bayesian evidence — {run.title}\n")
            f.write(f"logZ   = {evidence[0]:.6f}\n")
            f.write(f"sigmaZ = {evidence[1]:.6f}\n")
            if use_mpi:
                f.write(f"# from {size} independent runs:\n")
                for i, r in enumerate(all_res, 1):
                    f.write(f"# chain {i} : {r.logZ:.6f} ± {r.logZerr:.6f}\n")
    if use_mpi:
        evidence = comm.bcast(evidence)
    logZ, logZerr = evidence

    # ── Summary ───────────────────────────────────────────────────
    if rank == 0:
        best   = max(all_res, key=lambda r: np.max(r.loglikes))
        ibest  = int(np.argmax(best.loglikes))
        p_best = best.samples[ibest]
        chi2   = -2.0 * float(best.loglikes[ibest])
        sne    = engine.sne_compression_error(p_best, priors, H_model)

        sep = "=" * 65
        print()
        print(sep)
        print("  Run complete ✔")
        print(f"  Wall time  : {elapsed}")
        print(f"  log Z      : {logZ:.4f} ± {logZerr:.4f}"
              + (f"   ({size} runs combined)" if use_mpi else ""))
        if use_mpi:
            each = ", ".join(f"{r.logZ:.3f}" for r in all_res)
            print(f"               {each}   (± {np.mean([r.logZerr for r in all_res]):.3f} each)")
        if res.niter is not None:
            print(f"  Iterations : {sum(r.niter for r in all_res):,}")
        print(f"  Calls      : {sum(r.calls for r in all_res):,}")
        print(f"  Samples    : {sum(r.n_eff for r in all_res):,.0f} effective")
        print()
        print("  Best-fit parameters  (max log L point):")
        for name, val in zip(param_names, p_best):
            print(f"    {name:<14} = {val:.6f}")
        print(f"    {'chi2_eff':<14} = {chi2:.4f}")
        print("  Derived parameters at the same point:")
        for name, val in engine.derived([p_best], priors, H_model).items():
            print(f"    {name:<14} = {val[0]:.6f}")
        if sne is not None and sne > 0.05:
            print(f"\n  WARNING    : the supernova compression changes chi2 by {sne:.3f}"
                  " at the best fit.\n               Set compress_sne: false in the"
                  " YAML file for this model.")
        print()
        print(f"  Chains     : {chain_file}.txt")
        print(f"  Evidence   : {evidence_file}")
        print(sep)

    return {
        "samples":     res.samples,
        "weights":     res.weights,
        "loglikes":    res.loglikes,
        "param_names": param_names,
        "logZ":        logZ,
        "logZerr":     logZerr,
        "results":     run.raw,
        "chain_file":  chain_file,
        "chain_id":    chain_id,
        "rank":        rank,
    }
