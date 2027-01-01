"""
Entry point for SERTAO cosmological analyses.

Usage
-----
    python run.py configs/LCDM.yaml
    python run.py configs/examples/pantheon_plus.yaml --nlive 500
    python run.py configs/LCDM.yaml --pool 8       # one run, 8 processes: faster
    python run.py configs/LCDM.yaml --sampler nautilus --pool 8
    mpirun -np 4 python run.py configs/LCDM.yaml   # 4 independent runs
    python run.py --model LCDM          # same as configs/LCDM.yaml

The YAML file defines the analysis: model, datasets, parameters and sampler.
See SERTAO/config.py for the format and configs/examples/ for one example per
dataset. The configuration used is saved with the chains.

Arguments
---------
--sampler NAME   dynesty or nautilus. If it is not the one of the file, its
              options are the defaults
--nlive, --dlogz, --n-eff, --output   Replace the values of the file
--pool N      Share the likelihood evaluations of the run among N processes
--no-resume   Start fresh even if a checkpoint exists. A checkpoint created by
              a different configuration is refused unless this is given.
--debug       Print which dataset rejected a point

Adding a new model
------------------
1. Create  theory_models/my_model.py  with  H_model  and  PRIORS
2. Create  configs/my_model.yaml
3. Run     python run.py configs/my_model.yaml
"""

import argparse
import os
import sys

# One BLAS thread per process: the matrices are small, and MPI processes with
# several threads each compete for the same cores. Must precede numpy.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

# ── Make sure SERTAO package and theory_models are importable ────
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)


def config_path(config, model):
    """The given file, or configs/<model>.yaml."""
    return config or os.path.join(_HERE, "configs", f"{model}.yaml")


def main():
    parser = argparse.ArgumentParser(
        description="SERTAO — cosmological parameter estimation",
    )
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("config", nargs="?", help="YAML file, e.g. configs/LCDM.yaml")
    what.add_argument("--model", help="Shortcut for configs/<MODEL>.yaml")
    parser.add_argument("--sampler", choices=("dynesty", "nautilus"),
                        help="Sampler of this run (default: the one of the file)")
    parser.add_argument("--nlive", type=int, help="Number of live points")
    parser.add_argument("--dlogz", type=float, help="dynesty: stopping Δ log Z")
    parser.add_argument("--n-eff", type=float,
                        help="nautilus: effective samples of the posterior")
    parser.add_argument("--output", help="Output directory for chains")
    parser.add_argument("--pool", type=int, default=1, metavar="N",
                        help="Processes sharing one run (default: 1)")
    parser.add_argument("--no-resume", action="store_true",
                        help="Start fresh, ignoring any existing checkpoint")
    parser.add_argument("--debug", action="store_true",
                        help="Print which dataset rejected each point")
    args = parser.parse_args()
    if args.pool < 1:
        parser.error("--pool must be >= 1")

    from SERTAO.config import ConfigError, load_config, load_model
    from SERTAO.engine import LikelihoodEngine
    from SERTAO.MCMC   import CheckpointMismatch, mpi_world, run_mcmc

    rank = mpi_world()[1]

    def stop(message):
        """Exit with the message, printed once under MPI."""
        sys.exit(f"\n  [SERTAO] {message}" if rank == 0 else 1)

    try:
        cfg = load_config(config_path(args.config, args.model), sampler=args.sampler,
                          nlive=args.nlive, dlogz=args.dlogz, n_eff=args.n_eff,
                          output=args.output)
    except ConfigError as exc:
        stop(exc)
    if rank == 0:
        for note in cfg.notes:
            print(f"\n  [SERTAO] WARNING: {note}\n")

    model  = load_model(cfg.model)
    engine = LikelihoodEngine(
        datasets=cfg.datasets,
        data_dir=os.path.join(_HERE, "data"),
        fixed_params=cfg.fixed,
        compress_sne=cfg.compress_sne,
    )

    options = dict(cfg.sampler)
    try:
        run_mcmc(
            engine        = engine,
            H_model       = model.H_model,
            priors        = cfg.priors,
            analysis_name = cfg.name,
            datasets      = cfg.datasets,
            output_dir    = cfg.output,
            sampler       = options.pop("name"),
            pool          = args.pool,
            resume        = not args.no_resume,
            pre_check     = getattr(model, "pre_check", None),
            debug         = args.debug,
            run_config    = cfg.to_yaml(),
            **options,
        )
    except CheckpointMismatch as exc:
        stop(f"Not resuming: {exc}")


if __name__ == "__main__":
    main()
