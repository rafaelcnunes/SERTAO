"""
Tests for the YAML run configuration (SERTAO.config, run.py, configs/).

Run
---
    python tests/test_config.py
    python -m pytest tests/test_config.py
"""

import contextlib
import glob
import io
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import run
from SERTAO.config import ConfigError, load_config, load_model
from SERTAO.engine import LikelihoodEngine
from SERTAO.priors import Gaussian

DATA     = os.path.join(ROOT, "data")
CONFIGS  = sorted(glob.glob(os.path.join(ROOT, "configs", "*.yaml")))
EXAMPLES = sorted(glob.glob(os.path.join(ROOT, "configs", "examples", "*.yaml")))

BASE = """
name: T
model: LCDM
datasets: [CC, BBN]
params:
  H0: [60, 80]
  Omega_cdm: 0.26
  Omega_b: [0.03, 0.07]
  Omega_k: 0.0
  sum_m: 0.06
  nu_masses: single
  Neff: 3.044
sampler: {nlive: 40, dlogz: 1}
"""


@contextlib.contextmanager
def _file(text, name="cfg.yaml"):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        yield path


def _load(text, **kw):
    with _file(text) as path:
        return load_config(path, **kw)


def _refused(text, *words):
    try:
        _load(text)
    except ConfigError as exc:
        for w in words:
            assert w in str(exc), f"{w!r} not in: {exc}"
    else:
        raise AssertionError(f"accepted:\n{text}")


def _replace(old, new):
    assert BASE.count(old) == 1, old
    return BASE.replace(old, new)


def _main(*argv):
    old, out = sys.argv, io.StringIO()
    try:
        sys.argv = ["run.py", *argv]
        with contextlib.redirect_stdout(out):
            run.main()
    finally:
        sys.argv = old
    return out.getvalue()


# ================================================================
# Reading
# ================================================================

def test_interval_is_sampled_and_number_is_fixed():
    c = _load(BASE)
    assert (c.name, c.model, c.datasets) == ("T", "LCDM", ["CC", "BBN"])
    assert c.priors == {"H0": (60.0, 80.0), "Omega_b": (0.03, 0.07)}
    assert c.fixed == {"Omega_cdm": 0.26, "Omega_k": 0.0, "sum_m": 0.06,
                       "nu_masses": "single", "Neff": 3.044}
    assert c.sampler == {"name": "dynesty", "nlive": 40, "dlogz": 1.0, "method": "rwalk"}
    assert c.output == "chains"


def test_sampler_and_output_are_optional_and_can_be_overridden():
    text = BASE.split("sampler:")[0]
    c = _load(text)
    assert c.sampler == {"name": "dynesty", "nlive": 300, "dlogz": 0.1, "method": "rwalk"}
    assert c.output == "chains"
    c = _load(_replace("nlive: 40", "nlive: 40, method: unif"))
    assert c.sampler["method"] == "unif" and "method: unif" in c.to_yaml()
    c = _load(BASE + "output: here/\n", nlive=77, dlogz=0.5, output="there")
    assert (c.sampler["nlive"], c.sampler["dlogz"], c.output) == (77, 0.5, "there")


def test_sampler_can_be_chosen():
    """In the file or in the command line, which does not mix their options."""
    nautilus = _replace("{nlive: 40, dlogz: 1}", "{name: nautilus, nlive: 500, n_eff: 3e3}")
    c = _load(nautilus)
    assert c.sampler == {"name": "nautilus", "nlive": 500, "n_eff": 3000, "f_live": 0.01,
                         "discard_exploration": True} and not c.notes
    assert _load(c.to_yaml()).sampler == c.sampler
    c = _load(nautilus, sampler="nautilus", nlive=600)        # the one of the file
    assert (c.sampler["nlive"], c.sampler["n_eff"]) == (600, 3000) and not c.notes
    c = _load(BASE, sampler="nautilus", n_eff=2000)
    assert (c.sampler["nlive"], c.sampler["n_eff"]) == (2000, 2000)
    assert len(c.notes) == 1 and "options of dynesty" in c.notes[0]
    c = _load(nautilus, sampler="dynesty")
    assert c.sampler == {"name": "dynesty", "nlive": 300, "dlogz": 0.1, "method": "rwalk"}
    assert not _load(BASE.split("sampler:")[0], sampler="nautilus").notes
    _refused(_replace("nlive: 40", "name: nautilos"), "nautilos", "nautilus")
    _refused(_replace("nlive: 40", "name: nautilus, nlive: 400"), "dlogz", "dynesty")
    _refused(_replace("nlive: 40, dlogz: 1", "name: nautilus, n_eff: 3.044"), "neutrinos")
    one = nautilus.replace("[0.03, 0.07]", "0.05")
    _refused(one, "2 sampled parameters")


def test_scientific_notation_is_a_number():
    """PyYAML reads 1e-3 (no dot) as a string."""
    c = _load(_replace("sum_m: 0.06", "sum_m: [1e-3, 6e-1]"))
    assert c.priors["sum_m"] == (1e-3, 0.6)


def test_fixed_parameters_reach_the_likelihood():
    c = _load(BASE)
    e = LikelihoodEngine(c.datasets, DATA, fixed_params=c.fixed)
    s = LikelihoodEngine(c.datasets, DATA)
    H = load_model(c.model).H_model
    full = {k: 0 for k in ("H0", "Omega_b", "Omega_cdm", "sum_m", "Neff")}
    a = e.log_likelihood([70.0, 0.045], c.priors, H)
    b = s.log_likelihood([70.0, 0.045, 0.26, 0.06, 3.044], full, H)
    assert np.isfinite(a) and a == b


# ================================================================
# Refused configurations
# ================================================================

def test_every_parameter_must_be_listed():
    _refused(_replace("  Neff: 3.044\n", ""), "Neff", "3.044")
    _refused(_replace("  Omega_k: 0.0\n", ""), "Omega_k: 0.0", "every model")
    _refused(_replace("  nu_masses: single\n", ""), "nu_masses: single")
    _refused(_replace("  Omega_b: [0.03, 0.07]\n", ""), "Omega_b: [0.02, 0.08]")
    _refused(_replace("model: LCDM", "model: wCDM"), "w0")
    for data, par in (("Pantheon+", "M_B: [-21"), ("Pantheon+SHOES", "M_B: [-21"),
                      ("Union3", "Mcal: [-20"), ("RSD", "sigma8: [0.5"),
                      ("FS_DESI", "sigma8: [0.5")):
        _refused(_replace("[CC, BBN]", f"[{data}, BBN]"), par, data)


def test_background_parameters_are_required_from_any_model():
    """The engine would fill them with Planck values without saying so."""
    import types
    model = types.ModuleType("theory_models.incomplete")
    model.PRIORS, model.H_model = {"H0": (60, 80)}, lambda z, p: p["H0"] * (1 + z)
    sys.modules[model.__name__] = model
    try:
        text = _replace("model: LCDM", "model: incomplete")
        assert set(_load(text).params) == {
            "H0", "Omega_cdm", "Omega_b", "Omega_k", "sum_m", "nu_masses", "Neff"}
        _refused(text.replace("  Omega_b: [0.03, 0.07]\n", ""), "Omega_b")
        _refused(text.replace("  Omega_cdm: 0.26\n", ""), "Omega_cdm")
    finally:
        del sys.modules[model.__name__]


def test_unused_parameters_are_refused():
    _refused(BASE.replace("  Neff", "  w0: -1\n  Neff"), "w0", "not used")
    _refused(BASE.replace("  Neff", "  M_B: [-20, -19]\n  Neff"), "M_B", "not used")
    _refused(_replace("  H0:", "  H_0:"), "H_0", "H0")


def test_typos_are_refused_with_a_suggestion():
    _refused(_replace("[CC, BBN]", "[CC, BBN, BAO_DESI_DR3]"), "BAO_DESI_DR3", "BAO_DESI_DR2")
    _refused(_replace("[CC, BBN]", "[CC, BBN, CMB]"), "CMB θ*")
    _refused(_replace("model: LCDM", "model: LCMD"), "LCMD", "LCDM")
    _refused(_replace("sampler:", "sampelr:"), "sampelr", "sampler")
    _refused(_replace("nlive:", "n_live:"), "n_live", "nlive")


def test_bad_values_are_refused():
    for bad in ("[80, 60]", "[60, 60]", "[60]", "[60, 70, 80]", "seventy", "yes",
                "[60, .inf]", ".nan", "{min: 60, max: 80}", ""):
        _refused(_replace("H0: [60, 80]", f"H0: {bad}"), "H0")
    for old, new, word in (("nlive: 40", "nlive: 0", "nlive"),
                           ("nlive: 40", "nlive: 40, method: unfi", "unif"),
                           ("nlive: 40", "nlive: 40.5", "nlive"),
                           ("dlogz: 1", "dlogz: -1", "dlogz"),
                           ("name: T", "name: a/b", "name"),
                           ("name: T\n", "", "name"),
                           ("[CC, BBN]", "CC", "datasets"),
                           ("[CC, BBN]", "[]", "datasets"),
                           ("[CC, BBN]", "[CC, CC]", "CC")):
        _refused(_replace(old, new), word)
    fixed = _replace("[60, 80]", "70").replace("[0.03, 0.07]", "0.05")
    _refused(fixed, "sampled")


def test_repeated_keys_are_refused():
    """PyYAML silently keeps the last one."""
    _refused(_replace("  Neff", "  H0: [50, 90]\n  Neff"), "H0", "line")


def test_broken_files_are_refused():
    _refused("name: [T", "line")
    _refused("", "empty")
    _refused("- a\n- b\n", "name")
    try:
        load_config("/nonexistent/cfg.yaml")
    except ConfigError as exc:
        assert "/nonexistent/cfg.yaml" in str(exc)
    else:
        raise AssertionError("missing file accepted")


def test_incompatible_datasets_are_refused():
    for data in ("BAO_DESI_DR1, BAO_DESI_DR2", "FS_DESI, BAO_DESI_DR2",
                 "Pantheon+, Union3", "Pantheon+, Pantheon+SHOES"):
        _refused(_replace("[CC, BBN]", f"[{data}]"), "simultaneously")


def test_values_the_model_cannot_use_are_refused():
    _refused(_replace("sum_m: 0.06", "sum_m: [-0.1, 0.6]"), "sum_m")


def test_model_without_radiation_is_refused_if_the_sound_horizon_is_used():
    import types
    model = types.ModuleType("theory_models.no_radiation")
    model.PRIORS  = {}
    model.H_model = lambda z, p: p["H0"] * np.sqrt(0.3 * (1 + z)**3 + 0.7)
    sys.modules[model.__name__] = model
    try:
        text = _replace("model: LCDM", "model: no_radiation")
        _load(text)                                             # CC and BBN: fine
        for data in ("BAO_DESI_DR2", "BAO_DESI_DR1", "BAO_2D", "CMB θ*",
                     "CMB_PR4", "CMB_PR4_ACT_SPT"):
            _refused(text.replace("[CC, BBN]", f"[{data}]"), "radiation")
    finally:
        del sys.modules[model.__name__]


# ================================================================
# Curvature, neutrino masses and Gaussian priors
# ================================================================

def test_curvature_can_be_sampled():
    c = _load(_replace("Omega_k: 0.0", "Omega_k: [-0.3, 0.3]"))
    assert c.priors["Omega_k"] == (-0.3, 0.3)


def test_a_model_that_ignores_curvature_is_refused():
    """Curved distances with a flat H(z) would be inconsistent."""
    import types
    from theory_models.LCDM import PRIORS, H_model
    model = types.ModuleType("theory_models.flat_only")
    model.PRIORS  = PRIORS
    model.H_model = lambda z, p: H_model(z, {**p, "Omega_k": 0.0})
    sys.modules[model.__name__] = model
    try:
        text = _replace("model: LCDM", "model: flat_only")
        assert _load(text).fixed["Omega_k"] == 0.0
        for value in ("0.01", "[-0.3, 0.3]", "{mean: 0, sigma: 0.01}"):
            _refused(text.replace("Omega_k: 0.0", f"Omega_k: {value}"),
                     "Omega_k", "flat_only")
    finally:
        del sys.modules[model.__name__]


def test_neutrino_mass_configuration():
    for cfg in ("single", "degenerate", "normal", "inverted"):
        text = _replace("nu_masses: single", f"nu_masses: {cfg}").replace(
            "sum_m: 0.06", "sum_m: [0.11, 0.6]")
        c = _load(text)
        assert c.fixed["nu_masses"] == cfg and f"nu_masses: {cfg}" in c.to_yaml()
    _refused(_replace("nu_masses: single", "nu_masses: invertd"), "inverted")
    _refused(_replace("nu_masses: single", "nu_masses: 3"), "degenerate")
    _refused(_replace("nu_masses: single", "nu_masses: [0, 1]"), "degenerate")
    # The measured splittings give a minimum sum of masses
    inverted = _replace("nu_masses: single", "nu_masses: inverted")
    _refused(inverted, "sum_m", "inverted", "0.09")
    _refused(inverted.replace("sum_m: 0.06", "sum_m: [0.06, 0.6]"), "0.09")
    _refused(inverted.replace("sum_m: 0.06", "sum_m: {mean: 0.12, sigma: 0.01}"),
             "0.09", "min")
    # also in a model that turns errors into nan
    _refused(inverted.replace("model: LCDM", "model: scalar_field_run").replace(
        "  H0:", "  lambda_phi: [0.01, 2]\n  n_pot: 2\n  H0:"), "sum_m", "0.09")


def test_neutrino_masses_reach_the_likelihood():
    lnL = []
    for cfg in ("single", "degenerate"):
        c = _load(_replace("nu_masses: single", f"nu_masses: {cfg}").replace(
            "[CC, BBN]", "[CMB θ*]").replace("sum_m: 0.06", "sum_m: 0.6"))
        e = LikelihoodEngine(c.datasets, DATA, fixed_params=c.fixed)
        lnL.append(e.log_likelihood([67.0, 0.0498], c.priors, load_model("LCDM").H_model))
    assert np.all(np.isfinite(lnL)) and abs(lnL[0] - lnL[1]) > 1e-3


def test_gaussian_prior():
    c = _load(_replace("H0: [60, 80]", "H0: {mean: 73.04, sigma: 1.04}"))
    assert c.priors["H0"] == Gaussian(73.04, 1.04)
    c = _load(_replace("H0: [60, 80]", "H0: {mean: 73, sigma: 1e0, min: 60, max: 80}"))
    assert c.priors["H0"] == Gaussian(73.0, 1.0, 60.0, 80.0)
    # The saved configuration is the same analysis
    for prior in ("{mean: 73.04, sigma: 1.04}", "{mean: 73, sigma: 1, min: 60}"):
        a = _load(_replace("H0: [60, 80]", f"H0: {prior}"))
        assert _load(a.to_yaml()) == a

    for wrong, word in (("{mean: 73}", "sigma"), ("{sigma: 1}", "mean"),
                        ("{mean: 73, sigma: 0}", "sigma"),
                        ("{mean: 73, sigma: -1}", "sigma"),
                        ("{mean: 73, sigma: 1, min: 80, max: 60}", "min"),
                        ("{mean: 73, sigma: 1, max: 60}", "mean"),
                        ("{mean: 73, sigm: 1}", "sigma"),
                        ("{mean: 73, sigma: x}", "number"), ("{}", "mean")):
        _refused(_replace("H0: [60, 80]", f"H0: {wrong}"), "H0", word)
    # The tails must be acceptable for the model
    _refused(_replace("sum_m: 0.06", "sum_m: {mean: 0.1, sigma: 0.05}"), "sum_m", "min")
    _load(_replace("sum_m: 0.06", "sum_m: {mean: 0.1, sigma: 0.05, min: 0}"))


def test_run_with_a_gaussian_prior():
    text = _replace("H0: [60, 80]", "H0: {mean: 73.04, sigma: 1.04}").replace(
        "[CC, BBN]", "[BBN]")
    with _file(text) as path, tempfile.TemporaryDirectory() as out:
        shown = _main(path, "--output", out)
        assert "73.04" in shown and "1.04" in shown         # printed in the header
        assert "finished run" in _main(path, "--output", out)
        with _file(text.replace("1.04", "1.05")) as other:
            try:
                _main(other, "--output", out)
            except SystemExit as exc:
                assert "priors" in str(exc)
            else:
                raise AssertionError("checkpoint accepted")


def test_bbn_with_cmb_gives_a_warning():
    assert not _load(BASE).notes
    for cmb in ("CMB θ*", "CMB_PR4", "CMB_PR4_ACT_SPT"):
        notes = _load(_replace("[CC, BBN]", f"[{cmb}, BBN]")).notes
        assert len(notes) == 1 and "BBN" in notes[0] and cmb in notes[0], cmb


def test_cmb_with_another_neff_gives_a_warning():
    """The compressions assume N_eff = 3.044, but say nothing if it changes."""
    for cmb in ("CMB θ*", "CMB_PR4", "CMB_PR4_ACT_SPT"):
        text = _replace("[CC, BBN]", f"[CC, {cmb}]")
        assert not _load(text).notes
        for value in ("[2, 4]", "4.0", "{mean: 3.0, sigma: 0.2}"):
            notes = _load(text.replace("Neff: 3.044", f"Neff: {value}")).notes
            assert len(notes) == 1 and "N_eff" in notes[0] and cmb in notes[0], notes
    assert not _load(BASE.replace("Neff: 3.044", "Neff: [2, 4]")).notes


# ================================================================
# Files shipped in configs/
# ================================================================

REFERENCE = {"H0": 67.36, "Omega_cdm": 0.26442, "Omega_b": 0.0493, "sum_m": 0.10,
             "Neff": 3.044, "sigma8": 0.81, "M_B": -19.42, "Mcal": -19.0,
             "Omega_k": 0.001, "w0": -0.95, "wa": -0.1, "lambda_phi": 0.5, "n_pot": 2.0}


def test_shipped_configs_run():
    assert CONFIGS and EXAMPLES
    names = [load_config(p).name for p in CONFIGS + EXAMPLES]
    assert len(set(names)) == len(names), "two files would share their outputs"
    for path in CONFIGS + EXAMPLES:
        c = load_config(path)
        theta = [REFERENCE[k] for k in c.priors]
        for t, v in zip(theta, c.priors.values()):
            lo, hi = (v.min, v.max) if isinstance(v, Gaussian) else v
            assert lo < t < hi, path
        e = LikelihoodEngine(c.datasets, DATA, fixed_params=c.fixed)
        logL = e.log_likelihood(theta, c.priors, load_model(c.model).H_model)
        assert np.isfinite(logL), path


def test_every_model_and_dataset_has_a_config():
    models = {f[:-3] for f in os.listdir(os.path.join(ROOT, "theory_models"))
              if f.endswith(".py") and not f.startswith("_")}
    assert {os.path.basename(p)[:-5] for p in CONFIGS} == models
    text = "".join(open(p, encoding="utf-8").read() for p in EXAMPLES)
    for d in LikelihoodEngine._KNOWN_DATASETS:
        assert d in text, f"no example with {d}"
    for option in ("Omega_k:    [", "mean:", "nu_masses:  normal"):
        assert option in text, f"no example with {option}"


# ================================================================
# run.py
# ================================================================

def test_run_saves_the_configuration_it_used():
    with _file(BASE) as path, tempfile.TemporaryDirectory() as out:
        text = _main(path, "--output", out, "--nlive", "45")
        assert "fresh run" in text
        saved = os.path.join(out, "T.config.yaml")
        a, b = load_config(saved), load_config(path, nlive=45, output=out)
        assert a == b and list(a.params) == list(b.params)
        before = open(saved, encoding="utf-8").read()
        assert "code:" in before

        # The saved file repeats the analysis; a finished run keeps it as is
        assert "finished run" in _main(saved)
        assert open(saved, encoding="utf-8").read() == before

        # A refused run does not touch it
        try:
            _main(path, "--output", out, "--nlive", "50")
        except SystemExit as exc:
            assert "nlive: 45 -> 50" in str(exc)
        else:
            raise AssertionError("different nlive accepted")
        assert open(saved, encoding="utf-8").read() == before


def test_changing_a_fixed_parameter_refuses_the_checkpoint():
    with _file(BASE) as path, tempfile.TemporaryDirectory() as out:
        _main(path, "--output", out)
        with _file(_replace("Omega_cdm: 0.26", "Omega_cdm: 0.27")) as other:
            try:
                _main(other, "--output", out)
            except SystemExit as exc:
                assert "fixed parameters" in str(exc)
            else:
                raise AssertionError("checkpoint accepted")


def test_configuration_errors_are_reported_without_traceback():
    with _file(_replace("H0: [60, 80]", "H0: [80, 60]")) as path:
        for argv in ([path], ["--model", "nothing"]):
            try:
                _main(*argv)
            except SystemExit as exc:
                assert "[SERTAO]" in str(exc)
            else:
                raise AssertionError(argv)


def test_rsd_with_growth_rate_gives_a_warning():
    text = _replace("H0:", "sigma8: [0.5, 1]\n  H0:").replace("[CC, BBN]", "%s")
    assert any("RSD and f" in n for n in _load(text % "[RSD, f, BBN]").notes)
    assert not _load(text % "[RSD, BBN]").notes


def test_full_supernova_covariance_can_be_requested():
    sne = _replace("[CC, BBN]", "[Pantheon+, BBN]").replace(
        "  H0:", "  M_B: [-21, -18]\n  H0:")
    assert _load(sne).compress_sne is True
    c = _load(sne + "compress_sne: false\n")
    assert c.compress_sne is False and "compress_sne: false" in c.to_yaml()
    _refused(sne + "compress_sne: 3\n", "compress_sne")

    H = load_model("LCDM").H_model
    lnL, err = [], []
    for compress in (True, False):
        e = LikelihoodEngine(c.datasets, DATA, fixed_params=c.fixed,
                             compress_sne=compress)
        x = {"M_B": -19.4, "H0": 68.0, "Omega_b": 0.048}
        x = [x[k] for k in c.priors]
        lnL.append(e.log_likelihood(x, c.priors, H))
        err.append(e.sne_compression_error(x, c.priors, H))
    assert 0 < abs(lnL[0] - lnL[1]) < 5e-3
    assert np.isclose(err[0], 2 * abs(lnL[0] - lnL[1]), rtol=1e-3) and err[1] == 0.0
    # DES_Dovekie has no M_B: it is marginalised analytically
    c = load_config(os.path.join(ROOT, "configs", "LCDM.yaml"))
    e = LikelihoodEngine(c.datasets, DATA, fixed_params=c.fixed)
    assert e.sne_compression_error([68.0, 0.255, 0.048], c.priors, H) < 5e-3
    # Nothing to compress
    e = LikelihoodEngine(["CC"], DATA, fixed_params=c.fixed)
    assert e.sne_compression_error([68.0, 0.255, 0.048], c.priors, H) is None


def test_one_blas_thread_per_process():
    """Several MPI processes with many threads each are ~5 times slower."""
    import subprocess
    code = "import run, os; print(os.environ['OMP_NUM_THREADS'])"
    env = {k: v for k, v in os.environ.items() if not k.endswith("_NUM_THREADS")}
    def out(**extra):
        return subprocess.run([sys.executable, "-c", code], cwd=ROOT, text=True,
                              env={**env, **extra}, capture_output=True,
                              check=True).stdout.strip()
    assert out() == "1"
    assert out(OMP_NUM_THREADS="3") == "3"       # the user's choice is kept


def test_model_shortcut_uses_the_file_in_configs():
    path = run.config_path(None, "LCDM")
    assert os.path.samefile(path, os.path.join(ROOT, "configs", "LCDM.yaml"))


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
