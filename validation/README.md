# Validation

| Script | What it does | Time |
|---|---|---|
| `desi_dr2.py` | Runs SERTAO on nine cases of Table V of the DESI DR2 paper ([arXiv:2503.14738](https://arxiv.org/abs/2503.14738)) | ~10 min |
| `w0wa_grid.py` | w0waCDM with BAO alone on a grid, without a sampler | ~15 s |
| `compare_cobaya.py` | r_d and χ² against Cobaya + CLASS at fixed cosmologies | ~1 min |

The first two need no extra package. `compare_cobaya.py` needs `cobaya`, `classy` and the data that `cobaya-install` downloads (see the top of the file).

## DESI DR2, published and reproduced

Priors of the paper: uniform in Ωm, h·r_d, Ωk, w0 and wa, with w0 + wa < 0. Here Ωm includes neutrinos, and BBN is ω_b = 0.02218 ± 0.00055, which is not the *Planck* value of the `BBN` dataset. Means and 68% limits, with 500 live points:

| Model, data | Parameter | DESI DR2 | SERTAO |
|---|---|---|---|
| ΛCDM, BAO | Ωm | 0.2975 ± 0.0086 | 0.2975 ± 0.0086 |
| | h·r_d [Mpc] | 101.54 ± 0.73 | 101.50 ± 0.72 |
| ΛCDM, BAO + BBN | Ωm | 0.2977 ± 0.0086 | 0.2979 ± 0.0085 |
| | H0 | 68.51 ± 0.58 | 68.53 ± 0.59 |
| ΛCDM + Ωk, BAO | Ωm | 0.293 ± 0.012 | 0.292 ± 0.012 |
| | Ωk | 0.025 ± 0.041 | 0.028 ± 0.042 |
| wCDM, BAO | Ωm | 0.2969 ± 0.0089 | 0.2970 ± 0.0094 |
| | w | −0.916 ± 0.078 | −0.919 ± 0.081 |
| wCDM, BAO + Pantheon+ | Ωm | 0.2976 ± 0.0087 | 0.2974 ± 0.0091 |
| | w | −0.914 ± 0.040 | −0.913 ± 0.040 |
| wCDM, BAO + Union3 | Ωm | 0.2973 ± 0.0091 | 0.2974 ± 0.0085 |
| | w | −0.866 ± 0.052 | −0.866 ± 0.050 |
| w0waCDM, BAO | Ωm | 0.352 +0.041 −0.018 | 0.359 +0.036 −0.018 |
| | w0 | −0.48 +0.35 −0.17 | −0.42 +0.30 −0.15 |
| | wa | < −1.34 | < −1.57 |
| w0waCDM, BAO + Pantheon+ | Ωm | 0.298 +0.025 −0.011 | 0.301 +0.021 −0.012 |
| | w0 | −0.888 +0.055 −0.064 | −0.885 +0.057 −0.062 |
| | wa | −0.17 ± 0.46 | −0.20 ± 0.45 |
| w0waCDM, BAO + Union3 | Ωm | 0.328 +0.019 −0.014 | 0.328 +0.019 −0.015 |
| | w0 | −0.70 ± 0.11 | −0.70 ± 0.11 |
| | wa | −0.99 ± 0.57 | −0.98 ± 0.57 |

The largest difference is 0.26σ, in w0waCDM with BAO alone, and it is sampling noise. On a grid (`w0wa_grid.py`) the same posterior gives:

| | DESI DR2 | Grid |
|---|---|---|
| Ωm | 0.352 | 0.353 |
| w0 | −0.48 | −0.47 |
| wa | < −1.34 | < −1.35 |

This posterior is broad and cut by the prior. In 13 runs with 200 live points (6 of them with longer random walks), its mean w0 scattered by 0.12σ around the grid value, and by 0.3σ in the worst one, with no bias. For a posterior like this one, combine several runs with `mpirun`.

## Cobaya + CLASS

Largest differences over eight cosmologies, which include (w0, wa) = (−0.45, −1.7) and Ωk = ±0.05, with Cobaya 3.6.2 and CLASS 3.4.1:

| Quantity | Difference |
|---|---|
| r_d | 2 × 10⁻⁵ (relative) |
| χ² of DESI DR2 BAO | 0.03 |
| χ² of Union3 | 0.001 |
| χ² of DES-Dovekie, up to a constant | 0.003 |
| χ² of Pantheon+, with the same 1590 light curves | 0.02 |

In a run, `Pantheon+` uses 1580 light curves, and Cobaya and DESI use 1590: SERTAO leaves out 10 SH0ES calibrators with z > 0.01. The script therefore shows a variation of about 1 in χ². The effect on w0 and wa is below 0.1σ.
