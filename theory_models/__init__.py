"""
theory_models/
--------------
Each module defines the physics of one cosmological model:
    H_model    H(z, p) in km/s/Mpc
    PRIORS     its parameters {name: (min, max)}, with default priors
    pre_check  optional, pre_check(p) -> bool; False rejects the point

What to run (datasets, parameters, sampler) goes in a file of configs/.
"""
