# ============================================================
# Pantheon+ & SH0ES likelihood
# arXiv:2112.04510
# ============================================================

from likelihoods.PP import PantheonPlusLikelihood


class PantheonPlusSHOESLikelihood(PantheonPlusLikelihood):
    """
    Pantheon+ with the SH0ES Cepheid calibrators, which fix M_B and hence H0.

    The modulus of the calibrators is their Cepheid distance; they are kept
    at any redshift.
    """

    CALIBRATORS = True
