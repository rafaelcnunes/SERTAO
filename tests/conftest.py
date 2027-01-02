"""For pytest. Each file of this folder can also be run directly, e.g. python tests/test_physics.py"""

import pytest


@pytest.fixture(params=["DR1", "DR2"])
def release(request):
    """Of the BAO of DESI, in test_likelihoods.py."""
    return request.param
