"""Every test starts from the same process-wide settings."""

import pytest

from alphaswarm.analytics.metrics import ANN, set_periods_per_year
from alphaswarm.expr import kernels, ops


@pytest.fixture(autouse=True)
def _clean_globals():
    set_periods_per_year(ANN)
    ops.set_backend("numba" if kernels.HAVE_NUMBA else "numpy")
    yield
    set_periods_per_year(ANN)
