
import pytest

sklearn = pytest.importorskip("sklearn")

from sklearn.utils import get_tags

from pygam import (
    ExpectileGAM,
    GammaGAM,
    InvGaussGAM,
    LinearGAM,
    LogisticGAM,
    PoissonGAM,
    GAM,
)


@pytest.mark.parametrize(
    ("gam_class", "expected_type"),
    [
        (GAM, None),
        (LinearGAM, "regressor"),
        (LogisticGAM, "classifier"),
        (PoissonGAM, "regressor"),
        (GammaGAM, "regressor"),
        (InvGaussGAM, "regressor"),
        (ExpectileGAM, "regressor"),
    ],
)
def test_sklearn_estimator_tags(gam_class, expected_type):
    tags = get_tags(gam_class())
    assert tags.estimator_type == expected_type
