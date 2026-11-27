import numpy as np
import pytest

from dreimac.utils import EquivariantPCA, PPCA


@pytest.fixture
def class_map():
    data = np.random.default_rng(42).normal(size=(12, 4))
    return data / np.linalg.norm(data, axis=1, keepdims=True)


@pytest.mark.parametrize("mode,target", [("direct", 3), ("exponential", 1), ("one-by-one", 1)])
def test_saved_fit_matches_transform(class_map, mode, target):
    model = PPCA(target, mode)
    fitted = model.fit_transform(class_map, save=True)
    assert fitted.shape == (12, target + 1)
    np.testing.assert_allclose(model.transform(class_map), fitted)
    if mode == "direct":
        variances = np.linalg.eigvalsh(class_map.T @ class_map)[::-1]
        np.testing.assert_allclose(fitted.T @ fitted, np.diag(variances), atol=1e-12)


def test_transform_requires_a_saved_fit(class_map):
    model = PPCA(1)
    with pytest.raises(ValueError, match="fit.*save"):
        model.transform(class_map)
    model.fit_transform(class_map, save=True)
    model.fit_transform(class_map)
    with pytest.raises(ValueError, match="fit.*save"):
        model.transform(class_map)


@pytest.mark.parametrize("target", [-1, 4])
def test_invalid_projective_dimension_is_rejected(class_map, target):
    with pytest.raises(ValueError, match="projective dimension"):
        PPCA(target).fit_transform(class_map)


def test_one_by_one_normalizes_small_nonzero_projections():
    data = np.array([[1.0, 0.0]] * 4 + [[np.finfo(float).eps / 4, 1.0]])
    coordinates = EquivariantPCA.ppca(data, 0)["X"]
    assert coordinates.shape == (5, 1)
    np.testing.assert_allclose(np.abs(coordinates), 1)


def test_null_projection_reports_affected_sample():
    data = np.array([[1, 0], [1, 0], [1, 0], [0, 1]], dtype=float)
    with pytest.raises(ValueError, match=r"undefined.*samples.*\[3\]"):
        PPCA(0).fit_transform(data)
    model = PPCA(0, "direct")
    model.fit_transform(data[:3], save=True)
    with pytest.raises(ValueError, match=r"undefined.*samples.*\[0\]"):
        model.transform(data[-1:])


def test_complex_variance_is_invariant_under_a_unitary_basis_change():
    angles = np.linspace(0.35, 0.9, 12)
    data = np.column_stack((np.cos(angles), np.sin(angles)))
    _, _, right = np.linalg.svd(data, full_matrices=False)
    expected = np.mean(np.arcsin(np.abs(data @ right[-1])) ** 2)
    for basis_change in (np.ones(2), np.array([1, 1j])):
        result = EquivariantPCA.ppca(data * basis_change, 1)
        np.testing.assert_allclose(result["variance"], [expected])
