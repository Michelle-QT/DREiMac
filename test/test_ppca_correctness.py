import numpy as np
import pytest

from dreimac.utils import EquivariantPCA, PPCA


MODES = ("direct", "exponential", "one-by-one")


@pytest.fixture
def class_map():
    data = np.random.default_rng(42).normal(size=(12, 4))
    return data / np.linalg.norm(data, axis=1, keepdims=True)


def fit(api, data, target, mode):
    if api == "estimator":
        model = PPCA(target, mode)
        coordinates = model.fit_transform(data)
        return coordinates, model.variance
    result = EquivariantPCA.ppca(data, target, mode)
    return result["X"], result["variance"]


@pytest.mark.parametrize("mode", MODES)
def test_saved_fit_matches_transform(class_map, mode):
    model = PPCA(1, mode)
    fitted = model.fit_transform(class_map, save=True)
    transformed = model.transform(class_map)
    assert fitted.shape == transformed.shape == (12, 2)
    np.testing.assert_allclose(transformed, fitted)


@pytest.mark.parametrize("mode", MODES)
def test_saved_full_dimension_fit_is_identity(class_map, mode):
    model = PPCA(3, mode)
    np.testing.assert_array_equal(model.fit_transform(class_map, save=True), class_map)
    np.testing.assert_array_equal(model.transform(class_map), class_map)


def test_transform_requires_a_saved_fit(class_map):
    model = PPCA(1)
    with pytest.raises(ValueError, match="fit.*save"):
        model.transform(class_map)
    model.fit_transform(class_map, save=True)
    model.fit_transform(class_map)
    with pytest.raises(ValueError, match="fit.*save"):
        model.transform(class_map)


@pytest.mark.parametrize("api", ["estimator", "static"])
def test_one_by_one_supports_projective_dimension_zero(class_map, api):
    coordinates, _ = fit(api, class_map, 0, "one-by-one")
    assert coordinates.shape == (12, 1)
    np.testing.assert_allclose(np.abs(coordinates), 1)


@pytest.mark.parametrize("api", ["estimator", "static"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("target", [-1, 4])
def test_invalid_projective_dimension_is_rejected(class_map, api, mode, target):
    with pytest.raises(ValueError, match="projective dimension"):
        fit(api, class_map, target, mode)


@pytest.mark.parametrize("api", ["estimator", "static"])
@pytest.mark.parametrize("mode", MODES)
def test_null_projection_reports_affected_sample(api, mode):
    data = np.array([[1, 0], [1, 0], [1, 0], [0, 1]], dtype=float)
    with pytest.raises(ValueError, match=r"undefined.*samples.*\[3\]"):
        fit(api, data, 0, mode)


def test_transform_rejects_a_null_projection():
    model = PPCA(0, "direct")
    model.fit_transform(np.array([[1, 0.0], [1, 0.0]]), save=True)
    with pytest.raises(ValueError, match=r"undefined.*samples.*\[0\]"):
        model.transform(np.array([[0, 1.0]]))


@pytest.mark.parametrize("api", ["estimator", "static"])
def test_complex_variance_is_invariant_under_a_unitary_basis_change(api):
    angles = np.linspace(0.35, 0.9, 12)
    data = np.column_stack((np.cos(angles), np.sin(angles)))
    _, _, right = np.linalg.svd(data, full_matrices=False)
    expected = np.mean(np.arcsin(np.abs(data @ right[-1])) ** 2)
    for basis_change in (np.ones(2), np.array([1, 1j])):
        _, variance = fit(api, data * basis_change, 1, "one-by-one")
        np.testing.assert_allclose(variance, [expected])


@pytest.mark.parametrize("api", ["estimator", "static"])
def test_undefined_variance_below_target_does_not_invalidate_coordinates(api):
    data = np.eye(2)
    coordinates, variance = fit(api, data, 1, "one-by-one")
    np.testing.assert_array_equal(coordinates, data)
    np.testing.assert_allclose(variance, [np.pi**2 / 8])
