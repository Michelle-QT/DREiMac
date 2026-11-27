import numpy as np
import pytest

from dreimac import CircularCoords, ProjectiveCoords, ToroidalCoords
from dreimac.utils import GeometryUtils
from test.test_toroidal_correctness import product_torus


def unit_circle(n=32):
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack((np.cos(angles), np.sin(angles)))


@pytest.mark.parametrize("model_type", [CircularCoords, ToroidalCoords, ProjectiveCoords])
def test_transform_reuses_the_fitted_coordinates(model_type):
    if model_type is ToroidalCoords:
        points = product_torus(8)
        points[:, 2:] += 0.35 * points[:, :2]
        fit_kwargs = {"cocycle_idxs": [0, 1], "standard_range": False}
    else:
        points = unit_circle()
        fit_kwargs = {"proj_dim": 1, "save_projections": True} if model_type is ProjectiveCoords else {}

    model = model_type(points, len(points))
    training = np.asarray(model.get_coordinates(0.65, **fit_kwargs))
    query = np.asarray(model.transform(points))
    distances = GeometryUtils.get_csm(points[model.landmark_indices], points)
    np.testing.assert_allclose(model.transform(distances, distance_matrix=True), query, atol=1e-10)
    nearby = np.asarray(model.transform(points + 1e-4))

    if model_type is ProjectiveCoords:
        np.testing.assert_allclose(query, training, atol=1e-10)
        np.testing.assert_allclose(np.abs(np.sum(query * nearby, axis=1)), 1, atol=1e-6)
    else:
        np.testing.assert_allclose(np.exp(1j * query), np.exp(1j * training), atol=1e-10)
        np.testing.assert_allclose(np.exp(1j * nearby), np.exp(1j * query), atol=1e-3)

    with pytest.raises(ValueError, match="not covered"):
        model.transform(np.full((1, points.shape[1]), 100.0))


def test_transform_after_fit_from_precomputed_distances():
    points = unit_circle()
    distances = GeometryUtils.get_ssm(points)
    model = CircularCoords(distances, 16, distance_matrix=True)
    with pytest.raises(ValueError, match="get_coordinates"):
        model.transform(distances[:16], distance_matrix=True)

    training = model.get_coordinates()
    with pytest.raises(ValueError, match="distance_matrix=True"):
        model.transform(points)
    np.testing.assert_allclose(
        np.exp(1j * model.transform(distances[model.landmark_indices], distance_matrix=True)),
        np.exp(1j * training),
        atol=1e-10,
    )


def test_projective_transform_requires_saved_projections_from_latest_fit():
    points = unit_circle()
    model = ProjectiveCoords(points, 16)
    model.get_coordinates(proj_dim=1, save_projections=True)
    model.get_coordinates(proj_dim=1)
    with pytest.raises(ValueError, match="save_projections=True"):
        model.transform(points)
