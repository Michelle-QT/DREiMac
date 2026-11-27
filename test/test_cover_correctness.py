import numpy as np
import pytest
from scipy.spatial.distance import cdist

from dreimac import (
    CircularCoords,
    ComplexProjectiveCoords,
    LensCoords,
    ProjectiveCoords,
    ToroidalCoords,
)
from dreimac.utils import PartUnity


def cycle_metric(n=16):
    gaps = np.abs(np.arange(n)[:, None] - np.arange(n))
    return np.minimum(gaps, n - gaps)


@pytest.mark.parametrize("perc", [-0.01, 1.01, np.nan, np.inf])
def test_invalid_perc(perc):
    model = CircularCoords(cycle_metric(), 16, distance_matrix=True)
    with pytest.raises(ValueError, match="perc"):
        model.get_coordinates(perc=perc)


def test_open_rips_threshold_at_birth():
    model = CircularCoords(cycle_metric(), 16, distance_matrix=True)
    assert "open Rips threshold" in model.get_cover_radius.__doc__
    at_birth = model.get_coordinates(perc=0, standard_range=False)
    interior = model.get_coordinates(perc=0.5, standard_range=False)
    for values, expected in [(at_birth, 0), (interior, 1)]:
        differences = np.angle(np.exp(1j * np.diff(values, append=values[0])))
        assert abs(differences.sum() / (2 * np.pi)) == pytest.approx(expected)


@pytest.mark.parametrize("rectangular", [False, True])
def test_integer_distances_match_float_distances(rectangular):
    distances = cycle_metric()
    if rectangular:
        distances = np.column_stack((distances, distances[:, 0]))
    outputs = [
        CircularCoords(distances.astype(dtype), 16, distance_matrix=True)
        .get_coordinates(partunity_fn=PartUnity.exp)
        for dtype in (float, int)
    ]
    assert np.isfinite(outputs).all()
    np.testing.assert_allclose(np.exp(1j * outputs[0]), np.exp(1j * outputs[1]))


def test_exponential_partition_normalizes_underflowing_weights():
    landmarks = np.array([[-1.0], [1.0]])
    distances = cdist(landmarks, np.array([[-1.0], [1.0], [0.0]]))
    model = CircularCoords(distances, 2, distance_matrix=True)
    weights, containing_ball = model.get_covering_partition(1.000001, PartUnity.exp)
    np.testing.assert_allclose(weights[:, -1], [0.5, 0.5])
    np.testing.assert_allclose(weights.sum(axis=0), 1)
    assert distances[containing_ball[-1], -1] < 1.000001


@pytest.mark.parametrize("constructor", [CircularCoords, ComplexProjectiveCoords,
                                         LensCoords, ProjectiveCoords, ToroidalCoords])
@pytest.mark.parametrize("n_landmarks", [0, 17])
def test_invalid_landmark_count(constructor, n_landmarks):
    with pytest.raises(ValueError, match="n_landmarks"):
        constructor(cycle_metric(), n_landmarks, distance_matrix=True)


def test_numpy_cocycle_index_matches_python_integer():
    model = CircularCoords(cycle_metric(), 16, distance_matrix=True)
    np.testing.assert_allclose(
        model.get_coordinates(cocycle_idx=np.int64(0)),
        model.get_coordinates(cocycle_idx=0),
    )


@pytest.mark.parametrize("index", [-1, 1, 0.5])
def test_invalid_cocycle_index(index):
    model = CircularCoords(cycle_metric(), 16, distance_matrix=True)
    with pytest.raises((ValueError, TypeError), match="cohomology class index"):
        model.get_coordinates(cocycle_idx=index)


def test_empty_cocycle_selection():
    model = ToroidalCoords(cycle_metric(), 16, distance_matrix=True)
    with pytest.raises(ValueError, match="at least one cocycle index"):
        model.get_coordinates(cocycle_idxs=[])


def test_no_persistent_classes():
    model = CircularCoords(np.array([[0.0]]), 1, distance_matrix=True)
    with pytest.raises(ValueError, match="no persistent cohomology classes"):
        model.get_coordinates()


def test_projective_rejects_uncovered_data_before_fitting():
    angles = np.arange(16) * 2 * np.pi / 16
    points = np.column_stack((np.cos(angles), np.sin(angles)))
    data = np.vstack((points, [3.0, 0.0]))
    distances = cdist(points, data)
    model = ProjectiveCoords(distances, len(points), distance_matrix=True)
    with pytest.raises(ValueError, match="open landmark balls do not cover"):
        model.get_coordinates()
    covered = ProjectiveCoords(distances[:, :-1], len(points), distance_matrix=True)
    assert np.isfinite(covered.get_coordinates()).all()


def test_lens_documented_selector_and_shape():
    model = LensCoords(cycle_metric(), 16, distance_matrix=True, prime=3)
    coordinates = model.get_coordinates(cocycle_idx=0, complex_dim=2)
    assert coordinates.shape == (16, 2)
    assert np.iscomplexobj(coordinates)
    assert "cocycle_idx : integer" in model.get_coordinates.__doc__
    assert "ndarray(N, complex_dim)" in model.get_coordinates.__doc__
