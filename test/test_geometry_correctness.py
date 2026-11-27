import numpy as np
import pytest

from dreimac.utils import GeometryUtils, ProjectiveMapUtils


@pytest.mark.parametrize("dtype,offset", [(np.float64, 1e9), (np.int32, 46340)])
def test_euclidean_distances_survive_large_offsets(dtype, offset):
    points = np.array([[offset, offset], [offset + 1, offset]], dtype=dtype)
    expected = np.array([[0, 1], [1, 0]])
    np.testing.assert_array_equal(GeometryUtils.get_ssm(points), expected)
    np.testing.assert_array_equal(GeometryUtils.get_csm(points[:1], points[1:]), [[1]])


@pytest.fixture
def duplicate_points():
    return np.array([[0.0], [0.0], [1.0]])


def test_point_cloud_greedy_permutation_uses_every_index(duplicate_points):
    result = GeometryUtils.get_greedy_perm_pc(duplicate_points, 3)
    np.testing.assert_array_equal(np.sort(result["perm"]), [0, 1, 2])
    assert result["lambdas"][-1] == 0
    np.testing.assert_array_equal(result["D"], GeometryUtils.get_csm(result["Y"], duplicate_points))


def test_distance_matrix_greedy_permutation_uses_every_index(duplicate_points):
    distances = GeometryUtils.get_ssm(duplicate_points).astype(int)
    original = distances.copy()
    result = GeometryUtils.get_greedy_perm_dm(distances, 3)
    np.testing.assert_array_equal(np.sort(result["perm"]), [0, 1, 2])
    assert result["lambdas"][-1] == 0
    np.testing.assert_array_equal(result["DLandmarks"], original[result["perm"]])
    np.testing.assert_array_equal(distances, original)


def test_geodesic_distance_columns_match_a_permutation(duplicate_points):
    distances, permutation = GeometryUtils.landmark_geodesic_distance(duplicate_points, 3, 3)
    np.testing.assert_array_equal(np.sort(permutation), [0, 1, 2])
    np.testing.assert_array_equal(distances, GeometryUtils.get_ssm(duplicate_points[permutation]))


def test_geodesic_distance_agrees_with_precomputed_distances():
    points = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 2.0]])
    geodesic = GeometryUtils.landmark_geodesic_distance
    point_distances, point_order = geodesic(points, 2, 2)
    matrix_distances, matrix_order = geodesic(
        GeometryUtils.get_ssm(points), 2, 2, distance_matrix=True
    )
    np.testing.assert_array_equal(matrix_order, point_order)
    np.testing.assert_array_equal(matrix_distances, point_distances)
    np.testing.assert_array_equal(matrix_order, [0, 2, 1])
    np.testing.assert_array_equal(matrix_distances, [[0, 3, 1], [3, 0, 2]])


@pytest.mark.parametrize("source,use_default", [
    (np.array([0, 0, -1.0]), True),
    (np.array([1, -2, 3.0]), False),
    (np.array([1, 2, 3], dtype=np.float32), False),
])
def test_antipodal_rotation_preserves_orientation(source, use_default):
    target = -source
    rotation = ProjectiveMapUtils.rotmat(source) if use_default else ProjectiveMapUtils.rotmat(source, target)
    np.testing.assert_allclose(rotation @ source, target, atol=1e-12)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1)
