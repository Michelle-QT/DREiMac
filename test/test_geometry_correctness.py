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
