import numpy as np

from dreimac import LensCoords


def test_circle_lens_coordinates():
    angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    points = np.column_stack((np.cos(angles), np.sin(angles)))
    coordinates = LensCoords(points, n_landmarks=16).get_coordinates()

    assert coordinates.shape == (len(points), 2)
    assert np.iscomplexobj(coordinates)
    np.testing.assert_allclose(np.linalg.norm(coordinates, axis=1), 1.0)
