import numpy as np
import pytest

from dreimac import ToroidalCoords
from dreimac.toroidalcoords import _lll


def product_torus(n):
    angle = 2 * np.pi * np.arange(n) / n
    circle = np.column_stack((np.cos(angle), np.sin(angle)))
    return np.column_stack((np.repeat(circle, n, axis=0), np.tile(circle, (n, 1))))


def torus_degree_matrix(coordinates, n):
    grid = np.asarray(coordinates).reshape(-1, n, n)
    first = np.angle(np.exp(1j * (np.roll(grid, -1, axis=1) - grid)))
    second = np.angle(np.exp(1j * (np.roll(grid, -1, axis=2) - grid)))
    return np.column_stack((first[:, :, 0].sum(axis=1), second[:, 0, :].sum(axis=1))) / (2 * np.pi)


def test_toroidal_coordinates_repair_both_lifts():
    n = 8
    model = ToroidalCoords(product_torus(n), n**2, prime=2)
    values = model.get_coordinates(perc=0.8, cocycle_idxs=[0, 1], standard_range=False)
    assert np.isfinite(values).all()
    assert abs(np.linalg.det(torus_degree_matrix(values, n))) == pytest.approx(1)
