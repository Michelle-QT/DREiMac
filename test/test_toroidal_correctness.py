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


def test_duplicate_cocycle_indices_are_rejected():
    model = ToroidalCoords(product_torus(8), 64)
    with pytest.raises(ValueError, match="distinct cocycle indices"):
        model.get_coordinates(cocycle_idxs=[0, 0])


def test_distinct_dependent_cocycle_indices_are_rejected():
    model = ToroidalCoords(product_torus(8), 64)
    model._cocycles[1][1] = model._cocycles[1][0].copy()
    with pytest.raises(ValueError, match="dependent harmonic representatives"):
        model.get_coordinates(perc=0.8, cocycle_idxs=[0, 1], standard_range=False)


def test_lll_preserves_lattice_and_reduces_basis():
    basis = np.array([[2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [0.0, 0.0, 1.4]])
    reduced, change = _lll(basis)
    np.testing.assert_allclose(reduced, basis @ change)
    np.testing.assert_array_equal(change, np.rint(change))
    assert abs(np.linalg.det(change)) == pytest.approx(1)
    _, r = np.linalg.qr(reduced)
    scaled = r / np.diag(r)[:, None]
    assert np.max(np.abs(np.triu(scaled, 1))) <= 0.5 + 1e-12
    for k in range(1, len(r)):
        assert r[k, k] ** 2 + r[k - 1, k] ** 2 >= 0.75 * r[k - 1, k - 1] ** 2 - 1e-12


def test_reduced_gram_matches_coordinate_change():
    n = 8
    points = product_torus(n)
    points[:, 2:] += 0.35 * points[:, :2]
    model = ToroidalCoords(points, len(points))
    values = model.get_coordinates(perc=0.65, cocycle_idxs=[0, 1], standard_range=False)
    assert abs(np.linalg.det(torus_degree_matrix(values, n))) == pytest.approx(1)
    expected = model._change_basis @ model._original_gram_matrix @ model._change_basis.T
    np.testing.assert_allclose(model._gram_matrix, expected, atol=1e-12)
