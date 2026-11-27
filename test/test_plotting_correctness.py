import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from dreimac.plotting_utils import PlotUtils


@pytest.fixture
def figure():
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = plt.figure()
    FigureCanvasAgg(fig)
    yield fig
    plt.close(fig)


def test_sphere_mesh_creates_3d_axes_by_default(figure):
    ax = PlotUtils.plot_3sphere_mesh()
    assert ax in figure.axes
    assert ax.name == "3d"
    assert any(isinstance(item, Line3DCollection) for item in ax.collections)


def test_stereographic_plot_maps_constant_scalar_colors_without_warnings(figure):
    ax = figure.add_subplot(projection="3d")
    points = np.eye(3)
    colors = np.full(3, 0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        PlotUtils.plot_rp3_stereo(ax, points, colors)
        figure.canvas.draw()
    collection = ax.collections[0]
    np.testing.assert_array_equal(collection.get_array(), colors)
    expected = plt.get_cmap("afmhot")(0.0)[:3]
    np.testing.assert_allclose(collection.get_facecolors()[:, :3], np.tile(expected, (3, 1)))


def test_stereographic_plot_uses_explicit_rgba_without_colormap_warnings(figure):
    ax = figure.add_subplot(projection="3d")
    rgba = np.tile([0.2, 0.4, 0.6, 1], (3, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        PlotUtils.plot_rp3_stereo(ax, np.eye(3), rgba)
        figure.canvas.draw()
    collection = ax.collections[0]
    assert collection.get_array() is None
    np.testing.assert_allclose(collection.get_facecolors()[:, :3], rgba[:, :3])
