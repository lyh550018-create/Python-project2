"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
from matplotlib.patches import Patch

SPECIES_NAMES = ["setosa", "versicolor", "virginica"]
SPECIES_COLORS = ["#c6dbef", "#fdd0a2", "#c7e9c0"]
PROBE_XLIM = (0.6, 7.3)    # petal length range of the 160 x 120 probe grid in main.py
PROBE_YLIM = (-0.1, 2.8)   # petal width range

region_style = {"levels": [-0.5, 0.5, 1.5, 2.5],
                "colors": SPECIES_COLORS,
                "alpha": 0.5}
point_style = {"edgecolors": "k", "s": 25, "linewidths": 0.5}


def _style_2d(ax, title=None):
    ax.set_xlim(*PROBE_XLIM)
    ax.set_ylim(*PROBE_YLIM)
    ax.set_xlabel("petal length $x_3$ (cm)")
    ax.set_ylabel("petal width $x_4$ (cm)")
    if title:
        ax.set_title(title)


# Task #1, slides 15–21 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    ax.contourf(xx, yy, region, **region_style)
    ax.scatter(X[:, 0], X[:, 1], c=[SPECIES_COLORS[k] for k in y], **point_style)
    handles = [Patch(facecolor=c, edgecolor="k", label=n)
               for c, n in zip(SPECIES_COLORS, SPECIES_NAMES)]
    ax.legend(handles=handles, title="species", loc="upper left",
              fontsize=8, title_fontsize=8)
    _style_2d(ax)


# Task #1, slides 15–21 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    fig = axes.flat[0].figure
    for k, name in enumerate(class_names):
        ax = axes.flat[k]
        im = ax.contourf(xx, yy, probabilities[..., k],
                         levels=np.linspace(0, 1, 21), cmap="RdYlBu_r",
                         vmin=0, vmax=1)
        fig.colorbar(im, ax=ax, label=f"P({name})")
        _style_2d(ax, title=f"P({name})")


# Task #2, slides 22–24 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]
    x2_vals = np.linspace(X[:, 0].min(), X[:, 0].max(), 30)
    x3_vals = np.linspace(X[:, 1].min(), X[:, 1].max(), 30)
    x2_grid, x3_grid = np.meshgrid(x2_vals, x3_vals)
    x4_grid = -(w2 * x2_grid + w3 * x3_grid + b) / w4
    ax.plot_surface(x2_grid, x3_grid, x4_grid, alpha=0.4, color="gray")
    ax.scatter(X[:, 0], X[:, 1], X[:, 2],
               c=[SPECIES_COLORS[k] for k in y], **point_style)
    handles = [Patch(facecolor=SPECIES_COLORS[k], edgecolor="k",
                     label=SPECIES_NAMES[k]) for k in np.unique(y)]
    ax.legend(handles=handles, loc="upper left", fontsize=8)
    ax.set_xlabel("sepal width $x_2$ (cm)")
    ax.set_ylabel("petal length $x_3$ (cm)")
    ax.set_zlabel("petal width $x_4$ (cm)")
    pad = 0.1
    ax.set_xlim(X[:, 0].min() - pad, X[:, 0].max() + pad)
    ax.set_ylim(X[:, 1].min() - pad, X[:, 1].max() + pad)
    ax.set_zlim(X[:, 2].min() - pad, X[:, 2].max() + pad)
    ax.view_init(elev=20, azim=-60)


# Task #3, slide 25 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    x2_vals = np.linspace(X[:, 0].min(), X[:, 0].max(), 11)
    x3_vals = np.linspace(X[:, 1].min(), X[:, 1].max(), 15)
    x4_vals = np.linspace(X[:, 2].min(), X[:, 2].max(), 11)
    x2_grid, x3_grid, x4_grid = np.meshgrid(x2_vals, x3_vals, x4_vals)
    probes = np.c_[x2_grid.ravel(), x3_grid.ravel(), x4_grid.ravel()]
    q = model.predict_proba(probes)[:, 1]   # classes_ = [1, 2]; column 1 is virginica
    sc = ax.scatter(probes[:, 0], probes[:, 1], probes[:, 2], c=q,
                    cmap="RdYlBu_r", vmin=0, vmax=1, s=8, alpha=0.5)
    ax.figure.colorbar(sc, ax=ax, shrink=0.6, label="P(virginica)")
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], facecolors="none",
               edgecolors="k", s=16, linewidths=0.6, label="measured flowers")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_xlabel("sepal width $x_2$ (cm)")
    ax.set_ylabel("petal length $x_3$ (cm)")
    ax.set_zlabel("petal width $x_4$ (cm)")
    pad = 0.1
    ax.set_xlim(X[:, 0].min() - pad, X[:, 0].max() + pad)
    ax.set_ylim(X[:, 1].min() - pad, X[:, 1].max() + pad)
    ax.set_zlim(X[:, 2].min() - pad, X[:, 2].max() + pad)
    ax.view_init(elev=20, azim=-60)


# Task #4, slides 27–29 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    """Draw one replay frame; `grid` holds the already-standardized probes."""
    w, b = state
    region = (grid @ w + b).argmax(axis=1).reshape(shape)
    ax.contourf(np.linspace(*PROBE_XLIM, shape[1]),
                np.linspace(*PROBE_YLIM, shape[0]), region, **region_style)
    ax.scatter(X[:, 0], X[:, 1], c=[SPECIES_COLORS[k] for k in y], **point_style)
    _style_2d(ax)
