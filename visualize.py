"""
visualize.py — matplotlib 2D profile + 3D rib preview
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — registers 3D projection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def plot_profile(rib, show: bool = True):
    """
    2D plot of the airfoil profile with chord line, quarter-chord, and spar holes.

    Args:
        rib:  Rib instance
        show: call plt.show() if True
    """
    pts = rib.profile_2d()

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(pts[:, 0], pts[:, 1], "b-", linewidth=1.5, label="Profile")
    ax.fill(pts[:, 0], pts[:, 1], alpha=0.15, color="blue")

    # Chord line
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, label="Chord line")

    # Quarter-chord marker
    qc_x = rib.chord * 0.25
    ax.axvline(qc_x, color="orange", linestyle=":", linewidth=1.0, label=f"Quarter-chord ({qc_x:.1f} mm)")

    # Spar holes
    for x_frac, y_frac, diameter in rib.spar_holes:
        cx = x_frac * rib.chord
        cy = y_frac * rib.chord
        radius = diameter / 2.0
        circle = plt.Circle((cx, cy), radius, color="red", fill=False, linewidth=1.5)
        ax.add_patch(circle)
        ax.plot(cx, cy, "r+", markersize=8)

    if rib.spar_holes:
        # Dummy handle for legend
        ax.plot([], [], "r-", linewidth=1.5, label="Spar holes")

    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(f"Airfoil Profile — chord={rib.chord} mm, twist={rib.twist}°, thickness={rib.thickness} mm")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if show:
        plt.show()

    return fig, ax


def plot_rib_3d(rib, show: bool = True):
    """
    Lightweight 3D preview of the rib mesh using matplotlib.

    Args:
        rib:  Rib instance
        show: call plt.show() if True
    """
    mesh = rib.to_mesh()

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    # Build Poly3DCollection from mesh triangles
    triangles = mesh.vertices[mesh.faces]
    poly = Poly3DCollection(triangles, alpha=0.6, linewidth=0.1)
    poly.set_facecolor("steelblue")
    poly.set_edgecolor("darkblue")
    ax.add_collection3d(poly)

    # Set axis limits to mesh bounds
    bounds = mesh.bounds
    ax.set_xlim(bounds[0, 0], bounds[1, 0])
    ax.set_ylim(bounds[0, 1], bounds[1, 1])
    ax.set_zlim(bounds[0, 2], bounds[1, 2])

    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_zlabel("z / span (mm)")
    ax.set_title(f"Rib 3D Preview — chord={rib.chord} mm, thickness={rib.thickness} mm")
    fig.tight_layout()

    if show:
        plt.show()

    return fig, ax


def plot_multiple_profiles(ribs, labels=None, show: bool = True):
    """
    Overlay multiple rib profiles for comparison.

    Args:
        ribs:   list of Rib instances
        labels: optional list of label strings
        show:   call plt.show() if True
    """
    fig, ax = plt.subplots(figsize=(14, 5))

    cmap = plt.get_cmap("tab10")
    for i, rib in enumerate(ribs):
        pts = rib.profile_2d()
        label = labels[i] if labels and i < len(labels) else f"Rib {i}"
        color = cmap(i % 10)
        ax.plot(pts[:, 0], pts[:, 1], linewidth=1.5, label=label, color=color)
        ax.fill(pts[:, 0], pts[:, 1], alpha=0.08, color=color)

    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title("Rib Profile Comparison")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    if show:
        plt.show()

    return fig, ax
