"""
airfoil.py — NACA 4-digit generation + Selig .dat file import
"""

import numpy as np
from scipy import interpolate


def naca4(code: str, n_points: int = 200) -> np.ndarray:
    """
    Generate a NACA 4-digit airfoil profile.

    Args:
        code: 4-digit NACA code string, e.g. "2412"
        n_points: number of points on the full closed polygon

    Returns:
        Nx2 numpy array of (x, y) in normalized chord [0, 1].
        Ordered as: trailing edge → upper surface → leading edge → lower surface → trailing edge
    """
    if len(code) != 4 or not code.isdigit():
        raise ValueError(f"Expected a 4-digit NACA code, got '{code}'")

    m = int(code[0]) / 100.0   # max camber
    p = int(code[1]) / 10.0    # max camber position
    t = int(code[2:]) / 100.0  # thickness

    # Cosine spacing for better leading-edge resolution
    # Use n_points/2 points per surface
    n_half = n_points // 2
    beta = np.linspace(0, np.pi, n_half)
    x = 0.5 * (1 - np.cos(beta))

    # Thickness distribution (NACA 4-digit formula)
    yt = 5 * t * (
        0.2969 * np.sqrt(x)
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1015 * x**4
    )

    # Camber line and gradient
    yc = np.where(
        x < p,
        (m / p**2) * (2 * p * x - x**2) if p > 0 else np.zeros_like(x),
        (m / (1 - p)**2) * (1 - 2 * p + 2 * p * x - x**2) if p > 0 else np.zeros_like(x),
    )
    if p == 0:
        yc = np.zeros_like(x)
        dyc_dx = np.zeros_like(x)
    else:
        dyc_dx = np.where(
            x < p,
            (2 * m / p**2) * (p - x),
            (2 * m / (1 - p)**2) * (p - x),
        )

    theta = np.arctan(dyc_dx)

    # Upper and lower surface coordinates
    xu = x - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    xl = x + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)

    # Build closed polygon: TE → upper (LE) → lower → TE
    # Upper surface: index 0 (TE) to n_half-1 (LE), then lower: LE to TE
    upper = np.column_stack([xu, yu])          # TE to LE
    lower = np.column_stack([xl[::-1], yl[::-1]])  # LE to TE (reversed)

    # Concatenate; skip duplicate leading edge point
    coords = np.vstack([upper, lower[1:]])

    return coords


def load_dat(filepath: str) -> np.ndarray:
    """
    Load an airfoil from a Selig or Lednicer .dat file.

    Args:
        filepath: path to the .dat file

    Returns:
        Nx2 numpy array of (x, y) coordinates, normalized to chord [0, 1]
    """
    points = []
    with open(filepath, "r") as f:
        lines = f.readlines()

    # Skip header lines (non-numeric or title lines)
    data_lines = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        try:
            x, y = float(parts[0]), float(parts[1])
            data_lines.append((x, y))
        except (ValueError, IndexError):
            continue  # skip header/title lines

    if not data_lines:
        raise ValueError(f"No valid coordinate data found in '{filepath}'")

    # Detect Lednicer format: first data line has x > 1
    # In Lednicer format, first line is "n_upper n_lower" counts
    first_x = data_lines[0][0]
    if first_x > 1.5:
        # Lednicer format: first line gives counts, then upper coords, then lower coords
        n_upper = int(round(data_lines[0][0]))
        n_lower = int(round(data_lines[0][1]))
        upper = np.array(data_lines[1:1 + n_upper])
        lower = np.array(data_lines[1 + n_upper:1 + n_upper + n_lower])
        # Combine: upper surface TE→LE, then lower LE→TE
        upper_sorted = upper[np.argsort(upper[:, 0])[::-1]]  # TE to LE
        lower_sorted = lower[np.argsort(lower[:, 0])]         # LE to TE
        coords = np.vstack([upper_sorted, lower_sorted[1:]])
    else:
        # Selig format: coordinates already listed as closed polygon
        coords = np.array(data_lines)

    # Normalize to [0, 1] if needed
    x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
    if x_max > 1.01:
        coords[:, 0] = (coords[:, 0] - x_min) / (x_max - x_min)
        y_range = x_max - x_min
        coords[:, 1] = coords[:, 1] / y_range

    return coords


def resample(coords: np.ndarray, n: int = 200) -> np.ndarray:
    """
    Resample airfoil coordinates to uniform arc-length spacing.

    Args:
        coords: Nx2 array of (x, y) coordinates
        n: number of output points

    Returns:
        nx2 resampled coordinate array
    """
    # Compute cumulative arc length
    diffs = np.diff(coords, axis=0)
    seg_lengths = np.hypot(diffs[:, 0], diffs[:, 1])
    arc = np.concatenate([[0], np.cumsum(seg_lengths)])
    arc /= arc[-1]  # normalize to [0, 1]

    # Interpolate x and y separately against arc length
    fx = interpolate.interp1d(arc, coords[:, 0], kind="cubic")
    fy = interpolate.interp1d(arc, coords[:, 1], kind="cubic")

    t_new = np.linspace(0, 1, n)
    return np.column_stack([fx(t_new), fy(t_new)])
