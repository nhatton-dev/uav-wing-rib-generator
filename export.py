"""
export.py — STL export via trimesh
"""

import os
from typing import List

from rib import Rib


def export_stl(rib: Rib, filepath: str) -> None:
    """
    Export a single rib as an STL file.

    Args:
        rib:      Rib instance
        filepath: output .stl path
    """
    mesh = rib.to_mesh()
    mesh.export(filepath)
    print(f"Exported: {filepath} ({len(mesh.faces)} faces)")


def export_panel_stls(ribs: List[Rib], directory: str, prefix: str = "rib") -> None:
    """
    Export each rib in the list as a numbered STL file.

    Args:
        ribs:      list of Rib instances
        directory: output directory (created if it doesn't exist)
        prefix:    filename prefix, e.g. "rib" → "rib_000.stl"
    """
    os.makedirs(directory, exist_ok=True)
    for i, rib in enumerate(ribs):
        filepath = os.path.join(directory, f"{prefix}_{i:03d}.stl")
        export_stl(rib, filepath)
