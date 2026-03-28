"""
rib.py — Rib class: scale, twist, extrude to 3D mesh
"""

import numpy as np
import trimesh
from shapely.geometry import Polygon as ShapelyPolygon
from shapely.ops import split as shapely_split
from shapely.geometry import LineString

from airfoil import resample


class Rib:
    def __init__(
        self,
        airfoil: np.ndarray,
        chord: float,
        twist: float = 0.0,
        thickness: float = 3.0,
        spar_holes: list = None,
    ):
        """
        Args:
            airfoil:    Normalized (x,y) profile from airfoil.py, chord in [0,1]
            chord:      Chord length in mm
            twist:      Rotation angle in degrees around quarter-chord (nose up = positive)
            thickness:  Rib spanwise thickness in mm (extrusion depth)
            spar_holes: List of (x_frac, y_frac, diameter_mm) tuples for cylindrical cutouts
        """
        self.airfoil = airfoil
        self.chord = chord
        self.twist = twist
        self.thickness = thickness
        self.spar_holes = spar_holes or []

    def profile_2d(self) -> np.ndarray:
        """
        Return the scaled and twisted 2D profile in mm.

        Returns:
            Nx2 array of (x, y) in mm
        """
        # Scale to chord length
        pts = self.airfoil * self.chord

        if self.twist != 0.0:
            # Rotate around quarter-chord point
            pivot = np.array([self.chord * 0.25, 0.0])
            angle_rad = np.radians(self.twist)
            cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
            R = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
            pts = (pts - pivot) @ R.T + pivot

        return pts

    def to_mesh(self) -> trimesh.Trimesh:
        """
        Extrude the 2D profile to a 3D mesh and subtract spar hole cylinders.

        Returns:
            trimesh.Trimesh of the rib
        """
        pts_2d = self.profile_2d()

        # Ensure the polygon is valid (not self-intersecting)
        # Resample for smoother mesh if needed
        poly = ShapelyPolygon(pts_2d)
        if not poly.is_valid:
            poly = poly.buffer(0)  # attempt repair

        # Extrude along Z axis by thickness
        mesh = trimesh.creation.extrude_polygon(poly, height=self.thickness)

        # Subtract spar holes
        if self.spar_holes:
            mesh = self._subtract_spar_holes(mesh)

        return mesh

    def split_at_aileron(self, hinge_x_frac: float) -> tuple:
        """
        Split the rib at a vertical hinge line into a main rib and aileron.

        Args:
            hinge_x_frac: x position as fraction of chord (e.g. 0.75 = 75% from LE)

        Returns:
            (main_mesh, aileron_mesh) — two trimesh.Trimesh objects.
            Either may be None if the split produces no geometry on that side.
        """
        pts_2d = self.profile_2d()
        poly = ShapelyPolygon(pts_2d)
        if not poly.is_valid:
            poly = poly.buffer(0)

        hinge_x = hinge_x_frac * self.chord
        # Vertical splitter line tall enough to cross the entire profile
        y_min = pts_2d[:, 1].min() - 1.0
        y_max = pts_2d[:, 1].max() + 1.0
        splitter = LineString([(hinge_x, y_min), (hinge_x, y_max)])

        try:
            parts = shapely_split(poly, splitter)
        except Exception as e:
            print(f"Warning: aileron split failed ({e}), returning full rib as main.")
            mesh = trimesh.creation.extrude_polygon(poly, height=self.thickness)
            if self.spar_holes:
                mesh = self._subtract_spar_holes(mesh)
            return mesh, None

        main_poly = aileron_poly = None
        for part in parts.geoms:
            cx = part.centroid.x
            if cx <= hinge_x:
                main_poly = part
            else:
                aileron_poly = part

        def _extrude(p):
            if p is None or p.is_empty:
                return None
            return trimesh.creation.extrude_polygon(p, height=self.thickness)

        main_mesh    = _extrude(main_poly)
        aileron_mesh = _extrude(aileron_poly)

        if main_mesh is not None and self.spar_holes:
            main_mesh = self._subtract_spar_holes(main_mesh)

        return main_mesh, aileron_mesh

    def _surface_y_at_x(self, x_frac: float, surface: str) -> float:
        """
        Return the upper ('top') or lower ('bottom') airfoil surface y (mm)
        at the given chord fraction, using Shapely for accuracy.
        """
        from shapely.geometry import LineString, Polygon as SP
        pts = self.profile_2d()
        poly = SP(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        x = x_frac * self.chord
        y_lo = float(pts[:, 1].min()) - 10.0
        y_hi = float(pts[:, 1].max()) + 10.0
        vline = LineString([(x, y_lo), (x, y_hi)])
        inter = poly.exterior.intersection(vline)
        if inter.is_empty:
            # fallback: band search
            tol  = max(self.chord * 0.04, 1.0)
            mask = np.abs(pts[:, 0] - x) < tol
            if not mask.any():
                return 0.0
            ys = pts[mask, 1]
            return float(ys.max() if surface == 'top' else ys.min())
        ys = []
        if inter.geom_type == 'Point':
            ys = [inter.y]
        elif hasattr(inter, 'geoms'):
            for g in inter.geoms:
                if hasattr(g, 'y'):
                    ys.append(g.y)
                elif hasattr(g, 'coords'):
                    ys.extend(c[1] for c in g.coords)
        if not ys:
            return 0.0
        return float(max(ys) if surface == 'top' else min(ys))

    def _subtract_spar_holes(self, mesh: trimesh.Trimesh) -> trimesh.Trimesh:
        """Subtract spar holes (round or rectangular) from the rib mesh."""
        overshoot_z = self.thickness + 2.0

        for hole in self.spar_holes:
            if isinstance(hole, dict):
                cx    = hole['x_frac'] * self.chord
                cy    = hole.get('y_frac', 0.0) * self.chord
                htype = hole.get('type', 'round')
            else:
                x_frac, y_frac, diameter = hole
                cx, cy, htype = x_frac * self.chord, y_frac * self.chord, 'round'

            cutters = []
            if htype == 'round':
                radius = hole['diameter'] / 2.0 if isinstance(hole, dict) else diameter / 2.0
                c = trimesh.creation.cylinder(radius=radius, height=overshoot_z, sections=64)
                c.apply_translation([cx, cy, self.thickness / 2.0])
                cutters.append(c)
            else:  # rect
                w       = hole.get('width',  12.0)
                h       = hole.get('height',  2.0)
                pos_top = hole.get('pos_top',  False)
                pos_bot = hole.get('pos_bottom', False)
                ovy     = max(h, 5.0)
                if pos_top:
                    ys = self._surface_y_at_x(hole['x_frac'], 'top')
                    c  = trimesh.creation.box(extents=[w, h + ovy, overshoot_z])
                    c.apply_translation([cx, ys + (ovy - h) / 2.0, self.thickness / 2.0])
                    cutters.append(c)
                if pos_bot:
                    ys = self._surface_y_at_x(hole['x_frac'], 'bottom')
                    c  = trimesh.creation.box(extents=[w, h + ovy, overshoot_z])
                    c.apply_translation([cx, ys - (ovy - h) / 2.0, self.thickness / 2.0])
                    cutters.append(c)
                if not cutters:
                    c = trimesh.creation.box(extents=[w, h, overshoot_z])
                    c.apply_translation([cx, cy, self.thickness / 2.0])
                    cutters.append(c)

            for cutter in cutters:
                try:
                    mesh = trimesh.boolean.difference([mesh, cutter], engine="manifold")
                except Exception as e:
                    print(f"Warning: spar hole subtraction failed ({e}), skipping.")

        return mesh
