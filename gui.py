"""
gui.py — Wing Generator GUI (PySide6 + matplotlib)

Left  : tabbed parameter panel (Base Data, Ribs, Spars, …)
Right : live matplotlib 2D profile  |  matplotlib 3D panel view (drag to orbit)
"""

import logging
import os
import sys
import numpy as np

logging.basicConfig(
    level=logging.WARNING,          # suppress noisy third-party libs
    format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("wing_gui")
log.setLevel(logging.DEBUG)         # our logger: full verbosity

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QSplitter,
    QVBoxLayout, QHBoxLayout, QFormLayout,
    QTabWidget, QScrollArea, QLabel, QLineEdit,
    QDoubleSpinBox, QSpinBox, QCheckBox, QRadioButton,
    QButtonGroup, QPushButton, QFileDialog, QGroupBox,
    QListWidget, QListWidgetItem, QStatusBar, QFrame,
    QTableWidget, QTableWidgetItem, QHeaderView,
    QMenu, QDialog, QDialogButtonBox, QAbstractItemView,
    QComboBox,
)
from PySide6.QtCore import Qt, QTimer, QThread, Signal
from PySide6.QtGui  import QAction, QColor

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from airfoil import naca4, load_dat, resample
from rib import Rib
from export import export_stl, export_panel_stls

# ── NACA preset list ──────────────────────────────────────────────────────────
NACA_PRESETS = [
    "0006", "0009", "0012", "0015", "0018", "0021", "0024",
    "1408", "1410", "1412",
    "2408", "2410", "2412", "2415", "2418", "2421",
    "4409", "4412", "4415", "4418",
    "6409", "6612",
    "8408", "8412",
]

_SPAR_TYPES = ["Round", "Rectangle", "Aileron Cutter"]

# Column indices for the ribs table
_COL_POS   = 0
_COL_CHORD = 1
_COL_TWIST = 2
_COL_THICK = 3


# ── Spar solid builder (handles taper / sweep — tilts to match hole path) ─────
def _make_spar_solid(spec: dict, tm_module):
    """
    Create a spar cylinder or box that is properly oriented along the actual
    spar axis (from the first rib hole to the last rib hole), so it aligns
    with the cutouts even on tapered / swept wings.

    spec['rib_points'] = [(world_x, span_pos, rib_thickness), …]
    """
    import numpy as np
    tm = tm_module

    pts = spec['rib_points']
    if not pts:
        return None

    # rib_points format: (x, y_center, span_pos, thickness)
    start = np.array([pts[0][0],  pts[0][1],  pts[0][2]])
    end   = np.array([pts[-1][0], pts[-1][1], pts[-1][2] + pts[-1][3]])

    vec    = end - start
    length = float(np.linalg.norm(vec))
    if length <= 0:
        return None

    # Rotation: align trimesh's default cylinder/box Z-axis to vec
    v = vec / length
    z = np.array([0.0, 0.0, 1.0])
    cross = np.cross(z, v)
    cross_len = float(np.linalg.norm(cross))

    if cross_len < 1e-9:
        # Already along ±Z
        rot = np.eye(3) if v[2] > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        axis  = cross / cross_len
        angle = float(np.arccos(np.clip(np.dot(z, v), -1.0, 1.0)))
        K = np.array([[    0,   -axis[2],  axis[1]],
                      [ axis[2],     0,   -axis[0]],
                      [-axis[1],  axis[0],     0  ]])
        rot = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)

    center    = (start + end) / 2.0
    transform = np.eye(4)
    transform[:3, :3] = rot
    transform[:3, 3]  = center

    if spec['type'] == 'Round':
        mesh = tm.creation.cylinder(radius=spec['radius'], height=length, sections=32)
    else:
        mesh = tm.creation.box(extents=[spec['width'], spec['height'], length])

    mesh.apply_transform(transform)
    return mesh


# ── LE nose loft ──────────────────────────────────────────────────────────────
def _build_nose_loft(ribs_trans_hinge: list, le_depth_mm: float,
                     n_pts: int = 60):
    """
    Loft the nose cross-section (x <= le_depth_mm) of each rib into a solid.

    Args:
        ribs_trans_hinge: list of (Rib, (tx,ty,tz), aileron_hinge)
        le_depth_mm:      how far back from the LE the nose section extends
        n_pts:            number of polygon samples per ring (higher = smoother)

    Returns:
        trimesh.Trimesh of the lofted LE solid, or None if < 2 valid sections.
    """
    import trimesh as tm
    from shapely.geometry import Polygon as SPoly, box as sbox
    from scipy.interpolate import interp1d

    def _clip_nose(rib, depth):
        pts = rib.profile_2d()
        poly = SPoly(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        clipped = poly.intersection(sbox(-rib.chord * 0.01, -rib.chord, depth, rib.chord))
        if clipped.is_empty:
            return None
        if clipped.geom_type == 'MultiPolygon':
            clipped = max(clipped.geoms, key=lambda g: g.area)
        if clipped.geom_type != 'Polygon':
            return None
        return clipped

    def _resample(poly, n):
        coords = np.array(poly.exterior.coords)[:-1]
        closed = np.vstack([coords, coords[0]])
        diffs  = np.diff(closed, axis=0)
        arc    = np.concatenate([[0], np.cumsum(np.hypot(diffs[:, 0], diffs[:, 1]))])
        t      = np.linspace(0, arc[-1], n, endpoint=False)
        return np.column_stack([interp1d(arc, closed[:, 0])(t),
                                 interp1d(arc, closed[:, 1])(t)])

    # Build one ring per rib
    rings = []   # list of (N,3) 3-D ring arrays
    for rib, (tx, ty, tz), _ in ribs_trans_hinge:
        nose = _clip_nose(rib, le_depth_mm)
        if nose is None:
            continue
        pts_2d  = _resample(nose, n_pts)
        ring_3d = np.column_stack([pts_2d[:, 0] + tx,
                                    pts_2d[:, 1],
                                    np.full(n_pts, tz)])
        rings.append(ring_3d)

    if len(rings) < 2:
        return None

    n_rings = len(rings)
    all_verts_list = list(rings)

    # Centroids for root / tip caps
    root_centroid = rings[0].mean(axis=0)
    tip_centroid  = rings[-1].mean(axis=0)
    all_verts_list.append(root_centroid.reshape(1, 3))
    all_verts_list.append(tip_centroid.reshape(1, 3))

    verts = np.vstack(all_verts_list)
    root_c_idx = n_rings * n_pts
    tip_c_idx  = n_rings * n_pts + 1

    faces = []

    # Side walls between consecutive rings
    for r in range(n_rings - 1):
        base = r * n_pts
        top  = (r + 1) * n_pts
        for p in range(n_pts):
            p1 = (p + 1) % n_pts
            faces += [[base + p,  base + p1, top  + p1],
                      [base + p,  top  + p1, top  + p ]]

    # Root cap — fan from centroid, winding reversed so normal faces -Z
    for p in range(n_pts):
        p1 = (p + 1) % n_pts
        faces.append([root_c_idx, p1, p])

    # Tip cap — fan from centroid, normal faces +Z
    tip_base = (n_rings - 1) * n_pts
    for p in range(n_pts):
        p1 = (p + 1) % n_pts
        faces.append([tip_c_idx, tip_base + p, tip_base + p1])

    mesh = tm.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64))
    mesh.fix_normals()
    return mesh


# ── Background mesh worker ────────────────────────────────────────────────────
class _MeshWorker(QThread):
    mesh_ready = Signal(object)
    error      = Signal(str)

    def __init__(self, ribs_and_translations: list, spar_specs: list,
                 le_depth: float = None):
        super().__init__()
        self._ribs_and_translations = ribs_and_translations  # [(Rib, (tx,ty,tz), hinge), …]
        self._spar_specs = spar_specs
        self._le_depth   = le_depth   # mm; None = no LE loft

    def run(self):
        import trimesh as tm
        n = len(self._ribs_and_translations)
        log.info("mesh_worker: start  %d ribs  %d spars", n, len(self._spar_specs))
        try:
            # ── rib meshes + aileron meshes ───────────────────────────────────
            rib_meshes     = []
            aileron_meshes = []
            for i, (rib, translation, aileron_hinge) in enumerate(self._ribs_and_translations):
                tx, ty, tz = translation
                log.info("mesh_worker: rib %d/%d  chord=%.1f  twist=%.2f  pos=%.1f  sweep_x=%.1f",
                         i + 1, n, rib.chord, rib.twist, tz, tx)
                if aileron_hinge is not None:
                    main_m, ail_m = rib.split_at_aileron(aileron_hinge)
                    if main_m is not None:
                        main_m.apply_translation([tx, ty, tz])
                        rib_meshes.append(main_m)
                    if ail_m is not None:
                        ail_m.apply_translation([tx, ty, tz])
                        aileron_meshes.append(ail_m)
                else:
                    m = rib.to_mesh()
                    m.apply_translation([tx, ty, tz])
                    rib_meshes.append(m)

            rib_mesh = tm.util.concatenate(rib_meshes) if rib_meshes else tm.Trimesh()
            log.info("mesh_worker: ribs done  total_faces=%d", len(rib_mesh.faces))

            # ── spar / TE meshes ──────────────────────────────────────────────
            spar_meshes = []   # list of (label, mesh)
            for spec in self._spar_specs:
                label = spec.get('label', 'spar')
                mesh  = _make_spar_solid(spec, tm)
                if mesh is None:
                    continue
                spar_meshes.append((label, mesh))
                log.info("mesh_worker: %s %s  pts=%d",
                         spec['type'], label, len(spec['rib_points']))

            # ── LE nose loft ──────────────────────────────────────────────────
            if self._le_depth and self._le_depth > 0:
                le_mesh = _build_nose_loft(self._ribs_and_translations, self._le_depth)
                if le_mesh is not None:
                    spar_meshes.append(('le_strip', le_mesh))
                    log.info("mesh_worker: LE loft  faces=%d", len(le_mesh.faces))

            log.info("mesh_worker: done  %d spar/le/te objects  %d aileron pieces",
                     len(spar_meshes), len(aileron_meshes))
            self.mesh_ready.emit((rib_mesh, spar_meshes, aileron_meshes))
        except Exception as e:
            log.error("mesh_worker: error — %s", e)
            self.error.emit(str(e))


# ── Helpers ───────────────────────────────────────────────────────────────────
def _dspin(lo, hi, val, step=1.0, dec=2, suffix="") -> QDoubleSpinBox:
    sb = QDoubleSpinBox()
    sb.setRange(lo, hi)
    sb.setValue(val)
    sb.setSingleStep(step)
    sb.setDecimals(dec)
    if suffix:
        sb.setSuffix(f"  {suffix}")
    sb.setFixedWidth(130)
    return sb


def _hline() -> QFrame:
    f = QFrame()
    f.setFrameShape(QFrame.HLine)
    f.setFrameShadow(QFrame.Sunken)
    return f


def _table_float(item: QTableWidgetItem | None, default=0.0) -> float:
    if item is None:
        return default
    try:
        return float(item.text())
    except ValueError:
        return default


# ── Main window ───────────────────────────────────────────────────────────────
class WingGeneratorWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Wing Generator")
        self.resize(1480, 900)

        self._dat_filepath: str | None = None
        self._current_rib:  Rib | None  = None
        self._mesh_worker: _MeshWorker | None = None
        self._selected_rib_row: int = 0        # which rib is highlighted in 2D view

        # Debounce for live 2D updates
        self._debounce = QTimer()
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(120)
        self._debounce.timeout.connect(self._update_profile)

        self._build_ui()
        QTimer.singleShot(100, self._update_profile)

    # ── Top-level layout ──────────────────────────────────────────────────────
    def _build_ui(self):
        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(6)

        left = self._build_left()
        left.setFixedWidth(440)
        splitter.addWidget(left)
        splitter.addWidget(self._build_right())
        splitter.setStretchFactor(1, 1)

        self.setCentralWidget(splitter)
        self.setStatusBar(QStatusBar())

    # ── LEFT PANEL ────────────────────────────────────────────────────────────
    def _build_left(self) -> QWidget:
        container = QWidget()
        vlay = QVBoxLayout(container)
        vlay.setContentsMargins(4, 4, 4, 4)

        self._tabs = QTabWidget()
        self._tabs.addTab(self._build_base_data_tab(),      "Base Data")
        self._tabs.addTab(self._build_ribs_tab(),           "Ribs")
        self._tabs.addTab(self._build_spars_tab(),          "Spars")
        self._tabs.addTab(self._build_leading_edge_tab(),   "Leading Edge")
        self._tabs.addTab(self._build_trailing_edge_tab(),  "Trailing Edge")
        for name in ("Sheeting", "Construction"):
            ph = QLabel("Coming in a future phase")
            ph.setAlignment(Qt.AlignCenter)
            ph.setStyleSheet("color: gray;")
            self._tabs.addTab(ph, name)
        vlay.addWidget(self._tabs, 1)

        btn_row = QHBoxLayout()
        self._btn_update3d = QPushButton("Update 3D View")
        btn_stl            = QPushButton("Export STL…")
        self._btn_update3d.clicked.connect(self._update_3d)
        btn_stl.clicked.connect(self._export_stl)
        for b in (self._btn_update3d, btn_stl):
            btn_row.addWidget(b)
        vlay.addLayout(btn_row)
        return container

    # ── Base Data tab ─────────────────────────────────────────────────────────
    def _build_base_data_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        scroll.setWidget(inner)
        lay = QVBoxLayout(inner)
        lay.setSpacing(10)

        # Panel geometry
        geom = QGroupBox("Panel Geometry")
        glay = QFormLayout(geom)
        glay.setSpacing(6)

        self._panel_len_sb  = _dspin(10, 5000, 500,  10,  1, "mm")
        self._root_chord_sb = _dspin(10, 2000, 200,  10,  1, "mm")
        self._tip_chord_sb  = _dspin(10, 2000, 160,  10,  1, "mm")
        self._twist_r_sb    = _dspin(-15,  15,   0,  0.5, 2, "deg")
        self._twist_t_sb    = _dspin(-15,  15,  -2,  0.5, 2, "deg")
        self._thick_sb      = _dspin( 1,   50,   3,  0.5, 1, "mm")
        self._sweep_sb      = _dspin(-45,  45,   0,  0.5, 1, "deg")
        self._straight_te   = QCheckBox("Straight TE")

        glay.addRow("Panel length:",  self._panel_len_sb)
        glay.addRow("Root chord:",    self._root_chord_sb)
        glay.addRow("Tip chord:",     self._tip_chord_sb)
        glay.addRow("Root twist:",    self._twist_r_sb)
        tip_row = QHBoxLayout()
        tip_row.addWidget(self._twist_t_sb)
        tip_row.addWidget(self._straight_te)
        glay.addRow("Tip twist:",     tip_row)
        glay.addRow("Rib thickness:", self._thick_sb)
        glay.addRow("LE sweep:",      self._sweep_sb)

        for sb in (self._panel_len_sb, self._root_chord_sb, self._tip_chord_sb,
                   self._twist_r_sb, self._twist_t_sb, self._thick_sb, self._sweep_sb):
            sb.valueChanged.connect(self._generate_ribs)
        self._straight_te.toggled.connect(self._generate_ribs)
        lay.addWidget(geom)

        # Airfoil
        afo  = QGroupBox("Airfoil")
        alay = QVBoxLayout(afo)

        self._src_naca = QRadioButton("NACA 4-digit:")
        self._src_dat  = QRadioButton(".dat file:")
        self._src_naca.setChecked(True)
        grp = QButtonGroup(self)
        grp.addButton(self._src_naca)
        grp.addButton(self._src_dat)

        naca_row = QHBoxLayout()
        self._naca_edit = QLineEdit("2412")
        self._naca_edit.setFixedWidth(70)
        naca_row.addWidget(self._src_naca)
        naca_row.addWidget(self._naca_edit)
        naca_row.addStretch()
        alay.addLayout(naca_row)

        dat_row = QHBoxLayout()
        self._dat_label = QLabel("(none)")
        self._dat_label.setStyleSheet("color: gray;")
        browse_btn = QPushButton("Browse…")
        browse_btn.setFixedWidth(80)
        dat_row.addWidget(self._src_dat)
        dat_row.addWidget(self._dat_label, 1)
        dat_row.addWidget(browse_btn)
        alay.addLayout(dat_row)
        alay.addWidget(_hline())

        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("Filter:"))
        self._filter_edit = QLineEdit()
        self._filter_edit.setPlaceholderText("type to filter…")
        filter_row.addWidget(self._filter_edit)
        alay.addLayout(filter_row)

        self._naca_list = QListWidget()
        self._naca_list.setMaximumHeight(150)
        self._naca_list.setAlternatingRowColors(True)
        alay.addWidget(self._naca_list)
        self._populate_naca_list()
        lay.addWidget(afo)

        # Extra settings
        ex   = QGroupBox("Extra Settings")
        elay = QVBoxLayout(ex)
        self._align_none   = QRadioButton("Don't align ribs")
        self._align_top    = QRadioButton("Top align ribs")
        self._align_bottom = QRadioButton("Bottom align ribs")
        self._align_none.setChecked(True)
        agrp = QButtonGroup(self)
        for rb in (self._align_none, self._align_top, self._align_bottom):
            agrp.addButton(rb)
            elay.addWidget(rb)
        lay.addWidget(ex)

        # Airfoil data
        info = QGroupBox("Airfoil Data")
        ilay = QFormLayout(info)
        self._info_camber = QLabel("—")
        self._info_thick  = QLabel("—")
        self._info_pts    = QLabel("—")
        for lbl in (self._info_camber, self._info_thick, self._info_pts):
            lbl.setStyleSheet("color: #0055cc;")
        ilay.addRow("Max camber:",    self._info_camber)
        ilay.addRow("Max thickness:", self._info_thick)
        ilay.addRow("Points:",        self._info_pts)
        lay.addWidget(info)
        lay.addStretch()

        self._naca_edit.textChanged.connect(self._schedule_update)
        self._src_naca.toggled.connect(self._schedule_update)
        self._src_dat.toggled.connect(self._schedule_update)
        browse_btn.clicked.connect(self._browse_dat)
        self._filter_edit.textChanged.connect(self._populate_naca_list)
        self._naca_list.itemClicked.connect(self._on_naca_selected)
        return scroll

    # ── Ribs tab ──────────────────────────────────────────────────────────────
    def _build_ribs_tab(self) -> QWidget:
        container = QWidget()
        lay = QVBoxLayout(container)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        # Controls row
        ctrl = QGroupBox("Generate")
        clay = QFormLayout(ctrl)
        self._n_ribs_sb    = QSpinBox()
        self._n_ribs_sb.setRange(2, 100)
        self._n_ribs_sb.setValue(6)
        self._n_ribs_sb.setFixedWidth(80)
        self._n_ribs_sb.valueChanged.connect(self._generate_ribs)
        clay.addRow("Number of ribs:", self._n_ribs_sb)
        gen_btn = QPushButton("Generate Ribs")
        gen_btn.clicked.connect(self._generate_ribs)
        clay.addRow("", gen_btn)
        lay.addWidget(ctrl)

        hint = QLabel("Right-click a row to add / delete ribs.  "
                       "Edit cells directly to override individual values.")
        hint.setStyleSheet("color: gray; font-size: 11px;")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        # Rib table
        self._ribs_table = QTableWidget(0, 4)
        self._ribs_table.setHorizontalHeaderLabels(
            ["Position (mm)", "Chord (mm)", "Twist (deg)", "Thickness (mm)"]
        )
        self._ribs_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._ribs_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._ribs_table.setAlternatingRowColors(True)
        self._ribs_table.setContextMenuPolicy(Qt.CustomContextMenu)
        self._ribs_table.customContextMenuRequested.connect(self._rib_table_context_menu)
        self._ribs_table.itemSelectionChanged.connect(self._on_rib_selected)
        self._ribs_table.itemChanged.connect(self._on_rib_cell_changed)
        lay.addWidget(self._ribs_table, 1)

        # Generate initial ribs
        self._generate_ribs()
        return container

    def _generate_ribs(self):
        """Populate rib table from panel parameters."""
        n     = self._n_ribs_sb.value()
        plen  = self._panel_len_sb.value()
        rc    = self._root_chord_sb.value()
        tc    = self._tip_chord_sb.value()
        rt    = self._twist_r_sb.value()
        tt    = self._twist_t_sb.value()
        thick = self._thick_sb.value()
        log.info("generate_ribs: n=%d  span=%.1f  chord=%.1f→%.1f  twist=%.2f→%.2f  thick=%.1f",
                 n, plen, rc, tc, rt, tt, thick)

        positions = np.linspace(0.0, plen,  n)
        chords    = np.linspace(rc,  tc,    n)
        twists    = np.linspace(rt,  tt,    n)

        self._ribs_table.blockSignals(True)
        self._ribs_table.setRowCount(n)
        for i in range(n):
            for col, val in enumerate([positions[i], chords[i], twists[i], thick]):
                item = QTableWidgetItem(f"{val:.2f}")
                item.setTextAlignment(Qt.AlignCenter)
                self._ribs_table.setItem(i, col, item)
        self._ribs_table.blockSignals(False)

        self.statusBar().showMessage(f"Generated {n} ribs.", 3000)
        self._update_profile()

    def _rib_table_context_menu(self, pos):
        row = self._ribs_table.rowAt(pos.y())
        menu = QMenu(self)

        add_before = QAction("Add rib before", self)
        add_after  = QAction("Add rib after",  self)
        delete     = QAction("Delete rib",     self)

        add_before.triggered.connect(lambda: self._insert_rib(row, before=True))
        add_after.triggered.connect( lambda: self._insert_rib(row, before=False))
        delete.triggered.connect(    lambda: self._delete_rib(row))

        menu.addAction(add_before)
        menu.addAction(add_after)
        if self._ribs_table.rowCount() > 2:
            menu.addAction(delete)
        menu.exec(self._ribs_table.viewport().mapToGlobal(pos))

    def _insert_rib(self, row: int, before: bool):
        tbl  = self._ribs_table
        nrow = tbl.rowCount()
        ins  = row if before else row + 1

        # Interpolate values from neighbours
        def get(r, col):
            return _table_float(tbl.item(r, col))

        if ins == 0:
            vals = [get(0, c) for c in range(4)]
            vals[_COL_POS] = max(0.0, get(0, _COL_POS) - 20)
        elif ins >= nrow:
            vals = [get(nrow - 1, c) for c in range(4)]
            vals[_COL_POS] = get(nrow - 1, _COL_POS) + 20
        else:
            vals = [(get(ins-1, c) + get(ins, c)) / 2 for c in range(4)]

        tbl.blockSignals(True)
        tbl.insertRow(ins)
        for col, val in enumerate(vals):
            item = QTableWidgetItem(f"{val:.2f}")
            item.setTextAlignment(Qt.AlignCenter)
            tbl.setItem(ins, col, item)
        tbl.blockSignals(False)
        self._update_profile()

    def _delete_rib(self, row: int):
        if self._ribs_table.rowCount() <= 2:
            return
        self._ribs_table.removeRow(row)
        self._update_profile()

    def _on_rib_selected(self):
        rows = self._ribs_table.selectedItems()
        if rows:
            self._selected_rib_row = self._ribs_table.currentRow()
            self._update_profile()

    def _on_rib_cell_changed(self, item):
        self._schedule_update()

    # ── Spars tab ─────────────────────────────────────────────────────────────
    def _build_spars_tab(self) -> QWidget:
        self._spars: list[dict] = []      # spar data model
        self._selected_spar: int = -1     # index into self._spars

        container = QWidget()
        lay = QVBoxLayout(container)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        # ── Spar table ────────────────────────────────────────────────────────
        hdr = QHBoxLayout()
        hdr.addWidget(QLabel("<b>Spars</b>"))
        hdr.addStretch()
        add_btn = QPushButton("+ Add Spar")
        add_btn.clicked.connect(lambda: self._add_spar())
        hdr.addWidget(add_btn)
        lay.addLayout(hdr)

        self._spars_tbl = QTableWidget(0, 4)
        self._spars_tbl.setHorizontalHeaderLabels(
            ["Name", "Spar Type", "First Rib", "Last Rib"])
        self._spars_tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._spars_tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._spars_tbl.setAlternatingRowColors(True)
        self._spars_tbl.setMaximumHeight(160)
        self._spars_tbl.setContextMenuPolicy(Qt.CustomContextMenu)
        self._spars_tbl.customContextMenuRequested.connect(
            self._spar_table_context_menu)
        self._spars_tbl.currentCellChanged.connect(
            lambda cur_row, *_: self._on_spar_selected(cur_row))
        self._spars_tbl.itemChanged.connect(self._on_spar_cell_changed)
        lay.addWidget(self._spars_tbl)

        # ── Detail area ───────────────────────────────────────────────────────
        self._spar_detail = QGroupBox("Data")
        self._spar_detail.setEnabled(False)
        dlay = QFormLayout(self._spar_detail)
        dlay.setSpacing(5)

        # Reference: LE / TE
        ref_row = QHBoxLayout()
        self._spar_ref_le = QRadioButton("LE")
        self._spar_ref_te = QRadioButton("TE")
        self._spar_ref_le.setChecked(True)
        ref_grp = QButtonGroup(self)
        ref_grp.addButton(self._spar_ref_le)
        ref_grp.addButton(self._spar_ref_te)
        ref_row.addWidget(self._spar_ref_le)
        ref_row.addWidget(self._spar_ref_te)
        ref_row.addStretch()
        dlay.addRow("Distance from:", ref_row)

        self._spar_pos_sb = _dspin(0.0, 100.0, 25.0, 1.0, 2, "%")
        dlay.addRow("Position:", self._spar_pos_sb)

        # Round-specific
        self._spar_radius_lbl = QLabel("Radius:")
        self._spar_radius_sb  = _dspin(0.5, 50.0, 5.0, 0.5, 1, "mm")
        dlay.addRow(self._spar_radius_lbl, self._spar_radius_sb)

        self._spar_offy_lbl = QLabel("Offset Y:")
        self._spar_offy_sb  = _dspin(-50.0, 50.0, 0.0, 0.5, 1, "mm")
        dlay.addRow(self._spar_offy_lbl, self._spar_offy_sb)

        # Rectangle-specific
        self._spar_width_lbl = QLabel("Width:")
        self._spar_width_sb  = _dspin(0.5, 100.0, 12.0, 0.5, 1, "mm")
        dlay.addRow(self._spar_width_lbl, self._spar_width_sb)

        self._spar_height_lbl = QLabel("Height:")
        self._spar_height_sb  = _dspin(0.5, 100.0, 2.0, 0.5, 1, "mm")
        dlay.addRow(self._spar_height_lbl, self._spar_height_sb)

        # Spar position: independent Top / Bottom checkboxes (can enable both)
        pos_row = QHBoxLayout()
        self._spar_pos_top = QCheckBox("Top")
        self._spar_pos_bot = QCheckBox("Bottom")
        pos_row.addWidget(self._spar_pos_top)
        pos_row.addWidget(self._spar_pos_bot)
        pos_row.addStretch()
        self._spar_surface_lbl = QLabel("Surface:")
        dlay.addRow(self._spar_surface_lbl, pos_row)

        gap_row = QHBoxLayout()
        self._spar_gapf_sb = _dspin(0.0, 20.0, 0.0, 0.5, 1, "mm")
        self._spar_gapa_sb = _dspin(0.0, 20.0, 0.0, 0.5, 1, "mm")
        gap_row.addWidget(self._spar_gapf_sb)
        gap_row.addWidget(QLabel("aft:"))
        gap_row.addWidget(self._spar_gapa_sb)
        self._spar_gap_lbl = QLabel("Gap fore:")
        dlay.addRow(self._spar_gap_lbl, gap_row)

        # Aileron Cutter-specific
        self._spar_aileron_lbl  = QLabel("Hinge position:")
        self._spar_aileron_note = QLabel(
            "<small><i>Hinge line splits rib into main + aileron.<br>"
            "Position set by the 'Position' field above.</i></small>"
        )
        self._spar_aileron_note.setWordWrap(True)
        dlay.addRow(self._spar_aileron_lbl, self._spar_aileron_note)

        lay.addWidget(self._spar_detail)
        lay.addStretch()

        # Connect detail widgets
        for w in (self._spar_pos_sb, self._spar_radius_sb, self._spar_offy_sb,
                  self._spar_width_sb, self._spar_height_sb,
                  self._spar_gapf_sb, self._spar_gapa_sb):
            w.valueChanged.connect(self._on_spar_detail_changed)
        self._spar_ref_le.toggled.connect(self._on_spar_detail_changed)
        for cb in (self._spar_pos_top, self._spar_pos_bot):
            cb.toggled.connect(self._on_spar_detail_changed)

        # Default spars
        self._add_spar(name="Front Spar", spar_type="Round",
                       pos_pct=25.0, radius=5.0)
        self._add_spar(name="Rear Spar",  spar_type="Round",
                       pos_pct=60.0, radius=4.0)
        return container

    def _default_spar(self, name: str = None) -> dict:
        n = len(self._spars) + 1
        return {
            'name':      name or f"Spar #{n}",
            'type':      'Round',
            'first_rib': 1,
            'last_rib':  0,     # 0 = last rib in panel
            'ref':       'LE',
            'pos_pct':   25.0,
            'radius':    5.0,
            'offset_y':  0.0,
            'width':     12.0,
            'height':    2.0,
            'gap_fore':  0.0,
            'gap_aft':   0.0,
            'pos_top':    False,   # rect: place spar on top surface
            'pos_bottom': False,   # rect: place spar on bottom surface
        }

    def _add_spar(self, name=None, spar_type='Round', pos_pct=25.0, radius=5.0):
        s = self._default_spar(name)
        s['type']    = spar_type
        s['pos_pct'] = pos_pct
        s['radius']  = radius
        self._spars.append(s)
        self._refresh_spars_table()
        self._spars_tbl.selectRow(len(self._spars) - 1)
        self._schedule_update()

    def _delete_spar(self, row: int):
        if 0 <= row < len(self._spars):
            self._spars.pop(row)
            self._refresh_spars_table()
            self._spar_detail.setEnabled(bool(self._spars))
            self._schedule_update()

    def _refresh_spars_table(self):
        tbl = self._spars_tbl
        tbl.blockSignals(True)
        tbl.setRowCount(len(self._spars))
        for i, s in enumerate(self._spars):
            n_ribs = self._ribs_table.rowCount() if hasattr(self, '_ribs_table') else 1
            last_str = str(s['last_rib']) if s['last_rib'] > 0 else "Last"

            tbl.setItem(i, 0, QTableWidgetItem(s['name']))
            tbl.setItem(i, 2, QTableWidgetItem(str(s['first_rib'])))
            tbl.setItem(i, 3, QTableWidgetItem(last_str))

            # Type column: QComboBox as persistent editor
            if tbl.cellWidget(i, 1) is None:
                cb = QComboBox()
                cb.addItems(_SPAR_TYPES)
                cb.currentTextChanged.connect(
                    lambda txt, idx=i: self._on_spar_type_changed(idx, txt))
                tbl.setCellWidget(i, 1, cb)
            tbl.cellWidget(i, 1).blockSignals(True)
            tbl.cellWidget(i, 1).setCurrentText(s['type'])
            tbl.cellWidget(i, 1).blockSignals(False)

        tbl.blockSignals(False)

    def _spar_table_context_menu(self, pos):
        row = self._spars_tbl.rowAt(pos.y())
        menu = QMenu(self)
        add_act = QAction("Add spar", self)
        add_act.triggered.connect(lambda: self._add_spar())
        menu.addAction(add_act)
        if row >= 0:
            del_act = QAction("Delete spar", self)
            del_act.triggered.connect(lambda: self._delete_spar(row))
            menu.addAction(del_act)
        menu.exec(self._spars_tbl.viewport().mapToGlobal(pos))

    def _on_spar_selected(self, row: int):
        if row < 0 or row >= len(self._spars):
            self._spar_detail.setEnabled(False)
            return
        self._selected_spar = row
        s = self._spars[row]
        self._spar_detail.setEnabled(True)

        # Load values into detail widgets without triggering saves
        for w in (self._spar_pos_sb, self._spar_radius_sb, self._spar_offy_sb,
                  self._spar_width_sb, self._spar_height_sb,
                  self._spar_gapf_sb, self._spar_gapa_sb, self._spar_ref_le,
                  self._spar_pos_top, self._spar_pos_bot):
            w.blockSignals(True)
        self._spar_ref_le.setChecked(s['ref'] == 'LE')
        self._spar_ref_te.setChecked(s['ref'] == 'TE')
        self._spar_pos_sb.setValue(s['pos_pct'])
        self._spar_radius_sb.setValue(s['radius'])
        self._spar_offy_sb.setValue(s['offset_y'])
        self._spar_width_sb.setValue(s['width'])
        self._spar_height_sb.setValue(s['height'])
        self._spar_gapf_sb.setValue(s['gap_fore'])
        self._spar_gapa_sb.setValue(s['gap_aft'])
        self._spar_pos_top.setChecked(s.get('pos_top',    False))
        self._spar_pos_bot.setChecked(s.get('pos_bottom', False))
        for w in (self._spar_pos_sb, self._spar_radius_sb, self._spar_offy_sb,
                  self._spar_width_sb, self._spar_height_sb,
                  self._spar_gapf_sb, self._spar_gapa_sb, self._spar_ref_le,
                  self._spar_pos_top, self._spar_pos_bot):
            w.blockSignals(False)
        self._update_spar_detail_visibility(s['type'])

    def _update_spar_detail_visibility(self, spar_type: str):
        is_round   = spar_type == 'Round'
        is_rect    = spar_type == 'Rectangle'
        is_aileron = spar_type == 'Aileron Cutter'
        for w in (self._spar_radius_lbl, self._spar_radius_sb,
                  self._spar_offy_lbl,  self._spar_offy_sb):
            w.setVisible(is_round)
        for w in (self._spar_width_lbl,   self._spar_width_sb,
                  self._spar_height_lbl,  self._spar_height_sb,
                  self._spar_surface_lbl, self._spar_pos_top,
                  self._spar_pos_bot,
                  self._spar_gap_lbl,     self._spar_gapf_sb,
                  self._spar_gapa_sb):
            w.setVisible(is_rect)
        for w in (self._spar_aileron_lbl, self._spar_aileron_note):
            w.setVisible(is_aileron)

    def _on_spar_type_changed(self, idx: int, spar_type: str):
        if 0 <= idx < len(self._spars):
            self._spars[idx]['type'] = spar_type
            if self._selected_spar == idx:
                self._update_spar_detail_visibility(spar_type)
            self._schedule_update()

    def _on_spar_cell_changed(self, item):
        row = item.row()
        col = item.column()
        if row >= len(self._spars):
            return
        s = self._spars[row]
        if col == 0:
            s['name'] = item.text()
        elif col == 2:
            try:
                s['first_rib'] = max(1, int(item.text()))
            except ValueError:
                pass
        elif col == 3:
            txt = item.text().strip().lower()
            if txt in ('0', 'last', ''):
                s['last_rib'] = 0
            else:
                try:
                    s['last_rib'] = max(1, int(txt))
                except ValueError:
                    pass
        self._schedule_update()

    def _on_spar_detail_changed(self):
        idx = self._selected_spar
        if idx < 0 or idx >= len(self._spars):
            return
        s = self._spars[idx]
        s['ref']      = 'LE' if self._spar_ref_le.isChecked() else 'TE'
        s['pos_pct']  = self._spar_pos_sb.value()
        s['radius']   = self._spar_radius_sb.value()
        s['offset_y'] = self._spar_offy_sb.value()
        s['width']    = self._spar_width_sb.value()
        s['height']   = self._spar_height_sb.value()
        s['gap_fore'] = self._spar_gapf_sb.value()
        s['gap_aft']  = self._spar_gapa_sb.value()
        s['pos_top']    = self._spar_pos_top.isChecked()
        s['pos_bottom'] = self._spar_pos_bot.isChecked()
        self._schedule_update()

    # ── Leading Edge tab ──────────────────────────────────────────────────────
    def _build_leading_edge_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        scroll.setWidget(inner)
        lay = QVBoxLayout(inner)
        lay.setSpacing(10)

        type_grp = QGroupBox("Type")
        tlay = QVBoxLayout(type_grp)
        self._le_none  = QRadioButton("None (no LE)")
        self._le_strip = QRadioButton("LE Strip  (nose loft)")
        self._le_none.setChecked(True)
        le_btn_grp = QButtonGroup(self)
        for rb in (self._le_none, self._le_strip):
            le_btn_grp.addButton(rb)
            tlay.addWidget(rb)
        lay.addWidget(type_grp)

        data_grp = QGroupBox("Data")
        dlay = QFormLayout(data_grp)
        self._le_depth_sb = _dspin(0.5, 200.0, 15.0, 0.5, 1, "mm")
        dlay.addRow("LE depth:", self._le_depth_sb)
        lay.addWidget(data_grp)

        note = QLabel(
            "<small><i>The nose cross-section of each rib (from LE back to "
            "LE depth) is lofted root-to-tip into a single solid.<br>"
            "Shown in blue in 3D view. Exported as <b>le_strip.stl</b>.</i></small>"
        )
        note.setWordWrap(True)
        lay.addWidget(note)
        lay.addStretch()

        def _le_mode_changed():
            data_grp.setEnabled(self._le_strip.isChecked())
            self._schedule_update()

        _le_mode_changed()
        self._le_none.toggled.connect(_le_mode_changed)
        self._le_strip.toggled.connect(_le_mode_changed)
        self._le_depth_sb.valueChanged.connect(self._schedule_update)
        return scroll

    # ── Trailing Edge tab ─────────────────────────────────────────────────────
    def _build_trailing_edge_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        scroll.setWidget(inner)
        lay = QVBoxLayout(inner)
        lay.setSpacing(10)

        type_grp = QGroupBox("Type")
        tlay = QVBoxLayout(type_grp)
        self._te_none  = QRadioButton("None (no TE)")
        self._te_strip = QRadioButton("Flat Strip")
        self._te_none.setChecked(True)
        te_btn_grp = QButtonGroup(self)
        for rb in (self._te_none, self._te_strip):
            te_btn_grp.addButton(rb)
            tlay.addWidget(rb)
        lay.addWidget(type_grp)

        data_grp = QGroupBox("Data")
        dlay = QFormLayout(data_grp)
        self._te_depth_sb  = _dspin(0.5, 100.0, 5.0, 0.5, 1, "mm")
        self._te_height_sb = _dspin(0.5, 100.0, 15.0, 0.5, 1, "mm")
        self._te_depth_lbl  = QLabel("Strip depth:")
        self._te_height_lbl = QLabel("Strip height:")
        dlay.addRow(self._te_depth_lbl,  self._te_depth_sb)
        dlay.addRow(self._te_height_lbl, self._te_height_sb)
        lay.addWidget(data_grp)

        note = QLabel(
            "<small><i>TE piece runs along the span at the trailing edge.<br>"
            "Shown in red in the 3D view. Exported as <b>te_strip.stl</b>.</i></small>"
        )
        note.setWordWrap(True)
        lay.addWidget(note)
        lay.addStretch()

        def _te_mode_changed():
            is_strip = self._te_strip.isChecked()
            self._te_depth_lbl.setVisible(is_strip)
            self._te_depth_sb.setVisible(is_strip)
            self._te_height_lbl.setVisible(is_strip)
            self._te_height_sb.setVisible(is_strip)
            self._schedule_update()

        _te_mode_changed()
        for rb in (self._te_none, self._te_strip):
            rb.toggled.connect(_te_mode_changed)
        for w in (self._te_depth_sb, self._te_height_sb):
            w.valueChanged.connect(self._schedule_update)
        return scroll

    # ── RIGHT PANEL ───────────────────────────────────────────────────────────
    def _build_right(self) -> QWidget:
        container = QWidget()
        vlay = QVBoxLayout(container)
        vlay.setContentsMargins(4, 4, 4, 4)
        vlay.setSpacing(4)

        views = QSplitter(Qt.Horizontal)

        # 2D profile — shows the currently selected rib
        frame2d = QGroupBox("2D Profile View  (selected rib)")
        lay2d   = QVBoxLayout(frame2d)
        self._fig2d = Figure(figsize=(5, 4), dpi=100)
        self._ax2d  = self._fig2d.add_subplot(111)
        self._fig2d.patch.set_facecolor("#f5f5f5")
        self._canvas2d = FigureCanvasQTAgg(self._fig2d)
        lay2d.addWidget(self._canvas2d)
        lay2d.addWidget(NavigationToolbar2QT(self._canvas2d))
        views.addWidget(frame2d)

        # 3D panel view — all rib outlines stacked along span
        frame3d = QGroupBox("3D Panel View  —  drag to orbit  |  scroll to zoom")
        lay3d   = QVBoxLayout(frame3d)
        self._fig3d = Figure(figsize=(5, 4), dpi=100)
        self._ax3d  = self._fig3d.add_subplot(111, projection="3d")
        self._fig3d.patch.set_facecolor("#f0f0f0")
        self._canvas3d = FigureCanvasQTAgg(self._fig3d)
        lay3d.addWidget(self._canvas3d)
        lay3d.addWidget(NavigationToolbar2QT(self._canvas3d))
        views.addWidget(frame3d)

        views.setSizes([600, 600])
        vlay.addWidget(views, 1)

        # Visualisation options
        vis_box = QGroupBox("Visualisation Options")
        vis_lay = QHBoxLayout(vis_box)
        self._vis_profile = QCheckBox("Profile");       self._vis_profile.setChecked(True)
        self._vis_fill    = QCheckBox("Fill");           self._vis_fill.setChecked(True)
        self._vis_chord   = QCheckBox("Chord Line");     self._vis_chord.setChecked(True)
        self._vis_qc      = QCheckBox("Quarter Chord");  self._vis_qc.setChecked(True)
        self._vis_spars   = QCheckBox("Spar Holes");     self._vis_spars.setChecked(True)
        self._vis_skin    = QCheckBox("Skin (LE→TE)");   self._vis_skin.setChecked(True)
        for cb in (self._vis_profile, self._vis_fill, self._vis_chord,
                   self._vis_qc, self._vis_spars, self._vis_skin):
            vis_lay.addWidget(cb)
            cb.toggled.connect(self._update_profile)
        vis_lay.addStretch()
        vlay.addWidget(vis_box)

        return container

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _get_airfoil_coords(self) -> np.ndarray | None:
        try:
            if self._src_naca.isChecked():
                code = self._naca_edit.text().strip()
                if len(code) != 4 or not code.isdigit():
                    return None
                return naca4(code, n_points=200)
            else:
                if not self._dat_filepath:
                    return None
                return resample(load_dat(self._dat_filepath), n=200)
        except Exception as e:
            self.statusBar().showMessage(f"Airfoil error: {e}", 4000)
            return None

    def _spar_to_hole(self, s: dict) -> dict | None:
        """Convert a spar dict to a hole dict for Rib._subtract_spar_holes.
        Returns None for Aileron Cutter (handled via split, not a hole)."""
        frac = s['pos_pct'] / 100.0
        x_frac = frac if s['ref'] == 'LE' else 1.0 - frac
        if s['type'] == 'Round':
            return {'type': 'round', 'x_frac': x_frac, 'y_frac': 0.0,
                    'diameter': s['radius'] * 2.0}
        elif s['type'] == 'Rectangle':
            return {'type': 'rect', 'x_frac': x_frac, 'y_frac': 0.0,
                    'width': s['width'], 'height': s['height'],
                    'pos_top':    s.get('pos_top',    False),
                    'pos_bottom': s.get('pos_bottom', False)}
        # Aileron Cutter → not a spar hole
        return None

    def _aileron_hinge_for_rib(self, rib_num: int) -> float | None:
        """Return hinge x_frac for the aileron cutter that applies to this rib, or None."""
        n_ribs = self._ribs_table.rowCount() if hasattr(self, '_ribs_table') else 1
        for s in self._spars:
            if s['type'] != 'Aileron Cutter':
                continue
            first = s['first_rib']
            last  = s['last_rib'] if s['last_rib'] > 0 else n_ribs
            if first <= rib_num <= last:
                frac = s['pos_pct'] / 100.0
                return frac if s['ref'] == 'LE' else 1.0 - frac
        return None

    def _spar_holes_for_rib(self, rib_num: int) -> list:
        """Return hole dicts for spar cutouts that apply to rib_num (1-based).
        Aileron Cutters are excluded (they split instead of cut)."""
        n_ribs = self._ribs_table.rowCount() if hasattr(self, '_ribs_table') else 1
        holes = []
        for s in self._spars:
            first = s['first_rib']
            last  = s['last_rib'] if s['last_rib'] > 0 else n_ribs
            if first <= rib_num <= last:
                h = self._spar_to_hole(s)
                if h:
                    holes.append(h)
        return holes

    def _sweep_offset(self, span_pos: float) -> float:
        """LE x-offset (mm) at a given span position due to sweep angle."""
        return span_pos * np.tan(np.radians(self._sweep_sb.value()))

    def _ribs_from_table(self) -> list[Rib]:
        coords = self._get_airfoil_coords()
        if coords is None:
            return []
        ribs = []
        for row in range(self._ribs_table.rowCount()):
            chord = _table_float(self._ribs_table.item(row, _COL_CHORD), 200)
            twist = _table_float(self._ribs_table.item(row, _COL_TWIST), 0)
            thick = _table_float(self._ribs_table.item(row, _COL_THICK), 3)
            holes = self._spar_holes_for_rib(row + 1)
            ribs.append(Rib(airfoil=coords, chord=chord, twist=twist,
                            thickness=thick, spar_holes=holes))
        return ribs

    def _selected_rib(self) -> Rib | None:
        ribs = self._ribs_from_table()
        if not ribs:
            return None
        idx = max(0, min(self._selected_rib_row, len(ribs) - 1))
        return ribs[idx]

    # ── 2D profile update ─────────────────────────────────────────────────────
    def _schedule_update(self):
        self._debounce.start()

    def _update_profile(self):
        if not hasattr(self, "_ax2d"):
            log.debug("_update_profile: skipped — _ax2d not yet created")
            return
        rib = self._selected_rib()
        if rib is None:
            log.debug("_update_profile: no rib selected")
            return
        log.debug("_update_profile: rib %d  chord=%.1f  twist=%.2f",
                  self._selected_rib_row + 1, rib.chord, rib.twist)
        self._current_rib = rib

        c = rib.airfoil
        self._info_camber.setText(f"{c[:, 1].max() * 100:.2f} % chord")
        self._info_thick.setText( f"{(c[:, 1].max() - c[:, 1].min()) * 100:.2f} % chord")
        self._info_pts.setText(str(len(c)))

        ax = self._ax2d
        ax.clear()
        ax.set_facecolor("#fafafa")
        pts = rib.profile_2d()

        if self._vis_profile.isChecked():
            ax.plot(pts[:, 0], pts[:, 1], color="#1a6bcc", linewidth=1.8, zorder=3)
        if self._vis_fill.isChecked():
            ax.fill(pts[:, 0], pts[:, 1], alpha=0.15, color="#1a6bcc", zorder=2)
        if self._vis_chord.isChecked():
            ax.axhline(0, color="#888", linestyle="--", linewidth=0.9, label="Chord line")
        if self._vis_qc.isChecked():
            qc = rib.chord * 0.25
            ax.axvline(qc, color="#e07000", linestyle=":", linewidth=1.1,
                       label=f"¼-chord ({qc:.0f} mm)")
        if self._vis_spars.isChecked():
            from matplotlib.patches import Rectangle as MplRect
            for hole in rib.spar_holes:
                xf  = hole['x_frac']
                cx  = xf * rib.chord
                if hole['type'] == 'round':
                    cy = hole.get('y_frac', 0.0) * rib.chord
                    r  = hole['diameter'] / 2
                    ax.add_patch(Circle((cx, cy), r, color="#cc2222",
                                        fill=True, alpha=0.25, linewidth=1.5, zorder=4))
                    ax.plot(cx, cy, "+", color="#cc2222", markersize=9, zorder=5)
                else:
                    w, h = hole['width'], hole['height']
                    pos_top = hole.get('pos_top', False)
                    pos_bot = hole.get('pos_bottom', False)
                    rects = []
                    if pos_top:
                        ys = rib._surface_y_at_x(xf, 'top')
                        rects.append((cx, ys - h / 2.0))
                    if pos_bot:
                        ys = rib._surface_y_at_x(xf, 'bottom')
                        rects.append((cx, ys + h / 2.0))
                    if not rects:
                        rects.append((cx, hole.get('y_frac', 0.0) * rib.chord))
                    for rx, ry in rects:
                        ax.add_patch(MplRect((rx - w/2, ry - h/2), w, h,
                                             color="#cc2222", fill=True, alpha=0.25,
                                             linewidth=1.5, zorder=4))
                        ax.plot(rx, ry, "+", color="#cc2222", markersize=9, zorder=5)

        # Aileron hinge line
        hinge = self._aileron_hinge_for_rib(self._selected_rib_row + 1)
        if hinge is not None:
            hx = hinge * rib.chord
            ax.axvline(hx, color="#e07000", linestyle="-.", linewidth=1.3,
                       label=f"Aileron hinge ({hx:.0f} mm)")

        code  = self._naca_edit.text() if self._src_naca.isChecked() else "Custom"
        r_idx = self._selected_rib_row
        ax.set_title(
            f"Rib {r_idx + 1}  |  NACA {code}  |  chord {rib.chord:.0f} mm  |  "
            f"twist {rib.twist:+.1f}°",
            fontsize=8.5,
        )
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("x (mm)", fontsize=8)
        ax.set_ylabel("y (mm)", fontsize=8)
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.25)
        ax.tick_params(labelsize=7)
        self._fig2d.tight_layout()
        self._canvas2d.draw_idle()

        # Also refresh the 3D panel outline view
        self._draw_panel_outlines()

    # ── 3D panel outline view (fast, no mesh) ─────────────────────────────────
    def _draw_panel_outlines(self):
        tbl  = self._ribs_table
        nrow = tbl.rowCount()
        if nrow == 0:
            return
        coords = self._get_airfoil_coords()
        if coords is None:
            return

        ax = self._ax3d
        ax.clear()
        ax.set_facecolor("#f0f0f0")

        positions = []
        rib_profiles = []   # list of (N,2) scaled+twisted profiles

        for row in range(nrow):
            pos   = _table_float(tbl.item(row, _COL_POS),   0)
            chord = _table_float(tbl.item(row, _COL_CHORD), 200)
            twist = _table_float(tbl.item(row, _COL_TWIST), 0)
            thick = _table_float(tbl.item(row, _COL_THICK), 3)
            rib   = Rib(airfoil=coords, chord=chord, twist=twist,
                        thickness=thick, spar_holes=[])
            pts   = rib.profile_2d()
            positions.append(pos)
            rib_profiles.append(pts)

            # Draw rib outline — highlight selected rib in orange
            color  = "#e07000" if row == self._selected_rib_row else "#4682B4"
            lw     = 1.8      if row == self._selected_rib_row else 0.9
            alpha  = 1.0      if row == self._selected_rib_row else 0.6
            sweep_x = self._sweep_offset(pos)
            xs, ys = pts[:, 0] + sweep_x, pts[:, 1]
            zs     = np.full(len(xs), pos)
            ax.plot(xs, ys, zs, color=color, linewidth=lw, alpha=alpha)

        # Draw skin lines (LE and TE rails connecting all ribs)
        if self._vis_skin.isChecked() and len(rib_profiles) >= 2:
            le_x = [p[0, 0]  + self._sweep_offset(positions[i]) for i, p in enumerate(rib_profiles)]
            le_y = [p[0, 1]  for p in rib_profiles]
            te_x = [p[len(p)//2, 0] + self._sweep_offset(positions[i]) for i, p in enumerate(rib_profiles)]
            te_y = [p[len(p)//2, 1] for p in rib_profiles]
            zs   = positions
            ax.plot(le_x, le_y, zs, color="#888", linewidth=0.8, linestyle="--", alpha=0.6)
            ax.plot(te_x, te_y, zs, color="#888", linewidth=0.8, linestyle="--", alpha=0.6)

        # Draw aileron hinge rails (amber dashed)
        if self._vis_spars.isChecked():
            for s in self._spars:
                if s['type'] != 'Aileron Cutter':
                    continue
                frac  = s['pos_pct'] / 100.0
                xf    = frac if s['ref'] == 'LE' else 1.0 - frac
                first = s['first_rib'] - 1
                last  = (s['last_rib'] - 1) if s['last_rib'] > 0 else (nrow - 1)
                ax_pts, ay_pts, az_pts = [], [], []
                for row_i in range(first, min(last + 1, nrow)):
                    chord = _table_float(tbl.item(row_i, _COL_CHORD), 200)
                    ax_pts.append(xf * chord + self._sweep_offset(positions[row_i]))
                    ay_pts.append(0.0)
                    az_pts.append(positions[row_i])
                if ax_pts:
                    ax.plot(ax_pts, ay_pts, az_pts, color="#e07000", linewidth=1.4,
                            linestyle="-.", alpha=0.85)

        # Draw LE/TE structural strip rails in wireframe
        if self._vis_spars.isChecked():
            if hasattr(self, '_le_strip') and self._le_strip.isChecked():
                depth = self._le_depth_sb.value()
                # Show both the LE edge and the cut-off line
                le_x  = [self._sweep_offset(positions[i]) for i in range(nrow)]
                cut_x = [self._sweep_offset(positions[i]) + depth for i in range(nrow)]
                ax.plot(le_x,  [0.0]*nrow, positions, color="#4682B4",
                        linewidth=1.8, linestyle="-", alpha=0.9)
                ax.plot(cut_x, [0.0]*nrow, positions, color="#4682B4",
                        linewidth=0.9, linestyle="--", alpha=0.6)
            if hasattr(self, '_te_strip') and self._te_strip.isChecked():
                depth = self._te_depth_sb.value()
                tx2 = [self._sweep_offset(positions[i]) +
                       _table_float(tbl.item(i, _COL_CHORD), 200) - depth / 2.0
                       for i in range(nrow)]
                ax.plot(tx2, [0.0]*nrow, positions, color="#cc3333",
                        linewidth=1.8, linestyle="-", alpha=0.9)

        # Draw spar hole centre rails
        if self._vis_spars.isChecked():
            for s in self._spars:
                if s['type'] == 'Aileron Cutter':
                    continue
                frac  = s['pos_pct'] / 100.0
                xf    = frac if s['ref'] == 'LE' else 1.0 - frac
                first = s['first_rib'] - 1          # 0-indexed
                last  = (s['last_rib'] - 1) if s['last_rib'] > 0 else (nrow - 1)
                sx, sy, sz = [], [], []
                for row_i in range(first, min(last + 1, nrow)):
                    chord = _table_float(tbl.item(row_i, _COL_CHORD), 200)
                    sx.append(xf * chord + self._sweep_offset(positions[row_i]))
                    sy.append(0.0)
                    sz.append(positions[row_i])
                if sx:
                    ax.plot(sx, sy, sz, color="#cc2222", linewidth=1.0,
                            linestyle=":", alpha=0.7)

        # Equal physical scale: 1 mm looks the same on every axis.
        # Camber is padded to at least 30 % of chord so the profile is readable.
        all_x = np.concatenate([p[:, 0] + self._sweep_offset(positions[i])
                                 for i, p in enumerate(rib_profiles)])
        all_y = np.concatenate([p[:, 1] for p in rib_profiles])
        all_z = np.array(positions)
        xr   = float(all_x.max() - all_x.min())
        yr   = float(all_y.max() - all_y.min())
        zr   = float(all_z.max() - all_z.min()) if all_z.max() > all_z.min() else xr
        # pad camber so the airfoil shape stays readable
        yr_vis = max(yr, xr * 0.30)
        mid_x  = float((all_x.max() + all_x.min()) / 2)
        mid_y  = float((all_y.max() + all_y.min()) / 2)
        mid_z  = float((all_z.max() + all_z.min()) / 2)

        ax.set_xlim(mid_x - xr / 2,      mid_x + xr / 2)
        ax.set_ylim(mid_y - yr_vis / 2,   mid_y + yr_vis / 2)
        ax.set_zlim(mid_z - zr / 2,       mid_z + zr / 2)
        # set_box_aspect makes the visual box proportional to the data ranges
        # so 1 mm on chord == 1 mm on span (physically correct)
        ax.set_box_aspect([xr, yr_vis, zr])
        log.debug("panel_outlines: xr=%.1f  yr_vis=%.1f  zr=%.1f  box_aspect=[%.1f,%.1f,%.1f]",
                  xr, yr_vis, zr, xr, yr_vis, zr)

        ax.set_xlabel("chord (mm)",  fontsize=7)
        ax.set_ylabel("camber (mm)", fontsize=7)
        ax.set_zlabel("span (mm)",   fontsize=7)
        ax.set_title(
            f"{nrow} ribs  |  span {positions[-1] - positions[0]:.0f} mm  "
            f"|  orange = selected rib",
            fontsize=8,
        )
        ax.view_init(elev=20, azim=-55)
        ax.tick_params(labelsize=6)
        # NOTE: tight_layout() on a 3D axes resets box geometry — don't call it
        self._canvas3d.draw_idle()

    # ── 3D mesh (Update 3D View button — all ribs) ────────────────────────────
    def _update_3d(self):
        ribs = self._ribs_from_table()
        if not ribs:
            self.statusBar().showMessage("Set valid parameters first.", 3000)
            return
        tbl   = self._ribs_table
        n_ribs = tbl.rowCount()
        positions = [_table_float(tbl.item(i, _COL_POS))   for i in range(n_ribs)]
        chords    = [_table_float(tbl.item(i, _COL_CHORD), 200) for i in range(n_ribs)]
        thicks    = [_table_float(tbl.item(i, _COL_THICK), 3)   for i in range(n_ribs)]
        translations = [(self._sweep_offset(p), 0.0, p) for p in positions]

        # Build spar specs for the worker
        spar_specs = []
        for s in self._spars:
            first_idx = s['first_rib'] - 1
            last_idx  = (s['last_rib'] - 1) if s['last_rib'] > 0 else (n_ribs - 1)
            row_range = range(max(0, first_idx), min(last_idx + 1, n_ribs))

            # Determine which surfaces need a spar solid
            is_rect = s['type'] == 'Rectangle'
            pos_top = is_rect and s.get('pos_top', False)
            pos_bot = is_rect and s.get('pos_bottom', False)
            # Each checked surface gets its own spar solid
            surfaces = []
            if pos_top:
                surfaces.append('top')
            if pos_bot:
                surfaces.append('bottom')
            if not surfaces:
                surfaces.append(None)  # Round / neither checked → y=0

            for surface in surfaces:
                rib_points = []
                for row_i in row_range:
                    pos   = positions[row_i]
                    chord = chords[row_i]
                    thick = thicks[row_i]
                    frac  = s['pos_pct'] / 100.0
                    xf    = frac if s['ref'] == 'LE' else 1.0 - frac
                    x     = xf * chord + self._sweep_offset(pos)
                    y_center = 0.0
                    if surface == 'top':
                        y_surf   = ribs[row_i]._surface_y_at_x(xf, 'top')
                        y_center = y_surf - s['height'] / 2.0
                    elif surface == 'bottom':
                        y_surf   = ribs[row_i]._surface_y_at_x(xf, 'bottom')
                        y_center = y_surf + s['height'] / 2.0
                    rib_points.append((x, y_center, pos, thick))
                spar_specs.append({
                    'type':       s['type'],
                    'label':      'spar',
                    'radius':     s['radius'],
                    'width':      s['width'],
                    'height':     s['height'],
                    'rib_points': rib_points,
                })
        # Append LE/TE structural strips
        spar_specs.extend(self._le_te_spar_specs(positions, chords, thicks))

        # Build aileron hinges per rib
        aileron_hinges = [self._aileron_hinge_for_rib(i + 1) for i in range(n_ribs)]
        ribs_trans_hinge = list(zip(ribs, translations, aileron_hinges))

        self._btn_update3d.setEnabled(False)
        self.statusBar().showMessage(f"Building {len(ribs)} rib meshes + {len(spar_specs)} spars…")
        self._mesh_worker = _MeshWorker(ribs_trans_hinge, spar_specs,
                                        le_depth=self._le_depth_value())
        self._mesh_worker.mesh_ready.connect(self._on_mesh_ready)
        self._mesh_worker.error.connect(self._on_mesh_error)
        self._mesh_worker.finished.connect(lambda: self._btn_update3d.setEnabled(True))
        self._mesh_worker.start()

    def _on_mesh_ready(self, payload):
        rib_mesh, spar_meshes, aileron_meshes = payload
        log.info("on_mesh_ready: rib_faces=%d  spar_objects=%d  aileron_pieces=%d",
                 len(rib_mesh.faces), len(spar_meshes), len(aileron_meshes))
        ax = self._ax3d
        ax.clear()
        ax.set_facecolor("#f0f0f0")

        # Draw ribs (blue)
        if len(rib_mesh.faces) > 0:
            tris = rib_mesh.vertices[rib_mesh.faces]
            poly = Poly3DCollection(tris, alpha=0.75, linewidth=0.08)
            poly.set_facecolor("#4682B4")
            poly.set_edgecolor("#1a3a5c")
            ax.add_collection3d(poly)

        # Draw aileron pieces (amber)
        for am in aileron_meshes:
            atris = am.vertices[am.faces]
            apoly = Poly3DCollection(atris, alpha=0.80, linewidth=0.08)
            apoly.set_facecolor("#e07000")
            apoly.set_edgecolor("#7a3a00")
            ax.add_collection3d(apoly)

        # Draw spar / LE / TE meshes — colored by label
        _label_colors = {
            'spar':     "#2ecc40",   # green
            'le_strip': "#4682B4",   # blue
            'te_strip': "#cc3333",   # red
        }
        for label, mesh in spar_meshes:
            ctris = mesh.vertices[mesh.faces]
            cpoly = Poly3DCollection(ctris, alpha=0.85, linewidth=0.0)
            cpoly.set_facecolor(_label_colors.get(label, "#2ecc40"))
            ax.add_collection3d(cpoly)

        # Axis limits — base on rib mesh, same proportional logic as wireframe
        b      = rib_mesh.bounds
        xr     = float(b[1, 0] - b[0, 0])
        yr     = float(b[1, 1] - b[0, 1])
        zr     = float(b[1, 2] - b[0, 2])
        yr_vis = max(yr, xr * 0.30)
        mid_x  = float((b[1, 0] + b[0, 0]) / 2)
        mid_y  = float((b[1, 1] + b[0, 1]) / 2)
        mid_z  = float((b[1, 2] + b[0, 2]) / 2)
        ax.set_xlim(mid_x - xr / 2,      mid_x + xr / 2)
        ax.set_ylim(mid_y - yr_vis / 2,   mid_y + yr_vis / 2)
        ax.set_zlim(mid_z - zr / 2,       mid_z + zr / 2)
        ax.set_box_aspect([xr, yr_vis, zr])
        log.debug("on_mesh_ready: xr=%.1f  yr_vis=%.1f  zr=%.1f", xr, yr_vis, zr)

        n_ribs = self._ribs_table.rowCount()
        ax.set_xlabel("chord (mm)",  fontsize=7)
        ax.set_ylabel("camber (mm)", fontsize=7)
        ax.set_zlabel("span (mm)",   fontsize=7)
        n_spars = sum(1 for lbl, _ in spar_meshes if lbl == 'spar')
        n_le    = sum(1 for lbl, _ in spar_meshes if lbl == 'le_strip')
        n_te    = sum(1 for lbl, _ in spar_meshes if lbl == 'te_strip')
        extra = []
        if n_le:  extra.append(f"LE")
        if n_te:  extra.append(f"TE")
        if aileron_meshes: extra.append(f"{len(aileron_meshes)} ailerons")
        extra_str = ("  |  " + "  |  ".join(extra)) if extra else ""
        ax.set_title(
            f"{n_ribs} ribs + {n_spars} spars{extra_str}  |  "
            f"{len(rib_mesh.faces)} rib faces  |  watertight: {rib_mesh.is_watertight}",
            fontsize=8,
        )
        ax.view_init(elev=20, azim=-55)
        ax.tick_params(labelsize=6)
        self._canvas3d.draw()
        self.statusBar().showMessage(
            f"Mesh ready — {len(rib_mesh.faces)} rib faces  |  "
            f"{n_spars} spars  |  {n_le} LE  |  {n_te} TE  |  {len(aileron_meshes)} ailerons"
        )

    def _on_mesh_error(self, msg: str):
        self.statusBar().showMessage(f"Mesh error: {msg}", 8000)

    # ── Airfoil picker ────────────────────────────────────────────────────────
    def _populate_naca_list(self):
        self._naca_list.clear()
        flt = self._filter_edit.text().upper()
        for code in NACA_PRESETS:
            label = f"NACA {code}"
            if flt in label:
                self._naca_list.addItem(QListWidgetItem(label))

    def _on_naca_selected(self, item: QListWidgetItem):
        self._naca_edit.setText(item.text().replace("NACA ", "").strip())
        self._src_naca.setChecked(True)

    def _browse_dat(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Airfoil .dat file", "", "DAT files (*.dat);;All files (*)"
        )
        if path:
            self._dat_filepath = path
            self._dat_label.setText(os.path.basename(path))
            self._dat_label.setStyleSheet("color: black;")
            self._src_dat.setChecked(True)
            self._schedule_update()

    # ── Spar + LE/TE mesh builder (used by export) ────────────────────────────
    def _build_spar_meshes(self) -> list[tuple[str, object]]:
        """Return [(filename_stem, trimesh)] for each spar/LE/TE solid."""
        import trimesh as tm
        tbl    = self._ribs_table
        n_ribs = tbl.rowCount()
        positions = [_table_float(tbl.item(i, _COL_POS))        for i in range(n_ribs)]
        chords    = [_table_float(tbl.item(i, _COL_CHORD), 200) for i in range(n_ribs)]
        thicks    = [_table_float(tbl.item(i, _COL_THICK), 3)   for i in range(n_ribs)]

        ribs_objs = self._ribs_from_table()

        result = []
        for s in self._spars:
            first_idx = s['first_rib'] - 1
            last_idx  = (s['last_rib'] - 1) if s['last_rib'] > 0 else (n_ribs - 1)
            row_range = range(max(0, first_idx), min(last_idx + 1, n_ribs))

            is_rect = s['type'] == 'Rectangle'
            pt = is_rect and s.get('pos_top', False)
            pb = is_rect and s.get('pos_bottom', False)
            surfaces = []
            if pt:
                surfaces.append('top')
            if pb:
                surfaces.append('bottom')
            if not surfaces:
                surfaces.append(None)

            for surface in surfaces:
                suffix = f"_{surface}" if surface and (pt and pb) else ""
                pts = []
                for row_i in row_range:
                    frac = s['pos_pct'] / 100.0
                    xf   = frac if s['ref'] == 'LE' else 1.0 - frac
                    x    = xf * chords[row_i] + self._sweep_offset(positions[row_i])
                    y_center = 0.0
                    if surface == 'top' and row_i < len(ribs_objs):
                        y_surf   = ribs_objs[row_i]._surface_y_at_x(xf, 'top')
                        y_center = y_surf - s['height'] / 2.0
                    elif surface == 'bottom' and row_i < len(ribs_objs):
                        y_surf   = ribs_objs[row_i]._surface_y_at_x(xf, 'bottom')
                        y_center = y_surf + s['height'] / 2.0
                    pts.append((x, y_center, positions[row_i], thicks[row_i]))
                spec = {'type': s['type'], 'name': s['name'] + suffix,
                        'radius': s['radius'], 'width': s['width'],
                        'height': s['height'], 'rib_points': pts}
                mesh = _make_spar_solid(spec, tm)
                if mesh is not None:
                    result.append((s['name'] + suffix, mesh))

        # TE strip
        for spec in self._le_te_spar_specs(positions, chords, thicks):
            spec['name'] = spec['label']
            mesh = _make_spar_solid(spec, tm)
            if mesh is not None:
                result.append((spec['name'], mesh))

        # LE nose loft
        le_depth = self._le_depth_value()
        if le_depth:
            transl = [(self._sweep_offset(positions[i]), 0.0, positions[i])
                      for i in range(n_ribs)]
            hinges = [None] * n_ribs
            rth    = list(zip(ribs_objs, transl, hinges))
            le_mesh = _build_nose_loft(rth, le_depth)
            if le_mesh is not None:
                result.append(('le_strip', le_mesh))
        return result

    def _le_te_spar_specs(self, positions, chords, thicks) -> list[dict]:
        """Build spar-spec dicts for the TE structural strip.
        (LE is handled as a nose loft, not a spar spec.)"""
        specs = []
        n = len(positions)
        if n == 0:
            return specs
        # Trailing Edge flat strip  (y=0 → centred on chord plane)
        if hasattr(self, '_te_strip') and self._te_strip.isChecked():
            depth  = self._te_depth_sb.value()
            height = self._te_height_sb.value()
            pts = [(self._sweep_offset(positions[i]) + chords[i] - depth / 2.0,
                    0.0, positions[i], thicks[i]) for i in range(n)]
            specs.append({'type': 'Rectangle', 'label': 'te_strip',
                          'radius': 0, 'width': depth, 'height': height,
                          'rib_points': pts})
        return specs

    def _le_depth_value(self) -> float | None:
        """Return LE depth in mm if LE strip is enabled, else None."""
        if hasattr(self, '_le_strip') and self._le_strip.isChecked():
            return self._le_depth_sb.value()
        return None

    # ── Export ────────────────────────────────────────────────────────────────
    def _export_stl(self):
        ribs = self._ribs_from_table()
        if not ribs:
            self.statusBar().showMessage("No ribs to export.", 3000)
            return

        directory = QFileDialog.getExistingDirectory(
            self, f"Export {len(ribs)} ribs + spars — choose output folder"
        )
        if not directory:
            return

        try:
            import trimesh as tm
            coords = self._get_airfoil_coords()
            rib_count = 0
            aileron_count = 0
            tbl = self._ribs_table
            n_ribs = tbl.rowCount()
            positions = [_table_float(tbl.item(i, _COL_POS)) for i in range(n_ribs)]

            for i, rib in enumerate(ribs):
                hinge = self._aileron_hinge_for_rib(i + 1)
                tx = self._sweep_offset(positions[i])
                tz = positions[i]
                if hinge is not None:
                    main_m, ail_m = rib.split_at_aileron(hinge)
                    if main_m is not None:
                        main_m.apply_translation([tx, 0.0, tz])
                        main_m.export(os.path.join(directory, f"rib_{i:03d}.stl"))
                        rib_count += 1
                    if ail_m is not None:
                        ail_m.apply_translation([tx, 0.0, tz])
                        ail_m.export(os.path.join(directory, f"aileron_{i:03d}.stl"))
                        aileron_count += 1
                else:
                    m = rib.to_mesh()
                    m.apply_translation([tx, 0.0, tz])
                    m.export(os.path.join(directory, f"rib_{i:03d}.stl"))
                    rib_count += 1

            # Spars
            spar_meshes = self._build_spar_meshes()
            for name, mesh in spar_meshes:
                safe = name.replace(" ", "_").replace("/", "-")
                path = os.path.join(directory, f"spar_{safe}.stl")
                mesh.export(path)
                log.info("export: spar → %s", path)

            self.statusBar().showMessage(
                f"Exported {rib_count} ribs + {aileron_count} ailerons + "
                f"{len(spar_meshes)} spars → {directory}"
            )
            log.info("export done → %s", directory)
        except Exception as e:
            log.error("export error: %s", e)
            self.statusBar().showMessage(f"Export error: {e}", 6000)


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import matplotlib
    log.info("startup: Python %s  matplotlib %s", sys.version.split()[0], matplotlib.__version__)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = WingGeneratorWindow()
    win.show()
    sys.exit(app.exec())
