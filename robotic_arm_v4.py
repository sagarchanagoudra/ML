"""
6-Axis Robotic Arm Simulator - Version 4 (PyVista / VTK)
=======================================================
The existing kinematic robot from Version 3 is rendered with a real VTK
pipeline through PyVista:

* detailed articulated industrial-arm geometry (links, joints, bolts,
  cable conduits, flanges, gripper fingers)
* physically based materials (metallic / roughness / colour), image based
  lighting, three-point scene lighting, SSAO ambient occlusion and shadow
  mapping
* import of STL / OBJ / PLY / GLB / GLTF / VTP / VTK / 3MF meshes, mounted on
  any robot link and driven by the same forward/inverse kinematics
* the complete v3 controls are preserved: joint sliders, Cartesian IK target,
  gripper, pick & place, velocity-limited trajectories and the kinematic
  collision guard.

Physics / rigid-body contact simulation is intentionally left for a later
stage; the status panel marks that. The existing trimesh collision guard is
kept because it drives collision-aware IK and trajectory safety.

Install (known-good versions for this machine's application-control policy):
    python -m pip install numpy scipy trimesh "python-fcl==0.7.0.10" ^
        "vtk==9.4.2" pyvista pyvistaqt PySide6 PyOpenGL

Note: VTK 9.3.1 / 9.7.2 and python-fcl 0.7.0.11 binaries were blocked by
Smart App Control here; 9.4.2 and 0.7.0.10 are allowed. Collision detection
automatically disables itself if FCL cannot load.

Run:
    python robotic_arm_v4.py

Note (Windows): if Smart App Control / an application-control policy blocks
unsigned VTK ``.pyd`` files, VTK cannot load. This launcher detects that and
falls back to the Version 3 PyOpenGL viewer instead of crashing.
"""

import ctypes
import os
import sys
import time

import numpy as np
import trimesh

import robotic_arm_v3 as core
from robotic_arm_v3 import (
    COLLISION_SKIP,
    CUBE_SIZE,
    FINGER_LEN,
    FRAME_MS,
    GRIP_CLOSED_GAP,
    GRIP_OPEN_GAP,
    HOME_DEG,
    L1,
    L2,
    L3,
    L4,
    LIMITS_DEG,
    PICK_LIFT,
    PICK_POS,
    PLACE_POS,
    TCP_OFFSET,
    _pair,
    clamp_q,
    collision_transforms,
    fk,
    fk_frames,
    interpolate_q,
    solve_ik_position,
    solve_ik_pose,
    tcp_of,
)


# ---------------------------- 4x4 transforms ----------------------------

def transform(rotation=None, translation=None, scale=1.0):
    """Build a 4x4 homogeneous transform (row-major, VTK friendly)."""
    M = np.eye(4, dtype=float)
    if rotation is not None:
        M[:3, :3] = np.asarray(rotation, dtype=float) * float(scale)
    else:
        M[:3, :3] *= float(scale)
    if translation is not None:
        M[:3, 3] = np.asarray(translation, dtype=float)
    return M


def translation(y=0.0, x=0.0, z=0.0):
    """Local translation matrix; default order keeps finger code readable."""
    return transform(translation=(x, y, z))


# ---------------------------- VTK mesh helpers ----------------------------

def cyl(pv, p0, p1, radius, resolution=48, capping=True):
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    delta = p1 - p0
    height = float(np.linalg.norm(delta))
    if height < 1e-9:
        delta = np.array([0.0, 0.0, 1.0])
        height = 1e-9
    return pv.Cylinder(
        center=tuple((p0 + p1) / 2.0),
        direction=tuple(delta / np.linalg.norm(delta)),
        radius=float(radius),
        height=height,
        resolution=resolution,
        capping=capping,
    )


def box(pv, x0, x1, y0, y1, z0, z1):
    return pv.Box(bounds=(float(x0), float(x1), float(y0), float(y1), float(z0), float(z1)))


def perp_basis(axis):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    ref = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(axis, ref)
    u = u / np.linalg.norm(u)
    v = np.cross(axis, u)
    return u, v


def add_bolt_ring(pv, parts, key, center, axis, ring_radius, count, bolt_radius, length, material):
    center = np.asarray(center, dtype=float)
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    u, v = perp_basis(axis)
    for k in range(count):
        angle = 2.0 * np.pi * k / count
        pos = center + ring_radius * (np.cos(angle) * u + np.sin(angle) * v)
        parts.setdefault(key, []).append(
            (cyl(pv, pos - axis * length / 2.0, pos + axis * length / 2.0, bolt_radius, 16), material, True)
        )


def build_industrial_robot_parts(pv):
    """Return {link_key: [(mesh, material, smooth), ...]} in local link frames."""
    orange = dict(color="#f08a12", metallic=0.55, roughness=0.34)
    orange_dark = dict(color="#c26a07", metallic=0.55, roughness=0.40)
    steel = dict(color="#c8d0d8", metallic=0.90, roughness=0.24)
    steel_dark = dict(color="#8b959f", metallic=0.90, roughness=0.32)
    graphite = dict(color="#23282f", metallic=0.75, roughness=0.36)
    black = dict(color="#0e1013", metallic=0.10, roughness=0.62)
    zinc = dict(color="#a8b2bd", metallic=0.95, roughness=0.18)
    rubber = dict(color="#141619", metallic=0.00, roughness=0.90)

    parts = {}

    def add(key, mesh, material, smooth=False):
        parts.setdefault(key, []).append((mesh, material, smooth))

    # -------------------- fixed base --------------------
    add("static", box(pv, -0.66, 0.66, -0.66, 0.66, 0.00, 0.06), black)
    add("static", cyl(pv, (0, 0, 0.05), (0, 0, 0.10), 0.58), graphite)
    add("static", cyl(pv, (0, 0, 0.10), (0, 0, 0.30), 0.52), orange, True)
    add("static", cyl(pv, (0, 0, 0.30), (0, 0, 0.34), 0.46), graphite, True)
    add("static", cyl(pv, (0, 0, 0.34), (0, 0, 0.42), 0.42), steel, True)
    add("static", box(pv, 0.50, 0.68, -0.13, 0.13, 0.10, 0.27), graphite)
    add("static", box(pv, 0.67, 0.70, -0.09, 0.09, 0.14, 0.23), black)
    add_bolt_ring(pv, parts, "static", (0, 0, 0.085), (0, 0, 1), 0.545, 12, 0.026, 0.08, zinc)

    # -------------------- link 0 / column (static) --------------------
    add("static", cyl(pv, (0, 0, 0.42), (0, 0, 0.98), 0.205), graphite, True)
    add("static", cyl(pv, (0, 0, 0.50), (0, 0, 0.94), 0.245), orange, True)
    for k in range(4):
        angle = 2.0 * np.pi * k / 4.0 + np.pi / 4.0
        x, y = 0.235 * np.cos(angle), 0.235 * np.sin(angle)
        add("static", cyl(pv, (x, y, 0.52), (x, y, 0.92), 0.030), orange_dark, True)
    add("static", cyl(pv, (0, 0, 0.96), (0, 0, 1.10), 0.275), steel, True)
    add("static", cyl(pv, (0, 0, 1.10), (0, 0, 1.15), 0.300), graphite, True)
    add_bolt_ring(pv, parts, "static", (0, 0, 1.10), (0, 0, 1), 0.255, 10, 0.020, 0.08, zinc)

    # -------------------- shoulder housing (yaw) --------------------
    add("shoulder", cyl(pv, (0, -0.345, 0), (0, 0.345, 0), 0.305), graphite, True)
    add("shoulder", cyl(pv, (0, -0.385, 0), (0, -0.335, 0), 0.205), steel, True)
    add("shoulder", cyl(pv, (0, 0.335, 0), (0, 0.385, 0), 0.205), steel, True)
    add_bolt_ring(pv, parts, "shoulder", (0, -0.387, 0), (0, 1, 0), 0.155, 8, 0.016, 0.06, zinc)
    add_bolt_ring(pv, parts, "shoulder", (0, 0.387, 0), (0, 1, 0), 0.155, 8, 0.016, 0.06, zinc)

    # -------------------- link 1 / upper arm --------------------
    add("link1", cyl(pv, (0, -0.300, 0), (0, 0.300, 0), 0.262), orange, True)
    add("link1", cyl(pv, (0, -0.245, 0), (0, 0.245, 0), 0.180), steel, True)
    add("link1", box(pv, 0.02, 0.27, -0.235, -0.155, -0.205, 0.205), orange)
    add("link1", box(pv, 0.02, 0.27, 0.155, 0.235, -0.205, 0.205), orange)
    x0, x1 = 0.22, L2 - 0.22
    add("link1", box(pv, x0, x1, -0.160, 0.160, -0.140, 0.140), orange)
    for sy in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            add("link1", cyl(pv, (x0, sy * 0.160, sz * 0.140), (x1, sy * 0.160, sz * 0.140), 0.046), orange, True)
    for sy in (-1.0, 1.0):
        y0, y1 = sorted((sy * 0.158, sy * 0.174))
        add("link1", box(pv, 0.38, x1 - 0.12, y0, y1, -0.095, 0.095), graphite)
    add("link1", cyl(pv, (0.30, 0.205, -0.035), (L2 - 0.30, 0.205, -0.035), 0.033), black, True)
    for t in np.linspace(0.34, L2 - 0.34, 5):
        add("link1", cyl(pv, (t - 0.018, 0.205, -0.035), (t + 0.018, 0.205, -0.035), 0.044, 20), graphite, True)
    add("link1", box(pv, 0.55, 0.85, 0.176, 0.180, -0.055, 0.055), zinc)
    add("link1", cyl(pv, (L2 - 0.04, -0.255, 0), (L2 - 0.04, 0.255, 0), 0.230), orange, True)
    add("link1", cyl(pv, (L2 - 0.04, -0.300, 0), (L2 - 0.04, 0.300, 0), 0.150), steel, True)

    # -------------------- elbow housing --------------------
    add("elbow", cyl(pv, (0, -0.320, 0), (0, 0.320, 0), 0.242), graphite, True)
    add("elbow", cyl(pv, (0, -0.360, 0), (0, -0.312, 0), 0.160), steel, True)
    add("elbow", cyl(pv, (0, 0.312, 0), (0, 0.360, 0), 0.160), steel, True)
    add_bolt_ring(pv, parts, "elbow", (0, -0.362, 0), (0, 1, 0), 0.120, 6, 0.014, 0.06, zinc)
    add_bolt_ring(pv, parts, "elbow", (0, 0.362, 0), (0, 1, 0), 0.120, 6, 0.014, 0.06, zinc)

    # -------------------- link 2 / forearm --------------------
    add("link2", cyl(pv, (0, -0.220, 0), (0, 0.220, 0), 0.190), steel, True)
    add("link2", box(pv, 0.10, L3 - 0.14, -0.120, 0.120, -0.100, 0.100), steel)
    for sy in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            add("link2", cyl(pv, (0.10, sy * 0.120, sz * 0.100), (L3 - 0.14, sy * 0.120, sz * 0.100), 0.034), steel, True)
    for sy in (-1.0, 1.0):
        y0, y1 = sorted((sy * 0.118, sy * 0.130))
        add("link2", box(pv, 0.26, L3 - 0.24, y0, y1, -0.062, 0.062), orange)
    add("link2", cyl(pv, (0.22, 0.155, 0.055), (L3 - 0.22, 0.155, 0.055), 0.027), black, True)
    add("link2", cyl(pv, (L3 - 0.03, -0.200, 0), (L3 - 0.03, 0.200, 0), 0.185), orange, True)

    # -------------------- wrist housing --------------------
    add("wrist", cyl(pv, (0, -0.180, 0), (0, 0.180, 0), 0.160), graphite, True)
    add("wrist", cyl(pv, (0, -0.210, 0), (0, -0.175, 0), 0.118), steel, True)
    add("wrist", cyl(pv, (0, 0.175, 0), (0, 0.210, 0), 0.118), steel, True)
    add_bolt_ring(pv, parts, "wrist", (0, 0.212, 0), (0, 1, 0), 0.085, 6, 0.012, 0.05, zinc)

    # -------------------- link 3 / wrist + tool flange --------------------
    add("link3", cyl(pv, (0.02, 0, 0), (0.20, 0, 0), 0.112), graphite, True)
    add("link3", cyl(pv, (0.18, 0, 0), (0.34, 0, 0), 0.086), steel, True)
    add("link3", cyl(pv, (0.33, 0, 0), (0.385, 0, 0), 0.128), zinc, True)
    add_bolt_ring(pv, parts, "link3", (0.36, 0, 0), (1, 0, 0), 0.092, 6, 0.014, 0.055, zinc)
    add("link3", cyl(pv, (0.385, 0, 0), (L4, 0, 0), 0.070), steel, True)

    # -------------------- gripper body (tool frame) --------------------
    add("tool", box(pv, -0.045, 0.125, -0.205, 0.205, -0.078, 0.078), graphite)
    add("tool", cyl(pv, (0.115, 0, 0), (0.165, 0, 0), 0.115), steel, True)
    add("tool", box(pv, 0.145, 0.190, -0.155, 0.155, -0.052, 0.052), steel_dark)
    add("tool", box(pv, 0.165, 0.205, -0.120, 0.120, -0.040, 0.040), black)

    # One generic finger (local y = 0). Its actor is offset by +/- grip gap.
    add("finger", box(pv, 0.185, FINGER_LEN - 0.020, -0.036, 0.036, -0.052, 0.052), steel)
    add("finger", box(pv, FINGER_LEN - 0.060, FINGER_LEN, -0.042, 0.042, -0.058, 0.058), rubber)
    add("finger", cyl(pv, (0.195, 0, 0.058), (FINGER_LEN - 0.075, 0, 0.058), 0.012, 16), black, True)

    # -------------------- TCP triad (tool frame) --------------------
    add("tcp", cyl(pv, (TCP_OFFSET, 0, 0), (TCP_OFFSET + 0.30, 0, 0), 0.013, 20), dict(color="#ff3b30", metallic=0.2, roughness=0.5), True)
    add("tcp", cyl(pv, (TCP_OFFSET, 0, 0), (TCP_OFFSET, 0.30, 0), 0.013, 20), dict(color="#34c759", metallic=0.2, roughness=0.5), True)
    add("tcp", cyl(pv, (TCP_OFFSET, 0, 0), (TCP_OFFSET, 0, 0.30), 0.013, 20), dict(color="#3b82f6", metallic=0.2, roughness=0.5), True)
    add("tcp", pv.Sphere(radius=0.030, center=(TCP_OFFSET, 0, 0), theta_resolution=20, phi_resolution=20), dict(color="#54e6ff", metallic=0.1, roughness=0.3), True)

    return parts


def merge_robot_parts(pv, parts):
    """Merge parts that share a material to reduce VTK draw calls."""
    merged = {}
    for key, items in parts.items():
        groups = {}
        for mesh, material, _smooth in items:
            signature = (
                material.get("color", ""),
                float(material.get("metallic", 0.5)),
                float(material.get("roughness", 0.5)),
            )
            group = groups.get(signature)
            if group is None:
                group = {"material": material, "meshes": []}
                groups[signature] = group
            group["meshes"].append(mesh)
        actors = []
        for group in groups.values():
            meshes = group["meshes"]
            combined = meshes[0] if len(meshes) == 1 else pv.merge(meshes, merge_points=False)
            actors.append((combined, group["material"], True))
        merged[key] = actors
    return merged


def make_grid_lines(pv, extent=6.0, step=0.5, z=0.003):
    points = []
    lines = []
    index = 0
    for value in np.arange(-extent, extent + step * 0.5, step):
        points.append([value, -extent, z])
        points.append([value, extent, z])
        lines.extend([2, index, index + 1])
        index += 2
        points.append([-extent, value, z])
        points.append([extent, value, z])
        lines.extend([2, index, index + 1])
        index += 2
    return pv.PolyData(np.asarray(points, dtype=float), lines=np.asarray(lines, dtype=np.int64))


def make_environment_texture(pv):
    """Small procedural equirectangular sky used for PBR image based lighting."""
    height, width = 256, 512
    v = np.linspace(0.0, 1.0, height)[:, None, None]
    u = np.linspace(0.0, 1.0, width)[None, :, None]
    zenith = np.array([0.18, 0.34, 0.58])
    horizon = np.array([0.86, 0.82, 0.74])
    ground = np.array([0.045, 0.055, 0.070])
    upper = zenith + (horizon - zenith) * np.clip(v / 0.55, 0.0, 1.0)
    lower = horizon + (ground - horizon) * np.clip((v - 0.55) / 0.45, 0.0, 1.0)
    image = np.where(v < 0.55, upper, lower)
    image = np.broadcast_to(image, (height, width, 3)).copy()
    sun_u, sun_v = 0.72, 0.24
    du = np.minimum(np.abs(u - sun_u), 1.0 - np.abs(u - sun_u))
    dv = np.abs(v - sun_v)
    glow = np.exp(-((du / 0.045) ** 2 + (dv / 0.055) ** 2) * 2.0)
    image += glow * np.array([1.0, 0.92, 0.72]) * 0.85
    texture = pv.Texture(np.clip(image * 255.0, 0.0, 255.0).astype(np.uint8))
    texture.mipmap = True
    texture.interpolate = True
    return texture


# ---------------------------- launcher helpers ----------------------------

def show_native_message(title, text):
    try:
        ctypes.windll.user32.MessageBoxW(0, text, title, 0x00000030)
    except Exception:
        print(f"{title}\n{text}", file=sys.stderr)


def find_qt_binding():
    for name in ("PyQt6", "PySide6"):
        try:
            qtcore = __import__(f"{name}.QtCore", fromlist=["QtCore"])
            __import__(f"{name}.QtWidgets")
        except Exception:
            continue
        qobject_module = getattr(getattr(qtcore, "QObject", None), "__module__", "") or ""
        if name == "PyQt6" and qobject_module.startswith("PySide6"):
            # This repository ships a PyQt6 -> PySide6 compatibility shim, so
            # PyVista must be pointed at PySide6 to share one Qt binding.
            try:
                __import__("PySide6.QtCore")
                __import__("PySide6.QtWidgets")
                return "PySide6"
            except Exception:
                continue
        return name
    return None


# ---------------------------- PyVista application ----------------------------

def run_pyvista(binding="PyQt6"):
    import pyvista as pv
    from pyvistaqt import QtInteractor

    if binding == "PyQt6":
        from PyQt6.QtCore import Qt, QTimer
        from PyQt6.QtWidgets import (
            QApplication,
            QCheckBox,
            QComboBox,
            QDoubleSpinBox,
            QFileDialog,
            QFormLayout,
            QGridLayout,
            QGroupBox,
            QHBoxLayout,
            QLabel,
            QMainWindow,
            QMessageBox,
            QPushButton,
            QScrollArea,
            QSlider,
            QVBoxLayout,
            QWidget,
        )
        ORIENT_H = Qt.Orientation.Horizontal
    else:
        from PySide6.QtCore import Qt, QTimer
        from PySide6.QtWidgets import (
            QApplication,
            QCheckBox,
            QComboBox,
            QDoubleSpinBox,
            QFileDialog,
            QFormLayout,
            QGridLayout,
            QGroupBox,
            QHBoxLayout,
            QLabel,
            QMainWindow,
            QMessageBox,
            QPushButton,
            QScrollArea,
            QSlider,
            QVBoxLayout,
            QWidget,
        )
        ORIENT_H = Qt.Horizontal

    pv.global_theme.anti_aliasing = "fxaa"
    pv.global_theme.multi_samples = 4
    pv.global_theme.smooth_shading = False

    class RobotWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("6-Axis Robotic Arm v4 - PyVista / VTK / PBR")
            self.resize(1680, 980)

            self.q = np.radians(HOME_DEG)
            self.gripper_open = True
            self.holding = False
            self.object_pos = PICK_POS.copy()
            self.target_pos = tcp_of(*fk(self.q))
            self.path = []
            self.path_tcp = []
            self.step = 0
            self.running = False
            self.paused = False
            self.pick_events = {}
            self.level_target = True
            self.show_path = True
            self.collision_enabled = True
            self.collision_pairs = []
            self.shadows_enabled = False
            self.follow_tcp = False
            self.imported_model = None
            self._imported_actor = None
            self.collision_manager = None
            self.model_scale = 1.0
            self.model_mount = 4
            self.builtin_visible = True
            self._parts = {}
            self._builtin_actors = []

            self._cam_center = np.array([0.0, 0.0, 1.3], dtype=float)
            self._cam_distance = 10.0
            self._cam_elevation = 24.0
            self._cam_azimuth = 42.0

            self.timer = QTimer(self)
            self.timer.setInterval(FRAME_MS)
            self.timer.timeout.connect(self.tick)
            self._last_tick = None
            self._step_credit = 0.0

            self._build_ui()
            self._build_scene()
            self._build_collision()
            self.refresh()

        # ------------------------------ UI ------------------------------
        def _build_ui(self):
            root = QWidget()
            self.setCentralWidget(root)
            main = QHBoxLayout(root)

            self.plotter = QtInteractor(root)
            self.plotter.setMinimumWidth(760)
            main.addWidget(self.plotter, 4)

            panel = QScrollArea()
            panel.setWidgetResizable(True)
            panel.setMinimumWidth(410)
            panel.setMaximumWidth(500)
            inner = QWidget()
            col = QVBoxLayout(inner)
            panel.setWidget(inner)
            main.addWidget(panel, 1)

            title = QLabel("6-AXIS ROBOT / VTK VIEWPORT")
            title.setStyleSheet("font-size:17px;font-weight:bold;color:#4fc3f7;padding:4px;")
            col.addWidget(title)
            self.mode = QLabel("Mode: Manual")
            self.mode.setStyleSheet("font-weight:bold;padding:7px;background:#243447;color:#e3f2fd;border-radius:4px;")
            col.addWidget(self.mode)
            self.tcp_label = QLabel()
            self.err_label = QLabel("IK: ready")
            self.err_label.setWordWrap(True)
            self.collision_label = QLabel("Collision: clear")
            self.collision_label.setWordWrap(True)
            col.addWidget(self.tcp_label)
            col.addWidget(self.err_label)
            col.addWidget(self.collision_label)

            joints = QGroupBox("Manual joint control")
            jg = QGridLayout(joints)
            self.sliders = []
            self.joint_labels = []
            names = ["J1 Base", "J2 Shoulder", "J3 Elbow", "J4 Wrist roll", "J5 Wrist pitch", "J6 Wrist yaw"]
            for i, (name, (lo, hi)) in enumerate(zip(names, LIMITS_DEG)):
                s = QSlider(ORIENT_H)
                s.setRange(int(lo), int(hi))
                s.setValue(int(round(np.degrees(self.q[i]))))
                lab = QLabel(f"{np.degrees(self.q[i]):.0f}\u00b0")
                s.valueChanged.connect(lambda val, j=i: self._slider_changed(j, val))
                jg.addWidget(QLabel(name), i, 0)
                jg.addWidget(s, i, 1)
                jg.addWidget(lab, i, 2)
                self.sliders.append(s)
                self.joint_labels.append(lab)
            col.addWidget(joints)

            target = QGroupBox("Cartesian target (meters / degrees)")
            form = QFormLayout(target)
            self.xyz = []
            self.rpy = []
            for axis, val in zip("XYZ", self.target_pos):
                sp = QDoubleSpinBox()
                sp.setRange(-4.0, 4.0)
                sp.setDecimals(3)
                sp.setSingleStep(0.05)
                sp.setValue(float(val))
                form.addRow(axis + ":", sp)
                self.xyz.append(sp)
            for axis in ["Roll", "Pitch", "Yaw"]:
                sp = QDoubleSpinBox()
                sp.setRange(-180.0, 180.0)
                sp.setDecimals(1)
                sp.setSingleStep(5.0)
                sp.setValue(0.0)
                form.addRow(axis + ":", sp)
                self.rpy.append(sp)
            self.level_box = QCheckBox("Lock level tool (ignore RPY)")
            self.level_box.setChecked(True)
            self.level_box.stateChanged.connect(self._level_changed)
            form.addRow(self.level_box)
            self.collision_box = QCheckBox("Collision guard / collision-aware IK")
            self.collision_box.setChecked(True)
            self.collision_box.stateChanged.connect(self._collision_toggle)
            form.addRow(self.collision_box)
            move = QPushButton("Move to target (IK)")
            move.clicked.connect(self.move_ik)
            form.addRow(move)
            from_tcp = QPushButton("Target from current TCP")
            from_tcp.clicked.connect(self.set_target_from_tcp)
            form.addRow(from_tcp)
            col.addWidget(target)

            acts = QGroupBox("Gripper and automation")
            ag = QGridLayout(acts)
            specs = [
                ("Open", self.open_grip, 0, 0, 1, 1),
                ("Close", self.close_grip, 0, 1, 1, 1),
                ("Pick & Place", self.pick_place, 1, 0, 1, 2),
                ("Pause", self.toggle_pause, 2, 0, 1, 1),
                ("Stop", self.stop_motion, 2, 1, 1, 1),
                ("Reset", self.reset, 3, 0, 1, 2),
            ]
            for text, fn, r, c, rs, cs in specs:
                b = QPushButton(text)
                b.clicked.connect(fn)
                ag.addWidget(b, r, c, rs, cs)
            self.pause_btn = ag.itemAtPosition(2, 0).widget()
            col.addWidget(acts)

            camera = QGroupBox("Camera")
            cg = QGridLayout(camera)
            presets = [
                ("Isometric", 42.0, 24.0, 10.0, 0, 0),
                ("Front", 0.0, 8.0, 9.0, 0, 1),
                ("Side", 90.0, 8.0, 9.0, 0, 1),
                ("Top", 42.0, 85.0, 11.0, 0, 1),
            ]
            for text, az, el, dist, row, column in presets:
                b = QPushButton(text)
                b.clicked.connect(lambda checked=False, a=az, e=el, d=dist: self.set_view(a, e, d))
                cg.addWidget(b, row, column)
            self.follow_box = QCheckBox("Follow TCP (pan camera focus)")
            self.follow_box.stateChanged.connect(self._follow_toggle)
            cg.addWidget(self.follow_box, 1, 0, 1, 2)
            reset_cam = QPushButton("Reset camera")
            reset_cam.clicked.connect(self.reset_camera)
            cg.addWidget(reset_cam, 2, 0, 1, 2)
            col.addWidget(camera)

            model = QGroupBox("Imported 3D model")
            mg = QFormLayout(model)
            self.model_mount_box = QComboBox()
            self.model_mount_box.addItems(["Base", "Shoulder", "Elbow", "Wrist", "Tool"])
            self.model_mount_box.setCurrentIndex(self.model_mount)
            self.model_mount_box.currentIndexChanged.connect(self._model_mount_changed)
            mg.addRow("Mount:", self.model_mount_box)
            self.model_scale_box = QDoubleSpinBox()
            self.model_scale_box.setRange(0.05, 5.0)
            self.model_scale_box.setSingleStep(0.1)
            self.model_scale_box.setDecimals(2)
            self.model_scale_box.setValue(self.model_scale)
            self.model_scale_box.valueChanged.connect(self._model_scale_changed)
            mg.addRow("Scale:", self.model_scale_box)
            import_btn = QPushButton("Import STL / OBJ / GLB / PLY / VTP...")
            import_btn.clicked.connect(self.import_model)
            mg.addRow(import_btn)
            clear_btn = QPushButton("Clear imported model")
            clear_btn.clicked.connect(self.clear_model)
            mg.addRow(clear_btn)
            self.builtin_box = QCheckBox("Show built-in detailed arm")
            self.builtin_box.setChecked(True)
            self.builtin_box.stateChanged.connect(self._builtin_toggle)
            mg.addRow(self.builtin_box)
            self.model_label = QLabel("No model loaded")
            self.model_label.setWordWrap(True)
            mg.addRow(self.model_label)
            col.addWidget(model)

            opts = QGroupBox("Options")
            og = QFormLayout(opts)
            self.speed = QSlider(ORIENT_H)
            self.speed.setRange(1, 10)
            self.speed.setValue(4)
            self.speed.valueChanged.connect(self._speed_changed)
            og.addRow("Playback speed", self.speed)
            self.show_path_box = QCheckBox("Show planned trajectory")
            self.show_path_box.setChecked(True)
            self.show_path_box.stateChanged.connect(self._path_visibility)
            og.addRow(self.show_path_box)
            self.shadow_box = QCheckBox("Shadows (slower)")
            self.shadow_box.setChecked(False)
            self.shadow_box.setToolTip(
                "Adds a shadow render pass. It looks better but can be much slower on integrated GPUs."
            )
            self.shadow_box.stateChanged.connect(self._shadows_toggle)
            og.addRow(self.shadow_box)
            col.addWidget(opts)

            note = QLabel(
                "Left-drag: orbit | right/middle/Shift-drag: pan | wheel: zoom | double-click: reset\n"
                "Keys: Q/A J1, W/S J2, E/D J3, R/F J4, T/G J5, Y/H J6\n"
                "O/C gripper | P pick-place | Space pause | Z reset\n"
                "PBR materials, IBL, SSAO | optional shadows | collision guard\n"
                "Rigid-body physics / contact simulation: planned for a later pass."
            )
            note.setWordWrap(True)
            note.setStyleSheet("color:#9aa7b5;font-size:10px;")
            col.addWidget(note)
            col.addStretch()

            self.setStyleSheet(
                "QGroupBox { border:1px solid #35506b; border-radius:5px; margin-top:8px; font-weight:bold; }"
                "QGroupBox::title { color:#4fc3f7; }"
                "QPushButton { background:#2c3e50; color:#e8f1fb; border:1px solid #4a6b8a; border-radius:4px; padding:6px; }"
                "QPushButton:hover { background:#36516c; }"
                "QLabel { color:#d7e3ef; }"
                "QCheckBox { color:#d7e3ef; }"
                "QComboBox, QDoubleSpinBox { background:#243447; color:#e8f1fb; border:1px solid #4a6b8a; border-radius:3px; padding:3px; }"
            )

        # ------------------------------ scene ------------------------------
        def _build_scene(self):
            self.plotter.set_background("#070b12", top="#182433")
            self.plotter.add_axes(interactive=True, line_width=2)
            self._setup_lighting()
            self._setup_environment()

            ground = pv.Plane(center=(0.0, 0.0, -0.002), direction=(0.0, 0.0, 1.0), i_size=16.0, j_size=16.0)
            self.plotter.add_mesh(
                ground,
                color="#11161d",
                pbr=True,
                metallic=0.0,
                roughness=0.95,
                name="ground",
                reset_camera=False,
            )
            grid = make_grid_lines(pv)
            self.plotter.add_mesh(grid, color="#2d3a4b", line_width=1, opacity=0.55, name="grid", reset_camera=False)

            builtin = merge_robot_parts(pv, build_industrial_robot_parts(pv))
            for key, items in builtin.items():
                actor_keys = ["finger0", "finger1"] if key == "finger" else [key]
                for actor_key in actor_keys:
                    for index, (mesh, material, smooth) in enumerate(items):
                        actor = self.plotter.add_mesh(
                            mesh,
                            name=f"arm_{actor_key}_{index}",
                            color=material.get("color", "#cccccc"),
                            metallic=material.get("metallic", 0.5),
                            roughness=material.get("roughness", 0.4),
                            pbr=True,
                            smooth_shading=smooth,
                            reset_camera=False,
                        )
                        self._parts.setdefault(actor_key, []).append(actor)
                        self._builtin_actors.append(actor)

            half = CUBE_SIZE / 2.0
            cube = pv.Box(bounds=(-half, half, -half, half, -half, half))
            self._object_actor = self.plotter.add_mesh(
                cube,
                name="object_cube",
                color="#ff8c1a",
                metallic=0.35,
                roughness=0.38,
                pbr=True,
                reset_camera=False,
            )
            self._object_actor.user_matrix = translation(x=self.object_pos[0], y=self.object_pos[1], z=self.object_pos[2])

            target_cube = pv.Box(
                bounds=(
                    PLACE_POS[0] - half,
                    PLACE_POS[0] + half,
                    PLACE_POS[1] - half,
                    PLACE_POS[1] + half,
                    PLACE_POS[2] - half,
                    PLACE_POS[2] + half,
                )
            )
            self.plotter.add_mesh(
                target_cube,
                color="#38d15c",
                opacity=0.22,
                pbr=False,
                name="place_ghost",
                reset_camera=False,
            )
            self.plotter.add_mesh(
                target_cube.extract_all_edges(),
                color="#2fbf4f",
                line_width=2,
                opacity=0.85,
                name="place_edges",
                reset_camera=False,
            )

            marker = pv.Sphere(radius=0.09, center=(0.0, 0.0, 0.0))
            self._target_actor = self.plotter.add_mesh(
                marker,
                name="target_marker",
                color="#54e6ff",
                opacity=0.72,
                pbr=False,
                reset_camera=False,
            )
            self._target_actor.user_matrix = translation(
                x=self.target_pos[0], y=self.target_pos[1], z=self.target_pos[2]
            )

            try:
                self.plotter.enable_ssao()
            except Exception:
                pass
            try:
                self.plotter.enable_anti_aliasing("fxaa")
            except Exception:
                pass

            self.set_view(42.0, 24.0, 10.0, [0.0, 0.0, 1.3])

        def _setup_lighting(self):
            key = pv.Light(
                position=(6.0, 8.0, 12.0),
                focal_point=(0.0, 0.0, 1.1),
                color=(1.0, 0.95, 0.86),
                light_type="scene light",
                intensity=1.35,
                shadow_attenuation=0.85,
            )
            try:
                key.set_direction_angle(38.0, -42.0)
            except Exception:
                pass
            self.plotter.add_light(key)

            fill = pv.Light(
                position=(-9.0, 3.0, 7.0),
                focal_point=(0.0, 0.0, 1.0),
                color=(0.45, 0.62, 1.0),
                light_type="scene light",
                intensity=0.55,
            )
            self.plotter.add_light(fill)

            rim = pv.Light(
                position=(2.0, -9.0, 8.0),
                focal_point=(0.0, 0.0, 1.2),
                color=(1.0, 0.62, 0.32),
                light_type="scene light",
                intensity=0.70,
            )
            self.plotter.add_light(rim)

            head = pv.Light(light_type="headlight", intensity=0.22)
            self.plotter.add_light(head)

        def _setup_environment(self):
            try:
                texture = make_environment_texture(pv)
                self.plotter.set_environment_texture(texture, is_srgb=True, resample=True)
            except Exception:
                pass

        # ------------------------------ camera ------------------------------
        def set_view(self, azimuth, elevation, distance, center=None):
            self._cam_azimuth = float(azimuth)
            self._cam_elevation = float(np.clip(elevation, -89.0, 89.0))
            self._cam_distance = float(np.clip(distance, 2.0, 40.0))
            if center is not None:
                self._cam_center = np.asarray(center, dtype=float).copy()
            el = np.radians(self._cam_elevation)
            az = np.radians(self._cam_azimuth)
            eye = self._cam_center + self._cam_distance * np.array(
                [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
            )
            up = (0.0, 0.0, 1.0)
            if abs(self._cam_elevation) > 80.0:
                up = (0.0, 1.0, 0.0)
            self.plotter.camera_position = [tuple(eye), tuple(self._cam_center), up]
            self.plotter.render()

        def reset_camera(self):
            self.set_view(42.0, 24.0, 10.0, [0.0, 0.0, 1.3])

        # ------------------------------ collision ------------------------------
        def _build_collision(self):
            try:
                manager = trimesh.collision.CollisionManager()
            except Exception as exc:
                self.collision_manager = None
                self.collision_enabled = False
                self.collision_pairs = []
                try:
                    self.collision_box.blockSignals(True)
                    self.collision_box.setChecked(False)
                    self.collision_box.setEnabled(False)
                    self.collision_box.blockSignals(False)
                    self.collision_label.setText("Collision: unavailable (FCL not loadable)")
                    self.collision_label.setStyleSheet(
                        "color:#ffd24a;padding:5px;background:#3a3320;border-radius:4px;"
                    )
                except Exception:
                    pass
                print(f"Collision guard disabled: {exc}", file=sys.stderr)
                return

            prototypes = {
                "ground": trimesh.creation.box(extents=(8.0, 8.0, 0.1)),
                "table": trimesh.creation.box(extents=(2.4, 2.0, 0.16)),
                "cube": trimesh.creation.box(extents=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE)),
                "pedestal": trimesh.creation.cylinder(radius=0.38, height=0.35, sections=12),
                "link0": trimesh.creation.cylinder(radius=0.17, height=L1, sections=12),
                "link1": trimesh.creation.cylinder(radius=0.14, height=L2, sections=12),
                "link2": trimesh.creation.cylinder(radius=0.12, height=L3, sections=12),
                "link3": trimesh.creation.cylinder(radius=0.075, height=L4, sections=12),
                "finger0": trimesh.creation.cylinder(radius=0.045, height=FINGER_LEN, sections=12),
                "finger1": trimesh.creation.cylinder(radius=0.045, height=FINGER_LEN, sections=12),
            }
            self.collision_manager = manager
            for name, mesh in prototypes.items():
                self.collision_manager.add_object(name, mesh.copy())
            self._evaluate_collision(self.q, self.gripper_open, self.object_pos, self.holding)

        def _evaluate_collision(self, q, gripper_open=None, object_pos=None, holding=None):
            if self.collision_manager is None:
                self.collision_pairs = []
                return []
            gripper_open = self.gripper_open if gripper_open is None else gripper_open
            object_pos = self.object_pos if object_pos is None else object_pos
            holding = self.holding if holding is None else holding
            transforms = collision_transforms(q, gripper_open, object_pos, holding)
            for name, matrix in transforms.items():
                self.collision_manager.set_transform(name, matrix)
            _, names = self.collision_manager.in_collision_internal(return_names=True)
            skip = set(COLLISION_SKIP)
            if holding:
                skip.add(_pair("cube", "finger0"))
                skip.add(_pair("cube", "finger1"))
            pairs = set()
            for first, second in names:
                if _pair(first, second) in skip:
                    continue
                pairs.add(tuple(sorted((first, second))))
            self.collision_pairs = sorted(pairs)
            return self.collision_pairs

        def _ik_collision_fn(self, q):
            return bool(self._evaluate_collision(q, self.gripper_open, self.object_pos, self.holding))

        # ------------------------------ UI callbacks ------------------------------
        def _level_changed(self, state):
            self.level_target = bool(state)
            if self.level_target:
                self.target_pos = tcp_of(*fk(self.q))
                for sp, val in zip(self.xyz, self.target_pos):
                    sp.setValue(float(val))
                for sp in self.rpy:
                    sp.setValue(0.0)

        def _collision_toggle(self, state):
            if state and self.collision_manager is None:
                self.collision_box.blockSignals(True)
                self.collision_box.setChecked(False)
                self.collision_box.blockSignals(False)
                self.collision_enabled = False
                return
            self.collision_enabled = bool(state)
            self.refresh()

        def _follow_toggle(self, state):
            self.follow_tcp = bool(state)
            if self.follow_tcp:
                self.plotter.camera.focal_point = tuple(tcp_of(*fk(self.q)))

        def _model_mount_changed(self, index):
            self.model_mount = int(index)
            self.refresh()

        def _model_scale_changed(self, value):
            self.model_scale = float(value)
            self.refresh()

        def _builtin_toggle(self, state):
            self.builtin_visible = bool(state)
            for actor in self._builtin_actors:
                actor.visibility = self.builtin_visible
            self.plotter.render()

        def _speed_changed(self, val):
            self.timer.setInterval(max(6, 60 - int(val) * 5))

        def _path_visibility(self, state):
            self.show_path = bool(state)
            self._update_path_actor()
            self.plotter.render()

        def _shadows_toggle(self, state):
            self.shadows_enabled = bool(state)
            try:
                if self.shadows_enabled:
                    self.plotter.enable_shadows()
                else:
                    self.plotter.disable_shadows()
                self.plotter.render()
            except Exception as exc:
                self.shadows_enabled = False
                self.shadow_box.blockSignals(True)
                self.shadow_box.setChecked(False)
                self.shadow_box.blockSignals(False)
                print(f"Shadows unavailable: {exc}", file=sys.stderr)

        def _slider_changed(self, idx, value_deg):
            if self.running:
                return
            self.q[idx] = np.radians(float(value_deg))
            self.mode.setText("Mode: Manual")
            self.refresh()

        # ------------------------------ model import ------------------------------
        def import_model(self):
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Import 3D robot / part model",
                "",
                "3D models (*.stl *.obj *.ply *.glb *.gltf *.vtp *.vtk *.vtm *.3mf *.off);;All files (*)",
            )
            if not path:
                return
            try:
                loaded = pv.read(path)
                if isinstance(loaded, pv.MultiBlock):
                    try:
                        loaded = loaded.combine()
                    except Exception:
                        pass
                if not isinstance(loaded, pv.PolyData):
                    try:
                        loaded = loaded.extract_surface()
                    except Exception:
                        pass
                if loaded.n_points == 0:
                    raise ValueError("File does not contain renderable geometry")
                mesh = loaded.copy(deep=True)
                center = np.asarray(mesh.center, dtype=float)
                mesh.translate(-center, inplace=True)
                bounds = mesh.bounds
                extent = max(bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4])
                if extent > 1e-9:
                    mesh.scale(1.0 / extent, inplace=True)
                if self._imported_actor is not None:
                    try:
                        self.plotter.remove_actor(self._imported_actor)
                    except Exception:
                        pass
                self._imported_actor = self.plotter.add_mesh(
                    mesh,
                    name="imported_model",
                    color="#b8c3d1",
                    metallic=0.72,
                    roughness=0.30,
                    pbr=True,
                    smooth_shading=True,
                    reset_camera=False,
                )
                self.imported_model = mesh
                name = path.replace("\\", "/").split("/")[-1]
                self.model_label.setText(f"Loaded: {name} ({mesh.n_points} vertices)")
                self.refresh()
            except Exception as exc:
                QMessageBox.warning(self, "Import failed", str(exc))
                self.plotter.render()

        def clear_model(self):
            if self._imported_actor is not None:
                try:
                    self.plotter.remove_actor(self._imported_actor)
                except Exception:
                    pass
            self._imported_actor = None
            self.imported_model = None
            self.model_label.setText("No model loaded")
            self.plotter.render()

        def set_target_from_tcp(self):
            tcp = tcp_of(*fk(self.q))
            self.target_pos = tcp
            for sp, val in zip(self.xyz, tcp):
                sp.setValue(float(val))
            for sp in self.rpy:
                sp.setValue(0.0)
            self.refresh()

        # ------------------------------ pose / rendering ------------------------------
        def _apply_pose(self, pts, frames):
            gap = GRIP_OPEN_GAP if self.gripper_open else GRIP_CLOSED_GAP
            tool_matrix = transform(frames[4], pts[4])
            matrices = {
                "static": np.eye(4),
                "shoulder": transform(frames[1], pts[1]),
                "link1": transform(frames[2], pts[1]),
                "elbow": transform(frames[2], pts[2]),
                "link2": transform(frames[3], pts[2]),
                "wrist": transform(frames[3], pts[3]),
                "link3": transform(frames[4], pts[3]),
                "tool": tool_matrix,
                "tcp": tool_matrix,
                "finger0": tool_matrix @ translation(y=gap),
                "finger1": tool_matrix @ translation(y=-gap),
            }
            for key, actors in self._parts.items():
                matrix = matrices.get(key)
                if matrix is None:
                    continue
                for actor in actors:
                    actor.user_matrix = matrix

            self._object_actor.user_matrix = translation(
                x=self.object_pos[0], y=self.object_pos[1], z=self.object_pos[2]
            )
            self._target_actor.user_matrix = translation(
                x=self.target_pos[0], y=self.target_pos[1], z=self.target_pos[2]
            )

            if self._imported_actor is not None:
                mount = int(np.clip(self.model_mount, 0, 4))
                self._imported_actor.user_matrix = transform(frames[mount], pts[mount], self.model_scale)

        def _update_path_actor(self):
            if self.show_path and self.path:
                if self.path_tcp:
                    points = np.asarray(self.path_tcp, dtype=float)
                else:
                    points = np.array([tcp_of(*fk(p)) for p in self.path], dtype=float)
                if len(points) >= 2:
                    poly = pv.lines_from_points(points)
                    self.plotter.add_mesh(
                        poly,
                        name="path",
                        color="#ffd24a",
                        line_width=3,
                        opacity=0.95,
                        reset_camera=False,
                    )
                    return
            if "path" in self.plotter.actors:
                self.plotter.actors["path"].visibility = False

        def refresh(self):
            pts, frames = fk_frames(self.q)
            R = frames[-1]
            tcp = tcp_of(pts, R)
            if self.holding:
                self.object_pos = tcp.copy()
            if self.collision_enabled:
                self._evaluate_collision(self.q, self.gripper_open, self.object_pos, self.holding)
            else:
                self.collision_pairs = []

            if self.collision_manager is None:
                pass
            elif self.collision_pairs:
                self.collision_label.setText("Collision: " + ", ".join("/".join(p) for p in self.collision_pairs))
                self.collision_label.setStyleSheet(
                    "font-weight:bold;color:#ff8a80;padding:5px;background:#4a1f1f;border-radius:4px;"
                )
            elif self.collision_enabled:
                self.collision_label.setText("Collision: clear")
                self.collision_label.setStyleSheet(
                    "color:#a5d6a7;padding:5px;background:#1e3324;border-radius:4px;"
                )
            else:
                self.collision_label.setText("Collision: disabled")
                self.collision_label.setStyleSheet(
                    "color:#b0bec5;padding:5px;background:#263238;border-radius:4px;"
                )

            if self.follow_tcp:
                self.plotter.camera.focal_point = tuple(tcp)

            for i, (s, lab) in enumerate(zip(self.sliders, self.joint_labels)):
                deg = int(round(np.degrees(self.q[i])))
                lab.setText(f"{deg}\u00b0")
                if s.value() != deg:
                    s.blockSignals(True)
                    s.setValue(deg)
                    s.blockSignals(False)
            self.tcp_label.setText(
                f"TCP  X {tcp[0]:+.3f}  Y {tcp[1]:+.3f}  Z {tcp[2]:+.3f} m"
            )

            self._apply_pose(pts, frames)
            self.plotter.render()

        # ------------------------------ motion ------------------------------
        def open_grip(self):
            if self.running:
                return
            self.gripper_open = True
            self.mode.setText("Mode: Manual")
            self.refresh()

        def close_grip(self):
            if self.running:
                return
            self.gripper_open = False
            self.mode.setText("Mode: Manual")
            self.refresh()

        def _animate(self, target_q, label, path_tcp=None):
            start = self.q.copy()
            target_q = clamp_q(target_q)
            self.path = interpolate_q(start, target_q)
            self.path_tcp = path_tcp if path_tcp is not None else []
            self.step = 0
            self._last_tick = time.perf_counter()
            self._step_credit = 0.0
            self.running = True
            self.paused = False
            self.pick_events = {}
            self.pause_btn.setText("Pause")
            self.mode.setText(f"Mode: {label}")
            self._update_path_actor()
            self.timer.start()

        def move_ik(self):
            if self.running:
                return
            target = np.array([sp.value() for sp in self.xyz], dtype=float)
            self.target_pos = target
            collision_fn = self._ik_collision_fn if self.collision_enabled else None
            if self.level_target:
                q, ep, er = solve_ik_position(target, self.q, level=True, collision_fn=collision_fn)
            else:
                roll, pitch, yaw = [np.radians(sp.value()) for sp in self.rpy]
                Rt = core.rz(yaw) @ core.ry(pitch) @ core.rx(roll)
                q, ep, er = solve_ik_pose(target, Rt, self.q, collision_fn=collision_fn)
            suffix = ""
            if collision_fn is not None and self._ik_collision_fn(q):
                suffix = " (no collision-free IK solution found)"
            self.err_label.setText(
                f"IK position error {ep:.3f} m | orientation error {er:.3f} rad{suffix}"
            )
            if ep > 0.15 or er > 0.25:
                QMessageBox.warning(self, "IK target", "Target may be unreachable or difficult.")
            self._animate(q, "Moving to IK target")

        def pick_place(self):
            self.stop_motion()
            self.gripper_open = True
            self.holding = False
            self.object_pos = PICK_POS.copy()
            waypoints = [
                PICK_POS + np.array([0, 0, PICK_LIFT]),
                PICK_POS + np.array([0, 0, 0.05]),
                PICK_POS + np.array([0, 0, 0.05]),
                PICK_POS + np.array([0, 0, PICK_LIFT]),
                PLACE_POS + np.array([0, 0, PICK_LIFT]),
                PLACE_POS + np.array([0, 0, 0.05]),
                PLACE_POS + np.array([0, 0, 0.05]),
                PLACE_POS + np.array([0, 0, PICK_LIFT]),
                np.radians(HOME_DEG),
            ]
            path = []
            phase_ends = []
            seed = self.q.copy()
            max_err = 0.0
            for i, wp in enumerate(waypoints):
                if i == len(waypoints) - 1:
                    q_wp = clamp_q(wp)
                else:
                    collision_fn = None
                    if self.collision_enabled:
                        if i <= 2:
                            proxy_obj = PICK_POS.copy()
                            proxy_holding = False
                        elif i <= 6:
                            proxy_obj = np.asarray(wp, dtype=float).copy()
                            proxy_holding = True
                        else:
                            proxy_obj = PLACE_POS.copy()
                            proxy_holding = False
                        collision_fn = lambda q, obj=proxy_obj, hold=proxy_holding: bool(
                            self._evaluate_collision(q, not hold, obj, hold)
                        )
                    q_wp, ep, er = solve_ik_position(wp, seed, level=True, collision_fn=collision_fn)
                    max_err = max(max_err, ep)
                    del er
                segment = interpolate_q(seed, q_wp)
                path.extend(segment)
                phase_ends.append(len(path) - 1)
                seed = q_wp
            self.path = path
            self.step = 0
            self._last_tick = time.perf_counter()
            self._step_credit = 0.0
            self.running = True
            self.paused = False
            self.pick_events = {phase_ends[2]: "grab", phase_ends[6]: "release"}
            self.err_label.setText(f"Pick&Place max IK error: {max_err:.3f} m")
            self.mode.setText("Mode: Automatic pick & place")
            self.pause_btn.setText("Pause")
            self.path_tcp = []
            self._update_path_actor()
            self.timer.start()

        def tick(self):
            if not self.running or self.paused:
                return
            now = time.perf_counter()
            if self._last_tick is None:
                elapsed = FRAME_MS / 1000.0
            else:
                elapsed = now - self._last_tick
            self._last_tick = now
            self._step_credit += elapsed * 1000.0 / FRAME_MS
            steps = int(self._step_credit)
            if steps <= 0:
                return
            self._step_credit -= steps
            steps = min(steps, 4)
            moved = False
            for _ in range(steps):
                outcome = self._advance_step()
                moved = True
                if outcome in ("done", "collision"):
                    break
            if moved:
                self.refresh()

        def _advance_step(self):
            if self.step >= len(self.path):
                self.timer.stop()
                self.running = False
                self.gripper_open = True
                self.holding = False
                self.mode.setText("Mode: Sequence complete")
                self._last_tick = None
                self._step_credit = 0.0
                return "done"
            next_grip = self.gripper_open
            next_holding = self.holding
            next_object = self.object_pos.copy()
            if self.step in self.pick_events:
                event = self.pick_events[self.step]
                if event == "grab":
                    next_grip = False
                    next_holding = True
                else:
                    next_holding = False
                    next_grip = True
                    next_object = PLACE_POS.copy()
            candidate = clamp_q(self.path[self.step])
            if self.collision_enabled:
                pairs = self._evaluate_collision(candidate, next_grip, next_object, next_holding)
                if pairs:
                    self.timer.stop()
                    self.running = False
                    self.paused = False
                    self.pause_btn.setText("Pause")
                    self.mode.setText("Mode: Collision stop")
                    self.collision_pairs = pairs
                    self._last_tick = None
                    self._step_credit = 0.0
                    QMessageBox.warning(
                        self,
                        "Collision detected",
                        "Motion stopped before contact: " + ", ".join("/".join(p) for p in pairs),
                    )
                    return "collision"
            self.gripper_open = next_grip
            self.holding = next_holding
            self.object_pos = next_object
            self.q = candidate
            self.step += 1
            return "ok"

        def toggle_pause(self):
            if not self.running:
                return
            self.paused = not self.paused
            if not self.paused:
                self._last_tick = time.perf_counter()
                self._step_credit = 0.0
            self.pause_btn.setText("Resume" if self.paused else "Pause")
            self.mode.setText("Mode: Paused" if self.paused else "Mode: Running")
            self.refresh()

        def stop_motion(self):
            self.timer.stop()
            self.running = False
            self.paused = False
            self.path = []
            self.path_tcp = []
            self.pick_events = {}
            self._last_tick = None
            self._step_credit = 0.0
            self.pause_btn.setText("Pause")
            self.mode.setText("Mode: Stopped / manual")
            self._update_path_actor()
            self.refresh()

        def reset(self):
            self.stop_motion()
            self.q = np.radians(HOME_DEG)
            self.gripper_open = True
            self.holding = False
            self.object_pos = PICK_POS.copy()
            self.target_pos = tcp_of(*fk(self.q))
            for sp, val in zip(self.xyz, self.target_pos):
                sp.setValue(float(val))
            for sp in self.rpy:
                sp.setValue(0.0)
            self.err_label.setText("IK: reset")
            self.mode.setText("Mode: Manual")
            self.refresh()

        def keyPressEvent(self, event):
            key = event.text().lower()
            if not key:
                return
            joint_keys = {
                "q": 0, "a": 0, "w": 1, "s": 1, "e": 2, "d": 2,
                "r": 3, "f": 3, "t": 4, "g": 4, "y": 5, "h": 5,
            }
            up = {"q", "w", "e", "r", "t", "y"}
            if key in joint_keys and not self.running:
                idx = joint_keys[key]
                delta = 5.0 if key in up else -5.0
                self.q[idx] = clamp_q(self.q + np.array([0] * idx + [np.radians(delta)] + [0] * (5 - idx)))[idx]
                self.mode.setText("Mode: Manual")
                self.refresh()
                return
            if key == "o":
                self.open_grip()
            elif key == "c":
                self.close_grip()
            elif key == "p":
                self.pick_place()
            elif key == "z":
                self.reset()
            elif key == " ":
                self.toggle_pause()

        def closeEvent(self, event):
            try:
                self.timer.stop()
                self.plotter.close()
            except Exception:
                pass
            super().closeEvent(event)

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = RobotWindow()
    window.show()
    return app.exec()


# ---------------------------- entry point ----------------------------

def main():
    binding = find_qt_binding()
    if binding is None:
        print("No usable Qt binding (PyQt6/PySide6) with widgets was found.", file=sys.stderr)
        return
    os.environ["QT_API"] = "pyqt6" if binding == "PyQt6" else "pyside6"

    try:
        import pyvista  # noqa: F401
        import pyvistaqt  # noqa: F401
        from pyvistaqt import QtInteractor  # noqa: F401
    except Exception as exc:
        show_native_message(
            "VTK blocked - using OpenGL fallback",
            "PyVista/VTK could not be loaded, so the improved VTK viewport cannot start.\n\n"
            f"Reason:\n{exc}\n\n"
            "On Windows this is usually Smart App Control / an application-control policy "
            "blocking the unsigned VTK '.pyd' binaries. If you want the VTK viewport, allow "
            "VTK to run (Windows Security > App & browser control > Smart App Control, or "
            "use a machine/environment where VTK is permitted).\n\n"
            "Falling back to the existing Version 3 PyOpenGL viewer now.",
        )
        print(f"PyVista/VTK unavailable ({exc}); falling back to robotic_arm_v3.", file=sys.stderr)
        core.run_qt(binding)
        return

    try:
        run_pyvista(binding)
    except Exception as exc:
        show_native_message(
            "VTK viewport error",
            f"The PyVista/VTK viewport failed to start:\n{exc}\n\n"
            "Run 'python robotic_arm_v3.py' for the PyOpenGL viewer.",
        )
        raise


if __name__ == "__main__":
    main()
