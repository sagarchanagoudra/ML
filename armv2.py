import sys
import numpy as np

L1, L2, L3, L4 = 1.15, 1.55, 1.25, 0.45
BASE_RADIUS = 0.38
FINGER_LEN = 0.38
TCP_OFFSET = FINGER_LEN * 0.75
GRIP_OPEN_GAP = 0.32
GRIP_CLOSED_GAP = 0.17
CUBE_SIZE = 0.32
PICK_POS = np.array([2.2, 1.0, 0.34], dtype=float)
PLACE_POS = np.array([-2.0, 1.8, 0.34], dtype=float)
HOME_DEG = np.array([0.0, 25.0, -45.0, 0.0, 20.0, 0.0], dtype=float)
LIMITS_DEG = np.array([[-180, 180], [-90, 90], [-135, 135], [-180, 180], [-90, 90], [-180, 180]], dtype=float)
LIMITS_RAD = np.radians(LIMITS_DEG)
PICK_LIFT = 0.9
MOTION_FRAMES = 32
GRIP_FRAMES = 12


def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def clamp_q(q):
    q = np.asarray(q, dtype=float).copy()
    for i in range(6):
        q[i] = np.clip(q[i], LIMITS_RAD[i, 0], LIMITS_RAD[i, 1])
    return q


def fk(q):
    q = clamp_q(q)
    p0 = np.array([0.0, 0.0, 0.0])
    p1 = np.array([0.0, 0.0, L1])
    R = rz(q[0]) @ ry(q[1])
    p2 = p1 + R @ np.array([L2, 0.0, 0.0])
    R = R @ ry(q[2])
    p3 = p2 + R @ np.array([L3, 0.0, 0.0])
    R = R @ rx(q[3]) @ ry(q[4]) @ rz(q[5])
    p4 = p3 + R @ np.array([L4, 0.0, 0.0])
    return np.array([p0, p1, p2, p3, p4], dtype=float), R


def tcp_of(pts, R):
    return pts[-1] + R @ np.array([TCP_OFFSET, 0.0, 0.0])


def rot_err_vec(Rt, Rc):
    Re = Rt @ Rc.T
    c = np.clip((np.trace(Re) - 1.0) / 2.0, -1.0, 1.0)
    ang = np.arccos(c)
    if ang < 1e-8:
        return np.zeros(3)
    s = np.sin(ang)
    skew = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]], dtype=float)
    if abs(s) < 1e-8:
        return skew / 2.0
    return skew / (2.0 * s) * ang


def jacobian_pose(q, eps=1e-5):
    pts, R = fk(q)
    p = tcp_of(pts, R)
    J = np.zeros((6, 6), dtype=float)
    for j in range(6):
        qq = q.copy()
        qq[j] += eps
        pj, Rj = fk(qq)
        J[:3, j] = (tcp_of(pj, Rj) - p) / eps
        J[3:, j] = rot_err_vec(Rj, R) / eps
    return J


def solve_ik_pose(target_pos, target_R, seed, max_iters=240, tol=0.006, damping=0.06):
    q = clamp_q(seed)
    target_pos = np.asarray(target_pos, dtype=float)
    for _ in range(max_iters):
        pts, R = fk(q)
        err_pos = target_pos - tcp_of(pts, R)
        err_rot = rot_err_vec(target_R, R)
        if np.linalg.norm(err_pos) < tol and np.linalg.norm(err_rot) < 0.02:
            break
        err = np.concatenate([err_pos, err_rot])
        J = jacobian_pose(q)
        dq = J.T @ np.linalg.solve(J @ J.T + (damping ** 2) * np.eye(6), err)
        dq = np.clip(dq, -0.12, 0.12)
        center = (LIMITS_RAD[:, 0] + LIMITS_RAD[:, 1]) / 2.0
        bias = -0.015 * (q - center) / (LIMITS_RAD[:, 1] - LIMITS_RAD[:, 0])
        dq += bias
        q = clamp_q(q + dq)
    pts, R = fk(q)
    ep = float(np.linalg.norm(target_pos - tcp_of(pts, R)))
    er = float(np.linalg.norm(rot_err_vec(target_R, R)))
    return q, ep, er


def analytic_ik_level(target_tcp, seed=None):
    target = np.asarray(target_tcp, dtype=float)
    j1 = np.arctan2(target[1], target[0])
    radial = np.hypot(target[0], target[1]) - TCP_OFFSET
    x = radial - L4
    z = target[2] - L1
    d = np.hypot(x, z)
    if d > L2 + L3 or d < abs(L2 - L3):
        return None
    elbow = np.arccos(np.clip((d * d - L2 * L2 - L3 * L3) / (2.0 * L2 * L3), -1.0, 1.0))
    seed_q = np.radians(HOME_DEG) if seed is None else clamp_q(seed)
    candidates = []
    for delta in (elbow, -elbow):
        shoulder = np.arctan2(z, x) - np.arctan2(L3 * np.sin(delta), L2 + L3 * np.cos(delta))
        q = np.array([j1, -shoulder, -delta, 0.0, shoulder + delta, 0.0], dtype=float)
        violation = np.sum(np.maximum(np.abs(q) - LIMITS_RAD[:, 1], 0.0) ** 2)
        travel = np.sum(((q - seed_q) / (LIMITS_RAD[:, 1] - LIMITS_RAD[:, 0])) ** 2)
        candidates.append((violation, travel, clamp_q(q)))
    return min(candidates, key=lambda item: (item[0], item[1]))[2]


def solve_ik_position(target_pos, seed, level=True):
    target = np.asarray(target_pos, dtype=float)
    if level:
        target_R = rz(np.arctan2(target[1], target[0]))
        analytic = analytic_ik_level(target, seed)
        start = clamp_q(analytic) if analytic is not None else clamp_q(seed)
        return solve_ik_pose(target, target_R, start)
    target_R = rz(np.arctan2(target[1], target[0])) @ ry(0.0)
    return solve_ik_pose(target, target_R, seed)


def cube_data(center, size=CUBE_SIZE):
    x, y, z = center
    if np.isscalar(size):
        hx = hy = hz = size / 2.0
    else:
        hx, hy, hz = np.asarray(size, dtype=float) / 2.0
    v = np.array([
        [x - hx, y - hy, z - hz], [x + hx, y - hy, z - hz], [x + hx, y + hy, z - hz], [x - hx, y + hy, z - hz],
        [x - hx, y - hy, z + hz], [x + hx, y - hy, z + hz], [x + hx, y + hy, z + hz], [x - hx, y + hy, z + hz],
    ], dtype=float)
    f = np.array([
        [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1],
        [1, 5, 6], [1, 6, 2], [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0],
    ], dtype=int)
    return v, f


def interpolate_q(start, end, frames=MOTION_FRAMES):
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    delta = (end - start + np.pi) % (2.0 * np.pi) - np.pi
    return [start + delta * t for t in np.linspace(0.0, 1.0, frames)]


def run_qt(binding="PyQt6"):
    import pyqtgraph.opengl as gl
    if binding == "PyQt6":
        from PyQt6.QtCore import Qt, QTimer
        from PyQt6.QtWidgets import (
            QApplication, QCheckBox, QDoubleSpinBox, QFormLayout, QGridLayout, QGroupBox,
            QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton, QScrollArea,
            QSlider, QVBoxLayout, QWidget,
        )
        ORIENT_H = Qt.Orientation.Horizontal
    else:
        from PySide6.QtCore import Qt, QTimer
        from PySide6.QtWidgets import (
            QApplication, QCheckBox, QDoubleSpinBox, QFormLayout, QGridLayout, QGroupBox,
            QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton, QScrollArea,
            QSlider, QVBoxLayout, QWidget,
        )
        ORIENT_H = Qt.Horizontal

    def mesh_cylinder(p1, p2, radius, sides=12):
        p1 = np.asarray(p1, dtype=float)
        p2 = np.asarray(p2, dtype=float)
        d = p2 - p1
        length = np.linalg.norm(d)
        if length < 1e-6:
            length = 1e-6
            d = np.array([0.0, 0.0, 1.0])
        d = d / length
        tmp = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(d, tmp)
        u = u / np.linalg.norm(u)
        v = np.cross(d, u)
        angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
        ring = radius * (np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v)
        verts = np.vstack([p1 + ring, p2 + ring])
        faces = []
        for i in range(sides):
            j = (i + 1) % sides
            faces.append([i, j, sides + j])
            faces.append([i, sides + j, sides + i])
            faces.append([0, sides + i, sides + j])
            faces.append([sides, j, i])
        return gl.MeshData(vertexes=verts, faces=np.array(faces, dtype=int))

    def mesh_sphere(center, radius):
        md = gl.MeshData.sphere(rows=9, cols=14, radius=radius)
        verts = np.asarray(md.vertexes(), dtype=float) + np.asarray(center, dtype=float)
        return gl.MeshData(vertexes=verts, faces=np.asarray(md.faces(), dtype=int))

    def mesh_cube(center):
        v, f = cube_data(center)
        return gl.MeshData(vertexes=v, faces=f)

    class RobotWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("6-Axis Robotic Arm v3 - PyQt6 / OpenGL / IK")
            self.resize(1560, 920)
            self.q = np.radians(HOME_DEG)
            self.gripper_open = True
            self.holding = False
            self.object_pos = PICK_POS.copy()
            self.path = []
            self.path_tcp = []
            self.step = 0
            self.running = False
            self.paused = False
            self.pick_events = {}
            self.target_pos = tcp_of(*fk(self.q))
            self.level_target = True
            self.timer = QTimer(self)
            self.timer.setInterval(25)
            self.timer.timeout.connect(self.tick)
            self._build_ui()
            self._build_scene()
            self.refresh()

        def _build_ui(self):
            root = QWidget()
            self.setCentralWidget(root)
            main = QHBoxLayout(root)
            self.view = gl.GLViewWidget()
            self.view.setBackgroundColor((18, 24, 34))
            self.view.setCameraPosition(distance=10, elevation=24, azimuth=42)
            main.addWidget(self.view, 4)
            panel = QScrollArea()
            panel.setWidgetResizable(True)
            panel.setMinimumWidth(380)
            panel.setMaximumWidth(460)
            inner = QWidget()
            col = QVBoxLayout(inner)
            panel.setWidget(inner)
            main.addWidget(panel, 1)

            title = QLabel("6-AXIS ROBOT CONTROL")
            title.setStyleSheet("font-size:17px;font-weight:bold;color:#4fc3f7;padding:4px;")
            col.addWidget(title)
            self.mode = QLabel("Mode: Manual")
            self.mode.setStyleSheet("font-weight:bold;padding:7px;background:#243447;color:#e3f2fd;border-radius:4px;")
            col.addWidget(self.mode)
            self.tcp_label = QLabel()
            self.err_label = QLabel("IK: ready")
            self.err_label.setWordWrap(True)
            col.addWidget(self.tcp_label)
            col.addWidget(self.err_label)

            joints = QGroupBox("Manual joint control")
            jg = QGridLayout(joints)
            self.sliders = []
            self.joint_labels = []
            names = ["J1 Base", "J2 Shoulder", "J3 Elbow", "J4 Wrist roll", "J5 Wrist pitch", "J6 Wrist yaw"]
            for i, (name, (lo, hi)) in enumerate(zip(names, LIMITS_DEG)):
                s = QSlider(ORIENT_H)
                s.setRange(int(lo), int(hi))
                s.setValue(int(round(np.degrees(self.q[i]))))
                lab = QLabel(f"{np.degrees(self.q[i]):.0f}°")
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
            move = QPushButton("Move to target (IK)")
            move.clicked.connect(self.move_ik)
            form.addRow(move)
            from_tcp = QPushButton("Target from current TCP")
            from_tcp.clicked.connect(self.set_target_from_tcp)
            form.addRow(from_tcp)
            camera = QPushButton("Reset camera view")
            camera.clicked.connect(self.reset_camera)
            form.addRow(camera)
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

            opts = QGroupBox("Options")
            og = QFormLayout(opts)
            self.speed = QSlider(ORIENT_H)
            self.speed.setRange(1, 10)
            self.speed.setValue(5)
            self.speed.valueChanged.connect(self._speed_changed)
            og.addRow("Playback speed", self.speed)
            self.show_path = QCheckBox("Show planned trajectory")
            self.show_path.setChecked(True)
            self.show_path.stateChanged.connect(self._path_visibility)
            og.addRow(self.show_path)
            col.addWidget(opts)

            note = QLabel(
                "Mouse drag: orbit | wheel: zoom | right-drag: pan\n"
                "Keys: Q/A J1, W/S J2, E/D J3, R/F J4, T/G J5, Y/H J6\n"
                "O/C gripper | P pick-place | Space pause | Z reset\n"
                "Kinematic visualization; MuJoCo backend can be added later."
            )
            note.setWordWrap(True)
            note.setStyleSheet("color:#9aa7b5;font-size:10px;")
            col.addWidget(note)
            col.addStretch()

        def _build_scene(self):
            grid = gl.GLGridItem()
            grid.setSize(8, 8)
            grid.setSpacing(0.5, 0.5)
            self.view.addItem(grid)
            axis = gl.GLAxisItem()
            axis.setSize(1.4, 1.4, 1.4)
            self.view.addItem(axis)
            base = gl.GLMeshItem(
                meshdata=gl.MeshData.cylinder(rows=10, cols=40, radius=[BASE_RADIUS, BASE_RADIUS], length=0.35),
                smooth=True, shader="shaded", color=(0.42, 0.47, 0.53, 1.0),
                drawEdges=True, edgeColor=(0.15, 0.15, 0.15, 1.0),
            )
            base.translate(0, 0, 0.175)
            self.view.addItem(base)
            table_v, table_f = cube_data([2.2, 1.0, 0.09], [2.4, 2.0, 0.18])
            table = gl.GLMeshItem(
                meshdata=gl.MeshData(vertexes=table_v, faces=table_f),
                shader="shaded", color=(0.24, 0.28, 0.33, 1.0), drawEdges=True, edgeColor=(0.1, 0.1, 0.1, 1.0),
            )
            self.view.addItem(table)

            self.link_items = []
            link_colors = [
                (0.30, 0.36, 0.43, 1.0),
                (0.13, 0.55, 0.92, 1.0),
                (0.16, 0.68, 0.78, 1.0),
                (0.85, 0.55, 0.18, 1.0),
            ]
            for color in link_colors:
                item = gl.GLMeshItem(meshdata=mesh_cylinder([0, 0, 0], [0, 0, 0.01], 0.09),
                                     smooth=True, shader="shaded", color=color)
                self.link_items.append(item)
                self.view.addItem(item)
            self.joint_items = []
            for _ in range(5):
                item = gl.GLMeshItem(meshdata=mesh_sphere([0, 0, 0], 0.12),
                                     smooth=True, shader="shaded", color=(0.96, 0.62, 0.18, 1.0))
                self.joint_items.append(item)
                self.view.addItem(item)
            self.finger_items = []
            for _ in range(2):
                item = gl.GLMeshItem(meshdata=mesh_cylinder([0, 0, 0], [0, 0, 0.01], 0.035),
                                     smooth=True, shader="shaded", color=(0.88, 0.90, 0.93, 1.0))
                self.finger_items.append(item)
                self.view.addItem(item)
            self.tool_item = gl.GLMeshItem(meshdata=mesh_cylinder([0, 0, 0], [0, 0, 0.01], 0.025),
                                           smooth=True, shader="shaded", color=(0.92, 0.18, 0.22, 1.0))
            self.view.addItem(self.tool_item)
            self.tcp_axes = []
            axis_colors = [(0.95, 0.20, 0.20, 1.0), (0.20, 0.85, 0.25, 1.0), (0.20, 0.45, 0.95, 1.0)]
            for color in axis_colors:
                item = gl.GLMeshItem(meshdata=mesh_cylinder([0, 0, 0], [0, 0, 0.01], 0.016),
                                     smooth=True, shader="shaded", color=color)
                self.tcp_axes.append(item)
                self.view.addItem(item)

            self.object_item = gl.GLMeshItem(meshdata=mesh_cube(self.object_pos), shader="shaded",
                                             color=(1.0, 0.55, 0.08, 1.0), drawEdges=True, edgeColor=(0, 0, 0, 1))
            self.target_item = gl.GLMeshItem(meshdata=mesh_cube(PLACE_POS), shader="shaded",
                                             color=(0.25, 0.85, 0.35, 0.35), drawEdges=True,
                                             edgeColor=(0, 0.3, 0, 0.9), glOptions="translucent")
            self.view.addItem(self.object_item)
            self.view.addItem(self.target_item)
            self.target_marker = gl.GLMeshItem(meshdata=mesh_sphere(self.target_pos, 0.09),
                                               shader="shaded", color=(0.3, 0.9, 1.0, 0.8),
                                               glOptions="translucent")
            self.view.addItem(self.target_marker)
            self.path_item = gl.GLLinePlotItem(pos=np.zeros((1, 3)), color=(1.0, 0.85, 0.2, 0.7),
                                               width=2, antialias=True)
            self.view.addItem(self.path_item)

        def _level_changed(self, state):
            self.level_target = bool(state)
            if self.level_target:
                self.target_pos = tcp_of(*fk(self.q))
                for sp, val in zip(self.xyz, self.target_pos):
                    sp.setValue(float(val))
                for sp in self.rpy:
                    sp.setValue(0.0)

        def set_target_from_tcp(self):
            tcp = tcp_of(*fk(self.q))
            self.target_pos = tcp
            for sp, val in zip(self.xyz, tcp):
                sp.setValue(float(val))
            for sp in self.rpy:
                sp.setValue(0.0)
            self.refresh()

        def reset_camera(self):
            self.view.setCameraPosition(distance=10, elevation=24, azimuth=42)

        def _speed_changed(self, val):
            self.timer.setInterval(max(6, 50 - int(val) * 4))

        def _path_visibility(self, state):
            self.path_item.setVisible(bool(state))

        def _slider_changed(self, idx, value_deg):
            if self.running:
                return
            self.q[idx] = np.radians(float(value_deg))
            self.mode.setText("Mode: Manual")
            self.refresh()

        def refresh(self):
            pts, R = fk(self.q)
            tcp = tcp_of(pts, R)
            radii = [0.11, 0.10, 0.085, 0.065]
            for i in range(4):
                self.link_items[i].setMeshData(meshdata=mesh_cylinder(pts[i], pts[i + 1], radii[i]))
            for i in range(5):
                self.joint_items[i].setMeshData(meshdata=mesh_sphere(pts[i], 0.115 if i == 0 else 0.10))
            gap = GRIP_OPEN_GAP if self.gripper_open else GRIP_CLOSED_GAP
            fa = pts[-1] + R @ np.array([0.0, gap, 0.0])
            fb = pts[-1] + R @ np.array([0.0, -gap, 0.0])
            fea = fa + R @ np.array([FINGER_LEN, 0.0, 0.0])
            feb = fb + R @ np.array([FINGER_LEN, 0.0, 0.0])
            self.finger_items[0].setMeshData(meshdata=mesh_cylinder(fa, fea, 0.035))
            self.finger_items[1].setMeshData(meshdata=mesh_cylinder(fb, feb, 0.035))
            self.tool_item.setMeshData(meshdata=mesh_cylinder(pts[-1], tcp, 0.025))
            for i, vec in enumerate([np.array([0.32, 0.0, 0.0]),
                                     np.array([0.0, 0.32, 0.0]),
                                     np.array([0.0, 0.0, 0.32])]):
                end = tcp + R @ vec
                self.tcp_axes[i].setMeshData(meshdata=mesh_cylinder(tcp, end, 0.016))
            if self.holding:
                self.object_pos = tcp.copy()
                self.object_item.setMeshData(meshdata=mesh_cube(self.object_pos))
            self.target_marker.setMeshData(meshdata=mesh_sphere(self.target_pos, 0.09))
            self.tcp_label.setText(
                f"TCP  X {tcp[0]:+.3f}  Y {tcp[1]:+.3f}  Z {tcp[2]:+.3f} m"
            )
            for i, (s, lab) in enumerate(zip(self.sliders, self.joint_labels)):
                deg = int(round(np.degrees(self.q[i])))
                lab.setText(f"{deg}°")
                if s.value() != deg:
                    s.blockSignals(True)
                    s.setValue(deg)
                    s.blockSignals(False)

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
            self.running = True
            self.paused = False
            self.pick_events = {}
            self.pause_btn.setText("Pause")
            self.mode.setText(f"Mode: {label}")
            self._update_path_item()
            self.timer.start()

        def _update_path_item(self):
            if self.path_tcp:
                arr = np.asarray(self.path_tcp, dtype=float)
                self.path_item.setData(pos=arr)
            else:
                arr = np.array([tcp_of(*fk(p)) for p in self.path], dtype=float)
                self.path_item.setData(pos=arr)

        def move_ik(self):
            if self.running:
                return
            target = np.array([sp.value() for sp in self.xyz], dtype=float)
            self.target_pos = target
            if self.level_target:
                q, ep, er = solve_ik_position(target, self.q, level=True)
            else:
                roll, pitch, yaw = [np.radians(sp.value()) for sp in self.rpy]
                Rt = rz(yaw) @ ry(pitch) @ rx(roll)
                q, ep, er = solve_ik_pose(target, Rt, self.q)
            self.err_label.setText(f"IK position error {ep:.3f} m | orientation error {er:.3f} rad")
            if ep > 0.15 or er > 0.25:
                QMessageBox.warning(self, "IK target", "Target may be unreachable or difficult.")
            self._animate(q, "Moving to IK target")

        def pick_place(self):
            self.stop_motion()
            self.gripper_open = True
            self.holding = False
            self.object_pos = PICK_POS.copy()
            self.object_item.setMeshData(meshdata=mesh_cube(self.object_pos))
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
                    q_wp, ep, er = solve_ik_position(wp, seed, level=True)
                    max_err = max(max_err, ep)
                    del er
                segment = interpolate_q(seed, q_wp)
                path.extend(segment)
                phase_ends.append(len(path) - 1)
                seed = q_wp
            self.path = path
            self.step = 0
            self.running = True
            self.paused = False
            self.pick_events = {phase_ends[2]: "grab", phase_ends[6]: "release"}
            self.err_label.setText(f"Pick&Place max IK error: {max_err:.3f} m")
            self.mode.setText("Mode: Automatic pick & place")
            self.pause_btn.setText("Pause")
            self._update_path_item()
            self.timer.start()

        def tick(self):
            if not self.running or self.paused:
                return
            if self.step >= len(self.path):
                self.timer.stop()
                self.running = False
                self.gripper_open = True
                self.holding = False
                self.mode.setText("Mode: Sequence complete")
                self.refresh()
                return
            if self.step in self.pick_events:
                ev = self.pick_events[self.step]
                if ev == "grab":
                    self.gripper_open = False
                    self.holding = True
                else:
                    self.holding = False
                    self.gripper_open = True
                    self.object_pos = PLACE_POS.copy()
                    self.object_item.setMeshData(meshdata=mesh_cube(self.object_pos))
            self.q = clamp_q(self.path[self.step])
            self.step += 1
            self.refresh()

        def toggle_pause(self):
            if not self.running:
                return
            self.paused = not self.paused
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
            self.pause_btn.setText("Pause")
            self.mode.setText("Mode: Stopped / manual")
            self.refresh()

        def reset(self):
            self.stop_motion()
            self.q = np.radians(HOME_DEG)
            self.gripper_open = True
            self.holding = False
            self.object_pos = PICK_POS.copy()
            self.object_item.setMeshData(meshdata=mesh_cube(self.object_pos))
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
            joint_keys = {"q": 0, "a": 0, "w": 1, "s": 1, "e": 2, "d": 2,
                          "r": 3, "f": 3, "t": 4, "g": 4, "y": 5, "h": 5}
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

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(
        "QGroupBox { border:1px solid #35506b; border-radius:5px; margin-top:8px; font-weight:bold; }"
        "QGroupBox::title { color:#4fc3f7; }"
        "QPushButton { background:#2c3e50; color:#e8f1fb; border:1px solid #4a6b8a; border-radius:4px; padding:6px; }"
        "QPushButton:hover { background:#36516c; }"
        "QLabel { color:#d7e3ef; }"
        "QCheckBox { color:#d7e3ef; }"
    )
    win = RobotWindow()
    win.show()
    sys.exit(app.exec())


def run_fallback(reason):
    try:
        import robotic_arm_v2
        robotic_arm_v2.run_matplotlib(reason)
    except Exception as exc:
        print(f"Fallback unavailable: {exc}\nOriginal reason: {reason}", file=sys.stderr)


def main():
    import os
    binding = None
    for name in ("PyQt6", "PySide6"):
        try:
            __import__(f"{name}.QtCore")
            binding = name
            break
        except Exception:
            continue
    if binding is None:
        reason = "No usable Qt binding (PyQt6 blocked or PySide6 missing)"
        print(f"Qt/OpenGL backend unavailable: {reason}", file=sys.stderr)
        run_fallback(reason)
        return
    os.environ["PYQTGRAPH_QT_LIB"] = binding
    try:
        import pyqtgraph.opengl
    except Exception as exc:
        print(f"Qt/OpenGL backend unavailable: {exc}", file=sys.stderr)
        run_fallback(str(exc))
        return
    run_qt(binding)


if __name__ == "__main__":
    main()
 