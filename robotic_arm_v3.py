"""
6-Axis Robotic Arm Simulator - Version 3
PyQt6 QOpenGLWidget + PyOpenGL rendering, SciPy inverse kinematics, trimesh geometry.

Install:
    python -m pip install numpy scipy trimesh python-fcl PyOpenGL PyQt6

Run:
    python robotic_arm_v3.py
"""

import sys

import numpy as np
import trimesh
import OpenGL.GL as gl
import OpenGL.GLU as glu
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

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
JOINT_V_LIMIT = np.radians(np.array([180.0, 120.0, 120.0, 240.0, 240.0, 300.0]))
JOINT_A_NORM = 2.5
JOINT_V_NORM = 1.0
MIN_SEGMENT_SECONDS = 0.25
FRAME_MS = 25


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


def fk_frames(q):
    q = clamp_q(q)
    p0 = np.array([0.0, 0.0, 0.0])
    p1 = np.array([0.0, 0.0, L1])
    R0 = np.eye(3)
    R1 = rz(q[0])
    R2 = R1 @ ry(q[1])
    p2 = p1 + R2 @ np.array([L2, 0.0, 0.0])
    R3 = R2 @ ry(q[2])
    p3 = p2 + R3 @ np.array([L3, 0.0, 0.0])
    R4 = R3 @ rx(q[3]) @ ry(q[4]) @ rz(q[5])
    p4 = p3 + R4 @ np.array([L4, 0.0, 0.0])
    pts = np.array([p0, p1, p2, p3, p4], dtype=float)
    return pts, [R0, R1, R2, R3, R4]


def fk(q):
    pts, frames = fk_frames(q)
    return pts, frames[-1]


def tcp_of(pts, R):
    return pts[-1] + R @ np.array([TCP_OFFSET, 0.0, 0.0])


def rot_err_vec(Rt, Rc):
    return Rotation.from_matrix(Rt @ Rc.T).as_rotvec()


def transform_matrix(translation, rotation=None, scale=None):
    M = np.eye(4, dtype=np.float32)
    if scale is not None:
        M[:3, :3] = np.diag(np.asarray(scale, dtype=np.float32))
    if rotation is not None:
        M[:3, :3] = np.asarray(rotation, dtype=np.float32) @ M[:3, :3]
    M[:3, 3] = np.asarray(translation, dtype=np.float32)
    return M


def cylinder_transform(p1, p2, radius):
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    direction = p2 - p1
    length = np.linalg.norm(direction)
    if length < 1e-6:
        direction = np.array([0.0, 0.0, 1.0])
        length = 1e-6
    rotation = Rotation.align_vectors(
        np.array([direction / length]), np.array([[0.0, 0.0, 1.0]])
    )[0].as_matrix()
    return transform_matrix((p1 + p2) / 2.0, rotation, (radius, radius, length))


def rigid_cylinder_transform(p1, p2):
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    direction = p2 - p1
    length = np.linalg.norm(direction)
    if length < 1e-6:
        direction = np.array([0.0, 0.0, 1.0])
        length = 1e-6
    rotation = Rotation.align_vectors(
        np.array([direction / length]), np.array([[0.0, 0.0, 1.0]])
    )[0].as_matrix()
    return transform_matrix((p1 + p2) / 2.0, rotation)


def trajectory_duration(start, end):
    delta = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
    distance = float(np.max(np.abs(delta) / JOINT_V_LIMIT)) if len(delta) else 0.0
    if distance < 1e-9:
        return MIN_SEGMENT_SECONDS
    t_acc = min(np.sqrt(distance / JOINT_A_NORM), JOINT_V_NORM / JOINT_A_NORM)
    v_peak = JOINT_A_NORM * t_acc
    t_flat = max(0.0, (distance - v_peak * t_acc) / v_peak)
    return max(MIN_SEGMENT_SECONDS, 2.0 * t_acc + t_flat)


def interpolate_q(start, end, frame_ms=FRAME_MS):
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    delta = end - start
    duration = trajectory_duration(start, end)
    count = max(2, int(np.ceil(duration * 1000.0 / frame_ms)) + 1)
    times = np.linspace(0.0, duration, count)
    distance = float(np.max(np.abs(delta) / JOINT_V_LIMIT)) if len(delta) else 0.0
    if distance < 1e-9:
        s = times / duration if duration else np.linspace(0.0, 1.0, count)
        s = s * s * s * (s * (s * 6.0 - 15.0) + 10.0)
    else:
        t_acc = min(np.sqrt(distance / JOINT_A_NORM), JOINT_V_NORM / JOINT_A_NORM)
        v_peak = JOINT_A_NORM * t_acc
        t_flat = max(0.0, (distance - v_peak * t_acc) / v_peak)
        s = np.empty_like(times)
        for i, t in enumerate(times):
            if t < t_acc:
                travelled = 0.5 * JOINT_A_NORM * t * t
            elif t < t_acc + t_flat:
                travelled = 0.5 * JOINT_A_NORM * t_acc * t_acc + v_peak * (t - t_acc)
            else:
                remaining = 2.0 * t_acc + t_flat - t
                travelled = distance - 0.5 * JOINT_A_NORM * remaining * remaining
            s[i] = travelled / distance
    s = np.clip(s, 0.0, 1.0)
    s[-1] = 1.0
    return [start + delta * value for value in s]


def analytic_ik_candidates(target_tcp, seed=None):
    target = np.asarray(target_tcp, dtype=float)
    j1 = np.arctan2(target[1], target[0])
    radial = np.hypot(target[0], target[1]) - TCP_OFFSET
    x = radial - L4
    z = target[2] - L1
    d = np.hypot(x, z)
    if d > L2 + L3 or d < abs(L2 - L3):
        return []
    elbow = np.arccos(np.clip((d * d - L2 * L2 - L3 * L3) / (2.0 * L2 * L3), -1.0, 1.0))
    seed_q = np.radians(HOME_DEG) if seed is None else clamp_q(seed)
    candidates = []
    for delta in (elbow, -elbow):
        shoulder = np.arctan2(z, x) - np.arctan2(L3 * np.sin(delta), L2 + L3 * np.cos(delta))
        q = np.array([j1, -shoulder, -delta, 0.0, shoulder + delta, 0.0], dtype=float)
        violation = np.sum(np.maximum(np.abs(q) - LIMITS_RAD[:, 1], 0.0) ** 2)
        travel = np.sum(((q - seed_q) / (LIMITS_RAD[:, 1] - LIMITS_RAD[:, 0])) ** 2)
        candidates.append((violation, travel, clamp_q(q)))
    candidates.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in candidates]


def analytic_ik_level(target_tcp, seed=None):
    candidates = analytic_ik_candidates(target_tcp, seed)
    return candidates[0] if candidates else None


def solve_ik_pose(target_pos, target_R, seed, max_iters=240, tol=0.006, damping=0.06, collision_fn=None):
    del damping
    q_seed = clamp_q(seed)
    target_pos = np.asarray(target_pos, dtype=float)
    seeds = analytic_ik_candidates(target_pos, q_seed) + [q_seed, np.radians(HOME_DEG)]
    unique = []
    for candidate in seeds:
        if not any(np.linalg.norm(candidate - used) < 1e-4 for used in unique):
            unique.append(candidate)

    def residual(q):
        pts, R = fk(q)
        err_pos = target_pos - tcp_of(pts, R)
        err_rot = rot_err_vec(target_R, R)
        return np.concatenate([err_pos, 0.5 * err_rot])

    best = None
    for start in unique:
        result = least_squares(
            residual,
            start,
            bounds=(LIMITS_RAD[:, 0], LIMITS_RAD[:, 1]),
            loss="linear",
            x_scale="jac",
            max_nfev=max_iters,
            xtol=1e-10,
            ftol=1e-10,
            gtol=1e-10,
        )
        q = clamp_q(result.x)
        pts, R = fk(q)
        ep = float(np.linalg.norm(target_pos - tcp_of(pts, R)))
        er = float(np.linalg.norm(rot_err_vec(target_R, R)))
        travel = float(np.sum(((q - q_seed) / (LIMITS_RAD[:, 1] - LIMITS_RAD[:, 0])) ** 2))
        penalty = 0.0
        if collision_fn is not None:
            try:
                if bool(collision_fn(q)):
                    penalty = 5.0
            except Exception:
                pass
        score = ep + 0.9 * er + 0.002 * travel + penalty
        if best is None or score < best[0]:
            best = (score, q, ep, er)
        if best[2] < tol and best[3] < 0.01 and penalty == 0.0:
            break
    return best[1], best[2], best[3]


def solve_ik_position(target_pos, seed, level=True, collision_fn=None):
    target = np.asarray(target_pos, dtype=float)
    target_R = rz(np.arctan2(target[1], target[0]))
    if not level:
        target_R = target_R @ ry(0.0)
    return solve_ik_pose(target, target_R, seed, collision_fn=collision_fn)


def collision_transforms(q, gripper_open, object_pos, holding):
    del holding
    pts, frames = fk_frames(q)
    R = frames[-1]
    gap = GRIP_OPEN_GAP if gripper_open else GRIP_CLOSED_GAP
    fa = pts[-1] + R @ np.array([0.0, gap, 0.0])
    fb = pts[-1] + R @ np.array([0.0, -gap, 0.0])
    forward = R @ np.array([FINGER_LEN, 0.0, 0.0])
    return {
        "ground": transform_matrix([0.0, 0.0, -0.05]),
        "table": transform_matrix([2.2, 1.0, 0.08]),
        "cube": transform_matrix(object_pos),
        "pedestal": rigid_cylinder_transform([0.0, 0.0, 0.0], [0.0, 0.0, 0.35]),
        "link0": rigid_cylinder_transform(pts[0], pts[1]),
        "link1": rigid_cylinder_transform(pts[1], pts[2]),
        "link2": rigid_cylinder_transform(pts[2], pts[3]),
        "link3": rigid_cylinder_transform(pts[3], pts[4]),
        "finger0": rigid_cylinder_transform(fa, fa + forward),
        "finger1": rigid_cylinder_transform(fb, fb + forward),
    }


def _pair(a, b):
    return frozenset((a, b))


COLLISION_SKIP = {
    _pair("ground", "pedestal"),
    _pair("ground", "link0"),
    _pair("ground", "table"),
    _pair("pedestal", "link0"),
    _pair("link0", "link1"),
    _pair("link1", "link2"),
    _pair("link2", "link3"),
    _pair("link3", "finger0"),
    _pair("link3", "finger1"),
    _pair("cube", "table"),
}


def run_qt(binding="PyQt6"):
    if binding == "PyQt6":
        from PyQt6.QtCore import Qt, QTimer
        from PyQt6.QtWidgets import (
            QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
            QGridLayout, QGroupBox, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
            QPushButton, QScrollArea, QSlider, QVBoxLayout, QWidget,
        )
        from PyQt6.QtOpenGLWidgets import QOpenGLWidget
        ORIENT_H = Qt.Orientation.Horizontal
    else:
        from PySide6.QtCore import Qt, QTimer
        from PySide6.QtWidgets import (
            QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
            QGridLayout, QGroupBox, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
            QPushButton, QScrollArea, QSlider, QVBoxLayout, QWidget,
        )
        from PySide6.QtOpenGLWidgets import QOpenGLWidget
        ORIENT_H = Qt.Horizontal

    class GLMesh:
        def __init__(self, mesh):
            self.count = int(len(mesh.faces))
            self.vertex_buffer, self.normal_buffer, self.index_buffer = gl.glGenBuffers(3)
            vertices = np.asarray(mesh.vertices, dtype=np.float32).ravel()
            normals = np.asarray(mesh.vertex_normals, dtype=np.float32).ravel()
            indices = np.asarray(mesh.faces, dtype=np.uint32).ravel()
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.vertex_buffer)
            gl.glBufferData(gl.GL_ARRAY_BUFFER, vertices, gl.GL_STATIC_DRAW)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.normal_buffer)
            gl.glBufferData(gl.GL_ARRAY_BUFFER, normals, gl.GL_STATIC_DRAW)
            gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, self.index_buffer)
            gl.glBufferData(gl.GL_ELEMENT_ARRAY_BUFFER, indices, gl.GL_STATIC_DRAW)

        def draw(self):
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.vertex_buffer)
            gl.glVertexPointer(3, gl.GL_FLOAT, 0, None)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.normal_buffer)
            gl.glNormalPointer(gl.GL_FLOAT, 0, None)
            gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, self.index_buffer)
            gl.glDrawElements(gl.GL_TRIANGLES, self.count, gl.GL_UNSIGNED_INT, None)

    class GLView(QOpenGLWidget):
        def __init__(self, parent=None):
            super().__init__(parent)
            self.state = None
            self.distance = 10.0
            self.elevation = 24.0
            self.azimuth = 42.0
            self.center = np.array([0.0, 0.0, 1.3], dtype=float)
            self.goal_distance = self.distance
            self.goal_elevation = self.elevation
            self.goal_azimuth = self.azimuth
            self.goal_center = self.center.copy()
            self._last_pos = None
            self._meshes = {}
            self._camera_timer = QTimer(self)
            self._camera_timer.setInterval(16)
            self._camera_timer.timeout.connect(self._advance_camera)
            self._camera_timer.start()

        def initializeGL(self):
            gl.glClearColor(0.06, 0.08, 0.12, 1.0)
            gl.glEnable(gl.GL_DEPTH_TEST)
            gl.glEnable(gl.GL_NORMALIZE)
            gl.glEnable(gl.GL_BLEND)
            gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
            gl.glEnable(gl.GL_LINE_SMOOTH)
            gl.glEnable(gl.GL_COLOR_MATERIAL)
            gl.glColorMaterial(gl.GL_FRONT_AND_BACK, gl.GL_DIFFUSE)
            gl.glEnableClientState(gl.GL_VERTEX_ARRAY)
            gl.glEnableClientState(gl.GL_NORMAL_ARRAY)
            gl.glShadeModel(gl.GL_SMOOTH)
            gl.glLightModeli(gl.GL_LIGHT_MODEL_LOCAL_VIEWER, gl.GL_TRUE)
            gl.glLightModeli(gl.GL_LIGHT_MODEL_TWO_SIDE, gl.GL_TRUE)
            gl.glEnable(gl.GL_LIGHTING)
            for light in (gl.GL_LIGHT0, gl.GL_LIGHT1, gl.GL_LIGHT2):
                gl.glEnable(light)
            gl.glLightfv(gl.GL_LIGHT0, gl.GL_POSITION, np.array([6.0, 8.0, 12.0, 1.0], dtype=np.float32))
            gl.glLightfv(gl.GL_LIGHT0, gl.GL_AMBIENT, np.array([0.18, 0.20, 0.24, 1.0], dtype=np.float32))
            gl.glLightfv(gl.GL_LIGHT0, gl.GL_DIFFUSE, np.array([1.00, 0.96, 0.88, 1.0], dtype=np.float32))
            gl.glLightfv(gl.GL_LIGHT0, gl.GL_SPECULAR, np.array([0.55, 0.52, 0.45, 1.0], dtype=np.float32))
            gl.glLightfv(gl.GL_LIGHT1, gl.GL_POSITION, np.array([-8.0, 2.0, 7.0, 1.0], dtype=np.float32))
            gl.glLightfv(gl.GL_LIGHT1, gl.GL_AMBIENT, np.array([0.02, 0.03, 0.05, 1.0], dtype=np.float32))
            gl.glLightfv(gl.GL_LIGHT1, gl.GL_DIFFUSE, np.array([0.35, 0.52, 0.85, 1.0], dtype=np.float32))
            gl.glLightfv(gl.GL_LIGHT1, gl.GL_SPECULAR, np.array([0.25, 0.35, 0.55, 1.0], dtype=np.float32))
            gl.glLightfv(gl.GL_LIGHT2, gl.GL_POSITION, np.array([1.0, -7.0, 9.0, 1.0], dtype=np.float32))
            gl.glLightfv(gl.GL_LIGHT2, gl.GL_AMBIENT, np.array([0.02, 0.02, 0.02, 1.0], dtype=np.float32))
            gl.glLightfv(gl.GL_LIGHT2, gl.GL_DIFFUSE, np.array([0.95, 0.62, 0.34, 1.0], dtype=np.float32))
            gl.glLightfv(gl.GL_LIGHT2, gl.GL_SPECULAR, np.array([0.40, 0.25, 0.12, 1.0], dtype=np.float32))
            gl.glMaterialfv(gl.GL_FRONT_AND_BACK, gl.GL_SPECULAR, np.array([0.30, 0.30, 0.30, 1.0], dtype=np.float32))
            gl.glMaterialf(gl.GL_FRONT_AND_BACK, gl.GL_SHININESS, 60.0)
            self._meshes = {
                "cylinder": GLMesh(trimesh.creation.cylinder(radius=1.0, height=1.0, sections=32)),
                "sphere": GLMesh(trimesh.creation.icosphere(subdivisions=3, radius=1.0)),
                "box": GLMesh(trimesh.creation.box(extents=(1.0, 1.0, 1.0))),
            }
            if self.state is not None and getattr(self.state, "imported_model", None) is not None:
                self.state.imported_gl_mesh = GLMesh(self.state.imported_model)

        def resizeGL(self, width, height):
            gl.glViewport(0, 0, width, max(height, 1))
            gl.glMatrixMode(gl.GL_PROJECTION)
            gl.glLoadIdentity()
            glu.gluPerspective(45.0, width / max(height, 1), 0.05, 100.0)
            gl.glMatrixMode(gl.GL_MODELVIEW)

        def paintGL(self):
            gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
            self._draw_background()
            gl.glLoadIdentity()
            eye = self._camera_position()
            glu.gluLookAt(
                float(eye[0]), float(eye[1]), float(eye[2]),
                float(self.center[0]), float(self.center[1]), float(self.center[2]),
                0.0, 0.0, 1.0,
            )
            self._draw_grid()
            self._draw_axes()
            self._draw_scene()

        def _advance_camera(self):
            alpha = 0.18
            changed = False
            for name in ("distance", "elevation", "azimuth"):
                current = getattr(self, name)
                goal = getattr(self, "goal_" + name)
                if abs(goal - current) > 1e-4:
                    setattr(self, name, current + (goal - current) * alpha)
                    changed = True
                else:
                    setattr(self, name, goal)
            delta = self.goal_center - self.center
            if np.linalg.norm(delta) > 1e-4:
                self.center = self.center + delta * alpha
                changed = True
            else:
                self.center = self.goal_center.copy()
            if changed:
                self.update()

        def set_view(self, azimuth, elevation, distance, center=None, immediate=False):
            self.goal_azimuth = float(azimuth)
            self.goal_elevation = float(np.clip(elevation, -85.0, 85.0))
            self.goal_distance = float(np.clip(distance, 2.0, 40.0))
            if center is not None:
                self.goal_center = np.asarray(center, dtype=float).copy()
            if immediate:
                self.azimuth = self.goal_azimuth
                self.elevation = self.goal_elevation
                self.distance = self.goal_distance
                self.center = self.goal_center.copy()
            self.update()

        def reset_view(self):
            self.set_view(42.0, 24.0, 10.0, [0.0, 0.0, 1.3])

        def focus_on(self, point):
            self.goal_center = np.asarray(point, dtype=float).copy()

        def _camera_position(self):
            el = np.radians(self.elevation)
            az = np.radians(self.azimuth)
            return self.center + self.distance * np.array([
                np.cos(el) * np.cos(az),
                np.cos(el) * np.sin(az),
                np.sin(el),
            ])

        def _draw_background(self):
            gl.glMatrixMode(gl.GL_PROJECTION)
            gl.glPushMatrix()
            gl.glLoadIdentity()
            gl.glOrtho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
            gl.glMatrixMode(gl.GL_MODELVIEW)
            gl.glPushMatrix()
            gl.glLoadIdentity()
            gl.glDisable(gl.GL_LIGHTING)
            gl.glDisable(gl.GL_DEPTH_TEST)
            gl.glBegin(gl.GL_QUADS)
            gl.glColor3f(0.035, 0.055, 0.085)
            gl.glVertex2f(-1.0, -1.0)
            gl.glVertex2f(1.0, -1.0)
            gl.glColor3f(0.11, 0.14, 0.19)
            gl.glVertex2f(1.0, 1.0)
            gl.glVertex2f(-1.0, 1.0)
            gl.glEnd()
            gl.glEnable(gl.GL_DEPTH_TEST)
            gl.glEnable(gl.GL_LIGHTING)
            gl.glPopMatrix()
            gl.glMatrixMode(gl.GL_PROJECTION)
            gl.glPopMatrix()
            gl.glMatrixMode(gl.GL_MODELVIEW)

        def _draw_grid(self):
            gl.glDisable(gl.GL_LIGHTING)
            gl.glLineWidth(1.0)
            gl.glBegin(gl.GL_LINES)
            for v in np.arange(-4.0, 4.01, 0.5):
                color = (0.21, 0.27, 0.35) if abs(v) < 1e-6 or abs(v % 2.0) < 1e-6 else (0.13, 0.17, 0.23)
                gl.glColor3f(*color)
                gl.glVertex3f(float(v), -4.0, 0.0)
                gl.glVertex3f(float(v), 4.0, 0.0)
                gl.glVertex3f(-4.0, float(v), 0.0)
                gl.glVertex3f(4.0, float(v), 0.0)
            gl.glEnd()
            gl.glEnable(gl.GL_LIGHTING)

        def _draw_axes(self):
            gl.glDisable(gl.GL_LIGHTING)
            gl.glLineWidth(2.0)
            for axis, color in enumerate([(0.9, 0.2, 0.2), (0.2, 0.8, 0.25), (0.2, 0.45, 0.95)]):
                end = np.zeros(3)
                end[axis] = 1.4
                gl.glColor3f(*color)
                gl.glBegin(gl.GL_LINES)
                gl.glVertex3f(0.0, 0.0, 0.0)
                gl.glVertex3f(float(end[0]), float(end[1]), float(end[2]))
                gl.glEnd()
            gl.glEnable(gl.GL_LIGHTING)

        def _draw_lines(self, points, color, width=2.0):
            points = np.asarray(points, dtype=float)
            if len(points) < 2:
                return
            gl.glDisable(gl.GL_LIGHTING)
            gl.glColor4f(*color)
            gl.glLineWidth(width)
            gl.glBegin(gl.GL_LINE_STRIP)
            for p in points:
                gl.glVertex3f(float(p[0]), float(p[1]), float(p[2]))
            gl.glEnd()
            gl.glEnable(gl.GL_LIGHTING)

        def _mesh(self, name, matrix, color, wire=False, translucent=False, specular=0.25, shininess=70.0):
            if translucent:
                gl.glDepthMask(gl.GL_FALSE)
            gl.glPushMatrix()
            gl.glMultMatrixf(np.asarray(matrix, dtype=np.float32).T)
            gl.glColor4f(*color)
            if wire:
                gl.glDisable(gl.GL_LIGHTING)
                gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_LINE)
            else:
                gl.glMaterialfv(
                    gl.GL_FRONT_AND_BACK,
                    gl.GL_SPECULAR,
                    np.array([specular, specular, specular, 1.0], dtype=np.float32),
                )
                gl.glMaterialf(gl.GL_FRONT_AND_BACK, gl.GL_SHININESS, float(np.clip(shininess, 0.0, 128.0)))
            self._meshes[name].draw()
            if wire:
                gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_FILL)
                gl.glEnable(gl.GL_LIGHTING)
            gl.glPopMatrix()
            if translucent:
                gl.glDepthMask(gl.GL_TRUE)

        def _cylinder(self, p1, p2, radius, color, wire=False, specular=0.25, shininess=70.0):
            self._mesh(
                "cylinder",
                cylinder_transform(p1, p2, radius),
                color,
                wire=wire,
                specular=specular,
                shininess=shininess,
            )

        def _sphere(self, center, radius, color, wire=False, translucent=False, specular=0.35, shininess=90.0):
            self._ellipsoid(center, (radius, radius, radius), color, wire, translucent, specular, shininess)

        def _ellipsoid(self, center, scales, color, wire=False, translucent=False, specular=0.25, shininess=60.0):
            self._mesh(
                "sphere",
                transform_matrix(center, scale=scales),
                color,
                wire=wire,
                translucent=translucent,
                specular=specular,
                shininess=shininess,
            )

        def _box(self, center, extents, color, wire=False, translucent=False, rotation=None, specular=0.25, shininess=70.0):
            self._mesh(
                "box",
                transform_matrix(center, rotation, extents),
                color,
                wire=wire,
                translucent=translucent,
                specular=specular,
                shininess=shininess,
            )

        def _draw_scene(self):
            state = self.state
            if state is None:
                return
            pts, frames = fk_frames(state.q)
            R = frames[-1]
            tcp = tcp_of(pts, R)
            metal = (0.36, 0.41, 0.47, 1.0)
            dark = (0.12, 0.15, 0.19, 1.0)
            orange = (0.96, 0.58, 0.16, 1.0)
            link_colors = [
                (0.30, 0.36, 0.43, 1.0),
                (0.10, 0.50, 0.88, 1.0),
                (0.13, 0.66, 0.74, 1.0),
                (0.82, 0.50, 0.16, 1.0),
            ]

            self._ellipsoid([0.0, 0.0, 0.004], [0.85, 0.85, 0.008], (0.0, 0.0, 0.0, 0.32), translucent=True)
            self._ellipsoid(
                [state.object_pos[0], state.object_pos[1], 0.005],
                [0.34, 0.34, 0.008],
                (0.0, 0.0, 0.0, 0.34),
                translucent=True,
            )

            self._cylinder([0, 0, 0], [0, 0, 0.12], BASE_RADIUS + 0.08, dark, specular=0.45, shininess=110.0)
            self._cylinder([0, 0, 0.10], [0, 0, 0.36], BASE_RADIUS, metal, specular=0.55, shininess=120.0)
            self._cylinder([0, 0, 0.34], [0, 0, 0.42], BASE_RADIUS * 0.86, dark, specular=0.45)
            self._cylinder(pts[0], pts[1], 0.17, link_colors[0], specular=0.42, shininess=100.0)
            self._sphere(pts[1], 0.20, orange, specular=0.50, shininess=110.0)

            self._cylinder(pts[1], pts[2], 0.14, link_colors[1], specular=0.45, shininess=105.0)
            for sign in (-1.0, 1.0):
                offset = frames[1] @ np.array([0.0, sign * 0.13, 0.0])
                self._cylinder(pts[1] + offset, pts[2] + offset, 0.026, dark, specular=0.55, shininess=130.0)
            self._sphere(pts[2], 0.17, orange, specular=0.50, shininess=110.0)

            self._cylinder(pts[2], pts[3], 0.115, link_colors[2], specular=0.45, shininess=105.0)
            for sign in (-1.0, 1.0):
                offset = frames[2] @ np.array([0.0, sign * 0.10, 0.0])
                self._cylinder(pts[2] + offset, pts[3] + offset, 0.022, dark, specular=0.55, shininess=130.0)
            self._sphere(pts[3], 0.125, orange, specular=0.50, shininess=110.0)

            self._cylinder(pts[3], pts[4], 0.075, link_colors[3], specular=0.45, shininess=100.0)
            self._sphere(pts[4], 0.08, metal, specular=0.50, shininess=120.0)
            self._box(pts[4] + R @ np.array([0.09, 0.0, 0.0]), (0.18, 0.42, 0.12), metal, rotation=R)
            self._cylinder(pts[4], tcp, 0.028, (0.92, 0.18, 0.22, 1.0), specular=0.40)

            gap = GRIP_OPEN_GAP if state.gripper_open else GRIP_CLOSED_GAP
            fa = pts[-1] + R @ np.array([0.0, gap, 0.0])
            fb = pts[-1] + R @ np.array([0.0, -gap, 0.0])
            for start in (fa, fb):
                self._cylinder(start, start + R @ np.array([FINGER_LEN, 0.0, 0.0]), 0.038, metal, specular=0.55)
                tip = start + R @ np.array([FINGER_LEN - 0.03, 0.0, 0.0])
                self._box(tip, (0.08, 0.05, 0.10), dark, rotation=R)

            for vec, color in zip(
                [np.array([0.30, 0.0, 0.0]), np.array([0.0, 0.30, 0.0]), np.array([0.0, 0.0, 0.30])],
                [(0.95, 0.20, 0.20, 1.0), (0.20, 0.85, 0.25, 1.0), (0.20, 0.45, 0.95, 1.0)],
            ):
                self._cylinder(tcp, tcp + R @ vec, 0.012, color)

            self._box([2.2, 1.0, 0.09], [2.4, 2.0, 0.18], (0.20, 0.24, 0.29, 1.0))
            self._box([2.2, 1.0, 0.09], [2.4, 2.0, 0.18], (0.08, 0.09, 0.11, 1.0), wire=True)
            self._box(state.object_pos, (CUBE_SIZE,) * 3, (1.0, 0.52, 0.06, 1.0), specular=0.30)
            self._box(state.object_pos, (CUBE_SIZE,) * 3, (0.0, 0.0, 0.0, 1.0), wire=True)
            self._box(PLACE_POS, (CUBE_SIZE,) * 3, (0.22, 0.82, 0.32, 0.28), translucent=True)
            self._box(PLACE_POS, (CUBE_SIZE,) * 3, (0.0, 0.32, 0.02, 0.85), wire=True)
            self._sphere(state.target_pos, 0.09, (0.3, 0.9, 1.0, 0.75), translucent=True)

            if state.show_path and state.path:
                path = np.asarray(state.path_tcp) if state.path_tcp else np.array([tcp_of(*fk(p)) for p in state.path])
                self._draw_lines(path, (1.0, 0.84, 0.18, 0.75), width=2.0)

            if getattr(state, "imported_gl_mesh", None) is not None:
                mount = int(getattr(state, "model_mount", 4))
                scale = float(getattr(state, "model_scale", 1.0))
                center = pts[mount]
                rotation = frames[mount]
                matrix = transform_matrix(center, rotation, (scale, scale, scale))
                gl.glPushMatrix()
                gl.glMultMatrixf(np.asarray(matrix, dtype=np.float32).T)
                gl.glColor4f(0.72, 0.78, 0.86, 1.0)
                state.imported_gl_mesh.draw()
                gl.glPopMatrix()

        def mousePressEvent(self, event):
            self._last_pos = event.position()
            event.accept()

        def mouseReleaseEvent(self, event):
            self._last_pos = None
            event.accept()

        def mouseMoveEvent(self, event):
            if self._last_pos is None:
                return
            current = event.position()
            dx = float(current.x() - self._last_pos.x())
            dy = float(current.y() - self._last_pos.y())
            self._last_pos = current
            pan = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            if event.buttons() & Qt.MouseButton.LeftButton and not pan:
                self.set_view(
                    self.goal_azimuth - dx * 0.5,
                    self.goal_elevation + dy * 0.5,
                    self.goal_distance,
                )
            elif event.buttons() & (Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton) or pan:
                el = np.radians(self.goal_elevation)
                az = np.radians(self.goal_azimuth)
                forward = np.array([
                    np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)
                ])
                right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
                right /= np.linalg.norm(right)
                up = np.cross(right, forward)
                scale = self.goal_distance * 0.0015
                self.goal_center = self.goal_center + (-dx * right + dy * up) * scale
            self.update()
            event.accept()

        def wheelEvent(self, event):
            factor = 0.9 if event.angleDelta().y() > 0 else 1.1
            self.goal_distance = float(np.clip(self.goal_distance * factor, 2.0, 40.0))
            self.update()
            event.accept()

        def mouseDoubleClickEvent(self, event):
            self.reset_view()
            event.accept()

    class RobotWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("6-Axis Robotic Arm v3 - PyOpenGL / SciPy / trimesh")
            self.resize(1600, 940)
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
            self.show_path = True
            self.collision_enabled = True
            self.collision_pairs = []
            self.follow_tcp = False
            self.imported_model = None
            self.imported_gl_mesh = None
            self.model_scale = 1.0
            self.model_mount = 4
            self.timer = QTimer(self)
            self.timer.setInterval(FRAME_MS)
            self.timer.timeout.connect(self.tick)
            self._build_ui()
            self._build_scene()
            self._build_collision()
            self.refresh()

        def _build_ui(self):
            root = QWidget()
            self.setCentralWidget(root)
            main = QHBoxLayout(root)
            self.view = GLView(self)
            self.view.state = self
            main.addWidget(self.view, 4)
            panel = QScrollArea()
            panel.setWidgetResizable(True)
            panel.setMinimumWidth(400)
            panel.setMaximumWidth(480)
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
                b.clicked.connect(lambda checked=False, a=az, e=el, d=dist: self.view.set_view(a, e, d))
                cg.addWidget(b, row, column)
            self.follow_box = QCheckBox("Follow TCP")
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
            import_btn = QPushButton("Import STL / OBJ / GLB / PLY...")
            import_btn.clicked.connect(self.import_model)
            mg.addRow(import_btn)
            clear_btn = QPushButton("Clear imported model")
            clear_btn.clicked.connect(self.clear_model)
            mg.addRow(clear_btn)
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
            col.addWidget(opts)

            note = QLabel(
                "Left-drag: orbit | right/middle/Shift-drag: pan | wheel: zoom | double-click: reset\n"
                "Keys: Q/A J1, W/S J2, E/D J3, R/F J4, T/G J5, Y/H J6\n"
                "O/C gripper | P pick-place | Space pause | Z reset\n"
                "Velocity-limited trajectories | multi-start IK | mesh collision guard"
            )
            note.setWordWrap(True)
            note.setStyleSheet("color:#9aa7b5;font-size:10px;")
            col.addWidget(note)
            col.addStretch()

        def _build_scene(self):
            self.view.reset_view()
            self.view.update()

        def _build_collision(self):
            prototypes = {
                "ground": trimesh.creation.box(extents=(8.0, 8.0, 0.1)),
                "table": trimesh.creation.box(extents=(2.4, 2.0, 0.16)),
                "cube": trimesh.creation.box(extents=(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE)),
                "pedestal": trimesh.creation.cylinder(radius=BASE_RADIUS, height=0.35, sections=12),
                "link0": trimesh.creation.cylinder(radius=0.17, height=L1, sections=12),
                "link1": trimesh.creation.cylinder(radius=0.14, height=L2, sections=12),
                "link2": trimesh.creation.cylinder(radius=0.12, height=L3, sections=12),
                "link3": trimesh.creation.cylinder(radius=0.075, height=L4, sections=12),
                "finger0": trimesh.creation.cylinder(radius=0.045, height=FINGER_LEN, sections=12),
                "finger1": trimesh.creation.cylinder(radius=0.045, height=FINGER_LEN, sections=12),
            }
            self.collision_manager = trimesh.collision.CollisionManager()
            for name, mesh in prototypes.items():
                self.collision_manager.add_object(name, mesh.copy())
            self._evaluate_collision(self.q, self.gripper_open, self.object_pos, self.holding)

        def _evaluate_collision(self, q, gripper_open=None, object_pos=None, holding=None):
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

        def _level_changed(self, state):
            self.level_target = bool(state)
            if self.level_target:
                self.target_pos = tcp_of(*fk(self.q))
                for sp, val in zip(self.xyz, self.target_pos):
                    sp.setValue(float(val))
                for sp in self.rpy:
                    sp.setValue(0.0)

        def _collision_toggle(self, state):
            self.collision_enabled = bool(state)
            self.refresh()

        def _follow_toggle(self, state):
            self.follow_tcp = bool(state)
            if self.follow_tcp:
                self.view.focus_on(tcp_of(*fk(self.q)))

        def _model_mount_changed(self, index):
            self.model_mount = int(index)
            self.view.update()

        def _model_scale_changed(self, value):
            self.model_scale = float(value)
            self.view.update()

        def import_model(self):
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Import 3D model",
                "",
                "3D models (*.stl *.obj *.glb *.gltf *.ply *.off);;All files (*)",
            )
            if not path:
                return
            try:
                loaded = trimesh.load(path)
                mesh = loaded.dump(concatenate=True) if isinstance(loaded, trimesh.Scene) else loaded
                if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
                    raise ValueError("File does not contain a triangle mesh")
                mesh = mesh.copy()
                mesh.apply_translation(-mesh.centroid)
                extent = float(np.max(mesh.extents))
                if extent > 1e-9:
                    mesh.apply_scale(1.0 / extent)
                self.imported_model = mesh
                self.imported_gl_mesh = GLMesh(mesh)
                self.model_label.setText(f"Loaded: {path.replace('\\', '/').split('/')[-1]} ({len(mesh.faces)} faces)")
            except Exception as exc:
                QMessageBox.warning(self, "Import failed", str(exc))
            self.view.update()

        def clear_model(self):
            self.imported_model = None
            self.imported_gl_mesh = None
            self.model_label.setText("No model loaded")
            self.view.update()

        def set_target_from_tcp(self):
            tcp = tcp_of(*fk(self.q))
            self.target_pos = tcp
            for sp, val in zip(self.xyz, tcp):
                sp.setValue(float(val))
            for sp in self.rpy:
                sp.setValue(0.0)
            self.refresh()

        def reset_camera(self):
            self.view.reset_view()

        def _speed_changed(self, val):
            self.timer.setInterval(max(6, 60 - int(val) * 5))

        def _path_visibility(self, state):
            self.show_path = bool(state)
            self.view.update()

        def _slider_changed(self, idx, value_deg):
            if self.running:
                return
            self.q[idx] = np.radians(float(value_deg))
            self.mode.setText("Mode: Manual")
            self.refresh()

        def refresh(self):
            pts, R = fk(self.q)
            tcp = tcp_of(pts, R)
            if self.holding:
                self.object_pos = tcp.copy()
            if self.collision_enabled:
                self._evaluate_collision(self.q, self.gripper_open, self.object_pos, self.holding)
            else:
                self.collision_pairs = []
            if self.collision_pairs:
                self.collision_label.setText("Collision: " + ", ".join("/".join(p) for p in self.collision_pairs))
                self.collision_label.setStyleSheet("font-weight:bold;color:#ff8a80;padding:5px;background:#4a1f1f;border-radius:4px;")
            else:
                self.collision_label.setText("Collision: clear")
                self.collision_label.setStyleSheet("color:#a5d6a7;padding:5px;background:#1e3324;border-radius:4px;")
            if self.follow_tcp:
                self.view.focus_on(tcp)
            for i, (s, lab) in enumerate(zip(self.sliders, self.joint_labels)):
                deg = int(round(np.degrees(self.q[i])))
                lab.setText(f"{deg}°")
                if s.value() != deg:
                    s.blockSignals(True)
                    s.setValue(deg)
                    s.blockSignals(False)
            self.tcp_label.setText(f"TCP  X {tcp[0]:+.3f}  Y {tcp[1]:+.3f}  Z {tcp[2]:+.3f} m")
            self.view.update()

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
            if not self.path_tcp and self.path:
                self.path_tcp = np.array([tcp_of(*fk(p)) for p in self.path], dtype=float)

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
                Rt = rz(yaw) @ ry(pitch) @ rx(roll)
                q, ep, er = solve_ik_pose(target, Rt, self.q, collision_fn=collision_fn)
            suffix = ""
            if collision_fn is not None and self._ik_collision_fn(q):
                suffix = " (no collision-free IK solution found)"
            self.err_label.setText(f"IK position error {ep:.3f} m | orientation error {er:.3f} rad{suffix}")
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
            next_grip = self.gripper_open
            next_holding = self.holding
            next_object = self.object_pos.copy()
            if self.step in self.pick_events:
                ev = self.pick_events[self.step]
                if ev == "grab":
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
                    QMessageBox.warning(
                        self,
                        "Collision detected",
                        "Motion stopped before contact: " + ", ".join("/".join(p) for p in pairs),
                    )
                    self.refresh()
                    return
            self.gripper_open = next_grip
            self.holding = next_holding
            self.object_pos = next_object
            self.q = candidate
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
        "QComboBox, QDoubleSpinBox { background:#243447; color:#e8f1fb; border:1px solid #4a6b8a; border-radius:3px; padding:3px; }"
    )
    win = RobotWindow()
    win.show()
    sys.exit(app.exec())


def main():
    binding = None
    for name in ("PyQt6", "PySide6"):
        try:
            __import__(f"{name}.QtCore")
            __import__(f"{name}.QtOpenGLWidgets")
            binding = name
            break
        except Exception:
            continue
    if binding is None:
        print("No usable Qt binding with QOpenGLWidget support.", file=sys.stderr)
        return
    run_qt(binding)


if __name__ == "__main__":
    main()
