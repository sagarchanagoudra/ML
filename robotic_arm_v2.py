"""
6-Axis Robotic Arm Simulator - Version 2
----------------------------------------
Prefers PyQt6 + pyqtgraph/OpenGL kinematic 3D/IK.
Falls back to matplotlib 3D if Qt/OpenGL bindings are blocked/unavailable.

Install preferred:
    python -m pip install numpy PyQt6 pyqtgraph PyOpenGL
Fallback:
    python -m pip install numpy matplotlib
"""

import sys
import numpy as np

# --------------------------- Shared kinematics ---------------------------

L1, L2, L3, L4 = 1.15, 1.55, 1.25, 0.45
LIMITS_DEG = [(-180, 180), (-90, 90), (-135, 135), (-180, 180), (-90, 90), (-180, 180)]
HOME_Q = np.radians([0.0, 25.0, -45.0, 0.0, 20.0, 0.0])
CUBE_SIZE = 0.32
PICK_POS = np.array([2.2, 1.0, 0.34], dtype=float)
PLACE_POS = np.array([-2.0, 1.8, 0.34], dtype=float)
GRIP_OPEN_GAP = 0.23
GRIP_CLOSED_GAP = 0.06
FINGER_LEN = 0.38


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
    q = np.array(q, dtype=float)
    for i, (lo, hi) in enumerate(LIMITS_DEG):
        q[i] = np.clip(q[i], np.radians(lo), np.radians(hi))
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


def jacobian(q, eps=1e-5):
    p = fk(q)[0][-1]
    J = np.zeros((3, 6), dtype=float)
    for j in range(6):
        qq = q.copy()
        qq[j] += eps
        J[:, j] = (fk(qq)[0][-1] - p) / eps
    return J


def solve_ik(target, seed, max_iters=350, tol=0.012, damping=0.08):
    q = clamp_q(seed)
    target = np.asarray(target, dtype=float)
    for _ in range(max_iters):
        err = target - fk(q)[0][-1]
        if np.linalg.norm(err) < tol:
            break
        J = jacobian(q)
        dq = J.T @ np.linalg.solve(J @ J.T + (damping ** 2) * np.eye(3), err)
        q = clamp_q(q + np.clip(dq, -0.10, 0.10))
    final_err = float(np.linalg.norm(target - fk(q)[0][-1]))
    return q, final_err


def cube_faces(center, size=CUBE_SIZE):
    x, y, z = center
    h = size / 2
    v = np.array([
        [x - h, y - h, z - h], [x + h, y - h, z - h], [x + h, y + h, z - h], [x - h, y + h, z - h],
        [x - h, y - h, z + h], [x + h, y - h, z + h], [x + h, y + h, z + h], [x - h, y + h, z + h],
    ])
    faces = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 3, 7, 4)]
    return [[v[i] for i in face] for face in faces]


# --------------------------- Qt/OpenGL backend ---------------------------

def run_qt(binding="PyQt6"):
    import pyqtgraph.opengl as gl
    if binding == "PyQt6":
        from PyQt6.QtCore import Qt, QTimer
        from PyQt6.QtWidgets import (
            QApplication, QDoubleSpinBox, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout,
            QLabel, QMainWindow, QMessageBox, QPushButton, QSlider, QVBoxLayout, QWidget,
        )
        ORIENT_H = Qt.Orientation.Horizontal
    else:
        from PySide6.QtCore import Qt, QTimer
        from PySide6.QtWidgets import (
            QApplication, QDoubleSpinBox, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout,
            QLabel, QMainWindow, QMessageBox, QPushButton, QSlider, QVBoxLayout, QWidget,
        )
        ORIENT_H = Qt.Horizontal

    def cube_mesh_data(center, size=CUBE_SIZE):
        x, y, z = center
        h = size / 2
        verts = np.array([[x-h,y-h,z-h],[x+h,y-h,z-h],[x+h,y+h,z-h],[x-h,y+h,z-h],
                          [x-h,y-h,z+h],[x+h,y-h,z+h],[x+h,y+h,z+h],[x-h,y+h,z+h]], dtype=float)
        faces = np.array([[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,4,5],[0,5,1],
                          [1,5,6],[1,6,2],[2,6,7],[2,7,3],[3,7,4],[3,4,0]], dtype=int)
        return gl.MeshData(vertexes=verts, faces=faces)

    class RobotWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("6-Axis Robotic Arm Simulator - v2 (PyQt6 + OpenGL)")
            self.resize(1500, 900)
            self.q = HOME_Q.copy(); self.gripper_open = True; self.holding = False
            self.object_pos = PICK_POS.copy(); self.path = []; self.step = 0; self.running = False; self.pick_events = {}
            self.timer = QTimer(self); self.timer.setInterval(20); self.timer.timeout.connect(self.tick)
            self._build_ui(); self._build_scene(); self.refresh()

        def _build_ui(self):
            root = QWidget(); self.setCentralWidget(root); row = QHBoxLayout(root)
            self.view = gl.GLViewWidget(); self.view.setBackgroundColor((19, 25, 35))
            self.view.setCameraPosition(distance=10, elevation=24, azimuth=42); row.addWidget(self.view, 4)
            panel = QWidget(); panel.setMinimumWidth(360); panel.setMaximumWidth(440)
            col = QVBoxLayout(panel); row.addWidget(panel, 1)
            heading = QLabel("6-AXIS ROBOT CONTROL"); heading.setStyleSheet("font-size:18px;font-weight:bold;color:#1976d2;")
            col.addWidget(heading)
            self.status = QLabel("Mode: Manual"); self.status.setStyleSheet("font-weight:bold;padding:7px;background:#e8f1fb;")
            col.addWidget(self.status)
            joint_group = QGroupBox("Manual joint control"); grid = QGridLayout(joint_group)
            self.sliders, self.value_labels = [], []
            names = ["J1 Base","J2 Shoulder","J3 Elbow","J4 Wrist roll","J5 Wrist pitch","J6 Wrist yaw"]
            for i, (name, (lo, hi)) in enumerate(zip(names, LIMITS_DEG)):
                s = QSlider(ORIENT_H); s.setRange(lo, hi); s.setValue(int(round(np.degrees(self.q[i]))))
                v = QLabel(f"{np.degrees(self.q[i]):.0f}°"); s.valueChanged.connect(lambda val, j=i: self._slider_changed(j, val))
                grid.addWidget(QLabel(name), i, 0); grid.addWidget(s, i, 1); grid.addWidget(v, i, 2)
                self.sliders.append(s); self.value_labels.append(v)
            col.addWidget(joint_group)
            ik_group = QGroupBox("Inverse kinematics - target XYZ (meters)"); form = QFormLayout(ik_group)
            self.xyz_inputs = []; tcp = fk(self.q)[0][-1]
            for axis, val in zip("XYZ", tcp):
                spin = QDoubleSpinBox(); spin.setRange(-4.0, 4.0); spin.setDecimals(2); spin.setSingleStep(0.1); spin.setValue(float(val))
                form.addRow(axis + ":", spin); self.xyz_inputs.append(spin)
            btn = QPushButton("Move to XYZ target (IK)"); btn.clicked.connect(self.move_ik); form.addRow(btn)
            col.addWidget(ik_group)
            actions = QGroupBox("Gripper and automation"); ag = QGridLayout(actions)
            for text, fn, r, c, rs, cs in [("Open gripper",self.open_grip,0,0,1,1),("Close gripper",self.close_grip,0,1,1,1),
                                           ("Pick & Place",self.pick_place,1,0,1,2),("Stop",self.stop_motion,2,0,1,1),("Reset",self.reset,2,1,1,1)]:
                b = QPushButton(text); b.clicked.connect(fn); ag.addWidget(b, r, c, rs, cs)
            col.addWidget(actions)
            info = QGroupBox("Live status"); il = QVBoxLayout(info)
            self.pos_label = QLabel(); self.ik_label = QLabel("IK: ready"); self.ik_label.setWordWrap(True)
            il.addWidget(self.pos_label); il.addWidget(self.ik_label); col.addWidget(info)
            note = QLabel("Mouse drag: orbit | wheel: zoom\nIK controls XYZ position; orientation unconstrained.\nKinematic visualization; future: MuJoCo.")
            note.setWordWrap(True); note.setStyleSheet("color:#666;font-size:10px;"); col.addWidget(note); col.addStretch()

        def _build_scene(self):
            grid = gl.GLGridItem(); grid.setSize(8, 8); grid.setSpacing(0.5, 0.5); self.view.addItem(grid)
            axis = gl.GLAxisItem(); axis.setSize(1.2, 1.2, 1.2); self.view.addItem(axis)
            base = gl.GLMeshItem(meshdata=gl.MeshData.cylinder(rows=10, cols=40, radius=[0.38, 0.38], length=0.35),
                                 smooth=True, shader="shaded", color=(0.42,0.46,0.52,1.0), drawEdges=True, edgeColor=(0.2,0.2,0.2,1))
            base.translate(0, 0, 0.175); self.view.addItem(base)
            self.arm_line = gl.GLLinePlotItem(pos=np.zeros((5,3)), color=(0.12,0.55,0.95,1), width=8, antialias=True)
            self.joint_scatter = gl.GLScatterPlotItem(pos=np.zeros((4,3)), size=14, color=(1,0.55,0.12,1), pxMode=True)
            self.finger_a = gl.GLLinePlotItem(pos=np.zeros((2,3)), color=(0.95,0.95,0.95,1), width=5, antialias=True)
            self.finger_b = gl.GLLinePlotItem(pos=np.zeros((2,3)), color=(0.95,0.95,0.95,1), width=5, antialias=True)
            self.tool_line = gl.GLLinePlotItem(pos=np.zeros((2,3)), color=(1,0.2,0.2,1), width=2, antialias=True)
            for item in [self.arm_line, self.joint_scatter, self.finger_a, self.finger_b, self.tool_line]: self.view.addItem(item)
            self.object_mesh = gl.GLMeshItem(meshdata=cube_mesh_data(self.object_pos), smooth=False, shader="shaded",
                                             color=(1,0.55,0.08,1), drawEdges=True, edgeColor=(0,0,0,1))
            self.target_mesh = gl.GLMeshItem(meshdata=cube_mesh_data(PLACE_POS), smooth=False, shader="shaded",
                                             color=(0.2,0.85,0.35,0.35), drawEdges=True, edgeColor=(0,0.3,0,0.8))
            self.view.addItem(self.object_mesh); self.view.addItem(self.target_mesh)

        def set_cube(self, mesh_item, pos): mesh_item.setMeshData(meshdata=cube_mesh_data(pos))

        def refresh(self):
            pts, R = fk(self.q); tcp = pts[-1]
            self.arm_line.setData(pos=pts); self.joint_scatter.setData(pos=pts[1:])
            gap = GRIP_OPEN_GAP if self.gripper_open else GRIP_CLOSED_GAP
            a = tcp + R @ np.array([0, gap, 0]); b = tcp + R @ np.array([0, -gap, 0])
            self.finger_a.setData(pos=np.array([a, a + R @ np.array([FINGER_LEN, 0, 0])]))
            self.finger_b.setData(pos=np.array([b, b + R @ np.array([FINGER_LEN, 0, 0])]))
            self.tool_line.setData(pos=np.array([tcp, tcp + R @ np.array([0.55, 0, 0])]))
            if self.holding:
                self.object_pos = tcp + np.array([0, 0, -CUBE_SIZE * 0.75]); self.set_cube(self.object_mesh, self.object_pos)
            self.pos_label.setText(f"TCP  X: {tcp[0]:.2f} m  Y: {tcp[1]:.2f} m  Z: {tcp[2]:.2f} m")
            for i, slider in enumerate(self.sliders):
                deg = int(round(np.degrees(self.q[i]))); self.value_labels[i].setText(f"{deg}°")
                if slider.value() != deg: slider.blockSignals(True); slider.setValue(deg); slider.blockSignals(False)

        def _slider_changed(self, idx, value_deg):
            if self.running: return
            self.q[idx] = np.radians(float(value_deg)); self.status.setText("Mode: Manual"); self.refresh()
        def open_grip(self):
            if self.running: return
            self.gripper_open = True; self.holding = False; self.status.setText("Mode: Manual"); self.refresh()
        def close_grip(self):
            if self.running: return
            self.gripper_open = False; self.status.setText("Mode: Manual"); self.refresh()
        def _animate_to(self, target_q, label):
            start = self.q.copy(); target_q = clamp_q(target_q); delta = (target_q - start + np.pi) % (2*np.pi) - np.pi
            frames = max(30, int(np.max(np.abs(np.degrees(delta))) / 2.0))
            self.path = [start + delta * t for t in np.linspace(0, 1, frames)]; self.step = 0; self.running = True; self.pick_events = {}
            self.status.setText(f"Mode: {label}"); self.timer.start()
        def move_ik(self):
            if self.running: return
            target = np.array([s.value() for s in self.xyz_inputs], dtype=float); q_sol, err = solve_ik(target, self.q)
            self.ik_label.setText(f"IK final position error: {err:.3f} m")
            if err > 0.12: QMessageBox.warning(self, "IK target", "Target may be unreachable or difficult.")
            self._animate_to(q_sol, "Moving to IK target")
        def pick_place(self):
            self.stop_motion(); self.gripper_open = True; self.holding = False; self.object_pos = PICK_POS.copy(); self.set_cube(self.object_mesh, self.object_pos)
            waypoints = [PICK_POS+[0,0,1], PICK_POS+[0,0,.05], PICK_POS+[0,0,.05], PICK_POS+[0,0,1],
                         PLACE_POS+[0,0,1], PLACE_POS+[0,0,.05], PLACE_POS+[0,0,.05], PLACE_POS+[0,0,1], HOME_Q.copy()]
            path, phase_ends, seed, max_err = [], [], self.q.copy(), 0.0
            for i, wp in enumerate(waypoints):
                q_wp, err = (clamp_q(wp), 0.0) if i == len(waypoints)-1 else solve_ik(wp, seed)
                max_err = max(max_err, err); delta = (q_wp-seed+np.pi)%(2*np.pi)-np.pi; n = max(28, int(np.max(np.abs(np.degrees(delta)))/2))
                for t in np.linspace(0,1,n): path.append(seed + delta*t)
                phase_ends.append(len(path)-1); seed = q_wp
            self.path, self.step, self.running = path, 0, True; self.pick_events = {phase_ends[2]: "grab", phase_ends[6]: "release"}
            self.ik_label.setText(f"Pick&Place IK max error: {max_err:.3f} m"); self.status.setText("Mode: Automatic pick & place"); self.timer.start()
        def tick(self):
            if not self.running: return
            if self.step >= len(self.path):
                self.timer.stop(); self.running = False; self.gripper_open = True; self.holding = False; self.status.setText("Mode: Sequence complete"); self.refresh(); return
            if self.step in self.pick_events:
                ev = self.pick_events[self.step]
                if ev == "grab": self.gripper_open, self.holding = False, True
                else: self.holding, self.gripper_open = False, True; self.object_pos = PLACE_POS.copy(); self.set_cube(self.object_mesh, self.object_pos)
            self.q = clamp_q(self.path[self.step]); self.step += 1; self.refresh()
        def stop_motion(self):
            self.timer.stop(); self.running = False; self.path = []; self.pick_events = {}; self.status.setText("Mode: Stopped / manual"); self.refresh()
        def reset(self):
            self.stop_motion(); self.q = HOME_Q.copy(); self.gripper_open = True; self.holding = False; self.object_pos = PICK_POS.copy()
            self.set_cube(self.object_mesh, self.object_pos); self.ik_label.setText("IK: reset"); self.status.setText("Mode: Manual"); self.refresh()

    app = QApplication(sys.argv); app.setStyle("Fusion"); win = RobotWindow(); win.show(); sys.exit(app.exec())


# --------------------------- Matplotlib fallback ---------------------------

def run_matplotlib(reason):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider, Button, TextBox
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    class App:
        def __init__(self):
            self.q = HOME_Q.copy(); self.gripper_open = True; self.holding = False; self.object_pos = PICK_POS.copy()
            self.running = False; self.path = []; self.step = 0; self.pick_events = {}
            self.fig = plt.figure(figsize=(14, 8.5)); self.fig.canvas.manager.set_window_title("6-Axis Robotic Arm v2 (matplotlib fallback)")
            self.ax = self.fig.add_axes([0.04, 0.16, 0.58, 0.78], projection="3d"); self.timer = self.fig.canvas.new_timer(interval=35); self.timer.add_callback(self.tick)
            self._scene(); self._ui(); self.refresh()
            self.status.set_text("Mode: FALLBACK"); self.ik_text.set_text(f"Qt/OpenGL unavailable:\n{reason}\nUsing matplotlib fallback.")

        def _scene(self):
            ax = self.ax; ax.set_title("6-Axis Robotic Arm v2 - Fallback"); ax.set_xlim(-4,4); ax.set_ylim(-4,4); ax.set_zlim(0,5)
            ax.set_box_aspect((1,1,0.75)); ax.view_init(elev=24, azim=-55); ax.grid(True)
            gx, gy = np.meshgrid(np.linspace(-4,4,2), np.linspace(-4,4,2)); ax.plot_surface(gx,gy,np.zeros_like(gx),alpha=0.08,color='gray')
            th, zz = np.meshgrid(np.linspace(0,2*np.pi,40), np.linspace(0,0.35,2))
            ax.plot_surface(0.38*np.cos(th), 0.38*np.sin(th), zz, color='dimgray', alpha=0.9)
            self.obj = Poly3DCollection(cube_faces(self.object_pos), facecolors='orange', edgecolors='black'); self.tgt = Poly3DCollection(cube_faces(PLACE_POS), facecolors='limegreen', edgecolors='black', alpha=0.35)
            ax.add_collection3d(self.obj); ax.add_collection3d(self.tgt)
            self.arm, = ax.plot([],[],[],'-o',linewidth=8,markersize=8,color='#2878B5'); self.f1, = ax.plot([],[],[],color='k',linewidth=4); self.f2, = ax.plot([],[],[],color='k',linewidth=4)
            self.status = self.fig.text(0.66,0.96,'',fontsize=11,weight='bold'); self.info = self.fig.text(0.66,0.90,'',fontsize=9,family='monospace',va='top'); self.ik_text = self.fig.text(0.66,0.32,'',fontsize=8,va='top',wrap=True)

        def _ui(self):
            self.sliders = []; specs = [("J1",-180,180),("J2",-90,90),("J3",-135,135),("J4",-180,180),("J5",-90,90),("J6",-180,180)]
            for i,(n,lo,hi) in enumerate(specs):
                ax = self.fig.add_axes([0.67,0.84-i*0.055,0.28,0.022]); s = Slider(ax,n,lo,hi,valinit=np.degrees(self.q[i]),valstep=1); s.on_changed(self._slider); self.sliders.append(s)
            self.xyz = []; tcp = fk(self.q)[0][-1]
            for i,(a,v) in enumerate(zip('XYZ',tcp)): self.xyz.append(TextBox(self.fig.add_axes([0.69+i*0.095,0.44,0.075,0.035]), a+' ', initial=f'{v:.2f}'))
            for label, rect, cb in [('MOVE IK',[0.67,0.38,0.09,0.04],self.move_ik),('OPEN',[0.77,0.38,0.08,0.04],self.open),('CLOSE',[0.86,0.38,0.08,0.04],self.close),
                                    ('PICK&PLACE',[0.67,0.32,0.12,0.04],self.pick_place),('STOP',[0.80,0.32,0.07,0.04],self.stop),('RESET',[0.88,0.32,0.06,0.04],self.reset)]:
                b = Button(self.fig.add_axes(rect), label); b.on_clicked(cb)

        def set_cube(self, pos): self.obj.set_verts(cube_faces(pos))
        def sync(self):
            for s,v in zip(self.sliders,np.degrees(self.q)): s.eventson=False; s.set_val(float(v)); s.eventson=True
        def refresh(self):
            pts,R=fk(self.q); self.arm.set_data(pts[:,0],pts[:,1]); self.arm.set_3d_properties(pts[:,2]); tcp=pts[-1]
            gap = GRIP_OPEN_GAP if self.gripper_open else GRIP_CLOSED_GAP
            a=tcp+R@np.array([0,gap,0]); b=tcp+R@np.array([0,-gap,0]); ae=a+R@np.array([FINGER_LEN,0,0]); be=b+R@np.array([FINGER_LEN,0,0])
            self.f1.set_data([a[0],ae[0]],[a[1],ae[1]]); self.f1.set_3d_properties([a[2],ae[2]]); self.f2.set_data([b[0],be[0]],[b[1],be[1]]); self.f2.set_3d_properties([b[2],be[2]])
            if self.holding: self.object_pos=tcp+np.array([0,0,-CUBE_SIZE*0.75]); self.set_cube(self.object_pos)
            self.info.set_text(f"TCP {tcp[0]:+.2f},{tcp[1]:+.2f},{tcp[2]:+.2f}\n" + " ".join(f"J{i+1}:{np.degrees(v):.0f}" for i,v in enumerate(self.q)))
            self.fig.canvas.draw_idle()
        def _slider(self,_):
            if self.running: return
            self.q = clamp_q(np.radians([s.val for s in self.sliders])); self.status.set_text('Mode: MANUAL'); self.refresh()
        def open(self,_=None):
            if self.running: return
            self.gripper_open=True; self.holding=False; self.refresh()
        def close(self,_=None):
            if self.running: return
            self.gripper_open=False; self.refresh()
        def move_ik(self,_=None):
            if self.running: return
            try: target=np.array([float(t.text) for t in self.xyz],dtype=float)
            except Exception as e: self.ik_text.set_text(f'IK input error: {e}'); self.refresh(); return
            q,err=solve_ik(target,self.q); self.ik_text.set_text(f'IK error: {err:.3f} m'); self._animate(q,'IK')
        def _animate(self,target,label):
            start=self.q.copy(); target=clamp_q(target); d=(target-start+np.pi)%(2*np.pi)-np.pi; n=max(30,int(np.max(np.abs(np.degrees(d)))/2))
            self.path=[start+d*t for t in np.linspace(0,1,n)]; self.step=0; self.running=True; self.pick_events={}; self.status.set_text(f'Mode: {label}'); self.timer.start()
        def pick_place(self,_=None):
            self.stop(); self.gripper_open=True; self.holding=False; self.object_pos=PICK_POS.copy(); self.set_cube(self.object_pos)
            wps=[PICK_POS+[0,0,1],PICK_POS+[0,0,.05],PICK_POS+[0,0,.05],PICK_POS+[0,0,1],PLACE_POS+[0,0,1],PLACE_POS+[0,0,.05],PLACE_POS+[0,0,.05],PLACE_POS+[0,0,1],HOME_Q.copy()]
            path,ends,seed=[],[],self.q.copy()
            for i,wp in enumerate(wps):
                qwp,err=(clamp_q(wp),0) if i==len(wps)-1 else solve_ik(wp,seed); d=(qwp-seed+np.pi)%(2*np.pi)-np.pi; n=max(28,int(np.max(np.abs(np.degrees(d)))/2))
                for t in np.linspace(0,1,n): path.append(seed+d*t)
                ends.append(len(path)-1); seed=qwp
            self.path=path; self.step=0; self.running=True; self.pick_events={ends[2]:'grab',ends[6]:'release'}; self.status.set_text('Mode: PICK&PLACE'); self.timer.start()
        def tick(self):
            if not self.running: return
            if self.step>=len(self.path): self.running=False; self.timer.stop(); self.gripper_open=True; self.holding=False; self.status.set_text('Mode: COMPLETE'); self.sync(); self.refresh(); return
            if self.step in self.pick_events:
                ev=self.pick_events[self.step]
                if ev=='grab': self.gripper_open=False; self.holding=True
                else: self.holding=False; self.gripper_open=True; self.object_pos=PLACE_POS.copy(); self.set_cube(self.object_pos)
            self.q=clamp_q(self.path[self.step]); self.step+=1; self.sync(); self.refresh()
        def stop(self,_=None): self.running=False; self.timer.stop(); self.path=[]; self.pick_events={}; self.status.set_text('Mode: STOPPED'); self.sync(); self.refresh()
        def reset(self,_=None): self.stop(); self.q=HOME_Q.copy(); self.gripper_open=True; self.holding=False; self.object_pos=PICK_POS.copy(); self.set_cube(self.object_pos); self.sync(); self.refresh()

    App(); plt.show()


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
        print(f"Qt/OpenGL backend unavailable, using matplotlib fallback: {reason}", file=sys.stderr)
        run_matplotlib(reason)
        return
    os.environ["PYQTGRAPH_QT_LIB"] = binding
    try:
        import pyqtgraph.opengl  # noqa: F401
    except Exception as e:
        print(f"Qt/OpenGL backend unavailable, using matplotlib fallback: {e}", file=sys.stderr)
        run_matplotlib(str(e))
        return
    run_qt(binding)


if __name__ == "__main__":
    main()
