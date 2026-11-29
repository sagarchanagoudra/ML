"""
6-Axis Robotic Arm Simulator
----------------------------
Interactive 3D simulation with:
- Six joint sliders (J1-J6)
- Open/close gripper
- Automatic pick-and-place using inverse kinematics
- Pause/resume, speed control, reset and stop controls

Install:
    python -m pip install numpy matplotlib

Run:
    python robotic_arm_6axis.py
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


# --------------------------- Robot geometry ---------------------------

L1 = 1.15   # shoulder height
L2 = 1.55   # upper arm
L3 = 1.25   # forearm
L4 = 0.45   # wrist/tool length
BASE_RADIUS = 0.38
FINGER_LENGTH = 0.38
TCP_OFFSET = FINGER_LENGTH * 0.75
GRIP_GAP_OPEN = 0.32
GRIP_GAP_CLOSED = 0.17
PICK_LIFT = 0.9
BASE_TIMER_INTERVAL = 35
MOTION_FRAMES = 28
GRIP_FRAMES = 12

# Joint angles in degrees: base, shoulder, elbow, wrist roll, wrist pitch, wrist yaw
INITIAL_ANGLES = np.array([0.0, 25.0, -45.0, 0.0, 20.0, 0.0])
JOINT_LIMITS = np.array([180.0, 90.0, 135.0, 180.0, 90.0, 180.0])


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def point_after(p, R, local_vector):
    return p + R @ np.asarray(local_vector, dtype=float)


def robot_pose(angles, gripper_open=True):
    """Return joint positions, tool orientation, finger endpoints and TCP."""
    q = np.radians(angles)
    p0 = np.array([0.0, 0.0, 0.0])
    p1 = np.array([0.0, 0.0, L1])

    # J1: rotate the complete arm around the vertical base axis.
    R = rot_z(q[0])

    # J2: shoulder pitch.
    R = R @ rot_y(q[1])
    p2 = point_after(p1, R, [L2, 0, 0])

    # J3: elbow pitch.
    R = R @ rot_y(q[2])
    p3 = point_after(p2, R, [L3, 0, 0])

    # J4-J6: wrist roll, pitch and yaw.
    R = R @ rot_x(q[3]) @ rot_y(q[4]) @ rot_z(q[5])
    p4 = point_after(p3, R, [L4, 0, 0])

    # Gripper fingers extend forward along local X and spread along local Y.
    gap = GRIP_GAP_OPEN if gripper_open else GRIP_GAP_CLOSED
    f1_start = p4 + R @ np.array([0, gap, 0])
    f2_start = p4 + R @ np.array([0, -gap, 0])
    f1_end = f1_start + R @ np.array([FINGER_LENGTH, 0, 0])
    f2_end = f2_start + R @ np.array([FINGER_LENGTH, 0, 0])
    tcp = p4 + R @ np.array([TCP_OFFSET, 0, 0])

    return [p0, p1, p2, p3, p4], R, (f1_start, f1_end, f2_start, f2_end), tcp


def solve_ik(target_tcp, seed_angles=None):
    """Find joint angles that place the TCP at target_tcp with a level tool."""
    target = np.asarray(target_tcp, dtype=float)
    j1 = np.degrees(np.arctan2(target[1], target[0]))
    radial = np.hypot(target[0], target[1]) - TCP_OFFSET
    x = radial - L4
    z = target[2] - L1
    distance = np.hypot(x, z)

    if distance > L2 + L3 or distance < abs(L2 - L3):
        raise ValueError("Target is outside the reachable workspace")

    elbow = np.arccos(np.clip(
        (distance ** 2 - L2 ** 2 - L3 ** 2) / (2 * L2 * L3), -1.0, 1.0
    ))
    seed = INITIAL_ANGLES if seed_angles is None else np.asarray(seed_angles, dtype=float)

    candidates = []
    for delta in (elbow, -elbow):
        shoulder = np.arctan2(z, x) - np.arctan2(
            L3 * np.sin(delta), L2 + L3 * np.cos(delta)
        )
        q = np.array([
            j1,
            -np.degrees(shoulder),
            -np.degrees(delta),
            0.0,
            np.degrees(shoulder + delta),
            0.0,
        ])
        violation = np.sum(np.maximum(np.abs(q) - JOINT_LIMITS, 0.0) ** 2)
        travel = np.sum(((q - seed) / JOINT_LIMITS) ** 2)
        candidates.append((violation, travel, q))

    return min(candidates, key=lambda item: (item[0], item[1]))[2]


# ------------------------------ Scene ---------------------------------

fig = plt.figure(figsize=(13, 8))
fig.canvas.manager.set_window_title("6-Axis Robotic Arm Simulator")
ax = fig.add_axes([0.05, 0.20, 0.58, 0.74], projection="3d")
ax.set_title("6-Axis Industrial Robotic Arm", pad=18, fontsize=15)
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.set_xlim(-4.0, 4.0)
ax.set_ylim(-4.0, 4.0)
ax.set_zlim(0, 5.0)
ax.set_box_aspect((1, 1, 0.75))
ax.view_init(elev=25, azim=-55)
ax.grid(True)

# Ground plane
gx = np.linspace(-4, 4, 2)
gy = np.linspace(-4, 4, 2)
GX, GY = np.meshgrid(gx, gy)
ax.plot_surface(GX, GY, np.zeros_like(GX), alpha=0.08, color="gray")

# Base cylinder approximation
theta = np.linspace(0, 2 * np.pi, 40)
z_base = np.linspace(0, 0.35, 2)
TH, ZZ = np.meshgrid(theta, z_base)
XX = BASE_RADIUS * np.cos(TH)
YY = BASE_RADIUS * np.sin(TH)
ax.plot_surface(XX, YY, ZZ, color="dimgray", alpha=0.9)

# Work table and target objects
table_x, table_y, table_z = 2.2, 1.0, 0.18
cube_size = 0.32
object_position = np.array([2.2, 1.0, table_z + cube_size / 2])
target_position = np.array([-2.0, 1.8, table_z + cube_size / 2])


def cube_faces(center, size):
    x, y, z = center
    h = size / 2
    v = np.array([
        [x-h, y-h, z-h], [x+h, y-h, z-h],
        [x+h, y+h, z-h], [x-h, y+h, z-h],
        [x-h, y-h, z+h], [x+h, y-h, z+h],
        [x+h, y+h, z+h], [x-h, y+h, z+h],
    ])
    return [
        [v[i] for i in face] for face in
        [(0,1,2,3), (4,5,6,7), (0,1,5,4),
         (2,3,7,6), (1,2,6,5), (0,3,7,4)]
    ]


object_artist = Poly3DCollection(
    cube_faces(object_position, cube_size),
    facecolors="orange", edgecolors="black", linewidths=0.8
)
ax.add_collection3d(object_artist)

target_artist = Poly3DCollection(
    cube_faces(target_position, cube_size),
    facecolors="limegreen", edgecolors="black", linewidths=0.8, alpha=0.35
)
ax.add_collection3d(target_artist)
ax.text(*target_position, "  TARGET", color="green", fontsize=9)

# Robot artists, updated in redraw()
arm_line, = ax.plot([], [], [], "-o", linewidth=9, markersize=10,
                    color="#2878B5", markeredgecolor="black")
joint_line, = ax.plot([], [], [], "o", markersize=7, color="#F28E2B")
finger1_line, = ax.plot([], [], [], color="black", linewidth=4)
finger2_line, = ax.plot([], [], [], color="black", linewidth=4)
tool_line, = ax.plot([], [], [], color="crimson", linewidth=2, linestyle="--")
status_text = fig.text(0.68, 0.96, "Mode: MANUAL", fontsize=11, weight="bold")
phase_text = fig.text(0.68, 0.93, "", fontsize=9, color="#555555")
angle_text = fig.text(0.68, 0.90, "", fontsize=9, family="monospace")
help_text = fig.text(
    0.68, 0.75,
    "Manual control:\n"
    "  Sliders or keys: Q/A J1, W/S J2, E/D J3, R/F J4, T/G J5, Y/H J6\n"
    "  O=open gripper, C=close, Space=toggle gripper\n"
    "  P=PICK&PLACE demo, X=pause/resume, Z=reset",
    fontsize=8, va="top"
)

# ---------------------------- State -----------------------------------

angles = INITIAL_ANGLES.copy()
gripper_open = True
held_object = False
auto_running = False
auto_paused = False
auto_step = 0
auto_frames = []
auto_speed = 1.0
auto_tick_credit = 0.0
animation_timer = fig.canvas.new_timer(interval=BASE_TIMER_INTERVAL)
object_current = object_position.copy()


def set_cube_position(pos):
    global object_current
    object_current = np.asarray(pos, dtype=float).copy()
    object_artist.set_verts(cube_faces(object_current, cube_size))


def redraw():
    points, R, fingers, tcp = robot_pose(angles, gripper_open)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]
    arm_line.set_data(xs, ys)
    arm_line.set_3d_properties(zs)
    joint_line.set_data(xs[1:], ys[1:])
    joint_line.set_3d_properties(zs[1:])

    f1s, f1e, f2s, f2e = fingers
    finger1_line.set_data([f1s[0], f1e[0]], [f1s[1], f1e[1]])
    finger1_line.set_3d_properties([f1s[2], f1e[2]])
    finger2_line.set_data([f2s[0], f2e[0]], [f2s[1], f2e[1]])
    finger2_line.set_3d_properties([f2s[2], f2e[2]])

    tool_line.set_data([points[3][0], points[4][0]],
                       [points[3][1], points[4][1]])
    tool_line.set_3d_properties([points[3][2], points[4][2]])

    if held_object:
        set_cube_position(tcp)

    angle_text.set_text(
        "J1 Base      %6.1f°\nJ2 Shoulder  %6.1f°\nJ3 Elbow     %6.1f°\n"
        "J4 Wrist roll%6.1f°\nJ5 Wrist pitch%5.1f°\nJ6 Wrist yaw %6.1f°\n"
        "Gripper: " % tuple(angles) + ("OPEN" if gripper_open else "CLOSED")
    )
    fig.canvas.draw_idle()


def on_slider(_):
    global angles
    if auto_running:
        return
    angles = np.array([s.val for s in sliders], dtype=float)
    status_text.set_text("Mode: MANUAL")
    phase_text.set_text("Slider control active")
    redraw()


KEY_JOINTS = {
    "q": (0, 5.0), "a": (0, -5.0),
    "w": (1, 5.0), "s": (1, -5.0),
    "e": (2, 5.0), "d": (2, -5.0),
    "r": (3, 5.0), "f": (3, -5.0),
    "t": (4, 5.0), "g": (4, -5.0),
    "y": (5, 5.0), "h": (5, -5.0),
}


def on_key(event):
    global gripper_open
    key = (event.key or "").lower()
    if not key:
        return

    if key in KEY_JOINTS:
        if auto_running:
            return
        idx, delta = KEY_JOINTS[key]
        lo, hi = slider_specs[idx][1], slider_specs[idx][2]
        new_angles = angles.copy()
        new_angles[idx] = np.clip(new_angles[idx] + delta, lo, hi)
        set_angles(new_angles, update_status=True)
        phase_text.set_text("Keyboard joint control active")
        return

    if key == "o":
        if not auto_running:
            gripper_open = True
            status_text.set_text("Mode: MANUAL")
            phase_text.set_text("Gripper opened")
            redraw()
        return
    if key == "c":
        if not auto_running:
            gripper_open = False
            status_text.set_text("Mode: MANUAL")
            phase_text.set_text("Gripper closed")
            redraw()
        return
    if key == " ":
        if not auto_running:
            gripper_open = not gripper_open
            status_text.set_text("Mode: MANUAL")
            phase_text.set_text("Gripper toggled")
            redraw()
        return
    if key == "p":
        pick_place(None)
        return
    if key == "x":
        toggle_pause(None)
        return
    if key == "z":
        reset(None)


slider_axes = []
sliders = []
slider_specs = [
    ("J1 Base", -180, 180),
    ("J2 Shoulder", -90, 90),
    ("J3 Elbow", -135, 135),
    ("J4 Wrist roll", -180, 180),
    ("J5 Wrist pitch", -90, 90),
    ("J6 Wrist yaw", -180, 180),
]
for i, (label, lo, hi) in enumerate(slider_specs):
    sax = fig.add_axes([0.70, 0.65 - i * 0.065, 0.25, 0.025])
    slider_axes.append(sax)
    s = Slider(sax, label, lo, hi, valinit=angles[i], valstep=1)
    s.on_changed(on_slider)
    sliders.append(s)

speed_ax = fig.add_axes([0.70, 0.26, 0.25, 0.025])
speed_slider = Slider(speed_ax, "Auto speed", 0.25, 4.0,
                      valinit=1.0, valstep=0.25)


def set_angles(values, update_status=False):
    global angles
    angles = np.asarray(values, dtype=float).copy()
    for s, v in zip(sliders, angles):
        s.eventson = False
        s.set_val(float(v))
        s.eventson = True
    if update_status:
        status_text.set_text("Mode: MANUAL")
    redraw()


def open_gripper(_):
    global gripper_open
    if not auto_running:
        gripper_open = True
        status_text.set_text("Mode: MANUAL")
        phase_text.set_text("Gripper opened")
        redraw()


def close_gripper(_):
    global gripper_open
    if not auto_running:
        gripper_open = False
        status_text.set_text("Mode: MANUAL")
        phase_text.set_text("Gripper closed")
        redraw()


def reset(_):
    global held_object, gripper_open
    stop_auto()
    held_object = False
    gripper_open = True
    set_cube_position(object_position)
    set_angles(INITIAL_ANGLES)
    pause_button.label.set_text("PAUSE")
    status_text.set_text("Mode: MANUAL")
    phase_text.set_text("Reset to initial state")
    redraw()


def stop_auto():
    global auto_running, auto_paused
    auto_running = False
    auto_paused = False
    animation_timer.stop()


def toggle_pause(_):
    global auto_paused
    if not auto_running:
        return
    auto_paused = not auto_paused
    pause_button.label.set_text("RESUME" if auto_paused else "PAUSE")
    status_text.set_text("Mode: PAUSED" if auto_paused
                         else "Mode: AUTOMATIC PICK & PLACE")
    redraw()


def change_speed(val):
    global auto_speed
    auto_speed = float(val)


def interpolate_pose(start, end, frames=35):
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    # Shortest angular route for revolute joints.
    delta = (end - start + 180) % 360 - 180
    return [start + delta * t for t in np.linspace(0, 1, frames)]


def build_auto_frames():
    pick = object_position.copy()
    place = target_position.copy()
    above_pick = pick + np.array([0.0, 0.0, PICK_LIFT])
    above_place = place + np.array([0.0, 0.0, PICK_LIFT])

    pick_pose = solve_ik(pick, angles)
    above_pick_pose = solve_ik(above_pick, pick_pose)
    place_pose = solve_ik(place, above_pick_pose)
    above_place_pose = solve_ik(above_place, place_pose)

    phases = [
        ("Moving above object", above_pick_pose, MOTION_FRAMES, True, False, None),
        ("Lowering to object", pick_pose, MOTION_FRAMES, True, False, None),
        ("Closing gripper", pick_pose, GRIP_FRAMES, False, True, "attach"),
        ("Lifting object", above_pick_pose, MOTION_FRAMES, False, True, None),
        ("Moving to target", above_place_pose, MOTION_FRAMES, False, True, None),
        ("Lowering to target", place_pose, MOTION_FRAMES, False, True, None),
        ("Releasing object", place_pose, GRIP_FRAMES, True, False, "place"),
        ("Retreating", above_place_pose, MOTION_FRAMES, True, False, None),
        ("Returning home", INITIAL_ANGLES, MOTION_FRAMES, True, False, None),
    ]

    frames = []
    start = angles.copy()
    for label, end, count, grip, held, event in phases:
        for i, pose in enumerate(interpolate_pose(start, end, count)):
            frames.append((pose, label, grip, held, event if i == 0 else None))
        start = end
    return frames


def pick_place(_):
    global auto_running, auto_paused, auto_frames, auto_step
    global held_object, gripper_open, auto_tick_credit
    stop_auto()
    held_object = False
    gripper_open = True
    set_cube_position(object_position)
    try:
        auto_frames = build_auto_frames()
    except Exception as exc:
        status_text.set_text("Mode: MANUAL (IK error)")
        phase_text.set_text(str(exc))
        redraw()
        return
    auto_step = 0
    auto_tick_credit = 0.0
    auto_running = True
    auto_paused = False
    status_text.set_text("Mode: AUTOMATIC PICK & PLACE")
    phase_text.set_text("Starting pick-and-place")
    pause_button.label.set_text("PAUSE")
    animation_timer.start()
    redraw()


def advance_auto():
    global auto_step, held_object, gripper_open, auto_running, angles
    if auto_step >= len(auto_frames):
        stop_auto()
        status_text.set_text("Mode: COMPLETE — return to MANUAL")
        phase_text.set_text("Pick-and-place finished")
        redraw()
        return

    pose, label, grip, held, event = auto_frames[auto_step]
    gripper_open = grip
    held_object = held
    if event == "place":
        set_cube_position(target_position)
    angles = pose
    for s, v in zip(sliders, angles):
        s.eventson = False
        s.drawon = False
        s.set_val(float(v))
        s.drawon = True
        s.eventson = True
    phase_text.set_text("%s  [%d/%d]" % (label, auto_step + 1, len(auto_frames)))
    auto_step += 1
    redraw()


def animation_tick():
    global auto_tick_credit
    if not auto_running or auto_paused:
        return
    auto_tick_credit += auto_speed
    while auto_tick_credit >= 1.0 and auto_running:
        auto_tick_credit -= 1.0
        advance_auto()


animation_timer.add_callback(animation_tick)
speed_slider.on_changed(change_speed)
fig.canvas.mpl_connect("key_press_event", on_key)

# Buttons
button_specs = [
    ("OPEN", [0.70, 0.17, 0.08, 0.045], open_gripper),
    ("CLOSE", [0.79, 0.17, 0.08, 0.045], close_gripper),
    ("PAUSE", [0.88, 0.17, 0.08, 0.045], toggle_pause),
    ("PICK & PLACE", [0.70, 0.10, 0.12, 0.045], pick_place),
    ("RESET", [0.84, 0.10, 0.08, 0.045], reset),
]
buttons = {}
for label, rect, callback in button_specs:
    bax = fig.add_axes(rect)
    btn = Button(bax, label)
    btn.on_clicked(callback)
    buttons[label] = btn
pause_button = buttons["PAUSE"]

redraw()
plt.show()
