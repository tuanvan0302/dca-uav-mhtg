"""Main window of the demo app (layout of the approved mockup)."""
import numpy as np
from PySide6.QtCore import QElapsedTimer, QEvent, QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QApplication, QBoxLayout, QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFrame,
                               QHBoxLayout, QLabel, QMainWindow, QMenu, QMessageBox, QProgressBar, QPushButton,
                               QSizePolicy, QToolButton, QVBoxLayout, QWidget, QWidgetAction)
from pyvistaqt import QtInteractor

from demoapp.config import (CEM_COLOR, COBALT, INK, METHODS, MUTED, RED, SENSORS, VIDEO_DIR, WORLD_MODELS,
                            planner_options)
from demoapp.runner import RunController
from demoapp.scene3d import DEFAULT_LAYERS, LAYERS, SceneView, get_camera, set_camera
from demoapp.scenes import (DEFAULT_LEVEL, DEFAULT_TYPE, LEVEL_TIPS, SCENE_TYPES, levels_for, load_scene, new_scene,
                            scene_title, type_and_level)
from demoapp.strip import ClearanceStrip
from uavnav.scenes.io import save_scene

STEP = 0.25                     # step back / forward (s)
SPEEDS = ((0.25, "¼×"), (0.5, "½×"), (1.0, "1×"), (2.0, "2×"))
CAMERAS = (("iso", "Iso", "1"), ("top", "Top", "2"), ("side", "Side", "3"), ("chase", "Chase", "4"))
STAGE_STACK_WIDTH = 980         # stack the three views vertically below this width
SHORTCUTS = (("Space", "Play / pause all"), ("← →", "Step 0.25 s"), ("Home", "Back to 0 s"),
             ("1 2 3 4", "Camera: Iso, Top, Side, Chase"), ("L", "Link cameras"), ("R", "Reset view"),
             ("Q W E", "Replay DCA, WM, DCA + WM alone"), ("Esc", "Leave replay / enlarged view"),
             ("Drag", "Orbit"), ("Shift + drag", "Pan"), ("Wheel", "Zoom"))

CHIP_STYLE = {
    "idle": ("#eef1f5", MUTED), "running": ("#fff4dc", "#8a5a00"), "flying": ("#e8eefc", COBALT),
    "hit": ("#fde8e8", RED), "goal": ("#e3f4e6", "#1d6b30"), "timeout": ("#fff1dc", "#8a5a00"),
    "error": ("#fde8e8", RED), "ready": ("#eef1f5", INK),
}

QSS = f"""
QMainWindow, #root {{ background: #eef1f5; }}
QWidget {{ font-family: "Segoe UI"; font-size: 13px; color: {INK}; }}
#topbar, #viewbar, #dock {{ background: #ffffff; border: 1px solid #dfe4ea; border-radius: 10px; }}
#panel {{ background: #ffffff; border: 1px solid #dfe4ea; border-radius: 10px; }}
#panel[solo="true"] {{ border: 2px solid #9aa6b5; }}
#appTitle {{ font-size: 15px; font-weight: 600; }}
#muted, QLabel[muted="true"] {{ color: {MUTED}; }}
#sceneChip {{ background: #f3f5f8; border: 1px solid #dfe4ea; border-radius: 8px; }}
#sceneName {{ font-weight: 600; }}
QPushButton, QToolButton {{ background: #ffffff; border: 1px solid #cfd6de; border-radius: 7px; padding: 5px 11px; }}
QPushButton:hover, QToolButton:hover {{ background: #f3f6fa; border-color: #b9c3cf; }}
QPushButton:disabled, QToolButton:disabled {{ color: #a3acb8; background: #f6f7f9; }}
QPushButton:checked, QToolButton:checked {{ background: #e8eefc; border-color: {COBALT}; color: {COBALT}; }}
QToolButton::menu-indicator {{ image: none; width: 0; }}
#primary {{ background: {COBALT}; border: 1px solid {COBALT}; color: #ffffff; font-weight: 600; padding: 6px 16px; }}
#primary:hover {{ background: #0f36c4; }}
#primary:disabled {{ background: #8fa3ec; border-color: #8fa3ec; color: #f2f5ff; }}
#seg QToolButton {{ border-radius: 0; margin: 0; padding: 5px 12px; }}
#seg QToolButton[first="true"] {{ border-top-left-radius: 7px; border-bottom-left-radius: 7px; }}
#seg QToolButton[last="true"] {{ border-top-right-radius: 7px; border-bottom-right-radius: 7px; }}
#play {{ background: {COBALT}; border: none; border-radius: 21px; color: white; font-size: 17px; padding: 0; }}
#play:hover {{ background: #0f36c4; }}
#iconBtn {{ padding: 3px 7px; border-radius: 6px; font-size: 13px; }}
#rec:checked {{ background: #fde8e8; border-color: {RED}; color: {RED}; }}
#clock {{ font-family: "Consolas"; font-size: 14px; font-weight: 600; }}
#metricTitle {{ color: {MUTED}; font-size: 11px; }}
#metricValue {{ font-family: "Consolas"; font-size: 13px; font-weight: 600; }}
QComboBox {{ background: #ffffff; border: 1px solid #cfd6de; border-radius: 7px; padding: 4px 8px; min-width: 96px; }}
QProgressBar {{ background: #eef1f5; border: none; border-radius: 2px; }}
QMenu {{ background: #ffffff; border: 1px solid #dfe4ea; border-radius: 8px; padding: 6px; }}
QMenu::item {{ padding: 6px 14px; border-radius: 5px; }}
QMenu::item:selected {{ background: #eef2fb; }}
QCheckBox {{ spacing: 8px; }}
"""


# ------------------------------------------------------------------ small widgets
def legend_icon(key, size=26):
    """Legend glyph of a layer, drawn like the 3D view draws it."""
    pm = QPixmap(size * 2, size); pm.fill(Qt.transparent)
    p = QPainter(pm); p.setRenderHint(QPainter.Antialiasing)
    w, h = size * 2, size
    if key == "path":
        p.setPen(QPen(QColor(METHODS[2].color), 3)); p.drawLine(4, h - 7, w - 4, 7)
    elif key == "plan":
        p.setPen(QPen(QColor(METHODS[0].color), 2)); p.drawLine(4, h / 2, w - 4, h / 2)
        p.setBrush(QColor(METHODS[0].color))
        for x in range(10, w - 4, 9):
            p.drawEllipse(QPointF(x, h / 2), 2.2, 2.2)
    elif key == "cem":
        p.setPen(Qt.NoPen); p.setBrush(QColor(CEM_COLOR))
        for x in range(8, w - 4, 10):
            p.drawEllipse(QPointF(x, h / 2), 3, 3)
    elif key == "tube":
        path = QPainterPath(QPointF(6, h / 2 - 3))
        path.lineTo(w - 6, 3); path.lineTo(w - 6, h - 3); path.lineTo(6, h / 2 + 3); path.closeSubpath()
        p.setPen(QPen(QColor("#2a55b8"), 1)); p.setBrush(QColor(61, 111, 214, 60)); p.drawPath(path)
    elif key == "ring":
        p.setPen(QPen(QColor(RED), 1.5)); p.setBrush(Qt.NoBrush); p.drawEllipse(QPointF(w / 2, h / 2), 15, 8)
        p.setBrush(QColor("#3d6fd6")); p.setPen(Qt.NoPen); p.drawEllipse(QPointF(w / 2, h / 2), 5, 5)
    elif key == "sensor":
        p.setPen(QPen(QColor("#8a93a0"), 1.2)); p.drawEllipse(QPointF(w / 2, h / 2), 20, 9)
    elif key == "shadow":
        p.setPen(QPen(QColor("#8a93a0"), 1)); p.drawLine(w / 2, 4, w / 2, h - 6)
        p.setPen(Qt.NoPen); p.setBrush(QColor(17, 24, 39, 50)); p.drawEllipse(QPointF(w / 2, h - 6), 10, 3.5)
        p.setBrush(QColor("#3d6fd6")); p.drawEllipse(QPointF(w / 2, 6), 4, 4)
    elif key == "label":
        f = QFont("Segoe UI"); f.setPixelSize(11); p.setFont(f)
        p.setPen(QPen(QColor("#c9d0d8"))); p.setBrush(QColor("#ffffff"))
        p.drawRoundedRect(QRectF(6, 5, w - 12, h - 10), 3, 3)
        p.setPen(QColor(INK)); p.drawText(QRectF(6, 5, w - 12, h - 10), Qt.AlignCenter, "label")
    p.end()
    return QIcon(pm)


class Chip(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.set_state("idle", "Not run")

    def set_state(self, state, text):
        if getattr(self, "_state", None) == (state, text):
            return
        self._state = (state, text)
        bg, fg = CHIP_STYLE.get(state, CHIP_STYLE["idle"])
        self.setText(text)
        self.setStyleSheet(f"background:{bg}; color:{fg}; border-radius:10px; padding:3px 10px; "
                           "font-size:12px; font-weight:600;")


class Metric(QWidget):
    def __init__(self, title, parent=None):
        super().__init__(parent)
        v = QVBoxLayout(self); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(0)
        a = QLabel(title); a.setObjectName("metricTitle")
        self.value = QLabel("—"); self.value.setObjectName("metricValue")
        v.addWidget(a); v.addWidget(self.value)

    def set(self, text, color=None):
        self.value.setText(text)
        if color != getattr(self, "_color", None):          # style sheets are slow: only on change
            self._color = color
            self.value.setStyleSheet(f"color:{color};" if color else "")


def segmented(items, parent=None):
    """Row of exclusive checkable buttons. items: (key, text, tooltip). Returns (widget, group, {key: button})."""
    w = QWidget(parent); w.setObjectName("seg")
    lay = QHBoxLayout(w); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(0)
    group = QButtonGroup(w); group.setExclusive(True)
    buttons = {}
    for n, (key, text, tip) in enumerate(items):
        b = QToolButton(w); b.setText(text); b.setCheckable(True); b.setToolTip(tip); b.setFocusPolicy(Qt.NoFocus)
        b.setProperty("first", n == 0); b.setProperty("last", n == len(items) - 1)
        lay.addWidget(b); group.addButton(b); buttons[key] = b
    return w, group, buttons


def nofocus(*widgets):
    for w in widgets:
        w.setFocusPolicy(Qt.NoFocus)


# ------------------------------------------------------------------ one view
class ViewPanel(QFrame):
    replay_clicked = Signal(int)
    enlarge_clicked = Signal(int)

    def __init__(self, index, method, parent=None):
        super().__init__(parent)
        self.index, self.method = index, method
        self.setObjectName("panel")
        self.view = None
        v = QVBoxLayout(self); v.setContentsMargins(10, 8, 10, 8); v.setSpacing(6)
        head = QHBoxLayout(); head.setSpacing(8)
        dot = QLabel("●"); dot.setStyleSheet(f"color:{method.color}; font-size:15px;")
        name = QLabel(method.label); name.setStyleSheet("font-size:15px; font-weight:700;")
        sub = QLabel(method.subtitle); sub.setObjectName("muted"); sub.setStyleSheet("font-size:12px;")
        sub.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.chip = Chip()
        self.replay = QToolButton(); self.replay.setText("▶"); self.replay.setObjectName("iconBtn")
        self.replay.setToolTip(f"Replay {method.label} alone ({method.hotkey})")
        self.replay.setVisible(False)
        self.enlarge = QToolButton(); self.enlarge.setText("⤢"); self.enlarge.setObjectName("iconBtn")
        self.enlarge.setToolTip("Enlarge this view (Esc to restore)")
        nofocus(self.replay, self.enlarge)
        self.replay.clicked.connect(lambda: self.replay_clicked.emit(self.index))
        self.enlarge.clicked.connect(lambda: self.enlarge_clicked.emit(self.index))
        head.addWidget(dot); head.addWidget(name); head.addWidget(sub, 1)
        head.addWidget(self.chip); head.addWidget(self.replay); head.addWidget(self.enlarge)
        v.addLayout(head)
        self.plotter = QtInteractor(self, auto_update=False, multi_samples=8)
        self.plotter.enable_terrain_style(mouse_wheel_zooms=True, shift_pans=True)
        self.plotter.setMinimumSize(240, 200)
        self.plotter.setFocusPolicy(Qt.NoFocus)
        v.addWidget(self.plotter, 1)
        self.bar = QProgressBar(); self.bar.setRange(0, 1000); self.bar.setTextVisible(False); self.bar.setFixedHeight(4)
        self.bar.setStyleSheet(f"QProgressBar::chunk {{ background:{method.color}; border-radius:2px; }}")
        v.addWidget(self.bar)
        foot = QHBoxLayout(); foot.setSpacing(10)
        self.m_clear, self.m_min = Metric("Clearance"), Metric("Min so far")
        self.m_time, self.m_speed = Metric("Flight time"), Metric("Mean speed")
        for m in (self.m_clear, self.m_min, self.m_time, self.m_speed):
            foot.addWidget(m, 1)
        v.addLayout(foot)

    def set_scene(self, scene, ui_scale=1.0):
        pl = self.plotter
        pl.clear()
        pl.renderer.RemoveAllViewProps()
        self.view = SceneView(pl, scene, self.method.color, ui_scale)

    def set_solo_frame(self, on):
        self.setProperty("solo", bool(on))
        self.style().unpolish(self); self.style().polish(self)

    def show_metrics(self, run, t):
        if run is None:
            for m in (self.m_clear, self.m_min, self.m_time, self.m_speed):
                m.set("—")
            return
        c, mn = run.clear_at(t), run.min_clear_until(t)
        tt = min(t, run.end)
        self.m_clear.set(f"{max(c, 0.0):.2f} m", RED if c <= 0 else ("#b26a00" if c < 0.5 else None))
        self.m_min.set(f"{max(mn, 0.0):.2f} m", RED if mn <= 0 else ("#b26a00" if mn < 0.5 else None))
        self.m_time.set(f"{tt:.2f} s")
        path = run.path_until(tt)
        L = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()) if len(path) > 1 else 0.0
        self.m_speed.set(f"{L / tt:.2f} m/s" if tt > 0.2 else "—")


# ------------------------------------------------------------------ main window
class MainWindow(QMainWindow):
    def __init__(self, scene=None, sensor="sphere10", model="v1", scene_type=DEFAULT_TYPE, level=DEFAULT_LEVEL):
        super().__init__()
        self.setWindowTitle("UAV avoidance demo · DCA / WM / DCA + WM")
        geo = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1600, int(geo.width() * 0.94)), min(960, int(geo.height() * 0.9)))
        self.options = planner_options()
        self.runner = RunController(len(METHODS), self)
        self.runner.progress.connect(self._on_progress)
        self.runner.finished_one.connect(self._on_finished)
        self.runner.failed.connect(self._on_failed)
        self.runner.all_done.connect(self._on_all_done)
        self.rng = np.random.default_rng()
        self.scene = None
        self.sensor, self.model = sensor, model
        self.scene_type, self.level = scene_type, level
        self.runs = [None] * len(METHODS)
        self.cache = {}
        self.t, self.ts, self.speed = 0.0, 0.0, 1.0
        self.playing = self.solo_playing = False
        self.solo = None
        self.layers = dict(DEFAULT_LAYERS)
        self.cam_mode, self.linked = "iso", True
        self.enlarged = None
        self.cam_track, self.cam_source = [], 0
        self._syncing = False
        self._sync_from = None
        self.user_cam = False               # the user moved the camera since the last preset
        self.running = False
        self.sim_t = [0.0] * len(METHODS)

        self._build()
        self.setStyleSheet(QSS)
        self.clock = QTimer(self); self.clock.setInterval(16); self.clock.timeout.connect(self._tick)
        self.elapsed = QElapsedTimer(); self.elapsed.start(); self._last = 0.0
        QApplication.instance().installEventFilter(self)
        self.set_scene(scene if scene is not None else self._draw_scene())

    # ---------------------------------------------------------------- layout
    def _build(self):
        root = QWidget(); root.setObjectName("root"); self.setCentralWidget(root)
        outer = QVBoxLayout(root); outer.setContentsMargins(12, 10, 12, 10); outer.setSpacing(8)

        # top bar
        top = QFrame(); top.setObjectName("topbar")
        h = QHBoxLayout(top); h.setContentsMargins(14, 8, 14, 8); h.setSpacing(10)
        title = QLabel("UAV avoidance demo"); title.setObjectName("appTitle")
        h.addWidget(title); h.addSpacing(8)
        chip = QFrame(); chip.setObjectName("sceneChip")
        ch = QHBoxLayout(chip); ch.setContentsMargins(10, 3, 4, 3); ch.setSpacing(8)
        lab = QLabel("Scene"); lab.setObjectName("muted")
        self.type_box = QComboBox(); self.type_box.setToolTip("Scene type")
        for key, text in SCENE_TYPES:
            self.type_box.addItem(text, key)
        self.type_box.setCurrentIndex([k for k, _ in SCENE_TYPES].index(self.scene_type))
        self.type_box.currentIndexChanged.connect(self._type_changed)
        self.level_box = QComboBox(); self.level_box.setToolTip("Difficulty")
        self._fill_levels()
        self.level_box.currentIndexChanged.connect(self._level_changed)
        self.scene_name = QLabel("—"); self.scene_name.setObjectName("sceneName")
        self.new_scene = QToolButton(); self.new_scene.setText("New scene")
        self.new_scene.setToolTip("Another random scene of this type and difficulty")
        self.new_scene.setPopupMode(QToolButton.MenuButtonPopup)
        menu = QMenu(self.new_scene)
        menu.addAction("Open scene file…", self._open_scene)
        menu.addAction("Save scene as…", self._save_scene)
        self.new_scene.setMenu(menu)
        self.new_scene.clicked.connect(lambda: self.set_scene(self._draw_scene()))
        for wdg in (lab, self.type_box, self.level_box, self.scene_name, self.new_scene):
            ch.addWidget(wdg)
        h.addWidget(chip)
        h.addSpacing(6)
        h.addWidget(QLabel("Sensor"))
        self.sensor_box = QComboBox()
        for key, text in SENSORS:
            self.sensor_box.addItem(text, key)
        self.sensor_box.setCurrentIndex([k for k, _ in SENSORS].index(self.sensor))
        self.sensor_box.currentIndexChanged.connect(self._settings_changed)
        h.addWidget(self.sensor_box)
        h.addWidget(QLabel("WM model"))
        self.model_box = QComboBox()
        for name, _ in WORLD_MODELS:
            self.model_box.addItem(name, name)
        self.model_box.setCurrentIndex([n for n, _ in WORLD_MODELS].index(self.model))
        self.model_box.setToolTip("v1: released world model (paper runs)\nv2: retrained world model (P7.3)")
        self.model_box.currentIndexChanged.connect(self._settings_changed)
        h.addWidget(self.model_box)
        h.addStretch(1)
        self.run_btn = QPushButton("Run all"); self.run_btn.setObjectName("primary")
        self.run_btn.setToolTip("Simulate the three methods on this scene (in parallel)")
        self.run_btn.clicked.connect(self.run_all)
        self.export_btn = QPushButton("Export video")
        self.export_btn.clicked.connect(self.open_export)
        h.addWidget(self.run_btn); h.addWidget(self.export_btn)
        nofocus(self.type_box, self.level_box, self.new_scene, self.sensor_box, self.model_box, self.run_btn,
                self.export_btn)
        outer.addWidget(top)

        # view toolbar
        bar = QFrame(); bar.setObjectName("viewbar")
        h = QHBoxLayout(bar); h.setContentsMargins(14, 6, 14, 6); h.setSpacing(10)
        lab = QLabel("Camera"); lab.setObjectName("muted"); h.addWidget(lab)
        seg, self.cam_group, self.cam_buttons = segmented([(k, t, f"{t} camera ({key})") for k, t, key in CAMERAS])
        for k, b in self.cam_buttons.items():
            b.clicked.connect(lambda _=False, k=k: self.set_camera_mode(k))
        h.addWidget(seg)
        self.link_btn = QToolButton(); self.link_btn.setText("Link cameras"); self.link_btn.setCheckable(True)
        self.link_btn.setChecked(True)
        self.link_btn.setToolTip("Linked: moving the camera in one view moves all three (L)")
        self.link_btn.toggled.connect(self.set_linked)
        self.reset_btn = QToolButton(); self.reset_btn.setText("Reset view")
        self.reset_btn.setToolTip("Back to the camera preset (R)")
        self.reset_btn.clicked.connect(self.reset_view)
        h.addWidget(self.link_btn); h.addWidget(self.reset_btn)
        h.addStretch(1)
        hint = QLabel("Drag to orbit · Shift-drag to pan · Wheel to zoom"); hint.setObjectName("muted")
        h.addWidget(hint)
        self.layers_btn = QToolButton(); self.layers_btn.setText("Layers  ▾")
        self.layers_btn.setPopupMode(QToolButton.InstantPopup)
        self.layers_btn.setMenu(self._layers_menu())
        self.help_btn = QToolButton(); self.help_btn.setText("?"); self.help_btn.setObjectName("iconBtn")
        self.help_btn.setPopupMode(QToolButton.InstantPopup)
        self.help_btn.setMenu(self._help_menu())
        h.addWidget(self.layers_btn); h.addWidget(self.help_btn)
        nofocus(self.link_btn, self.reset_btn, self.layers_btn, self.help_btn)
        outer.addWidget(bar)

        # stage with the three views
        self.stage = QWidget()
        self.stage_lay = QBoxLayout(QBoxLayout.LeftToRight, self.stage)
        self.stage_lay.setContentsMargins(0, 0, 0, 0); self.stage_lay.setSpacing(8)
        self.panels = []
        for i, m in enumerate(METHODS):
            pnl = ViewPanel(i, m)
            pnl.replay_clicked.connect(self.toggle_solo)
            pnl.enlarge_clicked.connect(self.toggle_enlarge)
            self.stage_lay.addWidget(pnl, 1)
            self.panels.append(pnl)
            cam = pnl.plotter.renderer.GetActiveCamera()
            cam.AddObserver("ModifiedEvent", lambda *_a, i=i: self._camera_moved(i))
        outer.addWidget(self.stage, 1)

        # dock: transport + clearance strip
        dock = QFrame(); dock.setObjectName("dock")
        h = QHBoxLayout(dock); h.setContentsMargins(14, 8, 14, 8); h.setSpacing(14)
        tr = QVBoxLayout(); tr.setSpacing(6)
        row = QHBoxLayout(); row.setSpacing(8)
        self.back_btn = QToolButton(); self.back_btn.setText("⏮"); self.back_btn.setToolTip("Back 0.25 s (←)")
        self.play_btn = QPushButton("▶"); self.play_btn.setObjectName("play"); self.play_btn.setFixedSize(42, 42)
        self.play_btn.setToolTip("Play / pause all (Space)")
        self.fwd_btn = QToolButton(); self.fwd_btn.setText("⏭"); self.fwd_btn.setToolTip("Forward 0.25 s (→)")
        self.back_btn.clicked.connect(lambda: self.step(-STEP))
        self.fwd_btn.clicked.connect(lambda: self.step(STEP))
        self.play_btn.clicked.connect(self.toggle_play)
        self.clock_lbl = QLabel("0.00 / 0.00 s"); self.clock_lbl.setObjectName("clock")
        self.clock_lbl.setMinimumWidth(120)
        row.addWidget(self.back_btn); row.addWidget(self.play_btn); row.addWidget(self.fwd_btn)
        row.addWidget(self.clock_lbl)
        tr.addLayout(row)
        row = QHBoxLayout(); row.setSpacing(8)
        seg, self.speed_group, self.speed_buttons = segmented([(v, t, f"Playback speed {t}") for v, t in SPEEDS])
        self.speed_buttons[1.0].setChecked(True)
        for v, b in self.speed_buttons.items():
            b.clicked.connect(lambda _=False, v=v: setattr(self, "speed", v))
        self.rec_btn = QToolButton(); self.rec_btn.setText("● Record camera"); self.rec_btn.setObjectName("rec")
        self.rec_btn.setCheckable(True)
        self.rec_btn.setToolTip("While on, camera moves made during playback are recorded;\n"
                                "export can replay them (camera: Recorded camera path)")
        self.rec_btn.toggled.connect(self._record_toggled)
        row.addWidget(seg); row.addWidget(self.rec_btn)
        tr.addLayout(row)
        h.addLayout(tr)
        self.strip = ClearanceStrip([m.color for m in METHODS])
        self.strip.seeked.connect(self.seek)
        h.addWidget(self.strip, 1)
        nofocus(self.back_btn, self.play_btn, self.fwd_btn, self.rec_btn)
        outer.addWidget(dock)

    def _layers_menu(self):
        menu = QMenu(self)
        box = QWidget(); v = QVBoxLayout(box); v.setContentsMargins(10, 8, 10, 8); v.setSpacing(4)
        head = QLabel("Layers"); head.setStyleSheet("font-weight:600;"); v.addWidget(head)
        self.layer_checks = {}
        for key, text in LAYERS:
            row = QHBoxLayout(); row.setSpacing(8)
            icon = QLabel(); icon.setPixmap(legend_icon(key).pixmap(QSize(52, 26)))
            cb = QCheckBox(text); cb.setChecked(self.layers[key]); cb.setFocusPolicy(Qt.NoFocus)
            cb.toggled.connect(lambda on, k=key: self._set_layer(k, on))
            row.addWidget(icon); row.addWidget(cb, 1)
            v.addLayout(row)
            self.layer_checks[key] = cb
        act = QWidgetAction(menu); act.setDefaultWidget(box); menu.addAction(act)
        return menu

    def _help_menu(self):
        menu = QMenu(self)
        rows = "".join(f"<tr><td style='padding:2px 14px 2px 0;'><b>{k}</b></td><td>{t}</td></tr>" for k, t in SHORTCUTS)
        lab = QLabel(f"<div style='font-weight:600; margin-bottom:4px;'>Shortcuts</div><table>{rows}</table>")
        lab.setContentsMargins(10, 8, 10, 8)
        act = QWidgetAction(menu); act.setDefaultWidget(lab); menu.addAction(act)
        return menu

    # ---------------------------------------------------------------- scene and settings
    def _draw_scene(self):
        return new_scene(self.scene_type, self.level, self.rng)

    def _fill_levels(self):
        """Difficulty choices of the current scene type (keeps the level when it exists)."""
        self.level_box.blockSignals(True)
        self.level_box.clear()
        keys = [k for k, _ in levels_for(self.scene_type)]
        for k, text in levels_for(self.scene_type):
            self.level_box.addItem(text, k)
            self.level_box.setItemData(self.level_box.count() - 1, LEVEL_TIPS[k], Qt.ToolTipRole)
        if self.level not in keys:
            self.level = DEFAULT_LEVEL if self.scene_type != "tunnel" else "base"
        self.level_box.setCurrentIndex(keys.index(self.level))
        self.level_box.blockSignals(False)

    def _type_changed(self):
        self.scene_type = self.type_box.currentData()
        self._fill_levels()
        self.set_scene(self._draw_scene())

    def _level_changed(self):
        self.level = self.level_box.currentData()
        self.set_scene(self._draw_scene())

    def set_scene(self, scene):
        if self.running:
            return
        self.pause()
        self.scene = scene
        tl = type_and_level(scene)
        if tl is not None and tl != (self.scene_type, self.level):   # e.g. a scene opened from a file
            self.scene_type, self.level = tl
            self.type_box.blockSignals(True)
            self.type_box.setCurrentIndex([k for k, _ in SCENE_TYPES].index(self.scene_type))
            self.type_box.blockSignals(False)
            self._fill_levels()
        m = scene.meta or {}
        short = f"seed {m['seed']}" if "seed" in m else scene.name
        if str(m.get("type", "")).startswith(("tunnel", "gauntlet")):
            short = f"{m['type'].replace('_', ' ')} · {short}"
        self.scene_name.setText(short)
        self.scene_name.setToolTip(f"{scene.name}\n{scene_title(scene)}")
        self._syncing = True
        for p in self.panels:
            p.set_scene(scene)
        self._syncing = False
        self.cam_track = []
        self._load_runs()
        self.set_camera_mode("iso" if self.cam_mode == "chase" else self.cam_mode)

    def _open_scene(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open scene", "", "Scene files (*.json)")
        if path:
            try:
                self.set_scene(load_scene(path))
            except Exception as e:                        # noqa: BLE001 - shown to the user
                QMessageBox.warning(self, "Open scene", f"Could not read the scene:\n{e}")

    def _save_scene(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save scene", f"{self.scene.name}.json", "Scene files (*.json)")
        if path:
            save_scene(self.scene, path)

    def _key(self):
        return (self.scene.name, self.sensor, self.model)

    def _settings_changed(self):
        if self.running:
            return
        self.sensor = self.sensor_box.currentData()
        self.model = self.model_box.currentData()
        self.pause()
        self._load_runs()
        self.refresh()

    def _load_runs(self):
        """Show the cached results of the current scene and settings, or nothing."""
        runs = self.cache.get(self._key())
        self.runs = list(runs) if runs else [None] * len(METHODS)
        self.t = self.ts = 0.0
        self.solo = None
        for p, r in zip(self.panels, self.runs):
            p.view.set_run(r)
            p.view.set_message("" if r is not None else "Press Run all to simulate this method")
            p.replay.setVisible(r is not None)
            p.bar.setValue(0)
        self._apply_solo_look()
        self.refresh()

    # ---------------------------------------------------------------- running
    def run_all(self):
        if self.running:
            return
        if self._key() in self.cache:                   # deterministic: the same settings give the same runs
            self._load_runs()
            self.play()
            return
        self.pause()
        self.running = True
        self.runs = [None] * len(METHODS)
        self.sim_t = [0.0] * len(METHODS)
        self.solo = None
        self._apply_solo_look()
        for p in self.panels:
            p.view.set_run(None)
            p.view.set_message("Simulating…")
            p.replay.setVisible(False)
            p.bar.setValue(0)
            p.chip.set_state("running", "Running · 0 s")
        self._set_controls_enabled(False)
        model_set = dict(WORLD_MODELS)[self.model]
        self.runner.start(self.scene, [m.key for m in METHODS], self.sensor, model_set, self.options)
        self.t = 0.0
        self.refresh()

    def _set_controls_enabled(self, on):
        for w in (self.run_btn, self.export_btn, self.new_scene, self.type_box, self.level_box, self.sensor_box,
                  self.model_box):
            w.setEnabled(on)
        self.run_btn.setText("Run all" if on else "Running…")

    def _on_progress(self, i, t):
        self.sim_t[i] = t
        p = self.panels[i]
        p.chip.set_state("running", f"Running · {t:.0f} s")
        p.bar.setValue(int(1000 * min(t / self.scene.t_max, 1.0)))
        p.view.set_message(f"Simulating…  {t:.1f} s of flight")
        p.plotter.render()

    def _on_finished(self, i, run):
        self.runs[i] = run
        p = self.panels[i]
        p.view.set_run(run)
        p.view.set_message("")
        p.chip.set_state("ready", "Done · " + run.outcome())
        p.bar.setValue(1000)
        self.refresh()

    def _on_failed(self, i, text):
        p = self.panels[i]
        p.chip.set_state("error", "Error")
        p.view.set_message("Simulation failed")
        p.setToolTip(text)
        p.plotter.render()

    def _on_all_done(self):
        self.running = False
        self._set_controls_enabled(True)
        if all(r is not None for r in self.runs):
            self.cache[self._key()] = list(self.runs)
        for p, r in zip(self.panels, self.runs):
            p.replay.setVisible(r is not None)
        self.t = 0.0
        if any(r is not None for r in self.runs):
            self.play()

    # ---------------------------------------------------------------- clocks
    @property
    def t_end(self):
        ends = [r.end for r in self.runs if r is not None]
        return max(ends) if ends else 0.0

    def play(self):
        if not any(r is not None for r in self.runs):
            return
        if self.solo is not None:
            self.solo = None
            self.solo_playing = False
            self._apply_solo_look()
        if self.t >= self.t_end - 1e-9:
            self.t = 0.0
        self.playing = True
        self._start_clock()

    def pause(self):
        self.playing = self.solo_playing = False
        self.clock.stop()
        self._update_play_button()

    def toggle_play(self):
        if self.playing:
            self.pause()
        else:
            self.play()
        self._update_play_button()

    def _start_clock(self):
        self._last = self.elapsed.elapsed() / 1000.0
        self.clock.start()
        self._update_play_button()

    def _update_play_button(self):
        self.play_btn.setText("❚❚" if self.playing else "▶")
        for p in self.panels:
            p.replay.setText("❚❚" if (self.solo == p.index and self.solo_playing) else "▶")

    def _tick(self):
        now = self.elapsed.elapsed() / 1000.0
        dt = min(now - self._last, 0.1)
        self._last = now
        if self.solo is not None and self.solo_playing:
            R = self.runs[self.solo]
            self.ts = min(self.ts + dt * self.speed, R.end)
            if self.ts >= R.end:
                self.solo_playing = False
        elif self.playing:
            self.t = min(self.t + dt * self.speed, self.t_end)
            if self.rec_btn.isChecked():
                self.cam_track.append((self.t, get_camera(self.panels[self.cam_source].plotter)))
            if self.t >= self.t_end:
                self.playing = False
        if not (self.playing or self.solo_playing):
            self.clock.stop()
            self._update_play_button()
        self.refresh()

    def step(self, d):
        self.pause()
        if self.solo is not None:
            R = self.runs[self.solo]
            self.ts = float(np.clip(self.ts + d, 0.0, R.end))
        else:
            self.t = float(np.clip(self.t + d, 0.0, self.t_end))
        self.refresh()

    def seek(self, t):
        self.pause()
        if self.solo is not None:
            self.ts = float(np.clip(t, 0.0, self.runs[self.solo].end))
        else:
            self.t = float(np.clip(t, 0.0, self.t_end))
        self.refresh()

    def toggle_solo(self, i):
        R = self.runs[i]
        if R is None:
            return
        if self.solo == i and self.solo_playing:
            self.solo_playing = False
            self._update_play_button()
            return
        if self.solo != i or self.ts >= R.end - 1e-9:
            self.ts = 0.0
        self.solo = i
        self.playing = False
        self.solo_playing = True
        self._apply_solo_look()
        self._start_clock()

    def leave_solo(self):
        if self.solo is not None:
            self.solo = None
            self.solo_playing = False
            self._apply_solo_look()
            self._update_play_button()
            self.refresh()

    def _apply_solo_look(self):
        for p in self.panels:
            if p.view is not None:
                p.view.set_dimmed(self.solo is not None and self.solo != p.index)
            p.set_solo_frame(self.solo == p.index)

    # ---------------------------------------------------------------- drawing
    def refresh(self):
        if self.scene is None:
            return
        self._syncing = True
        for p, R in zip(self.panels, self.runs):
            if p.view is None:
                continue
            t = self.ts if self.solo == p.index else self.t
            p.view.update(t, self.layers, self.sensor)
            if self.cam_mode == "chase" and R is not None:
                set_camera(p.plotter, p.view.chase(t))
                p.view.apply_cutaway()
            if R is not None:
                if not self.running:
                    p.chip.set_state(*R.status(t))
                    p.bar.setValue(int(1000 * min(t / max(R.end, 1e-9), 1.0)))
            elif not self.running:
                p.chip.set_state("idle", "Not run")
            p.show_metrics(R, t)
            if p.isVisible():
                p.plotter.render()
        self._syncing = False
        t_show = self.ts if self.solo is not None else self.t
        end = self.runs[self.solo].end if self.solo is not None else self.t_end
        self.clock_lbl.setText(f"{t_show:5.2f} / {end:.2f} s")
        self.strip.set_state(self.runs, t_show, max(self.t_end, 1.0), self.solo)

    def _set_layer(self, key, on):
        self.layers[key] = on
        self.refresh()

    # ---------------------------------------------------------------- cameras
    def set_camera_mode(self, mode):
        self.cam_mode = mode
        self.cam_buttons[mode].setChecked(True)
        self.user_cam = False
        self._syncing = True
        for p in self.panels:
            if p.view is not None:
                p.view.set_chase(mode == "chase")
                if mode != "chase":
                    p.view.fit_camera(mode)
        self._syncing = False
        self.refresh()

    def _refit_soon(self):
        """Views changed size: fit the preset again unless the user has moved the camera."""
        if not hasattr(self, "_refit_timer"):
            self._refit_timer = QTimer(self)
            self._refit_timer.setSingleShot(True)
            self._refit_timer.setInterval(60)
            self._refit_timer.timeout.connect(self._refit)
        self._refit_timer.start()

    def _refit(self):
        if not self.user_cam and self.cam_mode != "chase":
            self.set_camera_mode(self.cam_mode)

    def reset_view(self):
        self.set_camera_mode(self.cam_mode)

    def set_linked(self, on):
        self.linked = on
        self.link_btn.setChecked(on)
        if on:
            self._sync_cameras(self.cam_source)

    def _camera_moved(self, i):
        """Camera of view i changed (user interaction, or our own updates while _syncing)."""
        if self._syncing:
            return
        self.user_cam = True
        self.cam_source = i
        if self._sync_from is None:
            self._sync_from = i
            QTimer.singleShot(0, self._flush_camera_sync)

    def _flush_camera_sync(self):
        i, self._sync_from = self._sync_from, None
        if i is None:
            return
        if self.linked and self.cam_mode != "chase":
            self._sync_cameras(i)
        else:
            self.panels[i].view.apply_cutaway()

    def _sync_cameras(self, i):
        cam = get_camera(self.panels[i].plotter)
        self._syncing = True
        for p in self.panels:
            if p.view is None:
                continue
            if p.index != i:
                set_camera(p.plotter, cam)
            p.view.apply_cutaway()
            if p.isVisible():
                p.plotter.render()
        self._syncing = False

    def _record_toggled(self, on):
        if on:
            self.cam_track = []

    # ---------------------------------------------------------------- enlarge
    def toggle_enlarge(self, i):
        self.enlarged = None if self.enlarged == i else i
        for p in self.panels:
            p.setVisible(self.enlarged is None or p.index == self.enlarged)
            p.enlarge.setText("⤡" if self.enlarged == p.index else "⤢")
        QTimer.singleShot(0, self.refresh)
        self._refit_soon()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        d = QBoxLayout.TopToBottom if self.width() < STAGE_STACK_WIDTH else QBoxLayout.LeftToRight
        if self.stage_lay.direction() != d:
            self.stage_lay.setDirection(d)
        self._refit_soon()

    def showEvent(self, e):
        super().showEvent(e)
        self._refit_soon()

    # ---------------------------------------------------------------- export
    def open_export(self):
        if not any(r is not None for r in self.runs):
            QMessageBox.information(self, "Export video", "Press Run all first: the video replays the simulated runs.")
            return
        from demoapp.export import ExportDialog, export_video
        self.pause()
        dlg = ExportDialog(self, self.scene, self.runs, self.sensor, self.model, bool(self.cam_track), VIDEO_DIR)
        if dlg.exec() != ExportDialog.Accepted:
            return
        opts = dlg.options()
        cams = [get_camera(p.plotter) for p in self.panels]
        ok, msg = export_video(self, opts, self.scene, self.runs, self.layers, self.sensor, cams, self.cam_track)
        if ok:
            QMessageBox.information(self, "Export video", f"Saved\n{msg}")
        elif msg:
            QMessageBox.warning(self, "Export video", msg)

    # ---------------------------------------------------------------- keys
    def eventFilter(self, obj, e):
        """App shortcuts. Key events never reach the 3D views: VTK and PyVista have their own
        key bindings there (q closes the window, w switches to wireframe, ...)."""
        et = e.type()
        if et not in (QEvent.KeyPress, QEvent.KeyRelease):
            return False
        on_view = isinstance(obj, QtInteractor)
        if et == QEvent.KeyRelease or QApplication.activeModalWidget() is not None                 or QApplication.activeWindow() is not self:
            return on_view
        if isinstance(QApplication.focusWidget(), QComboBox) and not on_view:
            return False
        return self._handle_key(e) or on_view

    def _handle_key(self, e):
        k, mods = e.key(), e.modifiers()
        if mods & (Qt.ControlModifier | Qt.AltModifier):
            return False
        if k == Qt.Key_Space:
            if self.solo is not None:                    # pause / resume the replay of one view
                self.toggle_solo(self.solo)
            else:
                self.toggle_play()
        elif k == Qt.Key_Left:
            self.step(-STEP)
        elif k == Qt.Key_Right:
            self.step(STEP)
        elif k == Qt.Key_Home:
            self.seek(0.0)
        elif k in (Qt.Key_1, Qt.Key_2, Qt.Key_3, Qt.Key_4):
            self.set_camera_mode(CAMERAS[k - Qt.Key_1][0])
        elif k == Qt.Key_L:
            self.set_linked(not self.linked)
        elif k == Qt.Key_R:
            self.reset_view()
        elif k in (Qt.Key_Q, Qt.Key_W, Qt.Key_E):
            self.toggle_solo({Qt.Key_Q: 0, Qt.Key_W: 1, Qt.Key_E: 2}[k])
        elif k == Qt.Key_Escape:
            if self.enlarged is not None:
                self.toggle_enlarge(self.enlarged)
            elif self.solo is not None:
                self.leave_solo()
            else:
                return False
        elif k == Qt.Key_Question:
            self.help_btn.showMenu()
        else:
            return False
        return True

    def closeEvent(self, e):
        self.clock.stop()
        QApplication.instance().removeEventFilter(self)
        self.runner.shutdown()
        for p in self.panels:
            p.plotter.close()
        super().closeEvent(e)
