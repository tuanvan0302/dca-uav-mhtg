"""Video export: replays the runs off-screen with the same 3D scene as the app and writes an MP4.

Frame = title band (title, subtitle, clock) + one tile per method (header with the status,
3D view) + optionally the clearance strip. Layout "One view, all paths" draws every selected
method in a single 3D view; the obstacles are those of the first selected run (reactive
obstacles such as birds move differently in each run, so this layout is approximate there).
"""
from dataclasses import dataclass, field
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pyvista as pv
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
                               QFormLayout, QHBoxLayout, QLabel, QLineEdit, QProgressDialog, QPushButton,
                               QVBoxLayout, QWidget)

from demoapp.config import INK, METHODS, MUTED, RED
from demoapp.scene3d import SceneView, lerp_camera, set_camera
from demoapp.scenes import scene_title
from demoapp.strip import paint_strip

RESOLUTIONS = ((1280, 720), (1920, 1080), (2560, 1440))
FPS = (30, 60, 24)
CAMERA_MODES = (("current", "Current view (fixed)"), ("recorded", "Recorded camera path"),
                ("orbit", "Slow orbit"), ("chase", "Chase each UAV"))
LAYOUTS = (("grid_strip", "Side by side + clearance strip"), ("grid", "Side by side"),
           ("overlay", "One view, all paths"))
SPEEDS = ((0.25, "¼×"), (0.5, "½×"), (1.0, "1×"), (2.0, "2×"))
HOLD_S = 2.0              # hold on each collision (s of video)
TAIL_S = 1.0              # hold on the last frame (s of video)
ORBIT_DEG_S = 6.0         # slow orbit speed (degrees per second of video)
STATUS_COLOR = {"flying": "#1240e0", "hit": RED, "goal": "#1d6b30", "timeout": "#8a5a00"}


@dataclass
class ExportOptions:
    methods: list = field(default_factory=lambda: [0, 1, 2])
    size: tuple = (1920, 1080)
    fps: int = 30
    camera: str = "current"
    layout: str = "grid_strip"
    speed: float = 1.0
    title: str = ""
    subtitle: str = ""
    path: str = ""
    hold: bool = True


def frame_times(runs, speed, fps, hold):
    """(playback time, hold flag) per video frame; holds 2 s at each first contact."""
    t_end = max(r.end for r in runs)
    contacts = sorted({r.contact_t for r in runs if r.contact_t is not None}) if hold else []
    dt = speed / fps
    out, t, k = [], 0.0, 0
    while t <= t_end + 1e-9:
        out.append((t, False))
        nxt = (k + 1) * dt
        for c in contacts:
            if t < c <= min(nxt, t_end + 1e-9):
                out += [(c, True)] * int(round(HOLD_S * fps))
        k += 1
        t = k * dt
    if out[-1][0] < t_end:
        out.append((t_end, False))
    out += [(t_end, False)] * int(round(TAIL_S * fps))
    return out


def estimate_seconds(runs, speed, fps, hold):
    return len(frame_times(runs, speed, fps, hold)) / fps


def recorded_camera(track, t):
    """Camera of a recorded path at playback time t (linear interpolation)."""
    ts = np.array([a for a, _ in track])
    order = np.argsort(ts, kind="stable")
    ts = ts[order]
    j = int(np.searchsorted(ts, t))
    if j <= 0:
        return track[order[0]][1]
    if j >= len(ts):
        return track[order[-1]][1]
    a, b = track[order[j - 1]][1], track[order[j]][1]
    f = (t - ts[j - 1]) / max(ts[j] - ts[j - 1], 1e-9)
    return lerp_camera(a, b, f)


def orbit_camera(cam, deg):
    f = np.asarray(cam["focal_point"]); p = np.asarray(cam["position"]) - f
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    p = np.array([c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]])
    return dict(cam, position=tuple(f + p), view_up=(0, 0, 1))


# ------------------------------------------------------------------ dialog
class ExportDialog(QDialog):
    def __init__(self, parent, scene, runs, sensor, model, has_track, out_dir):
        super().__init__(parent)
        self.setWindowTitle("Export video")
        self.setMinimumWidth(520)
        self.runs = runs
        form = QFormLayout(); form.setLabelAlignment(Qt.AlignRight); form.setSpacing(9)
        row = QHBoxLayout()
        self.method_checks = []
        for i, m in enumerate(METHODS):
            cb = QCheckBox(m.label); cb.setChecked(runs[i] is not None); cb.setEnabled(runs[i] is not None)
            cb.setStyleSheet(f"QCheckBox {{ color:{m.color}; font-weight:600; }}")
            cb.toggled.connect(self._update_estimate)
            row.addWidget(cb); self.method_checks.append(cb)
        row.addStretch(1)
        form.addRow("Methods", self._wrap(row))
        self.res = QComboBox()
        for w, h in RESOLUTIONS:
            self.res.addItem(f"{w} × {h}", (w, h))
        self.res.setCurrentIndex(1)
        form.addRow("Resolution", self.res)
        self.fps = QComboBox()
        for f in FPS:
            self.fps.addItem(f"{f} fps", f)
        self.fps.currentIndexChanged.connect(self._update_estimate)
        form.addRow("Frame rate", self.fps)
        self.cam = QComboBox()
        for key, text in CAMERA_MODES:
            self.cam.addItem(text, key)
        if not has_track:
            item = self.cam.model().item(1)
            item.setEnabled(False)
            item.setToolTip("Turn on Record camera and play the runs to record a camera path")
        form.addRow("Camera", self.cam)
        self.layout_box = QComboBox()
        for key, text in LAYOUTS:
            self.layout_box.addItem(text, key)
        form.addRow("Layout", self.layout_box)
        self.speed = QComboBox()
        for v, text in SPEEDS:
            self.speed.addItem(text, v)
        self.speed.setCurrentIndex(2)
        self.speed.currentIndexChanged.connect(self._update_estimate)
        form.addRow("Playback speed", self.speed)
        self.title = QLineEdit("DCA vs WM vs DCA + WM")
        form.addRow("Title", self.title)
        self.subtitle = QLineEdit(f"{scene_title(scene)}  ·  sensor {sensor}  ·  world model {model}")
        form.addRow("Subtitle", self.subtitle)
        out = Path(out_dir) / f"{scene.name}_{sensor}_{model}.mp4"
        self.path = QLineEdit(str(out))
        browse = QPushButton("Browse…"); browse.clicked.connect(self._browse)
        row = QHBoxLayout(); row.addWidget(self.path, 1); row.addWidget(browse)
        form.addRow("Output file", self._wrap(row))
        self.hold = QCheckBox(f"Hold {HOLD_S:.0f} s on each collision"); self.hold.setChecked(True)
        self.hold.toggled.connect(self._update_estimate)
        form.addRow("", self.hold)
        self.estimate = QLabel(); self.estimate.setStyleSheet(f"color:{MUTED};")
        form.addRow("", self.estimate)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.ok = buttons.addButton("Export", QDialogButtonBox.AcceptRole)
        buttons.accepted.connect(self.accept); buttons.rejected.connect(self.reject)
        v = QVBoxLayout(self); v.addLayout(form); v.addSpacing(6); v.addWidget(buttons)
        self._update_estimate()

    @staticmethod
    def _wrap(layout):
        w = QWidget(); layout.setContentsMargins(0, 0, 0, 0); w.setLayout(layout)
        return w

    def _browse(self):
        p, _ = QFileDialog.getSaveFileName(self, "Output file", self.path.text(), "MP4 video (*.mp4)")
        if p:
            self.path.setText(p)

    def _selected(self):
        return [i for i, cb in enumerate(self.method_checks) if cb.isChecked()]

    def _update_estimate(self):
        sel = self._selected()
        self.ok.setEnabled(bool(sel))
        if not sel:
            self.estimate.setText("Select at least one method.")
            return
        sec = estimate_seconds([self.runs[i] for i in sel], self.speed.currentData(), self.fps.currentData(),
                               self.hold.isChecked())
        self.estimate.setText(f"Video length {sec:.0f} s")

    def options(self):
        return ExportOptions(methods=self._selected(), size=self.res.currentData(), fps=self.fps.currentData(),
                             camera=self.cam.currentData(), layout=self.layout_box.currentData(),
                             speed=self.speed.currentData(), title=self.title.text().strip(),
                             subtitle=self.subtitle.text().strip(), path=self.path.text().strip(),
                             hold=self.hold.isChecked())


# ------------------------------------------------------------------ rendering
class _Tile:
    def __init__(self, scene, runs_colors, size, sensor, ui_scale, chase):
        self.pl = pv.Plotter(off_screen=True, window_size=size)
        self.pl.enable_anti_aliasing("msaa", multi_samples=8)
        (run, color), rest = runs_colors[0], runs_colors[1:]
        self.view = SceneView(self.pl, scene, color, ui_scale)
        self.view.set_run(run)
        for r, c in rest:
            self.view.add_overlay_run(r, c)
        self.view.set_chase(chase)
        self.sensor = sensor
        self.size = size

    def render(self, t, layers, cam):
        set_camera(self.pl, cam)
        self.view.update(t, layers, self.sensor)
        self.pl.render()                          # screenshot() alone returns the first frame again
        img = self.pl.screenshot(return_img=True)
        return np.ascontiguousarray(img[:, :, :3])

    def close(self):
        self.pl.close()


def _font(px, bold=False):
    f = QFont("Segoe UI"); f.setPixelSize(max(8, int(px))); f.setBold(bold)
    return f


def _chip(p, right, cy, text, color, s):
    p.setFont(_font(15 * s, True))
    w = p.fontMetrics().horizontalAdvance(text) + 22 * s
    r = QRectF(right - w, cy - 13 * s, w, 26 * s)
    bg = QColor(color); bg.setAlpha(28)
    p.setPen(Qt.NoPen); p.setBrush(bg); p.drawRoundedRect(r, 13 * s, 13 * s)
    p.setPen(QColor(color)); p.drawText(r, Qt.AlignCenter, text)


def export_video(parent, opts, scene, runs, layers, sensor, cams, track):
    """Render and write the video. Returns (ok, path or error text; '' when cancelled)."""
    sel = [i for i in opts.methods if runs[i] is not None]
    if not sel:
        return False, "No simulated method selected."
    path = Path(opts.path)
    path.parent.mkdir(parents=True, exist_ok=True)
    W, H = opts.size
    s = H / 1080
    pad, title_h, head_h = int(18 * s), int(92 * s), int(46 * s)
    strip_h = int(190 * s) if opts.layout == "grid_strip" else 0
    overlay = opts.layout == "overlay"
    n_tiles = 1 if overlay else len(sel)
    tw = (W - pad * (n_tiles + 1)) // n_tiles // 2 * 2
    th = (H - title_h - head_h - strip_h - pad * (2 if strip_h else 1)) // 2 * 2
    lay = dict(layers)
    if overlay:                                   # plans and forecasts belong to one run only
        lay.update(plan=False, cem=False, tube=False)
    ui = th / 560
    chase = opts.camera == "chase"
    if overlay:
        tiles = [_Tile(scene, [(runs[i], METHODS[i].color) for i in sel], (tw, th), sensor, ui, chase)]
    else:
        tiles = [_Tile(scene, [(runs[i], METHODS[i].color)], (tw, th), sensor, ui, chase) for i in sel]
    tile_idx = [sel[0]] if overlay else sel
    sel_runs = [runs[i] for i in sel]
    times = frame_times(sel_runs, opts.speed, opts.fps, opts.hold)
    t_end = max(r.end for r in sel_runs)

    dlg = QProgressDialog("Rendering video…", "Cancel", 0, len(times), parent)
    dlg.setWindowTitle("Export video"); dlg.setWindowModality(Qt.WindowModal); dlg.setMinimumDuration(0)
    writer = imageio.get_writer(str(path), fps=opts.fps, codec="libx264", quality=8, pixelformat="yuv420p",
                                macro_block_size=2, ffmpeg_log_level="error")
    frame = QImage(W, H, QImage.Format_RGB888)
    cancelled = False
    try:
        for n, (t, holding) in enumerate(times):
            if n % 2 == 0:
                dlg.setValue(n)
                QApplication.processEvents()
                if dlg.wasCanceled():
                    cancelled = True
                    break
            vt = n / opts.fps
            frame.fill(QColor("#ffffff"))
            p = QPainter(frame); p.setRenderHint(QPainter.Antialiasing); p.setRenderHint(QPainter.TextAntialiasing)
            # title band
            p.setPen(QColor(INK)); p.setFont(_font(34 * s, True))
            p.drawText(QRectF(pad, 10 * s, W * 0.7, 46 * s), Qt.AlignLeft | Qt.AlignVCenter, opts.title)
            p.setPen(QColor(MUTED)); p.setFont(_font(20 * s))
            p.drawText(QRectF(pad, 54 * s, W * 0.75, 30 * s), Qt.AlignLeft | Qt.AlignVCenter, opts.subtitle)
            p.setPen(QColor(INK)); f = _font(26 * s, True); f.setFamily("Consolas"); p.setFont(f)
            clock = f"t = {t:5.2f} s"
            p.drawText(QRectF(W * 0.6, 10 * s, W * 0.4 - pad, 46 * s), Qt.AlignRight | Qt.AlignVCenter, clock)
            note = []
            if opts.speed != 1.0:
                note.append(f"playback {dict(SPEEDS)[opts.speed]}")
            if holding:
                note.append("paused on collision")
            if overlay and len(sel) > 1:
                note.append(f"obstacles as in the {METHODS[sel[0]].label} run")
            if note:
                p.setPen(QColor(RED if holding else MUTED)); p.setFont(_font(18 * s, holding))
                p.drawText(QRectF(W * 0.45, 54 * s, W * 0.55 - pad, 30 * s), Qt.AlignRight | Qt.AlignVCenter,
                           "  ·  ".join(note))
            # tiles
            for k, (tile, i) in enumerate(zip(tiles, tile_idx)):
                x0, y0 = pad + k * (tw + pad), title_h
                if opts.camera == "recorded" and track:
                    cam = recorded_camera(track, t)
                elif opts.camera == "orbit":
                    cam = orbit_camera(cams[i], ORBIT_DEG_S * vt)
                elif opts.camera == "chase":
                    tile.view.update(t, lay, sensor)
                    cam = tile.view.chase(t)
                else:
                    cam = cams[i]
                img = tile.render(t, lay, cam)
                qi = QImage(img.data, img.shape[1], img.shape[0], 3 * img.shape[1], QImage.Format_RGB888)
                p.drawImage(QPointF(x0, y0 + head_h), qi)
                p.setPen(QColor("#dfe4ea")); p.setBrush(Qt.NoBrush)
                p.drawRect(QRectF(x0, y0 + head_h, tw, th))
                heads = [(j, runs[j]) for j in sel] if overlay else [(i, runs[i])]
                cx = x0
                for j, R in heads:
                    m = METHODS[j]
                    p.setPen(Qt.NoPen); p.setBrush(QColor(m.color))
                    p.drawEllipse(QPointF(cx + 8 * s, y0 + head_h / 2), 7 * s, 7 * s)
                    p.setPen(QColor(INK)); p.setFont(_font(22 * s, True))
                    p.drawText(QRectF(cx + 22 * s, y0, tw, head_h), Qt.AlignLeft | Qt.AlignVCenter, m.label)
                    adv = p.fontMetrics().horizontalAdvance(m.label)
                    state, text = R.status(t)
                    if overlay:
                        p.setPen(QColor(STATUS_COLOR.get(state, MUTED))); p.setFont(_font(16 * s, True))
                        p.drawText(QRectF(cx + 30 * s + adv, y0, tw, head_h), Qt.AlignLeft | Qt.AlignVCenter, text)
                        cx += 30 * s + adv + p.fontMetrics().horizontalAdvance(text) + 34 * s
                    else:
                        p.setPen(QColor(MUTED)); p.setFont(_font(16 * s))
                        p.drawText(QRectF(cx + 34 * s + adv, y0, tw * 0.6, head_h), Qt.AlignLeft | Qt.AlignVCenter,
                                   m.subtitle)
                        _chip(p, x0 + tw, y0 + head_h / 2, text, STATUS_COLOR.get(state, MUTED), s)
            # clearance strip
            if strip_h:
                r = QRectF(pad, H - strip_h - pad * 0.6, W - 2 * pad, strip_h)
                p.setPen(QColor(INK)); p.setFont(_font(17 * s, True))
                p.drawText(QRectF(r.left(), r.top(), W, 24 * s), Qt.AlignLeft | Qt.AlignVCenter,
                           "Clearance to the nearest obstacle")
                lx = r.left() + 330 * s
                for i in sel:
                    m = METHODS[i]
                    p.setPen(Qt.NoPen); p.setBrush(QColor(m.color))
                    p.drawRoundedRect(QRectF(lx, r.top() + 9 * s, 22 * s, 5 * s), 2, 2)
                    p.setPen(QColor(INK)); p.setFont(_font(16 * s))
                    p.drawText(QRectF(lx + 28 * s, r.top(), 200 * s, 24 * s), Qt.AlignLeft | Qt.AlignVCenter, m.label)
                    lx += 40 * s + p.fontMetrics().horizontalAdvance(m.label) + 18 * s
                paint_strip(p, QRectF(r.left(), r.top() + 26 * s, r.width(), r.height() - 26 * s), sel_runs, t,
                            t_end, None, [METHODS[i].color for i in sel], scale=s * 1.3)
            p.end()
            buf = np.frombuffer(frame.constBits(), np.uint8).reshape(H, frame.bytesPerLine())[:, :W * 3]
            writer.append_data(buf.reshape(H, W, 3))
    except Exception as e:                                 # noqa: BLE001 - shown to the user
        cancelled = True
        err = f"{type(e).__name__}: {e}"
    else:
        err = ""
    finally:
        writer.close()
        for tile in tiles:
            tile.close()
        dlg.close()
    if cancelled:
        path.unlink(missing_ok=True)
        return False, err
    return True, str(path)
