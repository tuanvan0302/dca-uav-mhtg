"""Clearance-over-time strip. It is also the timeline: click or drag to move the playhead.

The same painter draws the strip under the videos (paint_strip on a QImage)."""
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from demoapp.config import COBALT, MUTED, RED

Y_MAX = 3.0           # clearance axis top (m); larger values are drawn at the top
Y_MIN = -0.25
SAFE = 0.5


def paint_strip(p, rect, runs, t, t_end, solo=None, colors=(), scale=1.0, dim_future=True):
    """Draw the strip into rect. runs: list of RunResult or None; colors: one per run."""
    s = scale
    p.save()
    p.setRenderHint(QPainter.Antialiasing)
    f = QFont("Segoe UI"); f.setPixelSize(max(9, int(11 * s))); p.setFont(f)
    left, right, top, bottom = 44 * s, 10 * s, 8 * s, 18 * s
    pr = QRectF(rect.left() + left, rect.top() + top, rect.width() - left - right, rect.height() - top - bottom)
    t_end = max(t_end, 1e-6)

    def X(tt):
        return pr.left() + pr.width() * min(max(tt / t_end, 0.0), 1.0)

    def Y(c):
        c = min(max(c, Y_MIN), Y_MAX)
        return pr.bottom() - pr.height() * (c - Y_MIN) / (Y_MAX - Y_MIN)

    # bands: collision (< 0) and inside the 0.5 m margin
    p.fillRect(QRectF(pr.left(), Y(0), pr.width(), Y(Y_MIN) - Y(0)), QColor(198, 40, 40, 34))
    p.fillRect(QRectF(pr.left(), Y(SAFE), pr.width(), Y(0) - Y(SAFE)), QColor(230, 150, 30, 30))
    p.setPen(QPen(QColor("#e3e7ec"), 1))
    for c in (1.0, 2.0, 3.0):
        p.drawLine(QPointF(pr.left(), Y(c)), QPointF(pr.right(), Y(c)))
    p.setPen(QPen(QColor(RED), 1, Qt.DashLine))
    p.drawLine(QPointF(pr.left(), Y(0)), QPointF(pr.right(), Y(0)))
    p.setPen(QPen(QColor("#c98a1a"), 1, Qt.DotLine))
    p.drawLine(QPointF(pr.left(), Y(SAFE)), QPointF(pr.right(), Y(SAFE)))
    # axis labels
    p.setPen(QColor(MUTED))
    for c, lab in ((0.0, "0"), (SAFE, "0.5"), (1.0, "1"), (2.0, "2"), (3.0, "3 m")):
        p.drawText(QRectF(rect.left(), Y(c) - 7 * s, left - 6 * s, 14 * s), Qt.AlignRight | Qt.AlignVCenter, lab)
    step = 5 if t_end <= 40 else 10
    for k in range(0, int(t_end) + 1, step):
        x = X(k)
        p.setPen(QPen(QColor("#e3e7ec"), 1)); p.drawLine(QPointF(x, pr.top()), QPointF(x, pr.bottom()))
        p.setPen(QColor(MUTED))
        p.drawText(QRectF(x - 20 * s, pr.bottom() + 2 * s, 40 * s, 14 * s), Qt.AlignCenter, f"{k} s")
    # one line per method; the part after the playhead is faded
    for i, R in enumerate(runs):
        if R is None:
            continue
        col = QColor(colors[i])
        alpha = 255 if solo is None or solo == i else 70
        ts, cs = R.series()
        path = QPainterPath(QPointF(X(ts[0]), Y(cs[0])))
        for a, b in zip(ts[1:], cs[1:]):
            path.lineTo(X(a), Y(b))
        p.save()
        p.setBrush(Qt.NoBrush)
        p.setClipRect(QRectF(pr.left() - 2, rect.top(), X(t) - pr.left() + 2, rect.height()))
        col.setAlpha(alpha); p.setPen(QPen(col, 2.0 * s)); p.drawPath(path)
        p.restore()
        if dim_future:
            p.save()
            p.setBrush(Qt.NoBrush)
            p.setClipRect(QRectF(X(t), rect.top(), rect.right() - X(t), rect.height()))
            c2 = QColor(colors[i]); c2.setAlpha(int(alpha * 0.3)); p.setPen(QPen(c2, 1.6 * s)); p.drawPath(path)
            p.restore()
        if R.contact_t is not None:                     # red cross at the first contact
            x, y, d = X(R.contact_t), Y(min(R.clear_at(R.contact_t), 0.0)), 4.5 * s
            c3 = QColor(RED); c3.setAlpha(alpha if R.contact_t <= t + 1e-9 or not dim_future else int(alpha * 0.4))
            p.setPen(QPen(c3, 2.2 * s))
            p.drawLine(QPointF(x - d, y - d), QPointF(x + d, y + d)); p.drawLine(QPointF(x - d, y + d), QPointF(x + d, y - d))
    # playhead
    col = QColor(colors[solo]) if solo is not None and solo < len(colors) else QColor(COBALT)
    x = X(t)
    p.setPen(QPen(col, 2.0 * s)); p.drawLine(QPointF(x, rect.top() + 2 * s), QPointF(x, pr.bottom()))
    p.setBrush(col); p.setPen(Qt.NoPen)
    p.drawEllipse(QPointF(x, rect.top() + 4 * s), 4.5 * s, 4.5 * s)
    p.restore()


class ClearanceStrip(QWidget):
    seeked = Signal(float)

    def __init__(self, colors, parent=None):
        super().__init__(parent)
        self.colors = list(colors)
        self.runs = [None] * len(self.colors)
        self.t, self.t_end, self.solo = 0.0, 20.0, None
        self.setMinimumHeight(92)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Clearance to the nearest obstacle over time. Click or drag to scrub.")

    def set_state(self, runs, t, t_end, solo):
        self.runs, self.t, self.t_end, self.solo = list(runs), float(t), float(t_end), solo
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#ffffff"))
        if not any(r is not None for r in self.runs):
            p.setPen(QColor(MUTED))
            f = QFont("Segoe UI"); f.setPixelSize(12); p.setFont(f)
            p.drawText(self.rect(), Qt.AlignCenter, "Clearance over time appears here after Run all")
            return
        paint_strip(p, QRectF(self.rect()), self.runs, self.t, self.t_end, self.solo, self.colors)

    def _seek(self, x):
        left, right = 44, 10
        w = max(self.width() - left - right, 1)
        f = min(max((x - left) / w, 0.0), 1.0)
        self.seeked.emit(f * self.t_end)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._seek(e.position().x())

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.LeftButton:
            self._seek(e.position().x())
