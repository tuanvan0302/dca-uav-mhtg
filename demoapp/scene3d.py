"""3D scene of one view, drawn with PyVista. The same class draws the app views (Qt) and the
tiles of the exported video (off-screen), so a video shows exactly what the app shows.

What is drawn
  floor with a 2 m grid, x ticks, start and goal; the tunnel ceiling when the scene has one
  pillars (faint until the UAV has sensed them), moving obstacles coloured by kind
  tunnel walls: the wall on the camera side is drawn see-through (cut-away)
  hidden obstacles kept in memory: the true object faint + a blue wireframe where the
  planner believes it is
  the UAV (a small quadrotor pointing along its heading; red after its first contact)
  layers (switchable): flown path, DCA plan (next 4 s), CEM coarse path, forecast tubes
  (the obstacle forecasts DCA used, next 2 s: tube radius = obstacle radius + rho, i.e.
  what DCA keeps clear of besides its 0.5 m margin; dots at +1 s and +2 s), 0.5 m safety
  rings, sensor range, ground shadows and drop lines, labels
"""
import math

import numpy as np
import pyvista as pv
import vtk

from demoapp.config import CEM_COLOR, KIND_COLOR, KIND_LABEL, MEMORY_COLOR, MUTED, RED, VIEW_BG
from demoapp.scenes import flight_ceiling
from uavnav.agents import KIND_NAMES
from uavnav.sensing import FAN_FOV

LAYERS = (("path", "Flown path"), ("plan", "DCA plan, next 4 s"), ("cem", "CEM coarse path (WM)"),
          ("tube", "Forecast tubes ρ, next 2 s"), ("ring", "Safety margin 0.5 m"), ("sensor", "Sensor range"),
          ("shadow", "Ground shadows"), ("label", "Labels"))
DEFAULT_LAYERS = {k: k != "ring" for k, _ in LAYERS}
SAFE = 0.5            # safety margin d_safe (m)
GHOST = 0.13          # opacity of objects the UAV has not sensed yet
FADED = 0.35          # opacity of moving objects that are out of sight now
CUTAWAY = 0.16        # opacity of the tunnel wall on the camera side
LABEL_RANGE = 5.0     # label moving objects within this distance of the UAV (m)
UAV_SCALE = 1.8       # UAV glyph scale in the overview cameras (1.3 in the chase camera)
TUBE_STEPS = 8        # forecast tubes cover the next 8 steps (2 s); rho reaches ~2 m at 4 s and a
                      # 4 s tube would fill the whole tunnel


def rgb(hex_color):
    return tuple(int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))


def _empty():
    m = pv.PolyData()
    m.points = np.zeros((1, 3))                # one point, no cells: draws nothing
    return m


def circles(centers, radii, n=40):
    """Horizontal circles as one polyline mesh."""
    centers = np.asarray(centers, float).reshape(-1, 3)
    if len(centers) == 0:
        return _empty()
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([np.cos(a), np.sin(a), np.zeros(n)], -1)
    pts = (centers[:, None, :] + np.asarray(radii, float).reshape(-1, 1, 1) * ring[None]).reshape(-1, 3)
    idx = np.arange(len(centers))[:, None] * n
    cells = np.hstack([np.full((len(centers), 1), n + 1), idx + np.arange(n)[None], idx]).ravel()
    return pv.PolyData(pts, lines=cells)


def discs(centers, radii, n=32):
    """Filled horizontal discs as one polygon mesh."""
    centers = np.asarray(centers, float).reshape(-1, 3)
    if len(centers) == 0:
        return _empty()
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([np.cos(a), np.sin(a), np.zeros(n)], -1)
    pts = (centers[:, None, :] + np.asarray(radii, float).reshape(-1, 1, 1) * ring[None]).reshape(-1, 3)
    idx = np.arange(len(centers))[:, None] * n
    faces = np.hstack([np.full((len(centers), 1), n), idx + np.arange(n)[None]]).ravel()
    return pv.PolyData(pts, faces=faces)


def segments(a, b):
    a = np.asarray(a, float).reshape(-1, 3); b = np.asarray(b, float).reshape(-1, 3)
    if len(a) == 0:
        return _empty()
    pts = np.empty((2 * len(a), 3)); pts[0::2] = a; pts[1::2] = b
    i = np.arange(len(a)) * 2
    return pv.PolyData(pts, lines=np.stack([np.full(len(a), 2), i, i + 1], 1).ravel())


def polyline(points):
    points = np.asarray(points, float).reshape(-1, 3)
    if len(points) < 2:
        return _empty()
    return pv.PolyData(points, lines=np.r_[len(points), np.arange(len(points))])


def points(pts):
    pts = np.asarray(pts, float).reshape(-1, 3)
    return pv.PolyData(pts) if len(pts) else _empty()


def tubes(paths, radii, n_sides=18):
    """Tubes along polylines with a radius per point (one merged mesh)."""
    parts = []
    for P, R in zip(paths, radii):
        P = np.asarray(P, float)
        if len(P) < 2:
            continue
        line = polyline(P)
        line.point_data["radius"] = np.asarray(R, float)
        parts.append(line.tube(scalars="radius", absolute=True, n_sides=n_sides, capping=True))
    return pv.merge(parts) if parts else _empty()


class Label3D:
    """Text anchored at a world point and drawn on top of the scene (never hidden behind
    geometry); hidden when the point is behind the camera."""

    def __init__(self, renderer, text, color, size, bold=False):
        a = vtk.vtkTextActor()
        a.SetInput(text)
        tp = a.GetTextProperty()
        tp.SetFontSize(int(round(size))); tp.SetColor(*rgb(color)); tp.SetBold(bold)
        tp.SetJustificationToCentered(); tp.SetVerticalJustificationToBottom()
        tp.SetBackgroundColor(1, 1, 1); tp.SetBackgroundOpacity(0.75)
        a.GetPositionCoordinate().SetCoordinateSystemToWorld()
        renderer.AddViewProp(a)
        self.a, self.ren, self.xyz, self.on = a, renderer, np.zeros(3), True

    def SetInput(self, text):
        self.a.SetInput(text)

    def SetPosition(self, x, y, z):
        self.xyz = np.array([x, y, z], float)
        self.a.GetPositionCoordinate().SetValue(x, y, z)
        self._apply()

    def SetVisibility(self, on):
        self.on = bool(on)
        self._apply()

    def GetVisibility(self):
        return self.on

    def _apply(self):
        cam = self.ren.GetActiveCamera()
        front = float(np.dot(self.xyz - np.asarray(cam.GetPosition()), np.asarray(cam.GetDirectionOfProjection()))) > 0.3
        self.a.SetVisibility(self.on and front)


def uav_mesh():
    """Small quadrotor in its body frame (x forward), about 1 m across."""
    parts = [pv.Box(bounds=(-0.09, 0.09, -0.07, 0.07, -0.04, 0.04)),
             pv.Cone(center=(0.15, 0, 0), direction=(1, 0, 0), height=0.12, radius=0.045, resolution=12)]
    for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        parts.append(pv.Cylinder(center=(0.13 * sx, 0.13 * sy, 0), direction=(sx, sy, 0), radius=0.022,
                                 height=0.36, resolution=8))
        parts.append(pv.Cylinder(center=(0.26 * sx, 0.26 * sy, 0.03), direction=(0, 0, 1), radius=0.15,
                                 height=0.025, resolution=28))
    return pv.merge(parts)


# ---------------------------------------------------------------- cameras
def get_camera(pl):
    c = pl.camera
    return dict(position=tuple(c.position), focal_point=tuple(c.focal_point), view_up=tuple(c.up),
                view_angle=float(c.view_angle))


def set_camera(pl, cam):
    c = pl.camera
    c.position, c.focal_point, c.up = cam["position"], cam["focal_point"], cam["view_up"]
    c.view_angle = cam.get("view_angle", 30.0)
    pl.renderer.ResetCameraClippingRange()


def lerp_camera(a, b, f):
    out = {k: tuple((1 - f) * np.asarray(a[k]) + f * np.asarray(b[k])) for k in ("position", "focal_point", "view_up")}
    out["view_angle"] = (1 - f) * a.get("view_angle", 30.0) + f * b.get("view_angle", 30.0)
    return out


def chase_camera(p, h, y_limit=None):
    """Camera behind and above the UAV, looking along its heading h (unit, horizontal).
    y_limit: keep the camera inside |y| <= y_limit (tunnels: stay between the walls)."""
    h3 = np.array([h[0], h[1], 0.0])
    pos = p - 5.0 * h3 + np.array([0, 0, 3.4])
    if y_limit is not None:
        pos[1] = float(np.clip(pos[1], -y_limit, y_limit))
    return dict(position=tuple(pos), focal_point=tuple(p + 3.5 * h3 - np.array([0, 0, 0.6])), view_up=(0, 0, 1),
                view_angle=42.0)


# ---------------------------------------------------------------- the scene
class SceneView:
    def __init__(self, plotter, scene, color, ui_scale=1.0):
        self.pl = plotter
        self.color = color
        self.s = ui_scale
        self.scene = scene
        self.run = None
        self.message = ""
        world = scene.make_world()
        self.kinds = [KIND_NAMES[int(k)] for k in world.S["kind"]]
        self.r = np.asarray(world.r, float)
        self.vert = np.asarray(world.vert, bool)
        self.c0 = np.array([world.pos(i, 0.0) for i in range(len(self.r))]).reshape(-1, 3)
        self.moving = np.where(~self.vert)[0]
        self.pillars = np.where(self.vert)[0]
        self.wall_side = np.zeros(len(self.r), int)          # -1 / +1: tunnel wall pillar on that side
        if "tunnel_half_width" in (scene.meta or {}):
            w = float(scene.meta["tunnel_half_width"])
            for i in self.pillars:
                if abs(abs(self.c0[i][1]) - w) < 0.05:
                    self.wall_side[i] = int(np.sign(self.c0[i][1]))
        self.z_ceil = flight_ceiling(scene)
        self.tunnel = "z_ceil" in (scene.meta or {})
        self.half_w = float((scene.meta or {}).get("tunnel_half_width", 5.0))
        self.start, self.goal = np.asarray(scene.start, float), np.asarray(scene.goal, float)
        self.length = max(20, 2 * math.ceil(self.goal[0] / 2 - 1e-6))      # drawn x range (m), even
        plotter.set_background(VIEW_BG)
        self._build_static()
        self._build_dynamic()

    # ---- building
    def _add(self, mesh, **kw):
        kw.setdefault("lighting", False)
        kw.setdefault("reset_camera", False)
        return self.pl.add_mesh(mesh, **kw)

    def _text3d(self, text, color, size, bold=False):
        lab = Label3D(self.pl.renderer, text, color, size * self.s, bold)
        self.all_labels.append(lab)
        return lab

    def _build_static(self):
        s, n = self.s, self.length
        self.all_labels = []
        yw = self.half_w + 1.0 if self.tunnel else 8.0
        self._add(pv.Plane(center=(n / 2, 0, 0), direction=(0, 0, 1), i_size=n + 1, j_size=2 * yw), color="#e7ece3")
        ys = np.arange(-math.floor(yw / 2) * 2, yw, 2.0)
        grid = [segments([(x, -yw, .003) for x in range(0, n + 1, 2)], [(x, yw, .003) for x in range(0, n + 1, 2)]),
                segments([(0, y, .003) for y in ys], [(n, y, .003) for y in ys])]
        self._add(pv.merge(grid), color="#d1d9cb", line_width=1)
        ticks = np.array([(x, -yw - 0.6, 0) for x in range(0, n + 1, 5)], float)
        self.pl.add_point_labels(ticks, [f"{x} m" for x in range(0, n + 1, 5)], font_size=int(11 * s),
                                 text_color=MUTED, shape=None, show_points=False, always_visible=False,
                                 reset_camera=False)
        if self.tunnel:
            self._add(pv.Plane(center=(n / 2, 0, self.z_ceil), direction=(0, 0, 1), i_size=n, j_size=2 * self.half_w),
                      color="#8fb0e8", opacity=0.10)
            e = [(0, -self.half_w), (n, -self.half_w), (n, self.half_w), (0, self.half_w)]
            self._add(polyline([(x, y, self.z_ceil) for x, y in e + e[:1]]), color="#7f9fd8", line_width=1)
        # start and goal
        self._add(pv.Cube(center=self.start, x_length=.22, y_length=.22, z_length=.22), color="#6b7480")
        self._add(pv.Sphere(radius=.2, center=self.goal), color="#2e9b45", lighting=True)
        self._add(segments([self.goal], [(self.goal[0], self.goal[1], 0)]), color="#7fbf86", line_width=1.5)
        self.goal_label = self._text3d("goal", "#1a5e2a", 12)
        self.goal_label.SetPosition(*(self.goal + [0, 0, .35]))
        # pillars (vertical columns up to the ceiling)
        self.pillar_actors = {}
        h = self.z_ceil
        for i in self.pillars:
            c = self.c0[i]
            m = pv.Cylinder(center=(c[0], c[1], h / 2), direction=(0, 0, 1), radius=self.r[i], height=h, resolution=28)
            self.pillar_actors[i] = self._add(m, color=KIND_COLOR["pillar"], lighting=True, smooth_shading=True,
                                              specular=0.1, ambient=0.25)
        pr = circles([(self.c0[i][0], self.c0[i][1], .02) for i in self.pillars], self.r[self.pillars] + SAFE)
        self.pillar_rings = self._add(pr, color=RED, opacity=0.45, line_width=1.2)

    def _build_dynamic(self):
        s = self.s
        unit = pv.Sphere(radius=1.0, theta_resolution=28, phi_resolution=18)
        wire = pv.Sphere(radius=1.0, theta_resolution=14, phi_resolution=9)
        self.obj_actors, self.mem_actors, self.labels = {}, {}, {}
        for i in self.moving:
            a = self._add(unit, color=KIND_COLOR[self.kinds[i]], lighting=True, smooth_shading=True, specular=0.35,
                          ambient=0.2)
            a.SetScale(self.r[i]); a.SetPosition(*self.c0[i])
            self.obj_actors[i] = a
            w = self._add(wire, style="wireframe", color=MEMORY_COLOR, line_width=1.6 * s)
            w.SetScale(self.r[i]); w.SetVisibility(False)
            self.mem_actors[i] = w
            self.labels[i] = self._text3d(KIND_LABEL[self.kinds[i]], "#2c3440", 11)
        self.shadow = self._add(_empty(), color="#111827", opacity=0.13)
        self.drops = self._add(_empty(), color="#4b5563", opacity=0.35, line_width=1)
        self.rings = self._add(_empty(), color=RED, opacity=0.5, line_width=1.2)
        self.tube_fill = self._add(_empty(), color="#3d6fd6", opacity=0.13, lighting=True)  # no smooth_shading:
        # it makes PyVista draw a copy of the (empty) mesh, so in-place updates would not show
        self.tube_line = self._add(_empty(), color="#2a55b8", opacity=0.9, point_size=6 * s,
                                   render_points_as_spheres=True)
        self.tube_axis = self._add(_empty(), color="#2a55b8", opacity=0.6, line_width=1.5)
        self.path_shadow = self._add(_empty(), color="#111827", opacity=0.12, line_width=3 * s)
        self.path = self._add(_empty(), color=self.color, line_width=4 * s, render_lines_as_tubes=True)
        self.plan_line = self._add(_empty(), color=self.color, opacity=0.75, line_width=2 * s)
        self.plan_pts = self._add(_empty(), color=self.color, opacity=0.9, point_size=5 * s,
                                  render_points_as_spheres=True)
        self.cem = self._add(_empty(), color=CEM_COLOR, point_size=9 * s, render_points_as_spheres=True)
        self.sensor = self._add(_empty(), color="#6b7480", opacity=0.4, line_width=1.2)
        self.uav = self._add(uav_mesh(), color=self.color, lighting=True, smooth_shading=True, specular=0.4)
        self.uav.SetScale(UAV_SCALE)
        self.uav.SetPosition(*self.start)
        self.hit_mark = self._add(pv.Sphere(radius=.55, theta_resolution=16, phi_resolution=10), style="wireframe",
                                  color=RED, line_width=2 * s)
        self.hit_mark.SetVisibility(False)
        self.hit_label = self._text3d("COLLISION", RED, 13, bold=True)
        self.hit_label.SetVisibility(False)
        self.extra = []                                  # other runs drawn in the same view (overlay video)
        self._uav_pos = np.asarray(self.start, float)
        self._tube_key, self._tube_has = None, False
        self.dim = self._overlay_2d((1, 1, 1), 0.58)
        self.msg = vtk.vtkTextActor()
        tp = self.msg.GetTextProperty()
        tp.SetFontSize(int(15 * s)); tp.SetColor(*rgb(MUTED)); tp.SetJustificationToCentered()
        tp.SetVerticalJustificationToCentered(); tp.SetBackgroundColor(1, 1, 1); tp.SetBackgroundOpacity(0.92)
        tp.SetFrame(True); tp.SetFrameColor(*rgb("#dfe4ea"))
        self.msg.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        self.msg.SetPosition(0.5, 0.9)
        self.pl.renderer.AddViewProp(self.msg)
        self.msg.SetVisibility(False)

    def _overlay_2d(self, color, opacity):
        """Full-viewport 2D rectangle (hidden), used to dim the view."""
        pts = vtk.vtkPoints()
        for x, y in ((0, 0), (1, 0), (1, 1), (0, 1)):
            pts.InsertNextPoint(x, y, 0)
        cells = vtk.vtkCellArray()
        cells.InsertNextCell(4)
        for i in range(4):
            cells.InsertCellPoint(i)
        pd = vtk.vtkPolyData(); pd.SetPoints(pts); pd.SetPolys(cells)
        coord = vtk.vtkCoordinate(); coord.SetCoordinateSystemToNormalizedViewport()
        m = vtk.vtkPolyDataMapper2D(); m.SetInputData(pd); m.SetTransformCoordinate(coord)
        a = vtk.vtkActor2D(); a.SetMapper(m)
        a.GetProperty().SetColor(*color); a.GetProperty().SetOpacity(opacity)
        a.SetVisibility(False)
        self.pl.renderer.AddViewProp(a)
        return a

    def set_dimmed(self, on):
        self.dim.SetVisibility(bool(on))

    def add_overlay_run(self, run, color):
        """Draw another run's flown path and UAV in this view (obstacles stay those of the main run)."""
        s = self.s
        path = self._add(_empty(), color=color, line_width=4 * s, render_lines_as_tubes=True)
        uav = self._add(uav_mesh(), color=color, lighting=True, specular=0.4)
        uav.SetScale(self.uav.GetScale()[0])
        mark = self._add(pv.Sphere(radius=.55, theta_resolution=16, phi_resolution=10), style="wireframe",
                         color=RED, line_width=2 * s)
        mark.SetVisibility(False)
        self.extra.append((run, color, path, uav, mark))

    def _update_extra(self, t, L):
        for run, color, path, uav, mark in self.extra:
            p = run.uav_at(t); h = run.heading_at(t)
            path.mapper.dataset.copy_from(polyline(run.path_until(t)))
            path.SetVisibility(L["path"])
            uav.SetPosition(*p); uav.SetOrientation(0, 0, math.degrees(math.atan2(h[1], h[0])))
            hit = run.hit_by(t)
            uav.GetProperty().SetColor(*rgb(RED if hit else color))
            mark.SetVisibility(hit)
            if hit:
                mark.SetPosition(*run.uav_at(run.contact_t))

    def _build_tubes(self, fc):
        if fc is None or not len(fc[0]):
            return False
        paths, radii, dots = [], [], []
        for gid, C, rho in zip(*fc):
            C = np.asarray(C)[:TUBE_STEPS + 1]
            rho = np.asarray(rho, float)
            rho = np.full(len(C), float(rho)) if rho.ndim == 0 else rho[:len(C)]
            paths.append(C); radii.append(self.r[gid] + rho)
            dots.append(C[4::4])
        self.tube_fill.mapper.dataset.copy_from(tubes(paths, radii))
        self.tube_line.mapper.dataset.copy_from(points(np.vstack(dots)))
        self.tube_axis.mapper.dataset.copy_from(pv.merge([polyline(P) for P in paths]))
        return True

    # ---- per frame
    def apply_cutaway(self):
        """See-through pillars where they hide things (call after the camera moves): the
        tunnel wall on the camera side, and any pillar between the camera and the UAV."""
        cp = np.asarray(self.pl.camera.position)
        cam = cp - np.asarray(self.pl.camera.focal_point)
        near = 0
        if math.atan2(cam[2], math.hypot(cam[0], cam[1])) < math.radians(72) and abs(cam[1]) > 0.3 * math.hypot(cam[0], cam[1]):
            near = int(np.sign(cam[1]))
        blocking = set()
        if len(self.pillars):
            u = self._uav_pos
            sm = cp[None] + np.linspace(0.0, 0.92, 28)[:, None] * (u - cp)[None]     # line of sight to the UAV
            sm = sm[sm[:, 2] <= self.z_ceil]
            if len(sm):
                d = np.linalg.norm(sm[:, None, :2] - self.c0[self.pillars][None, :, :2], axis=2)
                hit = (d < self.r[self.pillars][None] + 0.3).any(axis=0)
                blocking = set(self.pillars[hit].tolist())
        known = getattr(self, "_known", None)
        for i, a in self.pillar_actors.items():
            op = 1.0 if known is None or known[i] else GHOST
            if (near and self.wall_side[i] == near) or i in blocking:
                op = min(op, CUTAWAY)
            a.GetProperty().SetOpacity(op)
        for lab in self.all_labels:
            lab._apply()

    def set_run(self, run):
        self.run = run

    def set_message(self, text):
        self.message = text or ""
        self.msg.SetInput(self.message)
        self.msg.SetVisibility(bool(self.message))

    def update(self, t, layers, sensor_name=None):
        R, L = self.run, layers
        pos = self.c0.copy() if R is None else R.obs_at(t)
        k = 0 if R is None else R.step(t)
        known = np.ones(len(self.r), bool) if R is None else R.ever[k]
        vis = np.ones(len(self.r), bool) if R is None else R.vis[k]
        mem = None if R is None else R.memory_at(t)
        self._known = known
        self._uav_pos = np.asarray(self.start if R is None else R.uav_at(t), float)
        self.apply_cutaway()
        self.pillar_rings.SetVisibility(L["ring"])
        for i in self.moving:
            a = self.obj_actors[i]
            a.SetPosition(*pos[i])
            a.GetProperty().SetOpacity(GHOST if not known[i] else (1.0 if vis[i] else FADED))
            in_mem = bool(mem is not None and mem[0][i] and np.all(np.isfinite(mem[1][i])))
            w = self.mem_actors[i]
            w.SetVisibility(in_mem)
            if in_mem:
                w.SetPosition(*mem[1][i])
            lab = self.labels[i]
            lab.SetVisibility(L["label"] and bool(known[i]))
            at = mem[1][i] if in_mem else pos[i]
            lab.SetInput(KIND_LABEL[self.kinds[i]] + (" (memory)" if in_mem else ""))
            lab.SetPosition(*(at + [0, 0, self.r[i] + 0.18]))
        self.goal_label.SetVisibility(L["label"])
        mv = self.moving
        p = self.start if R is None else R.uav_at(t)
        for i in self.moving:
            if self.labels[i].GetVisibility() and np.linalg.norm(pos[i] - p) > LABEL_RANGE:
                self.labels[i].SetVisibility(False)
        # shadows and drop lines (moving objects + UAV)
        sc = np.vstack([pos[mv] * [1, 1, 0] + [0, 0, .012], [p[0], p[1], .012]])
        self.shadow.mapper.dataset.copy_from(discs(sc, np.r_[self.r[mv], 0.3]))
        self.drops.mapper.dataset.copy_from(segments(np.vstack([pos[mv], p]), sc))
        self.shadow.SetVisibility(L["shadow"]); self.drops.SetVisibility(L["shadow"])
        self.rings.mapper.dataset.copy_from(circles(pos[mv], self.r[mv] + SAFE))
        self.rings.SetVisibility(L["ring"] and len(mv) > 0)
        # UAV
        if R is None:
            h = np.array([1.0, 0.0])
        else:
            h = R.heading_at(t)
        self.uav.SetPosition(*p)
        self.uav.SetOrientation(0, 0, math.degrees(math.atan2(h[1], h[0])))
        hit = R is not None and R.hit_by(t)
        self.uav.GetProperty().SetColor(*rgb(RED if hit else self.color))
        self.hit_mark.SetVisibility(hit); self.hit_label.SetVisibility(hit)
        if hit:
            cp = R.uav_at(R.contact_t)
            self.hit_mark.SetPosition(*cp); self.hit_label.SetPosition(*(cp + [0, 0, .7]))
        if R is None:
            for a in (self.path, self.path_shadow, self.plan_line, self.plan_pts, self.cem, self.tube_fill,
                      self.tube_line, self.tube_axis, self.sensor):
                a.SetVisibility(False)
            return
        self._update_extra(t, L)
        # flown path
        fp = R.path_until(t)
        self.path.mapper.dataset.copy_from(polyline(fp))
        self.path_shadow.mapper.dataset.copy_from(polyline(fp * [1, 1, 0] + [0, 0, .01]))
        self.path.SetVisibility(L["path"]); self.path_shadow.SetVisibility(L["path"] and L["shadow"])
        # DCA plan (methods with DCA): the trajectory being tracked, next 4 s
        plan = R.plan_at(t) if R.key != "wm_cem" else np.zeros((0, 3))
        if len(plan) > 1:                              # starts at the last control step: join it to the UAV
            plan = np.vstack([p, plan[1:17]])
        self.plan_line.mapper.dataset.copy_from(polyline(plan))
        self.plan_pts.mapper.dataset.copy_from(points(plan[1:]))
        on = L["plan"] and len(plan) > 1
        self.plan_line.SetVisibility(on); self.plan_pts.SetVisibility(on)
        # CEM coarse path (every 0.5 s)
        cp = R.coarse_at(t)
        on = L["cem"] and cp is not None and len(cp) > 1
        if on:
            self.cem.mapper.dataset.copy_from(points(cp[1::2]))
        self.cem.SetVisibility(on)
        # forecast tubes DCA used: next 2 s, radius r + rho, dots at +1 s and +2 s
        # (the forecasts change once per control step: rebuild the tubes only then)
        has = False
        if L["tube"]:
            if self._tube_key != (id(R), k):
                self._tube_key = (id(R), k)
                self._tube_has = self._build_tubes(R.forecast(t))
            has = self._tube_has
        for a in (self.tube_fill, self.tube_line, self.tube_axis):
            a.SetVisibility(has)
        # sensor range
        on = L["sensor"] and sensor_name not in (None, "full")
        if on:
            rng = float("".join(ch for ch in sensor_name if ch.isdigit() or ch == "."))
            if sensor_name.startswith("fan"):
                hh = math.atan2(h[1], h[0])
                half = math.radians(FAN_FOV[0])
                arc = [(p[0] + rng * math.cos(hh + a), p[1] + rng * math.sin(hh + a), p[2])
                       for a in np.linspace(-half, half, 33)]
                self.sensor.mapper.dataset.copy_from(polyline([tuple(p)] + arc + [tuple(p)]))
            else:
                self.sensor.mapper.dataset.copy_from(circles([p], [rng], n=96))
        self.sensor.SetVisibility(on)

    # ---- camera
    def set_chase(self, on):
        """Chase camera: life-size UAV and fainter forecast tubes (they surround the camera);
        overview cameras: UAV drawn larger so it reads at scene scale."""
        k = 1.3 if on else UAV_SCALE
        self.uav.SetScale(k)
        for _run, _c, _path, uav, _mark in self.extra:
            uav.SetScale(k)
        self.tube_fill.GetProperty().SetOpacity(0.06 if on else 0.13)

    def _fit_view(self, b, margin=0.05):
        """Zoom so that the box b just fits the viewport (uses the current aspect ratio)."""
        ren, cam = self.pl.renderer, self.pl.camera
        corners = [(x, y, z) for x in b[0:2] for y in b[2:4] for z in b[4:6]]
        for _ in range(4):
            ext = 0.0
            for c in corners:
                ren.SetWorldPoint(c[0], c[1], c[2], 1.0)
                ren.WorldToView()
                vx, vy, _vz = ren.GetViewPoint()
                ext = max(ext, abs(vx), abs(vy))
            if ext <= 1e-6:
                break
            cam.Zoom((1.0 - margin) / ext)
            ren.ResetCameraClippingRange()

    def fit_camera(self, name):
        """Camera preset fitted to the scene and the view's aspect ratio: iso | top | side."""
        yw = self.half_w + 0.8 if self.tunnel else 5.0
        b = (0.0, float(self.length), -yw, yw, 0.0, self.z_ceil if self.tunnel else 7.0)
        xm = 0.5 * self.length
        f = np.array([xm, 0.0, 0.5 * b[5]])
        if name == "top":
            cam = dict(position=(xm, 0, 40), focal_point=(xm, 0, 0), view_up=(0, 1, 0))
        elif name == "side":
            cam = dict(position=(xm, -40, f[2] + 1.0), focal_point=(xm, 0, f[2]), view_up=(0, 0, 1))
        else:
            yaw, pitch = -2.2, 0.78
            d = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
            cam = dict(position=tuple(f + 40 * d), focal_point=tuple(f), view_up=(0, 0, 1))
        cam["view_angle"] = 30.0 if name == "iso" else 20.0
        set_camera(self.pl, cam)
        self.pl.renderer.ResetCamera(b)
        self._fit_view(b, 0.03 if name == "top" else 0.06)
        self.apply_cutaway()
        return get_camera(self.pl)

    def chase(self, t):
        if self.run is None:
            return None
        return chase_camera(self.run.uav_at(t), self.run.heading_at(t, 1.5),
                            self.half_w - 1.2 if self.tunnel else None)
