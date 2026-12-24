"""Settings of the demo app: the methods shown, sensors, world models, planner options, colours."""
import json
from dataclasses import dataclass

from uavnav.paths import DATA_DIR, REPORTS_DIR


@dataclass(frozen=True)
class MethodView:
    key: str            # method key in uavnav.configs
    label: str          # display name in the app and in videos
    subtitle: str
    color: str          # hex colour of the method (paths, UAV, chart line)
    hotkey: str         # replays this view alone


METHODS = (
    MethodView("dca", "DCA", "Kalman forecast + DCA", "#1f63b0", "Q"),
    MethodView("wm_cem", "WM", "World-model CEM only, no DCA", "#7b4fa8", "W"),
    MethodView("dca_wm", "DCA + WM", "World-model forecast + CEM + DCA", "#1d7f33", "E"),
)

# (sensor name for uavnav.sensing.parse_sensor, display name)
SENSORS = (("sphere10", "Sphere 10 m"), ("sphere5", "Sphere 5 m"), ("fan10", "Fan 10 m"),
           ("fan5", "Fan 5 m"), ("full", "Full"))
DEFAULT_SENSOR = "sphere10"

# (display name, model set passed to run_episode). v1 is the released model, the one of
# the frozen P10 setting; v2 is the retrained model of P7.3.
WORLD_MODELS = (("v1", "v1"), ("v2", "v2"))

FROZEN_CONFIG = DATA_DIR / "frozen_config_p10.json"
VIDEO_DIR = REPORTS_DIR / "videos" / "app"


def planner_options():
    """Frozen planner settings of step P10 (data/frozen_config_p10.json)."""
    fz = json.loads(FROZEN_CONFIG.read_text(encoding="utf-8"))
    return dict(dca_iters=fz["N"], rho_quantile=fz["rho_quantile"], rho_cap=fz["rho_cap"], K=fz["K"],
                gamma_v=fz["gamma_v"], cem_period=fz["cem_period"], seed=fz["seed"],
                rho_scale=bool(fz.get("rho_scale", True)))


# obstacle kinds (uavnav.agents.KIND_NAMES) -> display name and colour
KIND_LABEL = {"static": "floating object", "constant_velocity": "crossing drone", "patrol": "patrol drone",
              "cooperative": "cooperative drone", "territorial": "territorial bird", "pillar": "pillar"}
KIND_COLOR = {"static": "#8a8f98", "constant_velocity": "#6b7a90", "patrol": "#3d6fd6",
              "cooperative": "#1f9e86", "territorial": "#e07b1f", "pillar": "#8a7663"}

# interface colours
INK = "#111827"
MUTED = "#525c69"
COBALT = "#1240e0"
RED = "#c62828"
CEM_COLOR = "#7b4fa8"
MEMORY_COLOR = "#2f5fd0"
VIEW_BG = "#f7f9fb"
