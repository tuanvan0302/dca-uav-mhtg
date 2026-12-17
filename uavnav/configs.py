"""Method configurations: code key -> what the method uses.

Every method remembers hidden obstacles by default (memory="auto"), with the same
mechanism as its forecaster: constant-velocity Kalman coasting for "kalman", latent
rollout for "ocwm", the simulator law for "ideal". Memory is only active with a limited
sensor. The *_nomem / *_cvmem methods are ablations of the memory.
"""
from dataclasses import dataclass

from uavnav.planning.dca import PlannerParams
from uavnav.scenes import Z_CEIL, Z_CRUISE

RHO_CAP = 0.6   # cap on rho_k fed to DCA (m), shared by every non-ideal method; chosen on the validation scenes
DEFAULT_K = 16          # DCA horizon (steps of 0.25 s)
DEFAULT_GAMMA_V = 30.0  # terminal velocity weight


DEFAULT_TAU0 = 1000.0   # initial DCA penalty: with an iteration cap the penalty must bind from the first iteration


def planner_params(K=DEFAULT_K, gamma_v=DEFAULT_GAMMA_V, **overrides):
    """Standard DCA parameters: flight band 0.8-10 m (soft, weight 20), cruise altitude
    5 m (weight 1), fixed objective weights, initial penalty DEFAULT_TAU0."""
    kw = dict(z_ceil=Z_CEIL, w_band=20.0, z_cruise=Z_CRUISE, w_cruise=1.0, K=K, gamma_v=gamma_v,
              tau0=DEFAULT_TAU0)
    kw.update(overrides)
    return PlannerParams(**kw)


@dataclass(frozen=True)
class MethodConfig:
    key: str
    label: str                     # display name
    use_cem: bool                  # coarse planning by CEM inside the predictor
    use_dca: bool                  # DCA trajectory optimization
    use_cbf: bool                  # CBF safety filter
    forecaster: str = "kalman"     # obstacle forecasts for DCA: "kalman" | "ocwm" | "ideal"
    rho_cap: float | None = None   # cap on rho_k of the forecasts fed to DCA
    memory: str = "auto"           # hidden-obstacle memory: "auto" | "none" | "cv" | "ocwm" | "ideal"
    memory_s: float = 3.0          # how long a hidden obstacle is remembered (s)
    ideal_substep: float | None = None   # integration step of the ideal predictor rollout
    cbf_barrier: str = "sq"        # obstacle barrier of the CBF (uavnav.planning.cbf): "sq" | "brake"
    cbf_velocity: str = "cv"       # obstacle motion in the braking CBF: "cv" (constant velocity) |
                                   # "forecast" (the planner's world-model / ideal forecast)

    @property
    def memory_mode(self):
        """Resolved memory mechanism (None = no memory)."""
        if self.memory == "none":
            return None
        if self.memory == "auto":
            return {"kalman": "cv", "ocwm": "ocwm", "ideal": "ideal"}[self.forecaster]
        return self.memory

    def __post_init__(self):
        if self.memory not in ("auto", "none", "cv", "ocwm", "ideal"):
            raise ValueError(f"{self.key}: unknown memory {self.memory}")
        if self.use_cem and self.forecaster == "kalman":
            raise ValueError(f"{self.key}: CEM needs a trajectory-conditioned predictor")
        if self.cbf_barrier not in ("sq", "brake"):
            raise ValueError(f"{self.key}: unknown CBF barrier {self.cbf_barrier}")
        if self.cbf_velocity not in ("cv", "forecast"):
            raise ValueError(f"{self.key}: unknown CBF velocity {self.cbf_velocity}")
        if self.cbf_velocity == "forecast" and (self.cbf_barrier != "brake" or self.forecaster == "kalman"):
            raise ValueError(f"{self.key}: forecast CBF needs the brake barrier and a world-model / ideal forecast")
        if not (self.use_cem or self.use_dca):
            raise ValueError(f"{self.key}: needs CEM or DCA to produce a trajectory")


_METHODS = [
    # experiment 1: without the safety filter
    MethodConfig("dca", "DCA", use_cem=False, use_dca=True, use_cbf=False, rho_cap=RHO_CAP),
    MethodConfig("wm_cem", "OC-WM (CEM only)", use_cem=True, use_dca=False, use_cbf=False,
                 forecaster="ocwm", rho_cap=RHO_CAP),
    MethodConfig("dca_wm_pred", "DCA + OC-WM forecast", use_cem=False, use_dca=True, use_cbf=False,
                 forecaster="ocwm", rho_cap=RHO_CAP),
    MethodConfig("dca_wm", "DCA + OC-WM", use_cem=True, use_dca=True, use_cbf=False,
                 forecaster="ocwm", rho_cap=RHO_CAP),
    MethodConfig("dca_ideal", "DCA + ideal forecast (reference)", use_cem=True, use_dca=True, use_cbf=False,
                 forecaster="ideal", ideal_substep=0.125),
    # experiment 2: with the safety filter
    MethodConfig("dca_cbf", "DCA + CBF", use_cem=False, use_dca=True, use_cbf=True, rho_cap=RHO_CAP),
    MethodConfig("dca_wm_cbf", "DCA + OC-WM + CBF", use_cem=True, use_dca=True, use_cbf=True,
                 forecaster="ocwm", rho_cap=RHO_CAP),
    MethodConfig("dca_ideal_cbf", "DCA + ideal forecast + CBF (reference)", use_cem=True, use_dca=True,
                 use_cbf=True, forecaster="ideal", ideal_substep=0.125),
    # experiment 3: memory ablations
    MethodConfig("dca_wm_cbf_nomem", "DCA + OC-WM + CBF, no memory", use_cem=True, use_dca=True, use_cbf=True,
                 forecaster="ocwm", rho_cap=RHO_CAP, memory="none"),
    MethodConfig("dca_wm_cbf_cvmem", "DCA + OC-WM + CBF, constant-velocity memory", use_cem=True, use_dca=True,
                 use_cbf=True, forecaster="ocwm", rho_cap=RHO_CAP, memory="cv"),
    # step P7: the same safety layer with the braking barrier
    MethodConfig("dca_bcbf", "DCA + braking CBF", use_cem=False, use_dca=True, use_cbf=True, rho_cap=RHO_CAP,
                 cbf_barrier="brake"),
    MethodConfig("dca_wm_bcbf", "DCA + OC-WM + braking CBF", use_cem=True, use_dca=True, use_cbf=True,
                 forecaster="ocwm", rho_cap=RHO_CAP, cbf_barrier="brake"),
    MethodConfig("dca_ideal_bcbf", "DCA + ideal forecast + braking CBF (reference)", use_cem=True, use_dca=True,
                 use_cbf=True, forecaster="ideal", ideal_substep=0.125, cbf_barrier="brake"),
    MethodConfig("dca_wm_bcbf_nomem", "DCA + OC-WM + braking CBF, no memory", use_cem=True, use_dca=True,
                 use_cbf=True, forecaster="ocwm", rho_cap=RHO_CAP, memory="none", cbf_barrier="brake"),
    MethodConfig("dca_wm_bcbf_cvmem", "DCA + OC-WM + braking CBF, constant-velocity memory", use_cem=True,
                 use_dca=True, use_cbf=True, forecaster="ocwm", rho_cap=RHO_CAP, memory="cv", cbf_barrier="brake"),
    # step P8: braking CBF fed with the planner's obstacle forecast instead of constant velocity
    MethodConfig("dca_wm_fcbf", "DCA + OC-WM + forecast braking CBF", use_cem=True, use_dca=True, use_cbf=True,
                 forecaster="ocwm", rho_cap=RHO_CAP, cbf_barrier="brake", cbf_velocity="forecast"),
    MethodConfig("dca_ideal_fcbf", "DCA + ideal forecast + forecast braking CBF (reference)", use_cem=True,
                 use_dca=True, use_cbf=True, forecaster="ideal", ideal_substep=0.125, cbf_barrier="brake",
                 cbf_velocity="forecast"),
]
METHODS = {m.key: m for m in _METHODS}


def get_method(key):
    return METHODS[key]
