"""Basic checks of the library building blocks."""
import numpy as np
import pytest

from uavnav.configs import METHODS, MethodConfig, planner_params
from uavnav.dynamics import DT, step
from uavnav.ocwm.predictor import load_ocwm
from uavnav.paths import OCWM_CHECKPOINT
from uavnav.scenes.pilot import N_SCENES, SUITES, pilot_scene
from uavnav.sensing import Sensor, parse_sensor
from uavnav.sim import run_episode


def test_double_integrator_step():
    p, v, u = np.array([0.0, 0, 5]), np.array([1.0, 0, 0]), np.array([0.0, 2, 0])
    p1, v1 = step(p, v, u, DT)
    np.testing.assert_allclose(p1, [0.25, 0.0625, 5.0])
    np.testing.assert_allclose(v1, [1.0, 0.5, 0.0])


def test_parse_sensor():
    assert parse_sensor("full") is None
    assert parse_sensor("sphere5") == Sensor(5.0)
    assert parse_sensor("fan10").fov_deg == (60.0, 30.0)
    assert parse_sensor("fan10").name == "fan10"
    with pytest.raises(ValueError):
        parse_sensor("cone3")


def test_method_validation():
    assert len(METHODS) == 17
    with pytest.raises(ValueError):
        MethodConfig("bad", "bad", use_cem=True, use_dca=True, use_cbf=False)       # CEM needs a predictor
    with pytest.raises(ValueError):
        MethodConfig("bad", "bad", use_cem=False, use_dca=False, use_cbf=True)      # no trajectory source


def test_pilot_scenes_are_reproducible():
    names = set()
    for s in SUITES:
        for i in range(N_SCENES):
            a, b = pilot_scene(s, i).make_world(), pilot_scene(s, i).make_world()
            for k in a.S:
                np.testing.assert_array_equal(a.S[k], b.S[k])
            names.add(pilot_scene(s, i).name)
    assert len(names) == len(SUITES) * N_SCENES


def test_ocwm_checkpoint_loads():
    m = load_ocwm(OCWM_CHECKPOINT)
    assert m.rho_table.shape == (3, 33)
    assert m.rho_hidden.shape == (3, 3, 2, 33)


@pytest.mark.slow
def test_episode_is_deterministic():
    """In deterministic timing two runs of the same episode are identical."""
    runs = [run_episode(pilot_scene("patrol", 0), METHODS["dca_wm"], prm=planner_params(),
                        sensor=parse_sensor("sphere5"), seed=0) for _ in range(2)]
    skip = {"mean_compute_s", "max_compute_s", "mean_solve_s", "mean_cem_s", "max_cbf_ms"}   # wall-clock times
    assert {k: v for k, v in runs[0].items() if k not in skip} == {k: v for k, v in runs[1].items() if k not in skip}


@pytest.mark.slow
def test_logging_does_not_change_the_episode():
    """The demo app runs with log=True and a progress callback; the result must be the one
    of a plain run, and the trace must carry the forecasts DCA used."""
    kw = dict(prm=planner_params(), sensor=parse_sensor("sphere5"), seed=0)
    plain = run_episode(pilot_scene("patrol", 0), METHODS["dca_wm"], **kw)
    ticks = []
    logged = run_episode(pilot_scene("patrol", 0), METHODS["dca_wm"], log=True, on_step=ticks.append, **kw)
    tr = logged.pop("trace")
    skip = {"mean_compute_s", "max_compute_s", "mean_solve_s", "mean_cem_s", "max_cbf_ms"}
    assert {k: v for k, v in plain.items() if k not in skip} == {k: v for k, v in logged.items() if k not in skip}
    assert len(ticks) == logged["steps"] and ticks[-1] == pytest.approx(logged["flight_time_s"])
    assert len(tr["fc_idx"]) == len(tr["plan"]) and tr["fc"] and max(tr["fc_idx"]) == len(tr["fc"]) - 1
    e = tr["fc"][-1]
    assert len(e["ids"]) == len(e["centers"]) == len(e["rho"]) and all(len(c) == len(r) for c, r in zip(e["centers"], e["rho"]))


def test_forecast_cbf_brakes_for_an_expected_dash():
    """Braking CBF with forecast velocities: the UAV passes a hovering bird sideways; constant
    velocity sees no closing speed, the forecast expects a dash at the UAV and the filter reacts
    in advance. NaN rows = constant velocity; a forecast moving away adds nothing."""
    from uavnav.planning.cbf import cbf_filter
    p, v, u_nom = np.array([0.0, 0.0, 3.0]), np.array([2.0, 0.0, 0.0]), np.zeros(3)
    c, r, vel = np.array([[0.0, 1.6, 3.0]]), np.array([0.5]), np.zeros((1, 3))
    kw = dict(dt=0.25, barrier="brake", a_brake=3.0)
    u_cv, _ = cbf_filter(p, v, u_nom, c, r, vel, **kw)
    dash = np.zeros((1, 6, 3)); dash[0, 5:, 1] = -2.5            # the dash enters the look-ahead
    u_fc, _ = cbf_filter(p, v, u_nom, c, r, vel, fc_vel=dash, **kw)
    u_nan, _ = cbf_filter(p, v, u_nom, c, r, vel, fc_vel=np.full((1, 6, 3), np.nan), **kw)
    away = np.zeros((1, 6, 3)); away[0, :, 1] = 2.5               # moving away
    u_away, _ = cbf_filter(p, v, u_nom, c, r, vel, fc_vel=away, **kw)
    assert np.allclose(u_cv, u_nom) and np.allclose(u_nan, u_nom) and np.allclose(u_away, u_nom)
    assert u_fc[1] < -0.5                                         # pushed away from the bird


def test_forecast_cbf_keeps_the_measured_velocity():
    """A dash that the forecast missed but the measurement sees is still braked for: the forecast
    row is added to the constant-velocity row, never replaces it."""
    from uavnav.planning.cbf import cbf_filter
    p, v, u_nom = np.array([0.0, 0.0, 3.0]), np.array([2.0, 0.0, 0.0]), np.zeros(3)
    c, r, vel = np.array([[3.2, 0.0, 3.0]]), np.array([0.5]), np.array([[-1.5, 0.0, 0.0]])   # head-on
    kw = dict(dt=0.25, barrier="brake", a_brake=3.0)
    u_cv, _ = cbf_filter(p, v, u_nom, c, r, vel, **kw)
    u_fc, _ = cbf_filter(p, v, u_nom, c, r, vel, fc_vel=np.zeros((1, 6, 3)), **kw)   # forecast: hovering
    assert u_cv[0] < -0.5 and np.allclose(u_fc, u_cv, atol=1e-3)
