"""Demo app: logged runs, playback helpers and video frame timing (no window is opened)."""
import numpy as np
import pytest

from demoapp.config import planner_options
from demoapp.export import HOLD_S, TAIL_S, frame_times
from demoapp.trace import RunResult
from demoapp.worker import contact_stop
from demoapp.worker import run_job
from uavnav.scenes.io import scene_to_dict
from uavnav.scenes.pilot import pilot_scene


class _Run:
    def __init__(self, end, contact_t):
        self.end, self.contact_t = end, contact_t


def test_frame_times_hold_on_each_collision():
    runs = [_Run(10.0, 4.1), _Run(12.0, None), _Run(8.0, 4.1)]
    fps = 10
    ft = frame_times(runs, speed=1.0, fps=fps, hold=True)
    held = [t for t, h in ft if h]
    assert len(held) == HOLD_S * fps and set(held) == {4.1}       # one hold per distinct contact time
    play = [t for t, h in ft if not h]
    assert np.all(np.diff(play) >= 0) and play[-1] == 12.0
    assert len(ft) == len(frame_times(runs, 1.0, fps, hold=False)) + HOLD_S * fps
    assert sum(1 for t, _ in ft if t == 12.0) == TAIL_S * fps + 1
    assert len(frame_times(runs, 2.0, fps, hold=False)) < len(frame_times(runs, 1.0, fps, hold=False))


def _straight_run(contact):
    """UAV flying along x at 4 m/s (dt 0.25) towards a pillar of radius 0.5 at x = 2.4."""
    n, dt = 8, 0.25
    t = np.arange(n + 1) * dt
    p = np.c_[t * 4.0, np.zeros(n + 1), np.full(n + 1, 2.0)]
    obs = np.tile([2.4, 0.0, 1.0], (n, 1, 1))
    clear = np.hypot(p[:, 0] - 2.4, 0.0) - 0.5
    d = dict(key="dca", t=t, p=p, clear=clear, obs_c=obs, vis=np.ones((n, 1), bool), hd=np.tile([1.0, 0, 0], (n, 1)),
             mem=None, mem_c=None, plan=[np.zeros((0, 3))] * n, coarse_paths={}, coarse_start=np.zeros(n, int),
             fc=[], fc_idx=-np.ones(n, int), stop_t=None,
             summary=dict(reached=True, contact=contact, flight_time_s=float(t[-1])))
    return d, dt


def test_flight_stops_at_the_first_touch():
    """The simulation flags the contact at the end of the step (t = 0.5 s, UAV 0.1 m inside);
    the replay stops where the UAV first touches the pillar (x = 1.9 m, t = 0.475 s)."""
    c = dict(t=0.5, obj=0, kind="pillar")
    d, dt = _straight_run(c)
    d["stop_t"] = contact_stop(d["p"], d["obs_c"], 0.5, True, c, dt)
    assert d["stop_t"] == pytest.approx(0.475, abs=0.01)
    R = RunResult(d)
    assert R.end == R.contact_t == d["stop_t"]
    np.testing.assert_allclose(R.uav_at(1.5), R.uav_at(R.end))          # no flight after the contact
    assert R.uav_at(R.end)[0] == pytest.approx(1.9, abs=0.05)
    assert R.status(R.end)[0] == R.status(1.5)[0] == "hit"
    assert R.min_clearance == R.min_clear_until(2.0) == 0.0
    assert R.series()[0][-1] == R.end and R.length == pytest.approx(R.uav_at(R.end)[0])
    free = RunResult(_straight_run(None)[0])
    assert free.end == 2.0 and free.status(2.0)[0] == "goal" and free.min_clearance == pytest.approx(d["clear"].min())


@pytest.mark.slow
def test_logged_run_replays_the_episode():
    """A worker run (frozen options, log=True) packs into a RunResult that replays the trace."""
    job = dict(run_id=1, index=0, method="dca_wm", scene=scene_to_dict(pilot_scene("patrol", 0)),
               sensor="sphere5", model_set=None, options=planner_options())
    _, _, packed = run_job(job)
    R = RunResult(packed)
    s = R.summary
    assert R.n == s["steps"]
    if s["contact"]:                                               # stopped within the contact step
        assert s["contact"]["t"] - R.dt - 1e-9 <= R.end <= s["contact"]["t"] + 1e-9
    else:
        assert R.end == pytest.approx(s["flight_time_s"])
    np.testing.assert_allclose(R.uav_at(3 * R.dt), R.p[3])
    np.testing.assert_allclose(R.uav_at(3.5 * R.dt), 0.5 * (R.p[3] + R.p[4]))
    assert R.min_clear_until(R.end) == pytest.approx(0.0 if s["contact"] else R.clear.min())
    assert R.status(R.end)[0] == ("hit" if s["contact"] else ("goal" if s["reached"] else "timeout"))
    k = int(np.argmax(R.fc_idx >= 0))                              # first step with a forecast in use
    ids, centers, rho = R.forecast(k * R.dt)
    assert len(ids) == len(centers) == len(rho) and all(len(c) == len(r) for c, r in zip(centers, rho))
    assert R.plan_at(k * R.dt).shape[1] == 3 and R.coarse_at(k * R.dt) is not None
