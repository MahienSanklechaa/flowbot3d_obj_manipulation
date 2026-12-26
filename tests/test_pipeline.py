"""Correctness and leakage tests.  Run: python -m pytest -q tests"""
import dataclasses, inspect

import artflow
import mujoco
import numpy as np
import pytest
import torch

from artflow import data
from artflow.net import FlowNet
from artflow.objects import MW_OPENABLE, MW_STRESS, PROC_CATEGORIES, load_object
from artflow.perception import DepthCamera, View, ground_truth_flow, normalize
from artflow.policy import FlowPolicy, Oracle, rollout
from artflow.sim import Obs, SuctionEnv

ALL = [f"{c}_{s}" for c in PROC_CATEGORIES for s in (3, 200_004)] + list(MW_OPENABLE) + list(MW_STRESS)


@pytest.mark.parametrize("name", ALL)
def test_points_lie_on_the_true_surface(name):
    """Back-projected depth must agree with MuJoCo's independent ray caster."""
    o = load_object(name); o.set_open_fraction(.3)
    cam, v = DepthCamera(o), View.sample(o, np.random.default_rng(0))
    P, gid = cam.capture(v, True); cam.close()
    origin, *_ = v.pose()
    grp, hit = np.array([1, 1, 1, 0, 0, 0], np.uint8), np.zeros(1, np.int32)
    k = np.random.default_rng(1).choice(len(P), 200); e, same = [], []
    for i in k:
        d = P[i] - origin; n = np.linalg.norm(d)
        t = mujoco.mj_ray(o.model, o.data, origin, d / n, grp, 1, -1, hit)
        e.append(abs(t - n)); same.append(hit[0] == gid[i])
    assert np.median(e) < 2e-3 and np.mean(same) > .9, (np.median(e), np.mean(same))


@pytest.mark.parametrize("name", ALL)
def test_flow_equals_simulated_motion(name):
    """Labels must equal the finite-difference motion of each point when the joint really opens."""
    o = load_object(name); o.set_open_fraction(.4)
    cam = DepthCamera(o); P, gid = cam.capture(View.sample(o, np.random.default_rng(2)), True); cam.close()
    mv = o.geom_moving[gid]; F = ground_truth_flow(o, P, o.geom_part[gid])
    b, d = o.model.geom_bodyid[gid], o.data
    R0, x0 = d.xmat[b].reshape(-1, 3, 3).copy(), d.xpos[b].copy()
    loc = np.einsum("nji,nj->ni", R0, P - x0)
    f, eps = o.open_fraction(), 1e-5
    o.set_open_fraction(f + eps)
    move = np.einsum("nij,nj->ni", d.xmat[b].reshape(-1, 3, 3), loc) + d.xpos[b] - P
    assert o.open_fraction() > f and np.abs(move[~mv]).max(initial=0) < 1e-12 and mv.any()
    n = np.linalg.norm(F, axis=1); assert n.max() <= 1 + 1e-6 and (F[~mv] == 0).all()
    s = np.linalg.norm(move[mv], axis=1).max() / n.max()
    np.testing.assert_allclose(move[mv] / s, F[mv], atol=2e-3)


def test_splits_are_disjoint_at_object_and_geometry_level():
    sig = {}
    for s in ("train", "val", "test"):
        for n in data.split_names(s, 40):
            m = load_object(n).model
            sig.setdefault((tuple(m.geom_pos.ravel().round(4)), tuple(m.geom_size.ravel().round(4))), set()).add(s)
    assert len(sig) == 600 and all(len(v) == 1 for v in sig.values())  # no duplicate geometry anywhere
    assert not any(n.startswith("mw_") for s in ("train", "val") for n in data.split_names(s, 40))


def test_observation_contains_no_privileged_fields():
    assert {f.name for f in dataclasses.fields(Obs)} == {"points", "contact", "to_camera"}
    assert list(inspect.signature(FlowPolicy.__init__).parameters) == ["self", "model", "device", "max_curv", "radius"]


def _env(name, seed=0):
    return SuctionEnv(load_object(name), seed)


def test_policy_output_depends_only_on_the_observation():
    torch.manual_seed(0); p = FlowPolicy(FlowNet().eval()); e = _env("mw_door"); o = e.observe()
    a = p(o); e.obj.set_open_fraction(.9); e.R = np.eye(3); b = p(o)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_world_pose_and_scale_do_not_reach_the_network():
    x = np.random.default_rng(0).normal(size=(500, 3))
    np.testing.assert_allclose(normalize(x)[0], normalize(3.7 * x + [5, -2, 9])[0], atol=1e-9)


def test_network_is_permutation_equivariant():
    torch.manual_seed(0); m = FlowNet().eval(); x = torch.rand(1, 1024, 3) - .5; p = torch.randperm(1024)
    with torch.no_grad():
        assert torch.allclose(m(x)[:, p], m(x[:, p]), atol=1e-4)


def test_wrong_direction_and_static_grasp_fail():
    e = _env("drawer_1"); P, gid = e.cam.capture(e.view, True); mv = e.obj.geom_moving[gid]; f = e.obj.open_fraction()
    e.grasp(P[~mv][0] @ e.R.T); assert not e.pull(np.array([0, -1., 0]) @ e.R.T, .02)      # static part
    e.grasp(P[mv][0] @ e.R.T); assert not e.pull(np.array([1., 0, 0]) @ e.R.T, .02)        # sideways
    assert abs(e.obj.open_fraction() - f) < 1e-3
    e.grasp(P[mv][0] @ e.R.T); assert e.pull(np.array([0, -1., 0]) @ e.R.T, .02)           # correct
    assert e.obj.open_fraction() > f + .02


def test_oracle_solves_the_task():
    for n in ("door_7", "drawer_7", "lid_7", "slider_7", "mw_door", "mw_drawer"):
        e = _env(n, 1); assert rollout(e, Oracle(e))["success"], n


@pytest.mark.parametrize("name", ["oven_100000", "door_100007", "drawer_100003", "mw_drawer"])
def test_pull_moves_the_contact_by_the_commanded_step(name):
    """Regression: the simulator must reach force balance, not stop at the peak of an oscillation."""
    e = _env(name, 1); p = Oracle(e); g, d, s = p(e.observe()); e.grasp(g); a = e._tip()
    assert e.pull(d, s) and abs(np.linalg.norm(e._tip() - a) - s) < .02 * s


@pytest.mark.parametrize("name", ["door_100001", "mw_drawer"])
def test_camera_frame_is_the_same_in_training_and_simulation(name):
    """frame='camera': the camera sits on the -y side in both, and nothing else about the pose is revealed."""
    from artflow.train import make_batch
    o = load_object(name); e = SuctionEnv(o, 5, frame="camera"); ob = e.observe()
    assert abs(ob.to_camera[0]) < 1e-9 and ob.to_camera[1] < 0 and abs(np.linalg.norm(ob.to_camera) - 1) < 1e-9
    P, gid = e.cam.capture(e.view, True); F = ground_truth_flow(o, P, o.geom_part[gid])
    x, f = make_batch(P[None], F[None], np.array([0]), len(P), np.random.default_rng(0), False, np.array([e.view.azimuth]))
    want, c, s = normalize(P @ e.R.T); got = x[0].numpy()
    i = np.lexsort(np.round(want, 4).T); j = np.lexsort(np.round(got, 4).T)
    assert np.abs(want[i] - got[j]).max() < 2e-3
    from scipy.spatial import cKDTree
    assert np.abs((F @ e.R.T) - f[0].numpy()[cKDTree(got).query(want)[1]]).max() < .05
    # mirrored training views keep the camera on the same side: visible surfaces still face -y on average
    r = np.random.default_rng(1); a = np.array([e.view.azimuth])
    xs, _ = make_batch(np.repeat(P[None], 1, 0), F[None], np.zeros(64, int), 256, r, True, a)
    from artflow.policy import surface_variation
    d = [np.abs(surface_variation(q.numpy().astype(float))[0] @ np.array([0, -1., 0])).mean() for q in xs[:8]]
    assert np.std(d) < .1
    assert SuctionEnv(o, 5).observe().to_camera is None


def test_both_frames_give_the_same_episodes():
    o = load_object("drawer_100002"); a, b = SuctionEnv(o, 3), None; q = o.get_state().copy()
    b = SuctionEnv(o, 3, frame="camera")
    assert np.allclose(q, o.get_state()) and a.view.azimuth == b.view.azimuth and np.allclose(a.observe().points @ a.R, b.observe().points @ b.R)


def test_feel_repairs_a_wrong_sign_using_touch_only():
    from artflow.policy import Feel

    class Wrong(Oracle):  # right axis, always the wrong way
        def __call__(self, obs):
            g, d, s = super().__call__(obs); return g, -d, s
    for n in ("door_100001", "drawer_100001"):
        e = _env(n, 1); assert not rollout(e, Wrong(e))["success"]
        e = _env(n, 1); assert rollout(e, Feel(Wrong(e)))["success"]
        e = _env(n, 1); assert rollout(e, Feel(Oracle(e)))["success"]
