import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import artflow
import numpy as np
import pytest
import torch

from artflow import ppo
from artflow.net import FlowNet
from artflow.rl_env import CUES, OpenEnv, Scene, base_rule, random_rotation, rule_flow_then_feel


class Toy:
    """Reward for pointing along a direction that is shown in the observation."""
    def __init__(self, s): self.r = np.random.default_rng(s)
    def reset(self): self.d = self.r.normal(size=3); self.d /= np.linalg.norm(self.d); return np.float32(self.d)
    def step(self, a): c = float(a @ self.d / (np.linalg.norm(a) + 1e-9)); return self.reset(), c, True, dict(success=c > .9, slips=0)


def scene(name="drawer_300001", cache=0):
    torch.manual_seed(0); return Scene(name, 5, FlowNet().eval(), cache=cache)


def test_ppo_learns_a_task_with_a_known_answer():
    ac, _ = ppo.train([Toy(i) for i in range(16)], 30_000, 0)
    d = np.float32(np.random.default_rng(9).normal(size=(500, 3))); d /= np.linalg.norm(d, axis=1, keepdims=True); a = ac.act(d)
    assert ((a * d).sum(1) / np.linalg.norm(a, axis=1)).mean() > .95


def test_gae_matches_direct_computation():
    r = np.random.default_rng(0); R, V, D = r.random((6, 1)), r.random((6, 1)), np.array([[0], [0], [1.], [0], [0], [0]]); L = np.array([.3])
    n = np.r_[V[1:], [L]]; delta = R + .9 * n * (1 - D) - V
    want = [sum(np.prod([.9 * .8 * (1 - D[j, 0]) for j in range(t, k)]) * delta[k, 0] for k in range(t, 6)) for t in range(6)]
    np.testing.assert_allclose(ppo.gae(R, V, D, L, .9, .8)[:, 0], want)


def test_agents_differ_only_in_the_cue_and_never_see_the_joint():
    s, obs = scene(), {}
    for c in CUES:
        e = OpenEnv([s], c, 0); obs[c] = np.stack([e.reset(s, .05, 3), e.step(np.array([1., .2, .1]))[0]])
    for c in CUES: np.testing.assert_allclose(obs[c][:, :12], obs["raw"][:, :12], atol=1e-6)
    assert (obs["raw"][:, 12:] == 0).all()
    a, b = (OpenEnv([s], "raw", 0).reset(s, f, 3) for f in (.0, .1)); np.testing.assert_array_equal(a, b)  # opening not visible


def test_true_direction_opens_and_parallel_envs_do_not_interfere():
    s = scene(); A, B = OpenEnv([s], "true_flow", 0), OpenEnv([s], "true_flow", 1); a, b = A.reset(s, 0., 0), B.reset(s, 0., 0)
    done = False
    while not done: a, _, done, i = A.step(a[12:15])
    assert i["success"] and i["slips"] == 0
    done = False
    while not done: b, _, done, j = B.step(b[12:15])   # B must be unaffected by A having opened the shared object
    assert j == i


def test_cached_perception_matches_live():
    s = scene(cache=6); e = OpenEnv([s], "normal", 0); l = OpenEnv([s], "normal", 0, live=True)
    c = [e.reset(s, .19 * (i % 5), 37 * i)[12:15] @ l.reset(s, .19 * (i % 5), 37 * i)[12:15] for i in range(30)]
    assert np.median(c) > .95  # single contacts on an edge may differ, because points are re-sampled


def test_training_never_renders(monkeypatch):
    s = scene(cache=3); monkeypatch.setattr(s.env.cam, "capture", None)
    for c in CUES:
        e = OpenEnv([s], c, 0); e.reset(); [e.step(np.ones(3)) for _ in range(3)]


def test_grasp_is_on_the_part_surface():
    s = scene("door_300002"); e = OpenEnv([s], "raw", 0); e.reset(s, 0.); P, gid = s.env.cam.capture(s.env.view, True)
    assert np.linalg.norm(P[s.obj.geom_part[gid] == 0] - e.e._tip(), axis=1).min() < .02


@pytest.mark.parametrize("turn", ["yaw", "any"])
def test_turning_the_scene_changes_nothing_physical(turn):
    s = scene("door_300002"); A, B = OpenEnv([s], "true_flow", 0), OpenEnv([s], "true_flow", 1, augment=turn)
    a, b = A.reset(s, .02, 4), B.reset(s, .02, 4); assert np.linalg.norm(a[12:15] - b[12:15]) > .1  # really turned
    for i in range(5):
        u = np.array([.3 * (i % 2), .2, .1]); a, ra, *_ = A.step(a[12:15] + u @ s.env.R.T); b, rb, *_ = B.step(b[12:15] + B.Q @ (u @ s.env.R.T))
        assert abs(ra - rb) < 1e-6; np.testing.assert_allclose(b[:3], B.Q @ a[:3], atol=1e-5); np.testing.assert_allclose(b[12:15], B.Q @ a[12:15], atol=1e-5)


def test_wrong_arrows_only_in_training():
    s = scene(cache=3); T, F, L = OpenEnv([s], "flow_doubt", 0), OpenEnv([s], "flow", 0), OpenEnv([s], "flow_doubt", 0, live=True); n = 0
    for i in range(60):
        a, f = T.reset(s, .05, i), F.reset(s, .05, i); L.reset(s, .05, i); assert L.wrong is None
        n += not np.allclose(a[12:15], f[12:15], atol=1e-5); assert abs(a[15] - f[15]) < 1e-5; np.testing.assert_array_equal(a[:12], f[:12])
    assert 6 < n < 27


def test_multi_part_object_uses_and_scores_only_the_chosen_part(tmp_path, monkeypatch):
    import fake_partnet; from artflow import partnet
    fake_partnet.write(str(tmp_path), 1, "StorageFurniture", "m"); monkeypatch.setenv("ARTFLOW_PARTNET", str(tmp_path)); partnet._build.cache_clear()
    torch.manual_seed(0); m, parts = FlowNet().eval(), set()
    for nth in (0, 1):
        s = Scene("pm_1", 3, m, nth=nth); assert s.ok; parts.add(s.part); e = OpenEnv([s], "true_flow", 0); o = e.reset(s, .05, 1); d = False
        before = s.obj.open_fractions()
        while not d: o, _, d, i = e.step(o[12:15])
        after = s.obj.open_fractions(); assert i["success"] and after[s.part] > .85; np.testing.assert_allclose(np.delete(after, s.part), np.delete(before, s.part), atol=1e-6)
    assert parts == {0, 1} and not Scene("pm_1", 3, m, nth=2).ok
    partnet._build.cache_clear()


def test_residual_agent_starts_as_the_rule():
    o = np.float32(np.random.default_rng(0).normal(size=(400, 16)) * np.random.default_rng(1).choice([.05, 1], (400, 1))); t = torch.as_tensor(o)
    np.testing.assert_array_equal(base_rule(t).numpy(), np.stack([rule_flow_then_feel(x) for x in o]))
    torch.manual_seed(0); ac = ppo.ActorCritic(16, 3, base=base_rule); assert np.abs(ac.act(o) - base_rule(t).numpy()).max() < .3
    np.testing.assert_allclose(ac.act(o), ac.dist(t).mean.detach().numpy(), atol=1e-6)
    np.testing.assert_allclose(ac.act(o[7]), ac.act(o)[7], atol=1e-5)  # one observation, as in the examination


def test_random_rotations_are_proper_and_uniform():
    r = np.random.default_rng(0); Q = np.stack([random_rotation(r) for _ in range(4000)])
    np.testing.assert_allclose(Q @ Q.transpose(0, 2, 1), np.broadcast_to(np.eye(3), Q.shape), atol=1e-9); assert (np.linalg.det(Q) > .99).all() and abs(Q.mean(0)).max() < .04
