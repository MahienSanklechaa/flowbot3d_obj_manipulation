"""Version A_2: reinforcement learning for the pulling phase.

Question: does predicted articulation flow help an RL agent learn to open things?
Every agent starts with the same secured grasp on the moving part and chooses a 3D pull direction per step.
All agents feel the same things: gripper position, how far the last pull really moved, whether it slipped.
They differ only in one visual cue (4 numbers; zeros for the `raw` agent):
  raw: none | normal: surface normal at the contact | flow: PREDICTED flow | true_flow: simulator flow (upper bound)
  flow_doubt: predicted flow, but in a quarter of the TRAINING episodes the arrow is turned to a random direction. The agent
  cannot see which episodes these are, so it has to check the arrow by touch. At test time it gets the plain prediction.
Objects with several doors or drawers: one visible part is chosen by the scene's random seed, the same for every agent.
The joint angle and the opening fraction are used for reward and scoring only and are never observed."""
from __future__ import annotations

import numpy as np
import torch

from .objects import load_object
from .perception import ground_truth_flow, normalize, yaw_matrix
from .policy import STEP, FlowPolicy, surface_variation
from .sim import SuctionEnv

CUES = ("raw", "normal", "flow", "flow_doubt", "true_flow")
P_WRONG = .25  # share of training episodes with a wrong arrow (flow_doubt only)
MAX_STEPS, MAX_SLIPS, OBS_DIM = 40, 3, 16  # the third slip ends the try, like the 3 grasps of the full task


def local_cue(X, F, N, tip, radius=.12):
    """Strongest predicted flow near the contact (same rule as FlowPolicy) and the nearest surface normal."""
    d = np.linalg.norm(X - tip, axis=1)
    near = np.flatnonzero(d < radius)
    if len(near) < 5:
        near = np.argsort(d)[:5]
    f = F[near[np.argmax(np.linalg.norm(F[near], axis=1))]]
    m = np.linalg.norm(f)
    return np.r_[f / max(m, 1e-9), min(m, 1.5)], np.r_[N[np.argmin(d)], 1.]


def random_rotation(r):
    q, t = np.linalg.qr(r.normal(size=(3, 3)))
    q = q * np.sign(np.diag(t))  # uniform over all orientations
    return q if np.linalg.det(q) > 0 else -q


def base_rule(o):
    """rule_flow_then_feel for a batch of torch observations. Without a cue (touch only) it gives zeros until something moves."""
    d = o[..., 3:6]
    return torch.where(d.norm(dim=-1, keepdim=True) > .2, d, o[..., 12:15])


class Scene:
    """One object seen from one camera. `cache` pre-computes perception on a grid of joint states (training only)."""

    def __init__(self, name, seed, model, device="cpu", obj=None, cam=None, cache=0, nth=0):
        """nth: which visible part to use, in a random order fixed by the seed."""
        self.name, self.flow_policy = name, FlowPolicy(model, device)
        self.obj = obj or load_object(name)
        self.env = SuctionEnv(self.obj, seed, cam=cam)
        self.start = self.obj.open_fractions()  # the other parts stay as they are
        P, gid = self.env.cam.capture(self.env.view, True)
        seen = [i for i in range(len(self.obj.parts)) if (self.obj.geom_part[gid] == i).sum() > 50]
        self.ok = nth < len(seen)
        if not self.ok:
            return
        self.part = int(np.random.default_rng([seed, 77]).permutation(seen)[nth])
        k = np.flatnonzero(self.obj.geom_part[gid] == self.part)
        F = np.linalg.norm(ground_truth_flow(self.obj, P[k], np.full(len(k), self.part)), axis=1)
        # Secured grasp: any visible spot with a usable lever arm, stored in the part's own frame.
        # So reset() needs no rendering, which also keeps forked training workers away from OpenGL.
        d, self.link = self.obj.data, self.obj.parts[self.part].link
        self.grasps = (P[k[F > .5 * F.max()]] - d.xpos[self.link]) @ d.xmat[self.link].reshape(3, 3)
        self.scale = normalize(P)[2]
        self.grid = None
        if cache:
            q = self.obj.get_state()
            self.grid = np.linspace(0, .95, cache)
            self.cached = []
            for f in self.grid:
                self.open(f)
                self.cached.append(self.perceive())
            self.obj.set_state(q)

    def open(self, f):
        q = self.start.copy(); q[self.part] = f
        self.obj.set_open_fraction(q)

    def fraction(self):
        return float(self.obj.open_fractions()[self.part])

    def perceive(self):
        o = self.env.observe()
        X, c, s = normalize(o.points)
        n, _ = surface_variation(X)
        return X, self.flow_policy.flow(X), n * np.where((n * X).sum(1, keepdims=True) < 0, -1, 1), c, s


class OpenEnv:
    def __init__(self, scenes, cue, seed, live=False, augment=""):
        """augment (training only): every episode is described in turned axes. "yaw": turned about the vertical.
        "any": turned in any way, so the agent cannot learn habits such as "pull sideways" that only fit the training
        categories. There is no gravity in the simulator, so the physics is the same in every orientation."""
        assert augment in ("", "yaw", "any")
        assert cue in CUES
        self.augment, self.Q, self.wrong = augment, np.eye(3), None
        self.scenes, self.cue, self.live, self.rng = scenes, cue, live, np.random.default_rng(seed)

    def reset(self, scene=None, start=None, grasp=None):
        r = self.rng
        self.s = self.scenes[r.integers(len(self.scenes))] if scene is None else scene
        self.e, o = self.s.env, self.s.obj
        self.Q = yaw_matrix(r.uniform(0, 2 * np.pi)) if self.augment == "yaw" else random_rotation(r) if self.augment else np.eye(3)
        self.wrong = None
        if self.cue == "flow_doubt" and not self.live and r.random() < P_WRONG:
            self.wrong = np.linalg.qr(r.normal(size=(3, 3)))[0]
        self.s.open(r.uniform(0, .1) if start is None else start)
        P = self.s.grasps
        self.e.t = 0
        self.e.body, self.e.local = self.s.link, P[r.integers(len(P)) if grasp is None else grasp % len(P)]
        self.hold = (self.e.body, self.e.local)
        self.q, self.f0, self.t, self.slips = o.get_state(), self.s.fraction(), 0, 0
        self.tip0 = self.e._tip()
        self.disp, self.act, self.slip = np.zeros(3), np.zeros(3), 0.
        return self.obs()

    def cue_vec(self):
        if self.cue == "raw":
            return np.zeros(4)
        R, tip = self.e.R, self.e._tip()
        if self.cue == "true_flow":
            f = ground_truth_flow(self.s.obj, tip[None], np.full(1, self.s.part))[0] @ R.T
            return np.r_[f / np.linalg.norm(f), np.linalg.norm(f)]
        if self.live or self.s.grid is None:
            X, F, N, c, s = self.s.perceive()
        else:
            X, F, N, c, s = self.s.cached[np.argmin(abs(self.s.grid - self.s.fraction()))]
        fl, nm = local_cue(X, F, N, (tip @ R.T - c) / s)
        if self.wrong is not None:
            fl = np.r_[self.wrong @ fl[:3], fl[3]]
        return nm if self.cue == "normal" else fl

    def obs(self):
        R, Q, c = self.e.R.T, self.Q.T, self.cue_vec()
        return np.float32(np.r_[(self.e._tip() - self.tip0) @ R @ Q / self.s.scale, self.disp @ R @ Q, self.act @ Q,
                                self.slip, self.slips / MAX_SLIPS, self.t / MAX_STEPS, c[:3] @ Q, c[3]])

    def step(self, a):
        o, e = self.s.obj, self.e
        o.set_state(self.q)                    # scenes are shared between parallel environments
        e.body, e.local = self.hold
        a = np.asarray(a, float) @ self.Q; a = a / max(np.linalg.norm(a), 1e-9)
        p, f, step = e._tip(), self.s.fraction(), STEP * self.s.scale
        ok = e.pull(a, step)
        e.body, e.local = self.hold            # after a slip the gripper re-attaches at the same spot
        self.q, self.t = o.get_state(), self.t + 1
        self.disp, self.act, self.slip = (e._tip() - p) / step, a, float(not ok)
        g = self.s.fraction()
        success = (1 - g) / (1 - self.f0) <= .1
        self.slips += int(not ok and not success)
        done = success or self.t >= MAX_STEPS or self.slips >= MAX_SLIPS
        r = (g - f) / (1 - self.f0) + 1. * success - .05 * (not ok) - .005
        return self.obs(), float(r), bool(done), dict(success=bool(success), steps=self.t, slips=self.slips)


def rule_flow(o):
    """No learning: always follow the arrow (predicted flow, or the surface normal, whichever is in the observation)."""
    return o[12:15]


def rule_flow_then_feel(o):
    """No learning, but uses touch: first follow the flow, then keep going the way the part really moved."""
    return o[3:6] if np.linalg.norm(o[3:6]) > .2 else o[12:15]


def rule_feel_flip(o):
    """As above, and after a slip try the exact opposite of the last pull. The strongest hand-written rule here."""
    return o[3:6] if np.linalg.norm(o[3:6]) > .2 else -o[6:9] if o[9] else o[12:15]
