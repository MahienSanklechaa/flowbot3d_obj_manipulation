"""Policies. Everything except `Oracle` sees only `Obs` (points + gripper tip)."""
from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree

from .perception import normalize
from .sim import Obs, SuctionEnv

STEP = 0.06  # gripper motion per step, relative to observed object size


def surface_variation(X, k=16):
    """PCA normals and curvature proxy from observed points."""
    nb = X[cKDTree(X).query(X, k)[1]]
    nb = nb - nb.mean(1, keepdims=True)
    w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", nb, nb))
    return v[..., 0], w[:, 0] / np.maximum(w.sum(1), 1e-12)


class FlowPolicy:
    """FlowBot3D's rule: grasp a flat spot with the largest predicted flow, then follow the flow."""

    def __init__(self, model, device="cpu", max_curv=.03, radius=.12):
        self.model, self.device, self.max_curv, self.radius = model, device, max_curv, radius

    def flow(self, X):
        with torch.no_grad():
            return self.model(torch.from_numpy(np.float32(X))[None].to(self.device))[0].cpu().numpy().astype(float)

    def __call__(self, obs: Obs):
        X, c, s = normalize(obs.points)
        F = self.flow(X)
        mag = np.linalg.norm(F, axis=1)
        if obs.contact is None:
            _, curv = surface_variation(X)
            ok = curv <= max(self.max_curv, np.quantile(curv, .3))
            i = np.argmax(np.where(ok, mag, -1))
            grasp, tip = obs.points[i], X[i]
        else:
            grasp, tip = None, (obs.contact - c) / s
        d = np.linalg.norm(X - tip, axis=1)
        near = np.flatnonzero(d < self.radius)
        if len(near) < 5:
            near = np.argsort(d)[:5]
        return grasp, F[near[np.argmax(mag[near])]], STEP * s


class NormalPolicy:
    """Heuristic baseline: random point, pull along the estimated outward surface normal."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs):
        X, c, s = normalize(obs.points)
        n, _ = surface_variation(X)
        if obs.to_camera is None:
            n = n * np.where((n * X).sum(1, keepdims=True) < 0, -1, 1)  # away from the object's centre
        else:  # stronger baseline: a visible surface always faces the camera
            n = n * np.where((n @ obs.to_camera)[:, None] < 0, -1, 1)
        if obs.contact is None:
            i = self.rng.integers(len(X)); grasp = obs.points[i]
        else:
            i = np.argmin(np.linalg.norm(obs.points - obs.contact, axis=1)); grasp = None
        return grasp, n[i], STEP * s


class Feel:
    """Another policy chooses where to grasp and the first pull; after that the hand follows the motion it feels.
    Uses only what a robot notices itself: where its own gripper is, and whether the suction held. Same number of
    grasps as every other method.
    - Grasp lost within 2 good pulls: try the opposite way next. (A part that is slightly open also moves a little
      when pushed shut, so a short motion does not prove that the direction opens it.)
    - Pull worked: continue along the felt motion, turning at the rate it has been turning (a door swings in a circle)."""

    def __init__(self, base):
        self.base, self.last, self.tip, self.felt, self.held, self.turning = base, None, None, None, 0, False

    def __call__(self, obs):
        grasp, d, step = self.base(obs)
        d = d / max(np.linalg.norm(d), 1e-9)
        if obs.contact is not None:  # the previous pull held
            self.held += 1
            m = obs.contact - self.tip
            if np.linalg.norm(m) > .3 * step:
                m = m / np.linalg.norm(m)
                d = 2 * m - self.felt if self.turning else m
                self.felt, self.turning = m, True
        else:
            ref = None if self.last is None else self.felt if self.held > 2 else -self.last
            if ref is not None and d @ ref < 0:
                d = -d
            self.held, self.turning = 0, False  # new contact point: start measuring the turn again
        self.last, self.tip = d, obs.contact if grasp is None else np.asarray(grasp)
        return grasp, d, step


class RandomPolicy:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs):
        _, _, s = normalize(obs.points)
        if obs.contact is None:
            self.d = self.rng.normal(size=3)
            return obs.points[self.rng.integers(len(obs.points))], self.d, STEP * s
        return None, self.d, STEP * s


class Oracle(FlowPolicy):
    """UPPER BOUND ONLY: same rule with ground-truth flow. Explicitly given the simulator."""

    def __init__(self, env: SuctionEnv):
        super().__init__(None)
        self.env = env

    def flow(self, X):
        from .perception import ground_truth_flow
        e = self.env
        P, gid = e.cam.capture(e.view, with_labels=True)
        j = cKDTree(P).query(e._world)[1]
        return ground_truth_flow(e.obj, P[j], e.obj.geom_part[gid[j]]) @ e.R.T


def rollout(env: SuctionEnv, policy, on_step=None):
    while not env.done():
        obs = env.observe()
        if on_step:
            on_step(env, obs)
        grasp, d, step = policy(obs)
        if grasp is not None:
            env.grasp(grasp)
        env.pull(d, step)
    if on_step:
        on_step(env, None)
    return dict(success=bool(env.success()), dist=env.normalized_distance(), steps=env.t, slips=env.slips)
