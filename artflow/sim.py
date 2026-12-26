"""Closed-loop manipulation with an idealised suction gripper.

The gripper is a spring attached to the touched surface point. The object moves only through
MuJoCo's joint dynamics. The suction breaks when the pull is not aligned with how the part can
actually move, so wrong flow directions fail physically.
The policy only ever receives an `Obs`; the true joint state stays inside this class."""
from __future__ import annotations
from dataclasses import dataclass

import mujoco
import numpy as np

from .objects import ArtObject
from .perception import DepthCamera, View, subsample, yaw_matrix


@dataclass(frozen=True)
class Obs:
    points: np.ndarray            # N,3 observed points in the camera rig's (randomly yawed) frame
    contact: np.ndarray | None    # gripper tip position (robot proprioception) or None if detached
    to_camera: np.ndarray | None = None  # unit vector towards the robot's own camera (only with frame="camera")


class SuctionEnv:
    def __init__(self, obj: ArtObject, seed: int, n_points=1024, noise=0.0, slip_deg=30.0, max_steps=60,
                 max_grasps=3, start_max=.1, cam: DepthCamera | None = None, frame="random"):
        self.obj, self.n, self.noise, self.max_steps = obj, n_points, noise, max_steps
        self.max_grasps, self.grasps = max_grasps, 0
        self.sin_slip = np.sin(np.radians(slip_deg))
        self.rng = np.random.default_rng(seed)
        self.cam = cam or DepthCamera(obj)
        obj.set_open_fraction(self.rng.uniform(0, start_max, len(obj.parts)))
        self.view = View.sample(obj, self.rng)
        yaw = self.rng.uniform(0, 2 * np.pi)  # hides the object's canonical orientation (drawn in both modes: same episodes)
        self.to_camera = None
        if frame == "camera":  # the robot knows its own camera, not the object's pose
            yaw = np.radians(90 - self.view.azimuth)
            self.to_camera = -yaw_matrix(yaw) @ self.view.pose()[-1]
        self.R = yaw_matrix(yaw)
        self.f0, self.t = obj.open_fractions(), 0
        self.body, self.local, self.slips = None, None, 0

    # ---- evaluation only -------------------------------------------------------------
    def normalized_distance(self):
        """Distance left to fully open, for the part that got furthest (0 = open, 1 = untouched)."""
        return float(np.clip((1 - self.obj.open_fractions()) / (1 - self.f0), 0, None).min())

    def success(self):
        return self.normalized_distance() <= 0.1

    def done(self):
        return (self.success() or self.t >= self.max_steps or
                (self.body is None and self.grasps >= self.max_grasps))

    # ---- robot interface -------------------------------------------------------------
    def observe(self) -> Obs:
        P = self.cam.capture(self.view)
        self._world = P[subsample(len(P), self.n, self.rng)]
        X = self._world
        if self.noise:  # std relative to object size
            X = X + self.rng.normal(size=X.shape) * self.noise * np.linalg.norm(X - X.mean(0), axis=1).max()
        return Obs(X @ self.R.T, None if self.body is None else self._tip() @ self.R.T, self.to_camera)

    def _tip(self):
        d = self.obj.data
        return d.xpos[self.body] + d.xmat[self.body].reshape(3, 3) @ self.local

    def grasp(self, point):
        """Touch the real surface nearest to the requested point; suction sticks to whatever is there."""
        self.grasps += 1
        P, gid = self.cam.capture(self.view, with_labels=True)
        i = np.argmin(((P - np.asarray(point) @ self.R) ** 2).sum(1))
        d, b = self.obj.data, int(self.obj.model.geom_bodyid[gid[i]])
        self.body, self.local = b, d.xmat[b].reshape(3, 3).T @ (P[i] - d.xpos[b])

    def pull(self, direction, step, k=400.0):
        """Move the gripper by `step` metres. Returns False if the suction slipped off."""
        self.t += 1
        d = np.asarray(direction, float) @ self.R
        d = d / max(np.linalg.norm(d), 1e-9)
        m, D = self.obj.model, self.obj.data
        target, J = self._tip() + step * d, np.zeros((3, m.nv))
        i = self.obj.body_part[self.body]
        # grabbing a static surface moves nothing; any joint shows that, so use the first one
        adr = self.obj.parts[max(i, 0)].vadr
        for i in range(1500):
            mujoco.mj_jac(m, D, J, None, self._tip(), self.body)
            D.qfrc_applied[adr] = J[:, adr] @ (k * (target - self._tip()))
            mujoco.mj_step(m, D)
            # settled = at rest AND in force balance (rest alone is also true at the peak of a swing)
            if i > 20 and abs(D.qvel[adr]) < 1e-3 and abs(D.qacc[adr]) < 2e-2:
                break
        D.qfrc_applied[adr] = 0
        D.qvel[:] = 0
        mujoco.mj_forward(m, D)
        ok = np.linalg.norm(target - self._tip()) <= self.sin_slip * step
        if not ok:
            self.body = None
            self.slips += 1
        return ok
