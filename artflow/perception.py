"""Depth camera -> point cloud, and ground-truth 3D articulation flow labels."""
from __future__ import annotations
from dataclasses import dataclass

import mujoco
import numpy as np

from .objects import ArtObject

FOVY = 45.0


@dataclass
class View:
    azimuth: float    # degrees, MuJoCo free-camera convention (90 = looking along +y, at the front)
    elevation: float  # degrees, negative = looking down
    distance: float
    lookat: np.ndarray

    @staticmethod
    def sample(obj: ArtObject, rng) -> "View":
        """Camera in front of the object, up to 55 deg to either side. Bounds only aim the camera."""
        state = obj.get_state()
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for f in (0., 1.):
            obj.set_open_fraction(f)
            a, b = obj.bounds()
            lo, hi = np.minimum(lo, a), np.maximum(hi, b)
        obj.set_state(state)
        rad = np.linalg.norm(hi - lo) / 2
        dist = rad / np.sin(np.radians(FOVY / 2)) * rng.uniform(1.0, 1.25)
        return View(90 + rng.uniform(-55, 55), -rng.uniform(15, 60), dist,
                    (lo + hi) / 2 + rng.normal(0, .03, 3) * rad)

    def pose(self):
        a, e = np.radians(self.azimuth), np.radians(self.elevation)
        f = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        right = np.array([np.sin(a), -np.cos(a), 0])
        return self.lookat - self.distance * f, right, np.cross(right, f), f


class DepthCamera:
    def __init__(self, obj: ArtObject, h=240, w=320):
        self.obj, self.h, self.w = obj, h, w
        obj.model.vis.global_.fovy = FOVY
        obj.model.vis.global_.offwidth = max(w, obj.model.vis.global_.offwidth)
        obj.model.vis.global_.offheight = max(h, obj.model.vis.global_.offheight)
        # near / far planes are expressed relative to model extent
        self.r = mujoco.Renderer(obj.model, h, w)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        self.opt.sitegroup[:] = 0
        self.cam = mujoco.MjvCamera()

    def close(self):
        self.r.close()

    def _scene(self, view: View):
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.azimuth, self.cam.elevation = view.azimuth, view.elevation
        self.cam.distance, self.cam.lookat[:] = view.distance, view.lookat
        self.r.update_scene(self.obj.data, self.cam, self.opt)

    def rgb(self, view: View):
        self._scene(view)
        return self.r.render()

    def capture(self, view: View, with_labels=False):
        """All visible object points in world frame; geom ids only if labels are requested."""
        self._scene(view)
        self.r.enable_depth_rendering()
        z = self.r.render().copy()
        self.r.disable_depth_rendering()
        valid = z < view.distance * 2.5
        v, u = np.nonzero(valid)
        z = z[v, u].astype(np.float64)
        f = self.h / 2 / np.tan(np.radians(FOVY / 2))
        pos, right, up, fwd = view.pose()
        x, y = (u + .5 - self.w / 2) / f * z, -(v + .5 - self.h / 2) / f * z
        P = pos + x[:, None] * right + y[:, None] * up + z[:, None] * fwd
        if not with_labels:
            return P
        self.r.enable_segmentation_rendering()
        seg = self.r.render().copy()
        self.r.disable_segmentation_rendering()
        gid = seg[v, u, 0]
        keep = (seg[v, u, 1] == mujoco.mjtObj.mjOBJ_GEOM) & (gid >= 0)
        return P[keep], gid[keep]


def ground_truth_flow(obj: ArtObject, P, part):
    """3D articulation flow (paper Sec. III-B): motion of each point when its part opens a little.
    Prismatic: unit axis. Revolute: (w x r) / ||w x r_max|| with r_max over the whole part.
    `part` is the part index of each point (-1 = static)."""
    d, F = obj.data, np.zeros_like(P)
    for i, p in enumerate(obj.parts):
        k = part == i
        if not k.any():
            continue
        ax = d.xaxis[p.jid] * p.sign
        if p.is_hinge:
            o = d.xanchor[p.jid]
            g = [j for j in obj.visual_geoms if obj.geom_part[j] == i]
            rmax = np.linalg.norm(np.cross(ax, obj.geom_corners(g) - o), axis=1).max()
            F[k] = np.cross(ax, P[k] - o) / rmax
        else:
            F[k] = ax
    return F


def yaw_matrix(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def subsample(n_avail, n, rng):
    return rng.choice(n_avail, n, replace=n_avail < n)


def normalize(P):
    """Centre / scale computed from the OBSERVED points only."""
    c = P.mean(0)
    s = np.linalg.norm(P - c, axis=1).max()
    return (P - c) / s, c, s
