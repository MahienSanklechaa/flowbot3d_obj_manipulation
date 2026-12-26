"""Figures and GIFs.  python scripts/visualize.py --ckpt checkpoints/full_s0.pt"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import artflow  # noqa: F401  (sets the renderer)
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from artflow.evaluate import episode_seed
from artflow.objects import MW_OPENABLE, load_object
from artflow.perception import normalize
from artflow.policy import FlowPolicy, Oracle, rollout
from artflow.sim import SuctionEnv
from artflow.train import load

TITLE = dict(mw_door="Door", mw_drawer="Drawer", mw_window_v="Window (vertical)", mw_window_h="Window (horizontal)", mw_laptop="Laptop")


def flow_figure(model, out):
    names = list(MW_OPENABLE)
    fig = plt.figure(figsize=(15, 6.4))
    for j, n in enumerate(names):
        e = SuctionEnv(load_object(n), episode_seed(n, 0))
        obs = e.observe(); X, _, _ = normalize(obs.points)
        for r, (lab, F) in enumerate((("Ground truth", Oracle(e).flow(X)), ("Predicted", FlowPolicy(model).flow(X)))):
            ax = fig.add_subplot(2, len(names), r * len(names) + j + 1, projection="3d")
            P, G = X @ e.R, F @ e.R  # display only: turn back to a common front view
            m = np.linalg.norm(G, axis=1)
            ax.scatter(*P.T, c=m, cmap="viridis", vmin=0, vmax=1, s=3)
            k = np.flatnonzero(m > .1)[::6]
            ax.quiver(*P[k].T, *(G[k] * .35).T, color="crimson", lw=.7, arrow_length_ratio=.25)
            ax.view_init(-e.view.elevation, e.view.azimuth + 180); ax.set_box_aspect((1, 1, 1))
            ax.set(xlim=(-.9, .9), ylim=(-.9, .9), zlim=(-.9, .9)); ax.axis("off")
            if r == 0: ax.set_title(TITLE[n], fontsize=12)
            if j == 0: ax.text2D(-.02, .5, lab, transform=ax.transAxes, rotation=90, va="center", fontsize=12)
        e.cam.close()
    fig.subplots_adjust(0.02, 0, 1, .94, 0, 0); fig.savefig(out, dpi=130); plt.close(fig)


def gif(model, name, k, out):
    e = SuctionEnv(load_object(name), episode_seed(name, k))
    frames = []
    def snap(env, obs):
        im = env.cam.rgb(env.view).copy()
        if env.body is not None:  # draw the gripper tip
            pos, right, up, f = env.view.pose(); d = env._tip() - pos
            foc = env.cam.h / 2 / np.tan(np.radians(22.5))
            u, v = int(env.cam.w / 2 + foc * (d @ right) / (d @ f)), int(env.cam.h / 2 - foc * (d @ up) / (d @ f))
            yy, xx = np.ogrid[:env.cam.h, :env.cam.w]
            im[(xx - u) ** 2 + (yy - v) ** 2 <= 20] = (230, 30, 30)
        frames.append(im)
    r = rollout(e, FlowPolicy(model), snap); e.cam.close()
    imageio.mimsave(out, frames + [frames[-1]] * 6, duration=110, loop=0)
    return r


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--ckpt", required=True); a.add_argument("--out", default="figures"); a = a.parse_args()
    model = load(a.ckpt)
    flow_figure(model, f"{a.out}/flow_metaworld.png")
    for n in MW_OPENABLE:
        print(n, gif(model, n, 0, f"{a.out}/{n}.gif"))  # always episode 0: not cherry-picked
