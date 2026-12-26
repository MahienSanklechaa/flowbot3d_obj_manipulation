"""Evaluation. Every method faces the SAME episodes (same object, start state, camera, frame)."""
from __future__ import annotations
import argparse, json, zlib

import numpy as np
import torch

from .data import split_names
from .metrics import by_object, cluster_ci
from .objects import load_object
from .perception import DepthCamera
from .policy import Feel, FlowPolicy, NormalPolicy, Oracle, RandomPolicy, rollout
from .sim import SuctionEnv
from .train import evaluate as eval_flow, load


def flow_table(model, data_dir, split, n, device, noise=0.0):
    D = dict(np.load(f"{data_dir}/{split}.npz"))
    m = eval_flow(model, D, n, device, noise=noise, frame=model.frame)
    return {k: by_object(v, D["obj"]) for k, v in m.items()}


def episode_names(sp, per_cat, data_dir):
    # PartNet: only objects whose moving part can be seen at all (decided when rendering, before any model runs)
    if sp.startswith("pm_"):
        return sorted(set(np.load(f"{data_dir}/{sp}.npz")["obj"].tolist()))
    return split_names(sp, per_cat)


def episode_seed(name, k):
    return zlib.crc32(f"{name}/{k}".encode())


def policy_table(make_policy, names, episodes, **env_kw):
    out = {}
    for n in names:
        obj = load_object(n)
        cam = DepthCamera(obj)
        out[n] = [rollout(e := SuctionEnv(obj, episode_seed(n, k), cam=cam, **env_kw), make_policy(e, k))
                  for k in range(episodes)]
        cam.close()
    return out


def summarize(t):
    s = {o: float(np.mean([r["success"] for r in v])) for o, v in t.items()}
    d = {o: float(np.mean([r["dist"] for r in v])) for o, v in t.items()}
    return dict(success=cluster_ci(s.values()), dist=cluster_ci(d.values()), per_object=s,
                episodes=int(sum(map(len, t.values()))))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="data"); a.add_argument("--ckpt", required=True)
    a.add_argument("--out", required=True); a.add_argument("--splits", default="test,mw_openable,mw_stress")
    a.add_argument("--test-per-cat", type=int, default=20)
    a.add_argument("--episodes", type=int, default=3); a.add_argument("--mw-episodes", type=int, default=30)
    a.add_argument("--methods", default="flow,normal,random,oracle")
    a.add_argument("--noise", type=float, default=0.); a.add_argument("--slip-deg", type=float, default=30.)
    a = a.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load(a.ckpt, dev)
    R = dict(args=vars(a), flow={}, policy={})
    make = dict(flow=lambda e, k: FlowPolicy(model, dev), normal=lambda e, k: NormalPolicy(k),
                flow_feel=lambda e, k: Feel(FlowPolicy(model, dev)), normal_feel=lambda e, k: Feel(NormalPolicy(k)),
                random=lambda e, k: RandomPolicy(k), oracle=lambda e, k: Oracle(e))
    for sp in a.splits.split(","):
        R["flow"][sp] = flow_table(model, a.data, sp, model.points, dev, a.noise)
        print(sp, {k: [round(x, 3) for x in cluster_ci(v.values())] for k, v in R["flow"][sp].items()}, flush=True)
        ep = a.mw_episodes if sp.startswith("mw") else a.episodes
        R["policy"][sp] = {}
        for m in a.methods.split(","):
            t = policy_table(make[m], episode_names(sp, a.test_per_cat, a.data), ep, noise=a.noise, slip_deg=a.slip_deg,
                             n_points=model.points, frame=model.frame)
            R["policy"][sp][m] = summarize(t)
            print(" ", m, [round(x, 3) for x in R["policy"][sp][m]["success"]],
                  {k: round(v, 2) for k, v in R["policy"][sp][m]["per_object"].items()} if sp.startswith("mw") else "", flush=True)
        json.dump(R, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
