"""Splits and dataset generation. Splits are made at OBJECT level and never share a seed range."""
from __future__ import annotations
import argparse, os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .objects import MW_OPENABLE, MW_STRESS, PROC_CATEGORIES, load_object
from .perception import DepthCamera, View, ground_truth_flow, subsample

N_STORE = 2048  # raw points stored per view; training draws a random subset
SEED_BASE = {"train": 0, "val": 100_000, "test": 200_000, "rl": 300_000}  # rl: only for version A_2


def split_names(split, per_cat):
    """per_cat objects per procedural category, or the Meta-World sets."""
    if split == "mw_openable":
        return list(MW_OPENABLE)
    if split == "mw_stress":
        return list(MW_STRESS)
    if split.startswith("pm_"):
        from .partnet import split_ids
        return split_ids(split[3:], per_cat)
    return [f"{c}_{SEED_BASE[split] + i}" for c in PROC_CATEGORIES for i in range(per_cat)]


def render_object(args):
    name, n_views, seed = args
    rng = np.random.default_rng([seed, sum(map(ord, name)), *map(ord, name)])
    obj = load_object(name)
    cam = DepthCamera(obj)
    X, F, M, Q, A = [], [], [], [], []
    tries = 0
    while len(X) < n_views and tries < 20 * n_views:
        tries += 1
        n = len(obj.parts)
        q = np.zeros(n) if rng.random() < .3 else rng.uniform(0, .95, n) * (rng.random(n) < (1 if n == 1 else .5))
        obj.set_open_fraction(q)
        view = View.sample(obj, rng)
        P, gid = cam.capture(view, with_labels=True)
        part = obj.geom_part[gid]
        moving = part >= 0
        if len(P) < 500 or moving.mean() < .01:  # moving part not visible
            continue
        flow = ground_truth_flow(obj, P, part)
        k = subsample(len(P), N_STORE, rng)
        X.append(P[k]); F.append(flow[k]); M.append(moving[k]); Q.append(q.max()); A.append(view.azimuth)
    cam.close()
    return name, np.float32(X), np.float32(F), np.array(M), np.float32(Q), np.float32(A)


def generate(split, per_cat, views, out, workers=2, seed=0):
    names = split_names(split, per_cat)
    with ProcessPoolExecutor(workers) as ex:
        res = [r for r in ex.map(render_object, [(n, views, seed) for n in names], chunksize=4) if len(r[1])]
    np.savez(out, xyz=np.concatenate([r[1] for r in res]), flow=np.concatenate([r[2] for r in res]),
             moving=np.concatenate([r[3] for r in res]), open_frac=np.concatenate([r[4] for r in res]),
             azimuth=np.concatenate([r[5] for r in res]),
             obj=np.concatenate([[r[0]] * len(r[1]) for r in res]))
    print(f"{split}: {len(res)}/{len(names)} objects, {sum(len(r[1]) for r in res)} views -> {out}", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="data")
    a.add_argument("--train-per-cat", type=int, default=120)
    a.add_argument("--train-views", type=int, default=20)
    a.add_argument("--eval-per-cat", type=int, default=20)
    a.add_argument("--eval-views", type=int, default=10)
    a.add_argument("--mw-views", type=int, default=100)
    a.add_argument("--workers", type=int, default=os.cpu_count())
    a.add_argument("--source", default="generated", choices=["generated", "partnet"])
    a.add_argument("--halves", action="store_true", help="partnet: unseen categories as a dev half and a final half")
    a.add_argument("--cap", type=int, default=0, help="partnet: max objects per category in the evaluation splits")
    a = a.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.source == "partnet":
        for sp, v, cap in [("train", a.train_views, 0), ("val", a.eval_views, a.cap), ("test", a.eval_views, a.cap)] + [
                (u, a.eval_views, a.cap) for u in (("unseen_dev", "unseen_final") if a.halves else ("unseen",))]:
            generate(f"pm_{sp}", cap, v, f"{a.out}/{sp if sp in ('train', 'val') else 'pm_' + sp}.npz", a.workers)
        raise SystemExit
    generate("train", a.train_per_cat, a.train_views, f"{a.out}/train.npz", a.workers)
    generate("val", a.eval_per_cat, a.eval_views, f"{a.out}/val.npz", a.workers)
    generate("test", a.eval_per_cat, a.eval_views, f"{a.out}/test.npz", a.workers)
    generate("mw_openable", 0, a.mw_views, f"{a.out}/mw_openable.npz", a.workers)
    generate("mw_stress", 0, a.mw_views, f"{a.out}/mw_stress.npz", a.workers)
