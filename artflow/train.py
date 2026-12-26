from __future__ import annotations
import argparse, json, math, time

import numpy as np
import torch

from .metrics import flow_metrics
from .net import FlowNet, flow_loss


def make_batch(X, F, idx, n, rng, augment, az=None):
    """The object's own pose never reaches the network. Without `az` the yaw is random. With `az` (the camera's
    azimuth, which a real robot knows) points are turned so that the camera always looks along +y."""
    B = len(idx)
    k = np.argsort(rng.random((B, X.shape[1])), 1)[:, :n]
    x, f = np.take_along_axis(X[idx], k[..., None], 1), np.take_along_axis(F[idx], k[..., None], 1)
    if augment:
        s = rng.choice([-1., 1.], B)[:, None]     # mirror image: also a valid object
        x, f = x.copy(), f.copy()
        x[..., 0] *= s; f[..., 0] *= s
    a = rng.uniform(0, 2 * np.pi, B)
    if az is not None:
        a = np.radians(90 - az[idx] + (rng.normal(0, 3, B) if augment else 0))
        if augment:
            a = a * s[:, 0]  # mirroring happens before turning; this keeps the camera on the +y line
    R = np.zeros((B, 3, 3)); R[:, 0, 0] = R[:, 1, 1] = np.cos(a); R[:, 0, 1] = -np.sin(a); R[:, 1, 0] = np.sin(a); R[:, 2, 2] = 1
    R = R.transpose(0, 2, 1)
    x, f = x @ R, f @ R
    x = x - x.mean(1, keepdims=True)
    scale = np.linalg.norm(x, axis=2).max(1)[:, None, None]
    x = x / scale
    if augment:
        x = x + rng.normal(size=x.shape) * rng.uniform(0, .008, (B, 1, 1))
    return torch.from_numpy(np.float32(x)), torch.from_numpy(np.float32(f))


@torch.no_grad()
def evaluate(model, D, n, device, bs=32, seed=123, noise=0.0, frame="random"):
    model.eval()
    rng = np.random.default_rng(seed)
    out = []
    for i in range(0, len(D["xyz"]), bs):
        idx = np.arange(i, min(i + bs, len(D["xyz"])))
        x, f = make_batch(D["xyz"], D["flow"], idx, n, rng, False, D["azimuth"] if frame == "camera" else None)
        if noise:  # sensor noise, std relative to object size; then re-normalise like a real observation
            x = x + noise * torch.from_numpy(np.float32(rng.normal(size=x.shape)))
            x = x - x.mean(1, keepdim=True)
            x = x / x.norm(dim=-1).amax(1)[:, None, None]
        p = model(x.to(device)).cpu().numpy()
        f = f.numpy()
        out.append(flow_metrics(p, f, np.linalg.norm(f, axis=-1) > 0))
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", default="data"); a.add_argument("--name", default="full_s0")
    a.add_argument("--steps", type=int, default=6000); a.add_argument("--batch", type=int, default=32)
    a.add_argument("--points", type=int, default=1024); a.add_argument("--lr", type=float, default=2e-3)
    a.add_argument("--seed", type=int, default=0); a.add_argument("--width", type=float, default=1.0)
    a.add_argument("--exclude", default="", help="comma separated procedural categories left out of training")
    a.add_argument("--eval-every", type=int, default=500)
    a.add_argument("--frame", default="random", choices=["random", "camera"])
    a = a.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    T, V = dict(np.load(f"{a.data}/train.npz")), dict(np.load(f"{a.data}/val.npz"))
    assert not set(T["obj"]) & set(V["obj"]) and not any(o.startswith("mw_") for o in {*T["obj"], *V["obj"]})
    for c in filter(None, a.exclude.split(",")):  # excluded from model selection as well
        for D in (T, V):
            keep = ~np.char.startswith(D["obj"], c + "_")
            for k in list(D): D[k] = D[k][keep]
    model = FlowNet(a.width).to(dev)
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 200) * .5 * (1 + math.cos(math.pi * s / a.steps)))
    print(f"{a.name}: {len(T['xyz'])} train views, {len(set(T['obj']))} objects, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params, {dev}", flush=True)
    log, best, run, t0 = [], 1e9, 0., time.time()
    for s in range(1, a.steps + 1):
        model.train()
        x, f = make_batch(T["xyz"], T["flow"], rng.integers(0, len(T["xyz"]), a.batch), a.points, rng, True, T["azimuth"] if a.frame == "camera" else None)
        loss = flow_loss(model(x.to(dev)), f.to(dev))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step(); sch.step()
        run += loss.item()
        if s % a.eval_every == 0 or s == a.steps:
            m = {k: float(v.mean()) for k, v in evaluate(model, V, a.points, dev, frame=a.frame).items()}
            log.append(dict(step=s, train_loss=run / (a.eval_every if s % a.eval_every == 0 else s % a.eval_every), **m)); run = 0.
            print({k: round(v, 4) for k, v in log[-1].items()}, f"{time.time() - t0:.0f}s", flush=True)
            if m["rmse"] < best:  # model selection on VALIDATION objects only
                best = m["rmse"]
                torch.save(dict(model=model.state_dict(), args=vars(a), step=s, val=m), f"checkpoints/{a.name}.pt")
            json.dump(log, open(f"results/log_{a.name}.json", "w"), indent=1)


def load(path, device="cpu"):
    c = torch.load(path, map_location=device, weights_only=True)
    m = FlowNet(c["args"]["width"]).to(device)
    m.load_state_dict(c["model"])
    m.frame, m.points = c["args"].get("frame", "random"), c["args"]["points"]
    return m.eval()


if __name__ == "__main__":
    main()
