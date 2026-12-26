"""Compact PPO with a Gaussian policy (Schulman et al., 2017)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class ActorCritic(nn.Module):
    """base: optional hand-written rule (torch, batch of observations -> actions). The network then only learns a
    correction that is added to it (residual RL, Johannink et al. 2019; Silver et al. 2018)."""

    def __init__(self, n_obs, n_act, h=64, base=None):
        super().__init__()
        self.base = base
        net = lambda k: nn.Sequential(nn.Linear(n_obs, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, k))
        self.pi, self.v = net(n_act), net(1)
        self.log_std = nn.Parameter(torch.full((n_act,), -.5 if base is None else -1.2))
        with torch.no_grad():
            self.pi[-1].weight *= .1

    def mean(self, o):
        return self.pi(o) if self.base is None else self.pi(o) + self.base(o)

    def dist(self, o):
        return torch.distributions.Normal(self.mean(o), self.log_std.clamp(-3, .5).exp())

    @torch.no_grad()
    def act(self, o):
        return self.mean(torch.as_tensor(o)).numpy()


def gae(r, v, done, last_v, gamma, lam):
    """Generalised advantage estimation. r, v, done: T,N."""
    adv, a = np.zeros_like(r), 0.
    for t in reversed(range(len(r))):
        nv = last_v if t == len(r) - 1 else v[t + 1]
        a = r[t] + gamma * nv * (1 - done[t]) - v[t] + gamma * lam * (1 - done[t]) * a
        adv[t] = a
    return adv


def train(envs, steps, seed, T=64, epochs=8, mb=256, lr=1e-3, gamma=.98, lam=.95, clip=.2, vf=.5, log=None, base=None):
    torch.manual_seed(seed)
    rng, N = np.random.default_rng(seed), len(envs)
    o = np.stack([e.reset() for e in envs])
    ac = ActorCritic(o.shape[1], 3, base=base)
    opt, hist, iters, ends = torch.optim.Adam(ac.parameters(), lr), [], steps // (T * N), []
    for it in range(iters):
        for g in opt.param_groups:
            g["lr"] = lr * (1 - it / iters)
        O, A, LP, R, V, D = [], [], [], [], [], []
        for _ in range(T):
            with torch.no_grad():
                ot = torch.as_tensor(o); d = ac.dist(ot); a = d.sample()
                LP.append(d.log_prob(a).sum(-1).numpy()); V.append(ac.v(ot)[:, 0].numpy())
            O.append(o); A.append(a.numpy()); out = [e.step(x) for e, x in zip(envs, A[-1])]
            R.append([x[1] for x in out]); D.append([float(x[2]) for x in out])
            ends += [x[3] for x in out if x[2]]
            o = np.stack([e.reset() if x[2] else x[0] for e, x in zip(envs, out)])
        R, D, V = np.array(R, np.float32), np.array(D, np.float32), np.array(V, np.float32)
        with torch.no_grad():
            lv = ac.v(torch.as_tensor(o))[:, 0].numpy()
        adv = gae(R, V, D, lv, gamma, lam); ret = torch.as_tensor((adv + V).ravel())
        O, A, LP = (torch.as_tensor(np.concatenate(x)) for x in (O, A, LP)); adv = torch.as_tensor(adv.ravel())
        for _ in range(epochs):
            for k in np.array_split(rng.permutation(len(O)), len(O) // mb):
                d = ac.dist(O[k]); lp = d.log_prob(A[k]).sum(-1); ratio = (lp - LP[k]).exp()
                ad = (adv[k] - adv[k].mean()) / (adv[k].std() + 1e-8)
                loss = -torch.min(ratio * ad, ratio.clamp(1 - clip, 1 + clip) * ad).mean() + vf * (ac.v(O[k])[:, 0] - ret[k]).square().mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(ac.parameters(), .5); opt.step()
        if ends:
            w = ends[-200:]
            hist.append(dict(step=(it + 1) * T * N, success=float(np.mean([x["success"] for x in w])), slips=float(np.mean([x["slips"] for x in w]))))
            if log and (it + 1) % 10 == 0:
                log(hist[-1])
    return ac, hist
