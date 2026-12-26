"""PointNet++ (single-scale grouping) that regresses one 3D flow vector per point. Pure PyTorch."""
import torch
import torch.nn as nn


def gather(x, idx):
    """x: B,N,C   idx: B,...  ->  B,...,C"""
    B = x.shape[0]
    return x[torch.arange(B, device=x.device).view(B, *[1] * (idx.dim() - 1)), idx]


@torch.no_grad()
def farthest_point_sample(xyz, m, random_start):
    B, N, _ = xyz.shape
    b = torch.arange(B, device=xyz.device)
    idx = torch.zeros(B, m, dtype=torch.long, device=xyz.device)
    dist = torch.full((B, N), 1e10, device=xyz.device)
    # deterministic start in eval: the point farthest from the centroid (order-independent)
    far = torch.randint(0, N, (B,), device=xyz.device) if random_start else \
        (xyz - xyz.mean(1, keepdim=True)).square().sum(-1).argmax(1)
    for i in range(m):
        idx[:, i] = far
        dist = torch.minimum(dist, (xyz - xyz[b, far][:, None]).square().sum(-1))
        far = dist.argmax(1)
    return idx


class MLP(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.lin = nn.ModuleList(nn.Linear(a, b, bias=False) for a, b in zip(dims, dims[1:]))
        self.bn = nn.ModuleList(nn.BatchNorm1d(b) for b in dims[1:])

    def forward(self, x):
        s = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1])
        for l, b in zip(self.lin, self.bn):
            x = torch.relu(b(l(x)))
        return x.view(*s, -1)


class SetAbstraction(nn.Module):
    def __init__(self, m, r, k, dims):
        super().__init__()
        self.m, self.r, self.k, self.mlp = m, r, k, MLP([dims[0] + 3, *dims[1:]])

    def forward(self, xyz, f):
        c = gather(xyz, farthest_point_sample(xyz, self.m, self.training))
        d, i = torch.cdist(c, xyz).topk(self.k, largest=False)
        i = torch.where(d > self.r, i[..., :1], i)  # outside the ball -> repeat nearest
        g = (gather(xyz, i) - c[:, :, None]) / self.r
        return c, self.mlp(torch.cat([g, gather(f, i)], -1)).amax(2)


class FeaturePropagation(nn.Module):
    def __init__(self, dims):
        super().__init__()
        self.mlp = MLP(dims)

    def forward(self, xyz, f, xyz_c, f_c):
        d, i = torch.cdist(xyz, xyz_c).topk(3, largest=False)
        w = 1 / (d.square() + 1e-8)
        up = (gather(f_c, i) * (w / w.sum(-1, keepdim=True))[..., None]).sum(2)
        return self.mlp(torch.cat([f, up], -1))


class FlowNet(nn.Module):
    """Input: B,N,3 normalised points and nothing else. Output: B,N,3 flow."""

    def __init__(self, w=1.0):
        super().__init__()
        c = lambda n: int(n * w)
        self.sa1 = SetAbstraction(256, .12, 24, [3, c(32), c(32), c(64)])
        self.sa2 = SetAbstraction(64, .3, 24, [c(64), c(64), c(64), c(128)])
        self.sa3 = SetAbstraction(16, .7, 24, [c(128), c(128), c(128), c(256)])
        self.glob = MLP([c(256) + 3, c(256), c(512)])
        self.up3 = MLP([c(256) + c(512), c(256)])
        self.fp2 = FeaturePropagation([c(128) + c(256), c(256), c(128)])
        self.fp1 = FeaturePropagation([c(64) + c(128), c(128), c(128)])
        self.fp0 = FeaturePropagation([3 + c(128), c(128), c(128)])
        self.head = nn.Sequential(nn.Linear(c(128), c(64)), nn.ReLU(), nn.Linear(c(64), 3))

    def forward(self, x):
        x1, f1 = self.sa1(x, x)
        x2, f2 = self.sa2(x1, f1)
        x3, f3 = self.sa3(x2, f2)
        g = self.glob(torch.cat([x3, f3], -1)).amax(1, keepdim=True).expand(-1, x3.shape[1], -1)
        f3 = self.up3(torch.cat([f3, g], -1))
        f2 = self.fp2(x2, f2, x3, f3)
        f1 = self.fp1(x1, f1, x2, f2)
        return self.head(self.fp0(x, x, x1, f1))


def flow_loss(pred, gt):
    """Paper's loss: per-point L2 norm of the error (not squared), averaged over points."""
    return (pred - gt).norm(dim=-1).mean()
