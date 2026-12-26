import numpy as np


def flow_metrics(pred, gt, moving):
    """Per-view metrics. Cosine and magnitude use truly moving points only; RMSE uses all points."""
    err = np.sqrt(((pred - gt) ** 2).sum(-1).mean(-1))
    mp, mg = np.linalg.norm(pred, axis=-1), np.linalg.norm(gt, axis=-1)
    cos = (pred * gt).sum(-1) / np.maximum(mp * mg, 1e-8)
    n = np.maximum(moving.sum(-1), 1)
    a, b = mp > .1, mg > .1
    return dict(rmse=err, cos=(cos * moving).sum(-1) / n, mag_err=(abs(mp - mg) * moving).sum(-1) / n,
                iou=(a & b).sum(-1) / np.maximum((a | b).sum(-1), 1))


def by_object(vals, obj):
    """Average inside each object first, so that every object counts once."""
    return {o: float(np.mean(vals[obj == o])) for o in np.unique(obj)}


def cluster_ci(per_obj, n=2000, seed=0):
    """Mean and 95% bootstrap interval, resampling objects (views of one object are correlated)."""
    v = np.asarray(list(per_obj), float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    b = np.random.default_rng(seed).choice(v, (n, len(v))).mean(1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
