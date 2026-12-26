"""Closed (top) and open (bottom) pictures of PartNet objects, to check by eye that 'open' really means open."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import artflow  # noqa: F401
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from artflow.partnet import TRAIN_CATS, UNSEEN_CATS, category_of, load_partnet
from artflow.perception import DepthCamera, View

cat = category_of(); n = 3
fig, ax = plt.subplots(4, 4 * n, figsize=(22, 11)); [a.axis("off") for a in ax.ravel()]
for i, c in enumerate(TRAIN_CATS + UNSEEN_CATS):
    for j, o in enumerate([o for o in cat if cat[o] == c][:n]):
        ob = load_partnet(o); cam = DepthCamera(ob); v = View.sample(ob, np.random.default_rng(j)); im = []
        for f in (0, .8): ob.set_open_fraction(f); im.append(cam.rgb(v))
        a = ax[i // 4, (i % 4) * n + j]; a.imshow(np.concatenate(im)); a.set_title(f"{c}\n{o}", fontsize=8); cam.close()
fig.tight_layout(); fig.savefig("figures/partnet_sheet.png", dpi=80)
