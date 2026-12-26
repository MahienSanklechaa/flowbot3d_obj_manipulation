"""Pick the setup on the DEV half of the unseen categories. The final half is not read here."""
import glob, json, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from artflow.partnet import category_of

ORDER, cat, score = ["random", "camera", "camera2k"], category_of(), {}  # simplest first: it wins ties
for f in glob.glob("results/dev_*_s0.json"):
    r = json.load(open(f)); n = re.match(r"dev_(.+)_s0", os.path.basename(f))[1]
    for m in ("flow", "flow_feel"):
        c = {}
        for o, v in r["policy"]["pm_unseen_dev"][m]["per_object"].items(): c.setdefault(cat[o], []).append(v)
        score[f"{n}+{m}"] = float(np.mean([np.mean(v) for v in c.values()]))
        print(f"{n}+{m}: dev success, average over categories {score[f'{n}+{m}']:.1%} |", {k: f"{np.mean(v):.0%} of {len(v)}" for k, v in sorted(c.items())})
key = lambda q: (ORDER.index(q.split("+")[0]), q)
best = max(sorted(score, key=key), key=score.get)
setup, method = best.split("+")
print("chosen:", best); json.dump(dict(chosen=setup, method=method, dev=score), open("results/choice.json", "w"), indent=1)
