"""Version A_2 experiment: PPO agents with different visual cues, identical everything else.
Generated objects:  python scripts/run_rl.py --ckpt checkpoints/full_s0.pt --out results/rl_gen_f0.json
PartNet-Mobility:   python scripts/run_rl.py --ckpt checkpoints/random_s0.pt --train pm_val --test pm_test,pm_unseen_final --out results/rl_pm_f0.json"""
import argparse, json, os, sys, time, zlib
os.environ["OMP_NUM_THREADS"] = "1"  # training workers are forked, which is only safe without a thread pool
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import artflow  # noqa: F401
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import torch

from artflow import ppo
from artflow.data import split_names
from artflow.rl_env import CUES, OBS_DIM, OpenEnv, Scene, base_rule, rule_feel_flip, rule_flow, rule_flow_then_feel
from artflow.train import load

G = {}


def scenes(n, views, model, dev, cache, parts):
    """Scenes of one object. Training: up to `parts` parts per view. Test: one random visible part per view."""
    out, obj, cam = [], None, None
    for v in range(views):
        for k in range(parts):
            s = Scene(n, zlib.crc32(f"rl/{n}/{v}".encode()), model, dev, obj=obj, cam=cam, cache=cache, nth=k)
            obj, cam = s.obj, s.env.cam
            if not s.ok:
                break
            out.append(s)
    if cache or not out:  # training uses cached perception only; open renderers cost a lot of memory
        cam.close()
    return out


def train_one(a):
    cue, seed, steps = a
    torch.set_num_threads(1)
    envs = [OpenEnv(G["scenes"], cue, 1000 * seed + i, augment=G["turn"]) for i in range(16)]
    ac, h = ppo.train(envs, steps, seed, base=G["base"])
    return cue, seed, ac.state_dict(), h


def init(ckpt, nets, base, wid):
    torch.set_num_threads(1)
    with wid.get_lock():
        i = wid.value; wid.value += 1
    G["dev"] = f"cuda:{i % torch.cuda.device_count()}" if torch.cuda.is_available() else "cpu"
    G["model"] = load(ckpt, G["dev"])
    G["agents"] = {}
    for (c, s), sd in nets.items():
        ac = ppo.ActorCritic(OBS_DIM, 3, base=base); ac.load_state_dict(sd); G["agents"][f"{c}/{s}"] = (c, ac.act)
    for c in ("flow", "normal"):
        G["agents"] |= {f"rule_{c}/0": (c, rule_flow), f"rule_{c}_then_feel/0": (c, rule_flow_then_feel), f"rule_{c}_feel_flip/0": (c, rule_feel_flip)}
    G["agents"]["random/0"] = ("raw", None)


def evaluate_one(a):
    """Live perception, held-out object, same start / part / grasp / camera for every agent."""
    n, episodes = a
    S, R = scenes(n, episodes, G["model"], G["dev"], 0, 1), {}
    for k, (cue, f) in G["agents"].items():
        R[k] = []
        for i, s in enumerate(S):
            r, rnd = np.random.default_rng(zlib.crc32(f"ep/{n}/{i}".encode())), np.random.default_rng(i)
            s.env.rng = np.random.default_rng(i)  # the same choice of points for every agent
            e = OpenEnv([s], cue, 0, live=True); o = e.reset(s, r.uniform(0, .1), int(r.integers(10 ** 6))); d = False
            while not d:
                o, _, d, info = e.step(f(o) if f else rnd.normal(size=3))
            R[k].append(info)
    if S: S[0].env.cam.close()
    return n, R


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--ckpt", required=True); a.add_argument("--out", required=True); a.add_argument("--steps", type=int, default=150_000)
    a.add_argument("--train", default="rl"); a.add_argument("--test", default="test,mw_openable"); a.add_argument("--exclude", default="", help="comma separated name prefixes")
    a.add_argument("--turn", default="any", choices=["yaw", "any"]); a.add_argument("--residual", type=int, default=0)
    a.add_argument("--seeds", type=int, default=3); a.add_argument("--first-seed", type=int, default=0)
    a.add_argument("--per-cat", type=int, default=12); a.add_argument("--views", type=int, default=2); a.add_argument("--parts", type=int, default=3); a.add_argument("--cache", type=int, default=12)
    a.add_argument("--test-per-cat", type=int, default=20); a.add_argument("--episodes", type=int, default=2); a.add_argument("--mw-episodes", type=int, default=20)
    a.add_argument("--cues", default=",".join(CUES))
    a.add_argument("--workers", type=int, default=os.cpu_count()); a = a.parse_args()
    dev = "cpu"  # the main process must not touch the GPU, because it forks the training workers; evaluation uses the GPU
    model, t0 = load(a.ckpt, dev), time.time()
    say = lambda *x: print(*x, f"[{(time.time() - t0) / 60:.1f} min]", flush=True)
    train_names = [n for n in split_names(a.train, a.per_cat) if not a.exclude or not n.startswith(tuple(a.exclude.split(",")))]
    tests = {sp: split_names(sp, a.test_per_cat) for sp in a.test.split(",")}
    flow_names = split_names("pm_train" if a.train.startswith("pm_") else "train", 0 if a.train.startswith("pm_") else 1000)
    held = [n for v in tests.values() for n in v]
    assert not set(train_names) & (set(held) | set(flow_names)) and not set(held) & set(flow_names), "object used twice"
    saved, sig = a.out.replace("results/", "checkpoints/").replace(".json", ".pt"), json.dumps({k: v for k, v in vars(a).items() if k not in ("test", "test_per_cat", "episodes", "mw_episodes", "workers")})
    old = torch.load(saved, weights_only=True) if os.path.exists(saved) else {}
    if old.get("sig") == sig:  # examination failed or was stopped earlier: do not train again
        nets, hist = {tuple(k.split("/")): sd for k, sd in old["nets"].items()}, json.loads(old["hist"]); say("trained agents found, only the examination is repeated")
    else:
        G["turn"], G["base"] = a.turn, base_rule if a.residual else None
        G["scenes"] = [s for n in train_names for s in scenes(n, a.views, model, dev, a.cache, a.parts)]
        say(len(G["scenes"]), "training scenes from", len({s.name for s in G["scenes"]}), "objects")
        nets, hist = {}, {}
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as ex:
            for c, s, sd, h in ex.map(train_one, [(c, s, a.steps) for s in range(a.first_seed, a.first_seed + a.seeds) for c in a.cues.split(",")]):
                nets[c, s] = sd; hist[f"{c}/{s}"] = h
                say(c, s, "end of training:", h[-1] if h else None)
        G.clear()
        torch.save(dict(sig=sig, hist=json.dumps(hist), nets={f"{c}/{s}": sd for (c, s), sd in nets.items()}), saved)
    res, ctx = {}, mp.get_context("spawn")
    with ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=init, initargs=(a.ckpt, nets, base_rule if a.residual else None, ctx.Value("i", 0))) as ex:
        for sp, names in tests.items():
            res[sp] = {}
            for n, R in ex.map(evaluate_one, [(n, a.mw_episodes if sp.startswith("mw") else a.episodes) for n in names]):
                for k, v in R.items():
                    if v: res[sp].setdefault(k, {})[n] = v
            say(sp, len(next(iter(res[sp].values()))), "of", len(names), "objects have a visible part")
            for k, v in res[sp].items(): print(f"  {k:26s} success {np.mean([np.mean([i['success'] for i in x]) for x in v.values()]):.3f}  slips {np.mean([i['slips'] for x in v.values() for i in x]):.2f}")
    json.dump(dict(args=vars(a), train_objects=train_names, hist=hist, results=res), open(a.out, "w"))
