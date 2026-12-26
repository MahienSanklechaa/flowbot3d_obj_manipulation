"""Builds the self-contained Kaggle notebooks. Each writes the package from its own cells."""
import json, os
R = os.path.join(os.path.dirname(__file__), "..")
cells = []
md = lambda s: cells.append(dict(cell_type="markdown", metadata={}, source=s))
code = lambda s: cells.append(dict(cell_type="code", metadata={}, source=s, outputs=[], execution_count=None))
md("# Opening unseen articulated objects with 3D articulation flow\n"
   "Re-implementation of the FlowBot3D idea (Eisner, Zhang, Held, RSS 2022) in MuJoCo.\n\n"
   "**Before running:** Settings → Accelerator → **GPU**, Settings → Internet → **On**. Then use **Save Version → Save & Run All** so it keeps running after you close the tab.\n\n"
   "Set `QUICK = True` first for a short smoke test, then `False` for the real run.")
code("QUICK = True   # True: short smoke test. False: full experiment (3 seeds + ablation)")
code("!pip install -q mujoco==3.3.0 metaworld==3.1.2\nimport os\nROOT = '/kaggle/working/artflow-manip' if os.path.isdir('/kaggle') else os.path.abspath('artflow-manip')\n"
     "for d in ('artflow','tests','scripts','data','results','figures','checkpoints'): os.makedirs(f'{ROOT}/{d}', exist_ok=True)\n%cd $ROOT")
WHAT = {"objects": "Objects: procedural generator (training) and Meta-World assets (test only)", "perception": "Depth camera to point cloud, and ground-truth flow",
        "data": "Object-level splits and dataset", "net": "PointNet++ flow network", "metrics": "Metrics", "train": "Training (model selection on validation objects only)",
        "sim": "Suction gripper simulator", "policy": "Policies: ours, baselines, oracle", "evaluate": "Evaluation"}
for f in ["artflow/__init__.py"] + [f"artflow/{m}.py" for m in WHAT] + ["tests/test_pipeline.py", "scripts/visualize.py", "scripts/report.py"]:
    k = os.path.basename(f)[:-3]
    if k in WHAT: md(f"### {WHAT[k]}")
    code(f"%%writefile {f}\n" + open(os.path.join(R, f)).read())
md("### Check that headless rendering works, with a CPU fallback")
code("import subprocess, sys\nT = 'import artflow, numpy as np; from artflow.objects import load_object; from artflow.perception import *; o=load_object(\"door_1\"); c=DepthCamera(o); print(\"points\", len(c.capture(View.sample(o, np.random.default_rng(0)))))'\n"
     "def works(gl):\n    os.environ['MUJOCO_GL'] = gl\n    r = subprocess.run([sys.executable, '-c', T], capture_output=True, text=True)\n    return 'points' in r.stdout\n"
     "if not works('egl'):\n    !apt-get -qq update && apt-get -qq install -y libosmesa6 libosmesa6-dev > /dev/null\n    assert works('osmesa'), 'no headless renderer available'\nprint('renderer:', os.environ['MUJOCO_GL'])")
md("### Correctness and leakage tests. Do not continue if any test fails.")
code("def run(cmd):\n    print('$', cmd, flush=True)\n    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n    skip = 0\n    for l in p.stdout:\n        if 'simulation is unstable' in l or (skip and not l.strip()): skip += 1; continue\n        print(l, end='', flush=True)\n    if skip: print(f'[{skip} simulator warning lines hidden]')\n    assert p.wait() == 0, 'command failed'\nrun('python -m pytest -q tests')")
md("### Data, training, evaluation")
code("A = dict(tpc=20, tv=5, epc=4, ev=5, mv=10, steps=200, ee=100, batch=32, ep=1, mep=3) if QUICK else \\\n    dict(tpc=400, tv=20, epc=20, ev=10, mv=100, steps=20000, ee=1000, batch=64, ep=3, mep=30)\n"
     "SEEDS = [0] if QUICK else [0, 1, 2]\n"
     "run(f\"python -m artflow.data --train-per-cat {A['tpc']} --train-views {A['tv']} --eval-per-cat {A['epc']} --eval-views {A['ev']} --mw-views {A['mv']}\")")
code("def train(name, extra=''):\n    run(f\"python -m artflow.train --name {name} --steps {A['steps']} --batch {A['batch']} --lr 2e-3 --eval-every {A['ee']} {extra}\")\n"
     "for s in SEEDS: train(f'full_s{s}', f'--seed {s}')\ntrain('nodoor_s0', '--exclude door')")
code("E = f\"--test-per-cat {A['epc']} --episodes {A['ep']} --mw-episodes {A['mep']}\"\n"
     "for s in SEEDS: run(f'python -m artflow.evaluate --ckpt checkpoints/full_s{s}.pt --out results/eval_full_s{s}.json {E}' + ('' if s == 0 else ' --methods flow'))\n"
     "run(f'python -m artflow.evaluate --ckpt checkpoints/nodoor_s0.pt --out results/eval_nodoor_s0.json --splits test,mw_openable --methods flow {E}')\n"
     "for n in ([0.01] if QUICK else [0.005, 0.01, 0.02, 0.04]):\n    run(f'python -m artflow.evaluate --ckpt checkpoints/full_s0.pt --out results/noise_{n}.json --splits test,mw_openable --methods flow --noise {n} {E}')")
code("run('python scripts/report.py'); run('python scripts/visualize.py --ckpt checkpoints/full_s0.pt')\nfrom IPython.display import Image, Markdown, display\ndisplay(Markdown(open('results/RESULTS.md').read()))\n"
     "for f in ('figures/flow_metaworld.png', 'figures/noise.png', 'figures/mw_door.gif'): display(Image(f))\n!rm -rf data && cd .. && zip -qr artflow_results.zip artflow-manip")
def save(name):
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i}"; c["source"] = c["source"].splitlines(keepends=True)
    json.dump(dict(cells=cells, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"), language_info=dict(name="python")), nbformat=4, nbformat_minor=5), open(f"{R}/{name}", "w"), indent=1)
    cells.clear()


SETUP, RENDER, RUN = (next("".join(c["source"]) for c in cells if k in c["source"] and not c["source"].startswith("%%writefile")) for k in ("!pip install -q mujoco", "def works(gl)", "def run(cmd)"))
RUN = RUN.rsplit("run('python -m pytest", 1)[0]
save("kaggle_artflow.ipynb")
WHAT |= {"partnet": "PartNet-Mobility loader and leak-safe split", "rl_env": "RL environment (version A_2)", "ppo": "PPO"}


def package(mods, extra):
    for f in ["artflow/__init__.py"] + [f"artflow/{m}.py" for m in mods] + extra:
        k = os.path.basename(f)[:-3]
        if f.startswith("artflow/") and k in WHAT: md(f"### {WHAT[k]}")
        code(f"%%writefile {f}\n" + open(os.path.join(R, f)).read())


CORE = ["objects", "perception", "data", "net", "metrics", "train", "sim", "policy", "evaluate"]
# ------------------------------------------------------------------ PartNet-Mobility
md("# 3D articulation flow on PartNet-Mobility\n"
   "**Keep this notebook PRIVATE.** The dataset licence does not allow sharing the data.\n\n"
   "Settings: Accelerator **GPU T4 x2**, Internet **On**. Add-ons > Secrets: tick **HF_TOKEN**.\n\n"
   "Run with `QUICK = True` first and look at the contact sheet: the bottom picture of each pair must be more open than the top one. Then set `False` and use Save Version > Save & Run All.")
code("QUICK = True")
code(SETUP.replace("artflow-manip", "artflow-partnet").replace("'data',", "'data_pm',"))
package(CORE + ["partnet"], ["tests/test_pipeline.py", "tests/fake_partnet.py", "tests/test_partnet.py", "scripts/contact_sheet.py", "scripts/report_partnet.py"])
md("### Get the data (kept in /tmp, so it never becomes part of the notebook output)")
code("import glob\nhit = glob.glob('/kaggle/input/**/35059.zip', recursive=True)\n"
     "if os.environ.get('ARTFLOW_PARTNET'): D = os.environ['ARTFLOW_PARTNET']\n"
     "elif hit: D = os.path.dirname(hit[0])\n"
     "else:\n    from kaggle_secrets import UserSecretsClient\n    from huggingface_hub import snapshot_download\n"
     "    D = snapshot_download('sapien-sim/PartNetMobility', repo_type='dataset', local_dir='/tmp/partnet', token=UserSecretsClient().get_secret('HF_TOKEN'))\n"
     "os.environ['ARTFLOW_PARTNET'] = D; os.environ['ARTFLOW_PM_INDEX'] = 'data_pm/index.json'\nprint(D, len(glob.glob(D + '/*.zip')), 'objects')")
code(RENDER)
code(RUN + "run('python -m artflow.partnet' + (' --limit 6' if QUICK else ''))")
md("### Tests on the generated files and on the real objects")
code("run('python -m pytest -q tests')")
code("run('python scripts/contact_sheet.py')\nfrom IPython.display import Image, Markdown, display\ndisplay(Image('figures/partnet_sheet.png'))")
code("A = dict(tv=8, ev=4, cap=2, steps=200, ee=100, batch=32, ep=1) if QUICK else dict(tv=40, ev=10, cap=25, steps=20000, ee=1000, batch=64, ep=2)\nSEEDS = [0] if QUICK else [0, 1, 2]\n"
     "run(f\"python -m artflow.data --source partnet --out data_pm --train-views {A['tv']} --eval-views {A['ev']} --cap {A['cap']}\")")
code("for s in SEEDS:\n    run(f\"python -m artflow.train --data data_pm --name partnet_s{s} --seed {s} --steps {A['steps']} --batch {A['batch']} --eval-every {A['ee']}\")")
code("for s in SEEDS:\n    run(f\"python -m artflow.evaluate --data data_pm --ckpt checkpoints/partnet_s{s}.pt --out results/eval_partnet_s{s}.json --splits pm_test,pm_unseen --episodes {A['ep']}\" + ('' if s == 0 else ' --methods flow'))")
code("run('python scripts/report_partnet.py')\ndisplay(Markdown(open('results/RESULTS_partnet.md').read()))\n!rm -f data_pm/*.npz")
GET = next("".join(c["source"]) for c in cells if "snapshot_download" in c["source"])
save("kaggle_partnet.ipynb")
# ------------------------------------------------------------------ unseen categories (doors)
md("# Why do doors fail, and can it be fixed?\n"
   "**Keep this notebook PRIVATE** (PartNet-Mobility licence).\n\n"
   "Settings: Accelerator **GPU T4 x2**, Internet **On**. Add-ons > Secrets: tick **HF_TOKEN**. Then Save Version > Save & Run All.\n\n"
   "Three setups are compared on one half of the unseen categories. The best one is then trained with 3 seeds and scored on the other half.")
code("QUICK = False")
code(SETUP.replace("artflow-manip", "artflow-doors").replace("'data',", "'data_pm',"))
package(CORE + ["partnet"], ["tests/test_pipeline.py", "tests/fake_partnet.py", "tests/test_partnet.py", "scripts/choose.py", "scripts/report_doors.py"])
code(GET)
code(RENDER)
code(RUN + "run('python -m artflow.partnet' + (' --limit 6' if QUICK else ''))\nrun('python -m pytest -q tests')")
md("### Data and helpers. Jobs run two at a time, one per GPU.")
code("import torch, time\nfrom concurrent.futures import ThreadPoolExecutor\n"
     "A = dict(tv=8, ev=4, cap=2, steps=60, ee=30, batch=16, dep=1, ep=1) if QUICK else dict(tv=40, ev=10, cap=25, steps=20000, ee=1000, batch=64, dep=3, ep=2)\n"
     "SEEDS = [0, 1] if QUICK else [0, 1, 2]\nSETUPS = {'random': '--frame random', 'camera': '--frame camera', 'camera2k': '--frame camera --points 2048'}\n"
     "def job(i, name, cmd):\n    env = dict(os.environ, OMP_NUM_THREADS='2')\n    if torch.cuda.device_count() > 1: env['CUDA_VISIBLE_DEVICES'] = str(i % 2)\n"
     "    t = time.time()\n    r = subprocess.run(cmd, shell=True, env=env, capture_output=True, text=True)\n"
     "    keep = [l for l in (r.stdout + r.stderr).splitlines() if l.strip() and 'unstable' not in l]\n"
     "    print(f'== {name}: {(time.time() - t) / 60:.0f} min\\n' + '\\n'.join(keep[:2] + ['...'] + keep[-4:] if len(keep) > 7 else keep), flush=True)\n    assert r.returncode == 0, name + ' failed:\\n' + r.stderr[-3000:]\n"
     "def two_at_a_time(jobs):\n    for k in range(0, len(jobs), 2):\n        with ThreadPoolExecutor(2) as ex: list(ex.map(lambda q: job(q[0], *q[1]), enumerate(jobs[k:k + 2])))\n"
     "def train(n, s): return (f'train {n} seed {s}', f\"python -m artflow.train --data data_pm --name {n}_s{s} --seed {s} --steps {A['steps']} --batch {A['batch']} --eval-every {A['ee']} {SETUPS[n]}\")\n"
     "def test(n, s, tag, splits, ep, methods): return (f'{tag} {n} seed {s}', f'python -m artflow.evaluate --data data_pm --ckpt checkpoints/{n}_s{s}.pt --out results/{tag}_{n}_s{s}.json --splits {splits} --episodes {ep} --methods {methods}')\n"
     "run(f\"python -m artflow.data --source partnet --halves --out data_pm --train-views {A['tv']} --eval-views {A['ev']} --cap {A['cap']}\")")
md("### Step 1: compare the setups on the dev half")
code("two_at_a_time([train(n, 0) for n in SETUPS] + [train('random', 1)])\n"
     "two_at_a_time([test(n, 0, 'dev', 'pm_unseen_dev', A['dep'], 'flow,flow_feel') for n in SETUPS])\nrun('python scripts/choose.py')\nimport json; BEST = json.load(open('results/choice.json'))['chosen']")
md("### Step 2: train the chosen setup with all seeds, then score old and new on objects that played no part in the choice")
code("todo = [(n, s) for n in dict.fromkeys(['random', BEST]) for s in SEEDS]\n"
     "two_at_a_time([train(n, s) for n, s in todo if not os.path.exists(f'checkpoints/{n}_s{s}.pt')])\n"
     "two_at_a_time([test(n, s, 'final', 'pm_test,pm_unseen_final', A['ep'], 'flow,flow_feel' + ('' if s else ',normal,normal_feel' if n == 'random' and BEST != 'random' else ',normal,normal_feel,random,oracle')) for n, s in todo])")
code("run('python scripts/report_doors.py')\nfrom IPython.display import Markdown, display\ndisplay(Markdown(open('results/RESULTS_doors.md').read()))\n!rm -f data_pm/*.npz")
save("kaggle_doors.ipynb")
# ------------------------------------------------------------------ version A_2 on PartNet
md("# Version A_2: does a predicted arrow help a robot that learns by trial and error?\n"
   "PPO agents that are identical except for one hint: none, surface normal, **predicted arrow (articulation flow)**, predicted arrow **trained with wrong arrows**, true arrow (upper limit).\n\n"
   "**Keep this notebook PRIVATE** (PartNet-Mobility licence).\n\n"
   "Settings: Accelerator **GPU T4 x2**, Internet **On**. Add-ons > Secrets: tick **HF_TOKEN**. **Add Input > Your Work > partnet_run2**, because the trained arrow networks and the object split come from that run.\n\n"
   "First run with `MODE = 'pilot'`. It practises and is examined on objects that are NOT in the final exam, so problems can be fixed without spoiling the final score. Then change it to `'full'`.")
code("MODE = 'pilot'   # 'pilot': short trial on other objects. 'full': the final experiment\nFULL_STYLE = 'turned_rule'   # used only by 'full': 'turned' or 'turned_rule', to be decided from the pilot")
code(SETUP.replace("artflow-manip", "artflow-rl").replace("'data',", "'data_pm',") + "\nassert MODE in ('quick', 'pilot', 'full'), MODE")
md("### Find the trained networks from partnet_run2 (checked first, so a missing input is noticed at once)")
code("import glob, json, shutil, collections\nIN = os.environ.get('ARTFLOW_INPUT', '/kaggle/input')\n"
     "NETS = [0] if MODE == 'pilot' else [0, 1] if MODE == 'quick' else [0, 1, 2]\n"
     "for s in NETS:\n    hit = glob.glob(f'{IN}/**/checkpoints/random_s{s}.pt', recursive=True)\n    assert len(hit) == 1, f'random_s{s}.pt found {len(hit)} times. Add Input > Your Work > partnet_run2 (once)'\n    shutil.copy(hit[0], 'checkpoints/')\n"
     "idx = glob.glob(f'{IN}/**/data_pm/index.json', recursive=True)\nassert len(idx) == 1, f'index.json found {len(idx)} times'\nshutil.copy(idx[0], 'data_pm/')\n"
     "E = json.load(open('data_pm/index.json')); print('networks', NETS, '| objects', dict(collections.Counter(e['split'] + ('_' + e['half'] if 'half' in e else '') for e in E)))")
package(CORE + ["partnet", "rl_env", "ppo"], ["tests/test_pipeline.py", "tests/fake_partnet.py", "tests/test_partnet.py", "tests/test_rl.py", "scripts/run_rl.py", "scripts/report_rl.py"])
code(GET)
code(RENDER)
code(RUN + "run('python -m pytest -q tests')")
md("### Train and examine. Results are saved after each round.\n`turned`: practice in randomly turned axes. `turned_rule`: the same, and the agent learns a correction to the hand-written rule.")
code("A = dict(quick='--train pm_val_a --test pm_val_b,pm_unseen_dev --steps 4096 --seeds 1 --per-cat 2 --views 1 --test-per-cat 1 --episodes 1 --cache 4 --cues raw,flow,flow_doubt',\n"
     "         pilot='--train pm_val_a --test pm_val_b,pm_unseen_dev --steps 100000 --seeds 2 --per-cat 0 --test-per-cat 5 --episodes 2 --cues raw,flow,flow_doubt',\n"
     "         full='--train pm_val --test pm_test,pm_unseen_final --steps 200000 --seeds 2 --per-cat 0 --test-per-cat 25 --episodes 2 --cues raw,flow,flow_doubt')[MODE]\n"
     "FLAGS = dict(turned='--turn any --residual 0', turned_rule='--turn any --residual 1')\n"
     "STYLES = [FULL_STYLE] if MODE == 'full' else list(FLAGS)\n"
     "for s in NETS:\n    for y in STYLES: run(f'python scripts/run_rl.py --ckpt checkpoints/random_s{s}.pt --first-seed {10 * s} --out results/rl_pm_{y}_f{s}.json {FLAGS[y]} {A}')")
code("from IPython.display import Image, Markdown, display\nfor y in STYLES:\n    run(f'python scripts/report_rl.py {y}'); display(Markdown(open(f'results/RESULTS_A2_{y}.md').read())); display(Image(f'figures/rl_curves_{y}.png'))")
save("kaggle_rl_A2.ipynb")
