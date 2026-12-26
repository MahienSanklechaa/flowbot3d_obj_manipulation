# Opening unseen articulated objects with 3D articulation flow

A robot looks at a cupboard, drawer or window with a depth camera, predicts **how every visible point would move if the object opened**, grabs a high-motion point with a suction gripper and follows the predicted motion, re-observing after every step.

This is an independent re-implementation of the idea in **FlowBot3D: Learning 3D Articulation Flow to Manipulate Articulated Objects** (Eisner, Zhang, Held, RSS 2022, [arXiv:2205.04382](https://arxiv.org/abs/2205.04382)), with a new simulator, new training data and a stricter train/test separation. It does **not** reproduce the paper's benchmark, so its numbers must not be compared with the paper's.

![flow](figures/flow_metaworld.png)

## Main results (PartNet-Mobility, 162 unseen objects, 3 training seeds)

| Success rate | Ours (flow + touch) | Pull along surface normal + touch | Random |
|---|---|---|---|
| New objects from training categories (74) | **84.9%** | 50.0% | 2.7% |
| Categories never seen in training (88) | **48.7%** | 34.7% | 1.1% |

With the grasp given, adding predicted flow raised slip-free openings from 4% to 85% for the PPO agents. RL matched the hand-coded rule it started from and did not beat it. Details, limits and failures are in the sections below.


## Pipeline

```mermaid
flowchart LR
  A[Generated furniture<br/>600 objects, 5 types] --> B[Depth render<br/>to point cloud]
  B --> C[True flow label<br/>from joint axis]
  C --> D[Train PointNet++<br/>flow network]
  D --> E[Grasp flat point<br/>with largest flow]
  E --> F[Pull along flow,<br/>look again, repeat]
  G[Meta-World objects<br/>TEST ONLY] --> E
```

## First test: generated furniture and Meta-World (CPU preview run, one seed, 3,000 training steps)

Success = opened to within 10% of fully open, with at most 3 grasps. See `results/RESULTS.md` for all tables.

| Method | Generated furniture, 100 unseen objects | Meta-World, 5 objects never in training |
|---|---|---|
| **Ours** | 81% | 69% |
| Pull along surface normal | 38% | 23% |
| Random | 3% | 3% |
| Oracle (true flow, upper bound) | 100% | 100% |

- **Doors never seen in training:** success on generated doors falls from 93% to 27%, and on the Meta-World door from 57% to 17%.
- **Depth noise:** almost no effect up to 1% of object size on generated furniture; at 2% success falls to 37%.
- **One seed only.** Per-object Meta-World results change a lot between training runs (the vertical window went from 100% to 0% in the no-doors run). Use the 3-seed Kaggle run for any number you quote.

What fails:
- **Horizontal window, 0%.** The network cannot tell which way the pane slides.
- **Door, 57%.** Average direction is good (cosine 0.97), but arrows near the protruding handle are off by 30 to 60 degrees at times, which breaks the suction.
- **Lever, door lock and press handle (stress test), about 1%.** Nothing like them is in the training data, so the method does not transfer to them.
- Meta-World has only 5 openable objects, so the interval there is very wide. Read it per object.

## How leakage is prevented

| Risk | Protection | Checked by |
|---|---|---|
| Same object in train and test | Split by object, not by view; separate seed ranges | `test_splits_are_disjoint_at_object_and_geometry_level` |
| Tuning on the test set | Checkpoint and policy settings chosen on validation objects only; Meta-World never used for either | assertion in `train.py` |
| Policy sees the joint or the moving part | Policy receives only points and its own gripper position; no part mask | `test_observation_contains_no_privileged_fields`, `test_policy_output_depends_only_on_the_observation` |
| Network memorises "front faces -y" | Random rotation about vertical in training, testing and every episode | `make_batch`, `SuctionEnv` |
| Scale or position gives the answer away | Normalised using observed points only | `test_world_pose_and_scale_do_not_reach_the_network` |
| Wrong labels | Labels compared with actual simulated motion for all object types | `test_flow_equals_simulated_motion` |
| Task too easy | Random pulling must fail and the true-flow oracle must succeed | results table |

## Differences from the paper

- Data: the main experiment trains on generated furniture and tests on Meta-World. A second experiment uses PartNet-Mobility, with our own split and object filter, so its numbers are not comparable with the paper's.
- Simulator: MuJoCo with an idealised suction gripper (a spring that detaches when the pull is over about 30 degrees off). No robot arm, gravity or collisions.
- The object is assumed to be already separated from the background.
- No part mask is given to the network. The paper uses one in simulation, not on the real robot.
- Compact network, 1,024 points, higher learning rate. Grasp filter uses flatness only.

The generator's object types (door, oven, lid, drawer, sliding window) were chosen knowing which objects Meta-World contains. The assets are never used in training, but the *categories* overlap. The "trained without doors" experiment tests a category that is truly absent.

## PartNet-Mobility

`artflow/partnet.py` loads the real PartNet-Mobility objects, including furniture with several doors and drawers. Category roles follow the paper where the category has a part that opens:

- **Training categories:** storage furniture, refrigerator, microwave, trash can, window, laptop, toilet, kettle (objects split 70/10/20 into train, validation and test).
- **Never seen in training:** door, safe, oven, dishwasher, washing machine, table, box, pot.
- Objects sharing a model id or a shape fingerprint always stay on the same side of the split.
- No part mask: the network must find every openable part itself, and an episode succeeds when any one of them is opened.
- Left out: parts that swing both ways from rest, because "opening" is not defined for them, and slides that travel less than 10% of the object's size (mostly kettle and pot lids), because one random pull would already count as success.

**Results** (3 training seeds, 2 episodes per object and method; all tables in `results/RESULTS_doors.md`)

After a pull that worked, the gripper follows the motion it has just felt ("touch"). The heuristic gets the same touch rule, so the comparison is fair.

| Success rate | Ours (flow + touch) | Ours (flow only) | Normal heuristic + touch | Normal heuristic | Random | True flow, no touch |
|---|---|---|---|---|---|---|
| New objects, training categories (74 objects) | **84.9% ± 2.4%** | 78.4% | 50.0% | 33.8% | 2.7% | 91.2% |
| Categories never seen in training (88 objects) | **48.7% ± 2.8%** | 42.0% | 34.7% | 25.0% | 1.1% | 89.8% |

± is the standard deviation over seeds. Against the heuristic with touch, ours is ahead by 35 points on new objects (95% interval over objects 24 to 45) and by 14 points on new categories (3 to 24). Touch adds about 6.5 points to our method in both groups (intervals 1 to 13 and 2 to 11).

**How the version was chosen.** The unseen categories were split into two halves. Six variants were compared on the first half with one seed; the table uses only the second half. An earlier run had already scored most objects of the second half with the flow-only version, and its overall result (doors were weak) motivated these variants.

What does not work:
- **Room doors: 11%, against 58% for the heuristic with touch.** The predicted direction is mostly wrong (cosine 0.21), so there is no good first pull to follow. No training category looks like a door set in a frame.
- **Points in the camera's own frame did not help.** They gave 45% on the selection half, against 49% for the first version, although they helped on generated furniture (57% to 73%). The generated furniture was not a reliable guide to real doors: there, touch and the camera frame together raised doors from 20% to 92%.
- **Washing machines 31%**, although true flow opens all of them.
- **True flow with the same rule is not at 100%** (dishwashers 68%), so the follow-the-flow rule itself is part of the gap.

**Leak check.** No model id or shape fingerprint appears in more than one split. PartNet also has look-alikes built from the same template with other proportions, and the fingerprint does not catch those: 12 of the 74 new objects have one in training or validation. Without them our score is 87% and the lead over the heuristic with touch is 38 points, so they do not inflate the result.

One safe (`pm_102389`) is skipped for every method, because MuJoCo becomes unstable on it (`physics_ok`). The first run, without touch and on all 135 objects of the unseen categories, is in `results/RESULTS_partnet.md` (36.2%). It covers a different set of objects, so do not compare it with the 48.7% above.

The dataset is licensed for non-commercial research. Get it from the authors; it must not be added to this repository. `kaggle_doors.ipynb` runs the experiment above and `kaggle_partnet.ipynb` the first version.

## Version A_2: reinforcement learning

PPO agents learn to open objects after a grasp is secured. They differ only in one visual hint: none, predicted flow, or predicted flow **trained with wrong arrows** (the first pilot also had surface normal and true flow). All of them feel the gripper position, how far the last pull really moved, and slips. None sees the joint angle. RL trains on objects the flow network never saw, and scores use a third, separate set.

```mermaid
flowchart LR
  A[Flow networks from<br/>kaggle_doors] --> B[RL practice on validation objects<br/>the networks never trained on]
  B --> C[Agents that differ<br/>in one hint]
  C --> D[Pilot: other half of validation<br/>+ dev half of unseen categories]
  D --> E[Final exam: test objects<br/>+ final half of unseen categories]
```

**Trained with wrong arrows.** In a quarter of the practice tries the arrow is turned to a random direction, without telling the agent, so that it learns to check the arrow by touch.

### Final result (one run on objects never used for RL practice or for choices)

6 runs per agent (3 flow networks x 2 seeds), 200,000 pulls each, 53 practice objects, 2 tries per object. The grasp is given and is the same for every agent, so these numbers are **not comparable** with the full task above. "Clean" = opened without a single slip. All tables: `results/RESULTS_A2_turned_rule.md`.

| Agent | Known categories, 74 objects: success / clean | New categories, 87 objects: success / clean |
|---|---|---|
| PPO, touch only | 74% / 4% | 74% / 2% |
| PPO + predicted flow | 89% / 85% | 76% / 62% |
| PPO + predicted flow, trained with wrong arrows | **89% / 85%** | **76% / 63%** |
| Rule: follow the flow | 82% / 74% | 60% / 40% |
| Rule: flow, then felt motion (the rule the agents start from) | 89% / 86% | 76% / 64% |
| Rule: surface normal, felt motion, reverse after a slip | 78% / 59% | **91% / 71%** |

What it shows:
- **Predicted flow mostly buys a right first pull.** Slip-free success rises by 81 points on known categories (95% interval 74 to 87) and 61 on new ones (53 to 68). Overall success rises by 15 points on known categories (10 to 20), but on new categories the gain is not clear (+3, -5 to +11).
- **RL did not improve on the rule it started from:** +0.5 (0 to 2) and +0.1 points (-2 to 2).
- **Training with wrong arrows made no difference:** +0.3 (-1 to 2) and +0.4 (-2 to 2). The gain seen in the pilots did not hold up.
- **On new categories the surface-normal rule is better** than the agents by 15 points (7 to 22). Much of this is room doors (28% against 100%), where the predicted flow is mostly wrong. Without doors the gap is 5 points and unclear (-1 to 12). On known categories the agents are better by 11 points (4 to 18), mainly because of sliding windows.

"PPO, touch only" also contains the felt-motion half of the rule, so it is not RL from scratch.

### How this setup was chosen

- **Slip limit.** With 5 slips allowed, touch only scored 98% on generated furniture by pulling in random directions until something moved, so the limit was set to 3, the number of grasps in the full task. The share of wrong arrows was lowered from 50% to 25% there, because at 50% the agent ignored the arrow.
- **Two pilots on PartNet** (`results/pilot`; 50 other objects, 27 practice objects, 2 seeds, 100,000 pulls). Success of PPO + flow, trained with wrong arrows:

| Practice | Known categories (17) | New categories (33) |
|---|---|---|
| Turned about the vertical only | 91% | 64% |
| Turned in any way | 90% | 61% |
| Turned in any way + correction added to the rule (residual RL), **chosen** | 97% | 82% |

In the first two, agents kept obeying wrong arrows after the part had started to move. The choice was made by a criterion fixed before the second pilot. Two further agents (surface normal, true flow) were dropped before the final run to save time.

### First version (5 slips allowed, no turning of scenes in training)

**Preliminary run (3 seeds, 60,000 steps, flow network from the CPU preview):**

| Agent | Generated, unseen objects | Meta-World | Slips per episode (generated) |
|---|---|---|---|
| PPO, touch only | 96% ± 5% | 92% ± 3% | 1.97 |
| PPO + surface normal | 90% ± 1% | 81% ± 6% | 1.27 |
| PPO + predicted flow | 87% ± 1% | 77% ± 2% | 0.78 |
| PPO + true flow (upper bound) | 100% ± 0% | 98% ± 0% | 0.00 |
| Rule: follow predicted flow | 85% | 72% | 0.96 |
| Rule: flow first, then follow felt motion | 90% | 88% | 0.54 |
| Random direction | 0% | 0% | 5.00 |

What it shows:
- **Faster learning.** Training success passes 50% after about 19k steps with predicted flow and 29k with touch only.
- **Gentler.** With flow the gripper slips 0.78 times per episode, against 1.97 with touch only.
- **But not more successful in the end.** On unseen objects the touch-only agent wins by 9 points (95% interval 3 to 17). It has 5 slips to feel its way, while the flow agent trusts the flow even when it is wrong.
- **The cause is one object type.** On sliding windows the flow agent reaches 43% and the touch-only agent 98%. On doors and ovens the flow agent is slightly better. True flow reaches 100%, so better flow is what is missing.

![curves](figures/rl_curves.png)

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q tests
python -m artflow.data
python -m artflow.train --name full_s0 --steps 3000 --batch 24
python -m artflow.evaluate --ckpt checkpoints/full_s0.pt --out results/eval_full_s0.json
python scripts/report.py && python scripts/visualize.py --ckpt checkpoints/full_s0.pt
```

`kaggle_rl_A2.ipynb` runs version A_2 on PartNet. `kaggle_artflow.ipynb` runs the full experiment on a Kaggle GPU: 2,000 objects, 20,000 steps, 3 seeds, the no-doors ablation and the depth-noise study.

## Credit
Method: Eisner, Zhang, Held (RSS 2022). Network: PointNet++ (Qi et al., 2017). Test assets: Meta-World (Yu et al., 2019), PartNet-Mobility (Xiang et al., 2020). RL: PPO (Schulman et al., 2017).
