"""PartNet loader and split. Uses generated files; also checks real objects when ARTFLOW_PARTNET is set."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import artflow
import mujoco
import numpy as np
import pytest

import fake_partnet
from artflow import partnet
from artflow.perception import DepthCamera, View, ground_truth_flow
from artflow.policy import Oracle, rollout
from artflow.sim import SuctionEnv

REAL = os.path.isdir(os.environ.get("ARTFLOW_PARTNET", ""))


@pytest.fixture()
def fake(tmp_path, monkeypatch):
    fake_partnet.make_set(str(tmp_path / "pm"))
    monkeypatch.setenv("ARTFLOW_PARTNET", str(tmp_path / "pm")); monkeypatch.setenv("ARTFLOW_PM_INDEX", str(tmp_path / "index.json"))
    partnet._build.cache_clear(); partnet._index.cache_clear(); yield; partnet._build.cache_clear(); partnet._index.cache_clear()


def check_flow(o):
    """Labels equal finite-difference motion, for each part separately; points agree with a ray caster."""
    n = len(o.parts); f = np.linspace(.2, .5, n); o.set_open_fraction(f)
    cam, v = DepthCamera(o), View.sample(o, np.random.default_rng(3)); P, gid = cam.capture(v, True); cam.close()
    part = o.geom_part[gid]; F = ground_truth_flow(o, P, part); b, d = o.model.geom_bodyid[gid], o.data
    loc = np.einsum("nji,nj->ni", d.xmat[b].reshape(-1, 3, 3), P - d.xpos[b])
    for i in range(n):
        g = f.copy(); g[i] += 1e-5; o.set_open_fraction(g)
        mv = np.einsum("nij,nj->ni", d.xmat[b].reshape(-1, 3, 3), loc) + d.xpos[b] - P; k = part == i
        assert np.abs(mv[~k]).max(initial=0) < 1e-9  # parts move independently
        if k.sum() > 20:
            a, c = mv[k].ravel(), F[k].ravel(); assert a @ c / np.linalg.norm(a) / np.linalg.norm(c) > .999
    o.set_open_fraction(f); pos = v.pose()[0]; grp = np.array([1, 1, 1, 0, 0, 0], np.uint8); hit = np.zeros(1, np.int32); e = []
    for q in P[np.random.default_rng(0).choice(len(P), 100)]:
        u = q - pos; L = np.linalg.norm(u); e.append(abs(mujoco.mj_ray(o.model, o.data, pos, u / L, grp, 1, -1, hit) - L))
    assert np.median(e) < 5e-3


def test_loader_orientation_parts_and_flow(fake):
    o = partnet.load_partnet("pm_1000")
    assert [p.is_hinge for p in o.parts] == [True, False]  # the knob is not an openable part
    assert o.body_part[o.model.body("link_2").id] == 0      # but it travels with the door
    check_flow(o); o.set_open_fraction([0, 0]); a = o.geom_corners([o.model.body("link_1").geomadr[0]]).mean(0)
    o.set_open_fraction([0, 1]); m = o.geom_corners([o.model.body("link_1").geomadr[0]]).mean(0) - a
    assert m[1] < -.1 and abs(m[0]) < 1e-6 and abs(m[2]) < 1e-6  # drawer comes out towards -y, the camera side


def test_single_sided_meshes_have_no_holes(fake):
    o = partnet.load_partnet("pm_1000"); cam = DepthCamera(o); v = View(90, -10, 3., np.zeros(3)); P, gid = cam.capture(v, True); cam.close()
    door = gid == o.model.body("link_0").geomadr[0]  # this panel is written with inverted faces
    assert door.sum() > 1000


def test_split_has_no_shared_models_shapes_or_categories(fake):
    partnet.build_index(2); E = partnet._index(partnet.index_path()); by = {e["id"]: e for e in E}
    assert "9004" not in by and by["9001"]["split"] == by["1000"]["split"]
    assert by["9002"]["split"] == "dropped" and by["9003"]["split"] == "unseen"
    live = [e for e in E if e["split"] != "dropped"]
    for key in ("model", "fp"):
        s = {}
        for e in live: s.setdefault(e[key], set()).add(e["split"])
        assert all(len(v) == 1 for v in s.values())
    assert not {e["cat"] for e in live if e["split"] == "unseen"} & {e["cat"] for e in live if e["split"] != "unseen"}


def test_oracle_opens_multi_part_objects(fake):
    for k in range(4):
        e = SuctionEnv(partnet.load_partnet(f"pm_{1000 + k}"), k); assert rollout(e, Oracle(e))["success"]


@pytest.mark.skipif(not REAL, reason="real PartNet-Mobility not available")
def test_real_objects():
    ids = partnet.split_ids("val", 2) + partnet.split_ids("unseen", 2); assert ids
    bad = []
    for n in ids:
        try: check_flow(partnet.load_partnet(n))
        except AssertionError as e: bad.append((n, str(e)[:80]))
    assert len(bad) <= .1 * len(ids), bad


def test_trivial_and_undefined_parts_are_left_out(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTFLOW_PARTNET", str(tmp_path)); partnet._build.cache_clear()
    fake_partnet.write(str(tmp_path), 1, "KitchenPot", "a", travel=.08)                    # only the door is left
    assert [p.is_hinge for p in partnet.load_partnet("pm_1").parts] == [True]
    fake_partnet.write(str(tmp_path), 2, "KitchenPot", "b", door=(-1., 1.), travel=.08)
    with pytest.raises(partnet.Skip): partnet.load_partnet("pm_2")
    partnet._build.cache_clear()


def test_objects_with_broken_physics_are_detected(fake):
    o = partnet.load_partnet("pm_1000")
    assert partnet.physics_ok(o) and (o.open_fractions() == 0).all()
    o.model.dof_armature[0] = np.nan
    assert not partnet.physics_ok(o)


def test_pilot_and_final_exam_objects_are_different(fake):
    partnet.build_index(2); S = {k: set(partnet.split_ids(k)) for k in ("train", "val", "val_a", "val_b", "test", "unseen_dev", "unseen_final")}
    assert S["val_a"] | S["val_b"] == S["val"] and not S["val_a"] & S["val_b"]
    assert not (S["val_a"] | S["val_b"] | S["unseen_dev"] | S["train"]) & (S["test"] | S["unseen_final"])


def test_dev_and_final_halves_share_nothing(fake):
    partnet.build_index(2); partnet._index.cache_clear()
    d, f, u = (partnet.split_ids(k) for k in ("unseen_dev", "unseen_final", "unseen"))
    assert not set(d) & set(f) and set(d) | set(f) == set(u) and d and f
    E = {"pm_" + e["id"]: e for e in partnet._index(partnet.index_path())}
    for k in ("model", "fp"): assert not {E[o][k] for o in d} & {E[o][k] for o in f}
