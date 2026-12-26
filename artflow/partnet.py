"""PartNet-Mobility objects (Xiang et al., CVPR 2020) as MuJoCo models, and a leak-safe split.

Reads the official per-object zips directly:  <id>/mobility.urdf, semantics.txt, meta.json, textured_objs/*.obj
Set ARTFLOW_PARTNET to the folder with the zips. The data is licensed: never commit or publish it."""
from __future__ import annotations
import argparse, collections, functools, hashlib, io, json, os, struct, zipfile
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .objects import ArtObject

# Category roles follow FlowBot3D where the category has a part that is opened by pulling.
TRAIN_CATS = ("StorageFurniture", "Refrigerator", "Microwave", "TrashCan", "Window", "Laptop", "Toilet", "Kettle")
UNSEEN_CATS = ("Door", "Safe", "Oven", "Dishwasher", "WashingMachine", "Table", "Box", "KitchenPot")
OPENABLE = {"rotation_door", "door", "translation_door", "drawer", "lid", "rotation_lid", "translation_lid",
            "translation_window", "rotation_window", "screen"}
MAX_FACES = 600_000
MIN_TRAVEL = .1  # a slide must travel at least this share of the object's size


def root_dir():
    return os.environ.get("ARTFLOW_PARTNET", "partnet")


def index_path():
    return os.environ.get("ARTFLOW_PM_INDEX", "data_pm/index.json")


def _vec(s, n=3):
    return np.array(list(map(float, s.split()))) if s else np.zeros(n)


def _pose(el):
    o = el.find("origin") if el is not None else None
    if o is None:
        return np.zeros(3), Rotation.identity()
    return _vec(o.get("xyz")), Rotation.from_euler("xyz", _vec(o.get("rpy")))  # URDF: fixed-axis rpy


def _read_obj(text):
    V, F = [], []
    for l in text.splitlines():
        if l.startswith("v "):
            V.append(l.split()[1:4])
        elif l.startswith("f "):
            i = [int(t.split("/")[0]) for t in l.split()[1:]]
            i = [k - 1 if k > 0 else len(V) + k for k in i]
            F += [(i[0], i[k], i[k + 1]) for k in range(1, len(i) - 1)]
    return np.array(V, float).reshape(-1, 3), np.array(F, int).reshape(-1, 3)


def _msh(V, F):
    """MuJoCo binary mesh. Faces are stored in both orientations: the source meshes are single-sided
    and MuJoCo does not draw back faces, which would leave holes in the depth image."""
    F = np.concatenate([F, F[:, ::-1]])
    return struct.pack("4i", len(V), 0, 0, len(F)) + V.astype("<f4").tobytes() + F.astype("<i4").tobytes()


class Skip(Exception):
    """Object cannot be used; the message is counted in the index report."""


def parse(oid):
    """-> category, model_id, links{name: (V, F)}, joints, openable {link: part name}"""
    with zipfile.ZipFile(os.path.join(root_dir(), f"{oid}.zip")) as z:
        meta = json.loads(z.read(f"{oid}/meta.json"))
        sem = {l.split()[0]: l.split()[1:] for l in z.read(f"{oid}/semantics.txt").decode().splitlines() if l.strip()}
        root = ET.fromstring(z.read(f"{oid}/mobility.urdf"))
        links, faces = {}, 0
        for ln in root.findall("link"):
            Vs, Fs, n = [], [], 0
            for vis in ln.findall("visual"):
                mesh = vis.find("geometry/mesh")
                try:
                    V, F = _read_obj(z.read(f"{oid}/{mesh.get('filename')}").decode(errors="ignore"))
                except KeyError:
                    raise Skip("missing mesh file")
                if len(F) == 0:
                    continue
                t, R = _pose(vis)
                Vs.append(R.apply(V * (_vec(mesh.get("scale")) if mesh.get("scale") else 1.0)) + t)
                Fs.append(F + n); n += len(V)
            if Vs:
                V, F = np.concatenate(Vs), np.concatenate(Fs)
                used, inv = np.unique(F, return_inverse=True)
                links[ln.get("name")] = (V[used], inv.reshape(-1, 3))
                faces += len(F)
    if faces > MAX_FACES:
        raise Skip("mesh too large")
    if not np.isfinite(np.concatenate([v for v, _ in links.values()] or [np.full((1, 3), np.nan)])).all():
        raise Skip("invalid vertices")
    joints = {}
    for j in root.findall("joint"):
        lim = j.find("limit")
        joints[j.find("child").get("link")] = dict(
            parent=j.find("parent").get("link"), type=j.get("type"), pose=_pose(j),
            axis=_vec(j.find("axis").get("xyz")) if j.find("axis") is not None else np.array([1., 0, 0]),
            lo=float(lim.get("lower", 0)) if lim is not None else 0., hi=float(lim.get("upper", 0)) if lim is not None else 0.)
    cat = meta["model_cat"]
    size = max((np.ptp(v, axis=0).max() for v, _ in links.values()), default=1.)
    opens, why = {}, collections.Counter()
    for l, s in sem.items():
        j = joints.get(l)
        if j is None or l not in links or len(s) < 2 or s[1] not in OPENABLE or j["type"] not in ("revolute", "prismatic"):
            continue
        span = j["hi"] - j["lo"]
        # A lid that lifts by a hair would count as "opened" after one pull, even a random one.
        if span < (.2 if j["type"] == "revolute" else MIN_TRAVEL * size) or np.linalg.norm(j["axis"]) < 1e-6:
            why["barely moves"] += 1
            continue  # hardly moves
        if cat != "Laptop" and j["type"] == "revolute" and j["lo"] < -.1 and j["hi"] > .1:
            why["swings both ways"] += 1
            continue  # swings both ways from rest: "opening" is not defined
        opens[l] = s[1]
    for l in list(opens):  # keep only the outermost openable part
        p = joints[l]["parent"]
        while p in joints:
            if p in opens:
                opens.pop(l); break
            p = joints[p]["parent"]
    if not opens:
        raise Skip("no openable part" + (f" ({why.most_common(1)[0][0]})" if why else ""))
    return cat, meta["model_id"], links, joints, opens


@functools.lru_cache(8)
def _build(oid):
    cat, model, links, joints, opens = parse(oid)
    kids = collections.defaultdict(list)
    for c, j in joints.items():
        kids[j["parent"]].append(c)
    assets, meshes, order = {}, [], []
    fmt = lambda a: " ".join(f"{x:.8g}" for x in a)

    def body(l):
        x = ""
        if l in joints:
            t, R = joints[l]["pose"]
            q = R.as_quat()
            x += f'<body name="{l}" pos="{fmt(t)}" quat="{fmt([q[3], *q[:3]])}">'
        else:
            x += f'<body name="{l}">'
        if l in opens:
            j = joints[l]
            order.append(l)
            x += (f'<joint name="j_{l}" type="{"hinge" if j["type"] == "revolute" else "slide"}" axis="{fmt(j["axis"])}" '
                  f'range="{j["lo"]:.8g} {j["hi"]:.8g}" limited="true"/>'
                  '<inertial pos="0 0 0" mass="1" diaginertia="0.02 0.02 0.02"/>')
        if l in links:
            assets[f"{l}.msh"] = _msh(*links[l])
            meshes.append(f'<mesh name="{l}" file="{l}.msh" inertia="shell"/>')
            x += f'<geom type="mesh" mesh="{l}" contype="0" conaffinity="0" rgba="{"0.55 0.7 0.85 1" if l in opens else "0.75 0.72 0.68 1"}"/>'
        return x + "".join(body(c) for c in kids[l]) + "</body>"

    roots = [l for l in {j["parent"] for j in joints.values()} if l not in joints]
    if len(roots) != 1:
        raise Skip("no single root")
    # The URDF root rotation makes z point up and the front face -x. Turn it to -y like all our objects.
    tree = body(roots[0])
    xml = (f'<mujoco><compiler angle="radian" balanceinertia="true" boundmass="1e-6" boundinertia="1e-9"/>'
           f'<asset>{"".join(meshes)}</asset><worldbody><body name="obj" euler="0 0 {np.pi / 2:.8f}">{tree}</body></worldbody></mujoco>')
    return cat, model, xml, assets, tuple(order), {l: opens[l] for l in order}


def load_partnet(name) -> ArtObject:
    cat, _, xml, assets, order, _ = _build(name[3:])
    try:
        m = mujoco.MjModel.from_xml_string(xml, assets)
    except ValueError as e:
        raise Skip("MuJoCo: " + str(e).split("\n")[0][:60])
    # PartNet convention: the lower limit is closed and the upper limit is open
    return ArtObject(name, cat, m, mujoco.MjData(m), [m.joint(f"j_{l}").id for l in order], [1] * len(order))


def physics_ok(o, steps=25):
    """MuJoCo resets an object silently when its physics breaks. Decided here, before any method is run."""
    o.set_open_fraction(.5)
    o.data.time = 0
    o.data.qfrc_applied[:] = .1
    for _ in range(steps):
        mujoco.mj_step(o.model, o.data)
    ok = abs(o.data.time - steps * o.model.opt.timestep) < 1e-9 and np.isfinite(o.data.qpos).all()  # a reset also resets the clock
    o.data.qfrc_applied[:] = 0
    o.set_open_fraction(0)
    return bool(ok)


# ---------------------------------------------------------------------------- split
def _entry(oid):
    try:
        with zipfile.ZipFile(os.path.join(root_dir(), f"{oid}.zip")) as z:
            cat = json.loads(z.read(f"{oid}/meta.json"))["model_cat"]
        if cat not in TRAIN_CATS + UNSEEN_CATS:
            return dict(id=oid, cat=cat, skip="category not used")
        o = load_partnet(f"pm_{oid}")
        if not physics_ok(o):
            raise Skip("physics unstable")
        lo, hi = o.bounds()
        dims = (hi - lo) / np.linalg.norm(hi - lo)
        _, model, _, _, order, names = _build(oid)
        # shape fingerprint: catches the same 3D model uploaded under two different ids
        fp = f"{int(o.model.nmeshvert)}/{int(o.model.nmeshface)}/" + "/".join(f"{d:.2f}" for d in sorted(dims))
        return dict(id=oid, cat=cat, model=model, fp=fp, parts=[names[l] for l in order])
    except Skip as e:
        return dict(id=oid, cat=cat, skip=str(e))
    except Exception as e:  # noqa: BLE001  one broken file must not stop the build, but it is reported
        return dict(id=oid, cat="?", skip=f"{type(e).__name__}")


def _u(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16) / 16 ** 12


def assign_splits(entries):
    """Objects sharing a model id or a fingerprint form one group; a group never crosses splits."""
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            a = parent[a]
        return a
    for e in entries:
        parent[find("m" + e["model"])] = find("f" + e["fp"])
    groups = collections.defaultdict(list)
    for e in entries:
        groups[find("m" + e["model"])].append(e)
    for g in groups.values():
        u = _u(min(e["model"] for e in g))
        unseen = any(e["cat"] in UNSEEN_CATS for e in g)
        half = "dev" if _u("half" + min(e["model"] for e in g)) < .5 else "final"  # unseen categories: choose on dev, report on final
        for e in g:
            if e["cat"] in UNSEEN_CATS:
                e["split"], e["half"] = "unseen", half
            elif unseen:
                e["split"] = "dropped"  # a twin sits in an unseen category
            else:
                e["split"] = "train" if u < .7 else "val" if u < .8 else "test"
    return entries


def build_index(workers, limit=0):
    ids = sorted(f[:-4] for f in os.listdir(root_dir()) if f.endswith(".zip"))
    if limit:  # quick mode: a few objects per category
        by = collections.defaultdict(list)
        for i in ids:
            with zipfile.ZipFile(os.path.join(root_dir(), f"{i}.zip")) as z:
                by[json.loads(z.read(f"{i}/meta.json"))["model_cat"]].append(i)
        ids = [i for c in TRAIN_CATS + UNSEEN_CATS for i in by[c][:limit]]
    with ProcessPoolExecutor(workers) as ex:
        E = list(ex.map(_entry, ids, chunksize=4))
    used = assign_splits([e for e in E if "skip" not in e])
    os.makedirs(os.path.dirname(index_path()) or ".", exist_ok=True)
    json.dump(used, open(index_path(), "w"), indent=0)
    print("used", len(used), "of", len(E), "| splits", dict(collections.Counter(e["split"] for e in used)))
    print("skipped:", dict(collections.Counter(f"{e['cat']}: {e['skip']}" for e in E if "skip" in e and e["skip"] != "category not used")))
    t = collections.Counter((e["cat"], e["split"]) for e in used)
    for c in TRAIN_CATS + UNSEEN_CATS:
        print(f"  {c:17s}", {s: t[c, s] for s in ("train", "val", "test", "unseen", "dropped") if t[c, s]})


@functools.lru_cache(1)
def _index(path):
    return json.load(open(path))


def split_ids(split, per_cat=0):
    """Names in one split, at most `per_cat` per category (0 = all), chosen by hash and not by result."""
    out, n = [], collections.Counter()
    split, _, half = split.partition("_")  # "unseen_dev" / "unseen_final"; other splits: "val_a" / "val_b"
    for e in sorted((e for e in _index(index_path()) if e["split"] == split and half in ("", e.get("half") or ("a" if _u("ab" + e["fp"]) < .5 else "b"))), key=lambda e: _u("order" + e["id"])):
        if not per_cat or n[e["cat"]] < per_cat:
            n[e["cat"]] += 1
            out.append(f"pm_{e['id']}")
    return out


def category_of():
    return {f"pm_{e['id']}": e["cat"] for e in _index(index_path())}


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--workers", type=int, default=os.cpu_count()); a.add_argument("--limit", type=int, default=0)
    a = a.parse_args()
    build_index(a.workers, a.limit)
