"""Writes small objects in the exact PartNet-Mobility file layout, so the loader is testable without the licensed data."""
import json, os, zipfile
import numpy as np

Q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]


def obj(lo, hi, flip=False, drop=()):
    v = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    f = [q[::-1] if flip else q for i, q in enumerate(Q) if i not in drop]
    return "mtllib a.mtl\n" + "".join("v %f %f %f\n" % p for p in v) + "vt 0 0\nvn 0 0 1\n" + "".join("f " + " ".join(f"{i + 1}/1/1" for i in q) + "\n" for q in f)


def write(root, oid, cat, model, W=.8, H=1.0, D=.5, door=(-0.0, 1.8), travel=.7):
    """Raw frame is y-up with the front at +z. Left hinged door with a knob, one drawer, a wheel."""
    M = {"body-1": obj((-W / 2, -H / 2, -D / 2), (W / 2, H / 2, -D / 2 + .02)), "body-2": obj((-W / 2, -H / 2, -D / 2), (-W / 2 + .02, H / 2, D / 2)),
         "body-3": obj((W / 2 - .02, -H / 2, -D / 2), (W / 2, H / 2, D / 2), flip=True), "body-4": obj((-W / 2, -.01, -D / 2), (W / 2, .01, D / 2)),
         "door-1": obj((0, 0, 0), (W, H / 2, .02), flip=True), "knob-1": obj((W - .1, H / 4 - .02, .02), (W - .06, H / 4 + .02, .07)),
         "drawer-1": obj((-W / 2, -H / 2, D / 2), (W / 2, -.02, D / 2 + .02)), "drawer-2": obj((-.1, -H / 4, D / 2 + .02), (.1, -H / 4 + .02, D / 2 + .06))}
    vis = lambda n, o="0 0 0": f'<visual name="{n}"><origin xyz="{o}"/><geometry><mesh filename="textured_objs/{n}.obj"/></geometry></visual>'
    urdf = f'''<?xml version="1.0" ?><robot name="partnet_{model}"><link name="base"/>
<link name="link_0">{vis("door-1")}</link>
<joint name="joint_0" type="revolute"><origin xyz="{-W / 2} 0 {D / 2}"/><axis xyz="0 -1 0"/><child link="link_0"/><parent link="link_3"/><limit lower="{door[0]}" upper="{door[1]}"/></joint>
<link name="link_1">{vis("drawer-1")}{vis("drawer-2")}</link>
<joint name="joint_1" type="prismatic"><origin xyz="0 0 0"/><axis xyz="0 0 1"/><child link="link_1"/><parent link="link_3"/><limit lower="0" upper="{D * travel}"/></joint>
<link name="link_2">{vis("knob-1")}</link>
<joint name="joint_2" type="continuous"><origin xyz="0 0 0"/><axis xyz="0 0 1"/><child link="link_2"/><parent link="link_0"/></joint>
<link name="link_3">{"".join(vis(f"body-{i}") for i in (1, 2, 3, 4))}</link>
<joint name="joint_3" type="fixed"><origin rpy="1.570796326794897 0 -1.570796326794897" xyz="0 0 0"/><child link="link_3"/><parent link="base"/></joint></robot>'''
    os.makedirs(root, exist_ok=True)
    with zipfile.ZipFile(f"{root}/{oid}.zip", "w") as z:
        z.writestr(f"{oid}/mobility.urdf", urdf)
        z.writestr(f"{oid}/semantics.txt", "link_0 hinge rotation_door\nlink_1 slider drawer\nlink_2 hinge knob\nlink_3 heavy furniture_body\n")
        z.writestr(f"{oid}/meta.json", json.dumps(dict(model_cat=cat, model_id=model)))
        for n, t in M.items():
            z.writestr(f"{oid}/textured_objs/{n}.obj", t)


def make_set(root, per_cat=6):
    from artflow.partnet import TRAIN_CATS, UNSEEN_CATS
    r, i = np.random.default_rng(0), 1000
    for c in TRAIN_CATS + UNSEEN_CATS:
        for _ in range(per_cat):
            write(root, i, c, f"model{i}", r.uniform(.5, 1), r.uniform(.6, 1.2), r.uniform(.3, .6)); i += 1
    write(root, 9001, "StorageFurniture", "model1000", .5, .5, .5)          # same model id as 1000
    write(root, 9002, "StorageFurniture", "twin", .77, .91, .41); write(root, 9003, "Door", "twin2", .77, .91, .41)  # same shape, two ids
    with zipfile.ZipFile(f"{root}/9004.zip", "w") as z: z.writestr("9004/meta.json", '{"model_cat": "Safe", "model_id": "x"}')  # broken


if __name__ == "__main__":
    import sys; make_set(sys.argv[1])
