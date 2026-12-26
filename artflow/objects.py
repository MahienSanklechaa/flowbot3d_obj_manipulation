"""Articulated objects: a procedural generator (training) and Meta-World assets (test only)."""
from __future__ import annotations
import os

import mujoco
import numpy as np

PROC_CATEGORIES = ("door", "oven", "lid", "drawer", "slider")

# Meta-World scene -> (file, body that carries the joint's subtree root lookup, sign of "open").
# sign = direction in joint space that OPENS the object. It is only used to build labels and to
# score episodes; it is never given to the network or the policy.
MW_OPENABLE = {
    "mw_door": ("sawyer_door_pull.xml", "doorjoint", -1),
    "mw_drawer": ("sawyer_drawer.xml", "goal_slidey", -1),
    "mw_window_v": ("sawyer_window.xml", "window_slide", +1),
    "mw_window_h": ("sawyer_window_horizontal.xml", "window_slide", +1),
    "mw_laptop": ("sawyer_laptop.xml", None, -1),
}
# Not "opening" tasks and no similar training category: reported separately as a stress test.
MW_STRESS = {
    "mw_lever": ("sawyer_lever_pull.xml", "LeverAxis", +1),
    "mw_doorlock": ("sawyer_door_lock.xml", None, +1),
    "mw_handle_press": ("sawyer_handle_press.xml", None, -1),
}


class Part:
    """One openable part: a hinge or slide joint and the bodies it carries."""

    def __init__(self, m, jid, sign):
        self.jid, self.sign = int(jid), int(sign)  # sign: joint direction that opens the part
        self.qadr, self.vadr = int(m.jnt_qposadr[jid]), int(m.jnt_dofadr[jid])
        self.link = int(m.jnt_bodyid[jid])
        lo, hi = m.jnt_range[jid]
        self.q_closed, self.q_open = (lo, hi) if sign > 0 else (hi, lo)
        self.is_hinge = m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE
        self.bodies = np.array([b for b in range(m.nbody) if self._carries(m, b)])

    def _carries(self, m, b):
        while b != 0 and b != self.link:
            b = m.body_parentid[b]
        return b == self.link


class ArtObject:
    """A MuJoCo object with one or more openable parts. Everything else is rigid."""

    def __init__(self, name, category, model, data, jid, sign):
        self.name, self.category, self.model, self.data = name, category, model, data
        m = model
        jids, signs = np.atleast_1d(jid), np.atleast_1d(sign)
        self.parts = [Part(m, j, s) for j, s in zip(jids, signs)]
        self.body_part = np.full(m.nbody, -1)  # part index per body, -1 = static
        for i, p in enumerate(self.parts):
            assert (self.body_part[p.bodies] == -1).all(), "openable parts must not be nested"
            self.body_part[p.bodies] = i
        root = np.array([self._root(b) for b in range(m.nbody)])
        visual = np.isin(m.geom_group, (0, 1, 2)) & (root == root[self.parts[0].link])[m.geom_bodyid]
        m.geom_group[~visual] = 5  # hide robot, table and collision proxies
        self.visual_geoms = np.flatnonzero(visual)
        self.geom_part = self.body_part[m.geom_bodyid]
        self.geom_moving = self.geom_part >= 0
        # Physics is reduced to the joints we care about: no gravity, no contacts.
        m.opt.gravity[:] = 0
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        m.opt.timestep = 0.002
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        for p in self.parts:
            m.jnt_stiffness[p.jid] = 0
            m.dof_frictionloss[p.vadr] = 0
            m.dof_damping[p.vadr] = 1.0 if p.is_hinge else 20.0
            m.dof_armature[p.vadr] = 0.01 if p.is_hinge else 0.1
            # Every moving part weighs 1 kg, so results do not depend on arbitrary default densities.
            k = 1.0 / m.body_mass[p.bodies].sum()
            m.body_mass[p.bodies] *= k
            m.body_inertia[p.bodies] *= k
        self.set_open_fraction(0.0)

    def _root(self, b):
        while b != 0 and self.model.body_parentid[b] != 0:
            b = self.model.body_parentid[b]
        return b

    # -- state -----------------------------------------------------------------
    def get_state(self):
        return self.data.qpos.copy()

    def set_state(self, q):
        self.data.qpos[:] = q
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)

    def set_open_fraction(self, f):
        """One value for all parts, or one value per part."""
        for p, v in zip(self.parts, np.broadcast_to(f, len(self.parts))):
            self.data.qpos[p.qadr] = p.q_closed + v * (p.q_open - p.q_closed)
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)

    def open_fractions(self):
        return np.array([(self.data.qpos[p.qadr] - p.q_closed) / (p.q_open - p.q_closed) for p in self.parts])

    def open_fraction(self):
        return float(self.open_fractions()[0])

    # -- geometry --------------------------------------------------------------
    def geom_corners(self, geoms):
        """World-space vertices (meshes) or bounding-box corners (primitives)."""
        m, d, out = self.model, self.data, []
        c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        for g in geoms:
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                k = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[k]: m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            else:
                v = m.geom_aabb[g, :3] + c * m.geom_aabb[g, 3:]
            out.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
        return np.concatenate(out)

    def bounds(self):
        p = self.geom_corners(self.visual_geoms)
        return p.min(0), p.max(0)


# ---------------------------------------------------------------------------- Meta-World
def load_metaworld(name: str) -> ArtObject:
    import importlib.util
    pkg = os.path.dirname(importlib.util.find_spec("metaworld").origin)
    fname, jname, sign = {**MW_OPENABLE, **MW_STRESS}[name]
    m = mujoco.MjModel.from_xml_path(os.path.join(pkg, "assets", "sawyer_xyz", fname))
    if jname is not None:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
    else:  # unnamed joint: the only 1-DoF joint that is not part of the robot
        cand = []
        for j in range(m.njnt):
            b = m.jnt_bodyid[j]
            chain = []
            while b != 0:
                chain.append(m.body(b).name)
                b = m.body_parentid[b]
            if m.jnt_type[j] in (2, 3) and not any(c in ("base", "right_hand", "hand") or
                                                    c.startswith("right_") for c in chain):
                cand.append(j)
        assert len(cand) == 1, (name, cand)
        jid = cand[0]
    # opaque, untextured: only geometry matters, and transparent panes must appear in depth
    m.mat_rgba[:, 3] = 1
    m.geom_rgba[:, 3] = 1
    return ArtObject(name, name, m, mujoco.MjData(m), jid, sign)


# ---------------------------------------------------------------------------- procedural
def _box(p, s, rgba="0.7 0.7 0.75 1"):
    s = np.maximum(s, 0.002)
    return (f'<geom type="box" pos="{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}" '
            f'size="{s[0]:.5f} {s[1]:.5f} {s[2]:.5f}" rgba="{rgba}"/>')


def _handle(rng, c, axis, out, size):
    """Bar or knob centred at c, sticking out along unit vector `out`; bar runs along `axis`."""
    c, axis, out = map(lambda v: np.asarray(v, float), (c, axis, out))
    kind = rng.choice(["bar", "bar", "squarebar", "knob"])
    gap, r, col = rng.uniform(.02, .06), rng.uniform(.005, .013), "0.2 0.2 0.25 1"
    if kind == "knob":
        e, R = c + out * gap, rng.uniform(.012, .03)
        return (f'<geom type="capsule" fromto="{" ".join(f"{v:.5f}" for v in (*c, *e))}" size="{r:.4f}" rgba="{col}"/>'
                f'<geom type="sphere" pos="{" ".join(f"{v:.5f}" for v in e)}" size="{R:.4f}" rgba="{col}"/>')
    h = rng.uniform(.25, .8) * size / 2
    a, b = c - axis * h, c + axis * h
    t = "capsule" if kind == "bar" else "box"
    seg = lambda p, q: (f'<geom type="{t}" fromto="{" ".join(f"{v:.5f}" for v in (*p, *q))}" '
                        f'size="{r:.4f}" rgba="{col}"/>')
    return seg(a, a + out * gap) + seg(b, b + out * gap) + seg(a + out * gap, b + out * gap)


def _carcass(w, d, h, t, front_open=True):
    """Hollow cabinet: centre at origin, front face towards -y."""
    g = [_box((0, d / 2 - t / 2, 0), (w / 2, t / 2, h / 2))]
    for s in (-1, 1):
        g += [_box((s * (w - t) / 2, 0, 0), (t / 2, d / 2, h / 2)),
              _box((0, 0, s * (h - t) / 2), (w / 2, d / 2, t / 2))]
    return g


def make_procedural(category: str, seed: int) -> ArtObject:
    rng = np.random.default_rng([PROC_CATEGORIES.index(category), seed])
    u = rng.uniform
    t = u(.008, .025)
    X, Y, Z, F = np.eye(3)[0], np.eye(3)[1], np.eye(3)[2], np.array([0, -1., 0])
    static, link, extra = [], [], ""
    if category in ("door", "oven"):
        w, h, d = u(.25, .7), u(.25, .9), u(.12, .5)
        if category == "oven":
            h = min(h, .6)
        static += _carcass(w, d, h, t)
        # the cabinet may continue next to / below the door as a plain fixed front
        if rng.random() < .35:
            e = u(.1, .4)
            if rng.random() < .5:
                static.append(_box((rng.choice([-1, 1]) * (w + e) / 2, 0, 0), (e / 2, d / 2, h / 2)))
            else:
                static.append(_box((0, 0, -(h + e) / 2), (w / 2, d / 2, e / 2)))
        T, yf = u(.008, .03), -d / 2
        if category == "door":
            s = rng.choice([-1, 1])  # hinge side
            org = np.array([s * w / 2, yf, 0])
            link.append(_box((-s * w / 2, -T / 2, 0), (w / 2 - .002, T / 2, h / 2 - .002)))
            c = np.array([-s * w * u(.8, .93), -T, u(-.3, .3) * h])
            link.append(_handle(rng, c, Z if rng.random() < .8 else X, F,
                                h * .5 if rng.random() < .8 else w * .2))
            axis, rngj = -s * Z * 1.0, (0, u(1.3, 2.1))
            # opening = free edge moves towards -y
            free = np.array([-s, 0, 0.])
            if np.cross(axis, free)[1] > 0:
                axis = -axis
        else:
            org = np.array([0, yf, -h / 2])
            link.append(_box((0, -T / 2, h / 2), (w / 2 - .002, T / 2, h / 2 - .002)))
            link.append(_handle(rng, (0, -T, h * u(.8, .93)), X, F, w))
            axis, rngj = X.copy(), (0, u(1.1, 1.6))
            if np.cross(axis, Z)[1] > 0:
                axis = -axis
        jt = "hinge"
    elif category == "lid":
        w, d, h = u(.2, .7), u(.2, .5), u(.02, .35)
        if h < .08:
            static.append(_box((0, 0, 0), (w / 2, d / 2, h / 2)))
        else:  # open-top box
            static.append(_box((0, 0, -h / 2 + t / 2), (w / 2, d / 2, t / 2)))
            for s in (-1, 1):
                static += [_box((s * (w - t) / 2, 0, 0), (t / 2, d / 2, h / 2)),
                           _box((0, s * (d - t) / 2, 0), (w / 2, t / 2, h / 2))]
        T = u(.008, .05)
        org = np.array([0, d / 2, h / 2])
        link.append(_box((0, -d / 2, T / 2), (w / 2, d / 2, T / 2)))
        if rng.random() < .5:
            link.append(_handle(rng, (0, -d, T / 2), X, F, w * .6))
        axis, rngj, jt = -X, (0, u(1.2, 2.0)), "hinge"
        if np.cross(axis, F)[2] < 0:
            axis = -axis
    elif category == "drawer":
        w, h, d = u(.2, .7), u(.1, .35), u(.2, .5)
        static += _carcass(w, d, h, t)
        if rng.random() < .6:  # rest of the cabinet, above and/or below
            for s in ((-1,), (1,), (-1, 1))[rng.integers(3)]:
                e = u(.08, .4)
                static.append(_box((0, 0, s * (h + e) / 2), (w / 2, d / 2, e / 2)))
        T, iw, ih = u(.008, .025), w - 2 * t - .006, h - 2 * t - .006
        org = np.array([0, -d / 2, 0])
        overlay = rng.random() < .5
        fw, fh = (w - .004, h - .004) if overlay else (iw, ih)
        link.append(_box((0, -T / 2 if overlay else T / 2, 0), (fw / 2, T / 2, fh / 2)))
        dl, side = d * .85, ih * u(.5, .9)
        for s in (-1, 1):
            link.append(_box((s * (iw / 2 - .004), dl / 2, -(ih - side) / 2), (.004, dl / 2, side / 2)))
        link += [_box((0, dl / 2, -ih / 2 + .004), (iw / 2, dl / 2, .004)),
                 _box((0, dl, -(ih - side) / 2), (iw / 2, .004, side / 2))]
        yh = -T if overlay else 0
        if w > .5 and rng.random() < .4:
            for s in (-1, 1):
                sub = np.random.default_rng([seed, 77])  # two identical handles
                link.append(_handle(sub, (s * w * .27, yh, 0), X, F, w * .3))
        else:
            link.append(_handle(rng, (0, yh, u(-.2, .2) * h), X, F, w * .7))
        axis, rngj, jt = F, (0, d * u(.5, .8)), "slide"
    elif category == "slider":  # sliding window / door: one fixed pane, one moving pane
        W, H, b, th = u(.3, .9), u(.3, .9), u(.015, .04), u(.02, .05)
        for s in (-1, 1):
            static += [_box((s * (W - b) / 2, 0, 0), (b / 2, th, H / 2)),
                       _box((0, 0, s * (H - b) / 2), (W / 2, th, b / 2))]
        if rng.random() < .5:
            static.append(_box((0, 0, -H / 2 - .01), (W * u(.5, .6), u(.04, .1), .01)))
        vertical = rng.random() < .5
        s = 1 if vertical else rng.choice([-1, 1])  # direction of opening
        ax = Z if vertical else X
        L, C = (H, W) if vertical else (W, H)
        inner, cross = L - 2 * b, C - 2 * b
        half = inner / 2 * u(.95, 1.08)
        fr, pane = u(.008, .025), u(.002, .006)
        def sash(y, bars):
            out, o = [], (X if vertical else Z)
            mk = lambda along, acr: (lambda v: tuple(np.abs(ax) * along + o * acr + Y * v))
            out.append(_box((0, y, 0), mk(half / 2, cross / 2)(pane), "0.6 0.8 0.95 1"))
            for q in (-1, 1):
                p = ax * q * (half - fr) / 2
                out.append(_box((p[0], y, p[2]), mk(fr / 2, cross / 2)(bars)))
                p = o * q * (cross - fr) / 2
                out.append(_box((p[0], y, p[2]), mk(half / 2, fr / 2)(bars)))
            return out
        yb = th * .45
        fixed = ax * s * (inner - half) / 2
        static += [g.replace('pos="', 'pos="', 1) for g in _shift(sash(yb, yb * .8), fixed)]
        org = -ax * s * (inner - half) / 2
        link += sash(-yb, yb * .8)
        along = u(-.9, .9) * (half - fr) / 2
        o = X if vertical else Z
        c = ax * along + o * (0 if vertical else u(-.25, .25) * cross) + F * (yb * 1.8)
        link.append(_handle(rng, c, o, F, cross * .35))
        axis, rngj, jt = ax * s, (0, inner - half if inner - half > .3 * inner else .45 * inner), "slide"
    else:
        raise ValueError(category)
    v = lambda a: " ".join(f"{x:.5f}" for x in a)
    xml = (f'<mujoco><compiler angle="radian"/><worldbody><body name="obj">{"".join(static)}'
           f'<body name="link" pos="{v(org)}"><joint name="j" type="{jt}" axis="{v(axis)}" '
           f'range="{rngj[0]:.5f} {rngj[1]:.5f}" limited="true"/>{"".join(link)}</body></body>'
           f'</worldbody></mujoco>')
    m = mujoco.MjModel.from_xml_string(xml)
    return ArtObject(f"{category}_{seed}", category, m, mujoco.MjData(m), 0, +1)


def _shift(geoms, off):
    out = []
    for g in geoms:
        a, rest = g.split('pos="', 1)
        p, rest = rest.split('"', 1)
        p = np.array(list(map(float, p.split()))) + off
        out.append(f'{a}pos="{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}"{rest}')
    return out


def load_object(name: str) -> ArtObject:
    if name.startswith("mw_"):
        return load_metaworld(name)
    if name.startswith("pm_"):
        from .partnet import load_partnet
        return load_partnet(name)
    cat, seed = name.rsplit("_", 1)
    return make_procedural(cat, int(seed))
