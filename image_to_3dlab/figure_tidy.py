"""Four repairs a finished game figure needs when its model was made elsewhere, on the GLB itself.

Hy3D figures went through the auto-rig and `game_ready.py` without a complaint and still showed four faults in the
running game (AssetFurnace Support D377, D381). Each is repaired here for any figure, from what the file itself says:

* **`bring_strays_home`**: a fist hanging beside the thigh gets patches of the leg's bone from the auto-rig; once the
  arm rises they stay at the hip and drag long spikes between the two. A patch whose whole rim belongs to bones far
  away in the skeleton takes its rim's weights.
* **`soften_between_legs`**: an auto-rig gives the cloth between the legs wholly to one leg or the other, so a pose
  with the legs apart folds the few triangles there into a hard lump. The skin weights there go over into the hips
  and the crumpled triangles are smoothed, in a region measured by the skeleton's own hip joints, and only as far as
  poses then fold them less. Only the legs' own surface counts (what a leg bone sees first, facing away from it): the
  inside of a long coat or a robe hanging round the legs keeps its weights and its shape.
* **`glow_gap`**: a game draws a halo by blurring the glow map, and the blur does not know where a UV island ends: a
  light line at an island's edge glows on whatever part lies beside it in the map. The glow fades out where another,
  dark island is nearer than the gap, and the space between the islands stays dark.
* **`drop_unused`**: merging bones or swapping a picture leaves the old nodes, accessors and buffer views in the file
  (4 of 13 MB on that figure). Whatever nothing refers to goes.

Pure numpy on the GLB, no Blender. Every function returns (glb, numbers) and gives the GLB back as it was when there is
nothing to do.
"""

from __future__ import annotations

import io

import numpy as np

from .glb_turn import build_glb, parse_glb

FAR_HOPS = 4                    # two neighbouring points whose bones are this many bones apart tear when one bone moves
STRAY_SHARE = 0.01              # a point's share of a bone farther away than that, with no such bone's skin beside it, goes
HIPS, LEGS, KNEES = "Hips", ("LeftUpperLeg", "RightUpperLeg"), ("LeftLowerLeg", "RightLowerLeg")
# The region between the legs, in half hip-joint distances from the middle of the two hip joints: (zero at, full at).
# Set on a figure fixed by hand in a running game (D377): 10 cm to the sides and to front and back, 13 cm down, 4 cm up at 9.8 cm.
SIDE = (1.02, 0.71)
BELOW, ABOVE = (-1.38, -0.97), (0.41, 0.10)
BEHIND, AHEAD = (-0.97, -0.87), (0.97, 0.87)
SMOOTH_PASSES = 6
CALM, CALM_PASSES, CALM_REACH = 0.3, 2, 0.06
FOLD = 60.0                     # degrees between two neighbouring triangles from which an edge counts as a fold
GLOW_GAP = 3                    # texels at 1024: the widest halo a game may draw without reaching the next island
GLOW_ON = 0.1                   # a texel brighter than this share glows


# --- reading and writing accessors ---------------------------------------------------------------------------------

_TYPES = {5120: "<i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _place(doc: dict, index: int) -> tuple[int, np.dtype, int, int]:
    """(first byte, dtype, count, width) of accessor INDEX; a strided or sparse one is refused."""
    accessor = doc["accessors"][index]
    if "sparse" in accessor or "bufferView" not in accessor:
        raise ValueError("sparse accessors are not supported")
    view = doc["bufferViews"][accessor["bufferView"]]
    dtype, width = np.dtype(_TYPES[accessor["componentType"]]), _WIDTH[accessor["type"]]
    if view.get("byteStride", dtype.itemsize * width) != dtype.itemsize * width:
        raise ValueError("interleaved buffers are not supported")
    return view.get("byteOffset", 0) + accessor.get("byteOffset", 0), dtype, accessor["count"], width


def read_accessor(doc: dict, binary: bytes, index: int) -> np.ndarray:
    start, dtype, count, width = _place(doc, index)
    return np.frombuffer(bytes(binary[start:start + count * width * dtype.itemsize]), dtype).reshape(count, width).copy()


def write_accessor(doc: dict, binary: bytearray, index: int, values: np.ndarray) -> None:
    """VALUES over accessor INDEX, in the accessor's own type."""
    start, dtype, count, width = _place(doc, index)
    data = np.asarray(values).astype(dtype).tobytes()
    if len(data) != count * width * dtype.itemsize:
        raise ValueError("an accessor keeps its size")
    binary[start:start + len(data)] = data


def joint_places(doc: dict, binary: bytes, skin: int = 0) -> tuple[list[str], np.ndarray]:
    """(joint names, (J, 3) where each joint stands when the figure is bound) from the skin's inverse bind matrices."""
    entry = doc["skins"][skin]
    names = [doc["nodes"][j].get("name", f"joint{j}") for j in entry["joints"]]
    inverse = read_accessor(doc, binary, entry["inverseBindMatrices"]).astype(np.float64).reshape(-1, 4, 4)
    return names, np.linalg.inv(inverse.transpose(0, 2, 1))[:, :3, 3]


# --- patches on a far bone -----------------------------------------------------------------------------------------

def _hops(parents: dict, names: list[str]) -> np.ndarray:
    """(J, J): how many bones lie between each two joints, walking the skeleton."""
    count = len(names)
    apart = np.full((count, count), count, int)
    np.fill_diagonal(apart, 0)
    for i, name in enumerate(names):
        up = parents.get(name)
        if up in names:
            apart[i, names.index(up)] = apart[names.index(up), i] = 1
    for k in range(count):
        apart = np.minimum(apart, apart[:, [k]] + apart[[k], :])
    return apart


def home_weights(faces: np.ndarray, weights: np.ndarray, apart: np.ndarray) -> tuple[np.ndarray, dict]:
    """(V, J) WEIGHTS of welded points with every stray patch and every stray share on the bones round it, and what was
    found.

    An edge tears when its two points' main bones are `FAR_HOPS` or more apart. Without the torn edges the surface
    falls into patches; one that hung on a larger patch by torn edges alone is a stray. Two limbs that really grew
    together stay one patch through the body, so they are only counted (`torn_edges`): that needs a cut, not weights.
    A single claw tip on the hand with a third of the thigh's bone tears no edge and still drags a line to the thigh:
    shares of a bone beyond `FAR_HOPS` go too, unless they run on to a torn edge (a cape from the shoulder to the leg)."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve

    count = len(weights)
    edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]

    def patches(pairs):
        return sp.csgraph.connected_components(
            sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(count, count)), directed=False)[1]

    def torn_by(bone):
        return apart[bone[edges[:, 0]], bone[edges[:, 1]]] >= FAR_HOPS

    main = weights.argmax(1)
    torn = torn_by(main)
    patch = patches(edges[~torn])
    size = np.bincount(patch, minlength=1)
    rim = patch[edges[torn]]
    rim = rim[rim[:, 0] != rim[:, 1]]
    larger = np.zeros(len(size), int)
    for a, b in np.concatenate([rim, rim[:, ::-1]]):
        larger[a] = max(larger[a], size[b])
    stray = (larger > size)[patch]
    out = weights.copy()
    # shares of a bone far beyond the point's own, where no torn edge between two home patches explains them
    far = np.where(apart[main] > FAR_HOPS, weights, 0.0)
    tainted = ~stray & (far.sum(1) > STRAY_SHARE)
    group = patches(edges[tainted[edges].all(1)])
    joined = np.unique(group[edges[torn & ~stray[edges].any(1)].ravel()])
    rinsed = tainted & ~np.isin(group, joined)
    out[rinsed] -= far[rinsed]
    out[rinsed] /= np.maximum(out[rinsed].sum(1, keepdims=True), 1e-12)
    if stray.any():
        # each stray point becomes the mean of its neighbours, with the rim held: the weights run through evenly
        links = sp.coo_matrix((np.ones(2 * len(edges)), (edges.T.ravel(), edges[:, ::-1].T.ravel())),
                              shape=(count, count)).tocsr()
        inside = np.flatnonzero(stray)
        near = links[inside]
        system = sp.diags(np.asarray(near.sum(1)).ravel() + 1e-9) - near[:, inside]
        held = near[:, np.flatnonzero(~stray)] @ out[~stray]
        out[inside] = np.clip(np.column_stack([spsolve(system.tocsc(), column) for column in held.T]), 0.0, None)
        out[inside] /= np.maximum(out[inside].sum(1, keepdims=True), 1e-12)
    return out, {"torn_edges_before": int(torn.sum()), "patches": int((larger > size).sum()),
                 "points": int(stray.sum()), "rinsed": int(rinsed.sum()), "torn_edges": int(torn_by(out.argmax(1)).sum())}


def bring_strays_home(glb: bytes) -> tuple[bytes, dict]:
    """GLB with every patch and every single point of skin an auto-rig gave to a far bone back on the bones round it."""
    doc, binary = parse_glb(glb)
    if not doc.get("skins"):
        return glb, {"changed": 0, "torn_edges": 0, "why": "no skeleton"}
    names, _ = joint_places(doc, binary)
    apart = _hops(_joint_parents(doc, names), names)
    data, changed, numbers = bytearray(binary), 0, []
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            if "JOINTS_0" not in attrs or "indices" not in prim or "JOINTS_1" in attrs:
                continue
            points = read_accessor(doc, binary, attrs["POSITION"]).astype(np.float64)
            faces = read_accessor(doc, binary, prim["indices"]).reshape(-1, 3).astype(np.int64)
            joints = read_accessor(doc, binary, attrs["JOINTS_0"]).astype(np.int64)
            raw = read_accessor(doc, binary, attrs["WEIGHTS_0"])
            full = 1.0 if raw.dtype.kind == "f" else float(np.iinfo(raw.dtype).max)
            group, first = _weld(points, 1e-5)
            dense = _dense(joints[first], raw[first] / full, len(names))
            new, found = home_weights(group[faces], dense, apart)
            numbers.append(found)
            rows = (np.abs(new - dense) > 1e-6).any(1)[group]
            if not rows.any():
                continue
            order, top = _top_four(new, full)
            joints[rows], raw[rows] = order[group[rows]], top[group[rows]].astype(raw.dtype)
            write_accessor(doc, data, attrs["JOINTS_0"], joints)
            write_accessor(doc, data, attrs["WEIGHTS_0"], raw)
            changed += found["points"] + found["rinsed"]
    left = sum(n["torn_edges"] for n in numbers)
    if not changed:
        return glb, {"changed": 0, "torn_edges": left, "why": "no patch hangs on a far bone", "parts": numbers}
    return build_glb(doc, bytes(data)), {"changed": changed, "torn_edges": left, "parts": numbers}


def _dense(joints: np.ndarray, weights: np.ndarray, count: int) -> np.ndarray:
    """(V, COUNT) weights from the four (joint, weight) pairs of each point, each row summing to 1."""
    dense = np.zeros((len(joints), count))
    for k in range(4):
        np.add.at(dense, (np.arange(len(joints)), joints[:, k]), weights[:, k])
    return dense / np.maximum(dense.sum(1, keepdims=True), 1e-12)


def _top_four(dense: np.ndarray, full: float) -> tuple[np.ndarray, np.ndarray]:
    """(joints, weights) of each row's four heaviest, in the accessor's own range (FULL is its 1)."""
    order = np.argsort(-dense, axis=1, kind="stable")[:, :4]
    top = np.take_along_axis(dense, order, axis=1)
    top /= np.maximum(top.sum(1, keepdims=True), 1e-12)
    if full > 1:
        top = np.rint(top * full)
        top[:, 0] += full - top.sum(1)
    return np.where(top > 0, order, 0), top


# --- between the legs ----------------------------------------------------------------------------------------------

def _ramp(x, zero: float, full: float):
    return np.clip((np.asarray(x, float) - zero) / (full - zero), 0.0, 1.0)


def _weld(points: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """(one index per point, the first point of each group): points at one place are one."""
    _, first, group = np.unique(np.round(points / tol).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    return group.ravel(), first


def _blocked(start: np.ndarray, end: np.ndarray, corners: np.ndarray, near: float = 1e-3) -> np.ndarray:
    """Per pair: whether the line from START to END meets one of the triangles CORNERS (T, 3, 3) before its end."""
    out = np.zeros(len(start), bool)
    a, e1, e2 = corners[:, 0], corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    for i, (s, d) in enumerate(zip(start, end - start)):
        h = np.cross(d, e2)
        det = (e1 * h).sum(1)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        t0 = s - a
        u = (t0 * h).sum(1) * inv
        q = np.cross(t0, e1)
        v = (q @ d) * inv
        t = (e2 * q).sum(1) * inv
        out[i] = bool((ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6) & (t < 1 - near)).any())
    return out


def leg_frame(names: list[str], places: np.ndarray) -> dict | None:
    """The hips' own measure: the middle of the hip joints, the way to the left one, half their distance, both leg
    bones; None for a skeleton without hips and two legs. Y is up."""
    if not {HIPS, *LEGS, *KNEES} <= set(names):
        return None
    left, right = (places[names.index(b)] for b in LEGS)
    side = left - right
    side[1] = 0.0
    half = float(np.linalg.norm(side)) / 2
    if half <= 1e-6:
        return None
    side /= 2 * half
    up = np.array([0.0, 1.0, 0.0])
    return {"middle": (left + right) / 2, "side": side, "up": up, "ahead": np.cross(side, up), "half": half,
            "legs": [(left, places[names.index(KNEES[0])]), (right, places[names.index(KNEES[1])])]}


def between_legs(points: np.ndarray, normals: np.ndarray, faces: np.ndarray, frame: dict) -> np.ndarray:
    """Per point 0..1: how much it belongs to the legs' own surface between the hip joints.

    A point counts when a leg bone (or the middle of the hips) sees it with nothing in between and from inside: a coat
    round the legs lies behind the leg's own surface, and its inner face looks at the bone."""
    half = frame["half"]
    at = (points - frame["middle"]) / half
    x, y, z = (at @ frame[k] for k in ("side", "up", "ahead"))
    region = (_ramp(np.abs(x), *SIDE) * _ramp(y, *BELOW) * _ramp(y, *ABOVE) * _ramp(z, *BEHIND) * _ramp(z, *AHEAD))
    asked = np.flatnonzero(region > 0)
    if not len(asked):
        return region
    corners = points[faces]
    middle = corners.mean(1) - frame["middle"]
    corners = corners[np.linalg.norm(middle, axis=1) < 4 * half]          # nothing farther lies between bone and leg
    own = np.zeros(len(asked), bool)
    p, n = points[asked], normals[asked]
    for a, b in [*frame["legs"], (frame["middle"], frame["middle"])]:
        axis = b - a
        t = np.clip(((p - a) @ axis) / max(float(axis @ axis), 1e-12), 0, 1) if axis.any() else np.zeros(len(p))
        seat = a + t[:, None] * axis
        facing = ((p - seat) * n).sum(1) > 0
        open_ = np.zeros(len(p), bool)
        open_[facing] = ~_blocked(seat[facing], p[facing], corners)
        own |= open_
    region[asked[~own]] = 0.0
    return region


def blend_legs(points: np.ndarray, faces: np.ndarray, weights: np.ndarray, names: list[str], frame: dict,
               share: np.ndarray) -> np.ndarray:
    """(V, J) weights with the legs' inner surface (SHARE, `between_legs`) going over into the hips. POINTS are welded
    (one index per place)."""
    at = (points - frame["middle"]) / frame["half"]
    x, y = at @ frame["side"], at @ frame["up"]
    hips, left, right = (names.index(b) for b in (HIPS, *LEGS))
    # the hips' share grows upward and toward the middle, the legs share the rest from side to side
    rise = _ramp(y, -1.28, 0.26) * (1 - 0.55 * _ramp(np.abs(x), 0.0, SIDE[0]))
    middle = 1 - _ramp(np.abs(x), 0.0, 0.51)
    to_hips = np.clip(0.35 * middle + 0.75 * rise, 0, 0.95)
    to_left = np.clip(0.5 + x / 1.43, 0, 1)
    target = np.zeros_like(weights)
    target[:, hips] = to_hips
    target[:, left] = (1 - to_hips) * to_left
    target[:, right] = (1 - to_hips) * (1 - to_left)
    out = weights * (1 - share[:, None]) + target * share[:, None]
    links, linked = _neighbours(points, faces, frame, share)
    pull = 0.5 * share[:, None] * linked[:, None]
    for _ in range(SMOOTH_PASSES):
        out = out * (1 - pull) + pull * (links @ out)
    return out / np.maximum(out.sum(1, keepdims=True), 1e-12)


def _neighbours(points: np.ndarray, faces: np.ndarray, frame: dict, share: np.ndarray):
    """(a matrix that gives each point the mean of its neighbours, which points have any): a coat's inside next to the
    legs' own surface is nobody's neighbour, so it neither moves nor pulls."""
    import scipy.sparse as sp

    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.concatenate([edges, edges[:, ::-1]])
    foreign = _in_region(points, frame) & (share <= 0)
    edges = edges[~foreign[edges].any(1)]
    count = len(points)
    links = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(count, count)).tocsr()
    links.data[:] = 1
    degree = np.asarray(links.sum(1)).ravel()
    return sp.diags(1 / np.maximum(1, degree)) @ links, degree > 0


def calm_legs(points: np.ndarray, faces: np.ndarray, frame: dict, share: np.ndarray) -> np.ndarray:
    """POINTS with the legs' inner surface smoothed a little: the few crumpled triangles of a generator's crotch are
    what a pose folds into a lump. No point moves farther than `CALM_REACH` of the half hip distance."""
    links, linked = _neighbours(points, faces, frame, share)
    side = np.abs((points - frame["middle"]) @ frame["side"]) / frame["half"]
    pull = (CALM * share * _ramp(side, 0.77, 0.46) * linked)[:, None]
    out = points.astype(float)
    for _ in range(CALM_PASSES):
        out = out + pull * (links @ out - out)
    way = out - points
    length = np.linalg.norm(way, axis=1, keepdims=True)
    return points + way * np.minimum(1, CALM_REACH * frame["half"] / np.maximum(length, 1e-12))


def _in_region(points: np.ndarray, frame: dict) -> np.ndarray:
    at = (points - frame["middle"]) / frame["half"]
    x, y, z = (at @ frame[k] for k in ("side", "up", "ahead"))
    return (np.abs(x) < SIDE[0]) & (y > BELOW[0]) & (y < ABOVE[0]) & (z > BEHIND[0]) & (z < AHEAD[0])


def posed(points: np.ndarray, weights: np.ndarray, names: list[str], places: np.ndarray, parents: dict,
          turns: dict) -> np.ndarray:
    """POINTS with the joints in TURNS ({joint: 3x3 rotation about that joint}) turned, the joints below following."""
    matrices: dict[str, np.ndarray] = {}

    def of(name: str) -> np.ndarray:
        if name not in matrices:
            own = np.eye(4)
            if name in turns:
                at = places[names.index(name)]
                own[:3, :3] = turns[name]
                own[:3, 3] = at - turns[name] @ at
            up = parents.get(name)
            matrices[name] = (of(up) if up in names else np.eye(4)) @ own
        return matrices[name]

    out = np.zeros_like(points, float)
    for j, name in enumerate(names):
        m = of(name)
        out += weights[:, [j]] * (points @ m[:3, :3].T + m[:3, 3])
    return out


def leg_poses(frame: dict) -> dict:
    """The poses a hard-weighted crotch folds in: legs apart, a stride, and a stance (one leg forward and out)."""
    from scipy.spatial.transform import Rotation

    def turn(out: float, forward: float) -> np.ndarray:
        return (Rotation.from_rotvec(frame["ahead"] * np.radians(out))
                * Rotation.from_rotvec(-frame["side"] * np.radians(forward))).as_matrix()

    return {"apart": {LEGS[0]: turn(25, 0), LEGS[1]: turn(-25, 0)},
            "stride": {LEGS[0]: turn(0, 35), LEGS[1]: turn(0, -35)},
            "stance": {LEGS[0]: turn(12, 20), LEGS[1]: turn(-12, -12)}}


def folds(points: np.ndarray, faces: np.ndarray, where: np.ndarray) -> float:
    """How hard the surface touching WHERE is folded: the degrees past `FOLD` at every edge there, summed."""
    near = np.flatnonzero(where[faces].any(1))
    tri = points[faces[near]]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    edges = np.sort(np.concatenate([faces[near][:, [0, 1]], faces[near][:, [1, 2]], faces[near][:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(len(near)), 3)
    order = np.lexsort(edges.T)
    edges, owner = edges[order], owner[order]
    same = (edges[1:] == edges[:-1]).all(1)
    angle = np.degrees(np.arccos(np.clip((normal[owner[:-1][same]] * normal[owner[1:][same]]).sum(1), -1, 1)))
    return float(np.maximum(angle - FOLD, 0).sum())


def _joint_parents(doc: dict, names: list[str]) -> dict:
    nodes = doc["nodes"]
    above = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    joints = doc["skins"][0]["joints"]
    return {name: (nodes[above[j]].get("name") if j in above else None) for name, j in zip(names, joints)}


def soften_between_legs(glb: bytes) -> tuple[bytes, dict]:
    """GLB with the skin weights between the legs blended with the hips and the few triangles there smoothed, as far
    as that folds them less: the blend is tried whole, by half and not at all, each on the legs apart, in a stride and
    in a stance, and the one that folds least stays. A figure no try makes better comes back as it was."""
    doc, binary = parse_glb(glb)
    if not doc.get("skins"):
        return glb, {"changed": 0, "why": "no skeleton"}
    names, places = joint_places(doc, binary)
    frame = leg_frame(names, places)
    if frame is None:
        return glb, {"changed": 0, "why": "no hips with two legs named in the skeleton"}
    data = bytearray(binary)
    parents, poses = _joint_parents(doc, names), leg_poses(frame)
    changed, numbers = 0, []
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            if "JOINTS_0" not in attrs or "indices" not in prim or "JOINTS_1" in attrs or "NORMAL" not in attrs:
                continue
            points = read_accessor(doc, binary, attrs["POSITION"]).astype(np.float64)
            normals = read_accessor(doc, binary, attrs["NORMAL"]).astype(np.float64)
            faces = read_accessor(doc, binary, prim["indices"]).reshape(-1, 3).astype(np.int64)
            joints = read_accessor(doc, binary, attrs["JOINTS_0"]).astype(np.int64)
            raw = read_accessor(doc, binary, attrs["WEIGHTS_0"])
            full = 1.0 if raw.dtype.kind == "f" else float(np.iinfo(raw.dtype).max)
            group, first = _weld(points, 1e-5)
            count = len(first)
            dense = _dense(joints[first], raw[first] / full, len(names))
            mean = np.zeros((count, 3))
            np.add.at(mean, group, normals)
            mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-12)
            welded, joined = points[first], group[faces]
            share = between_legs(welded, mean, joined, frame)
            touched = share > 0.02
            if not touched.any():
                continue

            def score(p, w, joined=joined, touched=touched):
                return folds(p, joined, touched) + sum(
                    folds(posed(p, w, names, places, parents, turns), joined, touched) for turns in poses.values())

            before = score(welded, dense)
            blended, calm = blend_legs(welded, joined, dense, names, frame, share), calm_legs(welded, joined, frame, share)
            tries = [(strength, score(calm, dense * (1 - strength) + blended * strength)) for strength in (1.0, 0.5, 0.0)]
            strength, after = min(tries, key=lambda t: t[1])
            hips = touched & (np.abs((welded - frame["middle"]) @ frame["side"]) < 0.3 * frame["half"])
            row = {"points": int(touched.sum()), "folds_before": round(before), "folds_tried": {
                f"{s:g}": round(v) for s, v in tries}}
            numbers.append(row)
            if after >= before:
                row["kept"] = "as it was: no try folds less"
                continue
            new = dense * (1 - strength) + blended * strength
            row |= {"kept": f"blend {strength:g}", "folds_after": round(after), "hips_share_in_the_middle": [
                round(float(np.median(w[hips, names.index(HIPS)])), 2) if hips.any() else None for w in (dense, new)]}
            rows = touched[group]
            if strength > 0:
                order, top = _top_four(new, full)
                joints[rows], raw[rows] = order[group[rows]], top[group[rows]].astype(raw.dtype)
                write_accessor(doc, data, attrs["JOINTS_0"], joints)
                write_accessor(doc, data, attrs["WEIGHTS_0"], raw)
            # the normals turn with the surface and keep what else they carried: the normal map was baked on them
            turned = normals + (_point_normals(calm, joined) - _point_normals(welded, joined))[group]
            turned /= np.maximum(np.linalg.norm(turned, axis=1, keepdims=True), 1e-12)
            points = np.where(rows[:, None], calm[group], points)
            write_accessor(doc, data, attrs["POSITION"], points)
            write_accessor(doc, data, attrs["NORMAL"], np.where(rows[:, None], turned, normals))
            entry = doc["accessors"][attrs["POSITION"]]
            stored = points.astype(np.float32)
            entry["min"], entry["max"] = stored.min(0).tolist(), stored.max(0).tolist()
            changed += int(touched.sum())
    if not changed:
        why = "no try folds less" if numbers else "nothing of the legs' own surface lies between the hip joints"
        return glb, {"changed": 0, "why": why, "parts": numbers}
    return build_glb(doc, bytes(data)), {"changed": changed, "parts": numbers}


def _point_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tri = points[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    out = np.zeros_like(points, float)
    for k in range(3):
        np.add.at(out, faces[:, k], normal)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


# --- the glow map --------------------------------------------------------------------------------------------------

def uv_islands(uv: np.ndarray, faces: np.ndarray, size: int) -> np.ndarray:
    """(SIZE, SIZE) ints: which UV island covers each texel, 0 between them."""
    import scipy.sparse as sp
    from PIL import Image, ImageDraw

    group, first = _weld(uv, 1e-6)
    joined = group[faces]
    edges = np.concatenate([joined[:, [0, 1]], joined[:, [1, 2]]])
    _, label = sp.csgraph.connected_components(
        sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(first),) * 2), directed=False)
    picture = Image.new("I", (size, size), 0)
    draw = ImageDraw.Draw(picture)
    for corners, island in zip(uv[faces] * size - 0.5, label[joined[:, 0]]):
        draw.polygon([tuple(c) for c in corners], fill=int(island) + 1)
    return np.asarray(picture).astype(np.int64)


def _reach(rows, cols, islands: np.ndarray, dark: np.ndarray, far: int) -> np.ndarray:
    """Per texel (ROWS, COLS): how far the next dark texel of another island is, FAR + 1 when none is within FAR."""
    size_y, size_x = islands.shape
    own = islands[rows, cols]
    best = np.full(len(rows), float(far + 1))
    for dy in range(-far, far + 1):
        for dx in range(-far, far + 1):
            distance = float(np.hypot(dy, dx))
            if not 0 < distance <= far:
                continue
            y, x = rows + dy, cols + dx
            ok = (y >= 0) & (y < size_y) & (x >= 0) & (x < size_x)
            other = np.zeros(len(rows), bool)
            other[ok] = (islands[y[ok], x[ok]] > 0) & (islands[y[ok], x[ok]] != own[ok]) & dark[y[ok], x[ok]]
            best[other] = np.minimum(best[other], distance)
    return best


def faded_glow(glow: np.ndarray, islands: np.ndarray, gap: float) -> tuple[np.ndarray, dict]:
    """GLOW (H, W, 3, 0..1) with every glowing texel nearer than GAP texels to another, dark island faded out and the
    space between the islands dark, but for the one texel round a glowing edge a game's filtering reads."""
    bright = glow.max(-1)
    inside = islands > 0
    lit = inside & (bright > GLOW_ON)
    out = np.where(inside[..., None], glow, 0.0)
    rows, cols = np.nonzero(inside & (bright > 0.01))
    far = int(np.ceil(gap)) + 1
    distance = _reach(rows, cols, islands, inside & (bright <= GLOW_ON), far)
    keep = np.clip(distance - gap, 0.0, 1.0)
    out[rows, cols] *= keep[:, None]
    ring = np.zeros_like(out)                                        # one texel beyond the edge: bilinear reads it
    total = np.zeros(inside.shape)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                moved = np.roll(out, (dy, dx), (0, 1))
                hit = np.roll(inside, (dy, dx), (0, 1)) & ~inside
                ring += moved * hit[..., None]
                total += hit
    edge = ~inside & (total > 0)
    out[edge] = ring[edge] / total[edge][:, None]
    before = float(glow[inside].sum())
    return out, {"glowing_texels": int(lit.sum()), "faded_texels": int((keep[lit[rows, cols]] < 1).sum()),
                 "light_kept": round(float(out[inside].sum()) / before, 3) if before > 0 else 1.0}


def halo_spill(glow: np.ndarray, islands: np.ndarray, radius: int) -> float:
    """The share of a halo's light (the glow blurred over RADIUS texels) that falls on islands it does not come from,
    where those do not glow themselves."""
    bright = glow.max(-1)
    rows, cols = np.nonzero(bright > 0.01)
    if not len(rows):
        return 0.0
    import scipy.ndimage as nd

    owner = islands[rows, cols]
    near = islands == 0                                              # a gutter texel's light belongs to the next island
    if (owner == 0).any():
        index = nd.distance_transform_edt(near, return_distances=False, return_indices=True)
        owner = np.where(owner == 0, islands[index[0][rows, cols], index[1][rows, cols]], owner)
    spilled = total = 0.0
    dark = (islands > 0) & (bright <= GLOW_ON)
    height, width = islands.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            distance = np.hypot(dy, dx)
            if distance > radius:
                continue
            y, x = np.clip(rows + dy, 0, height - 1), np.clip(cols + dx, 0, width - 1)
            light = bright[rows, cols] * (1 - distance / (radius + 1))
            on = islands[y, x] > 0
            total += float(light[on].sum())
            spilled += float(light[on & (islands[y, x] != owner) & dark[y, x]].sum())
    return spilled / total if total else 0.0


def glow_gap(glb: bytes, gap: float = GLOW_GAP) -> tuple[bytes, dict]:
    """GLB whose glow map keeps GAP texels (at 1024) to every other UV island, and how far a halo of that width
    spilled onto other parts before and after."""
    from PIL import Image

    doc, binary = parse_glb(glb)
    found: dict[int, list] = {}
    for mesh in doc.get("meshes", []):
        for prim in mesh["primitives"]:
            material = (doc.get("materials") or [{}])[prim.get("material", 0)]
            if "emissiveTexture" in material and "indices" in prim and "TEXCOORD_0" in prim["attributes"]:
                texture = doc["textures"][material["emissiveTexture"]["index"]]
                if "source" in texture:
                    found.setdefault(texture["source"], []).append(prim)
    pictures, numbers = {}, {}
    for image, prims in found.items():
        view = doc["bufferViews"][doc["images"][image]["bufferView"]]
        start = view.get("byteOffset", 0)
        picture = Image.open(io.BytesIO(binary[start:start + view["byteLength"]])).convert("RGB")
        if picture.width != picture.height:
            continue
        glow = np.asarray(picture, float) / 255
        islands = np.zeros(glow.shape[:2], np.int64)
        for prim in prims:
            uv = read_accessor(doc, binary, prim["attributes"]["TEXCOORD_0"]).astype(np.float64)
            faces = read_accessor(doc, binary, prim["indices"]).reshape(-1, 3).astype(np.int64)
            own = uv_islands(uv, faces, picture.width)
            islands = np.where(own > 0, own + islands.max(), islands)
        scale = picture.width / 1024
        out, numbers = faded_glow(glow, islands, gap * scale)
        reach = max(1, round(gap * scale))
        numbers |= {"gap_texels": reach, "map": picture.width,
                    "spill_before": round(halo_spill(glow, islands, reach), 4),
                    "spill_after": round(halo_spill(out, islands, reach), 4)}
        buffer = io.BytesIO()
        Image.fromarray(np.clip(np.round(out * 255), 0, 255).astype(np.uint8)).save(buffer, "PNG", optimize=True)
        pictures[doc["images"][image]["bufferView"]] = buffer.getvalue()
        doc["images"][image]["mimeType"] = "image/png"
    if not pictures:
        return glb, {"why": "no glow map"}
    return build_glb(*_rebuilt(doc, binary, pictures)), numbers


# --- the file itself -----------------------------------------------------------------------------------------------

def _rebuilt(doc: dict, binary: bytes, replaced: dict[int, bytes], keep: list[int] | None = None) -> tuple[dict, bytes]:
    """The document and its binary chunk packed anew: the buffer views KEEP (all without), REPLACED ones with new
    content."""
    out, views = bytearray(), []
    for index in (range(len(doc["bufferViews"])) if keep is None else keep):
        view = doc["bufferViews"][index]
        start = view.get("byteOffset", 0)
        data = replaced.get(index, binary[start:start + view["byteLength"]])
        out += b"\0" * (-len(out) % 4)
        views.append({**view, "buffer": 0, "byteOffset": len(out), "byteLength": len(data)})
        out += data
    return {**doc, "bufferViews": views, "buffers": [{"byteLength": len(out)}]}, bytes(out)


# Extensions whose references are followed below, or that hold none to nodes, accessors or buffer views.
KNOWN = {"KHR_materials_emissive_strength", "KHR_materials_specular", "KHR_materials_ior", "KHR_materials_unlit",
         "KHR_materials_clearcoat", "KHR_materials_sheen", "KHR_materials_transmission", "KHR_texture_transform",
         "KHR_mesh_quantization", "EXT_texture_webp"}


def _textures_in(node, found: list) -> None:
    """Every {"index": n} a material refers to a texture with (any key ending in "Texture"), as the dicts themselves."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key.endswith("Texture") and isinstance(value, dict) and "index" in value:
                found.append(value)
            _textures_in(value, found)
    elif isinstance(node, list):
        for value in node:
            _textures_in(value, found)


def drop_unused(glb: bytes) -> tuple[bytes, dict]:
    """GLB without what nothing refers to: nodes outside the scenes (a merged bone), their meshes and skins, and the
    materials, pictures, accessors and buffer views only those used. A file with an extension this does not know, or
    without a scene, comes back as it was."""
    import copy

    doc, binary = parse_glb(glb)
    strange = sorted(set(doc.get("extensionsUsed", [])) - KNOWN)
    if strange or not doc.get("scenes") or len(doc.get("buffers", [])) != 1:
        return glb, {"why": f"left alone: {', '.join(strange) or 'no scene or more than one buffer'}"}
    doc = copy.deepcopy(doc)
    kinds = ("nodes", "meshes", "skins", "cameras", "materials", "textures", "samplers", "images", "accessors",
             "bufferViews")
    was = {k: len(doc.get(k, [])) for k in kinds}
    nodes = doc.get("nodes", [])
    used: set[int] = set()
    stack = [n for scene in doc["scenes"] for n in scene.get("nodes", [])]
    while stack:
        n = stack.pop()
        if n not in used:
            used.add(n)
            stack += nodes[n].get("children", [])
            if "skin" in nodes[n]:                      # a joint outside the scene is still the skin's
                skin = doc["skins"][nodes[n]["skin"]]
                stack += skin["joints"] + ([skin["skeleton"]] if "skeleton" in skin else [])

    def kept(kind: str, wanted) -> dict[int, int]:
        order = sorted(set(wanted))
        if kind in doc:
            doc[kind] = [doc[kind][i] for i in order]
            if not doc[kind]:
                del doc[kind]
        return {old: new for new, old in enumerate(order)}

    def moved(item: dict, key: str, mapping: dict[int, int]) -> None:
        if key in item:
            item[key] = mapping[item[key]]

    to = kept("nodes", used)
    nodes = doc.get("nodes", [])
    for scene in doc["scenes"]:
        scene["nodes"] = [to[n] for n in scene.get("nodes", [])]
    for node in nodes:
        if "children" in node:
            node["children"] = [to[c] for c in node["children"]]
    clips = []
    for clip in doc.get("animations", []):
        clip["channels"] = [c for c in clip["channels"] if c["target"].get("node") is None or c["target"]["node"] in to]
        samplers = sorted({c["sampler"] for c in clip["channels"]})
        for channel in clip["channels"]:
            channel["sampler"] = samplers.index(channel["sampler"])
            moved(channel["target"], "node", to)
        clip["samplers"] = [clip["samplers"][i] for i in samplers]
        if clip["channels"]:
            clips.append(clip)
    if "animations" in doc:
        doc["animations"] = clips
        if not clips:
            del doc["animations"]
    for kind, key in (("meshes", "mesh"), ("skins", "skin"), ("cameras", "camera")):
        mapping = kept(kind, [n[key] for n in nodes if key in n])
        for node in nodes:
            moved(node, key, mapping)
    for skin in doc.get("skins", []):
        skin["joints"] = [to[j] for j in skin["joints"]]
        moved(skin, "skeleton", to)
    prims = [p for mesh in doc.get("meshes", []) for p in mesh["primitives"]]
    mapping = kept("materials", [p["material"] for p in prims if "material" in p])
    for prim in prims:
        moved(prim, "material", mapping)
    refs: list[dict] = []
    _textures_in(doc.get("materials", []), refs)
    mapping = kept("textures", [r["index"] for r in refs])
    for ref in refs:
        moved(ref, "index", mapping)
    textures = doc.get("textures", [])
    mapping = kept("samplers", [t["sampler"] for t in textures if "sampler" in t])
    for texture in textures:
        moved(texture, "sampler", mapping)
    sources = [s for t in textures for s in (t, t.get("extensions", {}).get("EXT_texture_webp", {})) if "source" in s]
    mapping = kept("images", [s["source"] for s in sources])
    for source in sources:
        moved(source, "source", mapping)
    holders = [(item, key) for p in prims for item in (p["attributes"], *p.get("targets", [])) for key in item]
    holders += [(p, "indices") for p in prims if "indices" in p]
    holders += [(s, "inverseBindMatrices") for s in doc.get("skins", []) if "inverseBindMatrices" in s]
    holders += [(s, key) for clip in doc.get("animations", []) for s in clip["samplers"] for key in ("input", "output")]
    mapping = kept("accessors", [item[key] for item, key in holders])
    for item, key in holders:
        moved(item, key, mapping)
    viewers = [i for i in doc.get("images", []) if "bufferView" in i]
    for accessor in doc.get("accessors", []):
        sparse = accessor.get("sparse", {})
        viewers += [v for v in (accessor, sparse.get("indices"), sparse.get("values")) if v and "bufferView" in v]
    keep = sorted({v["bufferView"] for v in viewers})
    for viewer in viewers:
        viewer["bufferView"] = keep.index(viewer["bufferView"])
    out = build_glb(*_rebuilt(doc, binary, {}, keep))
    doc = parse_glb(out)[0]
    dropped = {k: was[k] - len(doc.get(k, [])) for k in kinds if was[k] != len(doc.get(k, []))}
    if not dropped and len(out) >= len(glb):
        return glb, {"dropped": {}, "bytes_before": len(glb), "bytes_after": len(glb)}
    return out, {"dropped": dropped, "bytes_before": len(glb), "bytes_after": len(out)}


def tidy(glb: bytes, gap: float = GLOW_GAP) -> tuple[bytes, dict]:
    """All four repairs, in order: patches on a far bone, the legs' weights, the glow map, the unused data."""
    report = {}
    for name, step in (("strays", bring_strays_home), ("between_legs", soften_between_legs), ("glow_gap", lambda g: glow_gap(g, gap)),
                       ("unused", drop_unused)):
        glb, report[name] = step(glb)
    return glb, report
