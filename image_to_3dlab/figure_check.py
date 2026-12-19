"""A finished game figure checked the way a second reviewer looks at it, by numbers.

A figure can pass every step of the pipeline and still show a fault a person sees at once up
close: a hand with six fingers, a second eye painted on a temple, a dark stroke along the jaw,
a neck that reads as a pale ring, hair at the nape cut into saw teeth, a stray bright flake.
This draws the figure from fixed views around its head, neck and hands (found from its
skeleton), in its own base colour, and measures each of those faults:

* fingers: cross-sections across each hand, from the wrist to the tips, counted in pieces; a hand that shows too few
  is cut again at every slant (curled fingers lie on no one level), and a closed fist is named, not counted; with the
  raw model known, a finger too many says whether the raw model shows it too (then it is made anew);
* dark marks: thin dark lines or dots on skin that does not face the front (a jaw stroke from
  below, a lash line or eye on a temple), the face's own eyes, brows and mouth left out;
* neck ring: a hard, level colour step running around the neck's skin;
* jagged outline: small saw teeth along the head's outline seen from the sides and the back;
* flakes: tiny separate bits of the model, and small bright specks on the head;
* face seam: a face grafted on as a piece of its own (Hero face) with the figure's cut edge hanging
  over it, holes in it showing the head behind, or see-through beside it close up;
* light on the shape: what the head's skin shows lit from the camera (the figure's own normals) that
  its base colour does not, a crease or a darker or lighter patch; with a version before, a new one fails;
* skin in motion: the figure posed as a game moves it (`motion_check`), and the skin that is drawn into spikes because
  a patch of one limb hangs on another limb's bone; the worst pose is drawn with the spikes boxed;
* colour (with a version before): the patches that changed colour (`colour_compare`).

Some of these a number can judge (fingers, the neck ring, colour, holes and skin in motion); others it can
only point at, because a drawn neck line or spiky hair looks like a fault to a measure: those
come back as "look", with the spot circled. Given the version before, a "look" that got worse
than it was there is a failure. It only reports. `check()` returns one result per check, each
with its number, its limit and the views and boxes where it found something; `write_report()`
turns that into an HTML page with every view and the spots circled.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from . import colour_compare as cc
from .photo_paint import _accessor, _split_glb, rasterize

FRONT = np.array([0.0, 0.0, 1.0])            # glTF: the figure faces +Z, Y is up
UP = np.array([0.0, 1.0, 0.0])


# --- reading ---------------------------------------------------------------------------------

@dataclass
class Figure:
    """A game figure: its coloured triangles, its joints and each vertex's skin weights."""
    model: cc.Model
    joints: dict                             # Unity bone name -> (3,) bind-pose position
    names: list                              # the skin's joint names, in weight order
    weights: np.ndarray | None               # (V, J) dense skin weights, rows sum to 1
    glow: cc.Model | None = None             # the emissive colour, where the figure glows
    parents: dict | None = None              # joint name -> its parent joint's name (None at the root)
    normals: np.ndarray | None = None        # (V, 3) the normals a game shades it with (smooth ones where it has none)

    @property
    def height(self) -> float:
        return float(np.ptp(self.model.positions[:, 1]))

    def owned_by(self, *bones: str) -> np.ndarray:
        """Per vertex: the share of its weight on BONES (zeros without a skin)."""
        if self.weights is None:
            return np.zeros(len(self.model.positions))
        cols = [self.names.index(b) for b in bones if b in self.names]
        return self.weights[:, cols].sum(axis=1) if cols else np.zeros(len(self.model.positions))


def read_figure(path: Path) -> Figure:
    """A GLB's triangles (as `colour_compare.read_model`), its joints and its skin weights."""
    model = cc.read_model(path)
    doc, binary = _split_glb(Path(path).read_bytes())
    nodes = doc.get("nodes", [])
    roots = doc["scenes"][doc.get("scene", 0)]["nodes"] if doc.get("scenes") else range(len(nodes))
    world: dict[int, np.ndarray] = {}
    stack = [(n, np.eye(4)) for n in roots]
    while stack:
        n, parent = stack.pop()
        world[n] = parent @ cc._local(nodes[n])
        stack.extend((c, world[n]) for c in nodes[n].get("children", []))
    skins = doc.get("skins") or []
    names = [nodes[j].get("name", f"joint{j}") for j in skins[0]["joints"]] if skins else []
    joints = {nodes[j].get("name", f"joint{j}"): world.get(j, np.eye(4))[:3, 3].copy()
              for j in (skins[0]["joints"] if skins else [])}
    in_skin = set(skins[0]["joints"]) if skins else set()
    parent_of = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    parents = {}
    for j in in_skin:
        p = parent_of.get(j)
        while p is not None and p not in in_skin:      # the nearest joint above it (a scene node may sit between)
            p = parent_of.get(p)
        parents[nodes[j].get("name", f"joint{j}")] = None if p is None else nodes[p].get("name", f"joint{p}")
    weights, normals = [], []
    for n in world:
        node = nodes[n]
        if "mesh" not in node:
            continue
        turn = np.eye(3) if "skin" in node else world[n][:3, :3]
        for prim in doc["meshes"][node["mesh"]]["primitives"]:
            if prim.get("mode", 4) != 4:
                continue
            attrs = prim["attributes"]
            count = doc["accessors"][attrs["POSITION"]]["count"]
            normals.append(_accessor(doc, binary, attrs["NORMAL"]).astype(np.float64) @ turn.T if "NORMAL" in attrs
                           else np.full((count, 3), np.nan))
            if not names or "JOINTS_0" not in attrs or "WEIGHTS_0" not in attrs:
                weights.append(None if names else np.zeros((count, 0)))
                continue
            index = _accessor(doc, binary, attrs["JOINTS_0"]).astype(np.int64)
            w = _accessor(doc, binary, attrs["WEIGHTS_0"]).astype(np.float64)
            kind = doc["accessors"][attrs["WEIGHTS_0"]]["componentType"]
            if kind != 5126:
                w /= {5121: 255.0, 5123: 65535.0}[kind]
            dense = np.zeros((count, len(names)))
            np.add.at(dense, (np.repeat(np.arange(count), 4), index.reshape(-1)), w.reshape(-1))
            weights.append(dense)
    dense = None
    if names and weights and all(w is not None for w in weights):
        dense = np.concatenate(weights)
        dense /= np.maximum(dense.sum(axis=1, keepdims=True), 1e-9)
    shading = np.concatenate(normals) if normals else np.zeros((0, 3))
    if len(shading) != len(model.positions):
        shading = np.full((len(model.positions), 3), np.nan)
    missing = ~np.isfinite(shading).all(axis=1)
    if missing.any():                       # glTF without normals is shaded flat; drawn smooth, as a game imports it
        from image_to_3dlab.pixal3d_native import smooth_normals

        shading[missing] = smooth_normals(model.positions, model.faces)[missing]
    shading /= np.maximum(np.linalg.norm(shading, axis=1, keepdims=True), 1e-12)
    return Figure(model, joints, names, dense, cc.read_glow(path), parents or None, shading)


# --- drawing ---------------------------------------------------------------------------------

@dataclass
class View:
    """One orthographic picture of the figure: colour, light, and what each pixel shows."""
    name: str
    direction: np.ndarray                    # from the figure toward the camera
    rgb: np.ndarray                          # (S, S, 3) base colour 0..1
    covered: np.ndarray                      # (S, S) bool
    face: np.ndarray                         # (S, S) triangle index, -1 where none
    normal: np.ndarray                       # (S, S, 3) the triangle's outward normal
    point: np.ndarray                        # (S, S, 3) the surface point
    glow: np.ndarray                         # (S, S) bool: the figure glows there
    scale: float                             # model units per pixel

    @property
    def lit(self) -> np.ndarray:
        """The colour under a light at the camera, so the shape reads as well as the paint."""
        shade = 0.45 + 0.55 * np.clip(self.normal @ self.direction, 0, 1)
        picture = self.rgb * shade[..., None]
        picture[~self.covered] = (0.11, 0.11, 0.13)
        return picture


def _axes(direction):
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    up = UP if abs(d @ UP) < 0.95 else -FRONT
    right = np.cross(-d, up)
    right /= np.linalg.norm(right)
    return d, right, np.cross(right, -d)


def draw(figure: Figure, name: str, direction, centre, half: float, size: int = 320,
         only: np.ndarray | None = None, cull: bool = True, smooth: bool = False) -> View:
    """FIGURE seen from DIRECTION, the square of HALF model units around CENTRE filling SIZE pixels; with ONLY (a mask
    of its triangles) those alone, the rest of the figure left out.

    Back faces are culled and the nearest face wins, as a game draws it; with CULL false every face is drawn, so a
    pixel the culled view leaves empty but this one covers is one a game shows through. With SMOOTH the view's normals
    are the figure's own, mixed across each triangle as a game shades it (else each triangle's own)."""
    model = figure.model
    d, right, up = _axes(direction)
    p = model.positions - np.asarray(centre, float)
    x = (p @ right / (2 * half) + 0.5) * size
    y = (0.5 - p @ up / (2 * half)) * size
    depth = -(p @ d)
    tri = model.positions[model.faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    keep = np.flatnonzero(((normals @ d > 0) | (not cull)) & (True if only is None else np.asarray(only, bool)))
    face = np.full((size, size), -1, np.int64)
    rgb = np.zeros((size, size, 3))
    normal = np.zeros((size, size, 3))
    point = np.zeros((size, size, 3))
    glow = np.zeros((size, size), bool)
    if len(keep):
        f = model.faces[keep]
        face_of, bary = rasterize(np.stack([x, y], 1)[f], depth[f], (size, size))
        covered = face_of >= 0
        hit = keep[face_of[covered]]
        face[covered] = hit
        normal[covered] = normals[hit]
        if smooth and figure.normals is not None:
            mixed = (bary[covered][:, :, None] * figure.normals[model.faces[hit]]).sum(1)
            normal[covered] = mixed / np.maximum(np.linalg.norm(mixed, axis=1, keepdims=True), 1e-12)
        point[covered] = (bary[covered][:, :, None] * model.positions[model.faces[hit]]).sum(1)
        rgb[covered] = _sample(model, hit, bary[covered])
        if figure.glow is not None:
            g = _sample(figure.glow, hit, bary[covered])
            glow[covered] = g.max(axis=1) > 0.08
    return View(name, d, rgb, face >= 0, face, normal, point, glow, 2 * half / size)


def _sample(model: cc.Model, hit: np.ndarray, bary: np.ndarray) -> np.ndarray:
    uv = (bary[:, :, None] * model.uvs[model.faces[hit]]).sum(1)
    out = np.zeros((len(hit), 3))
    for k, picture in enumerate(model.textures):
        mine = model.part[hit] == k
        if not mine.any():
            continue
        h, w = picture.shape[:2]
        rows = np.minimum((np.mod(uv[mine, 1], 1.0) * h).astype(int), h - 1)
        cols = np.minimum((np.mod(uv[mine, 0], 1.0) * w).astype(int), w - 1)
        out[mine] = picture[rows, cols] / 255.0
    return out


# --- where the parts are ---------------------------------------------------------------------

@dataclass
class Head:
    """The head and neck found from the skeleton (or from the figure's top without one)."""
    centre: np.ndarray                       # where the close views look
    half: float                              # half the close views' width
    neck_low: float                          # the neck's lowest height (y)
    chin: float                              # the head joint's height: the neck's top
    top: float                               # the head's highest point (a hat's top)
    size: float                              # the head's own height without a hat, roughly
    low_joint: np.ndarray | None = None      # the rig's Head joint when it sits at the neck's foot, far under a face of
                                             # its own, and the frame was moved up onto that face (`_on_face`)


def find_head(figure: Figure) -> Head:
    """The head's frame, from the rig's Head joint; on a rig whose Head joint sits at the neck's foot, far under a face
    of its own (`face_piece`), from that face (`_on_face`)."""
    head = _joint_head(figure)
    if "Head" not in figure.joints:
        return head
    face = face_piece(figure, head)
    return head if face is None else _on_face(figure, head, face)


def _joint_head(figure: Figure) -> Head:
    p = figure.model.positions
    top_all = float(p[:, 1].max())
    j = figure.joints
    if "Head" in j:
        head = j["Head"]
        neck = j.get("Neck", head - np.array([0.0, 0.04 * figure.height, 0.0]))
        owned = figure.owned_by("Head") > 0.5
        mine = p[owned] if owned.sum() > 50 else p[p[:, 1] > head[1]]
        top = float(mine[:, 1].max())
        # a bare head is about 2.2 neck lengths tall; a hat makes `top` higher, so take the smaller
        neck_len = max(float(head[1] - neck[1]), 0.02 * figure.height)
        size = min(top - float(head[1]), 2.6 * neck_len, 0.16 * figure.height)
        return _framed(np.asarray(head, float), float(neck[1]), float(head[1]), top, size)
    size = 0.12 * figure.height
    mid = p[p[:, 1] > top_all - 2 * size].mean(axis=0)
    return _framed(np.array([mid[0], top_all - size, mid[2]]), top_all - 1.4 * size, top_all - size, top_all, size)


FACE_LOW = 0.25            # a face of its own whose chin lies this share of the head's size or more above the Head
                           # joint: the joint sits at the neck's foot (base_runeblade 0.66, base_summoner 0.41, round 34);
                           # where the joint frames the head it lies under or in the face (darkmage_e 0.14, swordsinger_c
                           # and base_guardian's chain figure under 0)


def _on_face(figure: Figure, head: Head, face: np.ndarray) -> Head:
    """HEAD moved up onto FACE when the face's chin lies FACE_LOW of the head's size or more above the Head joint: the
    neck runs from the joint (its foot) to the face's chin, and the head's size is the face's height (at least the
    joint's estimate, at most what reaches to the head's top): base_summoner's size from its neck, 11 cm, against
    its face's 21 cm. Else HEAD as it is."""
    own = figure.model.positions[np.unique(figure.model.faces[face])]
    chin = float(own[:, 1].min())
    if chin - head.chin < FACE_LOW * head.size:
        return head
    joint = np.asarray(figure.joints["Head"], float)
    size = min(head.top - chin, max(head.size, float(np.ptp(own[:, 1]))), 0.16 * figure.height)
    moved = _framed(joint, head.chin, chin, head.top, size)
    moved.low_joint = joint
    return moved


def heads(figure: Figure, before: Figure) -> tuple:
    """The head frames of FIGURE and the version BEFORE it. On the same rig (the same Head joint), when one of them
    sits on a face far above a low head joint and the other has no such face, both take that frame: the in-game
    base_runeblade has no grafted face to find it by, and "worse than the version before" must compare the same
    place."""
    head, was = find_head(figure), find_head(before)
    mine, theirs = getattr(head, "low_joint", None), getattr(was, "low_joint", None)
    if (mine is None) == (theirs is None) or "Head" not in figure.joints or "Head" not in before.joints:
        return head, was
    if np.linalg.norm(np.asarray(figure.joints["Head"]) - np.asarray(before.joints["Head"])) > 1e-3:
        return head, was
    return (head, head) if mine is not None else (was, was)


def _framed(joint, neck_low, chin, top, size) -> Head:
    """The close views take in the neck from its foot to a little above the eyes and brow."""
    lower, upper = neck_low - 0.1 * size, chin + 0.75 * size
    centre = np.array([joint[0], (lower + upper) / 2, joint[2]])
    return Head(centre, (upper - lower) / 2, neck_low, chin, top, size)


_S = 0.5 ** 0.5
HEAD_VIEWS = (
    ("front", (0.0, 0.0, 1.0)),
    ("left side", (1.0, 0.0, 0.0)), ("right side", (-1.0, 0.0, 0.0)),
    ("back", (0.0, 0.0, -1.0)),
    ("from below", (0.0, -0.75, 0.66)),
    ("below left", (0.6, -0.6, 0.53)), ("below right", (-0.6, -0.6, 0.53)),
    ("back left", (_S, 0.0, -_S)), ("back right", (-_S, 0.0, -_S)),
)


def head_views(figure: Figure, head: Head, size: int = 320) -> dict:
    return {name: draw(figure, name, d, head.centre, head.half, size) for name, d in HEAD_VIEWS}


# --- results ---------------------------------------------------------------------------------

@dataclass
class Result:
    name: str                                # what was checked, in plain words
    status: str                              # "pass", "fail", "look" (a hint to look at) or "info"
    value: float | int | str
    limit: str
    message: str
    spots: list = field(default_factory=list)   # (view name, (x0, y0, x1, y1))
    picture: str = ""                           # a marked picture of its own (the colour check)

    def as_dict(self) -> dict:
        return {"check": self.name, "status": self.status, "value": self.value, "limit": self.limit,
                "message": self.message, "spots": [[v, list(b)] for v, b in self.spots]}


HEAD_CLOSE = 2     # the head's views for the eye are this many times the measured ones' size


def close_head_views(figure: Figure, head: Head, size: int = 320) -> dict:
    """The head's views at HEAD_CLOSE times SIZE, for the report only (the measures keep SIZE): three light specks
    under skin_sorcerer_c's brim showed only on an enlarged picture (rounds 27 and 28 of the AssetFurnace Support
    notes)."""
    return head_views(figure, head, HEAD_CLOSE * size)


def _boxes(mask: np.ndarray, min_area: int):
    labels, _ = ndimage.label(mask)
    out = []
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        area = int((labels[sl] == k).sum())
        if area >= min_area:
            out.append(((sl[1].start, sl[0].start, sl[1].stop, sl[0].stop), area))
    return out


# --- skin --------------------------------------------------------------------------------------

def skin_colour(front: View, head: Head) -> np.ndarray | None:
    """The face's skin in CIE Lab: the most common colour on the front-facing middle of the face."""
    p, n = front.point, front.normal
    # the lower face (cheeks, nose, mouth, chin) is skin on nearly every figure; brows, eyes and
    # fringes sit higher. Of its colours, take the most common one.
    band = front.covered & (n @ FRONT > 0.6) & ~front.glow
    band &= (p[..., 1] > head.chin + 0.05 * head.size) & (p[..., 1] < head.chin + 0.42 * head.size)
    band &= np.abs(p[..., 0] - head.centre[0]) < 0.22 * head.size
    if band.sum() < 30:
        return None
    lab = cc.lab(front.rgb[band])
    centre = np.median(lab, axis=0)
    for _ in range(3):      # settle on the main cluster: mouth lines and shadows drop out
        near = np.linalg.norm(lab - centre, axis=1) < 10
        if near.sum() < 10:
            break
        centre = np.median(lab[near], axis=0)
    return centre


SKIN_REACH = 14.0          # delta E from the face's skin that still counts as skin


def skin_mask(view: View, skin: np.ndarray, reach: float = SKIN_REACH) -> np.ndarray:
    lab = cc.lab(view.rgb)
    return view.covered & ~view.glow & (np.linalg.norm(lab - skin, axis=-1) < reach)


# --- the checks --------------------------------------------------------------------------------

DARK_DEPTH = 16.0          # L* a mark is darker than the skin around it
DARK_LIMIT = 0.012         # share of the skin in a view that may be dark marks


def face_front(figure: Figure, head: Head, bins: int = 48):
    """The head's frontmost depth (z) by height, from the vertices: a function of y."""
    p = figure.model.positions
    lo, hi = head.neck_low, head.chin + head.size
    sel = (p[:, 1] >= lo) & (p[:, 1] <= hi) & (np.abs(p[:, 0] - head.centre[0]) < 0.5 * head.size)
    if not sel.any():           # no corner in the head's band (a coarse block): its front is the model's
        return lambda y: np.full(np.shape(y), float(p[:, 2].max()))
    edges = np.linspace(lo, hi, bins + 1)
    idx = np.clip(np.digitize(p[sel, 1], edges) - 1, 0, bins - 1)
    front = np.full(bins, -np.inf)
    np.maximum.at(front, idx, p[sel, 2])
    for i in range(bins):
        if not np.isfinite(front[i]):
            front[i] = front[i - 1] if i and np.isfinite(front[i - 1]) else p[sel, 2].max()
    front = ndimage.maximum_filter1d(front, 3)

    def at(y):
        return front[np.clip(((np.asarray(y) - lo) / (hi - lo) * bins).astype(int), 0, bins - 1)]
    return at


BEHIND = 0.10              # a mark this far behind the face's front (share of the head) is no feature of the face


def dark_marks(views: dict, skin: np.ndarray, head: Head, front=None) -> Result:
    """Thin dark lines and dots on skin away from the face's front (jaw strokes, temple eyes).

    A black top-hat on lightness finds what is darker than its surroundings and narrower than a
    small disc; such a pixel counts when skin surrounds it, its surface does not face the front
    and it lies behind the face's front, so the face's own eyes, brows and mouth are left out."""
    worst, spots, total = 0.0, [], 0
    for name in ("from below", "below left", "below right"):
        v = views[name]
        lab = cc.lab(v.rgb)
        light = np.where(v.covered, lab[..., 0], 0.0)
        r = max(2, int(round(0.035 * head.size / v.scale)))
        disc = _disc(r)
        closed = ndimage.grey_closing(light, footprint=disc)
        on_skin = skin_mask(v, skin)
        big = _disc(2 * r).astype(float)
        around = ndimage.convolve(on_skin.astype(float), big / big.sum(), mode="constant")
        facing_front = (v.normal @ FRONT) > 0.45
        # the jaw and the throat: below the cheekbones, inside the ears
        in_head = (v.point[..., 1] > head.neck_low) & (v.point[..., 1] < head.chin + 0.35 * head.size)
        in_head &= np.abs(v.point[..., 0] - head.centre[0]) < 0.33 * head.size
        mark = v.covered & (around > 0.45) & ~facing_front & in_head & ~v.glow
        if front is not None:
            mark &= (front(v.point[..., 1]) - v.point[..., 2]) > BEHIND * head.size
        mark &= (closed - light) > DARK_DEPTH
        mark &= ndimage.binary_erosion(v.covered, iterations=2)
        mark = ndimage.binary_opening(mark, structure=np.ones((2, 2), bool))
        base = max(int(on_skin.sum()), 1)
        found = _boxes(mark, 6)
        share = sum(a for _, a in found) / base
        total += sum(a for _, a in found)
        worst = max(worst, share)
        spots += [(name, b) for b, _ in found]
    status = "look" if worst > DARK_LIMIT else "pass"
    return Result("dark strokes under the jaw", status, round(worst * 100, 2), f"a hint above {DARK_LIMIT * 100:g} % "
                  "of the skin in a view", f"{len(spots)} dark mark(s), {total} pixels, worst view {worst * 100:.2f} % "
                  "of its skin (drawn neck lines count too: look at the circles)", spots if status == "look" else [])


def _disc(r: int) -> np.ndarray:
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= r * r


RING_STEP = 9.0            # L* across a seam that reads as an edge
RING_LIMIT = 0.80          # share of the neck's width the step runs across


def neck_ring(views: dict, skin: np.ndarray, head: Head) -> Result:
    """A hard, level colour step around the neck: two paints meeting in a line.

    Row by row through the neck in the front and from-below views: where the skin a few pixels
    above and below differs by more than RING_STEP in lightness, in the same direction, across
    most of the neck's width, the neck reads as a ring."""
    worst, spots = 0.0, []
    for name in ("front", "from below"):
        v = views[name]
        lab = cc.lab(v.rgb)
        sk = skin_mask(v, skin, reach=30.0)
        y = v.point[..., 1]
        neck = sk & (y > head.neck_low) & (y < head.chin + 0.25 * head.size)
        L = lab[..., 0]
        k = max(2, int(round(0.02 * head.size / v.scale)))
        above, below = np.roll(L, k, axis=0), np.roll(L, -k, axis=0)
        ok = np.roll(neck, k, axis=0) & np.roll(neck, -k, axis=0) & neck
        step = np.where(ok, below - above, 0.0)
        for row in range(k, L.shape[0] - k):
            width = int(neck[row].sum())
            if width < 8:
                continue
            for sign in (1, -1):
                hard = int(((sign * step[row]) > RING_STEP).sum())
                share = hard / width
                worst = max(worst, share)
                if share > RING_LIMIT:
                    cols = np.flatnonzero(neck[row])
                    spots.append((name, (int(cols.min()), row - k, int(cols.max()) + 1, row + k)))
    spots = _merge(spots)
    status = "fail" if worst > RING_LIMIT else "pass"
    return Result("neck ring", status, round(worst * 100, 1), f"a step of {RING_STEP:g} L* across at most "
                  f"{RING_LIMIT * 100:g} % of the neck", f"the hardest level step runs across {worst * 100:.0f} % of the "
                  "neck's width", spots if status == "fail" else [])


def _merge(spots):
    out = []
    for name, box in spots:
        for i, (n2, b2) in enumerate(out):
            if n2 == name and not (box[0] > b2[2] or box[2] < b2[0] or box[1] > b2[3] + 2 or box[3] < b2[1] - 2):
                out[i] = (name, (min(box[0], b2[0]), min(box[1], b2[1]), max(box[2], b2[2]), max(box[3], b2[3])))
                break
        else:
            out.append((name, box))
    return out


TOOTH_LIMIT = 0.006        # share of the head's outline area that may be small notches


def jagged_outline(views: dict, head: Head) -> Result:
    """Saw teeth along the head's outline seen from the sides and the back.

    The outline is closed with a small disc (about 3 % of the head): what that fills are notches
    narrower than the disc, the gaps between teeth. Big bays (under a hat's brim, between the
    chin and the collar) are wider than the disc and stay out."""
    worst, spots = 0.0, []
    for name in ("left side", "right side", "back", "back left", "back right"):
        v = views[name]
        y = v.point[..., 1]
        head_px = v.covered & (y > head.chin - 0.1 * head.size)
        r = max(2, int(round(0.03 * head.size / v.scale)))
        disc = _disc(r)
        filled = ndimage.binary_closing(v.covered, structure=disc, iterations=1)
        notches = filled & ~v.covered
        # only beside the head's own pixels, not along the collar or the hat
        notches &= ndimage.binary_dilation(head_px, structure=disc)
        notches = ndimage.binary_opening(notches, structure=np.ones((2, 2), bool))
        found = [(b, a) for b, a in _boxes(notches, 4)]
        base = max(int(head_px.sum()), 1)
        share = sum(a for _, a in found) / base
        worst = max(worst, share)
        spots += [(name, b) for b, _ in found]
    status = "look" if worst > TOOTH_LIMIT else "pass"
    return Result("jagged outline", status, round(worst * 100, 2), f"a hint above {TOOTH_LIMIT * 100:g} % of the "
                  "head in a view", f"{len(spots)} notch(es); worst view {worst * 100:.2f} % of the head (spiky or "
                  "long hair counts too: look at the circles)", spots if status == "look" else [])


FLAKE_SHARE = 0.005        # a piece under this share of the largest piece's area is a bit, not a part
FLAKE_PIXELS = 6           # a bit seen with this many pixels in a close view is a flake


def flakes(figure: Figure, views: dict) -> Result:
    """Small loose bits of the model that can be seen: a flake of old hair under a brim, a chip
    left by a cut. A part of its own (a hat, a grafted face, an eye) is bigger and stays out;
    crumbs inside the body or too small to cover a few pixels up close stay out too."""
    piece, area = pieces(figure.model)
    small = np.flatnonzero(area < FLAKE_SHARE * area.max())
    seen: dict = {}
    for name, v in views.items():
        hit = piece[v.face[v.covered]]
        ys, xs = np.nonzero(v.covered)
        for k in np.intersect1d(np.unique(hit), small):
            mine = hit == k
            n = int(mine.sum())
            if FLAKE_PIXELS <= n <= 0.01 * len(hit) and n > seen.get(int(k), (0,))[0]:
                box = (int(xs[mine].min()), int(ys[mine].min()), int(xs[mine].max()) + 1, int(ys[mine].max()) + 1)
                seen[int(k)] = (n, name, box)
    crumbs = int(len(small) - len(seen))
    spots = [(name, box) for _, name, box in seen.values()]
    status = "look" if seen else "pass"
    return Result("loose flakes", status, len(seen), f"no loose bit under {FLAKE_SHARE * 100:g} % of the largest "
                  f"piece covering {FLAKE_PIXELS}+ pixels up close",
                  f"{len(seen)} loose bit(s) that show up close; {crumbs} more too small or hidden to see", spots)


def pieces(model: cc.Model) -> tuple:
    """Each triangle's piece (vertices welded by position) and each piece's surface area."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    _, inverse = np.unique(np.round(model.positions, 6), axis=0, return_inverse=True)
    f = inverse.reshape(-1)[model.faces]
    n = int(f.max()) + 1
    graph = coo_matrix((np.ones(2 * len(f)), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    tri = model.positions[model.faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    _, piece = np.unique(label[f[:, 0]], return_inverse=True)
    return piece, np.bincount(piece, weights=area)


# --- a face grafted on as a piece of its own (Hero face) ---------------------------------------------------------

FACE_SHARE = 0.25          # a piece showing this share of the face's front area or more is a face of its own ...
FACE_AREA = 1 / 3          # ... unless it holds more than this share of the whole figure's area (the body itself)
SEAM_OVER = 0.03           # an open edge of the figure this share of the head's size in front of the face hangs over it
SEAM_OVER_LIMIT = 0.12     # ... and hanging along more than this share of the figure's edges over the face fails: v19b 14.7 %, the fixed rebuild 9.9 %
SEAM_DEEP = 0.05           # inside the face's outline, what lies this share of the head's size behind the face is a hole
SEAM_HOLE_LIMIT = 0.005    # ... and holes over more than this share of the face, seen from the front, fail
SEAM_THROUGH_LIMIT = 60    # see-through pixels beside the face in one close view of a side or from below that fail
SEAM_VIEWS = ("left side", "right side", "from below", "below left", "below right")
SEAM_SKIN = 0.6            # the seam is judged on the face's lower part, its sides and chin (skin), not the hairline
FACE_STEP = 0.25           # no face in the middle above the head joint: looked for again this share of the head's size
                           # higher each time, up to the head's top (a rig whose head joint sits at the neck's foot:
                           # base_runeblade's 11 cm and base_summoner's 5 cm under the grafted face, round 34)
FACE_FRONT = 0.9           # ... where only a sheet facing the front counts, this share of its area turned to the front
                           # or more (the three grafted faces of round 34: all of it; hands, hats and strands 0.1-0.6)


def face_piece(figure: Figure, head: Head, size: int = 160) -> np.ndarray | None:
    """Which triangles are a face grafted onto the figure as a piece of its own (`hero_face`): of the pieces but the
    figure's largest, the one a game shows most from the front in the middle of the face (above the head joint: the
    cheeks, nose and mouth), when it shows at least FACE_SHARE of it and holds at most FACE_AREA of the figure's area;
    None on a figure without one. What is shown counts, not what faces the camera: skin_sorcerer_c's hood and the
    head's inside behind its face outweighed the face by area (round 28 of the AssetFurnace Support notes).
    A rig's head joint can sit at the neck's foot, far under the face (base_runeblade, base_summoner: round 34): with
    no face just above it, the middle is looked for again FACE_STEP of the head's size higher each time up to the
    head's top, and there the piece shown most that is a sheet facing the front (FACE_FRONT) is the face."""
    from image_to_3dlab import hero_face as hf

    model = figure.model
    piece, area = pieces(model)
    s = head.size
    lower, upper = min(head.centre[1] - head.half, head.chin), max(head.centre[1] + head.half, head.top)
    centre = np.array([head.centre[0], (lower + upper) / 2, head.centre[2]])
    front = draw(figure, "front", FRONT, centre, max(head.half, (upper - lower) / 2), size)
    point = front.point
    column = front.covered & (np.abs(point[..., 0] - head.centre[0]) < 0.2 * s)
    body = int(np.argmax(area))

    def best_at(bottom: float):
        middle = column & (point[..., 1] > bottom) & (point[..., 1] < bottom + 0.55 * s)
        if not middle.any():
            return None, 0.0
        shown = np.bincount(piece[front.face[middle]], minlength=len(area)).astype(np.float64)
        total = shown.sum()
        shown[body] = 0.0
        best = int(np.argmax(shown))
        if shown[best] < FACE_SHARE * total or area[best] > FACE_AREA * area.sum():
            return None, 0.0
        return best, float(shown[best] / total)

    best, _ = best_at(head.chin)
    if best is not None:
        return piece == best
    tri = model.positions[model.faces]
    tri_area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    turned = np.bincount(piece, weights=tri_area * (hf.face_normals(model.positions, model.faces)[:, 2] > 0),
                         minlength=len(area))
    found, share = None, 0.0
    bottom = head.chin + FACE_STEP * s
    while bottom < head.top:
        k, shown = best_at(bottom)
        if k is not None and turned[k] >= FACE_FRONT * area[k] and shown > share:
            found, share = k, shown
        bottom += FACE_STEP * s
    return None if found is None else piece == found


def _seam_frame(head: Head, lo: float, hi: float) -> tuple[np.ndarray, float]:
    """The seam's close views: the head's own (its scale, which the limits were set on), moved up or down just enough
    to hold the face's skin part from LO to HI (grown when it is taller): under a low head joint they showed the neck
    and only the face's lowest centimetre (base_runeblade, round 34)."""
    half = max(head.half, (hi - lo) / 2)
    y = min(max(float(head.centre[1]), hi - half), lo + half)
    return np.array([head.centre[0], y, head.centre[2]]), half


def face_seam(figure: Figure, head: Head, size: int = 320) -> Result:
    """A grafted face's seam as a person sees it close up (`face_piece`): the figure's own cut edge hanging in front of
    the face (a line down the cheek, and a gap to see into the head beside it: the Nachtschwinge v19b, its old cheek up
    to 2.5 cm in front), holes in the face seen from the front that show what lies behind it (skin_sorcerer_c's grey,
    white and maroon patches beside the jaw, where its new face fell into the head), and see-through pixels beside the
    face in the close views of the sides and from below. Each fails past its limit (round 28 of the AssetFurnace
    Support notes)."""
    from image_to_3dlab import hero_face as hf

    face = face_piece(figure, head)
    if face is None:
        return Result("face seam", "info", "-", "-", "no face of its own (as a Hero face grafts one): not checked")
    model = figure.model
    s = head.size
    points, wf = _welded(model)
    edges = np.sort(np.concatenate([wf[~face][:, [0, 1]], wf[~face][:, [1, 2]], wf[~face][:, [2, 0]]]), axis=1)
    edges = edges[edges[:, 0] != edges[:, 1]]
    found, counts = np.unique(edges, axis=0, return_counts=True)
    rim = found[counts == 1]
    own = model.positions[np.unique(model.faces[face])]
    # the face's sides and chin, where its seam runs through skin: at the hairline it runs through hair, and a strand's
    # cut end over the face's painted hair reads as a strand (the Nachtschwinge's hair locks, round 28)
    low = own[:, 1].min() + SEAM_SKIN * np.ptp(own[:, 1])
    pixel = s / 240
    box = (own[:, 0].min() - 0.1 * s, own[:, 0].max() + 0.1 * s, own[:, 1].min() - 0.1 * s, own[:, 1].max() + 0.1 * s)
    face_depth, _ = hf.depth_map(model.positions, model.faces[face], box, pixel)
    middle = points[rim].mean(axis=1)
    length = np.linalg.norm(points[rim[:, 0]] - points[rim[:, 1]], axis=1)
    under = hf.sample(face_depth, box, pixel, middle, outside=-np.inf, nearest=True)
    over_face = np.isfinite(under) & (middle[:, 1] < low)
    hang = over_face & (middle[:, 2] - under > SEAM_OVER * s)
    hanging = float(length[hang].sum() / max(length[over_face].sum(), 1e-12))
    # holes: inside the face's outline from the front, what a game shows that is no face and lies deep behind it
    toward = hf.face_normals(model.positions, model.faces)[:, 2] > 0
    depth, owner = hf.depth_map(model.positions, model.faces[toward], box, pixel)
    shown_face = (owner >= 0) & face[np.flatnonzero(toward)][np.maximum(owner, 0)]
    holes = ndimage.binary_fill_holes(shown_face) & ~shown_face
    around = hf.spread(np.where(shown_face, depth, -np.inf), int(np.ceil(0.5 * s / pixel)))
    deep = holes & ~(depth > around - SEAM_DEEP * s)
    hole_share = float(deep.sum() / max(int(shown_face.sum()), 1))
    # see-through beside the face, close up from the sides and below
    through, spots = {}, []
    frame, half = _seam_frame(head, own[:, 1].min() - 0.1 * s, low + 0.1 * s)
    for name, direction in HEAD_VIEWS:
        if name not in SEAM_VIEWS:
            continue
        culled = draw(figure, name, direction, frame, half, size)
        every = draw(figure, name, direction, frame, half, size, cull=False)
        mine = culled.covered & face[np.maximum(culled.face, 0)] & (culled.point[..., 1] < low)
        beside = ndimage.binary_dilation(mine, iterations=max(2, size // 80))
        gap = every.covered & ~culled.covered & beside
        through[name] = int(gap.sum())
        spots += [(name, b) for b, _ in _boxes(gap, 4)]
    worst = max(through, key=through.get)
    failed = []
    if hanging > SEAM_OVER_LIMIT:
        failed.append(f"the figure's cut edge hangs over the face along {hanging:.0%} of its edges there")
    if hole_share > SEAM_HOLE_LIMIT:
        failed.append(f"holes in the face show the head behind it over {hole_share:.1%} of the face")
    if through[worst] > SEAM_THROUGH_LIMIT:
        failed.append(f"{through[worst]} see-through pixels beside the face {worst}")
    text = (f"edge hanging over the face {hanging:.0%} (limit {SEAM_OVER_LIMIT:.0%}), holes in it {hole_share:.2%} "
            f"(limit {SEAM_HOLE_LIMIT:.1%}), see-through beside it {through[worst]} px {worst} (limit "
            f"{SEAM_THROUGH_LIMIT})")
    return Result("face seam", "fail" if failed else "pass", round(hanging * 100, 1),
                  f"{SEAM_OVER_LIMIT:.0%} hanging, {SEAM_HOLE_LIMIT:.1%} holes, {SEAM_THROUGH_LIMIT} px see-through",
                  ("; ".join(failed) + "; " if failed else "") + text, spots if failed else [])


# --- the shape in the light: lit against unlit (TODO 211) -----------------------------------------------------------

LIT_VIEWS = (("front", (0.0, 0.0, 1.0)), ("front left", (_S, 0.0, _S)), ("front right", (-_S, 0.0, _S)),
             ("left side", (1.0, 0.0, 0.0)), ("right side", (-1.0, 0.0, 0.0)), ("from below", (0.0, -0.75, 0.66)),
             ("below left", (0.6, -0.6, 0.53)), ("below right", (-0.6, -0.6, 0.53)))
LIT_STEP = 0.12            # the camera light (its cosine) changing this much between skin pixels two apart, where the
                           # surface does not step in depth, is a crease: the Nachtschwinge v19b's cheek lines
LIT_PATCH = 0.12           # skin this much darker or lighter in the light than the skin round it is a patch ...
LIT_AROUND = 0.1           # ... round it: within this share of the head's size
LIT_GROW = 3               # pixels the version before's marks are grown by, so a rebuilt face moving a little is no new mark
LIT_NEW_LIMIT = 0.0035     # a patch the version before did not have, over this share of a view's skin, fails: the first
                           # Nachtschwinge v19h's grey chin 0.92 %, the later v19h's grey fleck at the jaw 0.65 %,
                           # skin_sorcerer_c's jaw patches 1.86 %; six approved rebuilds against their versions before 0
                           # to 0.26 % (round 29)
LIT_CREASE_LIMIT = 40      # ... and so does a new crease line longer than this many pixels in a 320 px view


def lit_views(figure: Figure, head: Head, size: int = 320) -> dict:
    """The head's close views for the light: front, both three-quarter fronts, both sides and from below, each shaded
    with the figure's own (smooth) normals as a game shades it."""
    return {name: draw(figure, name, d, head.centre, head.half, size, smooth=True) for name, d in LIT_VIEWS}


def unlit(view: View) -> View:
    """VIEW in its base colour alone: its `lit` picture without the light."""
    flat = np.broadcast_to(view.direction, view.normal.shape).copy()
    return View(view.name, view.direction, view.rgb, view.covered, view.face, flat, view.point, view.glow, view.scale)


def shape_marks(view: View, skin: np.ndarray, head: Head, on_skin: np.ndarray | None = None):
    """(skin, crease, darker, lighter) masks of VIEW (drawn with the figure's own normals, `lit_views`): what the light
    from the camera shows on the head's skin that the base colour does not, its shape: the light jumping by LIT_STEP
    between pixels two apart where the surface does not step in depth (a crease), and skin LIT_PATCH darker or lighter
    in the light than the skin within LIT_AROUND of it (a patch). The paint plays no part beyond saying where the skin
    is; ON_SKIN (a mask of VIEW's pixels) says that instead, so another figure's skin can be laid on this shape."""
    s = np.clip(view.normal @ view.direction, 0.0, 1.0)
    if on_skin is None:
        on_skin = skin_mask(view, skin, reach=20.0) & (view.point[..., 1] > head.neck_low)
        on_skin &= view.point[..., 1] < head.chin + head.size
    else:
        on_skin = np.asarray(on_skin, bool) & view.covered
    depth = view.point @ view.direction
    crease = np.zeros(s.shape, bool)
    for axis in (0, 1):
        a = np.take(s, range(2, s.shape[axis]), axis=axis)
        b = np.take(s, range(s.shape[axis] - 2), axis=axis)
        both = np.take(on_skin, range(2, s.shape[axis]), axis=axis) & np.take(on_skin, range(s.shape[axis] - 2),
                                                                              axis=axis)
        flat = np.abs(np.take(depth, range(2, s.shape[axis]), axis=axis)
                      - np.take(depth, range(s.shape[axis] - 2), axis=axis)) < 0.02 * head.size
        index = [slice(None), slice(None)]
        index[axis] = slice(0, s.shape[axis] - 2)
        crease[tuple(index)] |= both & flat & (np.abs(a - b) > LIT_STEP)
    disc = _disc(max(2, int(round(LIT_AROUND * head.size / view.scale)))).astype(float)
    around = (ndimage.convolve(np.where(on_skin, s, 0.0), disc, mode="constant")
              / np.maximum(ndimage.convolve(on_skin.astype(float), disc, mode="constant"), 1e-9))
    delta = np.where(on_skin, s - around, 0.0)
    square = np.ones((3, 3), bool)
    return (on_skin, crease, ndimage.binary_opening(on_skin & (delta < -LIT_PATCH), structure=square),
            ndimage.binary_opening(on_skin & (delta > LIT_PATCH), structure=square))


def light_on_shape(figure: Figure, head: Head, before: Figure | None = None, size: int = 320) -> Result:
    """What the light shows on the head's skin that the paint does not (`shape_marks`), close up from the front, both
    three-quarter fronts, the sides and below. Alone it is counted for a person to look at: a face's own nose and
    cheekbones shade it too, and approved figures show as much as faulty ones (D278 found no absolute measure). Against
    the version BEFORE (drawn in this figure's frame) a patch or a crease it did not have fails: the first Nachtschwinge
    v19h's chin turned away from the light and drew a dark grey patch on clean paint, which a person saw and the checks
    did not (D288). A mark the version before's own shape shows under this figure's skin is not new: a repaint that
    turns more of the same shape into skin (a temple under a hair lock painted its own skin) changes the paint, which
    the colour check judges, not the shape."""
    skin = skin_colour(draw(figure, "front", FRONT, head.centre, head.half, size), head)
    name = "light on the shape"
    if skin is None:
        return Result(name, "info", "-", "-", "no skin found on the lower face (a mask or a helmet): not checked")
    views = lit_views(figure, head, size)
    marks = {view: shape_marks(v, skin, head) for view, v in views.items()}
    if before is None:
        share = {view: float((c | d | li).sum() / max(int(s.sum()), 1)) for view, (s, c, d, li) in marks.items()}
        worst = max(share, key=share.get)
        creases = sum(int(c.sum()) for _, c, _, _ in marks.values())
        return Result(name, "info", round(100 * share[worst], 2), "-",
                      f"the light shows {creases} crease pixels and patches on the skin, most in the {worst} view "
                      f"({100 * share[worst]:.1f} % of its skin; a face's own nose and cheekbones count too): look at "
                      "the lit pictures, or check against the version before")
    drawn = {view: draw(before, view, d, head.centre, head.half, size, smooth=True) for view, d in LIT_VIEWS}
    old = {view: shape_marks(v, skin, head) for view, v in drawn.items()}
    grow = np.ones((2 * LIT_GROW + 1, 2 * LIT_GROW + 1), bool)
    worst, found, spots = (0.0, "", ""), [], []
    longest = (0, "")
    for view, (on_skin, crease, dark, light) in marks.items():
        was_skin, was_crease, was_dark, was_light = old[view]
        # the version before's shape under this figure's skin: a mark it shows too came with a repaint (skin where
        # the version before was painted hair), not with the shape (the Arkan-Duellant's temple under a hair lock,
        # AssetFurnace Support round 33)
        _, same_crease, same_dark, same_light = shape_marks(drawn[view], skin, head, on_skin=on_skin)
        was_crease, was_dark, was_light = was_crease | same_crease, was_dark | same_dark, was_light | same_light
        was = ndimage.binary_dilation(was_skin, structure=grow)
        base = max(int(on_skin.sum()), 1)
        for kind, now, then in (("darker", dark, was_dark), ("lighter", light, was_light)):
            for box, area in _boxes(now & was & ~ndimage.binary_dilation(then, structure=grow), 6):
                if area / base > worst[0]:
                    worst = (area / base, view, kind)
                if area / base > LIT_NEW_LIMIT:
                    spots.append((view, box))
                    found.append(f"a patch {kind} than the skin round it in the {view} view ({area / base:.2%} of "
                                 "its skin)")
        fresh = ndimage.binary_dilation(crease & was & ~ndimage.binary_dilation(was_crease, structure=grow))
        for box, area in _boxes(fresh, 6):
            length = max(box[2] - box[0], box[3] - box[1])
            if length > longest[0]:
                longest = (length, view)
            if length > LIT_CREASE_LIMIT:
                spots.append((view, box))
                found.append(f"a crease {length} px long in the {view} view")
    text = (f"new against the version before: the largest patch {worst[0]:.2%} of a view's skin"
            + (f" ({worst[2]}, {worst[1]})" if worst[1] else "") + f", the longest crease {longest[0]} px"
            + (f" ({longest[1]})" if longest[1] else ""))
    listed = "; ".join(found[:4]) + (f" (and {len(found) - 4} more)" if len(found) > 4 else "")
    return Result(name, "fail" if found else "pass", round(100 * worst[0], 2),
                  f"{LIT_NEW_LIMIT:.2%} of a view's skin, {LIT_CREASE_LIMIT} px of crease",
                  (listed + "; " if found else "") + text, spots)


# --- hands -------------------------------------------------------------------------------------

def _welded(model: cc.Model):
    points, inverse = np.unique(np.round(model.positions, 6), axis=0, return_inverse=True)
    return points, inverse.reshape(-1)[model.faces]


def section_pieces(points: np.ndarray, faces: np.ndarray, origin, axis, pixel: float) -> int:
    """How many separate solid pieces the plane through ORIGIN square to AXIS cuts out of the
    triangles FACES: the cut's outlines drawn on a grid of PIXEL, filled, and counted."""
    return len(section_parts(points, faces, origin, axis, pixel))


def section_parts(points: np.ndarray, faces: np.ndarray, origin, axis, pixel: float) -> np.ndarray:
    """The middles (in the cut's plane, in PIXEL units) of the separate solid pieces `section_pieces` counts."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    d = (points - np.asarray(origin, float)) @ axis
    fd = d[faces]
    crossing = faces[(fd.min(axis=1) < 0) & (fd.max(axis=1) > 0)]
    if not len(crossing):
        return np.zeros((0, 2))
    starts = np.full((len(crossing), 3), np.nan)
    stops = np.full((len(crossing), 3), np.nan)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        da, db = d[crossing[:, a]], d[crossing[:, b]]
        cut = np.flatnonzero((da < 0) != (db < 0))
        t = da[cut] / (da[cut] - db[cut])
        pa, pb = points[crossing[cut, a]], points[crossing[cut, b]]
        pts = pa + t[:, None] * (pb - pa)
        empty = np.isnan(starts[cut, 0])
        starts[cut[empty]] = pts[empty]
        stops[cut[~empty]] = pts[~empty]
    ok = ~np.isnan(starts[:, 0]) & ~np.isnan(stops[:, 0])
    starts, stops = starts[ok], stops[ok]
    side = np.cross(axis, [0.0, 1.0, 0.0] if abs(axis[1]) < 0.9 else [1.0, 0.0, 0.0])
    side /= np.linalg.norm(side)
    other = np.cross(axis, side)
    longest = float(np.linalg.norm(stops - starts, axis=1).max()) if len(starts) else 0.0
    steps = np.linspace(0.0, 1.0, int(min(64, np.ceil(2 * longest / pixel) + 2)))[:, None, None]
    samples = (starts[None] + steps * (stops - starts)[None]).reshape(-1, 3)
    uv = np.stack([samples @ side, samples @ other], axis=1) / pixel
    uv -= uv.min(axis=0) - 2
    grid = np.zeros(tuple((uv.max(axis=0) + 3).astype(int)[::-1]), bool)
    grid[uv[:, 1].astype(int), uv[:, 0].astype(int)] = True
    grid = ndimage.binary_fill_holes(ndimage.binary_dilation(grid))
    labels, _ = ndimage.label(grid)
    sizes = np.bincount(labels.ravel())[1:]
    keep = np.flatnonzero(sizes >= 3) + 1
    if not len(keep):
        return np.zeros((0, 2))
    return np.asarray(ndimage.center_of_mass(grid, labels, keep), dtype=np.float64).reshape(-1, 2)


THUMB_APART = 1.5          # a piece this many times farther from its nearest neighbour than the rest are is a thumb


def digits_in_cut(middles: np.ndarray, fingers: int | None = None) -> int:
    """The fingers a cut across a hand shows: its pieces, less a thumb that reaches down among the fingers. Built alone
    and drawn flat, a hand's thumb is long and spread (Hero hands), so a cut below the knuckles can catch its tip beside
    the four fingers: five pieces, the thumb's set apart from the row (its nearest neighbour THUMB_APART times farther
    than the fingers' are). Five evenly spaced pieces are a digit too many and stay five."""
    fingers = FINGERS if fingers is None else fingers
    n = len(middles)
    if n <= fingers:
        return n
    gaps = np.linalg.norm(middles[:, None] - middles[None], axis=-1)
    np.fill_diagonal(gaps, np.inf)
    nearest = gaps.min(axis=1)
    apart = int(np.argmax(nearest))
    rest = np.delete(nearest, apart)
    return n - 1 if nearest[apart] >= THUMB_APART * float(np.median(rest)) else n


HAND_PARTS = ("Hand", "Thumb", "Index", "Middle", "Ring", "Little")
FINGERS = 4                # a cut across the fingers of a five-digit hand: the thumb branched off before
FINGER_CUTS = 16           # cuts across each hand, from a fifth of its length to the tips
FINGER_CUTS_NEEDED = 2     # a five-digit hand shows its FINGERS in at least this many cuts: the Arkan-Duellant's glove
                           # showed them in one alone (a gap a coarse clean-up opened), and the game step's thinning
                           # joined two of its fingers (3 per cut on the game figure, D314, D323)


def hand_bones(figure: Figure, side: str) -> tuple[str, list] | None:
    """(the hand's bone, it and every bone of it) for SIDE ("Left" or "Right", the figure's own): by Unity's names on
    a game figure, else by the skeleton's shape (a raw Rig output names its bones bone_0 ... in no telling order; the
    arms are found as `hero_hands.arm_bones` finds them, the hand being the forearm's end and all below it)."""
    if f"{side}Hand" in figure.joints:
        return f"{side}Hand", [n for n in figure.names if n.startswith(side) and any(k in n for k in HAND_PARTS)]
    if not figure.parents:
        return None
    from image_to_3dlab import hero_hands as hh

    try:
        arms, _ = hh.arm_bones(figure.parents, figure.joints)
    except (ValueError, StopIteration, KeyError):
        return None
    arm = arms.get(side.lower())
    return None if arm is None else (arm["hand"], [arm["hand"], *arm["below"]])


def hand(figure: Figure, side: str):
    """(the hand's vertex mask, the wrist, the axis to the fingertips, the hand's length), or None."""
    found = hand_bones(figure, side) if figure.weights is not None else None
    if found is None:
        return None
    bone, bones = found
    owned = figure.owned_by(*bones) > 0.5
    if owned.sum() < 30:
        return None
    wrist = figure.joints[bone]
    p = figure.model.positions[owned]
    reach = np.linalg.norm(p - wrist, axis=1)
    tips = p[reach >= np.percentile(reach, 90)]
    axis = tips.mean(axis=0) - wrist
    axis /= np.linalg.norm(axis)
    return owned, wrist, axis, float(np.percentile((p - wrist) @ axis, 99.5))


def finger_cuts(figure: Figure) -> dict[str, list[int]]:
    """{"left"/"right": the fingers each of FINGER_CUTS cuts across that hand shows, from the knuckles to the tips},
    for each hand found in the skeleton."""
    points, wfaces = _welded(figure.model)
    out = {}
    for side in ("Left", "Right"):
        found = hand(figure, side)
        if found is None:
            continue
        owned, wrist, axis, length = found
        faces = wfaces[owned[figure.model.faces].any(axis=1)]
        out[side.lower()] = [digits_in_cut(section_parts(points, faces, wrist + t * axis, axis, length / 200))
                             for t in np.linspace(0.20, 0.95, FINGER_CUTS) * length]
    return out


RAW_NEAR = 0.3             # a raw model's point whose nearest finished point is a hand's belongs to that hand, if it
                           # lies within this share of the hand's length of it


def placed_raw(figure: Figure, raw: cc.Model) -> np.ndarray:
    """RAW's points (the model FIGURE was finished from, no skeleton needed) moved onto FIGURE: scaled to its height,
    its middle and feet on FIGURE's, then shifted by the points' median offset to their nearest on FIGURE (the game
    step rescales and may move the feet, but turns nothing)."""
    from scipy.spatial import cKDTree

    fp, rp = figure.model.positions, raw.positions
    scale = np.ptp(fp[:, 1]) / max(np.ptp(rp[:, 1]), 1e-12)

    def anchor(p):
        return np.array([(p[:, 0].min() + p[:, 0].max()) / 2, p[:, 1].min(), (p[:, 2].min() + p[:, 2].max()) / 2])
    placed = (rp - anchor(rp)) * scale + anchor(fp)
    tree = cKDTree(fp)
    for _ in range(2):
        _, nearest = tree.query(placed)
        placed = placed + np.median(fp[nearest] - placed, axis=0)
    return placed


def raw_finger_cuts(figure: Figure, raw: cc.Model) -> dict[str, list[int]]:
    """The cuts `finger_cuts` makes across FIGURE's hands, made at the same places on RAW (`placed_raw`): its parts
    whose nearest finished point is that hand's (within RAW_NEAR of its length). They tell whose fault a hand's
    finger too many is: a sixth finger the raw model shows already wants the raw model made anew (round 44)."""
    from scipy.spatial import cKDTree

    placed = placed_raw(figure, raw)
    points, inverse = np.unique(np.round(placed, 6), axis=0, return_inverse=True)
    rfaces = inverse.reshape(-1)[raw.faces]
    gap, nearest = cKDTree(figure.model.positions).query(points)
    out = {}
    for side in ("Left", "Right"):
        found = hand(figure, side)
        if found is None:
            continue
        owned, wrist, axis, length = found
        near = owned[nearest] & (gap <= RAW_NEAR * length)
        faces = rfaces[near[rfaces].any(axis=1)]
        out[side.lower()] = [digits_in_cut(section_parts(points, faces, wrist + t * axis, axis, length / 200))
                             for t in np.linspace(0.20, 0.95, FINGER_CUTS) * length]
    return out


def against_raw(cuts: list[int], raw: list[int]) -> tuple[bool, bool]:
    """(more, fewer): whether a finished hand's CUTS show more parts than its raw model's at the same place in any cut,
    or fewer in any; the raw's neighbouring cuts count as the same place (the two models never lie exactly over each
    other)."""
    more = fewer = False
    for i, n in enumerate(cuts):
        there = raw[max(0, i - 1):i + 2]
        more |= n > max(there, default=0)
        fewer |= n < min(there, default=0)
    return more, fewer


def raw_source(cuts: list[int], raw: list[int]) -> str:
    """Where a finished hand's finger too many (more than FINGERS in a cut of CUTS) comes from, in plain words after
    "the raw model": its raw model's cuts at the same place (RAW) show too many as well, so the raw model is made anew,
    or they do not, so the finishing made it."""
    most, there = max(cuts, default=0), max(raw, default=0)
    if there > FINGERS:
        return ("shows the same" if there == most else f"shows {there} there") + ": make the raw model anew"
    return f"shows {there} there: AssetFurnace made it"


def hand_status(cuts: list[int]) -> str:
    """The finger rule for one hand's cuts (`finger_cuts`): "fail" with more than FINGERS in a cut (a digit too many),
    "look" with fewer everywhere (a mitten) or with the FINGERS in fewer than FINGER_CUTS_NEEDED cuts (fingers parted
    so little that the game step's thinning joins them), else "pass"."""
    most = max(cuts, default=0)
    if most > FINGERS:
        return "fail"
    if most < FINGERS or list(cuts).count(FINGERS) < FINGER_CUTS_NEEDED:
        return "look"
    return "pass"


def _hand_text(side: str, cuts: list[int]) -> str:
    most = max(cuts, default=0)
    return f"{side} hand {most}" + (f" in {list(cuts).count(most)} of {len(cuts)} cuts" if most == FINGERS else "")


# The second look at a hand whose level cuts show too few fingers (2026-12-16, 18 hands of nine finished heroes, all with
# four fingers and a thumb counted by two reviewers, the level cuts said "look" to ten of them, and 46 hands of older
# figures). Slanted planes: the longest run of neighbouring ones with a row of four is 4 to 9 on the heroes' open and
# half-closed hands, 0 to 2 on mittens and on fingers grown together; five in a row never came more than once.
# A closed hand: thick (its depth 0.64-0.76 of its width), partly turned back to its wrist (0.16-0.22 of its skin), and
# its fingers modelled apart (seen along its width, a second finger's side shows behind the first over 0.35-0.53 of it);
# the two figures with true mittens (skin_guardian_a, base_hunter_soul) have 0.43-0.55, 0.05-0.11 and 0.03-0.10. The
# limits lie in the middle. A fist whose fingers are one block is no closed hand here: it speaks up as a mitten.
SLANTS = 140               # plane directions over the half sphere
SLANT_CUTS = 24            # neighbouring planes in each
SLANT_PIXEL = 110          # a hand's length in pixels of a cut
ROW_LEAST = 30             # pixels a finger's cut has at least: a crumb between two fingers is none
ROW_RUN = 3                # neighbouring planes that must show the same row
ROW_SIZE, ROW_GAP, ROW_LINE = 2.5, 1.5, 0.35   # its largest piece and gap to its smallest; off the line, to the gap
CLOSED_THICK, CLOSED_PARTED, CLOSED_BACK = 0.60, 0.22, 0.135


def _cut(points: np.ndarray, faces: np.ndarray, axis: np.ndarray, offset: float, pixel: float) -> np.ndarray | None:
    """The solid the plane at OFFSET along AXIS cuts out of FACES, drawn on a grid of PIXEL and filled. Unlike
    `section_parts` its outline is not thickened, so fingers lying close stay apart."""
    d = points @ axis - offset
    low, high = d[faces].min(1), d[faces].max(1)
    crossing = faces[(low < 0) & (high > 0)]
    if len(crossing) < 6:
        return None
    ends, found = np.full((len(crossing), 2, 3), np.nan), np.zeros(len(crossing), int)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        da, db = d[crossing[:, a]], d[crossing[:, b]]
        cut = np.flatnonzero((da < 0) != (db < 0))
        t = (da[cut] / (da[cut] - db[cut]))[:, None]
        start = points[crossing[cut, a]]
        ends[cut, np.minimum(found[cut], 1)] = start + t * (points[crossing[cut, b]] - start)
        found[cut] += 1
    ends = ends[found >= 2]
    if not len(ends):
        return None
    _, side, other = _axes(axis)
    uv = np.stack([ends @ side, ends @ other], axis=2) / pixel
    uv -= uv.reshape(-1, 2).min(axis=0) - 2
    steps = np.ceil(2 * np.linalg.norm(uv[:, 1] - uv[:, 0], axis=1)).astype(int) + 2
    line = np.repeat(np.arange(len(uv)), steps)
    t = (np.arange(len(line)) - np.repeat(np.cumsum(steps) - steps, steps)) / np.repeat(steps - 1, steps)
    at = (uv[line, 0] + t[:, None] * (uv[line, 1] - uv[line, 0])).astype(int)
    grid = np.zeros(tuple(at.max(axis=0)[::-1] + 3), bool)
    grid[at[:, 1], at[:, 0]] = True
    return ndimage.binary_fill_holes(grid)


def finger_row(grid: np.ndarray) -> int:
    """How many fingers lie side by side in a cut: the most pieces (five or four) of like size, evenly spaced, on one
    line; 0 for none. A thumb lies farther off than the fingers do from each other, so it joins no row."""
    from itertools import combinations

    labels, count = ndimage.label(grid)
    size = np.bincount(labels.ravel())[1:]
    keep = np.flatnonzero(size >= ROW_LEAST)
    if count < FINGERS or not FINGERS <= len(keep) <= 9:
        return 0
    middle, size = np.array(ndimage.center_of_mass(grid, labels, keep + 1)), size[keep]
    for many in (FINGERS + 1, FINGERS):
        for chosen in map(list, combinations(range(len(keep)), many)):
            if size[chosen].max() > ROW_SIZE * size[chosen].min():
                continue
            p = middle[chosen] - middle[chosen].mean(axis=0)
            along, off = np.linalg.svd(p, full_matrices=False)[2]
            gaps = np.diff(np.sort(p @ along))
            if gaps.max() <= ROW_GAP * gaps.min() and np.abs(p @ off).max() <= ROW_LINE * np.median(gaps):
                return many
    return 0


def slanted_rows(points: np.ndarray, faces: np.ndarray, length: float) -> tuple[int, int]:
    """(the longest run of neighbouring planes with a row of four fingers, the same with five) over planes at every
    slant through a hand's FACES: curled fingers, or claws of different lengths, lie on no one level across the hand."""
    used = points[np.unique(faces)]
    best = {FINGERS: 0, FINGERS + 1: 0}
    i = np.arange(SLANTS) + 0.5
    high, turn = 1 - i / SLANTS, np.pi * (1 + 5 ** 0.5) * i
    flat = np.sqrt(1 - high * high)
    for axis in np.stack([flat * np.cos(turn), flat * np.sin(turn), high], axis=1):
        low, top = np.percentile(used @ axis, [1, 99])
        run = dict.fromkeys(best, 0)
        for offset in np.linspace(low, top, SLANT_CUTS + 2)[1:-1]:
            grid = _cut(points, faces, axis, offset, length / SLANT_PIXEL)
            row = 0 if grid is None else finger_row(grid)
            run = {many: run[many] + 1 if row == many else 0 for many in run}
            best = {many: max(best[many], run[many]) for many in run}
    return best[FINGERS], best[FINGERS + 1]


def closed_hand(points: np.ndarray, faces: np.ndarray, wrist, axis, length: float) -> dict:
    """Whether a hand is a fist or a claw with its fingers curled in: {"closed", "thick", "parted", "back"}. There the
    fingers lie on the palm and on each other, so no cut tells four from one."""
    tri = points[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    double = np.linalg.norm(cross, axis=1)
    normal, middle = cross / np.maximum(double, 1e-30)[:, None], tri.mean(axis=1)
    along = (middle - wrist) @ axis / length
    far = along > 0.35                                                     # the fingers' half, off the cuff
    if not far.any():
        return {"closed": False, "thick": 0.0, "parted": 0.0, "back": 0.0}
    across = middle[far] - np.average(middle[far], axis=0, weights=double[far] + 1e-30)
    across -= np.outer(across @ axis, axis)
    wide, deep = np.linalg.svd(across * np.sqrt(double[far])[:, None], full_matrices=False)[2][:2]
    width, depth = (float(np.ptp(np.percentile(across @ v, [3, 97]))) for v in (wide, deep))
    back = float(double[far & (normal @ axis < -0.35)].sum() / max(double[far].sum(), 1e-30))
    # seen along the hand's width: over how much of it a second finger's side shows behind the first
    shown = np.flatnonzero((along > 0.3) & (normal @ wide > 0))
    cells = 40
    flat = np.stack([points @ axis, points @ deep], axis=1)
    low = flat[np.unique(faces[along > 0.3])].min(axis=0)
    cell = float(np.ptp(flat[np.unique(faces[along > 0.3])], axis=0).max()) / cells
    sheets = np.zeros((cells + 2, cells + 2), int)
    for a, b, c in (flat[faces[shown]] - low) / max(cell, 1e-30):
        start, stop = np.floor(np.minimum(np.minimum(a, b), c)).astype(int), np.ceil(np.maximum(np.maximum(a, b), c)).astype(int)
        x, y = np.meshgrid(np.arange(max(start[0], 0), min(stop[0], cells + 1) + 1),
                           np.arange(max(start[1], 0), min(stop[1], cells + 1) + 1), indexing="ij")
        u, v = b - a, c - a
        size = u[0] * v[1] - u[1] * v[0]
        if abs(size) < 1e-12:
            continue
        px, py = x + 0.37 - a[0], y + 0.37 - a[1]
        s, t = (px * v[1] - py * v[0]) / size, (u[0] * py - u[1] * px) / size
        sheets[x, y] += (s >= 0) & (t >= 0) & (s + t <= 1)
    parted = float((sheets >= 2).sum() / max((sheets >= 1).sum(), 1))
    thick = depth / max(width, 1e-30)
    return {"closed": thick >= CLOSED_THICK and parted >= CLOSED_PARTED and back >= CLOSED_BACK,
            "thick": round(thick, 2), "parted": round(parted, 2), "back": round(back, 2)}


def second_look(figure: Figure, side: str) -> tuple[str, str]:
    """(status, what was found) for a hand whose level cuts show too few fingers: "info" for a closed one, "pass" when
    slanted planes show the four side by side, "fail" when they show five, else "look"."""
    owned, wrist, axis, length = hand(figure, side)
    points, welded = _welded(figure.model)
    faces = welded[owned[figure.model.faces].any(axis=1)]
    if closed_hand(points, faces, wrist, axis, length)["closed"]:
        return "info", "closed, its fingers lie on each other: not counted, see its pictures"
    four, five = slanted_rows(points, faces, length)
    if five >= ROW_RUN:
        return "fail", f"{FINGERS + 1} side by side in {five} slanted cuts"
    if four >= ROW_RUN:
        return "pass", f"{FINGERS} side by side in {four} slanted cuts"
    return "look", "fewer at every slant too"


def fingers(figure: Figure, cuts: dict | None = None, closer: bool = False, raw_cuts: dict | None = None) -> Result:
    """Cross-sections across each hand from the knuckles to the tips, counted in pieces (CUTS: `finger_cuts` of
    FIGURE, counted already).

    A cut across the fingers of a hand built well shows four pieces (the thumb branches off
    nearer the wrist), in at least FINGER_CUTS_NEEDED of the cuts; five is a hand with a digit too
    many; three or fewer are fingers grown together into a mitten. With CLOSER (a finished figure's check) a hand with
    too few gets a `second_look`; the Hero chain's gate on a hand it just built open and flat stays the plain rule.
    With RAW_CUTS (`raw_finger_cuts`: the same cuts on the model it was finished from) a hand with a finger too many
    still fails, whatever its raw model shows, and says where it comes from (`raw_source`): a raw model drawn with six
    fingers is made anew, not passed on to a game. A hand with no finger too many that shows no more parts than its
    raw model anywhere, and no fewer, passes (a mitten-like glove made so); one with fewer keeps the rule above (the
    thinning may have joined fingers)."""
    cuts = finger_cuts(figure) if cuts is None else cuts
    limit = (f"{FINGERS} fingers per cut, in at least {FINGER_CUTS_NEEDED} of {FINGER_CUTS} cuts (more fails, fewer "
             "is a mitten)" + ("; a finger too many names where it comes from, any other hand that shows what its "
                               "raw model shows passes" if raw_cuts else ""))
    if not cuts:
        return Result("fingers", "info", "-", limit, "no hands found in the skeleton with skin weights: not counted")
    statuses, words, sources = [], [], {}
    for side, counted in cuts.items():
        status, text = hand_status(counted), _hand_text(side, counted)
        raw = (raw_cuts or {}).get(side)
        if raw and status == "fail":
            sources[side] = raw_source(counted, raw)
        elif raw and status != "pass":
            more, fewer = against_raw(counted, raw)
            text += f" (its raw model {max(raw, default=0)})"
            if not more and not fewer:
                status = "pass"
        if closer and status == "look":
            status, found = second_look(figure, side.capitalize())
            text = f"{side} hand {found}" if status != "look" else f"{text} ({found})"
        statuses.append(status)
        words.append(text)
    worst = next(s for s in ("fail", "look", "info", "pass") if s in statuses)
    text = ", ".join(words)
    if len(sources) == len(cuts) and len(set(sources.values())) == 1:
        text += "; the raw model " + next(iter(sources.values()))
    elif sources:
        text += "".join(f"; the raw model's {side} hand {found}" for side, found in sources.items())
    return Result("fingers", worst, text, limit,
                  f"most separate fingers in a cut across the hand: {text} (the thumb branches off nearer the "
                  "wrist, or stands apart from the fingers where its tip reaches among them, so a five-digit hand "
                  f"shows 4 here, in at least {FINGER_CUTS_NEEDED} cuts: in fewer the fingers barely part)")


# --- whole figure, hands, holes, colour ------------------------------------------------------

WHOLE_VIEWS = (("front", (0.0, 0.0, 1.0)), ("left side", (1.0, 0.0, 0.0)), ("back", (0.0, 0.0, -1.0)),
               ("right side", (-1.0, 0.0, 0.0)), ("game camera", (0.0, 0.75, 0.66)))


def whole_views(figure: Figure, size: int = 320) -> dict:
    p = figure.model.positions
    centre = (p.min(axis=0) + p.max(axis=0)) / 2
    half = 0.52 * float(np.ptp(p, axis=0).max())
    return {name: draw(figure, name, d, centre, half, size) for name, d in WHOLE_VIEWS}


def hand_views(figure: Figure, size: int = 240) -> dict:
    out = {}
    for side in ("Left", "Right"):
        found = hand(figure, side)
        if found is None:
            continue
        owned, wrist, axis, length = found
        centre = wrist + 0.5 * length * axis
        outward = np.array([1.0 if side == "Left" else -1.0, 0.0, 0.0])
        # the hand's own triangles alone: from inside the body stood in front of the palm (the other hand's back showed)
        # and from the tips the sleeve and the cape (the second reviewer of round 28 of the AssetFurnace Support notes)
        alone = owned[figure.model.faces].any(axis=1)
        for label, d in (("outside", outward), ("inside", -outward), ("front", FRONT), ("tips", -axis)):
            name = f"{side.lower()} hand {label}"
            out[name] = draw(figure, name, d, centre, 0.75 * length, size, only=alone)
    return out


def open_edges(figure: Figure) -> Result:
    _, f = _welded(figure.model)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    e = e[e[:, 0] != e[:, 1]]
    _, counts = np.unique(e, axis=0, return_counts=True)
    n = int((counts == 1).sum())
    return Result("open edges", "info", n, "-", f"{n} edge(s) with a face on one side only (a seam left open, or a "
                  "piece's rim); the holes-in-motion check says whether any shows")


def pose_holes(report) -> Result:
    """Holes in motion, from game_ready's own report beside the model (its pose check)."""
    if report is None or not Path(report).exists():
        return Result("holes in motion", "info", "-", "0", "no game_ready report beside the model: not checked")
    data = json.loads(Path(report).read_text(encoding="utf-8"))
    pose = data.get("pose_check") or {}
    if "hole_px_left" not in pose:
        return Result("holes in motion", "info", "-", "0", "the game_ready report has no pose check")
    left = int(pose["hole_px_left"])
    return Result("holes in motion", "fail" if left else "pass", left, "0 see-through pixels",
                  f"{left} see-through pixel(s) left in {pose.get('poses', '?')} poses "
                  f"({pose.get('hole_px', 0)} found, the rest repaired)")


def colour_against(before: Figure, figure: Figure, picture=None, same_look: bool = False) -> Result:
    """Where the figure's colour changed against the version before (colour_compare): a spot to look
    at, since a new part changes colour on purpose; a failure when SAME_LOOK says the new version
    should only have lost faults (a rebuild of an approved figure)."""
    if picture is not None:
        patches = cc.marked_picture(before.model, figure.model, Path(picture), ignore=figure.glow)
    else:
        patches = cc.compare(before.model, figure.model, ignore=figure.glow)
    status = ("fail" if same_look else "look") if patches else "pass"
    text = "; ".join(p.describe() for p in patches[:4]) or "no patch changed colour"
    if len(patches) > 4:
        text += f" (and {len(patches) - 4} more)"
    result = Result("colour against the version before", status, len(patches), "no patch", text)
    if patches and picture is not None:
        result.picture = str(picture)
    return result


# --- all of it ---------------------------------------------------------------------------------

LOOKS = ("dark strokes under the jaw", "jagged outline", "loose flakes")
WORSE = 1.5                # a hint this much bigger than in the version before fails ...
MARGIN = {"dark strokes under the jaw": 0.5, "jagged outline": 0.2, "loose flakes": 1}   # ... and by this much


def _worse(name: str, now, was) -> bool:
    return (isinstance(now, (int, float)) and isinstance(was, (int, float))
            and now > was * WORSE and now > was + MARGIN[name])


def against(results: list, was_all: dict) -> list:
    """The LOOKS among RESULTS judged against the version before alone (WAS_ALL: name -> its Result): "fail" when
    clearly worse, else "pass", whatever they say on their own. A Hero chain stage is dropped on these: a hint the
    figure had before the stage (spiky hair read as a jagged outline) is not the stage's fault."""
    out = []
    for r in results:
        was = was_all.get(r.name)
        if r.name not in LOOKS or was is None:
            continue
        bad = _worse(r.name, r.value, was.value)
        out.append(Result(r.name, "fail" if bad else "pass", r.value, r.limit,
                          r.message + (f"; worse than the version before ({was.value})" if bad
                                       else f"; the version before had {was.value}"), list(r.spots)))
    return out


# --- feet: a boot set as a straight shaft has lost its foot ----------------------------------------
TOE_DROP = 0.02            # a toe reaching this share of the height less far ahead of the ankle than before ...
TOE_LEAST = 0.02           # ... and now less than this ahead of it is a lost foot (the chain's boots: 0.039 -> -0.005)
FOOT_BAND = 0.03           # the foot: the lowest this share of the height
ANKLE_BAND = (0.08, 0.12)  # the ankle: this slice of the height


def _samples(model: cc.Model, n: int = 40000) -> np.ndarray:
    """N points spread over the surface by area (a fixed seed): a box's eight corners say nothing about a slice."""
    p, f = np.asarray(model.positions, float), np.asarray(model.faces)
    tri = p[f]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    if area.sum() <= 0:
        return p
    rng = np.random.default_rng(0)
    pick = rng.choice(len(f), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = tri[pick]
    return t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])


def toes(figure: Figure) -> dict:
    """{"left"/"right": how far the foot reaches ahead (+Z) of its ankle's front, as a share of the height}."""
    p = _samples(figure.model)
    y = p[:, 1]
    lo, h = float(y.min()), float(np.ptp(y))
    if h <= 0:
        return {}
    centre = float(np.median(p[y < lo + 0.10 * h, 0]))
    out = {}
    for side, mine in (("left", p[:, 0] > centre), ("right", p[:, 0] <= centre)):   # glTF: the figure's left is +X
        q = p[mine]
        foot = q[q[:, 1] < lo + FOOT_BAND * h]
        ankle = q[(q[:, 1] > lo + ANKLE_BAND[0] * h) & (q[:, 1] < lo + ANKLE_BAND[1] * h)]
        if len(foot) >= 10 and len(ankle) >= 10:
            out[side] = round(float((np.percentile(foot[:, 2], 98) - np.percentile(ankle[:, 2], 98)) / h), 4)
    return out


def feet(figure: Figure) -> Result:
    found = toes(figure)
    if not found:
        return Result("feet forward", "info", "-", "-", "no feet found near the floor")
    least = min(found.values())
    return Result("feet forward", "info", least, f"a lost foot: below {TOE_LEAST} when it had more",
                  "the toes reach " + ", ".join(f"{side} {v:.3f}" for side, v in found.items()) + " of the height ahead "
                  "of the ankle (a robe to the floor or a stilt: about 0; boots and shoes on 31 game figures 0.035-0.11)")


def feet_against(before: Figure, figure: Figure) -> Result:
    """Fails when a foot reaches clearly less far ahead than in the version before and hardly ahead at all: a boot
    stood on a sole made up below the drawn feet, whose foot the game-ready step then cut off (2026-11-24)."""
    now, was = toes(figure), toes(before)
    r = feet(figure)
    lost = [side for side in now if side in was and now[side] < was[side] - TOE_DROP and now[side] < TOE_LEAST]
    r.status = "fail" if lost else "pass"
    r.message += (f"; the {' and '.join(lost)} foot lost its toe (before: "
                  + ", ".join(f"{s} {was[s]:.3f}" for s in lost) + ")" if lost
                  else "; before: " + ", ".join(f"{s} {v:.3f}" for s, v in was.items()))
    return r


STAGE_LOOKS = {"head": "head", "boots": "feet"}   # what a Hero chain stage's game figure is judged on: its own region


SEE_THROUGH_SIZE = 400        # pixels over the figure's height for the see-through count
SEE_THROUGH_LIMIT = 20        # see-through pixels a change may add on one side before it fails
SEE_THROUGH_SIDES = {"front": 0.0, "back": 180.0, "left": 90.0, "right": -90.0}   # turn about the up axis


def see_through(model: cc.Model, size: int = SEE_THROUGH_SIZE) -> dict:
    """{side: pixels}: where the model, seen from the front, back, left and right as a game draws it (back faces
    culled), shows something but no surface facing the camera: holes one sees through. Seconds on a full shape
    model, where the game step's pose check takes minutes: the Hero face stage's cut went through skin_sorcerer_c's
    head and out of its back hair, 223 such pixels from behind in its own shape model, and the chain found it only in
    the game figure ten minutes later (rounds 27 and 28 of the AssetFurnace Support notes)."""
    from image_to_3dlab import hero_face as hf

    p = np.asarray(model.positions, dtype=np.float64)
    f = np.asarray(model.faces, dtype=np.int64)
    if not len(f):
        return dict.fromkeys(SEE_THROUGH_SIDES, 0)
    pixel = max(float(np.ptp(p[:, 1])), 1e-9) / size
    out = {}
    for side, degrees in SEE_THROUGH_SIDES.items():
        a = np.radians(degrees)
        turned = np.stack([p[:, 0] * np.cos(a) + p[:, 2] * np.sin(a), p[:, 1],
                           -p[:, 0] * np.sin(a) + p[:, 2] * np.cos(a)], axis=1)
        box = (turned[:, 0].min() - pixel, turned[:, 0].max() + pixel, p[:, 1].min() - pixel, p[:, 1].max() + pixel)
        toward = hf.face_normals(turned, f)[:, 2] > 0
        shown = np.isfinite(hf.depth_map(turned, f, box, pixel)[0])
        drawn = np.isfinite(hf.depth_map(turned, f[toward], box, pixel)[0])
        out[side] = int((shown & ~drawn).sum())
    return out


def see_through_against(before: cc.Model, model: cc.Model, size: int = SEE_THROUGH_SIZE,
                        limit: int = SEE_THROUGH_LIMIT) -> Result:
    """`see_through` of MODEL against BEFORE (the same figure before a change): fails where one side shows more than
    LIMIT pixels more."""
    was, now = see_through(before, size), see_through(model, size)
    grown = {side: now[side] - was[side] for side in now if now[side] - was[side] > limit}
    counts = ", ".join(f"{side} {was[side]} -> {now[side]}" for side in now)
    if grown:
        worst = max(grown, key=grown.get)
        return Result("see-through", "fail", now, f"at most {limit} new pixels a side",
                      f"one sees through it from the {worst} where one did not before ({counts} pixels at "
                      f"{size} over the height)")
    return Result("see-through", "pass", now, f"at most {limit} new pixels a side",
                  f"no new see-through ({counts} pixels at {size} over the height)")


def stage_against(stage: str, before_path, path, size: int = 320) -> list:
    """A Hero chain STAGE's game figure at PATH against the one before the stage, on the stage's own region alone: the
    head's LOOKS that got clearly worse (`against`), or the feet (`feet_against`); each "pass" or "fail". Looks
    elsewhere are left out: two game-ready runs of the same head drew 2.06 and 0.0 dark strokes under the jaw, so a
    boots stage judged on the jaw was dropped by chance (skin_sorcerer_c, 2026-11-24). The head is also judged on
    the face seam and the light on the shape as the final check judges them (`face_seam`, `light_on_shape`): the
    Arkan-Duellant's head builds passed the stage and failed those two at the end (2026-12-03)."""
    region = STAGE_LOOKS.get(stage)
    if region is None:
        return []
    figure, old = read_figure(Path(path)), read_figure(Path(before_path))
    if region == "feet":
        return [feet_against(old, figure)]
    head, old_head = heads(figure, old)
    now = _head_checks(figure, head, head_views(figure, head, size))
    was = {r.name: r for r in _head_checks(old, old_head, head_views(old, old_head, size))}
    return against(now, was) + [face_seam(figure, head, size), light_on_shape(figure, head, old, size)]


@dataclass
class Checked:
    path: Path
    results: list
    views: dict                              # group name -> {view name: View}
    pictures: dict = field(default_factory=dict)   # more pictures for the report: file name's end -> (words, picture)
    figure: Figure | None = None             # what was checked, and where its head was found
    head: Head | None = None

    @property
    def failed(self) -> bool:
        return any(r.status == "fail" for r in self.results)


def check(path, before=None, report=None, size: int = 320, colour_picture=None, same_look: bool = False,
          raw: cc.Model | None = None) -> Checked:
    """Every check on the game figure at PATH. BEFORE is the version it replaces (optional);
    REPORT is game_ready's report (looked for beside the model when not given); SAME_LOOK says the
    new version should look like BEFORE except for faults it lost, so a colour change fails. RAW is the model it was
    finished from (optional): a hand counts against it (`raw_finger_cuts`)."""
    path = Path(path)
    if report is None:
        guess = path.with_name(path.stem + ".report.json")
        report = guess if guess.exists() else None
    figure = read_figure(path)
    old = read_figure(Path(before)) if before is not None else None
    head, old_head = heads(figure, old) if old is not None else (find_head(figure), None)
    views = head_views(figure, head, size)
    results = [fingers(figure, closer=True, raw_cuts=raw_finger_cuts(figure, raw) if raw is not None else None)]
    results += _head_checks(figure, head, views)
    from . import motion_check

    moved = motion_check.motion(figure)
    results += [face_seam(figure, head, size), light_on_shape(figure, head, old, size), open_edges(figure),
                pose_holes(report), moved.result()]
    if old is not None:
        was_all = {r.name: r for r in _head_checks(old, old_head, head_views(old, old_head, size))}
        results.append(feet_against(old, figure))
        for r in results:
            was = was_all.get(r.name)
            if r.name not in LOOKS or was is None or not isinstance(r.value, (int, float)) \
                    or not isinstance(was.value, (int, float)):
                continue
            if _worse(r.name, r.value, was.value):
                r.status = "fail"
                r.message += f"; worse than the version before ({was.value})"
            else:
                r.message += f"; the version before had {was.value}"
        results.append(colour_against(old, figure, colour_picture, same_look))
    else:
        results.append(feet(figure))
    lit = lit_views(figure, head, size)
    return Checked(path, results, {"head": views, "head close": close_head_views(figure, head, size),
                                   "head lit": lit, "head unlit": {name: unlit(v) for name, v in lit.items()},
                                   "whole": whole_views(figure, size),
                                   "hands": hand_views(figure)},
                   {} if moved.moved is None else
                   {"motion": (f"in motion, its worst pose ({moved.pose})", motion_check.worst_picture(figure, moved))},
                   figure, head)


def _head_checks(figure: Figure, head: Head, views: dict) -> list:
    skin = skin_colour(views["front"], head)
    out = []
    if skin is None:
        out.append(Result("skin", "info", "-", "-", "no skin found on the lower face (a mask or a helmet): the jaw "
                          "and neck checks are skipped"))
    else:
        out += [neck_ring(views, skin, head), dark_marks(views, skin, head, face_front(figure, head))]
    out += [jagged_outline(views, head), flakes(figure, views)]
    return out


# --- the report --------------------------------------------------------------------------------

STATUS_COLOURS = {"pass": "#3fa34d", "fail": "#e04848", "look": "#e0951a", "info": "#8090a0"}
STATUS_WORDS = {"pass": "passed", "fail": "FAILED", "look": "look here", "info": "info"}


def sheet(views: dict, spots: list, columns: int = 5) -> Image.Image:
    """The views side by side, lit from the camera, each spot circled in red."""
    tiles = []
    for name, v in views.items():
        img = Image.fromarray((np.clip(v.lit, 0, 1) * 255).astype(np.uint8))
        pen = ImageDraw.Draw(img)
        for view, (x0, y0, x1, y1) in spots:
            if view == name:
                pen.ellipse((x0 - 7, y0 - 7, x1 + 7, y1 + 7), outline=(255, 40, 40), width=2)
        pen.text((5, 4), name, fill=(255, 240, 120))
        tiles.append(img)
    if not tiles:
        return Image.new("RGB", (8, 8))
    w, h = tiles[0].size
    rows = (len(tiles) + columns - 1) // columns
    out = Image.new("RGB", (min(columns, len(tiles)) * w, rows * h), (18, 18, 20))
    for i, tile in enumerate(tiles):
        out.paste(tile, ((i % columns) * w, (i // columns) * h))
    return out


def write_report(checked: list, out, title: str = "Figure check", preface: str = "", extra: dict | None = None) -> Path:
    """An HTML page (and report.json) for one or more checked figures, side by side. PREFACE (HTML) goes above the
    figures' table (the Hero chain's stages); EXTRA joins report.json under "extra"."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = [c.path.stem for c in checked]
    rows = []
    for c in checked:
        rows += [r.name for r in c.results if r.name not in rows]
    table = ["<table><tr><th>check</th>" + "".join(f"<th>{html.escape(n)}</th>" for n in names) + "</tr>"]
    for row in rows:
        cells = []
        for c in checked:
            r = next((x for x in c.results if x.name == row), None)
            cells.append("<td></td>" if r is None else
                         f"<td title='{html.escape(r.message)}'><b style='color:{STATUS_COLOURS[r.status]}'>"
                         f"{STATUS_WORDS[r.status]}</b><br><small>{html.escape(str(r.value))}</small></td>")
        table.append(f"<tr><th>{html.escape(row)}</th>{''.join(cells)}</tr>")
    table.append("</table>")
    parts = []
    for c in checked:
        verdict = "fail" if c.failed else "pass"
        parts.append(f"<h2>{html.escape(c.path.stem)}: <span style='color:{STATUS_COLOURS[verdict]}'>"
                     f"{STATUS_WORDS[verdict]}</span></h2><ul>")
        for r in c.results:
            parts.append(f"<li><b style='color:{STATUS_COLOURS[r.status]}'>{STATUS_WORDS[r.status]}</b> "
                         f"{html.escape(r.name)}: {html.escape(r.message)} <small>(limit: {html.escape(r.limit)})"
                         "</small></li>")
        parts.append("</ul>")
        spots = [s for r in c.results for s in r.spots]
        for group, views in c.views.items():
            if not views:
                continue
            file = f"{c.path.stem}_{group.replace(' ', '_')}.jpg"
            sheet(views, spots if group in ("head", "head lit") else []).save(out / file, quality=90)
            parts.append(f"<p>{group}</p><img src='{file}'>")
        for end, (words, picture) in c.pictures.items():
            file = f"{c.path.stem}_{end}.jpg"
            picture.save(out / file, quality=90)
            parts.append(f"<p>{html.escape(words)}</p><img src='{file}'>")
        for r in c.results:
            if r.picture:
                parts.append(f"<p>{html.escape(r.name)} (old | new | changed in red)</p>"
                             f"<img src='{html.escape(Path(r.picture).name)}'>")
    page = ("<!doctype html><meta charset='utf-8'><title>" + html.escape(title) + "</title><style>"
            "body{background:#141416;color:#e8e8ea;font:14px system-ui;margin:16px}table{border-collapse:collapse}"
            "td,th{border:1px solid #333;padding:4px 8px;text-align:left;vertical-align:top}img{max-width:100%;"
            "display:block;margin:4px 0 14px}small{color:#aab}</style><h1>" + html.escape(title) + "</h1>"
            "<p>passed and FAILED are verdicts; <b style='color:#e0951a'>look here</b> points at a spot a measure "
            "cannot judge alone (circled in red); info is for the record. Hover a cell for its words.</p>"
            + preface + "".join(table) + "".join(parts))
    (out / "index.html").write_text(page, encoding="utf-8")
    report = {c.path.stem: {"failed": c.failed, "results": [r.as_dict() for r in c.results]} for c in checked}
    if extra is not None:
        report["extra"] = extra
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return out / "index.html"
