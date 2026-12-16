"""A finished figure posed, and the skin found that tears when it moves.

An auto-rig can give patches of a hanging fist to the thigh's bone. At rest nothing shows; as soon as the arm rises the
patches stay at the hip and drag long grey spikes between the two (a game's player saw them, no check did). So the
figure is put into the poses a game uses (run, dodge, fall, reach, a stride, a crouch, arms up ...) by its own skin
weights, and every edge of the surface is measured in each.

Skin stretches on purpose too: at a shoulder, between the legs of a long coat, along a cape from shoulder to leg. What
sets a spike apart, measured on nine figures before and after the repair and on 24 more finished ones (see
`tests/test_motion_check.py`): its two ends are pulled by bones far apart in the skeleton (`figure_tidy.FAR_HOPS`), it
grows to a multiple of its own length, and it comes in numbers. A cape's edges are pulled apart as far, but they were
long before, and only a handful reach `TIMES` their length. Skin that tears between near bones is not judged: there a
robe does on purpose what a fault would do.

Plain numpy, drawn by `figure_check.draw`: no Blender, no graphics card.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

from . import figure_check as fc
from .figure_tidy import FAR_HOPS, _hops, _weld, posed

# (Unity bone, world axis, degrees) as `game_ready.py` poses the figure in Blender, whose X is glTF's X, Y is -Z and
# Z is Y. The same poses: the holes in motion and the torn skin are looked for in one set of moves.
POSES = {
    "run": [("Spine", "X", 15), ("LeftUpperLeg", "X", -50), ("LeftLowerLeg", "X", 70), ("RightUpperLeg", "X", 35),
            ("RightLowerLeg", "X", 40), ("LeftUpperArm", "X", 40), ("LeftLowerArm", "X", -60),
            ("RightUpperArm", "X", -50), ("RightLowerArm", "X", -70)],
    "dodge": [("Spine", "X", 35), ("LeftUpperLeg", "X", -85), ("LeftLowerLeg", "X", 110), ("RightUpperLeg", "X", -70),
              ("RightLowerLeg", "X", 120), ("LeftUpperArm", "X", -70), ("RightUpperArm", "X", -70),
              ("LeftLowerArm", "X", -50), ("RightLowerArm", "X", -50)],
    "fall": [("Spine", "X", -30), ("LeftUpperArm", "Y", -110), ("RightUpperArm", "Y", 110), ("LeftUpperLeg", "X", -35),
             ("RightUpperLeg", "Y", 25), ("Head", "X", -25)],
    "reach": [("UpperChest", "Z", 35), ("LeftUpperArm", "X", -95), ("RightUpperArm", "X", -95),
              ("LeftUpperLeg", "Y", -25), ("RightUpperLeg", "Y", 25), ("LeftLowerLeg", "X", 20)],
    "stride": [("Spine", "X", 10), ("LeftUpperLeg", "X", -60), ("LeftLowerLeg", "X", 60), ("RightUpperLeg", "X", 45),
               ("RightLowerLeg", "X", 30)],
    "crouch": [("Spine", "X", 30), ("LeftUpperLeg", "X", -100), ("RightUpperLeg", "X", -100),
               ("LeftLowerLeg", "X", 125), ("RightLowerLeg", "X", 125)],
    "straddle": [("LeftUpperLeg", "Y", -40), ("RightUpperLeg", "Y", 40), ("LeftUpperArm", "X", -40),
                 ("RightUpperArm", "X", 40)],
    "arms up": [("LeftUpperArm", "Y", -130), ("RightUpperArm", "Y", 130), ("Spine", "X", -15)],
    "twist": [("UpperChest", "Z", -40), ("Spine", "Z", -15), ("LeftUpperLeg", "X", 35), ("RightUpperLeg", "X", -40),
              ("RightLowerLeg", "X", 50)],
}
AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 0.0, -1.0), "Z": (0.0, 1.0, 0.0)}
PERSON = 1.8                # metres: lengths are judged as on a person this tall, whatever the figure's size
LONGER = 0.12               # metres an edge grows by, at that size, to be a spike ...
TIMES = 6.0                 # ... to at least this many times its own length
SPIKES_LOOK = 6             # so many of them are worth a look: a hero's one claw tip dragged 10, the cape that joins
                            # shoulder and leg on purpose shows 3, every other finished figure 0 to 3
SPIKES_FAIL = 20            # ... and from here the skin is broken: 39 and 562 edges on two heroes before the repair
LONG_LOOK = 0.30            # one far edge growing this much is seen whatever its number (the finished figures' most: 0.23)
LONG_TIMES = 4.0
SHORTEST = 0.003            # metres: a shorter edge counts as this long, or a crumb's edge would grow without end
DIRECTIONS = [(np.sin(a), 0.15, np.cos(a)) for a in np.radians(np.arange(0, 360, 45))]


@dataclass
class Motion:
    """What posing a figure showed."""
    status: str                              # pass, look, fail, or info (no person's skeleton: not posed)
    words: str
    edges: int = 0                           # spikes over all poses
    longest: float = 0.0                     # cm the longest one grows by, on the figure's own size
    pose: str = ""                           # the pose it is worst in
    places: list = field(default_factory=list)      # [{"between": "right hand and right upper leg", "edges", "cm"}]
    marked: np.ndarray | None = None         # (F,) the triangles with a spike in that pose
    moved: np.ndarray | None = None          # (V, 3) the figure in that pose

    def result(self) -> fc.Result:
        return fc.Result("skin in motion", self.status, self.edges if self.status != "info" else "-",
                         f"fewer than {SPIKES_LOOK} edges drawn out to {TIMES:g} times their length between far bones",
                         self.words)


def bone_words(name: str) -> str:
    """A Unity bone's name as a person says it: LeftUpperLeg -> left upper leg, a finger or a toe its hand or foot."""
    side = next((s for s in ("Left", "Right") if name.startswith(s)), "")
    part = name[len(side):]
    for whole, pieces in (("hand", ("Thumb", "Index", "Middle", "Ring", "Little", "Hand")), ("foot", ("Toe", "Foot"))):
        if part.startswith(pieces):
            part = whole
    part = {"UpperArm": "upper arm", "LowerArm": "forearm", "UpperLeg": "thigh", "LowerLeg": "shin",
            "UpperChest": "chest", "Spine": "belly"}.get(part, part.lower())
    return f"{side.lower()} {part}".strip()


def turns(moves: list) -> dict:
    """{bone: 3x3 rotation} of one of POSES."""
    from scipy.spatial.transform import Rotation

    return {bone: Rotation.from_rotvec(np.radians(degrees) * np.array(AXES[axis])).as_matrix()
            for bone, axis, degrees in moves}


def motion(figure: fc.Figure, poses: dict | None = None) -> Motion:
    """FIGURE in every one of POSES, and where its skin is drawn out into spikes."""
    poses = POSES if poses is None else poses
    names = figure.names
    needed = {"Hips", "LeftUpperLeg", "RightUpperLeg", "LeftUpperArm", "RightUpperArm"}
    if figure.weights is None or not figure.parents or not needed <= set(names):
        return Motion("info", "no person's skeleton with a game's bone names: not posed")
    points, places = figure.model.positions, np.array([figure.joints[n] for n in names])
    size = PERSON / max(figure.height, 1e-9)
    group, first = _weld(points, 1e-5 * max(figure.height, 1e-9))
    faces, weights = group[figure.model.faces], figure.weights[first]
    corner = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges, back = np.unique(np.sort(corner, axis=1), axis=0, return_inverse=True)
    a, b = edges.T
    apart = weights[a] - weights[b]                              # the bones that pull an edge's two ends their own way
    one, other = apart.argmax(1), (-apart).argmax(1)
    far = (_hops(figure.parents, names)[one, other] >= FAR_HOPS) & (a != b)
    rest = np.linalg.norm(points[first][a] - points[first][b], axis=1) * size
    most, spiked, worst, shown = np.zeros(len(edges)), np.zeros(len(edges), bool), None, np.zeros(len(edges), bool)
    for name, moves in poses.items():
        moved = posed(points, figure.weights, names, places, figure.parents,
                      {k: v for k, v in turns(moves).items() if k in names})
        at = moved[first]
        grown = np.where(far, np.linalg.norm(at[a] - at[b], axis=1) * size - rest, 0.0)
        times = (grown + rest) / np.maximum(rest, SHORTEST)
        here = (grown >= LONGER) & (times >= TIMES) | (grown >= LONG_LOOK) & (times >= LONG_TIMES)
        spiked |= here
        most = np.maximum(most, np.where(times >= LONG_TIMES, grown, 0.0))
        score = (float(grown[here].sum()), float(grown.max(initial=0.0)))
        if worst is None or score > worst[0]:
            worst, shown = (score, name, moved), here
    count = int(spiked.sum())
    longest = float(most.max(initial=0.0))
    pairs: dict[tuple, list] = {}
    for k in np.flatnonzero(spiked):
        pair = tuple(sorted({bone_words(names[one[k]]), bone_words(names[other[k]])}))
        pairs.setdefault(pair, []).append(most[k] / size * 100)
    places_ = [{"between": " and ".join(pair), "edges": len(v), "cm": round(max(v))}
               for pair, v in sorted(pairs.items(), key=lambda item: -sum(item[1]))]
    status = "fail" if count >= SPIKES_FAIL else "look" if count >= SPIKES_LOOK or longest >= LONG_LOOK else "pass"
    if status == "pass":
        words = f"no spikes in {len(poses)} poses" + (
            f" ({count} edges between far bones drawn out long, as a cape's are)" if count else "")
    else:
        most = places_[0]["edges"]                                # a pair with a trace of the first one's is left out
        listed = " and between ".join(f"the {p['between']} (up to {p['cm']} cm)" for p in places_[:3]
                                      if p["edges"] >= 0.1 * most)
        words = f"when it moves, skin is drawn into spikes between {listed}; worst in the pose \"{worst[1]}\""
    marked = shown[back.ravel()].reshape(3, -1).any(0)
    return Motion(status, words, count, round(longest / size * 100, 1), worst[1], places_, marked, worst[2])


def worst_picture(figure: fc.Figure, found: Motion, size: int = 480) -> Image.Image:
    """The figure in its worst pose, from the side that shows the spikes best (the front where there are none), the
    spikes boxed in red."""
    moved = figure if found.moved is None else fc.Figure(
        fc.cc.Model(found.moved, figure.model.uvs, figure.model.faces, figure.model.part, figure.model.textures),
        figure.joints, figure.names, None)
    p = moved.model.positions[np.unique(moved.model.faces)]
    centre, half = (p.min(0) + p.max(0)) / 2, 0.52 * float(np.ptp(p, axis=0).max())
    marked = found.marked if found.status in ("look", "fail") and found.marked is not None else None
    view = None
    if marked is not None and marked.any():
        seen = []
        for direction in DIRECTIONS:
            small = fc.draw(moved, found.pose, direction, centre, half, 160)
            seen.append(int(marked[small.face[small.covered]].sum()))
        view = fc.draw(moved, found.pose, DIRECTIONS[int(np.argmax(seen))], centre, half, size)
    if view is None:
        view = fc.draw(moved, found.pose, DIRECTIONS[0], centre, half, size)
    picture = Image.fromarray((np.clip(view.lit, 0, 1) * 255).astype(np.uint8))
    if marked is not None:
        hit = np.zeros((size, size), bool)
        hit[view.covered] = marked[view.face[view.covered]]
        rows, cols = np.nonzero(hit)
        if len(rows):
            ImageDraw.Draw(picture).rectangle((cols.min() - 5, rows.min() - 5, cols.max() + 5, rows.max() + 5),
                                              outline=(255, 50, 50), width=3)
    return picture
