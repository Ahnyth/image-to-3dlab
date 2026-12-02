"""Where a figure's hair is in its front picture, read from the picture alone (no model, no download).

Three later steps want to know which pixels of the input picture are hair: the game step's hair switch (glow
the hair, not the cloth of the hair's colour), the Hero chain's face seam (keep a fringe or a lock off the new
face) and the glow rules. Colour alone cannot say it: a figure's hair often has the exact colour of a collar
lining or a hat band that touches it, and on the Daemonenhexer (ArcherSoul's `skin_sorcerer_c`) a red rule lit
48 % of the figure (round 32 of the AssetFurnace Support notes).

What does tell hair from cloth is *where* it is and *how it is joined to the head*. The map is read in steps:

1. the figure: the picture's alpha, else everything not joined to the picture's border by background colour;
2. the face: the biggest patch of skin colour in the figure's top third, near its middle (or a box the caller
   knows, such as a rig's head joint projected into the picture);
3. the sure hair: what is not skin just above and beside the face's upper half (a fringe, side locks, the hair
   under a brim), the part the Hero chain reads already; from it a colour model of *this* figure's hair;
4. the race: the hair grows from the sure hair through pixels of about its colour; the rest grows from the face's
   skin, the body below the chin and the wide patches far from the hair's colour (a hat, a collar; a highlight on a
   lock is too thin to count). Every step costs its length plus the colour edge it crosses (squared), so a lock is
   walked along cheaply while a same-coloured collar behind an outline is reached sooner from the coat it belongs
   to (geodesic distances, Dijkstra on the pixel grid); each pixel belongs to whichever side reaches it first;
5. the confidence: won by the hair, near in the growth and close in colour is hair; small holes in the hair
   (highlights) are filled, specks not joined to the head dropped.

Measured on four hand-painted reference figures (round 33 of the AssetFurnace Support notes): it keeps the hair's
same-coloured cloth dark (under 3 % of it lit), finds one-tone hair well and falls short on two-tone glossy hair (it
keeps one tone) and on ornaments of the hair's colour joined to it (feathers). A strand-texture cue did not help on
these painted pictures: their hair is smooth clumps, and feathers carry more fine detail than the hair.

`hair_map(picture)` returns a `HairMap` (a soft confidence 0..1 per pixel, its mask at 0.5, the face box used,
the figure mask and notes on what was guessed). `score` measures a mask against a hand-made reference.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

# --- the figure -------------------------------------------------------------------------------------------------
BACKGROUND_DELTA = 7.0     # CIE76 delta E from the background's colour in that row that still counts as background
BACKGROUND_CHROMA = 12.0   # ... and the background is greyish: a generator's studio backdrop, never a strong colour
BORDER = 6                 # pixels at each side of the picture that give the background's colour per row

# --- the face -------------------------------------------------------------------------------------------------
SKIN_HUE = (8.0, 100.0)    # Lab hue angle (degrees) of skin: orange to yellow, a little pink; also pale and grey skin
SKIN_CHROMA = (4.0, 36.0)  # ... with this chroma: a red coat (chroma 45) or a grey backdrop (under 4) is not skin
SKIN_LIGHT = 38.0          # ... lighter than this L*
FACE_TOP_SHARE = 0.4       # the face lies in this top share of the figure's height
SKIN_TURN = 22.0           # the face's skin, lit or shaded, is within this many degrees of its hue (a*, b*) ...
SKIN_KEEP = 0.45           # ... and keeps at least this share of its chroma and lightness

# --- the sure hair --------------------------------------------------------------------------------------------
SEED_GAP = 2               # the sure hair starts this many pixels outside the face (its edge blends skin and hair) ...
SEED_RING = 0.12           # ... and ends this share of the face's size outside it ...
SEED_ROWS = 0.55           # ... at the rows down to this share of the face's height (the upper face: chin and
                           # neck are where collars are)
MAIN_APART = 12.0          # the seeds' two colour groups this far apart (delta E): the bigger is the hair's
                           # (`main_colour`); nearer, all seeds are
SEED_TRIM = 0.5            # the colour model keeps this share of the seeds nearest their centre (an earring, a
                           # brim's edge and the face's own shadow drop out)
MIN_SPREAD = 3.0           # the colour model's least spread per Lab axis: flat-coloured hair is still a little noisy

# --- the growth -----------------------------------------------------------------------------------------------
SEED_LIMIT = 2.5           # the growth starts from the sure hair within this (Mahalanobis) of the hair's colour
COLOUR_LIMIT = 3.5         # a pixel further than this from the hair's colour is never hair ...
FAR_COLOUR = 6.0           # ... and one further than this starts the other side's growth ...
FAR_WIDTH = 0.05           # ... where it is this share of the face's size wide (a highlight on a lock is thinner) ...
FAR_AREA = 0.1             # ... and covers this share of the face's size squared (a hat, a collar; not a highlight)
BODY_BELOW = 1.0           # the figure this many face sizes below the face's box is body, never hair
CROSS_LIMIT = 4.0          # the hair's growth crosses pixels up to this far from its colour (a hair tie, a highlight)
COLOUR_COST = 2.0          # the hair's growth: a step's length counts 1 plus this per unit of colour distance past
                           # SEED_LIMIT
EDGE_COST = 0.15           # a step costs its length plus this per unit of delta E between the two pixels ...
EDGE_POWER = 2.0           # ... raised to this power: a sharp outline is a wall, a soft shading is not
SKIN_CLAIM = 1.0           # the face's skin races for the pixels further than this from the hair's colour: the hair's
                           # own colour beside the face is the hair's, however near the skin
LEAD = 0.15                # the hair wins a pixel fully when it reaches it this many face sizes before the rest
REACH = 2.6                # the growth stops at this many face sizes of geodesic distance
WINDOW = 3.2               # and looks no further than this many face sizes from the face's centre
HOLE_SHARE = 0.06          # holes in the hair up to this share of the face's area are hair (highlights)
SPECK_SHARE = 0.01         # pieces of hair smaller than this share of the face's area that are not joined: dropped
SMOOTH = 1.0               # the picture is softened by this sigma (pixels) first: JPEG blocks are no edges


@dataclass
class HairMap:
    confidence: np.ndarray            # float32 (H, W), 0..1
    face: tuple[int, int, int, int]   # x0, y0, x1, y1 of the face used (pixels)
    figure: np.ndarray                # bool (H, W): the figure (the cut-out)
    notes: list[str] = field(default_factory=list)

    @property
    def mask(self) -> np.ndarray:
        return self.confidence >= 0.5


# --- colour ---------------------------------------------------------------------------------------------------
_SRGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                         [0.2126729, 0.7151522, 0.0721750],
                         [0.0193339, 0.1191920, 0.9503041]])
_WHITE = np.array([0.95047, 1.0, 1.08883])


def to_lab(rgb: np.ndarray) -> np.ndarray:
    """CIE L*a*b* (D65) of sRGB 0-255, any leading shape."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ _SRGB_TO_XYZ.T / _WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def read_picture(path) -> tuple[np.ndarray, np.ndarray | None]:
    """(rgb uint8 (H, W, 3), alpha uint8 (H, W) or None) of a picture file."""
    image = Image.open(path)
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = np.asarray(image.convert("RGBA"))
        alpha = rgba[..., 3]
        return rgba[..., :3].copy(), (alpha if alpha.min() < 250 else None)
    return np.asarray(image.convert("RGB")).copy(), None


# --- the figure -----------------------------------------------------------------------------------------------
def figure_mask(lab: np.ndarray, alpha: np.ndarray | None = None) -> np.ndarray:
    """The figure: ALPHA over 127 when given; else every pixel not joined to the picture's border through pixels
    of the background's colour (the median of the BORDER outer columns in that row, greyish)."""
    if alpha is not None:
        return np.asarray(alpha) > 127
    w = lab.shape[1]
    sides = np.concatenate([lab[:, :BORDER], lab[:, w - BORDER:]], axis=1)
    row = ndimage.median_filter(np.median(sides, axis=1), size=(9, 1), mode="nearest")
    near = np.linalg.norm(lab - row[:, None, :], axis=-1) < BACKGROUND_DELTA
    near &= np.hypot(lab[..., 1], lab[..., 2]) < BACKGROUND_CHROMA
    label, _ = ndimage.label(near)
    edge = np.unique(np.concatenate([label[0], label[-1], label[:, 0], label[:, -1]]))
    background = np.isin(label, edge[edge > 0])
    figure = ~background
    figure = ndimage.binary_opening(figure, iterations=1)
    label, count = ndimage.label(figure)
    if count > 1:
        sizes = ndimage.sum(figure, label, range(1, count + 1))
        figure = np.isin(label, 1 + np.nonzero(sizes >= 0.02 * sizes.max())[0])
    return figure


# --- the face -------------------------------------------------------------------------------------------------
def skin_like(lab: np.ndarray) -> np.ndarray:
    """Pixels of a skin colour (any figure's): light, of a warm or pale hue, neither grey nor a strong colour."""
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    return ((lab[..., 0] > SKIN_LIGHT) & (hue > SKIN_HUE[0]) & (hue < SKIN_HUE[1])
            & (chroma > SKIN_CHROMA[0]) & (chroma < SKIN_CHROMA[1]))


def find_face(lab: np.ndarray, figure: np.ndarray) -> tuple[int, int, int, int] | None:
    """The face's box (x0, y0, x1, y1): of the skin patches in the figure's top FACE_TOP_SHARE, the one with the
    most skin weighted by its nearness to the figure's middle column. None when there is no skin there."""
    rows = np.nonzero(figure.any(axis=1))[0]
    cols = np.nonzero(figure.any(axis=0))[0]
    if not len(rows):
        return None
    top, bottom = rows[0], rows[-1]
    middle, span = (cols[0] + cols[-1]) / 2, max(cols[-1] - cols[0], 1)
    skin = skin_like(lab) & figure
    skin[int(top + FACE_TOP_SHARE * (bottom - top)):] = False
    skin = ndimage.binary_opening(skin, iterations=2)       # the light blend along a dark part's edge is no face
    skin = ndimage.binary_closing(skin, iterations=2)
    label, count = ndimage.label(skin)
    if not count:
        return None
    best, best_score = None, 0.0
    for k, sl in enumerate(ndimage.find_objects(label), start=1):
        area = float((label[sl] == k).sum())
        centre = (sl[1].start + sl[1].stop) / 2
        score = area * max(0.0, 1.0 - abs(centre - middle) / (0.5 * span))
        if score > best_score:
            best, best_score = sl, score
    if best is None:
        return None
    return best[1].start, best[0].start, best[1].stop, best[0].stop


def face_skin(lab: np.ndarray, box: tuple[int, int, int, int], figure: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the face's skin colour in Lab, the figure's pixels of that skin, lit or shaded: `skin_of`)."""
    x0, y0, x1, y1 = box
    inner = np.zeros(figure.shape, bool)
    inner[y0 + (y1 - y0) // 3:y1 - (y1 - y0) // 6, x0 + (x1 - x0) // 5:x1 - (x1 - x0) // 5] = True
    inner &= figure & skin_like(lab)
    if inner.sum() < 20:
        inner = np.zeros(figure.shape, bool)
        inner[y0:y1, x0:x1] = True
        inner &= figure
    centre = np.median(lab[inner], axis=0)
    for _ in range(4):          # settle on the main cluster: brows, lips and shadows drop out
        near = inner & (np.linalg.norm(lab - centre, axis=-1) < 10)
        if near.sum() < 20:
            break
        centre = np.median(lab[near], axis=0)
    return centre, figure & skin_of(lab, centre)


def skin_of(lab: np.ndarray, tone: np.ndarray) -> np.ndarray:
    """Where LAB is the skin of TONE, lit or shaded: within SKIN_TURN degrees of its hue, at least SKIN_KEEP of its
    chroma and of its lightness (a shadow keeps the hue; black, grey and a cloth of another hue do not)."""
    turn = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]) - np.arctan2(tone[2], tone[1]))
    turn = np.abs((turn + 180) % 360 - 180)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    tone_chroma = float(np.hypot(tone[1], tone[2]))
    return ((turn < SKIN_TURN) & (chroma > SKIN_KEEP * tone_chroma) & (lab[..., 0] > SKIN_KEEP * tone[0])
            & (chroma < max(SKIN_CHROMA[1], 1.6 * tone_chroma)))


# --- the hair -------------------------------------------------------------------------------------------------
def main_colour(samples: np.ndarray, rounds: int = 8) -> np.ndarray:
    """Of Lab SAMPLES, those of their main colour: of two colour groups (k-means) at least MAIN_APART apart, the
    bigger. Beside a face the sure hair is mixed with a brim's underside, a metal cheek guard or a glowing eye's
    halo; most of it is hair. (Hair of two tones, black with red highlights, then keeps one tone only.)"""
    if len(samples) < 40:
        return samples
    light = samples[:, 0]
    centres = np.stack([samples[light <= np.median(light)].mean(axis=0), samples[light > np.median(light)].mean(axis=0)])
    for _ in range(rounds):
        group = np.argmin(np.linalg.norm(samples[:, None, :] - centres[None], axis=-1), axis=1)
        if np.bincount(group, minlength=2).min() == 0:
            return samples
        centres = np.stack([samples[group == k].mean(axis=0) for k in range(2)])
    if np.linalg.norm(centres[0] - centres[1]) < MAIN_APART:
        return samples
    main = int(np.argmax(np.bincount(group, minlength=2)))
    return samples[group == main]


def colour_model(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(mean, inverse covariance) of Lab SAMPLES, from the SEED_TRIM share nearest their median."""
    centre = np.median(samples, axis=0)
    spread = np.maximum(np.median(np.abs(samples - centre), axis=0) * 1.4826, MIN_SPREAD)
    for _ in range(3):
        d = np.linalg.norm((samples - centre) / spread, axis=1)
        keep = samples[d <= np.quantile(d, SEED_TRIM)]
        centre = keep.mean(axis=0)
        cov = np.cov(keep.T) + np.diag(np.full(3, MIN_SPREAD ** 2))
        spread = np.sqrt(np.diag(cov))
    return centre, np.linalg.inv(cov)


def colour_distance(lab: np.ndarray, model: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    centre, inverse = model
    d = lab - centre
    return np.sqrt(np.einsum("...i,ij,...j->...", d, inverse, d).clip(min=0))


def seeds(span: np.ndarray, skin: np.ndarray, figure: np.ndarray, box, size: float) -> np.ndarray:
    """The sure hair: figure pixels that are not skin, from SEED_GAP pixels to SEED_RING of the face's size outside
    the face's SPAN (`face_span`: eyes and brows are inside it), at the face's upper rows (down to SEED_ROWS of the
    box's height)."""
    _, y0, _, y1 = box
    ring = ndimage.binary_dilation(span, iterations=max(SEED_GAP + 2, int(round(SEED_RING * size))))
    ring &= ~ndimage.binary_dilation(span, iterations=SEED_GAP)
    ring[int(y0 + SEED_ROWS * (y1 - y0)):] = False
    return ring & figure & ~skin


def face_span(face: np.ndarray) -> np.ndarray:
    """FACE filled across each row between its outermost pixels: the eyes, brows and a painted mark on the face lie
    inside it, whatever their colour (a glowing eye is no skin, and no hair either)."""
    span = np.zeros(face.shape, bool)
    for y in np.nonzero(face.any(axis=1))[0]:
        xs = np.nonzero(face[y])[0]
        span[y, xs[0]:xs[-1] + 1] = True
    return span


def _grid_graph(index: np.ndarray, lab: np.ndarray, cost: np.ndarray | None = None):
    """A sparse graph over the pixels with an INDEX >= 0: 8 neighbours, each step's weight its length plus EDGE_COST
    per unit of delta E between the two pixels raised to EDGE_POWER (crossing an outline costs, walking along a
    strand hardly does); with COST (per pixel) the length counts the two pixels' mean cost times."""
    h, w = index.shape
    rows, cols, weights = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        here = (slice(0, h - dy), slice(max(0, -dx), w - max(0, dx)))      # a pixel ...
        there = (slice(dy, h), slice(max(0, dx), w + min(0, dx)))          # ... and its neighbour (dy, dx) on
        a, b = index[here], index[there]
        ok = (a >= 0) & (b >= 0)
        length = np.hypot(dy, dx) * (1.0 if cost is None else 0.5 * (cost[here] + cost[there]))
        step = length + EDGE_COST * np.linalg.norm(lab[here] - lab[there], axis=-1) ** EDGE_POWER
        rows.append(a[ok])
        cols.append(b[ok])
        weights.append(step[ok])
    r, c, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(weights)
    n = int(index.max()) + 1
    return coo_matrix((np.concatenate([v, v]), (np.concatenate([r, c]), np.concatenate([c, r]))), shape=(n, n)).tocsr()


def _reach(where: np.ndarray, lab: np.ndarray, start: np.ndarray, limit: float,
           cost: np.ndarray | None = None) -> np.ndarray:
    """The geodesic distance (`_grid_graph`) from START over the pixels WHERE, up to LIMIT; inf elsewhere."""
    out = np.full(where.shape, np.inf)
    start = start & where
    if not start.any():
        return out
    index = np.full(where.shape, -1, np.int64)
    index[where] = np.arange(int(where.sum()))
    graph = _grid_graph(index, lab, cost)
    out[where] = dijkstra(graph, directed=False, indices=index[start], min_only=True, limit=limit)
    return out


def _confidence(to_hair: np.ndarray, to_other: np.ndarray, distance: np.ndarray, size: float,
                reach: float) -> np.ndarray:
    """Won by the hair (by LEAD face sizes for full marks), near in the growth, close in colour: 0..1."""
    with np.errstate(invalid="ignore"):
        lead = np.where(np.isinf(to_other), 1.0, np.clip((to_other - to_hair) / (LEAD * size), -1.0, 1.0))
    lead = np.where(np.isinf(to_hair), -1.0, lead)
    near = np.clip(1.0 - to_hair / reach, 0.0, 1.0)
    close = np.clip((COLOUR_LIMIT - distance) / (COLOUR_LIMIT - SEED_LIMIT), 0.0, 1.0)
    return np.clip(0.5 + 0.5 * lead, 0.0, 1.0) * np.minimum(1.0, 2.0 * near) * np.minimum(1.0, 2.0 * close)


def hair_map(rgb: np.ndarray, alpha: np.ndarray | None = None,
             face_box: tuple[int, int, int, int] | None = None, trace: dict | None = None) -> HairMap:
    """The hair of the figure in RGB (uint8 (H, W, 3)), with its cut-out ALPHA (else the backdrop is found), and the
    face's box FACE_BOX (x0, y0, x1, y1 in pixels; else found from the skin). TRACE, a dict, gets the last round's
    inner maps (on the head's window `window`: `distance`, `to_hair`, `to_other`, `start`, `other`) to see why."""
    rgb = np.asarray(rgb)[..., :3]
    notes: list[str] = []
    soft = ndimage.gaussian_filter(rgb.astype(np.float64), sigma=(SMOOTH, SMOOTH, 0)) if SMOOTH else rgb
    lab = to_lab(soft)
    figure = figure_mask(lab, alpha)
    empty = np.zeros(figure.shape, np.float32)
    if face_box is None:
        face_box = find_face(lab, figure)
        if face_box is None:
            return HairMap(empty, (0, 0, 0, 0), figure, ["no skin in the figure's top: no face, no hair map"])
        notes.append("face found from the skin")
    x0, y0, x1, y1 = (int(round(v)) for v in face_box)
    size = float(max(x1 - x0, y1 - y0))
    _, skin = face_skin(lab, (x0, y0, x1, y1), figure)
    face = np.zeros(figure.shape, bool)
    face[y0:y1, x0:x1] = True
    face &= skin
    face = ndimage.binary_fill_holes(ndimage.binary_closing(face, iterations=3))
    span = face_span(face)
    label, _ = ndimage.label(skin)
    joined = np.unique(label[face & skin])
    skin = np.isin(label, joined[joined > 0])        # the face's own skin (neck, ears): a brown lock's highlight is not
    seed = seeds(span, skin, figure, (x0, y0, x1, y1), size)
    if seed.sum() < 20:
        return HairMap(empty, (x0, y0, x1, y1), figure, notes + ["no hair beside the face"])

    # the window round the head, and the graph over the figure in it
    h, w = figure.shape
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    r = WINDOW * size
    wy0, wy1 = max(0, int(cy - r)), min(h, int(cy + r))
    wx0, wx1 = max(0, int(cx - r)), min(w, int(cx + r))
    sl = (slice(wy0, wy1), slice(wx0, wx1))
    inside = figure[sl]
    to_skin = _reach(inside, lab[sl], (face | skin)[sl], REACH * size)
    body = np.zeros(inside.shape, bool)
    body[max(0, int(y1 + BODY_BELOW * size) - wy0):] = True
    reach = REACH * size

    # the race: hair grows from the sure hair through pixels of about its colour; the rest grows from the face's
    # skin, the body below the chin and the wide patches far from the hair's colour (a hat, a collar; a highlight on a
    # lock is too thin); each pixel belongs to whichever reaches it first
    model = colour_model(main_colour(lab[seed]))
    distance = colour_distance(lab[sl], model)
    start = seed[sl] & (distance < SEED_LIMIT)
    if not start.any():
        return HairMap(empty, (x0, y0, x1, y1), figure, notes + ["the hair beside the face has no one colour"])
    hairlike = inside & ~face[sl] & ~skin[sl] & (distance < CROSS_LIMIT)
    cost = 1.0 + COLOUR_COST * np.clip(distance - SEED_LIMIT, 0.0, None)
    to_hair = _reach(hairlike, lab[sl], start, reach, cost)
    far = ndimage.binary_opening((distance > FAR_COLOUR) & inside, iterations=max(1, int(round(FAR_WIDTH * size))))
    label, count = ndimage.label(far)
    if count:
        wide = ndimage.sum(far, label, range(1, count + 1)) >= FAR_AREA * size * size
        far = np.isin(label, 1 + np.nonzero(wide)[0])
    to_other = _reach(inside, lab[sl], (body | far) & ~start, reach)
    # the skin races only for pixels not plainly of the hair's colour: a lock beside the face is the hair's however
    # near the skin, while a shaded cheek or neck is no hair
    to_other = np.where(distance > SKIN_CLAIM, np.minimum(to_skin, to_other), to_other)
    conf_sl = _confidence(to_hair, to_other, distance, size, reach) * inside
    if trace is not None:
        trace.update(window=sl, distance=distance, to_hair=to_hair, to_other=to_other, start=start, other=body | far)

    conf = np.zeros(figure.shape, np.float64)
    conf[sl] = conf_sl
    hair = conf >= 0.5
    area = float(face.sum())
    holes = ndimage.binary_fill_holes(hair) & ~hair & ~span & figure
    label, count = ndimage.label(holes)
    if count:
        sizes = ndimage.sum(holes, label, range(1, count + 1))
        small = np.isin(label, 1 + np.nonzero(sizes <= HOLE_SHARE * area)[0])
        conf[small] = np.maximum(conf[small], 0.5)
    hair = conf >= 0.5
    label, count = ndimage.label(hair)
    if count:
        sizes = ndimage.sum(hair, label, range(1, count + 1))
        tiny = np.isin(label, 1 + np.nonzero(sizes < SPECK_SHARE * area)[0])
        conf[tiny] = np.minimum(conf[tiny], 0.49)
    return HairMap(conf.astype(np.float32), (x0, y0, x1, y1), figure, notes)


# --- the measure ----------------------------------------------------------------------------------------------
def score(mask: np.ndarray, truth: np.ndarray, traps: np.ndarray | None = None) -> dict:
    """How MASK (bool) matches TRUTH (uint8: 255 hair, 0 not hair, 128 unsure, which is skipped): recall (share of
    the hair lit), precision (share of the lit sure pixels that are hair) and, with TRAPS (bool: not hair of the
    hair's colour), the share of the traps lit."""
    mask = np.asarray(mask, bool)
    hair, not_hair = truth == 255, truth == 0
    hit = int((mask & hair).sum())
    wrong = int((mask & not_hair).sum())
    out = {"hair": int(hair.sum()), "lit": int(mask.sum()), "hit": hit, "wrong": wrong,
           "recall": hit / max(int(hair.sum()), 1), "precision": hit / max(hit + wrong, 1)}
    if traps is not None:
        traps = np.asarray(traps, bool)
        out["traps"] = int(traps.sum())
        out["traps_lit"] = int((mask & traps).sum())
        out["trap_share"] = out["traps_lit"] / max(out["traps"], 1)
    return out


def overlay(rgb: np.ndarray, result: HairMap, colour=(40, 230, 60)) -> np.ndarray:
    """RGB with the hair tinted by its confidence and the face's box drawn."""
    out = np.asarray(rgb)[..., :3].astype(np.float64).copy()
    a = 0.6 * result.confidence[..., None]
    out = out * (1 - a) + np.asarray(colour, np.float64) * a
    x0, y0, x1, y1 = result.face
    if x1 > x0 and y1 > y0:
        out[y0, x0:x1] = out[y1 - 1, x0:x1] = (255, 200, 0)
        out[y0:y1, x0] = out[y0:y1, x1 - 1] = (255, 200, 0)
    return out.clip(0, 255).astype(np.uint8)
