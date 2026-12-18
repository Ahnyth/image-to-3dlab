#!/usr/bin/env python3
"""Make a finished prop game-ready: front to +Z, real size, pivot on the floor, LODs and a collider.

Finish gives a prop its face count and its paint; an engine wants a few things more, and a
vehicle wants all of them:

1. **Front to +Z** (`--front`, where the front points now: +x, -x, +z or -z). glTF's front is
   +Z, and Unity's glTF importers keep it as the object's forward, so a car placed without a
   rotation faces the way it drives.
2. **Real size** (one of `--length`, `--width`, `--height`, in metres; the length runs along
   the front): one uniform scale. Pixal3D builds in a unit cube, so without one a bus stays a
   metre long.
3. **Pivot at the bottom centre**: the floor at y = 0 and the middle of the footprint at the
   origin, so the prop stands where it is placed.
4. **LODs** (`--lods`, the face counts after LOD0, default 2500,1000): each baked from LOD0,
   the way `finish_props.py` bakes a prop sheet's LODs from the original (simplifying LOD0
   blotched the barrel's texture there). LOD0 keeps its atlas, each further LOD gets half of
   the one before, down to 256, and every LOD's maps are compressed as Finish compresses
   them (uncompressed, the ambulance's LOD1 was heavier than its LOD0). Small parts are never
   dropped: a van's wheels are separate parts of about 1.5 % of its faces.
5. **A collider** (`--collider box|hull|none`): `box` is the box around the placed prop, the
   cheapest collider an engine has, also written into the record as centre and size so the
   engine can make it without a mesh; `hull` is a convex hull of LOD0 cut to `--hull-faces`
   triangles (Unity takes at most 255 for a convex mesh collider).

6. **A glow** (`--glow COLOUR`, optional): `game_ready.py`'s glow for a model without a rig (a slime's eyes, a
   rock creature's ember cracks), made from the model's own paint by the body's rules and written as an emission
   map into every LOD. A thin line is painted in COLOUR and widened; an eye or a spot keeps its paint and glows in it.

Before its normals are baked, a thinned prop can keep the hard edges of the raw model it was
thinned from (`--harden-along RAW`): a thinned mesh is shaded round everywhere, so a plate's rim,
a claw or a blade's edge the raw model draws hard would come out round. Its edges that run along
such a raw edge (by place: the thinned mesh's edges are not the raw one's) and bend there
themselves are made hard; everything else stays round. That run writes only `OUT_DIR/<name>.glb`,
the mesh to bake onto.

Writes `OUT_DIR/<name>_LOD<n>.glb` (each LOD's node named after it, as `finish_props.py`
names them), `<name>_COL.glb`, `<name>.prop.json` (size, pivot, front, LODs, collider, and
what looks wrong) and carries the licence record on as `<name>.provenance.json`.

    python scripts/prop_ready.py bus_5k.glb out/bus --name bus --height 3.27
    python scripts/prop_ready.py tent_5k.glb out/tent --name tent --front=-x --length 10.3 --collider hull

Needs Blender 4.2 or newer; `blender_prop_ready.py` places the prop and makes the hull.
Everything here except `main` is plain maths, tested without Blender.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import sys
import time
from itertools import pairwise
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent

# Degrees to turn about the up axis (counter-clockwise seen from above, +X towards -Z) so
# that the front, pointing this way now, points to +Z.
FRONTS = {"+z": 0.0, "-x": 90.0, "-z": 180.0, "+x": -90.0}
SIZES = ("width", "height", "length")       # the placed prop's x, y and z extents
DEFAULT_LODS = "2500,1000"
CONVEX_LIMIT = 255                          # Unity's triangle limit for a convex MeshCollider
FLOOR_TOLERANCE = 0.005                     # metres; a prop further off the floor floats
# No prop or vehicle a game places by hand is this small or this large; a size outside it
# is a scale left out (Pixal3D's unit cube) or typed wrong.
PLAUSIBLE_METRES = (0.05, 60.0)
# --parts: what a model with moving parts calls them, and how they turn once the front is +Z.
# A wheel's axle runs across the vehicle (X); a door's hinge stands upright (Y). Anything else
# that moves (a barrier boom, a hatch) is listed with its pivot and no axis: its README says.
MOVING_PREFIXES = ("wheel", "door", "boom", "hatch", "lid", "gate")
PART_AXES = {"wheel": [1.0, 0.0, 0.0], "door": [0.0, 1.0, 0.0]}
# Triangles a part keeps in every LOD, so a 24-segment wheel stays a wheel and a door a door
PART_FLOOR = 96
# The floor follows a part's size (its longest side against the model's): an engine shows a LOD
# by how large the whole model is on screen, so a small part of a long vehicle covers fewer
# pixels there and needs fewer triangles. A 1 m wheel on a 12 m bus, the case the floor of 96
# was set on, keeps all of it; a much smaller part keeps at least LEAST_FLOOR (a box).
FULL_FLOOR_SHARE = 1.0 / 12.0
LEAST_FLOOR = 12
# The floors together take at most this share of a LOD, so 24 small parts (a metro car's door
# leaves and wheels) cannot leave the body, the part that is seen from afar, with nothing.
FLOOR_BUDGET = 0.5
# Fewer than this and a wheel is named as no longer round. Below the floor on purpose:
# Blender's decimation lands within a few triangles of its target (95 of 96 on the bus).
ROUND_MINIMUM = 80


def yaw_for_front(front: str) -> float:
    """The turn about the up axis, in degrees, that brings `front` to +Z."""
    key = front.strip().lower()
    if key and key[0] not in "+-":
        key = "+" + key
    if key not in FRONTS:
        raise ValueError(f"front is one of {', '.join(FRONTS)}, got {front!r}")
    return FRONTS[key]


def scale_for(extent, width: float | None = None, height: float | None = None,
              length: float | None = None) -> float:
    """The uniform scale that gives the prop its real size; 1.0 when no size is asked for.

    `extent` is the prop's (x, y, z) size with its front already at +Z: width, height, length.
    """
    asked = {name: value for name, value in zip(SIZES, (width, height, length)) if value is not None}
    if not asked:
        return 1.0
    if len(asked) > 1:
        raise ValueError(f"give one of --width, --height or --length, not {', '.join(asked)}")
    (name, metres), = asked.items()
    current = extent[SIZES.index(name)]
    if current <= 0:
        raise ValueError(f"the prop is flat along its {name}, so it cannot be scaled to {metres} m")
    return metres / current


def floor_translation(low, high) -> tuple[float, float, float]:
    """The move that puts the floor at y = 0 and the middle of the footprint at the origin."""
    return (-(low[0] + high[0]) / 2, -low[1], -(low[2] + high[2]) / 2)


def collider_box(size) -> dict:
    """The box around a placed prop: it stands on the floor, centred on the pivot."""
    width, height, length = (float(v) for v in size)
    return {"centre": [0.0, height / 2, 0.0], "size": [width, height, length]}


def box_glb(box: dict, name: str) -> bytes:
    """A closed, outward-facing box mesh as a GLB: 8 corners, 12 triangles, no material."""
    from compress_glb_textures import build_glb

    (cx, cy, cz), (sx, sy, sz) = box["centre"], box["size"]
    lo = (cx - sx / 2, cy - sy / 2, cz - sz / 2)
    hi = (cx + sx / 2, cy + sy / 2, cz + sz / 2)
    corners = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    # corner index = 4*x + 2*y + z, each 0 for low and 1 for high; faces wound outwards
    quads = [(0, 1, 3, 2), (4, 6, 7, 5),   # -x, +x
             (0, 4, 5, 1), (2, 3, 7, 6),   # -y, +y
             (0, 2, 6, 4), (1, 5, 7, 3)]   # -z, +z
    triangles = [index for a, b, c, d in quads for index in (a, b, c, a, c, d)]
    positions = struct.pack("<24f", *(v for corner in corners for v in corner))
    indices = struct.pack("<36H", *triangles)
    binary = positions + indices
    document = {
        "asset": {"version": "2.0", "generator": "prop_ready.py"},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0}],
        "meshes": [{"name": name, "primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(positions), "target": 34962},
                        {"buffer": 0, "byteOffset": len(positions), "byteLength": len(indices),
                         "target": 34963}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3",
                       "min": [float(v) for v in lo], "max": [float(v) for v in hi]},
                      {"bufferView": 1, "componentType": 5123, "count": 36, "type": "SCALAR"}],
    }
    return build_glb(document, binary)


def lod_name(name: str, index: int) -> str:
    """A LOD's node name, as `finish_props.py` names them."""
    return f"{name}_LOD{index}"


def lod_plan(lods: list[int], atlas: int) -> list[tuple[int, int, int]]:
    """(index, faces, atlas) for each LOD after LOD0: half the atlas of the one before."""
    from finish_props import MIN_LOD_ATLAS
    return [(index, faces, max(MIN_LOD_ATLAS, atlas >> index))
            for index, faces in enumerate(lods, start=1)]


def parse_lods(text: str) -> list[int]:
    """`--lods`: comma-separated face counts after LOD0, each lighter than the one before."""
    try:
        lods = [int(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise SystemExit(f"--lods wants comma-separated face counts, got {text!r}") from None
    if any(faces <= 0 for faces in lods):
        raise SystemExit("--lods wants face counts above zero")
    if any(later >= earlier for earlier, later in pairwise(lods)):
        raise SystemExit(f"--lods must get lighter from one LOD to the next, got {text!r}")
    return lods


def part_axis(name: str) -> list[float] | None:
    """The axis a moving part turns about, in the placed prop's axes; None when unknown."""
    key = name.strip().lower()
    for prefix, axis in PART_AXES.items():
        if key.startswith(prefix):
            return list(axis)
    return None


def turn_vector(vector: list[float], yaw: float, scale: float) -> list[float]:
    """A direction or distance in glTF axes, turned about the up axis by `yaw` degrees (as the
    front is turned: counter-clockwise seen from above, +X towards -Z) and grown by `scale`."""
    a = math.radians(yaw)
    x, y, z = vector
    turned = [scale * (x * math.cos(a) + z * math.sin(a)), scale * y, scale * (-x * math.sin(a) + z * math.cos(a))]
    return [round(value, 6) + 0.0 for value in turned]      # + 0.0: no -0.0 in the record


def moving_parts(parts: list[dict], yaw: float = 0.0, scale: float = 1.0) -> list[dict]:
    """The parts an engine can move (wheels, doors, a boom), each with its pivot and how it moves.

    `parts` is what the Blender half reports: every part's name and pivot (its origin, in the
    placed prop's metres) and, when the model says how a part moves (glTF extras, as the
    shape-guide kit writes them), its `motion`: "turn" about `axis`, or "slide": first by `out`,
    then by `slide` (a plug door). Those come in the model's own axes and are turned and scaled
    here as the model was (`yaw`, `scale`). A part without them moves as its name says (a wheel
    turns on its axle, a door on an upright hinge). The body and the interior are left out.
    """
    listed = []
    for part in parts:
        entry = {"name": part["name"], "pivot": part["pivot"]}
        if part.get("motion"):
            entry["motion"] = part["motion"]
            for key in ("axis", "out", "slide"):
                if key in part:
                    entry[key] = turn_vector(part[key], yaw, 1.0 if key == "axis" else scale)
        elif part["name"].strip().lower().startswith(MOVING_PREFIXES):
            axis = part_axis(part["name"])
            if axis is not None:
                entry["motion"] = "turn"
            entry["axis"] = axis
        else:
            continue
        listed.append(entry)
    return listed


def part_floor(share: float | None, floor: int = PART_FLOOR) -> int:
    """The triangles a part keeps in every LOD, by its size: `share` is its longest side against
    the model's (None: unknown, the full floor)."""
    if share is None:
        return floor
    return max(LEAST_FLOOR, min(floor, round(floor * share / FULL_FLOOR_SHARE)))


def part_floors(triangles: dict[str, int], target: int, floor: int = PART_FLOOR,
                shares: dict[str, float] | None = None) -> dict[str, int]:
    """Each part's floor in a LOD of `target` triangles: its size's floor (`part_floor`, never
    more than it has), all of them shrunk alike when together they would take more than
    FLOOR_BUDGET of the LOD, down to LEAST_FLOOR."""
    shares = shares or {}
    floors = {name: min(count, part_floor(shares.get(name), floor)) for name, count in triangles.items()}
    total = sum(floors.values())
    squeeze = min(1.0, FLOOR_BUDGET * target / total) if total else 1.0
    return {name: min(triangles[name], max(LEAST_FLOOR, round(value * squeeze))) for name, value in floors.items()}


def part_targets(triangles: dict[str, int], target: int, floor: int = PART_FLOOR,
                 shares: dict[str, float] | None = None) -> dict[str, int]:
    """Each part's triangle count in a LOD of `target` triangles.

    Every part is thinned by one common ratio, a small part more: its weight is its size
    (`shares`, its longest side against the model's, up to a bus wheel's), as it covers fewer
    pixels when the LOD is shown. No part goes under its floor (`part_floors`: round parts stay
    round, and the floors together leave the body at least half the LOD) or over what it has.
    The ratio is found by halving the search until the parts add up to `target`; when the floors
    alone exceed it, the floors win: a LOD a little over its count beats square wheels.
    """
    if target >= sum(triangles.values()):
        return dict(triangles)
    shares = shares or {}
    weight = {name: min(1.0, shares[name] / FULL_FLOOR_SHARE) if name in shares else 1.0 for name in triangles}
    floors = part_floors(triangles, target, floor, shares)

    def share(name: str, ratio: float) -> float:
        return min(triangles[name], max(floors[name], weight[name] * triangles[name] * ratio))

    low, high = 0.0, 1.0 / min(max(w, 1e-6) for w in weight.values())
    for _ in range(60):
        middle = (low + high) / 2
        if sum(share(name, middle) for name in triangles) > target:
            high = middle
        else:
            low = middle
    return {name: max(1, round(share(name, low))) for name in triangles}


def part_sizes(glb: bytes) -> dict[str, float]:
    """The longest side of each mesh node's box, by node name (glTF keeps every POSITION's
    min and max; a node's own scale counts)."""
    from compress_glb_textures import parse_glb

    document, _binary = parse_glb(glb)
    accessors = document.get("accessors", [])
    meshes = document.get("meshes", [])
    sizes: dict[str, float] = {}
    for node in document.get("nodes", []):
        if "mesh" not in node:
            continue
        low, high = [math.inf] * 3, [-math.inf] * 3
        for primitive in meshes[node["mesh"]].get("primitives", []):
            position = accessors[primitive["attributes"]["POSITION"]]
            low = [min(a, b) for a, b in zip(low, position["min"])]
            high = [max(a, b) for a, b in zip(high, position["max"])]
        scale = node.get("scale", [1.0, 1.0, 1.0])
        sizes[node.get("name", f"node{len(sizes)}")] = max(abs(k) * (h - lo) for k, lo, h in zip(scale, low, high))
    return sizes


def part_triangles(glb: bytes) -> dict[str, int]:
    """How many triangles each mesh node of a GLB holds, by node name."""
    from compress_glb_textures import parse_glb

    document, _binary = parse_glb(glb)
    accessors = document.get("accessors", [])
    meshes = document.get("meshes", [])
    counts: dict[str, int] = {}
    for node in document.get("nodes", []):
        if "mesh" not in node:
            continue
        total = 0
        for primitive in meshes[node["mesh"]].get("primitives", []):
            if primitive.get("mode", 4) != 4:
                continue
            source = primitive.get("indices", primitive.get("attributes", {}).get("POSITION"))
            if source is not None:
                total += accessors[source]["count"] // 3
        counts[node.get("name", f"node{len(counts)}")] = total
    return counts


def name_parts_lod(glb: bytes, name: str) -> bytes:
    """Name a parts model's root node after its LOD; the parts keep their own names.

    `finish_props.name_lod` names every mesh node after the LOD, which would turn four wheels
    into four nodes called `bus_LOD1` that no script can find.
    """
    from compress_glb_textures import build_glb, parse_glb

    document, binary = parse_glb(glb)
    nodes = document.get("nodes", [])
    children = {child for node in nodes for child in node.get("children", [])}
    roots = [index for index in range(len(nodes)) if index not in children]
    for index in roots:
        nodes[index]["name"] = name
    return build_glb(document, binary)


def with_painted_atlas(parts_glb: bytes, painted_glb: bytes) -> bytes:
    """The parts model with the base colour of `painted_glb` (Pixel Match's output on the
    joined copy, which has the same UVs), everything else unchanged."""
    import io

    from compress_glb_textures import parse_glb
    from PIL import Image

    from image_to_3dlab import photo_paint

    document, binary = parse_glb(painted_glb)
    image = document["images"][photo_paint.base_colour_image_index(document)]
    view = document["bufferViews"][image["bufferView"]]
    start = view.get("byteOffset", 0)
    picture = Image.open(io.BytesIO(binary[start:start + view["byteLength"]])).convert("RGB")
    png = io.BytesIO()
    picture.save(png, "PNG")
    return photo_paint.replace_base_colour(parts_glb, png.getvalue())


GLOW_OPTIONS = ("glow_strength", "glow_width", "glow_max_width", "glow_max_area")


def _colour(text: str) -> str:
    """A --glow colour as given, once game_ready can read it."""
    import argparse

    from game_ready import parse_colour

    try:
        parse_colour(text)
    except (argparse.ArgumentTypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(f"not a colour: {text!r} ({error})") from None
    return text


def glow_argv(args: argparse.Namespace) -> list[str]:
    """The glow options given to prop_ready, as game_ready's own option list; empty without --glow."""
    if not args.glow:
        return []
    out = [item for colour in args.glow for item in ("--glow", colour)]
    for name in GLOW_OPTIONS:
        value = getattr(args, name)
        if value is not None:
            out += ["--" + name.replace("_", "-"), str(value)]
    return out


def glow_settings(argv: list[str]) -> dict:
    """game_ready's settings for these glow options (everything else at its default)."""
    from game_ready import settings

    return settings(argv)


def painted_triangles(document: dict, binary: bytes):
    """Every triangle with UVs: (its UVs (n, 3, 2), its corners (n, 3, 3))."""
    import numpy as np

    from image_to_3dlab.photo_paint import _accessor

    uv_tris, corners = [np.zeros((0, 3, 2))], [np.zeros((0, 3, 3))]
    for mesh in document.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            if "TEXCOORD_0" not in primitive.get("attributes", {}):
                continue
            uvs = _accessor(document, binary, primitive["attributes"]["TEXCOORD_0"]).astype(np.float64)
            if "indices" in primitive:
                faces = _accessor(document, binary, primitive["indices"]).reshape(-1, 3).astype(np.int64)
            else:
                faces = np.arange(len(uvs) - len(uvs) % 3).reshape(-1, 3)
            points = _accessor(document, binary, primitive["attributes"]["POSITION"]).astype(np.float64)
            uv_tris.append(uvs[faces])
            corners.append(points[faces])
    return np.concatenate(uv_tris), np.concatenate(corners)


def uv_inside(uv_tris, width: int, height: int):
    """Which texels of a `width` x `height` atlas lie inside the model's UV islands (a triangle covers them)."""
    import numpy as np
    from PIL import Image, ImageDraw

    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    for triangle in uv_tris * (width, height):
        draw.polygon([tuple(point) for point in triangle], fill=255)
    return np.asarray(mask) > 0


def lines_as_a_whole(uv_tris, corners, inside, reach: float):
    """`game_ready.line_part`'s judge: a function (core, wide) -> 0/1 per texel, 1 where a whole accent is a thin line.
    An accent is what hangs together in the atlas and across its UV seams (its edges within `reach` texels of a seam
    and of each other on the model itself); it is a line when less than half of it is wide."""
    import numpy as np
    from game_ready import face_map
    from scipy import ndimage
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    height, width = inside.shape
    if height == width:
        faces, uv = face_map(uv_tris, width), uv_tris * width - 0.5  # texel centres at whole numbers
        a, b, c = uv[:, 0], uv[:, 1], uv[:, 2]
        flat = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        real = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
        some = (np.abs(flat) > 1e-9) & (real > 0)
        pitch = float(np.median(np.sqrt(real[some] / np.abs(flat[some])))) if some.any() else 0.0  # a texel's size
        seam = inside & (ndimage.distance_transform_edt(np.pad(inside, 1))[1:-1, 1:-1] <= reach)
        seam &= (faces >= 0) & some[np.maximum(faces, 0)]

    def joined(parts, count):
        """Each part's group: the parts whose edges at a seam lie side by side on the model."""
        if height != width or pitch <= 0:
            return np.arange(count + 1)
        rows, cols = np.nonzero((parts > 0) & ~ndimage.binary_erosion(parts > 0, np.ones((3, 3))) & seam)
        f = faces[rows, cols]
        w0 = ((b[f, 1] - c[f, 1]) * (cols - c[f, 0]) + (c[f, 0] - b[f, 0]) * (rows - c[f, 1])) / flat[f]
        w1 = ((c[f, 1] - a[f, 1]) * (cols - c[f, 0]) + (a[f, 0] - c[f, 0]) * (rows - c[f, 1])) / flat[f]
        places = (np.stack([w0, w1, 1.0 - w0 - w1], axis=1)[..., None] * corners[f]).sum(axis=1)
        if not len(places):
            return np.arange(count + 1)
        pairs = parts[rows, cols][cKDTree(places).query_pairs(reach * pitch, output_type="ndarray")]
        links = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(count + 1, count + 1))
        return connected_components(links, directed=False)[1]

    def judge(core, wide):
        parts, count = ndimage.label(core, np.ones((3, 3)))
        group = joined(parts, count)[parts]
        size = np.bincount(group[parts > 0], minlength=count + 1)
        broad = np.bincount(group[(parts > 0) & (np.asarray(wide) > 0)], minlength=count + 1)
        return ((parts > 0) & (broad * 2 < size)[group]).astype(float)

    return judge


def _png_bytes(srgb) -> bytes:
    import io

    import numpy as np
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(np.clip(np.round(np.asarray(srgb) * 255), 0, 255).astype(np.uint8)).save(out, "PNG")
    return out.getvalue()


def with_glow(glb: bytes, s: dict) -> tuple[bytes, dict]:
    """The model with game_ready's glow made from its own paint: the accents of each --glow colour painted in it
    and an emission map at the glow's strength. Returns (glb, numbers); the GLB comes back as it was when nothing
    glows (no colour asked, or the colour matched nothing, or the cap's ladder dropped it)."""
    if not s.get("glow"):
        return glb, {}
    import io

    import numpy as np
    from compress_glb_textures import build_glb, parse_glb
    from game_ready import flat_glow
    from PIL import Image

    from image_to_3dlab import photo_paint

    document, binary = parse_glb(glb)
    image = document["images"][photo_paint.base_colour_image_index(document)]
    view = document["bufferViews"][image["bufferView"]]
    start = view.get("byteOffset", 0)
    picture = Image.open(io.BytesIO(binary[start:start + view["byteLength"]])).convert("RGB")
    srgb = np.asarray(picture, dtype=np.float64) / 255.0
    uv_tris, corners = painted_triangles(document, binary)
    inside = uv_inside(uv_tris, picture.width, picture.height)
    judge = lines_as_a_whole(uv_tris, corners, inside, s["glow_line_width"] * picture.width / 1024 + 1)
    colours, emission, found = flat_glow(srgb, inside, s, whole_lines=judge)
    found = {"glow_share": round(found["glow_share"], 4)} | {k: v for k, v in found.items() if k != "glow_share"}
    if emission is None:
        return glb, found
    document, binary = parse_glb(photo_paint.replace_base_colour(glb, _png_bytes(colours)))
    png = _png_bytes(emission)
    binary = binary + b"\0" * (-len(binary) % 4)
    document["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(png)})
    binary += png + b"\0" * (-len(png) % 4)
    document["buffers"][0]["byteLength"] = len(binary)
    document["images"].append({"bufferView": len(document["bufferViews"]) - 1, "mimeType": "image/png",
                               "name": "emission"})
    material = document["materials"][0]
    base = document["textures"][material["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
    document["textures"].append({"source": len(document["images"]) - 1}
                                | ({"sampler": base["sampler"]} if "sampler" in base else {}))
    material["emissiveTexture"] = {"index": len(document["textures"]) - 1}
    material["emissiveFactor"] = [1.0, 1.0, 1.0]
    material.setdefault("extensions", {})["KHR_materials_emissive_strength"] = {
        "emissiveStrength": float(s["glow_strength"])}
    used = document.setdefault("extensionsUsed", [])
    if "KHR_materials_emissive_strength" not in used:
        used.append("KHR_materials_emissive_strength")
    return build_glb(document, binary), found


def place_job(source: Path, output: Path, yaw: float, size: dict, node: str, hull: dict | None,
              parts: bool = False) -> dict:
    """The job file `blender_prop_ready.py` places the prop by."""
    return {"source": str(source.resolve()), "output": str(output.resolve()), "yaw": yaw, "size": size,
            "node": node, "hull": hull, "parts": parts}


def crease_settings() -> dict:
    """game_ready's rule for a raw model's own hard edges, which `--harden-along` follows too."""
    from game_ready import FIXED

    return {key: FIXED[key] for key in ("raw_crease_jump_deg", "raw_crease_bend_deg", "raw_crease_reach")}


def harden_job(source: Path, raw: Path, output: Path, reach: float | None = None) -> dict:
    """The job file `blender_prop_ready.py` makes SOURCE hard along RAW's own hard edges by (REACH: the share of the
    largest side an edge may lie off such an edge, game_ready's `raw_crease_reach` unless given)."""
    s = crease_settings()
    if reach is not None:
        s["raw_crease_reach"] = reach
    return {"mode": "creases", "source": str(source.resolve()), "raw": str(raw.resolve()),
            "output": str(output.resolve()), **s}


def hard_along(creases, edges, bends, extent: float, s: dict | None = None):
    """Per edge of a thinned mesh (EDGES (n, 2, 3), BENDS (n,) the angle its two faces make, in degrees), whether it
    is made hard: it runs along one of CREASES (`game_ready.raw_creases` of the raw model it was thinned from, in the
    same place) within `raw_crease_reach` x EXTENT (the model's largest side) and bends at least half of
    `raw_crease_bend_deg` itself, as `game_ready.py` decides it for a figure. A flat edge near a crease stays round."""
    import numpy as np
    from game_ready import edges_on_creases

    s = s or crease_settings()
    on = edges_on_creases(creases, edges, s["raw_crease_reach"] * extent)
    return on & (np.asarray(bends, float).reshape(-1) >= s["raw_crease_bend_deg"] / 2)


def problems(record: dict) -> list[str]:
    """What looks wrong in a finished prop, one plain sentence each; empty when nothing does."""
    found = []
    size = record.get("size_m") or []
    low, high = PLAUSIBLE_METRES
    if size and (max(size) > high or max(size) < low):
        found.append(f"size {' x '.join(f'{v:.2f}' for v in size)} m is outside {low}-{high} m: "
                     "was --length, --width or --height left out or typed wrong?")
    if abs(record.get("floor_y", 0.0)) > FLOOR_TOLERANCE:
        found.append(f"the prop is {record['floor_y']:.3f} m off the floor")
    triangles = [lod.get("triangles", 0) for lod in record.get("lods", [])]
    for index, (earlier, later) in enumerate(pairwise(triangles), start=1):
        if later >= earlier:
            found.append(f"LOD{index} has {later} triangles, no fewer than LOD{index - 1}'s {earlier}")
    sizes = [lod.get("bytes", 0) for lod in record.get("lods", [])]
    for index, (earlier, later) in enumerate(pairwise(sizes), start=1):
        if earlier and later > earlier:
            found.append(f"LOD{index}'s file is {later / 1e6:.1f} MB, heavier than LOD{index - 1}'s "
                         f"{earlier / 1e6:.1f} MB")
    for part in record.get("parts", []):
        if part["name"].lower().startswith("wheel"):
            floors = part.get("floors") or []
            for index, count in enumerate(part.get("triangles", [])):
                # against the wheel's own floor (by its size) when the record has one; Blender's
                # decimation lands a few triangles short of its target, hence the slack
                floor = floors[index] if index < len(floors) and floors[index] else PART_FLOOR
                if count < floor * ROUND_MINIMUM / PART_FLOOR:
                    found.append(f"{part['name']} has {count} triangles in LOD{index}: too few to stay round")
    if record.get("glow") and not any(lod.get("glow_share", 0) > 0 for lod in record.get("lods", [])):
        found.append(f"nothing glows: no accent of {', '.join(record['glow'])} was found in the paint, or the "
                     "glow cap (--glow-max-area) dropped it")
    collider = record.get("collider") or {}
    if collider.get("kind") == "hull" and collider.get("triangles", 0) > CONVEX_LIMIT:
        found.append(f"the hull has {collider['triangles']} triangles; a convex mesh collider takes "
                     f"at most {CONVEX_LIMIT}")
    return found


def blender_command(blender: Path, job: Path) -> list[str]:
    """The headless Blender run of `blender_prop_ready.py` for one job file."""
    return [str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
            "--python", str(SCRIPTS / "blender_prop_ready.py"), "--", str(job)]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="the finished prop (Finish's GLB): becomes LOD0")
    parser.add_argument("out_dir", type=Path, help="folder for the LODs, the collider and the record")
    parser.add_argument("--name", required=True, help="the prop's name: files and nodes are named after it")
    parser.add_argument("--front", default="+z", help="where the prop's front points now: +x, -x, +z or -z (write a minus as --front=-z)")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--length", type=float, help="real length along the front, metres")
    size.add_argument("--width", type=float, help="real width, metres")
    size.add_argument("--height", type=float, help="real height, metres")
    parser.add_argument("--lods", default=DEFAULT_LODS,
                        help=f"face counts after LOD0, lighter each time (default {DEFAULT_LODS}; '' for none)")
    parser.add_argument("--collider", choices=("box", "hull", "none"), default="box")
    parser.add_argument("--hull-faces", type=int, default=CONVEX_LIMIT,
                        help=f"most triangles for --collider hull (default {CONVEX_LIMIT})")
    parser.add_argument("--parts", action="store_true",
                        help="a model with moving parts (wheels, doors, a boom): keep each part, its name and "
                             "its pivot, and make the LODs by decimating each part instead of a new bake")
    parser.add_argument("--paint-from", type=Path,
                        help="with --parts: take the base colour from this GLB (Pixel Match's output on the "
                             "joined copy of the same model, same UVs)")
    parser.add_argument("--glow", type=_colour, action="append", default=[], metavar="COLOUR",
                        help="make this colour's accents glow, as game_ready's --glow does on a rigged figure "
                             "(ember cracks, a slime's eyes; repeatable): an emission map at every LOD")
    parser.add_argument("--glow-strength", type=float, help="emission strength (game_ready's default 3)")
    parser.add_argument("--glow-width", type=int, help="texels each accent is widened by at 1024 (default 2)")
    parser.add_argument("--glow-max-width", type=int,
                        help="texels at 1024: only accents up to this wide glow (default 0, any width: eyes glow)")
    parser.add_argument("--glow-max-area", type=float,
                        help="the share of the atlas that may glow (default 0.08); past it the colour is narrowed "
                             "step by step and dropped if it stays past it, and the record says so")
    parser.add_argument("--harden-along", type=Path, metavar="RAW",
                        help="only make the thinned SOURCE hard along RAW's own hard edges (the raw model it was "
                             "thinned from), before its normals are baked; writes OUT_DIR/NAME.glb")
    parser.add_argument("--crease-reach", type=float, metavar="SHARE",
                        help="with --harden-along: how far off a raw hard edge an edge may lie, as a share of the "
                             "largest side (default game_ready's 0.0015; a mesh remeshed before it was thinned has "
                             "moved its edges by up to a voxel, so add the voxel's share)")
    parser.add_argument("--blender", type=Path, help="Blender to use (default: I2L_BLENDER, then the usual places)")
    return parser


def _glb_atlas(glb: bytes) -> int:
    """The largest texture side in a GLB, read from the PNG or JPEG headers of its images."""
    from compress_glb_textures import parse_glb

    document, binary = parse_glb(glb)
    largest = 0
    for image in document.get("images", []):
        view = document["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        data = binary[start:start + view["byteLength"]]
        if data[:8] == b"\x89PNG\r\n\x1a\n":
            largest = max(largest, *struct.unpack(">II", data[16:24]))
        elif data[:2] == b"\xff\xd8":
            at = 2
            while at + 9 < len(data):
                if data[at] != 0xFF:
                    break
                marker, length = data[at + 1], struct.unpack(">H", data[at + 2:at + 4])[0]
                if marker in (0xC0, 0xC1, 0xC2):
                    h, w = struct.unpack(">HH", data[at + 5:at + 9])
                    largest = max(largest, h, w)
                    break
                at += 2 + length
    return largest


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - runs Blender; its parts are tested
    import subprocess

    sys.path.insert(0, str(SCRIPTS))
    sys.path.insert(0, str(SCRIPTS.parent))
    from compress_glb_textures import compress
    from finish_props import ANGLE, VOXEL, glb_triangles, write_lod
    from retopo_repaint import bake_command, retopo_command

    from image_to_3dlab.blender import find_blender

    args = build_parser().parse_args(argv)
    yaw = yaw_for_front(args.front)
    lods = parse_lods(args.lods)
    blender = args.blender or find_blender()
    if blender is None:
        raise SystemExit("needs Blender 4.2 or newer: set I2L_BLENDER or pass --blender")
    out = args.out_dir
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    started = time.time()
    if args.harden_along is not None:
        job_path = logs / "creases.job.json"
        job_path.write_text(json.dumps(harden_job(args.source, args.harden_along, out / f"{args.name}.glb",
                                                  args.crease_reach),
                                       indent=2), encoding="utf-8")
        log = logs / "creases.log"
        with log.open("w", encoding="utf-8") as handle:
            done = subprocess.run(blender_command(blender, job_path), check=False, stdout=handle,
                                  stderr=subprocess.STDOUT)
        if done.returncode != 0:
            raise SystemExit(f"hardening failed (exit {done.returncode}); see {log}")
        made = json.loads((logs / "creases.result.json").read_text(encoding="utf-8"))
        print(f"{args.name}: {made['hard_along']} of {made['edges']} edges made hard along the raw model's "
              f"{made['creases']} hard edges, {made['kept']} of its own kept, in {time.time() - started:.0f} s")
        return 0

    lod0 = out / f"{args.name}_LOD0.glb"
    placed_glb = logs / "LOD0.placed.glb"
    hull = out / f"{args.name}_COL.glb"
    source = args.source
    if args.paint_from is not None:
        if not args.parts:
            raise SystemExit("--paint-from goes with --parts (a single mesh is painted by Finish itself)")
        source = logs / "source.painted.glb"
        source.write_bytes(with_painted_atlas(args.source.read_bytes(), args.paint_from.read_bytes()))
    atlas = _glb_atlas(source.read_bytes()) or 2048
    job = place_job(source, placed_glb, yaw,
                    {name: getattr(args, name) for name in SIZES if getattr(args, name) is not None},
                    lod_name(args.name, 0),
                    ({"output": str(hull.resolve()), "faces": args.hull_faces, "node": f"{args.name}_COL"}
                     if args.collider == "hull" else None),
                    parts=args.parts)
    job_path = logs / "place.job.json"
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
    log = logs / "place.log"
    with log.open("w", encoding="utf-8") as handle:
        done = subprocess.run(blender_command(blender, job_path), check=False, stdout=handle, stderr=subprocess.STDOUT)
    if done.returncode != 0:
        raise SystemExit(f"placing failed (exit {done.returncode}); see {log}")
    placed = json.loads((logs / "place.result.json").read_text(encoding="utf-8"))
    # Blender writes the textures out again, larger; squeeze them back to Finish's sizes
    squeezed, _report = compress(placed_glb.read_bytes(), max_size=atlas, map_size=min(atlas, 1024),
                                 normal_size=atlas)
    placed_glb.write_bytes(squeezed)
    if args.parts:
        placed_glb.write_bytes(name_parts_lod(placed_glb.read_bytes(), lod_name(args.name, 0)))
        placed_glb.replace(lod0)
    else:
        write_lod(placed_glb, lod0, lod_name(args.name, 0))

    record = {"name": args.name, "source": str(args.source), "front": "+Z", "turned_deg": yaw,
              "scale": placed["scale"], "size_m": placed["size"], "floor_y": placed["low"][1],
              "pivot": "bottom centre", "atlas": atlas,
              "lods": [{"glb": lod0.name, "triangles": glb_triangles(lod0.read_bytes()), "atlas": atlas,
                        "bytes": lod0.stat().st_size}]}
    if args.paint_from is not None:
        record["painted_from"] = str(args.paint_from)
    if args.parts:
        record["parts"] = moving_parts(placed["parts"], yaw=yaw, scale=placed["scale"])
        lod0_parts = part_triangles(lod0.read_bytes())
        longest = max(placed["size"]) or 1.0
        shares = {name: size / longest for name, size in part_sizes(lod0.read_bytes()).items()}
        for part in record["parts"]:
            part["triangles"] = [lod0_parts.get(part["name"], 0)]
            part["floors"] = [0]
    for index, faces, lod_atlas in lod_plan(lods, atlas):
        if args.parts:
            # a kept mesh has no bake source but itself: decimate each part, keep UVs and pivots
            print(f"LOD{index}: {faces} triangles by decimation, {lod_atlas} px", flush=True)
            target = out / f"{args.name}_LOD{index}.glb"
            decimated = logs / f"LOD{index}.decimated.glb"
            decimate = {"mode": "decimate", "source": str(lod0.resolve()), "output": str(decimated.resolve()),
                        "targets": part_targets(lod0_parts, faces, shares=shares)}
            floors = part_floors(lod0_parts, faces, shares=shares)
            decimate_path = logs / f"LOD{index}.job.json"
            decimate_path.write_text(json.dumps(decimate, indent=2), encoding="utf-8")
            with (logs / f"LOD{index}.decimate.log").open("w", encoding="utf-8") as handle:
                done = subprocess.run(blender_command(blender, decimate_path), check=False, stdout=handle,
                                      stderr=subprocess.STDOUT)
            if done.returncode != 0:
                raise SystemExit(f"LOD{index} decimation failed (exit {done.returncode}); see logs/")
            squeezed, _report = compress(decimated.read_bytes(), max_size=lod_atlas,
                                         map_size=min(lod_atlas, 1024), normal_size=lod_atlas)
            decimated.write_bytes(name_parts_lod(squeezed, lod_name(args.name, index)))
            decimated.replace(target)
            counts = part_triangles(target.read_bytes())
            for part in record["parts"]:
                part["triangles"].append(counts.get(part["name"], 0))
                part["floors"].append(floors.get(part["name"], 0))
            record["lods"].append({"glb": target.name, "faces": faces, "atlas": lod_atlas,
                                   "triangles": glb_triangles(target.read_bytes()), "bytes": target.stat().st_size})
            continue
        print(f"LOD{index}: {faces} faces, {lod_atlas} px", flush=True)
        retopo = logs / f"LOD{index}.retopo.glb"
        detailed = logs / f"LOD{index}.detail.glb"
        target = out / f"{args.name}_LOD{index}.glb"
        for command, name in ((retopo_command(lod0, retopo, faces, lod_atlas, ANGLE, VOXEL, 0.25, 0.65, 1.45,
                                              blender=blender), "retopo"),
                              (bake_command(lod0, retopo, detailed, lod_atlas, blender=blender), "detail")):
            with (logs / f"LOD{index}.{name}.log").open("w", encoding="utf-8") as handle:
                done = subprocess.run(command, check=False, stdout=handle, stderr=subprocess.STDOUT)
            if done.returncode != 0:
                raise SystemExit(f"LOD{index} {name} failed (exit {done.returncode}); see logs/")
        retopo.unlink()
        # the bakes write uncompressed maps: as Finish does, JPEG at this LOD's atlas
        squeezed, _report = compress(detailed.read_bytes(), max_size=lod_atlas,
                                     map_size=min(lod_atlas, 1024), normal_size=lod_atlas)
        detailed.write_bytes(squeezed)
        write_lod(detailed, target, lod_name(args.name, index))
        record["lods"].append({"glb": target.name, "faces": faces, "atlas": lod_atlas,
                               "triangles": glb_triangles(target.read_bytes()), "bytes": target.stat().st_size})

    if args.glow:
        # last, on every LOD from its own paint: each LOD is baked or decimated from LOD0, and a LOD0 already painted
        # with its glow would hand the widened glow down to be widened again
        s = glow_settings(glow_argv(args))
        record["glow"] = list(args.glow)
        for lod in record["lods"]:
            path = out / lod["glb"]
            glowing, found = with_glow(path.read_bytes(), s)
            lod["glow_share"] = found.get("glow_share", 0.0)
            if "glow_cap" in found:
                lod["glow_cap"] = found["glow_cap"]
            if lod["glow_share"] > 0:
                squeezed, _report = compress(glowing, max_size=lod["atlas"], map_size=min(lod["atlas"], 1024),
                                             normal_size=lod["atlas"])
                path.write_bytes(squeezed)
                lod["bytes"] = path.stat().st_size
        print("glow: " + ", ".join(f"LOD{i} {lod['glow_share']:.1%}" for i, lod in enumerate(record["lods"])),
              flush=True)

    if args.collider == "box":
        box = collider_box(placed["size"])
        hull.write_bytes(box_glb(box, f"{args.name}_COL"))
        record["collider"] = {"kind": "box", **box, "glb": hull.name}
    elif args.collider == "hull":
        record["collider"] = {"kind": "hull", "glb": hull.name, "triangles": placed["hull_triangles"],
                              "box": collider_box(placed["size"])}
    else:
        record["collider"] = {"kind": "none"}

    licence = args.source.with_suffix(".provenance.json")
    if licence.is_file():
        shutil.copyfile(licence, out / f"{args.name}.provenance.json")
        record["provenance"] = f"{args.name}.provenance.json"
    record["problems"] = problems(record)
    record["seconds"] = round(time.time() - started, 1)
    (out / f"{args.name}.prop.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    size = " x ".join(f"{v:.2f}" for v in record["size_m"])
    print(f"{args.name}: {size} m (w x h x l), front +Z, "
          + ", ".join(f"LOD{i} {lod['triangles']}" for i, lod in enumerate(record["lods"]))
          + f", collider {record['collider']['kind']}", flush=True)
    for line in record["problems"]:
        print(f"check: {line}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
