"""The thinking part of `scripts/foreign_model.py`: which raw models become which game figures, and how.

A raw model made elsewhere (Hy3D, a shop, a sculpt) comes as one GLB: dense, painted, without a skeleton. Here it gets
its name and its settings (a figures file, or its folder's name and the defaults), the option lists of the tools that
finish it, and the table that says what came out. Nothing here starts a program.
"""

from __future__ import annotations

import html
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .glb_turn import build_glb, parse_glb

PICTURES = (".jpg", ".jpeg", ".png", ".webp")
GLTF_LETTERS = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue", "ß": "ss", "ø": "o",
                              "Ø": "O", "æ": "ae", "Æ": "Ae", "ł": "l", "Ł": "L"})
# What a generator's dense, painted model needs in the game step (AssetFurnace Support D375): more head or hand
# protection than this keeps every triangle there and the body pays; its normals are split along every facet, so they
# are smoothed before they are baked.
HEAD_PROTECT, HAND_PROTECT, NORMAL_SMOOTH = 0.01, 0.03, 62
CREASE = 20.0          # a prop's raw model keeps a hard edge whose sides' normals and faces both stand this far apart
# Without a skeleton: the voxel size of the remesh before the thinning, a share of the largest side. Finish's own 0.004
# (for a generator's broken surface) blurred a raw animal's eyes away, and thinning it without a remesh creased them.
PROP_VOXEL = 0.002
# How far off the raw model's own hard edge a thinned prop's edge may lie and still be made hard along it: game_ready's
# raw_crease_reach (0.0015 of the size) plus the remesh's voxel, which moves an edge by up to that much (round 43).
PROP_CREASE_REACH = 0.0035
SHAPE_TOLERANCE = 0.02              # a finer model's width and depth, at one height, may differ by this share


@dataclass
class Figure:
    """One raw model and what it shall become."""
    name: str
    source: Path
    height: float | None = None         # metres; a figure with a skeleton gets 1.8 when nothing is given
    rig: bool = True                    # False: no skeleton (an animal, a thing), the prop route
    rigged: Path | None = None          # a model that already has its skeleton: the rig stage is left out
    fine: Path | None = None            # the same model with many more triangles: the normal map is baked from it
    triangles: int = 14200
    atlas: int = 2048
    game_texture: int = 1024
    glow: list = field(default_factory=list)
    glow_max_width: int = 0
    glow_not_on_head: bool = False
    glow_gap: float = 3
    glow_own_paint: bool = True         # its paint is sharp already: it stays, and the accents glow in it
    fingers: str = "merge"
    front: str = "+z"                   # where a figure without a skeleton looks now
    options: list = field(default_factory=list)   # more options for game_ready.py (prop_ready.py without a skeleton)
    drawing: Path | None = None         # the picture it was made from, for the report


PATHS = ("source", "rigged", "fine", "drawing")
FIELDS = {f for f in Figure.__dataclass_fields__} | {"folder", "note"}


def remembered(name: str, folder: Path, state: dict) -> Figure:
    """The figure an earlier run made in FOLDER, from what it wrote down (STATE): its settings, or (an older version
    wrote none) what its finish step was given."""
    settings = state.get("figure")
    if settings is None:
        given = ((state.get("steps") or {}).get("finish") or {}).get("fingerprint", {}).get("options", {})
        settings = {"source": given.get("source") or folder / "input" / "source.glb",
                    "rig": given.get("rig", "True") == "True"}
    known = {k: v for k, v in settings.items() if k in Figure.__dataclass_fields__ and k != "name"}
    return Figure(name, **{k: Path(v) if k in PATHS and v else v for k, v in known.items()})


def ascii_name(text: str) -> str:
    """TEXT as a file name every tool reads: ASCII letters, digits and _ only ("02 Jäger - Süd" -> 02_jaeger_sued)."""
    plain = unicodedata.normalize("NFKD", text.translate(GLTF_LETTERS)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", plain.lower()).strip("_") or "model"


def find_models(paths: list[Path]) -> list[Path]:
    """Every GLB named in PATHS or lying in a folder of PATHS, each once, in the folders' order."""
    found = []
    for path in paths:
        path = Path(path)
        if path.is_dir():
            found += sorted(p for p in path.rglob("*") if p.suffix.lower() == ".glb")
        elif path.is_file():
            found.append(path)
        else:
            raise ValueError(f"not found: {path}")
    return list(dict.fromkeys(p.resolve() for p in found))


def picture_folder(model: Path, up: int = 3) -> Path | None:
    """The nearest folder above MODEL (at most UP steps) that holds pictures: a figure's own folder."""
    for folder in list(model.parents)[:up]:
        if any(p.suffix.lower() in PICTURES for p in folder.iterdir()):
            return folder
    return None


def front_picture(folder: Path | None) -> Path | None:
    """The front picture in FOLDER (front, vorne), else its only picture."""
    if folder is None:
        return None
    pictures = sorted(p for p in folder.iterdir() if p.suffix.lower() in PICTURES)
    for word in ("front", "vorne"):
        for picture in pictures:
            if word in picture.stem.lower():
                return picture
    return pictures[0] if len(pictures) == 1 else None


def read_figures(path: Path) -> list[dict]:
    """The figures of a figures file, each with the file's "defaults" and its paths made absolute (they are relative
    to the file). A figure names its raw model with "source", or with "folder" the folder it lies in."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    base = Path(path).resolve().parent
    out, names = [], set()
    for entry in data["figures"]:
        entry = {**data.get("defaults", {}), **entry}
        strange = sorted(set(entry) - FIELDS)
        if strange:
            raise ValueError(f"{Path(path).name}: {entry.get('name', '?')} has settings this does not know: "
                             f"{', '.join(strange)} (known: {', '.join(sorted(FIELDS))})")
        if not entry.get("name") or ascii_name(entry["name"]) != entry["name"]:
            raise ValueError(f"{Path(path).name}: a figure needs a \"name\" of a-z, 0-9 and _, not "
                             f"{entry.get('name')!r}")
        if entry["name"] in names:
            raise ValueError(f"{Path(path).name}: two figures are named {entry['name']}")
        names.add(entry["name"])
        for key in (*PATHS, "folder"):
            if entry.get(key):
                entry[key] = (base / entry[key]).resolve()
        if "source" not in entry:
            if "folder" not in entry:
                raise ValueError(f"{Path(path).name}: {entry['name']} names neither \"source\" nor \"folder\"")
            fine = entry.get("fine")
            models = [p for p in find_models([entry["folder"]]) if p != fine] if entry["folder"].is_dir() else []
            if len(models) != 1:
                raise ValueError(f"{entry['name']}: {len(models)} GLB files in {entry['folder']}, one is needed "
                                 "(name it with \"source\")")
            entry["source"] = models[0]
        entry.pop("note", None)                            # words for the person who edits the file
        folder = entry.pop("folder", None) or picture_folder(entry["source"])
        entry.setdefault("drawing", front_picture(folder) if folder and folder.is_dir() else None)
        out.append(entry)
    return out


def plan(models: list[Path], figures: list[dict] | None = None, only: list[str] | None = None,
         rigged: Path | None = None) -> tuple[list[Figure], list[Path]]:
    """(the figures to make, the models left out). With a figures file only the models it names are made, in its order;
    without one every model is, named after its own picture folder, else its parent folder, else its file."""
    left = []
    if figures is not None:
        listed = [Figure(**entry) for entry in figures]
        wanted = set(models)
        out = [f for f in listed if not models or f.source in wanted]
        left = [m for m in models if m not in {f.source for f in listed} | {f.fine for f in listed}]
    else:
        out, names = [], set()
        for model in models:
            folder = picture_folder(model)
            name = ascii_name(folder.name if folder else model.stem)
            base, number = name, 2
            while name in names:
                name, number = f"{base}_{number}", number + 1
            names.add(name)
            out.append(Figure(name, model, drawing=front_picture(folder)))
    if only:
        unknown = sorted(set(only) - {f.name for f in out})
        if unknown:
            raise ValueError(f"no figure named {', '.join(unknown)}; there are {', '.join(f.name for f in out)}")
        out = [f for f in out if f.name in only]
    if rigged is not None:
        if len(out) != 1:
            raise ValueError(f"--rigged gives one figure its skeleton, but {len(out)} are to be made (use --only, or "
                             "\"rigged\" in the figures file)")
        out[0].rigged = Path(rigged).resolve()
    for figure in out:
        if figure.fingers not in ("keep", "merge"):
            raise ValueError(f"{figure.name}: fingers is keep or merge, not {figure.fingers}")
        for key in PATHS:
            path = getattr(figure, key)
            if path is not None and not Path(path).is_file():
                raise ValueError(f"{figure.name}: its {key} is not there: {path}")
    return out, left


# An accent worth a glow: paint as strong and bright as this, of one hue, over more than a trace of the surface and less
# than a part of it. Measured on ten raw Hy3D figures: the hues their owner wanted to glow hold 0.10-2.1 %, skin, cloth
# and metal next to none of this paint.
GLOW_STRONG, GLOW_BRIGHT = 0.6, 0.8
GLOW_SHARE = (0.0008, 0.04)
HUE_STEP = 15                       # degrees; neighbouring steps with paint in them are one colour


def suggest_glow(model, samples: int = 200_000) -> list[str]:
    """The colours of MODEL's paint (a `colour_compare.Model`) that look like glowing accents, the most first: a
    suggestion for a person to correct, since a red scarf can look like one too."""
    import colorsys

    from .figure_check import _sample

    tri = model.positions[model.faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    if not area.sum():
        return []
    rng = np.random.default_rng(0)
    at = rng.random((samples, 2))
    at[at.sum(1) > 1] = 1 - at[at.sum(1) > 1]
    paint = _sample(model, rng.choice(len(area), samples, p=area / area.sum()), np.c_[1 - at.sum(1), at])
    most, least = paint.max(1), paint.min(1)
    paint = paint[(most >= GLOW_BRIGHT) & (most - least >= GLOW_STRONG * most)]
    hue = np.array([colorsys.rgb_to_hsv(*c)[0] * 360 for c in paint])
    steps = 360 // HUE_STEP
    count = np.bincount((hue // HUE_STEP).astype(int) % steps, minlength=steps) if len(hue) else np.zeros(steps, int)
    held = count > samples * GLOW_SHARE[0] / 8
    if held.all():
        return []
    start = int(np.flatnonzero(~held)[0])                      # begin at a gap, so red is not cut in two at 360 degrees
    groups, group = [], []
    for k in [(start + i) % steps for i in range(steps + 1)]:
        if held[k]:
            group.append(k)
        elif group:
            groups.append(group)
            group = []
    found = []
    for group in groups:
        share = count[group].sum() / samples
        if GLOW_SHARE[0] <= share <= GLOW_SHARE[1]:
            mine = paint[np.isin((hue // HUE_STEP).astype(int) % steps, group)]
            found.append((share, "#" + "".join(f"{round(v * 255):02x}" for v in np.median(mine, axis=0))))
    return [colour for _, colour in sorted(found, reverse=True)]


def suggested_figures(figures: list[Figure], base: Path, say=lambda text: None) -> dict:
    """A first figures file (for the folder BASE) for a person to correct: every figure with its name and its model, the
    default height, and the glow its paint suggests; a "note" says what is only suggested."""
    import os

    from .colour_compare import read_model

    entries = []
    for figure in figures:
        try:
            glow = suggest_glow(read_model(figure.source))
            note = ("glow: suggested from the paint, take out what should not glow; " if glow else
                    "glow: no accent found in the paint; ") + "height: the default, not measured"
        except Exception as error:                              # an unreadable file is named when it is made
            glow, note = [], f"its paint could not be read ({error}); height: the default"
        try:
            source = Path(os.path.relpath(figure.source, base)).as_posix()
        except ValueError:                                      # on another drive
            source = str(figure.source)
        entries.append({"name": figure.name, "source": source, "height": 1.8, "glow": glow, "note": note})
        say(f"{figure.name}: glow {', '.join(glow) or 'none'}")
    return {"about": "Written by foreign_model.py --write-figures, for a person to correct: names, heights in metres and "
                     "glow colours are suggestions. An animal or a thing without a person's skeleton takes \"rig\": false.",
            "defaults": {"glow_max_width": 4, "glow_not_on_head": True}, "figures": entries}


def game_options(figure: Figure, fine: Path | None = None) -> list[str]:
    """`game_ready.py`'s options for FIGURE: paint from the raw model, the normal map from FINE (the finer model, in
    the raw one's place) or the raw one."""
    own = ["--glow-own-paint"] if figure.glow and figure.glow_own_paint and "--glow-own-paint" not in figure.options else []
    out = ["--height", f"{figure.height or 1.8:g}", "--atlas", str(figure.atlas),
           "--game-texture", str(figure.game_texture), "--readability", "auto",
           "--decimate-to", str(figure.triangles), "--head-protect", f"{HEAD_PROTECT:g}",
           "--hand-protect", f"{HAND_PROTECT:g}", "--drop-hidden", "--fingers", figure.fingers,
           "--colour-from", str(figure.source), "--normal-from", str(fine or figure.source),
           "--normal-smooth", f"{NORMAL_SMOOTH:g}"]
    return out + glow_options(figure) + own + [str(o) for o in figure.options]


def glow_options(figure: Figure) -> list[str]:
    if not figure.glow:
        return []
    out = [item for colour in figure.glow for item in ("--glow", colour)]
    if figure.glow_max_width:
        out += ["--glow-max-width", str(figure.glow_max_width)]
    if figure.rig and figure.glow_not_on_head:
        out += ["--glow-not-on-head"]
    return out


def prop_options(figure: Figure) -> list[str]:
    """`prop_ready.py`'s options for a FIGURE without a skeleton: one level, no collider (a game puts its own on)."""
    size = ["--height", f"{figure.height:g}"] if figure.height else []
    return ["--name", figure.name, f"--front={figure.front}", *size, "--lods", "", "--collider", "none",
            *glow_options(figure), *[str(o) for o in figure.options]]


# --- the finer model -------------------------------------------------------------------------------------------------

def bounds(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(lowest, highest) corner of a GLB's triangles in its scene."""
    from .colour_compare import read_model

    model = read_model(path)
    points = model.positions[np.unique(model.faces)]
    return points.min(0), points.max(0)


def fit_fine(raw: tuple, fine: tuple, tolerance: float = SHAPE_TOLERANCE) -> tuple[float, np.ndarray]:
    """(scale, shift) that puts the FINE model's box on the RAW one's. Raises ValueError, naming both sizes, when the
    two are not one shape: at one height their width or depth differs by more than TOLERANCE of the height."""
    (raw_low, raw_high), (fine_low, fine_high) = raw, fine
    raw_size, fine_size = raw_high - raw_low, fine_high - fine_low
    scale = float(raw_size[1] / max(float(fine_size[1]), 1e-12))
    apart = np.abs(fine_size * scale - raw_size) / raw_size[1]
    if apart.max() > tolerance:
        def words(size):
            return " x ".join(f"{v:.3f}" for v in size / size[1])
        raise ValueError(f"the finer model is not the same shape: at height 1 the raw model measures {words(raw_size)} "
                         f"and the finer one {words(fine_size)} (width x height x depth)")
    return scale, (raw_low + raw_high) / 2 - scale * (fine_low + fine_high) / 2


def moved_glb(glb: bytes, scale: float, shift) -> bytes:
    """GLB with everything in its scene scaled by SCALE and then moved by SHIFT (one node above the scene's)."""
    doc, binary = parse_glb(glb)
    scene = doc["scenes"][doc.get("scene", 0)]
    doc["nodes"].append({"name": "fitted", "children": scene["nodes"], "scale": [float(scale)] * 3,
                         "translation": [float(v) for v in shift]})
    scene["nodes"] = [len(doc["nodes"]) - 1]
    return build_glb(doc, binary)


def smoothed_glb(glb: bytes, degrees: float = NORMAL_SMOOTH, crease: float | None = CREASE) -> bytes:
    """GLB shaded smooth below DEGREES: each corner's normal is the mean of the triangles round its point that face
    nearly its own way. A generator's file splits its normals at every facet and UV seam, and a bake takes every split
    over as a line (`game_ready.py --normal-smooth` does the same for a figure with a skeleton). Its own hard edges
    stay: a triangle whose normal at the point stood CREASE degrees or more from the corner's in the file, where the two
    bend CREASE degrees or more, is left out (a plate's rim, a claw; None: none stay). For baking from only: every
    triangle gets its own three points."""
    import scipy.sparse as sp

    from .figure_tidy import _weld, read_accessor

    doc, binary = parse_glb(glb)
    data = bytearray(binary)

    def added(values: np.ndarray, kind: str) -> int:
        data.extend(b"\0" * (-len(data) % 4))
        raw = values.astype(np.float32).tobytes()
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(data), "byteLength": len(raw)})
        data.extend(raw)
        doc["accessors"].append({"bufferView": len(doc["bufferViews"]) - 1, "componentType": 5126,
                                 "count": len(values), "type": kind})
        return len(doc["accessors"]) - 1

    for prim in (p for mesh in doc["meshes"] for p in mesh["primitives"]):
        attrs = prim["attributes"]
        points = read_accessor(doc, binary, attrs["POSITION"]).astype(np.float64)
        faces = (read_accessor(doc, binary, prim["indices"]).astype(np.int64) if "indices" in prim
                 else np.arange(len(points))).reshape(-1, 3)
        group, _ = _weld(points, 1e-5 * max(float(np.ptp(points, axis=0).max()), 1e-12))
        given = read_accessor(doc, binary, attrs["NORMAL"]).astype(np.float64) if "NORMAL" in attrs else None
        if given is not None:
            given /= np.maximum(np.linalg.norm(given, axis=1, keepdims=True), 1e-30)
        tri = points[faces]
        area = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        unit = area / np.maximum(np.linalg.norm(area, axis=1, keepdims=True), 1e-30)
        corner = group[faces].ravel()                                      # each corner's point ...
        flat_of = faces.ravel().__getitem__                                # ... its vertex in the file
        owner = np.repeat(np.arange(len(faces)), 3)                        # ... and triangle
        at = sp.csr_matrix((np.ones(len(corner)), (corner, owner)), shape=(int(group.max()) + 1, len(faces)))
        normal = np.zeros((len(corner), 3))
        for start in range(0, len(corner), 300_000):                       # in pieces: a finer model has millions
            round_it = at[corner[start:start + 300_000]].tocoo()           # every triangle round each corner's point
            row = round_it.row + start
            facing = (unit[owner[row]] * unit[round_it.col]).sum(1)
            near = facing > np.cos(np.radians(degrees))
            if crease is not None and given is not None:              # the file's own hard edge stays hard
                theirs = faces[round_it.col]
                at_point = theirs[np.arange(len(row)), np.argmax(group[theirs] == corner[row][:, None], axis=1)]
                split = (given[flat_of(row)] * given[at_point]).sum(1) <= np.cos(np.radians(crease))
                near &= ~(split & (facing <= np.cos(np.radians(crease))))
            np.add.at(normal, row[near], area[round_it.col[near]])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
        flat = faces.ravel()
        fresh = {"POSITION": added(points[flat], "VEC3"), "NORMAL": added(normal, "VEC3")}
        if "TEXCOORD_0" in attrs:
            fresh["TEXCOORD_0"] = added(read_accessor(doc, binary, attrs["TEXCOORD_0"])[flat], "VEC2")
        stored = points.astype(np.float32)
        doc["accessors"][fresh["POSITION"]] |= {"min": stored.min(0).tolist(), "max": stored.max(0).tolist()}
        prim["attributes"] = fresh
        prim.pop("indices", None)
    doc["buffers"][0]["byteLength"] = len(data)
    return build_glb(doc, bytes(data))


# --- what a model is ---------------------------------------------------------------------------------------------

def mesh_facts(path: Path) -> dict:
    """What a GLB holds: triangles, points, loose pieces (and the small ones' triangles), open edges, size, textures,
    joints, and whether its skin weights are sound."""
    import scipy.sparse as sp

    from .colour_compare import read_model
    from .figure_tidy import read_accessor
    from .glb_stats import file_stats

    model = read_model(path)
    points, faces = model.positions, model.faces
    size = np.ptp(points[np.unique(faces)], axis=0)
    _, group = np.unique(np.round(points / max(float(size.max()), 1e-12) * 1e5).astype(np.int64), axis=0,
                         return_inverse=True)
    joined = group.ravel()[faces]
    joined = joined[(joined[:, 0] != joined[:, 1]) & (joined[:, 1] != joined[:, 2]) & (joined[:, 0] != joined[:, 2])]
    edges = np.sort(np.concatenate([joined[:, [0, 1]], joined[:, [1, 2]], joined[:, [2, 0]]]), axis=1)
    edges, count = np.unique(edges, axis=0, return_counts=True)
    total = int(group.max()) + 1
    _, label = sp.csgraph.connected_components(
        sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(total, total)), directed=False)
    pieces = np.bincount(label[joined[:, 0]])
    pieces = np.sort(pieces[pieces > 0])[::-1]
    out = {"triangles": len(faces), "points": total, "pieces": len(pieces), "small_pieces": pieces[1:9].tolist(),
           "open_edges": int((count == 1).sum()), "size": [round(float(v), 3) for v in size],
           "low": [round(float(v), 4) for v in points.min(0)], "bytes": Path(path).stat().st_size}
    stats = file_stats(path)
    out["textures"] = sorted({f"{t['width']}" for t in stats.get("textures", []) if t.get("width")})
    doc, binary = parse_glb(Path(path).read_bytes())
    out["materials"] = len(doc.get("materials", []))
    if doc.get("skins"):
        joints = len(doc["skins"][0]["joints"])
        wrong = 0
        for prim in (p for m in doc["meshes"] for p in m["primitives"] if "WEIGHTS_0" in p["attributes"]):
            j, w = (read_accessor(doc, binary, prim["attributes"][k]) for k in ("JOINTS_0", "WEIGHTS_0"))
            w = w / (1.0 if w.dtype.kind == "f" else np.iinfo(w.dtype).max)
            ok = np.isfinite(w).all(1) & (w >= 0).all(1) & (np.abs(w.sum(1) - 1) < 0.01) & ((j < joints) | (w == 0)).all(1)
            wrong += int((~ok).sum())
        out |= {"skins": len(doc["skins"]), "joints": joints, "points_with_bad_weights": wrong}
    return out


# --- the report ----------------------------------------------------------------------------------------------------

COLUMNS = (("status", "result"), ("triangles", "triangles"), ("joints", "bones"), ("size", "size (m)"),
           ("textures", "texture"), ("megabytes", "MB"), ("legs", "between the legs"), ("glow", "glow"),
           ("spill", "halo on other parts"), ("check", "check"), ("minutes", "minutes"))


def row(figure: Figure, state: dict) -> dict:
    """One figure's line in the table, from what its run wrote down (STATE: rig, finish, check or failed)."""
    facts, tidy = state.get("facts") or {}, state.get("tidy") or {}
    legs, gap = tidy.get("between_legs") or {}, tidy.get("glow_gap") or {}
    parts = legs.get("parts") or [{}]
    check = state.get("check") or {}
    out = {"name": figure.name, "status": state.get("status", "not started"), "why": state.get("why", ""),
           "triangles": facts.get("triangles"), "joints": facts.get("joints", "none" if facts else None),
           "size": " x ".join(f"{v:.2f}" for v in facts["size"]) if facts else None,
           "textures": ", ".join(facts.get("textures", [])) or None,
           "megabytes": round(facts["bytes"] / 1e6, 1) if facts else None,
           "legs": (f"folds {parts[0]['folds_before']} -> {parts[0]['folds_after']}" if legs.get("changed")
                    else legs.get("why")),
           "glow": (f"{state['glow_share']:.2%} of the paint" if state.get("glow_share") else "none") if facts else None,
           "spill": (f"{gap['spill_before']:.1%} -> {gap['spill_after']:.1%}" if "spill_before" in gap else None),
           "check": check.get("words"), "minutes": round(state.get("seconds", 0) / 60, 1) or None}
    return {k: v for k, v in out.items() if v not in (None, "")}


VERDICTS = ("ready", "look", "failed")          # what a program reads in report.json; nothing else is ever written there


def verdict(state: dict) -> tuple[str, str]:
    """(one of VERDICTS, why in plain words: empty when ready) for what a figure's run wrote down."""
    status, check = state.get("status"), state.get("check") or {}
    if status == "finished":
        doubts = check.get("doubts")
        if doubts is None:                                 # written down by an older version
            doubts = [*check.get("failed", []), *check.get("look", [])]
        return ("look", "; ".join(str(d) for d in doubts)) if doubts else ("ready", "")
    if status == "failed":
        return "failed", state.get("why") or "it stopped without saying why"
    return "failed", "not finished yet: " + ("only its skeleton is made" if status == "rigged" else "nothing is made")


def summary(names: list[str], states: dict[str, dict]) -> str:
    """The batch in one line: "8 ready, 1 to look at: monk (why), 1 failed: guard (why)"."""
    groups: dict[str, list[str]] = {"to look at": [], "failed": [], "not finished yet": []}
    ready = 0
    for name in names:
        state = states.get(name, {})
        word, why = verdict(state)
        if word == "ready":
            ready += 1
        elif word == "look":
            groups["to look at"].append(f"{name} ({why})")
        elif state.get("status") == "failed":
            groups["failed"].append(f"{name} ({why})")
        else:
            groups["not finished yet"].append(name)
    return ", ".join([f"{ready} ready", *(f"{len(g)} {words}: {', '.join(g)}" for words, g in groups.items() if g)])


def write_report(folder: Path, figures: list[Figure], states: dict[str, dict], title: str = "Foreign models",
                 overview: Path | None = None) -> Path:
    """`index.html` (the verdicts, one line a figure beside its check page) and `report.json` in FOLDER.

    Other programs read report.json: each of "figures" has "verdict" (one of VERDICTS), "why" (empty when ready) and
    "file" (the finished GLB's full path, empty when failed); beside them "overview" (the OVERVIEW picture's full path,
    empty without one) and "summary" (`summary`, the run's last printed line)."""
    import os

    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for figure in figures:
        state = states.get(figure.name, {})
        word, why = verdict(state)
        file = str(Path(state["glb"]).resolve()) if word != "failed" and state.get("glb") else ""
        rows.append(row(figure, state) | {"verdict": word, "why": why, "file": file})
    line = summary([f.name for f in figures], states)
    (folder / "report.json").write_text(json.dumps(
        {"summary": line, "overview": str(Path(overview).resolve()) if overview else "",
         "figures": [r | {"details": states.get(r["name"], {})} for r in rows]}, indent=1, default=str),
        encoding="utf-8")

    def link(path, words) -> str:
        shown = Path(os.path.relpath(path, folder)).as_posix() if path else ""
        return f"<a href='{html.escape(shown)}'>{html.escape(words)}</a>" if path else html.escape(words)

    lines = []
    for figure, entry in zip(figures, rows):
        state = states.get(figure.name, {})
        colour = {"ready": "#3fa34d", "look": "#e0951a"}.get(
            entry["verdict"], "#e04848" if entry["status"] == "failed" else "#8090a0")
        shown = entry["verdict"] if entry["status"] in ("finished", "failed") else entry["status"]
        cells = [f"<td style='color:{colour}'>{html.escape(shown)}"
                 + (f"<br><small>{html.escape(entry['why'])}</small>" if entry["why"] else "") + "</td>"]
        for key, _ in COLUMNS[1:]:
            text = str(entry.get(key, ""))
            cells.append(f"<td>{link((state.get('check') or {}).get('page'), text) if key == 'check' and text else html.escape(text)}</td>")
        lines.append(f"<tr><th>{link(state.get('glb'), figure.name)}</th>{''.join(cells)}</tr>")
    head = "".join(f"<th>{html.escape(words)}</th>" for _, words in COLUMNS)
    picture = f"<img src='{html.escape(Path(os.path.relpath(overview, folder)).as_posix())}'>" if overview else ""
    (folder / "index.html").write_text(
        f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title><style>body{{background:#141416;"
        "color:#e8e8ea;font:14px system-ui;margin:16px}table{border-collapse:collapse}td,th{border:1px solid #333;"
        "padding:4px 8px;text-align:left;vertical-align:top}a{color:#7ab8ff}small{color:#aab}img{max-width:100%}</style>"
        f"<h1>{html.escape(title)}</h1><p>{html.escape(line)}</p>{picture}<table><tr><th>figure</th>{head}</tr>{''.join(lines)}</table>", encoding="utf-8")
    return folder / "index.html"
