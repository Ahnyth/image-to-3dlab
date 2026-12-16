"""One picture for a whole batch of figures (`scripts/foreign_model.py`): what a person has to look at, and nothing else.

Per figure the raw model and the finished one from the front, the finished one from the back and in the pose its skin
moves worst in, its name, its triangles and one verdict: "ready", "look: why" or "failed: why". Where a check doubts
something, a close picture of exactly that place stands beside them. Drawn by `figure_check.draw`: no Blender, no
graphics card.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import colour_compare as cc
from . import figure_check as fc

TILE = 300                                      # pixels a side
DARK, LINE = (18, 18, 20), (60, 60, 66)
COLOURS = {"ready": (80, 190, 100), "look": (240, 165, 40), "failed": (235, 80, 80), "waiting": (150, 150, 160)}
FRONTS = {"+z": (0.0, 0.0, 1.0), "-z": (0.0, 0.0, -1.0), "+x": (1.0, 0.0, 0.0), "-x": (-1.0, 0.0, 0.0)}
WORDS = {"neck ring": "a hard line runs round the neck", "face seam": "a seam shows at the face",
         "dark strokes under the jaw": "more dark strokes under the jaw than on the raw model",
         "jagged outline": "the head's outline is more jagged than the raw model's",
         "loose flakes": "more loose bits round the head than on the raw model"}


# --- what the checks doubt, in plain words ---------------------------------------------------------------------------

def placed(raw: cc.Model, figure: fc.Figure) -> fc.Figure:
    """The RAW model at the finished FIGURE's size and place, so both are measured in one frame."""
    p, q = raw.positions[np.unique(raw.faces)], figure.model.positions[np.unique(figure.model.faces)]
    scale = float(np.ptp(q[:, 1]) / max(float(np.ptp(p[:, 1])), 1e-12))
    shift = (q.min(0) + q.max(0)) / 2 - scale * (p.min(0) + p.max(0)) / 2
    return fc.Figure(cc.Model(raw.positions * scale + shift, raw.uvs, raw.faces, raw.part, raw.textures), {}, [], None)


def doubts(checked: fc.Checked, raw: cc.Model | None = None, game: dict | None = None) -> list[tuple]:
    """[(plain words, the check's Result or None)]: what a person should look at on a CHECKED figure.

    A hint that the RAW model shows as well (spiky hair reads as a jagged outline) is how it was sculpted, not a fault;
    GAME is the game step's own report (patches in another colour, what an engine would trip over)."""
    out = []
    hints = [r for r in checked.results if r.status == "look" and r.name in fc.LOOKS]
    if hints and raw is not None and checked.head is not None:
        there = placed(raw, checked.figure)
        before = {r.name: r for r in fc._head_checks(there, checked.head, fc.head_views(there, checked.head))}
        worse = {r.name for r in fc.against(hints, before) if r.status == "fail"}
        hints = [r for r in hints if r.name in worse or r.name not in before]
    torn = any(r.name == "skin in motion" and r.status in ("fail", "look") and " hand" in r.message
               for r in checked.results)
    for r in checked.results:
        if r.name == "fingers" and torn:                   # patches of the hand hang on another bone: no count is true
            continue
        if r.status not in ("fail", "look") or (r.name in fc.LOOKS and r.status == "look" and r not in hints):
            continue
        if r.name == "fingers":
            words = ("a hand with a finger too many" if r.status == "fail" else "fingers missing or grown together")
            words += f" ({r.value})"
        elif r.name == "holes in motion":
            words = f"{r.value} see-through pixels when it moves"
        else:
            words = WORDS.get(r.name, r.message)
        out.append((words, r))
    game = game or {}
    patches = (game.get("colour_check") or {}).get("patches") or []
    if patches:
        out.append((f"{len(patches)} patch(es) in another colour than the raw model", None))
    return out + [(str(p), None) for p in game.get("problems") or []]


# --- one figure's pictures -------------------------------------------------------------------------------------------

def view(model: cc.Model, direction, size: int = TILE) -> Image.Image:
    p = model.positions[np.unique(model.faces)]
    shown = fc.draw(fc.Figure(model, {}, [], None), "", direction, (p.min(0) + p.max(0)) / 2,
                    0.52 * float(np.ptp(p, axis=0).max()), size)
    return Image.fromarray((np.clip(shown.lit, 0, 1) * 255).astype(np.uint8))


def close_picture(checked: fc.Checked, found: list[tuple], patches: Path | None = None) -> Image.Image | None:
    """The place the first of the DOUBTS names, close up and circled; None when the pose picture shows it already."""
    for _, result in found:
        if result is None:
            if patches is not None and Path(patches).is_file():
                return Image.open(patches).convert("RGB")
            continue
        if result.name == "fingers":
            hands = checked.views.get("hands", {})
            side = [s for s in ("left", "right") if f"{s} hand closed" not in result.value
                    and f"{s} hand {fc.FINGERS} " not in result.value] or ["left"]
            return fc.sheet({k: v for k, v in hands.items() if k.startswith(side[0])}, [], columns=2)
        views = checked.views.get("head", {})
        for name, _ in result.spots:
            if name in views:
                return fc.sheet({name: views[name]}, result.spots)
    return None


def save(pictures: dict[str, Image.Image | None], folder: Path) -> dict[str, str]:
    """{label: file} of one figure's PICTURES, written into FOLDER."""
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for number, (label, picture) in enumerate(pictures.items()):
        if picture is None:
            continue
        file = folder / f"overview_{number}.png"
        picture.convert("RGB").save(file)
        out[label] = str(file)
    return out


# --- the whole batch -------------------------------------------------------------------------------------------------

def _fitted(path: str | None, size: int) -> Image.Image:
    out = Image.new("RGB", (size, size), DARK)
    if path and Path(path).is_file():
        with Image.open(path) as stored:
            picture = stored.convert("RGB")
        picture.thumbnail((size, size), Image.LANCZOS)
        out.paste(picture, ((size - picture.width) // 2, (size - picture.height) // 2))
    return out


def overview(path: Path, entries: list[dict], line: str, tile: int = TILE) -> Path:
    """The batch's one picture at PATH: LINE (the summary) on top, then a cell for each of ENTRIES ({"name", "facts",
    "verdict", "why", "tiles": {label: file}}), those with a doubt first. "waiting" is a figure no step has failed on,
    only its turn has not come (the skeletons are made first, on the graphics card)."""
    order = {"failed": 0, "look": 1, "waiting": 2, "ready": 3}
    entries = sorted(entries, key=lambda e: order[e["verdict"]])
    across = 1 if len(entries) <= 3 else 2 if len(entries) <= 16 else 3
    most = max([len(e["tiles"]) for e in entries] + [4])
    font, small = ImageFont.load_default(22), ImageFont.load_default(16)
    wide = most * tile
    letters = wide // 9                                                    # of the small font in one line
    whys = [textwrap.wrap(e["why"], letters) for e in entries]
    heads = [34 + 20 * len(w) for w in whys]
    rows = [range(i, min(i + across, len(entries))) for i in range(0, len(entries), across)]
    tall = [max(heads[i] for i in r) + tile + 14 for r in rows]
    top = textwrap.wrap(line, (wide * across) // 11) or [""]
    out = Image.new("RGB", (across * wide + (across + 1) * 12, 20 + 28 * len(top) + sum(tall) + 12), DARK)
    pen = ImageDraw.Draw(out)
    for i, words in enumerate(top):
        pen.text((12, 10 + 28 * i), words, font=font, fill=(235, 235, 238))
    y = 20 + 28 * len(top)
    for row, height in zip(rows, tall):
        for column, i in enumerate(row):
            entry, x = entries[i], 12 + column * (wide + 12)
            colour = COLOURS[entry["verdict"]]
            pen.rectangle((x - 5, y, x + wide + 4, y + height - 8), outline=colour if entry["verdict"] in ("look", "failed") else LINE,
                          width=3 if entry["verdict"] in ("look", "failed") else 1)
            pen.text((x + 4, y + 4), entry["name"], font=font, fill=(235, 235, 238))
            at = x + 16 + pen.textlength(entry["name"], font=font)
            pen.text((at, y + 4), entry["verdict"], font=font, fill=colour)
            pen.text((at + 12 + pen.textlength(entry["verdict"], font=font), y + 9), entry.get("facts", ""), font=small,
                     fill=(150, 150, 160))
            for k, words in enumerate(whys[i]):
                pen.text((x + 4, y + 32 + 20 * k), words, font=small, fill=colour)
            for k, (label, file) in enumerate(entry["tiles"].items()):
                out.paste(_fitted(file, tile - 4), (x + k * tile + 2, y + heads[i]))
                pen.text((x + k * tile + 8, y + heads[i] + 4), label, font=small, fill=(255, 240, 120))
        y += height
    path.parent.mkdir(parents=True, exist_ok=True)
    out.save(path, quality=88)
    return path
