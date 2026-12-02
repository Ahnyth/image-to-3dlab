#!/usr/bin/env python3
"""Find where a figure's hair is in its front picture, from the picture alone.

The game step's hair switch, the Hero chain's face seam and the glow rules each need to know which pixels of the
input picture are hair, and a colour rule cannot say it: hair often has the exact colour of a collar lining or a
hat band that touches it. This reads the hair from where it is joined to the face (see
`image_to_3dlab/hair_map.py`): no model, no download, a second or so per picture.

    python scripts/hair_map.py FIGURE_front.png --out maps/
    python scripts/hair_map.py FIGURE_front.png --face-box 340 290 430 420 --out maps/
    python scripts/hair_map.py ref/*_front.png --out maps/ --score

For each picture it writes `<stem>_hair.png` (the confidence, 0-255; 128 and over is hair) and
`<stem>_overlay.jpg` (the hair tinted green, the face's box yellow). A picture with a cut-out (alpha) uses it as
the figure; otherwise the backdrop is found from the picture's border. `--face-box` gives the face when it is
known (a rig's head joint projected into the picture); otherwise it is found from the skin.

`--score` measures each map against hand-made reference masks beside the picture: `<name>_hair.png` (255 hair,
0 not hair, 128 unsure and skipped) and `<name>_traps.png` (255 where something not hair has the hair's colour),
where `<name>` is the picture's stem without a trailing `_front`; it writes `hair_map_scores.md` (recall, precision
on sure pixels, share of the traps lit) into `--out`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from image_to_3dlab import hair_map as hm


def reference(picture: Path) -> tuple[Path, Path]:
    """The reference masks beside PICTURE: `<name>_hair.png` and `<name>_traps.png`, `<name>` its stem without a
    trailing `_front`."""
    name = picture.stem.removesuffix("_front")
    return picture.with_name(f"{name}_hair.png"), picture.with_name(f"{name}_traps.png")


def score_table(rows: list[tuple[str, dict]]) -> str:
    lines = ["| figure | hair px | recall | precision | traps lit | traps px |", "|---|---|---|---|---|---|"]
    for name, s in rows:
        traps = f"{100 * s['trap_share']:.2f} %" if "trap_share" in s else "-"
        lines.append(f"| {name} | {s['hair']} | {s['recall']:.3f} | {s['precision']:.3f} | {traps} | "
                     f"{s.get('traps', '-')} |")
    return "\n".join(lines) + "\n\nrecall: share of the reference hair lit; precision: share of the lit sure pixels " \
        "(hair or not hair, unsure skipped) that are hair; traps lit: share of the pixels of the hair's colour that " \
        "are not hair which the map lights.\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pictures", nargs="+", type=Path, help="front pictures of figures (PNG or JPG)")
    parser.add_argument("--out", type=Path, required=True, help="folder for the maps, overlays and scores")
    parser.add_argument("--face-box", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                        help="the face's box in picture pixels (one picture only); else found from the skin")
    parser.add_argument("--score", action="store_true",
                        help="measure each map against <name>_hair.png and <name>_traps.png beside the picture")
    args = parser.parse_args(argv)
    if args.face_box and len(args.pictures) > 1:
        parser.error("--face-box is for one picture")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for picture in args.pictures:
        rgb, alpha = hm.read_picture(picture)
        result = hm.hair_map(rgb, alpha, face_box=tuple(args.face_box) if args.face_box else None)
        Image.fromarray((result.confidence * 255).round().astype(np.uint8)).save(args.out / f"{picture.stem}_hair.png")
        Image.fromarray(hm.overlay(rgb, result)).save(args.out / f"{picture.stem}_overlay.jpg", quality=90)
        line = f"{picture.name}: {int(result.mask.sum())} hair pixels, face {result.face}"
        if result.notes:
            line += " (" + "; ".join(result.notes) + ")"
        if args.score:
            hair_path, traps_path = reference(picture)
            if not hair_path.exists():
                print(f"{picture.name}: no {hair_path.name} beside it, not scored", file=sys.stderr)
            else:
                truth = np.asarray(Image.open(hair_path).convert("L"))
                traps = np.asarray(Image.open(traps_path).convert("L")) > 127 if traps_path.exists() else None
                s = hm.score(result.mask, truth, traps)
                rows.append((hair_path.stem.removesuffix("_hair"), s))
                line += f"; recall {s['recall']:.3f}, precision {s['precision']:.3f}"
                if traps is not None:
                    line += f", traps lit {100 * s['trap_share']:.2f} %"
        print(line)
    if rows:
        (args.out / "hair_map_scores.md").write_text(score_table(rows), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
