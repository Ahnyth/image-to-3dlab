#!/usr/bin/env python3
"""Make a rigged character game-ready: one clean mesh, one texture, real size, engine bone names.

The auto-rig's GLB is a good start, but a game engine wants more: one material with one texture
instead of three, the real height with the feet on the floor, bone names its humanoid avatar
understands, and at most four bones per vertex. This does it in one go and keeps every move in
the file:

1. Clean the mesh: weld split vertices, delete tiny floating bits, turn inside-out parts the
   right way, mark hard edges by angle.
2. One texture atlas (`--atlas`, 1024 by default): new UVs, the colour baked from the old
   textures. The normal map's detail goes into the colour as soft light from above
   (`--no-shade` leaves it out), so the model needs no normal map. A close-up version (a menu, a
   hero stage) can have one anyway: `--normal-from` bakes it from the finer raw model, and
   `--soft-edges` keeps the triangles from showing.
3. Optional, for figures that are small on screen: `--readability` (0 to 1, or `auto`) lifts the
   darkest tones and spreads the light ones; `auto` takes as much as the figure allows before
   lit skin or a light plate washes out. `--glow COLOUR` (repeatable) finds that colour's
   accents, widens them by `--glow-width` texels and makes them glow; `--glow-max-width` keeps
   it to thin lines, so a plate of the same colour stays as painted.
4. Real height (`--height`, metres) with the feet on the floor, centred under the hips. With
   `--feet-from` (the Finish run the figure was made in) a sole the generator made up below the
   pictures' feet goes first: the outline check (`scripts/outline_check.py`) finds it, a sole
   reaching 4 % of the height or more below them is cut off (a second shoe glued under the real
   one; thin plates of it the cut leaves in front of the toe are cleared and the toe closed), a lower
   one is pressed flat to 2.5 cm (a heel too high), and the figure is stood on its
   new soles at its height (`--feet cut|squash|off` decides by hand).
5. Engine bone names (`--style unity|mixamo|keep`, the names of `unity_humanoid_names.py`);
   `--fingers merge` folds the finger bones into the hands, for figures too small for fingers.
6. Skin weights: at most `--max-influences` bones per vertex, smoothed a little; small separate
   pieces (a pouch, a lamp) move as one.

Last, the finished figure is compared by colour with the model its colour came from (`--colour-from`,
else the source), from eight sides, leaving out where it glows on purpose: a patch that differs is a
bake fault, named in the report and marked in `<output>.colour.png` (`--no-colour-check` skips it).

The numbers (triangles, texels per centimetre and the share of the atlas painted twice, bones,
weights, height, the colour check) go to `<output>.report.json`, and the licence record travels on
as `<output>.provenance.json`.

    python scripts/game_ready.py output/animate/<run>/<name>_idle.glb game.glb --height 1.8
    python scripts/game_ready.py rigged.glb game.glb --height 1.8 --readability 1 --glow "#29e6ff" --fingers merge
    python scripts/game_ready.py rigged.glb game.glb --readability auto --glow "#d91f1a" --glow-max-width 4
    python scripts/game_ready.py rigged.glb game.glb --height 1.85 --feet-from output/finish/<run>

Needs Blender 4.2 or newer; `blender_game_ready.py` does the Blender part. Everything here
except `main` is plain maths that the Blender part imports, so it is tested without Blender.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import struct
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
STYLES = ("unity", "mixamo", "keep")
FEET_BONES = ("LeftFoot", "RightFoot", "LeftToes", "RightToes")  # where --feet-from looks for plates a cut left
CORE_BONES = ("Hips", "Spine", "Chest", "UpperChest", "Neck", "Head",
              "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand",
              "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand",
              "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "LeftToes",
              "RightUpperLeg", "RightLowerLeg", "RightFoot", "RightToes")
# The slots Unity's Humanoid avatar cannot map without (the Rig step's `bone_names.REQUIRED`); a rig missing one
# bends wrongly in every move, so the step stops instead of baking it. Neck, chests, shoulders, toes are optional.
REQUIRED_BONES = ("Hips", "Spine", "Head",
                  "LeftUpperArm", "LeftLowerArm", "LeftHand", "RightUpperArm", "RightLowerArm", "RightHand",
                  "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "RightUpperLeg", "RightLowerLeg", "RightFoot")
HEX =re.compile(r"#?([0-9a-fA-F]{6})")

# Values from the hand-made finish this generalises (an 8k figure seen at 100-150 px), each one
# a setting, none tied to a figure.
FIXED = {
    "bake_scale": 2,          # bake at twice the atlas size, then box-filter down
    "uv_angle": 72.0,         # smart-project angle limit, degrees
    "uv_margin_px": 2,        # island spacing in texels: enough for close-ups; from afar mip-maps blend anyway
    "sharp_deg": 62.0,        # edges steeper than this are always hard ...
    "raw_crease_jump_deg": 20.0,  # ... and with --normal-smooth so is a finer model's own hard edge: its two sides'
    "raw_crease_bend_deg": 20.0,  # normals this far apart at both ends where its faces bend this much (a split with
                                  # less is a UV seam's or a facet's: welded round; Hy3D's raws, round 43)
    "raw_crease_reach": 0.0015,   # the game mesh's edge lies along such a crease within this share of its height
    "sharp_seam_deg": 25.0,   # ... and on a UV seam above this with --hard-seams (soft by default: D145, a seam above
                              # 25 degrees made every triangle of a thinned face show)
    "tiny_area_cm2": 1.5,     # floating bits smaller than this are deleted ...
    "tiny_faces": 3,          # ... and so are bits of this many faces or fewer
    "shade_lo": 0.78,         # sky light baked into the colour: shadowed parts x0.78 ...
    "shade_hi": 1.12,         # ... parts open to the sky x1.12
    "fill_px": 8,             # colours pushed this far beyond the islands (for mip-maps)
    "smooth_factor": 0.5,     # weight smoothing step
    "rigid_share": 0.145,     # a separate piece smaller than this share of the height moves as one
    "transfer_cage_m": 0.012,  # --colour-from: rays start this far outside the surface (metres, after the rescale) ...
    "transfer_reach_m": 0.03,  # ... and look this far for the finer model; a miss keeps the model's own paint
    "transfer_facing": 0.0,    # a ray's paint counts only from a surface facing the texel's way (the cosine between
                               # them at least this): the back of one facing the other way (a high collar's inside,
                               # seen from the neck it stands round) is never taken ...
    "transfer_cage_steps": (1.0, 0.35, 0.1),  # ... and such a texel is baked again from a cage this share of
                               # --transfer-cage, the longest that meets a surface facing it; with none it keeps its
                               # own paint (a wizard's neck took his collar's dark inside at 3 cm, AssetFurnace
                               # Support D261)
    "transfer_layer_gap_m": 0.005,  # a texel's full-cage ray that met its surface farther out than this (metres)
                               # beyond the shortest cage's that met one facing it met another layer standing off
                               # (a collar flap 8 mm and 2.5-2.9 cm off a wizard's jaw, AssetFurnace Support D266,
                               # D302); nearer, it is the surface's own detail (a strap or a hem lies 1-3 mm on the
                               # cloth under it). Of the two layers the texel takes the one whose paint lies nearer
                               # its own (D305)
    "hidden_rays": 16,        # --drop-hidden: a triangle no ray of these reaches the outside from is hidden ...
    "hidden_cells": 400,      # ... and goes if the air beside it is a sealed hollow, on a grid this many cells across
    "hidden_close": 2,        # ... closed this many cells, so a slit in the wall does not open the hollow
    "hidden_corner_reach": 0.66,  # a face is asked at its centre and this far toward each corner
    "poke_rays": 128,         # --drop-hidden also drops inner wall poking past the outer surface: seen from behind ...
    "poke_near": 0.02,        # ... (rays of these), its front facing another face's front within this share of the size
    "rim_rays": 64,           # ... and keeps any face whose drop would open an edge a ray of these from its middle sees out
    "roof_near": 0.05,        # the sky-light bake looks through a piece over the surface this close that faces it
    "drop_tries": 3,          # thin-and-drop tries per figure, each aiming the thinning by what the last drop left ...
    "drop_slack": 0.03,       # ... until the figure lands within this share of --decimate-to
    "pose_check_res": 192,    # --drop-hidden's pose check: rays per side of each view ...
    "pose_check_gap": 0.01,   # ... and a dropped face counts as a hole when nothing lies within this share of the size behind it
    "feet_cut_at": 0.04,      # --feet-from: a sole reaching this share of the height below the pictures' feet is cut off ...
    "feet_squash_at": 0.02,   # ... one reaching this far is pressed flat ...
    "feet_sole_m": 0.025,     # ... to a sole this thick (metres); hand fixes of five figures set these (D205 of the
                              # AssetFurnace Support notes: cut at 6-7 %, squashed at 3.5 %)
    "feet_floor": 0.01,       # an outline part counts as a sole when it starts this close to the floor ...
    "feet_top": 0.15,         # ... and stays below this share of the height (higher, it is a robe or a cape)
    "feet_splinter_reach": 0.02,   # --feet auto clears the thin plates a cut leaves when they reach
    "feet_splinter_area": 0.002,   # this share of the height past the boot, over this share of the height squared;
                                   # four cut figures set these (two clean cuts reached 1.2 and 1.7 %, two with blades
                                   # 2.4 and 2.8 %; D207 of the AssetFurnace Support notes)
    "feet_plate_thin": 0.0035,     # a plate is thinner than this share of the height (6.5 mm at 1.85 m): the made-up
                                   # shoe's plates are a sheet under 3-6 mm, a real toe is 10-15 mm thick and thins only
                                   # at its rim (#183 of the AssetFurnace Support notes: 1.5 % took the Revolverheld's toe)
    "keep_normals_tol_m": 2e-5,    # --keep-normals: a final triangle is a source triangle when its three points lie
                                   # this close to the source's (the cleaning welds points within 1e-5 m)
    "keep_normals_flat_deg": 1.0,  # ... a source whose corner normals all but `keep_normals_flat_share` lie within
    "keep_normals_flat_share": 0.01,  # this angle of their face's normal came in shaded flat: nothing to keep
    "keep_normals_seam_m": 0.01,   # --keep-normals-face: a place this close to the grafted face (the face, the
    "keep_normals_rings": 1,       # body's cut rim) and this many rings of triangles round it keep their normals
    "normal_source_flat_faces": 20000,  # a finer model this dense with no smooth face is shaded smooth before its
                                   # normals are baked: a glTF without normals is flat, so a generator's 1M faces
                                   # would put their facets into the normal map (AssetFurnace Support D214)
    "feet_plate_rise": 0.015,      # a cleared plate takes along what lies on it lower than this (its top and rims, a tip
                                   # tilted up off the floor)
    "glow_ring_same": 0.9,         # a glowing bit with at least this share of its ring (1-3 texels out at 1024) in
    "glow_ring_contrast": 0.1,     # the glow's own hue and less than this brighter than that ring stays paint: a
                                   # sliver of red hair (the hair cut into many thin islands passes the width gate),
                                   # not a trim on black cloth or a bright line on a dark plate of the same hue
                                   # (the Daemonenhexer's back hair; AssetFurnace Support TODO 208)
    "glow_surface_same": 0.8,      # ... or at least this share of its ring on the surface (its own and neighbouring
                                   # triangles, across the UV seams): wider, it takes in the hair's dark shadows, which
                                   # carry too little hue to match (round 31 of the AssetFurnace Support notes)
    "glow_paint_bright_share": 0.25,  # a glow hue whose bright group is at most this share of its texels ...
    "glow_paint_gap": 0.30,           # ... and this much brighter than the rest is mostly paint: only the bright
                                      # group glows (the Purpur-Samurai's crimson plates: 20 %, 0.42; 25 figures
                                      # measured, four such, D207)
    "glow_paint_clear_gap": 0.45,     # ... and from this gap on at any share: bright cracks in a dark haze of their own
                                      # hue (a demon arm's: 32 %, 0.54), where the haze glowed as one flat patch; the
                                      # 173 splits measured before it stay under 0.45 (AssetFurnace Support D381)
    "glow_ref_texels_per_cm": 2.15,   # --glow-max-width counts texels at 1024 for a body of this many texels per cm
                                      # (scaled to a 1024 atlas); a body packed denser or looser has its widths
                                      # scaled to match, so a line keeps its width in centimetres however much of the
                                      # atlas the face takes. 2.15-2.2 keeps all 39 glow hues of the 22 glowing
                                      # ArcherSoul figures as they were (2.05 and 2.25 flip one each; D232)
    "glow_line_width": 4,             # a model without a rig: an accent up to this many texels wide (at 1024) is a line,
                                      # painted flat in the glow's colour and widened; a wider one (an animal's eye, an
                                      # ember spot) glows in its own paint (AssetFurnace Support D380)
    "glow_patch_light": 1.0,          # ... this much of its paint as light, whatever the strength: three times the paint
                                      # burned an eye's shading out to one flat colour
    "glow_auto_head_solid": 0.001,    # --glow-where auto: the glow goes onto the head alone when the cap fires and at
                                      # least this share of the head's own texels is the colour's solid core (the
                                      # warden's eyes 0.0025, the knight's visor slit 0.018; a few stray texels on a
                                      # 40,000-texel head stay under 0.0003)
    "face_half_width": 0.034,  # --head-zone face (the default): the faces on the head bones that face the front
    "face_below": 0.02,        # (normal toward -Y at least `face_facing`), lie within this share of the height of
    "face_above": 0.06,        # the head bone sideways and from this far below its joint to this far above it: the
    "face_facing": 0.5,        # face from the chin to the brows; a hat's front, the hair and the ears lie outside
                               # (five figures measured, D230 of the AssetFurnace Support notes)
}

# --look: how much of a bright room every surface mirrors (the glTF Specular IOR Level, exported as
# KHR_materials_specular; 0.5 is the default 4 %). Measured on the Revolverheld and the Zauberer (AssetFurnace Support
# D232): under a bright room the default sheen lays a grey veil over dark cloth (the darkest tones 7 -> 29 of 255,
# half the saturation), a fifth of it keeps the picture's blacks and colour.
LOOKS = {"stylized": 0.5, "clean": 0.1}

# --drop-hidden thins to this many times the budget first: the Wachter, thinned to 22,000, kept 15,275 after the
# drop (D190 of the AssetFurnace Support notes); each figure's next try is aimed by what its own drop left.
FIRST_GROWTH = 22000 / 14000
# A triangle the A-pose hides can show in motion (an inner thigh in a stride, a cape's lining in a crouch), so it
# goes only if it stays hidden in each of these poses too: (Unity bone, world axis, degrees).
VETO_POSES = {
    "stride": [("Spine", "X", 10), ("LeftUpperLeg", "X", -60), ("LeftLowerLeg", "X", 60), ("RightUpperLeg", "X", 45),
               ("RightLowerLeg", "X", 30)],
    "crouch": [("Spine", "X", 30), ("LeftUpperLeg", "X", -100), ("RightUpperLeg", "X", -100),
               ("LeftLowerLeg", "X", 125), ("RightLowerLeg", "X", 125)],
    "straddle": [("LeftUpperLeg", "Y", -40), ("RightUpperLeg", "Y", 40), ("LeftUpperArm", "X", -40),
                 ("RightUpperArm", "X", 40)],
    "arms_up": [("LeftUpperArm", "Y", -130), ("RightUpperArm", "Y", 130), ("Spine", "X", -15)],
    "twist": [("UpperChest", "Z", -40), ("Spine", "Z", -15), ("LeftUpperLeg", "X", 35), ("RightUpperLeg", "X", -40),
              ("RightLowerLeg", "X", 50)],
}
# After the drop the figure is checked in other moves than the veto's, as a game shows it (run, dodge, fall, reach),
# from twelve sides: a dropped face seen there is a hole, and it is put back (#153 of the AssetFurnace Support notes;
# its separate pose check found the holes of a looser drop rule that the colour check could not see).
CHECK_POSES = {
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
}
# (azimuth, elevation) in degrees: eight round at 10 degrees up, four from 35 degrees below
CHECK_VIEWS = [(az, 10) for az in range(0, 360, 45)] + [(az, -35) for az in (0, 90, 180, 270)]
AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}


# --- settings -------------------------------------------------------------------------------

def parse_colour(text: str) -> tuple[float, float, float]:
    """'#29e6ff' or '29e6ff' -> sRGB floats 0..1."""
    match = HEX.fullmatch(text.strip())
    if not match:
        raise ValueError(f"not a colour like #29e6ff: {text!r}")
    value = match.group(1)
    return tuple(int(value[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def _fraction(text: str) -> float:
    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def _degrees(text: str) -> float:
    value = float(text)
    if not 0.0 <= value <= 180.0:
        raise argparse.ArgumentTypeError("must be between 0 and 180")
    return value


def _positive(text: str) -> float:
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be above 0")
    return value


def _atlas(text: str) -> int:
    value = int(text)
    if value < 128 or value > 4096 or value & (value - 1):
        raise argparse.ArgumentTypeError("a power of two from 128 to 4096")
    return value


def _readability(text: str) -> float | str:
    return "auto" if text.strip().lower() == "auto" else _fraction(text)


def _width(text: str) -> int:
    value = int(text)
    if not 0 <= value <= 8:
        raise argparse.ArgumentTypeError("from 0 to 8 texels")
    return value


def _area(text: str) -> float:
    value = float(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError("a share above 0 and up to 1 (1 turns the cap off)")
    return value


def _influences(text: str) -> int:
    value = int(text)
    if not 1 <= value <= 8:
        raise argparse.ArgumentTypeError("from 1 to 8")
    return value


def _triangles(text: str) -> int:
    value = int(text)
    if value != 0 and not 1000 <= value <= 200000:
        raise argparse.ArgumentTypeError("0 (keep) or from 1000 to 200000")
    return value


def _texel(text: str) -> float | str:
    if text == "auto":
        return text
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError("from 1 to 4, or auto") from None
    if not 1.0 <= value <= 4.0:
        raise argparse.ArgumentTypeError("from 1 to 4, or auto")
    return value


def add_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--height", type=_positive, default=1.8, help="height in metres (default 1.8)")
    parser.add_argument("--atlas", type=_atlas, default=1024, help="texture size (default 1024)")
    parser.add_argument("--readability", type=_readability, default=0.0,
                        help="0 to 1: lift the darkest tones, spread the light ones (default 0, off); auto: as much "
                             "as the figure takes before its light parts wash out")
    parser.add_argument("--glow", type=parse_colour, action="append", default=[], metavar="COLOUR",
                        help="make this colour's accents glow, e.g. '#29e6ff' (repeatable)")
    parser.add_argument("--glow-strength", type=_positive, default=3.0, help="emission strength (default 3)")
    parser.add_argument("--glow-width", type=_width, default=2,
                        help="texels each accent is widened by at 1024, so thin lines still read when small "
                             "(default 2; 0 keeps them as painted)")
    parser.add_argument("--glow-max-width", type=_width, default=0,
                        help="texels at 1024: only accents up to this wide glow, so a light line glows and an "
                             "armour plate of the same colour does not (default 0, no limit)")
    parser.add_argument("--glow-max-area", type=_area, default=0.08,
                        help="the share of the figure that may glow (default 0.08); a glow past it, mostly a small "
                             "accent's colour also found on a cape or on skin, goes onto the head alone when its "
                             "colour lies there (--glow-where auto), else is narrowed step by step and dropped if "
                             "it stays past it, and the report says so; 1 turns the cap off (large areas may glow)")
    parser.add_argument("--glow-where", choices=("auto", "body", "head"), default=None,
                        help="auto (default): everywhere, and on the head alone when more than --glow-max-area "
                             "would glow and the colour lies on the head too (glowing eyes whose red the trims "
                             "share); body: everywhere, narrowed past the cap; head: on the head and what hangs "
                             "from it only")
    parser.add_argument("--glow-only-on-head", action="store_true",
                        help="the same as --glow-where head: glowing eyes whose colour the body shares (a red eye "
                             "slit over red trims), which colour alone cannot tell apart")
    parser.add_argument("--glow-not-on-head", action="store_true",
                        help="no glow on the head and what hangs from it (paint on a face stays paint; "
                             "leave it off for a glowing visor)")
    parser.add_argument("--glow-not-on-hands", action="store_true",
                        help="no glow on the hands and fingers (glowing hands read as too big at a game's camera; "
                             "leave it off for a glowing gauntlet or a spell in the hand)")
    parser.add_argument("--glow-own-paint", action="store_true",
                        help="the accents glow in their own paint instead of one flat, widened colour: a lightning "
                             "bolt keeps its white core, a crack its soft haze. For a model whose paint is already "
                             "sharp; a blurred one reads better at a game's camera without it")
    parser.add_argument("--no-shade", action="store_true",
                        help="leave the soft sky light out of the colour (it keeps the normal map's detail)")
    parser.add_argument("--fingers", choices=("keep", "merge"), default="keep",
                        help="merge: fold finger bones into the hands (default keep)")
    parser.add_argument("--style", choices=STYLES, default="unity", help="bone names (default unity)")
    parser.add_argument("--max-influences", type=_influences, default=4, help="bones per vertex (default 4)")
    parser.add_argument("--smooth", type=int, default=2, help="weight smoothing passes (default 2)")
    parser.add_argument("--roughness", type=_fraction, default=0.8, help="material roughness (default 0.8)")
    parser.add_argument("--look", choices=tuple(LOOKS), default="stylized",
                        help="stylized (default): the usual material, every surface mirrors a little of a bright "
                             "room; clean: a fifth of that sheen, so dark cloth stays dark and colours stay "
                             "full")
    parser.add_argument("--decimate-to", type=_triangles, default=0, metavar="N",
                        help="thin the mesh to about N triangles first (default 0, keep); rig a finer Finish "
                             "(say 40k) and thin it here, so --head-protect can keep the face")
    parser.add_argument("--head-protect", type=_fraction, default=0.0,
                        help="0 to 1: how strongly the head resists --decimate-to (1 = the body gives up the "
                             "triangles, the face keeps its nose, chin and eyes; default 0)")
    parser.add_argument("--hand-protect", type=_fraction, default=0.0,
                        help="0 to 1: how strongly the hands and fingers resist --decimate-to as --head-protect does "
                             "the head (five built fingers kept about 200 triangles a hand at 14,000 and read as flat "
                             "claws; default 0)")
    parser.add_argument("--hand-mask", type=Path, default=None, metavar="HANDS_JSON",
                        help="with --hand-protect: the record of the Hero hands stage that built the hands (its "
                             "hands.json): only what lies past its wrist cuts resists the thinning, not the cuff and "
                             "wrist weighted to the hand bones too (the Beschwoerer's chest paid for them, #313)")
    parser.add_argument("--head-texel", type=_texel, default="auto",
                        help="auto (default): per figure, the head's share of the atlas grown as far as its colour "
                             "source holds on the head at --game-texture, from 1 to 4; or a fixed 1 to 4 (2 = a face "
                             "twice as sharp, the body a little softer; 1 = no extra share)")
    parser.add_argument("--head-zone", choices=("face", "head"), default="face",
                        help="what --head-texel grows: face (default) the face from the chin to the brows, so a "
                             "long ponytail or a tall hat keeps the body's texels; head everything on the head bones "
                             "(hair, hats, horns), as before")
    parser.add_argument("--game-texture", type=_atlas, default=0, metavar="N",
                        help="the texture size the game loads, for --head-texel auto (default: the --atlas size); "
                             "a game that shrinks every map to 1024 sets 1024")
    parser.add_argument("--colour-from", type=Path, default=None, metavar="GLB",
                        help="bake the colour from this model of the same figure where it lies on the surface, "
                             "e.g. the raw model painted by Pixel Match, whose face keeps the picture's eyes; "
                             "same coordinates as the source (Finish and Rig keep them)")
    parser.add_argument("--mesh-from", type=Path, default=None, metavar="GLB",
                        help="use this finer Finish of the same figure as the mesh, its skin weights carried over "
                             "from the source's rig (so a figure rigged at 8k can keep a 40k face through "
                             "--decimate-to and --head-protect without rigging again)")
    parser.add_argument("--normal-from", type=Path, default=None, metavar="GLB",
                        help="bake a normal map from this finer model of the same figure (e.g. the raw model) onto "
                             "the atlas, so the engine lights the fine shape (nose, lips, folds) on the coarse mesh; "
                             "for close-up versions (a menu, a hero stage), costs a second texture")
    parser.add_argument("--normal-smooth", type=_degrees, default=0.0, metavar="DEG",
                        help="with --normal-from: join that model's split points and shade it smooth wherever its "
                             "surface bends less than DEG degrees, before the normal map is baked (62 is the game "
                             "step's own hard edge; default 0, its normals as they came). For a model from elsewhere "
                             "(Hy3D, a shop): its normals are often split along UV seams and facets, and every split "
                             "bakes as a line or a flat patch, on a face first of all. Its own hard edges stay hard "
                             "(both sides' normals 20 degrees apart where the surface bends 20 degrees or more: a "
                             "plate's rim, a claw), and the game mesh is made hard along them too")
    parser.add_argument("--no-raw-creases", action="store_true",
                        help="with --normal-smooth: shade the finer model smooth below DEG everywhere, its own hard "
                             "edges too, and harden the game mesh by its own angle only (before round 43)")
    parser.add_argument("--soft-edges", action="store_true",
                        help="the default now (only edges steeper than 62 degrees are hard); kept for old command lines")
    parser.add_argument("--hard-seams", action="store_true",
                        help="the old shading: a UV seam above 25 degrees is hard too (crisper on blocky armour, but "
                             "every triangle of a thinned face shows up close)")
    parser.add_argument("--keep-normals-face", type=Path, default=None, metavar="FACE_JSON",
                        help="with --keep-normals: a Hero head stage's face.json; only its grafted face and the "
                             "body's triangles round the face's seam keep their normals, the rest of the figure "
                             "gets them made anew (the thinning spares the whole head, and the normals kept on an "
                             "ear shaded its underside lighter from below); the Hero chain passes it after a kept "
                             "head stage")
    parser.add_argument("--keep-normals", action="store_true",
                        help="keep the model's own smooth normals wherever the game step leaves its triangles as they "
                             "came (not thinned, not cut at the feet), instead of making them anew from the geometry: "
                             "a grafted Hero face's seam cuts the figure's large triangles into pieces that carry "
                             "smooth normals, made anew they shade flat (a darker patch under the jaw); a vertex on an "
                             "edge steeper than 62 degrees keeps none (Finish's normals are smooth across every crease, "
                             "the game step's hard edge is truer there); the Hero chain turns it on after a kept head "
                             "stage")
    parser.add_argument("--transfer-cage", type=float, default=FIXED["transfer_cage_m"], metavar="M",
                        help="--colour-from / --normal-from: rays start this far outside the surface, in metres "
                             f"(default {FIXED['transfer_cage_m']}); raise it when thinning sank a part (spiky hair) "
                             "deeper than that into the finer model and the rays pick up what lies beneath")
    parser.add_argument("--allow-missing-bones", action="store_true",
                        help="bake a rig that lacks a bone Unity's Humanoid needs (spine, shins, ...) instead of "
                             "stopping; the report still names it")
    parser.add_argument("--transfer-reach", type=float, default=FIXED["transfer_reach_m"], metavar="M",
                        help=f"... and look this far for the finer model (default {FIXED['transfer_reach_m']})")
    parser.add_argument("--drop-hidden", action="store_true",
                        help="drop the triangles nobody can see (the hidden inner wall a generated figure carries "
                             "inside its body), after the thinning and only those that stay hidden in a stride, a "
                             "crouch, a straddle, arms up and a twist too; the thinning aims higher first, so the "
                             "figure still lands on --decimate-to with more of it seen (needs --decimate-to)")
    parser.add_argument("--no-pose-check", action="store_true",
                        help="with --drop-hidden: skip the pose check (the figure before and after the drop posed "
                             "in a run, a dodge, a fall and a reach and seen from twelve sides; a dropped face seen "
                             "there is a hole and is put back; what is left is named in the report and marked in "
                             "<output>.pose.png)")
    parser.add_argument("--feet-from", type=Path, default=None, metavar="RUN",
                        help="the Finish run the figure was made in (or a model with its pictures, or the JSON of "
                             "scripts/outline_check.py): a sole the generator made up below the pictures' feet is "
                             "cut off or pressed flat")
    parser.add_argument("--feet", choices=("auto", "cut", "squash", "off"), default="auto",
                        help="with --feet-from: cut a sole 4 %% of the height or more below the pictures' feet, "
                             "press a lower one flat (auto, the default), always cut, always press, or leave them")
    parser.add_argument("--no-colour-check", action="store_true",
                        help="skip the closing colour check (the finished figure drawn from eight sides against the "
                             "model its colour came from, --colour-from or the source; patches that differ are "
                             "named in the report and marked in <output>.colour.png)")


def _to_settings(ns: argparse.Namespace) -> dict:
    s = dict(FIXED)
    s.update(height=ns.height, atlas=ns.atlas, readability=ns.readability, glow=list(ns.glow),
             glow_strength=ns.glow_strength, glow_grow=ns.glow_width, glow_max_width=ns.glow_max_width,
             glow_max_area=ns.glow_max_area,
             glow_not_on_head=ns.glow_not_on_head, glow_not_on_hands=ns.glow_not_on_hands,
             glow_own_paint=ns.glow_own_paint,
             glow_where=glow_where(ns), glow_only_on_head=glow_where(ns) == "head",
             shade=not ns.no_shade, fingers=ns.fingers, style=ns.style, max_influences=ns.max_influences,
             smooth_iters=max(0, ns.smooth), roughness=ns.roughness, look=ns.look, specular=LOOKS[ns.look],
             decimate_to=ns.decimate_to, head_protect=ns.head_protect, hand_protect=ns.hand_protect,
             hand_mask=str(ns.hand_mask) if ns.hand_mask else None,
             head_texel=ns.head_texel,
             head_zone=ns.head_zone, game_texture=ns.game_texture,
             colour_from=str(ns.colour_from) if ns.colour_from else None,
             mesh_from=str(ns.mesh_from) if ns.mesh_from else None,
             normal_from=str(ns.normal_from) if ns.normal_from else None, normal_smooth=ns.normal_smooth,
             raw_creases=not ns.no_raw_creases,
             transfer_cage_m=ns.transfer_cage, transfer_reach_m=ns.transfer_reach, drop_hidden=ns.drop_hidden,
             colour_check=not ns.no_colour_check, pose_check=not ns.no_pose_check,
             feet_from=str(ns.feet_from) if ns.feet_from else None, feet=ns.feet, keep_normals=ns.keep_normals,
             keep_normals_face=str(ns.keep_normals_face) if ns.keep_normals_face else None)
    if not ns.hard_seams:
        s["sharp_seam_deg"] = s["sharp_deg"]
    if not s["shade"]:
        s["shade_lo"] = s["shade_hi"] = 1.0
    return s


def uv_margin(s: dict) -> float:
    """The island spacing in UV units: `uv_margin_px` texels at the chosen atlas size."""
    return s["uv_margin_px"] / s["atlas"]


def settings(argv: list[str]) -> dict:
    """The options alone (no file names), as the dict `blender_game_ready.py` reads."""
    parser = argparse.ArgumentParser(prog="game_ready.py")
    add_options(parser)
    ns = parser.parse_args(argv)
    if ns.glow_only_on_head and ns.glow_where not in (None, "head"):
        parser.error(f"--glow-only-on-head and --glow-where {ns.glow_where} ask for different things")
    if glow_where(ns) == "head" and ns.glow_not_on_head:
        parser.error("a glow on the head only and --glow-not-on-head ask for opposite things")
    return _to_settings(ns)


def glow_where(ns: argparse.Namespace) -> str:
    """Where the glow may go: --glow-where, head for --glow-only-on-head, body for --glow-not-on-head alone (a face
    that keeps no glow never takes the glow alone), else auto. --glow-not-on-head with --glow-where auto keeps the
    face dark under the cap and lets the eyes alone glow past it (the game-ready add-on's default)."""
    if ns.glow_only_on_head:
        return "head"
    if ns.glow_where:
        return ns.glow_where
    return "body" if ns.glow_not_on_head else "auto"


# --- colour -----------------------------------------------------------------------------------

def to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def to_linear(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def smoothstep(e0: float, e1: float, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def winding_patches(faces: list) -> tuple[list[int], list[tuple[int, int]]]:
    """A patch id per face and the folded edges. Faces join across every edge that exactly two faces share and run in
    opposite directions (their winding agrees); two faces running a shared edge the same way make a folded edge."""
    edges: dict = {}
    for fi, f in enumerate(faces):
        for k in range(len(f)):
            a, b = f[k], f[(k + 1) % len(f)]
            edges.setdefault((min(a, b), max(a, b)), []).append((fi, a < b))
    parent = list(range(len(faces)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    folded = []
    for lst in edges.values():
        if len(lst) == 2:
            (f1, d1), (f2, d2) = lst
            if d1 != d2:
                parent[find(f1)] = find(f2)
            else:
                folded.append((f1, f2))
    return [find(i) for i in range(len(faces))], folded


def fibonacci_directions(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def visible_winding_flips(faces, centres, normals, areas, blocked, rays: int = 32, per_patch: int = 400,
                          eps: float = 3e-4) -> list[int]:
    """The faces to flip so that every patch beside a folded edge faces the outside, judged by what can be seen.

    Blender's `recalc_face_normals` guesses "outward" from each piece's shape and turns an open piece inside out (a face
    mask swapped onto a head: its whole face then culls and the bake reads the surface behind it). Here each patch
    (`winding_patches`) beside a folded edge votes: from its faces' centres rays go out in `rays` directions; a ray that
    leaves the model (`blocked(origins, dirs)` False) sees the face from that side. Faces seen at least twice from their
    back and never from their front vote wrong, the reverse right (area-weighted); a patch flips only when its wrong area
    is more than twice its right area. Patches without a folded edge keep their winding as given.
    """
    pid, folded = winding_patches(faces)
    suspects = sorted({pid[f] for pair in folded for f in pair})
    if not suspects:
        return []
    pid = np.asarray(pid)
    centres, normals, areas = (np.asarray(x, dtype=np.float64) for x in (centres, normals, areas))
    D = fibonacci_directions(rays)
    flips: list[int] = []
    for p in suspects:
        members = np.nonzero(pid == p)[0]
        idx = members[::max(1, len(members) // per_patch)]
        dots = normals[idx] @ D.T
        fi, ki = np.nonzero(np.abs(dots) > 0.15)
        if not len(fi):
            continue
        free = ~np.asarray(blocked(centres[idx][fi] + D[ki] * eps, D[ki]), dtype=bool)
        front = np.zeros(len(idx))
        back = np.zeros(len(idx))
        np.add.at(front, fi[free & (dots[fi, ki] > 0)], 1)
        np.add.at(back, fi[free & (dots[fi, ki] < 0)], 1)
        wrong = areas[idx][(back >= 2) & (front == 0)].sum()
        right = areas[idx][(front >= 2) & (back == 0)].sum()
        if wrong > 2 * right:
            flips.extend(int(i) for i in members)
    return flips


def curve_params(t: float) -> tuple[float, float, float, float]:
    """(lift, pivot gain, contrast below the median, contrast above) at strength `t`; 0 is no change."""
    return 0.02 * t, 1.0 + 0.06 * t, 1.0 - 0.10 * t, 1.0 + 0.45 * t


def readability_pivot(srgb, grey, t: float) -> float | None:
    """The value the readability curve turns around: the median of `grey` after the lift (None at strength 0)."""
    lift = curve_params(t)[0]
    if t == 0 or not np.any(grey):
        return None
    v = lift + (1.0 - lift) * np.asarray(srgb, float)
    return float(np.median(v.mean(-1)[grey]))


def curve_at(srgb, t: float, pivot: float | None):
    """The readability curve of strength `t` turning around `pivot` (`readability_pivot`)."""
    lift, gain, lo, hi = curve_params(t)
    v = lift + (1.0 - lift) * np.asarray(srgb, float)
    if t == 0 or pivot is None:
        return np.clip(v, 0.0, 1.0)
    d = v - pivot
    return np.clip(pivot * gain + np.where(d < 0, d * lo, d * hi), 0.0, 1.0)


def value_curve(srgb, grey, t: float):
    """Lift the darkest values and push the lighter parts apart, around the median of `grey`."""
    return curve_at(srgb, t, readability_pivot(srgb, grey, t))


READABILITY_CEILING = 200 / 255  # "auto" never lifts the brightest 1 % of the figure above this


def auto_readability(srgb, grey, ceiling: float = READABILITY_CEILING, step: float = 0.05) -> float:
    """The strongest readability that keeps the brightest 1 % of `grey` under `ceiling`.

    A dark figure takes all of it; lit skin or a light chest plate would wash out towards white,
    so a figure with bright parts gets less, and one already brighter than the ceiling none.
    """
    values = np.asarray(srgb, float)[np.asarray(grey)]
    if len(values) == 0:
        return 0.0
    if len(values) > 200_000:  # a sample tells the percentile just as well
        values = values[:: len(values) // 200_000]
    pixels = values[:, None, :]
    every = np.ones(pixels.shape[:2], bool)
    limit = max(ceiling, float(np.percentile(values.mean(-1), 99)))
    for t in np.round(np.arange(1.0, -step / 2, -step), 4):
        if np.percentile(value_curve(pixels, every, float(t)).mean(-1), 99) <= limit + 1e-9:
            return float(t)
    return 0.0


def accent_mask(srgb, colour, lo: float = 0.05, hi: float = 0.20, max_angle: float = 35.0):
    """0..1 per texel: how clearly it carries `colour`'s hue (its chroma, along the same direction)."""
    g = np.asarray(colour, float)
    gc = g - g.mean()
    norm = float(np.linalg.norm(gc))
    if norm < 1e-6:
        raise ValueError("a grey has no hue to look for")
    u = gc / norm
    c = np.asarray(srgb, float) - np.asarray(srgb, float).mean(-1, keepdims=True)
    score = (c * u).sum(-1)
    cos = score / np.maximum(np.linalg.norm(c, axis=-1), 1e-9)
    edge = math.cos(math.radians(max_angle))
    return smoothstep(lo, hi, score) * smoothstep(math.cos(math.radians(max_angle + 10)), edge, cos)


# --- images -----------------------------------------------------------------------------------

def downsample(a, k: int):
    """Box filter by `k` in both directions; `a` is (H, W, C)."""
    h, w, c = a.shape
    return a.reshape(h // k, k, w // k, k, c).mean(axis=(1, 3))


def _shift(a, dy: int, dx: int):
    """`a` moved by (dy, dx) with zeros coming in; nothing wraps round the edges."""
    out = np.zeros_like(a)
    h, w = a.shape[:2]
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = a[ys, xs]
    return out


def box_blur(a, r: int):
    for ax in (0, 1):
        pad = [(0, 0)] * a.ndim
        pad[ax] = (r + 1, r)
        c = np.cumsum(np.pad(a, pad, mode="edge"), axis=ax, dtype=np.float64)
        n = a.shape[ax]
        a = (np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=ax) - np.take(c, np.arange(0, n), axis=ax)) / (2 * r + 1)
    return a


def dilate(a, r: int):
    out = a.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if (dx or dy) and dx * dx + dy * dy <= r * r + 1:
                out = np.maximum(out, _shift(a, dy, dx))
    return out


def push_out(rgb, have, iters: int):
    """Grow the colours into empty texels (mean of the filled neighbours), `iters` texels far."""
    rgb = np.asarray(rgb, float) * np.asarray(have)[..., None]
    have = np.asarray(have).astype(float)
    for _ in range(iters):
        acc = np.zeros_like(rgb)
        n = np.zeros_like(have)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx or dy:
                    acc += _shift(rgb, dy, dx)
                    n += _shift(have, dy, dx)
        new = (have == 0) & (n > 0)
        rgb[new] = acc[new] / n[new][:, None]
        have[new] = 1.0
    return rgb, have > 0


def brightness_split(values, bins: int = 64) -> dict:
    """Otsu's split of `values` (0..1) into a dark and a bright group: the threshold, how well it separates (the
    share of the variance between the groups), both groups' means and the bright group's share."""
    values = np.asarray(values, dtype=np.float64)
    hist, edges = np.histogram(values, bins=bins, range=(0.0, 1.0))
    centres = (edges[:-1] + edges[1:]) / 2
    p = hist / max(hist.sum(), 1)
    w0, m0 = np.cumsum(p), np.cumsum(p * centres)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = np.nan_to_num((m0[-1] * w0 - m0) ** 2 / (w0 * (1.0 - w0)))
    best = np.flatnonzero(between >= between.max() * (1 - 1e-9))  # an empty gap gives a plateau: take its middle
    k = int(best[len(best) // 2])
    t = float(edges[k + 1])  # the dark group is bins 0..k
    total = float((p * (centres - m0[-1]) ** 2).sum())
    dark, bright = values[values < t], values[values >= t]
    return {"at": round(t, 3), "separation": round(float(between[k]) / max(total, 1e-12), 3),
            "dark": round(float(dark.mean()), 3) if len(dark) else 0.0,
            "bright": round(float(bright.mean()), 3) if len(bright) else 0.0,
            "bright_share": round(len(bright) / max(len(values), 1), 3)}


def glow_only_bright(mask, srgb, inside, s: dict | None = None):
    """`mask` (one glow colour's `accent_mask`) kept only where the texel is bright, when that hue is mostly paint:
    most texels of the hue clearly darker than its brightest group. A figure painted in the glow's own hue (dark
    crimson plates with bright red lines, D207 of the AssetFurnace Support notes) otherwise glowed on every thin
    painted edge and was painted over in the glow colour, a blotchy look. A hue that is mostly bright lines is left as
    it is. Returns (mask, the split's numbers or None)."""
    s = s or FIXED
    v = np.asarray(srgb, dtype=np.float64).max(-1)
    sel = np.asarray(inside, bool) & (np.asarray(mask) > 0.5)
    if sel.sum() < 200:
        return mask, None
    split = brightness_split(v[sel])
    gap = split["bright"] - split["dark"]
    split["used"] = bool(gap >= s["glow_paint_clear_gap"]
                         or (gap >= s["glow_paint_gap"] and split["bright_share"] <= s["glow_paint_bright_share"]))
    if not split["used"]:
        return mask, split
    return mask * smoothstep(split["at"] - 0.05, split["at"] + 0.05, v), split


def face_map(uv_tris, size: int, grow: int = 1):
    """Which triangle covers each texel of a `size` atlas, rows from the bottom as Blender bakes them (-1: none).
    `uv_tris` is (n, 3, 2) in 0..1. A texel whose centre lies in no triangle takes a neighbour's, up to `grow` texels
    out (a part-covered texel at an island's rim); a triangle too small to hold a texel centre marks the one at its
    middle."""
    faces = np.full((size, size), -1, np.int64)
    pts = np.asarray(uv_tris, dtype=np.float64) * size - 0.5  # texel centres at whole numbers
    for i, (a, b, c) in enumerate(pts):
        lo = np.maximum(np.ceil(np.minimum(np.minimum(a, b), c) - 1e-9), 0).astype(int)
        hi = np.minimum(np.floor(np.maximum(np.maximum(a, b), c) + 1e-9), size - 1).astype(int)
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if (hi >= lo).all() and abs(d) > 1e-12:
            ys, xs = np.mgrid[lo[1]:hi[1] + 1, lo[0]:hi[0] + 1]
            w0 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / d
            w1 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / d
            hit = (w0 >= -1e-6) & (w1 >= -1e-6) & (1.0 - w0 - w1 >= -1e-6)
            if hit.any():
                faces[ys[hit], xs[hit]] = i
                continue
        x, y = np.clip(np.round((a + b + c) / 3).astype(int), 0, size - 1)
        if faces[y, x] < 0:
            faces[y, x] = i
    for _ in range(grow):
        plus = faces + 1  # 0 is "none", which _shift brings in at the edges
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            near = _shift(plus, dy, dx)
            take = (faces < 0) & (near > 0)
            faces[take] = near[take] - 1
    return faces


def weld(positions, tris, tol: float = 1e-5):
    """`tris` (n, 3 vertex indices) with the vertices at one place (within `tol`) made one: a mesh split along its UV
    seams joined again, so the triangles on both sides of a seam share their corners."""
    key = np.round(np.asarray(positions, dtype=np.float64) / tol).astype(np.int64)
    _, inverse = np.unique(key, axis=0, return_inverse=True)
    return inverse.reshape(-1)[np.asarray(tris)]


def atlas_surface(uv_tris, positions, tris, size: int) -> dict:
    """What the glow needs to know of the surface (`glow_off_its_own_hue`): each texel's triangle in a `size` atlas
    (`face_map`) and the triangles' corners joined across the UV seams (`weld`)."""
    return {"faces": face_map(uv_tris, size), "tris": weld(positions, tris)}


def surface_ring(ring, same, v, surface: dict):
    """Per texel, over the `ring` texels of its own triangle and of the triangles that share a corner with it on the
    surface (`atlas_surface`), wherever in the atlas they lie: (their number, the share of `same` among them, their
    mean `v`). A triangle's own texels weigh three times, an edge neighbour's twice, a corner neighbour's once."""
    faces, tris = np.asarray(surface["faces"]), np.asarray(surface["tris"])
    if faces.shape != np.shape(v):
        raise ValueError(f"the face map is {faces.shape}, the atlas {np.shape(v)}")
    f = faces.ravel()
    sel = (np.asarray(ring).ravel() > 0) & (f >= 0)
    n_tri = len(tris)
    sums = np.stack([np.bincount(f[sel], weights=np.asarray(w, dtype=np.float64).ravel()[sel], minlength=n_tri)
                     for w in (np.ones(np.shape(v)), same, v)], axis=1)
    corners = np.zeros((int(tris.max()) + 1 if n_tri else 0, 3))
    for k in range(3):
        for j in range(3):
            corners[:, j] += np.bincount(tris[:, k], weights=sums[:, j], minlength=len(corners))
    near = corners[tris].sum(axis=1)
    out = np.zeros(faces.shape + (3,))
    hit = faces >= 0
    out[hit] = near[faces[hit]]
    n = out[..., 0]
    return n, out[..., 1] / np.maximum(n, 1e-9), out[..., 2] / np.maximum(n, 1e-9)


def glow_off_its_own_hue(mask, srgb, colour, inside, scale: float, s: dict | None = None, surface: dict | None = None):
    """`mask` without the glowing bits that sit in paint of the glow's own hue and are no brighter than it: the
    bit's ring mostly that hue (`glow_ring_same`) and the bit less than `glow_ring_contrast` brighter than the ring.
    A trim on black cloth (another colour round it) and a bright line on a dark plate of the same hue (clearly
    brighter) stay. The ring is `scale` to 3 x `scale` texels out in the atlas; with `surface` (`atlas_surface`) a
    second ring is measured on the surface, the texels from `scale` out in the bit's own triangles and the triangles
    round them, across the UV seams, judged at `glow_surface_same`; a bit either ring finds in its own hue stays paint.
    Hair is cut into many thin islands, and next to a sliver of it the atlas holds whatever was packed there, or
    nothing at all (TODO 208 of the AssetFurnace Support notes). Numpy only: it runs in Blender's own Python."""
    s = s or FIXED
    core = (np.asarray(mask) > 0.5).astype(float)
    if not core.any():
        return mask
    inner = max(1, int(round(scale)))
    outer = max(inner + 1, int(round(3 * scale)))
    v = np.asarray(srgb, dtype=np.float64).max(-1)
    hue = accent_mask(srgb, colour) >= 0.3
    near = dilate(core, inner)
    ring = np.clip(dilate(core, outer) - near, 0.0, 1.0) * np.asarray(inside, float)
    reach = outer + 1  # each texel weighs the ring round its own stretch of the bit
    ring_n = box_blur(ring, reach)
    share = box_blur(hue * ring, reach) / np.maximum(ring_n, 1e-9)
    ring_v = box_blur(v * ring, reach) / np.maximum(ring_n, 1e-9)
    own = (ring_n > 1e-6) & (share >= s["glow_ring_same"]) & (v - ring_v < s["glow_ring_contrast"])
    if surface is not None:
        ring = (1.0 - near) * np.asarray(inside, float)
        ring_n, share, ring_v = surface_ring(ring, hue * ring, v, surface)
        own |= (ring_n > 1e-6) & (share >= s.get("glow_surface_same", FIXED["glow_surface_same"])) & (v - ring_v < s["glow_ring_contrast"])
    vote = box_blur(own * core, inner) / np.maximum(box_blur(core, inner), 1e-9)  # a bit decides as one
    drop = ((vote > 0.5) & (core > 0)).astype(float)
    return mask * (1.0 - dilate(drop, 1))


def thin_only(mask, max_width: float):
    """`mask` without its parts wider than `max_width` texels (0 keeps everything).

    A part that survives shrinking by half the width is wide: a plate, not a line. It is dropped
    with a texel to spare, so no glowing rim is left round it.
    """
    if max_width <= 0:
        return mask
    r = max(1, int(round(max_width / 2)))
    core = (mask > 0.5).astype(float)
    shrunk = 1.0 - dilate(1.0 - core, r)
    return mask * (1.0 - dilate(shrunk, r + 1))


GLOW_CAP_STEPS = ("only beside a solid accent", "a closer hue", "thin lines only", "dropped")
GLOW_FAINT_REACH = 2        # cap step 1: a faint match glows only this many texels from a solid one (a line's soft edge)
GLOW_CLOSE_HUE = {"lo": 0.10, "hi": 0.30, "max_angle": 15.0}  # cap step 2: a stronger, closer match of the hue
GLOW_THIN = 2               # cap step 3: only accents up to this many texels wide (at 1024) glow
GLOW_PAST_EDGE = 4          # a glow in the model's own paint runs on this many texels (at 1024) over an island's edge
GLOW_CORE = 3               # --glow-own-paint: an accent's core up to twice this many texels (at 1024) wide glows with it
GLOW_SEEN = 0.1             # a texel whose glow weight passes this counts as glowing (x3 strength: plainly visible)


def _hex(colour) -> str:
    return "#" + "".join(f"{round(x * 255):02x}" for x in colour)


def glow_masks(a_s, inside, keep, s: dict, thin_scale: float, steps: list[int], surface: dict | None = None):
    """One glow mask per `--glow` colour, each narrowed as far as its step on the cap's ladder (0: as asked;
    see GLOW_CAP_STEPS), and the bright/dark splits for the report."""
    masks, splits = [], {}
    for c, step in zip(s["glow"], steps):
        if step >= len(GLOW_CAP_STEPS):
            masks.append(np.zeros(inside.shape))
            continue
        raw = accent_mask(a_s, c, **(GLOW_CLOSE_HUE if step >= 2 else {})) * inside
        if step >= 1:
            # accent_mask is soft: a dark cape near the hue of a red eye matches at 0.3-0.5 all over, too little to
            # count as an accent and to be judged by thin_only, but it glowed (the black knight, D274 of the
            # AssetFurnace Support notes)
            raw = raw * dilate((raw > 0.5).astype(float), GLOW_FAINT_REACH)
        width = s["glow_max_width"] * thin_scale
        if step >= 3:
            width = min(width, GLOW_THIN * thin_scale) if width > 0 else GLOW_THIN * thin_scale
        # split only what would glow: the thin lines left after the wide parts (a face, a plate) and the head are out
        m, split = glow_only_bright(thin_only(raw, width) * keep, a_s, inside, s)
        if split is not None:
            splits[_hex(c)] = split
        masks.append(glow_off_its_own_hue(m, a_s, c, inside, thin_scale, s, surface))
    return masks, splits


def glow_weight(m, grow: int, keep):
    """(the accent widened by `grow` texels, its soft halo): how strongly each texel glows, 0..1 each."""
    grown = np.clip(np.maximum(box_blur(dilate(m, grow), 1), m), 0.0, 1.0) * keep
    halo = box_blur(dilate(m, grow + 2), 2) * 0.20 * keep  # widening never crosses onto the head
    return grown, halo


def line_part(m, inside, line_width: float, whole_lines):
    """The part of the accent `m` that is thin lines, up to `line_width` texels wide: what widening and one flat
    colour help at a game's camera. The rest, an eye or an ember spot, has shading, a pupil or a glint of its own.
    Past an island's edge nothing says how wide the accent is, so a sliver of an eye that a UV seam cut off counts as
    part of something wider: only other paint next to the accent makes it thin. `whole_lines(core, wide)` (0/1 per
    texel, `prop_ready.lines_as_a_whole`) decides for each accent as one, so a crack with a wide fork stays a line."""
    core = np.asarray(m) > 0.5
    r = max(1, int(round(line_width / 2)))
    other_paint = (np.asarray(inside, bool) & ~core).astype(float)
    wide = core * dilate(core * (1.0 - dilate(other_paint, r)), r)
    line = whole_lines(core, wide)
    return m * dilate(line, GLOW_FAINT_REACH) * (1.0 - core * (1.0 - line))


def glow_share(masks, grow: int, keep, inside, line_width: float = 0.0, whole_lines=None) -> float:
    """The share of the figure's texels that visibly glow, faint parts included: what a player sees, and what
    ArcherSoul counted on the knight (25 %) where `accent_share` said 1 %. With `line_width` only lines are widened
    (`line_part`)."""
    if not masks or not inside.any():
        return 0.0
    weight = np.zeros(inside.shape)
    for m in masks:
        line = line_part(m, inside, line_width, whole_lines) if line_width else m
        grown, halo = glow_weight(line, grow, keep)
        weight = np.maximum(weight, np.broadcast_to(grown + halo * (1 - grown), inside.shape))
        if line_width:
            weight = np.maximum(weight, m * keep)
    return float((weight[inside] > GLOW_SEEN).mean())


def narrowed_glow(a_s, inside, keep, s: dict, thin_scale: float, grow: int, cap: float,
                  surface: dict | None = None, line_width: float = 0.0, whole_lines=None) -> dict:
    """The glow masks inside `keep`, the colour that lights most narrowed one step at a time while more than `cap`
    of the figure glows: {masks, splits, steps, share, before, first (the masks as asked)}. `line_width` and
    `whole_lines` as in `line_part`."""
    steps = [0] * len(s["glow"])
    masks, splits = glow_masks(a_s, inside, keep, s, thin_scale, steps, surface)
    first = masks
    share = before = glow_share(masks, grow, keep, inside, line_width, whole_lines)
    while cap < 1.0 and share > cap:
        live = [i for i, step in enumerate(steps) if step < len(GLOW_CAP_STEPS)]
        if not live:
            break
        worst = max(live, key=lambda i: glow_share([masks[i]], grow, keep, inside, line_width, whole_lines))
        steps[worst] += 1
        masks, splits = glow_masks(a_s, inside, keep, s, thin_scale, steps, surface)
        share = glow_share(masks, grow, keep, inside, line_width, whole_lines)
    return {"masks": masks, "splits": splits, "steps": steps, "share": share, "before": before, "first": first}


def head_glow(a_s, inside, head_keep, s: dict, thin_scale: float, grow: int, cap: float,
              surface: dict | None = None) -> dict:
    """The glow on the head alone, as `narrowed_glow` gives it: each colour's solid core in the closer hue, of any
    width. Eyes and a visor slit are compact patches of the glow's own colour, not lines: the width gate took the
    warden's eyes for plates and the soft match lit his cheeks and nape (skin 0.3-0.75 like his eye orange; 19 of
    10,807 glowing texels were eye, round 27 of the AssetFurnace Support notes). Past the cap it narrows as the body."""
    masks = []
    for c in s["glow"]:
        close = accent_mask(a_s, c, **GLOW_CLOSE_HUE) * inside
        # the soft edge only right at the solid core, so a slit's edge is not a hard staircase (round 27's reviewer)
        masks.append(close * dilate((close > 0.5).astype(float), GLOW_FAINT_REACH) * head_keep)
    share = glow_share(masks, grow, head_keep, inside)
    if cap < 1.0 and share > cap:
        return narrowed_glow(a_s, inside, head_keep, s, thin_scale, grow, cap, surface)
    return {"masks": masks, "splits": {}, "steps": [0] * len(s["glow"]), "share": share, "before": share,
            "first": masks}


def glow_paint(v, masks, s: dict, grow: int, keep=1.0):
    """The glow masks painted into the colours `v` (sRGB 0..1) in their glow colour, widened and with a soft halo,
    and the emission map they glow by: (colours, emission)."""
    emission = np.zeros_like(v)
    for colour, m in zip(s["glow"], masks):
        col = np.asarray(colour, float)
        grown, halo = glow_weight(m, grow, keep)
        v = v * (1 - grown[..., None]) + col * grown[..., None]
        v = np.clip(v + col * (halo * (1 - grown))[..., None] * 0.35, 0.0, 1.0)
        emission = np.maximum(emission, col * np.clip(grown + halo * (1 - grown), 0.0, 1.0)[..., None])
    return v, emission


def own_paint_glow(v, masks, lines, emission, inside, s: dict, past: int = 1):
    """`emission` with the accents that are no line (`line_part`) glowing in the model's own paint `v` (sRGB 0..1):
    a pupil stays dark, an iris keeps its shading. The map is written for the strength a game multiplies it by, so
    their light is `glow_patch_light` times the paint at any strength. It runs on `past` texels over the UV islands'
    edges: stopped right there, every seam through an eye showed as a dark dotted line."""
    paint = to_srgb(np.clip(to_linear(v) * (s["glow_patch_light"] / s["glow_strength"]), 0.0, 1.0))
    own = np.zeros_like(emission)
    for m, line in zip(masks, lines):
        own = np.maximum(own, paint * np.clip(m - line, 0.0, 1.0)[..., None])
    return np.maximum(emission, push_out(own, inside, past)[0])


def filled_cores(m, r: int):
    """The accent `m` with what it encloses: a bolt's white core carries no hue, only its edges match the glow's
    colour. A closing by `r` texels, so a core up to twice that wide glows with its edges."""
    solid = (np.asarray(m) > 0.5).astype(float)
    return np.maximum(m, 1.0 - dilate(1.0 - dilate(solid, r), r))


def flat_glow(srgb, inside, s: dict, surface: dict | None = None, whole_lines=None):
    """The glow of a model without a rig (a prop, a slime, a rock creature) from its own painted atlas (sRGB 0..1)
    and the texels inside its UV islands: (colours, emission or None, numbers). The body's rules: the hue, the
    width gate, the bright split and the cap's ladder; nothing of the head's, which needs bones to find. With
    `whole_lines` (`line_part`) eyes are told by their width: a thin line is painted in the glow's colour and widened
    as on a figure, anything wider keeps its paint and glows in it (`own_paint_glow`)."""
    srgb = np.asarray(srgb, dtype=np.float64)
    inside = np.asarray(inside, bool)
    scale = srgb.shape[1] / 1024  # widths are given in texels at 1024
    grow = int(round(s["glow_grow"] * scale))
    cap = s.get("glow_max_area", 1.0)
    line_width = s["glow_line_width"] * scale if whole_lines else 0.0
    glow = narrowed_glow(srgb, inside, 1.0, s, scale, grow, cap, surface, line_width, whole_lines)
    stats = {"glow_share": glow["share"], "glow_split": glow["splits"]}
    if any(glow["steps"]):
        stats["glow_cap"] = {"before": glow["before"], "after": glow["share"], "cap": cap,
                             "steps": {_hex(c): GLOW_CAP_STEPS[step - 1]
                                       for c, step in zip(s["glow"], glow["steps"]) if step}}
    if not glow["masks"] or glow["share"] <= 0:
        return srgb, None, stats
    if not whole_lines:
        return (*glow_paint(srgb, glow["masks"], s, grow), stats)
    lines = [line_part(m, inside, line_width, whole_lines) for m in glow["masks"]]
    past = max(1, int(round(GLOW_PAST_EDGE * scale)))
    colours, emission = glow_paint(srgb, lines, s, grow)
    return colours, own_paint_glow(srgb, glow["masks"], lines, emission, inside, s, past), stats


def head_solid(masks, head_keep, inside) -> float:
    """The share of the head's own texels that hold a solid match of a glow colour: eyes or a visor slit give a few
    per cent, a head with nothing of the colour 0."""
    on_head = inside & (np.broadcast_to(head_keep, inside.shape) > 0.5)
    if not masks or not on_head.any():
        return 0.0
    return float((np.max(masks, axis=0)[on_head] > 0.5).mean())


def compose(alb_lin, lit, cov, s: dict, exclude=None, head=None, surface=None):
    """The atlas colours from the bakes: (albedo sRGB, emission sRGB or None, numbers).

    `alb_lin` is the painted colour (linear), `lit` the sky light on the normal-mapped surface,
    `cov` the share of each texel inside an island, all at atlas size. `exclude` (optional, 0..1)
    marks where nothing may glow (the head with --glow-not-on-head, the hands with --glow-not-on-hands), `head`
    (optional, 0..1) the head's skin weights, where the glow stays with --glow-where head and where it goes by
    itself with --glow-where auto when the cap fires and the glow's colour lies on the head (TODO 198). `surface`
    (optional, `atlas_surface`) lets the glow measure what lies round a glowing bit on the surface, across the seams.
    """
    inside = cov > 0
    a_s = to_srgb(alb_lin)
    scale = s["atlas"] / 1024  # widths are given in texels at 1024
    # which lines are thin enough to glow is judged in centimetres: by the body's own density when it was measured
    # (a grown face packs the body denser; counted in texels, the gate flipped, D231 of the AssetFurnace Support notes)
    body = s.get("body_texels_per_cm")
    thin_scale = body / s["glow_ref_texels_per_cm"] if body else scale
    where = s.get("glow_where") or ("head" if s.get("glow_only_on_head") else "body")
    off_keep = 1.0 if exclude is None else 1.0 - smoothstep(0.2, 0.5, exclude)
    # only skin plainly the head's: a neck weighted to it in part glowed under a mask (the warden, D279)
    head_keep = None if head is None else smoothstep(0.75, 0.95, head)
    keep = (0.0 if head_keep is None else head_keep) if where == "head" else off_keep
    grow = int(round(s["glow_grow"] * scale))
    cap = s.get("glow_max_area", 1.0)
    if where == "head" and head_keep is not None:
        glow = head_glow(a_s, inside, head_keep, s, thin_scale, grow, cap, surface)
    else:
        glow = narrowed_glow(a_s, inside, keep, s, thin_scale, grow, cap, surface)
    auto = None
    if where == "auto" and glow["before"] > cap and head_keep is not None and s["glow"]:
        # the colour lit more than the cap: if it lies on the head too (eyes, a visor), the head alone glows; colour
        # cannot tell a red eye slit from the same red on the trims, the skin weights can (the black knight, D276)
        on_head = head_glow(a_s, inside, head_keep, s, thin_scale, grow, cap, surface)
        solid = head_solid(on_head["first"], head_keep, inside)
        if solid >= s["glow_auto_head_solid"] and on_head["share"] > 0:
            auto = {"before": glow["before"], "body": glow["share"], "head": on_head["share"], "cap": cap,
                    "head_solid": solid}
            keep, glow = head_keep, on_head
    masks, splits, steps, share, before = (glow[k] for k in ("masks", "splits", "steps", "share", "before"))
    found = np.max(masks, axis=0) if masks else np.zeros(inside.shape)
    grey = inside & (found < 0.1)
    lum = a_s.mean(-1)
    stats = {"island_share": float(inside.mean()),
             "lightness_before": _percentiles(lum[grey]),
             "accent_share": float((found[inside] > 0.5).mean()) if inside.any() else 0.0,
             "glow_split": splits, "glow_share": share, "glow_where": where}
    if auto:
        stats["glow_auto"] = auto
    if any(steps):
        stats["glow_cap"] = {"before": before, "after": share, "cap": cap,
                             "steps": {_hex(c): GLOW_CAP_STEPS[step - 1]
                                       for c, step in zip(s["glow"], steps) if step}}
    t = auto_readability(a_s, grey) if s["readability"] == "auto" else float(s["readability"])
    stats["readability"] = t
    stats["readability_pivot"] = readability_pivot(a_s, grey, t)
    v = curve_at(a_s, t, stats["readability_pivot"])
    if s["shade_lo"] != 1.0 or s["shade_hi"] != 1.0:
        ref = float(np.percentile(lit[inside], 97)) if inside.any() else 1.0
        filled, _ = push_out(lit[..., None], inside, 2)
        shade = s["shade_lo"] + (s["shade_hi"] - s["shade_lo"]) * np.clip(box_blur(filled[..., 0], 1) / max(ref, 1e-6), 0, 1)
        v = np.clip(v * shade[..., None], 0.0, 1.0)
    emission = None
    if masks and share > 0:
        if s.get("glow_own_paint"):
            filled = [filled_cores(m, max(1, int(round(GLOW_CORE * scale)))) * keep for m in masks]
            emission = own_paint_glow(v, filled, [0.0] * len(filled), np.zeros_like(v), inside, s,
                                      max(1, int(round(GLOW_PAST_EDGE * scale))))
        else:
            v, emission = glow_paint(v, masks, s, grow, keep)
        stats["accent_share_widened"] = float((emission.max(-1)[inside] > 0.5).mean())
    stats["lightness_after"] = _percentiles(v.mean(-1)[grey])
    mean = v[inside].mean(0) if inside.any() else np.full(3, 0.5)
    v, have = push_out(v, inside, s["fill_px"])
    v[~have] = mean
    if emission is not None:
        emission, have = push_out(emission, inside, s["fill_px"])
        emission[~have] = 0.0
    return v, emission, stats


def _percentiles(values) -> list[float]:
    """sRGB 0..255 at the 1/5/25/50/75/95/99th percentiles: how dark and how spread a figure is."""
    if len(values) == 0:
        return []
    return [round(float(p), 1) for p in np.percentile(np.asarray(values) * 255, [1, 5, 25, 50, 75, 95, 99])]


def write_png(path, rgb) -> None:
    """8-bit RGB PNG from float sRGB (H, W, 3) whose row 0 is the bottom, as Blender stores images."""
    a = (np.clip(np.asarray(rgb)[::-1], 0, 1) * 255.0 + 0.5).astype(np.uint8)
    h, w, _ = a.shape
    f = a.astype(np.int16)
    f[:, 1:, :] -= a[:, :-1, :].astype(np.int16)  # PNG filter 1 (Sub)
    f = (f & 0xFF).astype(np.uint8)
    raw = b"".join(b"\x01" + f[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


# --- bones and weights ----------------------------------------------------------------------

# --- the feet ---------------------------------------------------------------------------------

def feet_plan(parts: list[dict], mode: str = "auto", height: float = 1.8, s: dict | None = None) -> dict | None:
    """What to do with a sole the generator made up below the pictures' feet, from the outline check's parts
    (`image_to_3dlab.outline_check`, as plain dicts): the parts below the outline that start on the floor and stay at
    foot level are that sole, and the farthest one says how high it reaches (a share of the height). A second shoe
    glued under the real one reaches far (6-7 % on three figures) and is cut off; a heel a little too high (3.5 %) is
    pressed flat, which keeps the shoe's length. None when there is nothing to do."""
    s = s or FIXED
    soles = [p for p in parts if p["side"] == "below" and p["low"] <= s["feet_floor"] and p["high"] <= s["feet_top"]]
    if mode == "off" or not soles:
        return None
    reach = max(float(p["reach"]) for p in soles)
    auto = mode == "auto"
    if mode == "auto":
        mode = "cut" if reach >= s["feet_cut_at"] else "squash" if reach >= s["feet_squash_at"] else None
    sole = s["feet_sole_m"] / height if mode == "squash" else 0.0
    if mode is None or (mode == "squash" and reach <= sole):
        return None
    return {"mode": mode, "at": round(reach, 4), "sole": round(sole, 4), "parts": len(soles), "auto": auto}


def splintered(found: dict, height: float = 1.8, s: dict | None = None) -> bool:
    """Whether a cut left plates of the made-up shoe lying out in front (`splinters`' result): enough thin sole that
    reaches far enough past the boot. A boot's own toe can leave a small thin tip (a pointed shoe); the Revolverheld's
    cut left blades several centimetres long (D206)."""
    s = s or FIXED
    return (found.get("reach_m", 0.0) >= s["feet_splinter_reach"] * height
            and found.get("thin_m2", 0.0) >= s["feet_splinter_area"] * height * height)


def feet_heights(z, plan: dict):
    """Heights (shares of the figure's height from its lowest point) after the feet are fixed, from the new lowest
    point: a cut lays what was below it on the floor and moves the rest down by the cut; a squash presses what was
    below into the sole and moves the rest down by the difference, so the shoe stays joined."""
    z = np.asarray(z, dtype=np.float64)
    at = plan["at"]
    if plan["mode"] == "cut":
        return np.maximum(z - at, 0.0)
    return np.where(z <= at, z * (plan["sole"] / at), z - (at - plan["sole"]))


def feet_drop(plan: dict) -> float:
    """How far everything above the fixed feet moves down, as a share of the height."""
    return plan["at"] - (plan["sole"] if plan["mode"] == "squash" else 0.0)


def feet_positions(positions, plan: dict, up: int = 1):
    """A model's points with the same feet (`feet_heights`), scaled back to its own height on its own floor; the
    colour check draws the source this way so it stands like the fixed figure."""
    out = np.array(positions, dtype=np.float64)
    bottom = float(out[:, up].min())
    size = max(float(out[:, up].max()) - bottom, 1e-12)
    out[:, up] = bottom + feet_heights((out[:, up] - bottom) / size, plan) * size / (1.0 - feet_drop(plan))
    return out


def _thin_soles(vertices, faces, floor, height, thin, feet, radius):
    """The soles (faces facing the floor at the floor, near `feet` if given) and, for each, whether another surface
    lies above it closer than `thin` (a share of the height): (triangles, areas, sole mask, thin mask over the soles,
    floor, height)."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    z = v[:, 2]
    floor = float(z.min()) if floor is None else float(floor)
    height = float(z.max() - floor) if height is None else float(height)
    tri = v[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    nz = cross[:, 2] / np.maximum(2.0 * area, 1e-18)
    sole = (nz < -0.9) & (tri[:, :, 2].max(axis=1) <= floor + 0.002 * height) & (area > 0)
    if feet is not None and len(feet):
        feet = np.asarray(feet, dtype=np.float64)[:, :2]
        c2 = tri[:, :, :2].mean(axis=1)
        near_foot = np.zeros(len(tri), dtype=bool)
        for q in feet:
            near_foot |= ((c2 - q) ** 2).sum(axis=1) <= (radius * height) ** 2
        sole &= near_foot
    reach = floor + thin * height
    over = tri[~sole & (tri[:, :, 2].min(axis=1) < reach) & (area > 0)]
    points = tri[sole].mean(axis=1)
    hit = np.zeros(len(points), dtype=bool)
    if len(over) and len(points):
        a, b, c = over[:, 0], over[:, 1], over[:, 2]
        d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        ok = np.abs(d) > 1e-18
        a, b, c, d = a[ok], b[ok], c[ok], d[ok]
        for start in range(0, len(points), 256):
            p = points[start:start + 256, None, :]
            w0 = ((b[:, 1] - c[:, 1]) * (p[..., 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (p[..., 1] - c[:, 1])) / d
            w1 = ((c[:, 1] - a[:, 1]) * (p[..., 0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (p[..., 1] - c[:, 1])) / d
            w2 = 1.0 - w0 - w1
            zz = w0 * a[:, 2] + w1 * b[:, 2] + w2 * c[:, 2]
            inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            hit[start:start + 256] = (inside & (zz > p[..., 2] + 1e-4 * height) & (zz < reach)).any(axis=1)
    return tri, area, sole, hit, floor, height


def _raster(tris2d, lo, cell: float, shape) -> np.ndarray:
    """Which cells of a grid (corner `lo`, square cells `cell` wide, `shape` cells) the triangles (n, 3, 2) cover, grown
    by one cell all round, so their rims and the crease where they meet something else count as covered."""
    grid = np.zeros(shape, dtype=bool)
    for t in tris2d:
        i0, j0 = np.floor((t.min(axis=0) - lo) / cell).astype(int)
        i1, j1 = np.floor((t.max(axis=0) - lo) / cell).astype(int)
        ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
        centres = lo + (np.stack([ii.ravel(), jj.ravel()], axis=1) + 0.5) * cell
        a, b, c = t
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) > 1e-18:
            w0 = ((b[1] - c[1]) * (centres[:, 0] - c[0]) + (c[0] - b[0]) * (centres[:, 1] - c[1])) / d
            w1 = ((c[1] - a[1]) * (centres[:, 0] - c[0]) + (a[0] - c[0]) * (centres[:, 1] - c[1])) / d
            inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (1.0 - w0 - w1 >= -1e-9)
            grid[ii.ravel()[inside], jj.ravel()[inside]] = True
        for p in t:  # a triangle smaller than a cell still marks its own
            i, j = np.floor((p - lo) / cell).astype(int)
            grid[i, j] = True
    grown = grid.copy()
    grown[1:] |= grid[:-1]
    grown[:-1] |= grid[1:]
    grown[:, 1:] |= grid[:, :-1]
    grown[:, :-1] |= grid[:, 1:]
    return grown


def plate_faces(vertices, faces, floor: float | None = None, height: float | None = None,
                thin: float | None = None, feet=None, radius: float = 0.12, rise: float | None = None):
    """Which faces are the thin plates a cut left of a made-up shoe (`splinters`), to clear them instead of pressing the
    whole sole flat (Deniz kept the cut Daemonenhexer, splinters and all, over the pressed one, #172 of the AssetFurnace
    Support notes): the thin soles themselves, every face lower than `thin` (a share of the height) above the floor that
    lies wholly over them (the plate's top and rims), every face that low whose corners all belong to those, and every
    face that low which hangs on them out past the boot's own thick sole (a toe of the made-up shoe that tilts up off
    the floor, so it is no sole, yet stays a spike once the plate is gone; the Daemonenhexer, D210). A boot's walls rise
    higher and its own sole is thick, so they stay; the hole left at the toe is closed by the caller. `thin` (a plate,
    default `feet_plate_thin`) and `rise` (what lies on it, default `feet_plate_rise`) are shares of the height: a real
    toe is thicker than a plate and thins only at its rim, so its core counts as boot and the flood stops there (#183)."""
    thin = FIXED["feet_plate_thin"] if thin is None else thin
    rise = FIXED["feet_plate_rise"] if rise is None else rise
    tri, _area, sole, hit, floor, height = _thin_soles(vertices, faces, floor, height, thin, feet, radius)
    drop = np.zeros(len(tri), dtype=bool)
    if not hit.any():
        return drop
    drop[np.flatnonzero(sole)[hit]] = True
    cell = max(rise * height / 10.0, 1e-4)
    flat = tri[:, :, :2].reshape(-1, 2)
    lo = flat.min(axis=0) - 2 * cell
    shape = tuple(np.ceil((flat.max(axis=0) + 2 * cell - lo) / cell).astype(int) + 1)
    plates = _raster(tri[drop][:, :, :2], lo, cell, shape)
    thick = _raster(tri[np.flatnonzero(sole)[~hit]][:, :, :2], lo, cell, shape)

    def covered(grid, points):
        ij = np.floor((points - lo) / cell).astype(int)
        return grid[ij[..., 0], ij[..., 1]]

    low = tri[:, :, 2].max(axis=1) < floor + rise * height
    corners = np.concatenate([tri[:, :, :2], tri[:, :, :2].mean(axis=1, keepdims=True)], axis=1)
    drop |= low & covered(plates, corners).all(axis=1)
    f = np.asarray(faces, dtype=np.int64)
    used = np.zeros(int(f.max()) + 1, dtype=bool)
    used[f[drop].ravel()] = True
    drop |= low & used[f].all(axis=1)
    # what still hangs on the plates, low and out past the boot's thick sole, goes too (a bounded flood)
    outside = low & ~covered(thick, corners[:, 3])
    for _ in range(200):
        used[f[drop].ravel()] = True
        more = outside & ~drop & used[f].any(axis=1)
        if not more.any():
            break
        drop |= more
    return drop


def splinters(vertices, faces, floor: float | None = None, height: float | None = None,
              thin: float | None = None, feet=None, radius: float = 0.12) -> dict:
    """How much of a figure's soles is a thin plate: the soles are the faces facing the floor at the floor (`floor`,
    else the lowest point), with `feet` (the foot and toe bones' points, x and y) only those within `radius` (a share
    of the height) of one, so a robe or a cape lying on the floor is no sole; from each, straight up, the first
    surface it meets. A cut through a boot closes a hollow shell, so above its sole lies the boot's inside, decimetres
    high; a made-up shoe longer than the boot leaves the front of its toe as a flat plate a few millimetres thick
    lying out in front (the Revolverheld, D206). Returns the soles' area and the area under which another surface lies
    closer than `thin` (a share of the height), in square metres, that share, and how far the plates reach past the
    thick part of the soles (metres). `thin` defaults to `feet_plate_thin`."""
    thin = FIXED["feet_plate_thin"] if thin is None else thin
    tri, area, sole, hit, floor, height = _thin_soles(vertices, faces, floor, height, thin, feet, radius)
    if not sole.any():
        return {"sole_m2": 0.0, "thin_m2": 0.0, "thin_share": 0.0, "reach_m": 0.0}
    points = tri[sole].mean(axis=1)
    sole_area = area[sole]
    thin_area = float(sole_area[hit].sum())
    # how far the plates reach past the thick part of the soles (the boot itself), area-weighted 90th percentile
    reach_m = 0.0
    if hit.any() and (~hit).any():
        thick = points[~hit][:, :2]
        dist = np.array([np.sqrt(((thick - q) ** 2).sum(axis=1)).min() for q in points[hit][:, :2]])
        order = np.argsort(dist)
        cum = np.cumsum(sole_area[hit][order])
        reach_m = float(dist[order][np.searchsorted(cum, 0.9 * cum[-1])])
    elif hit.any():
        reach_m = float(np.ptp(points[hit][:, :2], axis=0).max())
    return {"sole_m2": round(float(sole_area.sum()), 5), "thin_m2": round(thin_area, 5),
            "thin_share": round(thin_area / max(float(sole_area.sum()), 1e-12), 4), "reach_m": round(reach_m, 4)}


def _polygon_area(poly) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _inside(points, poly):
    """Which of `points` (n, 2) lie inside the polygon (m, 2), by the even-odd rule."""
    x, y = points[:, 0][:, None], points[:, 1][:, None]
    x0, y0 = poly[:, 0][None, :], poly[:, 1][None, :]
    x1, y1 = np.roll(poly[:, 0], -1)[None, :], np.roll(poly[:, 1], -1)[None, :]
    crosses = (y0 > y) != (y1 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        at = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
    return (crosses & (x < at)).sum(axis=1) % 2 == 1


def nested_caps(polygons: list) -> list[bool]:
    """For the caps that close a cut (each an (n, 2) outline seen from below), which lie inside a larger one: the
    generator builds a second wall a few millimetres inside the outer one, and its cap would be a second sole inside
    the first; only the outer cap stays."""
    polygons = [np.asarray(p, dtype=np.float64) for p in polygons]
    order = sorted(range(len(polygons)), key=lambda i: -_polygon_area(polygons[i]))
    inner, kept = [False] * len(polygons), []
    for i in order:
        if any(_inside(polygons[i], polygons[k]).mean() >= 0.5 for k in kept):
            inner[i] = True
        else:
            kept.append(i)
    return inner


def shares_finer_model(s: dict, own_normal_map: bool) -> bool:
    """Whether the normal map can be baked from the very objects the colour is baked from (--colour-from and
    --normal-from name one file). Not when that model brings a normal map of its own (OWN_NORMAL_MAP): the colour bake
    makes its surface glow its paint, which takes the map off it. Nor with --normal-smooth, which is for the normal map
    alone: the colour's rays read the model as it came."""
    if not s.get("colour_from") or not s.get("normal_from") or own_normal_map or s.get("normal_smooth"):
        return False
    return Path(s["normal_from"]).resolve() == Path(s["colour_from"]).resolve()


def flat_normal_source(smooth_faces: int, faces: int, s: dict | None = None) -> bool:
    """Whether a finer model the normal map is baked from came in shaded flat: no face smooth (a glTF without vertex
    normals is flat by the spec) and dense enough to be a generator's output rather than a hard-edged prop, so its
    small facets would be baked as noise; such a model is shaded smooth first."""
    s = s or FIXED
    return smooth_faces == 0 and faces >= s["normal_source_flat_faces"]


def normals_came_flat(points, normals, smooth_faces: int | None = None, s: dict | None = None) -> bool:
    """Whether a model came in shaded flat, so `--keep-normals` has no smooth normals to keep: no face smooth (a glTF
    without normals is flat by the spec, as `flat_normal_source` says for a finer model), or its corner normals (POINTS,
    NORMALS: (n, 3, 3) per triangle corner) are its faces' own but for a few."""
    s = s or FIXED
    if smooth_faces == 0:
        return True
    p, n = np.asarray(points, float).reshape(-1, 3, 3), np.asarray(normals, float).reshape(-1, 3, 3)
    face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    size = np.linalg.norm(face, axis=1)
    use = size > 1e-12
    if not use.any():
        return True
    face = face[use] / size[use, None]
    n = n[use] / np.maximum(np.linalg.norm(n[use], axis=2, keepdims=True), 1e-12)
    off = np.einsum("tk,tck->tc", face, n) < math.cos(math.radians(s["keep_normals_flat_deg"]))
    return float(off.mean()) <= s["keep_normals_flat_share"]


def _places(points, tol: float) -> np.ndarray:
    """One id per place: points closer than TOL along every axis share it (eight grids of cell 2 TOL, each shifted by
    half a cell along some axes, so no pair that close falls on a cell border in all of them), points more than about
    3.5 TOL apart never do."""
    p = np.asarray(points, float).reshape(-1, 3)
    if not len(p):
        return np.zeros(0, np.int64)
    groups = []
    for shift in np.array([(x, y, z) for x in (0.0, 0.5) for y in (0.0, 0.5) for z in (0.0, 0.5)]):
        cells = np.floor(p / (2.0 * tol) + shift).astype(np.int64)
        groups.append(np.unique(cells, axis=0, return_inverse=True)[1].ravel())
    label = np.arange(len(p))
    for _ in range(64):          # each round joins the groups of every grid; chains settle in a few
        before = label
        for g in groups:
            low = np.full(int(g.max()) + 1, len(p), np.int64)
            np.minimum.at(low, g, label)
            label = low[g]
        if np.array_equal(label, before):
            break
    return np.unique(label, return_inverse=True)[1].ravel()


def _rotated(ids):
    """Each triangle's place ids started at its smallest: the same triangle with the same winding gives the same row."""
    first = np.argmin(ids, axis=1)
    return np.take_along_axis(ids, (first[:, None] + np.arange(3)) % 3, axis=1)


def kept_normals(source_points, source_normals, final_points, final_vertices, smooth_faces: int | None = None,
                 s: dict | None = None, face_points=None) -> np.ndarray:
    """`--keep-normals`: per final triangle corner the source's normal to keep, or a zero vector (made anew).

    SOURCE_POINTS and SOURCE_NORMALS are the model's triangles as it came, (n, 3, 3) corner positions and corner
    normals, recorded in the final mesh's frame before the cleaning; FINAL_POINTS (m, 3, 3) and FINAL_VERTICES (m, 3)
    the finished mesh's triangles. A final triangle with the same three places and winding as a source triangle is a
    source triangle and takes its corner normals, matched by place, so the two sides of a welded texture seam each keep
    their own; a vertex (or place) any of whose final triangles is not one (thinned, cut at the feet, merged, turned
    round) keeps none on any corner, so the normals made anew blend in over the next triangle instead of stepping at the
    thinned area's border. A vertex on a crease of the final mesh (`crease_places`: an edge whose two triangles stand
    more than `sharp_deg` apart, which the game step makes hard) keeps none either: Finish's retopo exports every model
    smooth across every crease, so a kept normal there leans across it and shades a darker patch, while the hard edge
    made anew is true to the shape. A source that came in shaded flat (`normals_came_flat`) keeps none. Given
    FACE_POINTS (`--keep-normals-face`: a grafted face's points in the final mesh's frame), only the face and the
    body round its seam keep theirs (`face_band`)."""
    s = s or FIXED
    sp = np.asarray(source_points, float).reshape(-1, 3, 3)
    sn = np.asarray(source_normals, float).reshape(-1, 3, 3)
    fp = np.asarray(final_points, float).reshape(-1, 3, 3)
    fv = np.asarray(final_vertices, np.int64).reshape(-1, 3)
    out = np.zeros_like(fp)
    if not len(sp) or not len(fp) or normals_came_flat(sp, sn, smooth_faces, s):
        return out
    ids = _places(np.concatenate([sp.reshape(-1, 3), fp.reshape(-1, 3)]), s["keep_normals_tol_m"])
    sid, fid = ids[:3 * len(sp)].reshape(-1, 3), ids[3 * len(sp):].reshape(-1, 3)
    usable = (np.linalg.norm(sn, axis=2) > 0.5).all(axis=1)     # a corner without a normal: no source triangle
    table: dict = {}
    for i, key in enumerate(map(tuple, _rotated(sid).tolist())):
        if usable[i]:
            table.setdefault(key, i)
    match = np.array([table.get(key, -1) for key in map(tuple, _rotated(fid).tolist())], np.int64)
    match[(fid[:, 0] == fid[:, 1]) | (fid[:, 1] == fid[:, 2]) | (fid[:, 0] == fid[:, 2])] = -1
    new = match < 0
    bad_place = np.zeros(int(ids.max()) + 1, bool)
    bad_place[fid[new].ravel()] = True
    bad_vertex = np.zeros(int(fv.max()) + 1, bool)
    bad_vertex[fv[new].ravel()] = True
    rows = np.nonzero(~new)[0]
    src = match[rows]
    corner = (sid[src][:, None, :] == fid[rows][:, :, None]).argmax(axis=2)   # each final corner's source corner
    picked = sn[src[:, None], corner]
    out[rows] = picked / np.linalg.norm(picked, axis=2, keepdims=True)
    bad_place |= crease_places(fp, fid, s["sharp_deg"], len(bad_place))
    if face_points is not None:
        bad_place |= ~face_band(fp, fid, face_points, s, len(bad_place))
    out[new[:, None] | bad_place[fid] | bad_vertex[fv]] = 0.0
    return out


def nearest_within(points, targets, reach: float) -> np.ndarray:
    """Per point of POINTS (n, 3), whether a point of TARGETS (k, 3) lies within REACH of it (in chunks)."""
    p = np.asarray(points, float).reshape(-1, 3)
    t = np.asarray(targets, float).reshape(-1, 3)
    out = np.zeros(len(p), bool)
    if not len(p) or not len(t):
        return out
    tt = (t ** 2).sum(axis=1)
    rows = max(1, 4_000_000 // len(t))
    for i in range(0, len(p), rows):
        c = p[i:i + rows]
        out[i:i + rows] = ((c ** 2).sum(axis=1)[:, None] + tt[None, :] - 2.0 * c @ t.T).min(axis=1) <= reach * reach
    return out


def face_band(points, places, face_points, s: dict | None = None, count: int | None = None) -> np.ndarray:
    """Per place id, whether `--keep-normals-face` lets it keep its normal: a corner of POINTS (m, 3, 3; their place
    ids PLACES (m, 3)) within `keep_normals_seam_m` of a point of the grafted face (FACE_POINTS (k, 3), in the final
    mesh's frame): the face piece itself and the body's cut rim along its seam, a piece of its own a few millimetres
    off; then every place of a triangle that touches one, `keep_normals_rings` times, so the body's pieces the seam
    cut stay whole. The rest of the figure keeps none: the thinning spares the head as a whole, and its own normals
    kept on the Waechter's left ear shaded its underside lighter from below (round 34)."""
    s = s or FIXED
    ids = np.asarray(places, np.int64).reshape(-1, 3)
    out = np.zeros(int(count if count is not None else (ids.max() + 1 if ids.size else 0)), bool)
    near = nearest_within(points, face_points, s["keep_normals_seam_m"])
    out[ids.ravel()[near]] = True
    for _ in range(int(s["keep_normals_rings"])):
        out[ids[out[ids].any(axis=1)].ravel()] = True
    return out


def face_points(record, shape) -> np.ndarray:
    """`--keep-normals-face`: the grafted face's points (k, 3, the model's glTF frame) from a Hero head stage's
    face.json (RECORD): `hero_face` writes each model's face as its result's last part. The face of the model the game
    step takes its shape from (SHAPE: the source or --mesh-from) when the stage made it; else the rigged model's, the
    one the stage started from (a later stage such as the boots wrote the file the game step reads; the face stayed
    where it was)."""
    from image_to_3dlab.glb_turn import parse_glb
    from image_to_3dlab.hero_hands import primitive_part

    data = json.loads(Path(record).read_text(encoding="utf-8"))
    models = data["models"]
    want = str(Path(shape).resolve()).lower()
    chosen = next((m for m in models.values() if str(Path(m["result"]).resolve()).lower() == want),
                  models.get(Path(data["model"]).name) or next(iter(models.values())))
    doc, binary = parse_glb(Path(chosen["result"]).read_bytes())
    primitives = [p for mesh in doc.get("meshes", []) for p in mesh.get("primitives", [])]
    return primitive_part(doc, binary, primitives[-1])["positions"]


def face_in_frame(points, T) -> np.ndarray:
    """glTF points (y up, as `face_points` reads them) in the final mesh's frame: Blender's import turns them
    (x, y, z) -> (x, -z, y), then the rescale's 4x4 T scales and shifts them as it does the mesh."""
    p = np.asarray(points, float).reshape(-1, 3)
    p = np.column_stack([p[:, 0], -p[:, 2], p[:, 1]])
    T = np.asarray(T, float)
    return p @ T[:3, :3].T + T[:3, 3]


def raw_creases(points, normals, jump_deg: float, bend_deg: float, weld: float = 1e-5) -> np.ndarray:
    """The hard edges a model's own normals draw, as segments (k, 2, 3): edges shared by exactly two of its triangles
    (POINTS (m, 3, 3) their corners, NORMALS (m, 3, 3) the corners' normals as the file gave them; corners within WELD
    are one place) whose two sides' normals stand JUMP_DEG or more apart at both ends, where the faces bend BEND_DEG or
    more. A split whose sides agree, or where the surface hardly bends, is a UV seam's or a facet's: no crease. Hy3D
    splits nearly every vertex along its UV seams, and its armour plates, claws and knuckles are such creases: shaded
    round they read as extra fingertips (round 43)."""
    p = np.asarray(points, float).reshape(-1, 3, 3)
    n = np.asarray(normals, float).reshape(-1, 3, 3)
    if not len(p):
        return np.zeros((0, 2, 3))
    n = n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-30)
    _, place = np.unique(np.round(p.reshape(-1, 3) / weld).astype(np.int64), axis=0, return_inverse=True)
    place = place.reshape(-1, 3)
    face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    size = np.linalg.norm(face, axis=1)
    face = face / np.maximum(size, 1e-30)[:, None]
    ci, cj = np.tile([0, 1, 2], len(p)), np.tile([1, 2, 0], len(p))
    tri = np.repeat(np.arange(len(p)), 3)
    pi, pj = place[tri, ci], place[tri, cj]
    c_lo, c_hi = np.where(pi > pj, cj, ci), np.where(pi > pj, ci, cj)
    keep = (size[tri] > 1e-12) & (pi != pj)
    key = np.minimum(pi, pj) * (int(place.max()) + 1) + np.maximum(pi, pj)
    tri, c_lo, c_hi, key = tri[keep], c_lo[keep], c_hi[keep], key[keep]
    order = np.argsort(key, kind="stable")
    _, start, counts = np.unique(key[order], return_index=True, return_counts=True)
    a, b = order[start[counts == 2]], order[start[counts == 2] + 1]
    jump = math.cos(math.radians(jump_deg))
    split = ((np.einsum("ik,ik->i", n[tri[a], c_lo[a]], n[tri[b], c_lo[b]]) <= jump)
             & (np.einsum("ik,ik->i", n[tri[a], c_hi[a]], n[tri[b], c_hi[b]]) <= jump))
    bent = np.einsum("ik,ik->i", face[tri[a]], face[tri[b]]) <= math.cos(math.radians(bend_deg))
    hard = a[split & bent]
    return np.stack([p[tri[hard], c_lo[hard]], p[tri[hard], c_hi[hard]]], axis=1)


def _segment_keys(segments, weld: float) -> np.ndarray:
    q = np.round(np.asarray(segments, float).reshape(-1, 2, 3) / weld).astype(np.int64)
    a, b = q[:, 0], q[:, 1]
    first = np.argmax(a != b, axis=1)
    swap = a[np.arange(len(a)), first] > b[np.arange(len(b)), first]
    return np.concatenate([np.where(swap[:, None], b, a), np.where(swap[:, None], a, b)], axis=1)


def same_edges(creases, edges, weld: float = 1e-5) -> np.ndarray:
    """Per edge of EDGES (n, 2, 3), whether it is one of CREASES (k, 2, 3) (either way round, ends within WELD): the
    finer model's own edges after its split points are joined."""
    e, c = np.asarray(edges, float).reshape(-1, 2, 3), np.asarray(creases, float).reshape(-1, 2, 3)
    if not len(e) or not len(c):
        return np.zeros(len(e), bool)
    _, which = np.unique(np.concatenate([_segment_keys(c, weld), _segment_keys(e, weld)]), axis=0, return_inverse=True)
    which = which.ravel()
    return np.isin(which[len(c):], which[:len(c)])


def edges_on_creases(creases, edges, reach: float, parallel_deg: float = 30.0) -> np.ndarray:
    """Per edge of EDGES (n, 2, 3), whether it runs along one of CREASES (k, 2, 3) (`raw_creases`, a finer model's hard
    edges in the same place): its points at a quarter, half and three quarters of its length each lie within REACH of
    a crease running within PARALLEL_DEG of it. A thinned mesh's edges are not the finer model's, so a crease reaches
    it by place. Plain numpy (it runs inside Blender too)."""
    e, c = np.asarray(edges, float).reshape(-1, 2, 3), np.asarray(creases, float).reshape(-1, 2, 3)
    out = np.zeros(len(e), bool)
    if not len(e) or not len(c) or reach <= 0:
        return out
    cd = c[:, 1] - c[:, 0]
    cl = np.linalg.norm(cd, axis=1)
    c, cd, cl = c[cl > 1e-12], cd[cl > 1e-12], cl[cl > 1e-12]
    if not len(c):
        return out
    steps = np.maximum(1, np.ceil(cl / (reach / 2))).astype(np.int64)    # the creases as points REACH / 2 apart
    which = np.repeat(np.arange(len(c)), steps + 1)
    first = np.concatenate([[0], np.cumsum(steps + 1)[:-1]])
    t = (np.arange(len(which)) - first[which]) / steps[which]
    pts = c[which, 0] + t[:, None] * cd[which]
    dirs = cd[which] / cl[which, None]
    cell = np.floor(pts / reach).astype(np.int64)
    low = cell.min(axis=0) - 1
    span = cell.max(axis=0) - low + 2

    def key(q):
        q = q - low
        inside = np.all((q >= 0) & (q < span), axis=1)
        return (q[:, 0] * span[1] + q[:, 1]) * span[2] + q[:, 2], inside
    keys, _ = key(cell)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    ed = e[:, 1] - e[:, 0]
    el = np.linalg.norm(ed, axis=1)
    ed = ed / np.maximum(el, 1e-30)[:, None]
    near, parallel = reach * reach, math.cos(math.radians(parallel_deg))
    out[:] = el > 1e-12
    for share in (0.25, 0.5, 0.75):
        q = e[:, 0] + share * (e[:, 1] - e[:, 0])
        qc = np.floor(q / reach).astype(np.int64)
        hit = np.zeros(len(e), bool)
        for off in itertools.product((-1, 0, 1), repeat=3):
            k, inside = key(qc + np.array(off))
            lo = np.searchsorted(sorted_keys, k, "left")
            hi = np.searchsorted(sorted_keys, k, "right")
            for i in range(int(((hi - lo) * inside).max(initial=0))):
                has = inside & (lo + i < hi) & ~hit
                idx = np.nonzero(has)[0]
                j = order[lo[idx] + i]
                ok = ((((pts[j] - q[idx]) ** 2).sum(axis=1) <= near)
                      & (np.abs(np.einsum("ik,ik->i", dirs[j], ed[idx])) >= parallel))
                hit[idx[ok]] = True
        out &= hit
    return out


def crease_places(points, places, sharp_deg: float, count: int | None = None) -> np.ndarray:
    """Per place id, whether it lies on a crease: an edge shared by exactly two of the triangles (POINTS (m, 3, 3),
    PLACES (m, 3) their corners' place ids, welded as `kept_normals` welds them) whose faces stand more than SHARP_DEG
    apart, the edges the game step makes hard. An open edge (one triangle, such as the body's cut rim along a grafted
    face's seam) is no crease, nor is an edge of a triangle without area."""
    p, ids = np.asarray(points, float).reshape(-1, 3, 3), np.asarray(places, np.int64).reshape(-1, 3)
    out = np.zeros(int(count if count is not None else (ids.max() + 1 if ids.size else 0)), bool)
    if not len(ids):
        return out
    face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    size = np.linalg.norm(face, axis=1)
    face = face / np.maximum(size, 1e-30)[:, None]
    edges = np.sort(np.stack([ids[:, [0, 1]], ids[:, [1, 2]], ids[:, [2, 0]]], axis=1).reshape(-1, 2), axis=1)
    tri = np.repeat(np.arange(len(ids)), 3)
    keep = (size[tri] > 1e-12) & (edges[:, 0] != edges[:, 1])
    edges, tri = edges[keep], tri[keep]
    if not len(edges):
        return out
    _, which, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    which = which.ravel()
    order = np.argsort(which, kind="stable")
    start = np.concatenate([[0], np.cumsum(counts)[:-1]])
    two = np.nonzero(counts == 2)[0]
    a, b = tri[order[start[two]]], tri[order[start[two] + 1]]
    steep = np.einsum("ik,ik->i", face[a], face[b]) < math.cos(math.radians(sharp_deg))
    out[edges[order[start[two[steep]]]].ravel()] = True
    return out


def kept_normals_stats(normals, final_vertices) -> dict:
    """The report's line for `kept_normals`: the share of corners that kept the source's normal and the vertices."""
    kept = np.abs(np.asarray(normals, float)).sum(axis=-1) > 0
    fv = np.asarray(final_vertices).reshape(kept.shape)
    return {"corners_kept": round(float(kept.mean()), 4) if kept.size else 0.0,
            "vertices_kept": int(len(np.unique(fv[kept]))), "vertices": int(len(np.unique(fv)))}


def feet_moved_source(points, plan: dict, height: float, T):
    """The recorded source triangles (POINTS, (n, 3, 3)) moved as `--feet-from` moves the figure (`feet_heights` at
    HEIGHT, then the second rescale's 4x4 T, a scale and a shift: normals stay as they are), and per triangle whether it
    lies wholly above the cut or the pressed sole, the only ones the move keeps in shape."""
    p = np.array(points, float).reshape(-1, 3)
    z = p[:, 2] / height
    ok = (z > plan["at"]).reshape(-1, 3).all(axis=1)
    p[:, 2] = feet_heights(z, plan) * height
    T = np.asarray(T, float)
    return (p @ T[:3, :3].T + T[:3, 3]).reshape(-1, 3, 3), ok


def finish_run_from_provenance(model: Path) -> Path | None:
    """The Finish run a rigged model was made from, read from its provenance sidecar (`<model>.provenance.json`,
    written by AssetFurnace beside every result): the first record in its chain of source records whose operation
    is "finish", the folder its output lies in. None without a sidecar, without a Finish in the chain, or when that
    folder is no longer there, so `--feet-from` need not be named for a figure rigged in the studio."""
    sidecar = Path(model).with_name(Path(model).stem + ".provenance.json")
    try:
        record = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for _ in range(32):
        if not isinstance(record, dict):
            return None
        if record.get("operation") == "finish":
            out = (record.get("output") or {}).get("path")
            run = Path(out).parent if out else None
            return run if run is not None and run.is_dir() else None
        record = record.get("source_record")
    return None


def outline_parts(path: Path) -> dict:
    """The outline check's result for `--feet-from`: its JSON as written by `scripts/outline_check.py --json`, or
    the check run on a Finish run folder or a model with its pictures."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    sys.path.insert(0, str(SCRIPTS.parent))
    from image_to_3dlab import outline_check as oc

    model, views = oc.find_inputs(path)
    return oc.check(model, views, frame=oc.PIXAL3D_FRAME)


def bone_plan(parents: dict[str, str | None], unity_names: dict[str, str], fingers: str) -> dict[str, str]:
    """{bone: bone it merges into}. With fingers merged, everything below each hand joins the hand."""
    if fingers == "keep":
        return {}
    children: dict[str, list[str]] = defaultdict(list)
    for bone, parent in parents.items():
        if parent is not None:
            children[parent].append(bone)
    plan = {}
    for hand in (b for b, n in unity_names.items() if n in ("LeftHand", "RightHand")):
        stack = list(children[hand])
        while stack:
            bone = stack.pop()
            plan[bone] = hand
            stack.extend(children[bone])
    return plan


def missing_core_bones(unity_names: dict[str, str]) -> list[str]:
    """Unity Humanoid core slots no bone was found for, in skeleton order."""
    found = set(unity_names.values())
    return [b for b in CORE_BONES if b not in found]


def rig_refusal(missing: list[str]) -> str | None:
    """Why this rig is not baked, or None. Only a missing required bone stops it; optional ones are a note."""
    required = [b for b in missing if b in REQUIRED_BONES]
    if not required:
        return None
    return (f"the rig has no {', '.join(required)} bone: Unity's Humanoid cannot map it and the figure bends "
            "wrongly in every move. Rig it again (another try usually finds them), or pass --allow-missing-bones "
            "to bake it anyway")


def head_bones(parents: dict[str, str | None], unity_names: dict[str, str]) -> list[str]:
    """The head bone and every bone below it (a hood, a helmet lamp, hair)."""
    head = next((b for b, n in unity_names.items() if n == "Head"), None)
    if head is None:
        return []
    out, stack = [], [head]
    while stack:
        bone = stack.pop()
        out.append(bone)
        stack.extend(b for b, p in parents.items() if p == bone)
    return out


def hand_bones(parents: dict[str, str | None], unity_names: dict[str, str]) -> list[str]:
    """Both hand bones and every bone below them (the fingers, a held piece)."""
    out, stack = [], [b for b, n in unity_names.items() if n in ("LeftHand", "RightHand")]
    while stack:
        bone = stack.pop()
        out.append(bone)
        stack.extend(b for b, p in parents.items() if p == bone)
    return out


def glow_off_bones(parents: dict[str, str | None], unity_names: dict[str, str], s: dict) -> list[str]:
    """The bones whose skin keeps no glow: the head's with `--glow-not-on-head`, the hands' with
    `--glow-not-on-hands` (a figure whose glowing hands read as too big and odd, D980 of ArcherSoul's notes)."""
    out = head_bones(parents, unity_names) if s.get("glow_not_on_head") else []
    if s.get("glow_not_on_hands"):
        out += [b for b in hand_bones(parents, unity_names) if b not in out]
    return out


def glow_head_bones(parents: dict[str, str | None], unity_names: dict[str, str], s: dict) -> list[str]:
    """The head's bones, whose skin the bake marks, when the glow may stay there: always with --glow-where head, with
    auto only when a cap is set (the head is where the glow goes when the cap fires); none when nothing glows."""
    where = s.get("glow_where") or ("head" if s.get("glow_only_on_head") else "body")
    if not s.get("glow") or where == "body" or (where == "auto" and s.get("glow_max_area", 1.0) >= 1.0):
        return []
    return head_bones(parents, unity_names)


# --- the face ---------------------------------------------------------------------------------
# A whole figure thinned to 8k triangles gives each part a share by its size, and a face is small:
# its nose, chin and eye sockets melt into one rounded shape (Finish's 8k is where faces go flat).
# Rigging a finer Finish and thinning it here, with the head's vertices protected, keeps the face.

def decimate_ratio(before: int, target: int) -> float:
    """The collapse ratio that thins `before` triangles to `target`; never above 1 (nothing is added)."""
    if target <= 0 or before <= target:
        return 1.0
    return target / before


def drop_hidden_refusal(s: dict) -> str | None:
    """Why --drop-hidden cannot run with these settings, or None."""
    if s.get("drop_hidden") and not s.get("decimate_to"):
        return "--drop-hidden needs --decimate-to: it aims the thinning so the figure lands on that budget"
    return None


def normal_smooth_refusal(s: dict) -> str | None:
    """Why --normal-smooth cannot run with these settings, or None."""
    if s.get("normal_smooth") and not s.get("normal_from"):
        return "--normal-smooth needs --normal-from: it shades the model the normal map is baked from"
    return None


def first_target(target: int) -> int:
    """What --drop-hidden thins to before its first drop: above the budget, by what a figure's drop usually takes."""
    return round(target * FIRST_GROWTH)


def next_first_target(first: int, left: int, target: int) -> int:
    """The next try's thinning, aimed by what the last drop left: scaled so the drop lands on `target`, never
    below the budget itself (a figure with no inner wall) and at most four times it."""
    if left <= 0:
        return 4 * target
    return int(min(max(round(first * target / left), target), 4 * target))


def drop_settled(left: int, target: int, slack: float = FIXED["drop_slack"]) -> bool:
    """Whether a drop left the figure close enough to its budget."""
    return abs(left - target) <= slack * target


def veto_poses(unity_names: dict[str, str]) -> list[tuple[str, list[tuple[str, tuple[float, float, float], float]]]]:
    """VETO_POSES with the rig's own bone names (`unity_names`: rig bone -> Unity name); bones it lacks are left out."""
    bone_of = {unity: bone for bone, unity in unity_names.items()}
    return [(name, [(bone_of[unity], AXES[axis], float(degrees)) for unity, axis, degrees in moves if unity in bone_of])
            for name, moves in VETO_POSES.items()]


def check_poses(unity_names: dict[str, str]) -> list[tuple[str, list[tuple[str, tuple[float, float, float], float]]]]:
    """CHECK_POSES with the rig's own bone names, like `veto_poses`."""
    bone_of = {unity: bone for bone, unity in unity_names.items()}
    return [(name, [(bone_of[unity], AXES[axis], float(degrees)) for unity, axis, degrees in moves if unity in bone_of])
            for name, moves in CHECK_POSES.items()]


def view_rays(center, radius: float, azimuth: float, elevation: float, res: int):
    """An orthographic view of a sphere (`center`, `radius`) from `azimuth` (0: in front, at -Y; 90: at +X) and
    `elevation` degrees: (`res` x `res` ray origins outside the sphere, row by row from the top, and their direction)."""
    az, el = math.radians(azimuth), math.radians(elevation)
    eye = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
    direction = -eye
    right = np.cross(direction, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right)
    up = np.cross(right, direction)
    steps = (np.arange(res) - (res - 1) / 2) / (res / 2) * radius
    across, down = np.meshgrid(steps, steps[::-1])
    origins = (np.asarray(center, dtype=float) + eye * 2 * radius + across.reshape(-1, 1) * right
               + down.reshape(-1, 1) * up)
    return origins, direction


def pose_holes(before_face, before_depth, after_depth, doomed, gap: float):
    """Per ray: whether it shows a hole, i.e. it first meets a dropped face (`before_face`, -1 for none) and, with the
    dropped faces gone, nothing within `gap` behind it (`after_depth`, inf for nothing)."""
    before_face = np.asarray(before_face)
    seen = before_face >= 0
    dropped = np.zeros(len(before_face), dtype=bool)
    dropped[seen] = np.asarray(doomed)[before_face[seen]]
    return dropped & (np.asarray(after_depth) > np.asarray(before_depth) + gap)


def faces_seen_in(before_face, hole):
    """The dropped faces seen through the holes: those the repair puts back."""
    return np.unique(np.asarray(before_face)[np.asarray(hole)])


def head_share(W, columns: list[str], head: list[str]):
    """Per vertex, how much of it moves with the head (its weights on the head bones, at most 1)."""
    pick = [j for j, c in enumerate(columns) if c in set(head)]
    if not pick:
        return np.zeros(len(W))
    return np.minimum(np.asarray(W, float)[:, pick].sum(1), 1.0)


def protect_weights(head, hands, head_protect: float, hand_protect: float, built=None):
    """(the weights of the group that resists the thinning, its strength): the head's share at `head_protect`, as before,
    or with `hand_protect` the head's and the hands' shares each at its own strength (and the group at full strength).
    BUILT (per vertex, 0 or 1: `built_hand_mask`) keeps the hands' share to the built hands, off the cuff and wrist."""
    head = np.asarray(head, float)
    if hand_protect <= 0 or hands is None or not np.asarray(hands).any():
        return head, head_protect
    hands = np.asarray(hands, float) * (1.0 if built is None else np.asarray(built, float))
    return np.maximum(head * head_protect, hands * hand_protect), 1.0


HAND_REACH = 2.0    # how far past its wrist cut a built hand reaches, in old hand lengths (`hand_mask_planes`)


def hand_mask_planes(record: dict) -> list[dict]:
    """The built hands' wrist cuts from a Hero hands record (its hands.json), in Blender's frame (Z up): per side the
    cut's point, the direction toward the fingers and how far the hand reaches past the cut (`built_hand_mask`). A side
    recorded without its direction (a record from before #313) gives none."""
    planes = []
    for side, entry in (record.get("sides") or {}).items():
        if "wrist" not in entry or "axis" not in entry:
            continue
        (x, y, z), (ax, ay, az) = entry["wrist"], entry["axis"]
        planes.append({"side": side, "cut": [x, -z, y], "axis": [ax, -az, ay],
                       "reach": HAND_REACH * float(entry.get("hand_length") or 0.0)})
    return planes


def built_hand_mask(points, planes: list[dict]) -> np.ndarray:
    """Per point, 1 where it lies past a built hand's wrist cut and within its reach (`hand_mask_planes`), else 0:
    the vertices `--hand-mask` lets resist the thinning."""
    p = np.asarray(points, float).reshape(-1, 3)
    mask = np.zeros(len(p))
    for plane in planes:
        d = p - np.asarray(plane["cut"], float)
        axis = np.asarray(plane["axis"], float)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        mask[(d @ axis > 0) & (np.linalg.norm(d, axis=1) <= plane["reach"])] = 1.0
    return mask


def mask_planes(s: dict) -> list[dict]:
    """`--hand-mask`'s wrist cuts (`hand_mask_planes`), none without it; a record that names none is said."""
    if not s.get("hand_mask"):
        return []
    planes = hand_mask_planes(json.loads(Path(s["hand_mask"]).read_text(encoding="utf-8")))
    print(f"hand mask: {len(planes)} built hand(s) from {s['hand_mask']}" if planes else
          f"note: --hand-mask {s['hand_mask']} names no wrist cut, so every vertex on the hand bones resists")
    return planes


def protect_hand_bones(parents: dict[str, str | None], unity_names: dict[str, str], s: dict) -> list[str]:
    """The hand bones whose skin resists the thinning (`--hand-protect`), none when nothing is thinned or asked."""
    if not s.get("decimate_to") or s.get("hand_protect", 0.0) <= 0:
        return []
    return hand_bones(parents, unity_names)


def head_islands(island, share, at_least: float = 0.5) -> set[int]:
    """The UV islands whose loops lie mostly on the head (mean head share at or above `at_least`)."""
    island = np.asarray(island)
    share = np.asarray(share, float)
    total = np.bincount(island, weights=share)
    count = np.bincount(island)
    return {int(i) for i in np.nonzero(count)[0] if total[i] / count[i] >= at_least}


def face_zone(centres, normals, share, head_joint, height: float, s: dict | None = None):
    """Per face: whether it is the figure's face, the part --head-texel grows with --head-zone face. `centres` and
    `normals` per face in metres (the figure faces -Y), `share` its mean weight on the head bones, `head_joint` where
    the head bone starts, `height` the figure's height. A head that reaches the waist (a ponytail) or carries a tall
    hat then costs the body nothing: only the eyes, nose and mouth need the picture's sharpness."""
    s = s or FIXED
    c = np.asarray(centres, float).reshape(-1, 3)
    n = np.asarray(normals, float).reshape(-1, 3)
    x, _, z = (float(v) for v in head_joint)
    return ((np.asarray(share, float) >= 0.5) & (-n[:, 1] >= s["face_facing"])
            & (np.abs(c[:, 0] - x) <= s["face_half_width"] * height)
            & (c[:, 2] >= z - s["face_below"] * height) & (c[:, 2] <= z + s["face_above"] * height))


def zone_islands(island, in_zone):
    """Islands for growing only a zone: a loop in the zone keeps its island's number, a loop outside gets a number
    of its own island's that no chosen island uses. Returns (the numbers, the chosen islands); `scale_islands` then
    grows each island's zone part about its own centre, which cuts it off the rest of its island."""
    island = np.asarray(island, int)
    in_zone = np.asarray(in_zone, bool)
    chosen = {int(i) for i in np.unique(island[in_zone])}
    out = np.where(in_zone, island, -1 - island)
    return out, chosen


def head_texel_on(s: dict) -> bool:
    """Whether the head gets more atlas than the body: a factor above 1, or auto."""
    return s.get("head_texel") == "auto" or float(s.get("head_texel") or 1.0) > 1.0


def texel_density(co, vert_tris, uv, uv_tris, width: int, height: int, pick=None) -> float:
    """Texels per centimetre of surface a texture of `width` x `height` gives the triangles `pick` (all when None):
    their texels over their area (positions `co` in metres), then the square root. 0 when nothing is picked."""
    co, uv = np.asarray(co, float), np.asarray(uv, float)
    vert_tris, uv_tris = np.asarray(vert_tris, int).reshape(-1, 3), np.asarray(uv_tris, int).reshape(-1, 3)
    if pick is not None:
        pick = np.asarray(pick, int)
        vert_tris, uv_tris = vert_tris[pick], uv_tris[pick]
    if not len(vert_tris):
        return 0.0
    p = co[vert_tris]
    cm2 = float(np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum() / 2) * 1e4
    t = uv[uv_tris]
    cross = (t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0])
    texels = float(np.abs(cross).sum() / 2) * width * height
    return float(np.sqrt(texels / cm2)) if cm2 > 0 else 0.0


def auto_head_factor(source: float, head_at_one: float, head_uv: float, body_uv: float,
                     low: float = 1.0, high: float = 4.0) -> float:
    """--head-texel auto: the factor that gives the head `source` texels per cm, when a pack with the head at factor
    1 gave it `head_at_one` and the islands took `head_uv` (head) and `body_uv` (the rest) of the map.

    Growing the head's islands by f and packing again scales everything by sqrt((h + b) / (f^2 h + b)), so the head
    ends at head_at_one * f * that; solved for f, kept within `low`..`high` (out of reach: `high`). Never more than the
    source holds: a face sharper than its picture only costs the body texels."""
    if source <= 0 or head_at_one <= 0 or head_uv <= 0:
        return low
    r2 = (source / head_at_one) ** 2
    if r2 <= 1.0:
        return low
    rest = head_uv * (1.0 - r2) + body_uv
    if rest <= 0:
        return high
    return float(min(high, max(low, np.sqrt(r2 * body_uv / rest))))


def scale_islands(uv, island, chosen: set[int], factor: float):
    """Loop UVs with the `chosen` islands grown by `factor` around their own centres, before packing:
    the packer then gives them `factor` times the texels per metre of the rest."""
    out = np.array(uv, float)
    if factor == 1.0 or not chosen:
        return out
    island = np.asarray(island)
    for i in chosen:
        sel = island == i
        centre = out[sel].mean(0)
        out[sel] = centre + (out[sel] - centre) * factor
    return out


def blend_transfer(own, transfer, hit):
    """The colour from a finer model where its rays hit (`hit` 0..1 per texel), the model's own elsewhere."""
    if transfer is None or hit is None:
        return np.asarray(own, float)
    h = np.clip(np.asarray(hit, float), 0.0, 1.0)[..., None]
    return np.asarray(own, float) * (1.0 - h) + np.asarray(transfer, float) * h


def met_facing(met_normals, own_normals):
    """How the surface each texel's transfer ray met faces the texel's own surface: the cosine between the two
    normals, both baked in object space as 0..1 colours (the met one through the finer model's rays, the own one
    from the surface itself). Below 0 the ray met the back of a surface facing the other way: a high collar's inside
    seen from the neck it stands round, the top of a brim seen from the hair under it."""
    met = np.asarray(met_normals, float)[..., :3] * 2.0 - 1.0
    own = np.asarray(own_normals, float)[..., :3] * 2.0 - 1.0
    norms = np.linalg.norm(met, axis=-1) * np.linalg.norm(own, axis=-1)
    return (met * own).sum(-1) / np.maximum(norms, 1e-8)


def linear_lab(rgb):
    """Linear RGB 0..1 (a bake) to CIE L*a*b* (D65), through sRGB."""
    lin = np.clip(np.asarray(rgb, float)[..., :3], 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    lin2 = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    xyz = lin2 @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T
    xyz /= np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def pick_transfer(tries, least: float = FIXED["transfer_facing"], own=None, gap: float = FIXED["transfer_layer_gap_m"]):
    """(colour, hit, step) per texel from colour transfers baked with ever shorter cages (TRIES: (colour, hit 0..1,
    `met_facing`, met) per cage, the longest first, MET where its ray met the finer model, in one space for all the
    cages): each texel takes the first cage whose ray met the finer model on a surface facing it at least LEAST, and
    says which (`step`, -1 for none). A texel no cage reaches that way gets hit 0, so `blend_transfer` keeps the
    model's own paint there. A cage long enough for a part the thinning sank (spiky hair) starts the rays of a neck
    outside the collar round it, and the first surface they met was the collar's inside: a wizard's game figure wore
    its dark as tufts and a zigzag at the jaw (AssetFurnace Support D261).

    With OWN (the model's own paint per texel, linear RGB like the bakes) and every cage's MET, a texel whose full-cage
    ray met a surface more than GAP farther out than the shortest cage whose ray met one facing it (the texel's
    surface, D302) met another layer first, standing off the surface with air between and facing the same way. All
    the cages' rays of a texel run down one line, so the two hits lie that far apart whatever their paint: a collar
    flap 8 mm off a wizard's jaw drew dark strokes along it (D266), and one 2.5-2.9 cm off left a dark notch on his
    neck, where the colour model's own neck paint is dark too and a guard that compared paint let it through (D305).
    Of the two layers the texel takes the one whose paint lies nearer OWN: the longest shorter cage that met the
    texel's surface (within GAP of it) on a jaw under a flap, the long ray's on a hair tuft the thinning sank into a
    head, whose shorter cages meet the scalp under it. A part sunk over nothing facing the texel keeps the long ray's
    paint: the shorter cages start inside it and meet no surface facing them. Without OWN or a cage's MET the long
    ray's paint stays."""
    first = tries[0]
    shape = np.asarray(first[1], float).shape
    colour = np.zeros(shape + (np.asarray(first[0]).shape[-1],))
    hit = np.zeros(shape)
    step = np.full(shape, -1, dtype=np.int64)
    met = []
    for k, (c, h, facing, *_) in enumerate(tries):
        h = np.clip(np.asarray(h, float), 0.0, 1.0)
        met.append((h > 0.0) & (np.asarray(facing, float) >= least))
        take = (step < 0) & met[k]
        colour[take] = np.asarray(c, float)[take]
        hit[take] = h[take]
        step[take] = k
    if own is None or len(tries) < 2 or any(len(t) < 4 for t in tries):
        return colour, hit, step
    surface = np.full(shape, -1, dtype=np.int64)
    for k in range(1, len(tries)):   # the shortest cage that met a facing surface wins, so later ones overwrite
        surface[met[k]] = k
    cand = np.nonzero((step == 0) & (surface > 0))
    if not cand[0].size:
        return colour, hit, step
    where = np.stack([np.asarray(t[3], float)[cand][..., :3] for t in tries])
    at = where[surface[cand], np.arange(cand[0].size)]
    layer = np.linalg.norm(where[0] - at, axis=-1) > gap
    pick = np.full(cand[0].size, -1, dtype=np.int64)
    for k in range(len(tries) - 1, 0, -1):   # the longest that met the texel's surface wins, so it comes last
        pick[layer & met[k][cand] & (np.linalg.norm(where[k] - at, axis=-1) <= gap)] = k
    cand, pick = tuple(ix[pick > 0] for ix in cand), pick[pick > 0]
    own_lab = linear_lab(np.asarray(own, float)[cand])
    long_off = np.linalg.norm(linear_lab(colour[cand]) - own_lab, axis=-1)
    for k in range(1, len(tries)):
        c = np.asarray(tries[k][0], float)[cand]
        take = (pick == k) & (np.linalg.norm(linear_lab(c) - own_lab, axis=-1) < long_off)
        at_k = tuple(ix[take] for ix in cand)
        colour[at_k] = c[take]
        hit[at_k] = np.clip(np.asarray(tries[k][1], float)[at_k], 0.0, 1.0)
        step[at_k] = k
    return colour, hit, step


def normal_texels(baked, hit):
    """Tangent-space normal texels (0..1, blue up) from a box-filtered bake: the finer model's normal where
    its rays hit (`hit` 0..1 per texel), the coarse surface as it is (straight up) where they missed, blended
    in between, and of unit length again after the filtering."""
    b = np.asarray(baked, float)[..., :3] * 2.0 - 1.0
    h = np.clip(np.asarray(hit, float), 0.0, 1.0)[..., None]
    n = b * h + np.array([0.0, 0.0, 1.0]) * (1.0 - h)
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
    return n * 0.5 + 0.5


def merge_columns(W, columns: list[str], plan: dict[str, str]):
    """Weights of merged bones added into the bone they merge into; (weights, column names)."""
    keep = [c for c in columns if c not in plan]
    for target in dict.fromkeys(plan.values()):
        if target not in keep:
            keep.append(target)
    index = {c: i for i, c in enumerate(keep)}
    out = np.zeros((W.shape[0], len(keep)))
    for j, c in enumerate(columns):
        out[:, index[plan.get(c, c)]] += W[:, j]
    return out, keep


def limit_influences(W, k: int, floor: float = 0.01):
    """At most `k` bones per vertex, none below `floor`, renormalised; an unweighted vertex stays so."""
    W = np.array(W, float)
    if W.shape[1] > k:
        drop = np.argsort(W, axis=1)[:, :-k]
        np.put_along_axis(W, drop, 0.0, axis=1)
    W[W < floor] = 0.0
    total = W.sum(1, keepdims=True)
    return np.where(total > 0, W / np.maximum(total, 1e-12), 0.0)


def smooth_weights(W, edges, iters: int, lam: float):
    """Each pass moves every vertex's weights `lam` of the way to its neighbours' mean."""
    W = np.array(W, float)
    if iters <= 0 or len(edges) == 0:
        return W
    edges = np.asarray(edges)
    deg = np.bincount(edges.ravel(), minlength=len(W)).astype(float)
    for _ in range(iters):
        acc = np.zeros_like(W)
        np.add.at(acc, edges[:, 0], W[edges[:, 1]])
        np.add.at(acc, edges[:, 1], W[edges[:, 0]])
        avg = np.where(deg[:, None] > 0, acc / np.maximum(deg, 1)[:, None], W)
        W = (1 - lam) * W + lam * avg
    return W


def shells_from_edges(n: int, edges) -> list[np.ndarray]:
    """The connected vertex sets of a mesh with `n` vertices."""
    root = np.arange(n)

    def find(i: int) -> int:
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    for a, b in np.asarray(edges).reshape(-1, 2):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            root[ra] = rb
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return [np.array(g) for g in groups.values()]


def rigid_shells(W, shells, co, max_diag: float, max_share: float = 0.5):
    """Separate pieces smaller than `max_diag` (and under half the mesh) take one weight row."""
    out = np.array(W, float)
    count = 0
    for s in shells:
        if len(s) >= max_share * len(W):
            continue
        if float(np.linalg.norm(co[s].max(0) - co[s].min(0))) < max_diag:
            out[s] = out[s].mean(0)
            count += 1
    return out, count


# --- measuring ------------------------------------------------------------------------------

def atlas_density(co, uv, vert_tris, uv_tris, atlas: int, grid_max: int = 2048) -> dict:
    """How well the atlas is spent, measured honestly.

    `texels_per_cm`: the atlas's texels per centimetre of surface, over the whole figure (positions `co` in metres,
    triangles `vert_tris`; UVs `uv` per corner, triangles `uv_tris`). `body_texels_per_cm`: the density of the bulk of
    the surface (the area-weighted median over the triangles), which a grown face does not move. `atlas_covered`: the share of the atlas's
    texels some triangle paints, and `texels_twice`: the share of those that two or more triangles paint, both on a
    grid of the atlas's size (at most `grid_max`). A summed UV area would count a folded island twice: the Wachter's
    atlas looked 55 % and then 68 % used while 1.2 % of its texels were painted twice (#146).
    """
    co, uv = np.asarray(co, float), np.asarray(uv, float)
    vert_tris, uv_tris = np.asarray(vert_tris, int).reshape(-1, 3), np.asarray(uv_tris, int).reshape(-1, 3)
    if not len(vert_tris):
        return {"texels_per_cm": 0.0, "body_texels_per_cm": 0.0, "atlas_covered": 0.0, "texels_twice": 0.0}
    p = co[vert_tris]
    tri_cm2 = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2 * 1e4
    surface_cm2 = float(tri_cm2.sum())
    t = uv[uv_tris]
    cross = (t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0])
    tri_texels = np.abs(cross) / 2 * atlas * atlas
    uv_texels = float(tri_texels.sum())
    body = 0.0
    real = tri_cm2 > 1e-9
    if real.any():
        dens = np.sqrt(tri_texels[real] / tri_cm2[real])
        order = np.argsort(dens)
        weight = np.cumsum(tri_cm2[real][order])
        body = float(dens[order][np.searchsorted(weight, weight[-1] / 2)])
    n = min(int(atlas), grid_max)
    count = np.zeros(n * n, np.int32)
    px = t * n
    for (ax, ay), (bx, by), (cx, cy) in px:
        area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(area) < 1e-12:
            continue
        x0, x1 = max(0, int(np.floor(min(ax, bx, cx)))), min(n, int(np.ceil(max(ax, bx, cx))))
        y0, y1 = max(0, int(np.floor(min(ay, by, cy)))), min(n, int(np.ceil(max(ay, by, cy))))
        if x0 >= x1 or y0 >= y1:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        w0 = ((bx - gx) * (cy - gy) - (cx - gx) * (by - gy)) / area
        w1 = ((cx - gx) * (ay - gy) - (ax - gx) * (cy - gy)) / area
        inside = (w0 >= 0) & (w1 >= 0) & (1 - w0 - w1 >= 0)
        count[(gy[inside].astype(int) * n + gx[inside].astype(int))] += 1
    covered = count > 0
    return {"texels_per_cm": round((uv_texels / surface_cm2) ** 0.5, 3) if surface_cm2 > 0 else 0.0,
            "body_texels_per_cm": round(body, 3),
            "atlas_covered": round(float(covered.mean()), 4),
            "texels_twice": round(float((count[covered] > 1).mean()), 4) if covered.any() else 0.0}


def engine_vertices(vertex, normal, uv) -> int:
    """Vertices a game engine uploads: one per distinct position, normal and UV."""
    keys = np.column_stack([np.asarray(vertex, float), np.round(normal, 3), np.round(uv, 5)])
    return len(np.unique(keys, axis=0))


def _share(x: float) -> str:
    """A share as a percentage, two places under 1 % (an eye slit's 0.04 % read as 0.0 %, as if nothing glowed)."""
    return f"{x:.1%}" if x >= 0.01 else f"{x:.2%}"


def glow_note(colour: dict) -> str | None:
    """One line on what glows, in plain words, when the glow cap moved it onto the head or narrowed it (None
    otherwise)."""
    auto = colour.get("glow_auto")
    if auto:
        return (f"glow: it lit {auto['before']:.1%} of the figure, past the {auto['cap']:.0%} cap (an accent's colour "
                f"found on large parts too), and the colour lies on the head (eyes, a visor), so it glows on the head "
                f"only: {_share(auto['head'])} glows now; --glow-where body keeps it on the body narrowed "
                f"({_share(auto['body'])}), --glow-max-area 1 keeps it all")
    cap = colour.get("glow_cap")
    if not cap:
        return None
    what = ", ".join(f"{c}: {step}" for c, step in cap["steps"].items())
    return (f"glow: it lit {cap['before']:.1%} of the figure, past the {cap['cap']:.0%} cap (an accent's colour found "
            f"on large parts too), so it was narrowed ({what}): {_share(cap['after'])} glows now; --glow-max-area 1 "
            "keeps it as asked, --glow-where head keeps glowing eyes alone")


def problems(report: dict, max_influences: int, height: float) -> list[str]:
    """What a game engine would still trip over, in plain words; empty when there is nothing."""
    out = []
    if report["materials"] != 1:
        out.append(f"{report['materials']} materials: an engine draws each one separately")
    if report["max_influences"] > max_influences:
        out.append(f"up to {report['max_influences']} bone influences per vertex (limit {max_influences})")
    if report["unweighted"]:
        out.append(f"{report['unweighted']} unweighted vertices stay behind when the figure moves")
    if abs(report["height"] - height) > 0.01:
        out.append(f"height {report['height']:.3f} m, asked for {height:.3f} m")
    if abs(report["min_z"]) > 0.005:
        out.append(f"lowest point {report['min_z']:.3f} m from the floor")
    for bone in report.get("missing_core_bones", []):
        if bone in REQUIRED_BONES:
            out.append(f"no {bone} bone: Unity's Humanoid needs one, so the avatar will not map")
        else:
            out.append(f"no {bone} bone: Unity's Humanoid can do without one, but some importers expect it")
    error = report.get("animation_error_m")
    if error is not None and error > 0.002:
        out.append(f"moves changed by up to {error:.4f} m in the rescale")
    pose = report.get("pose_check") or {}
    if pose.get("hole_px_left"):
        out.append(f"{pose['hole_px_left']} px of holes in motion left after putting {pose.get('restored', 0)} faces "
                   f"back (worst: {pose.get('worst')}); marked in {pose.get('picture')}")
    check = report.get("colour_check") or {}
    if check.get("patches"):
        n = len(check["patches"])
        out.append(f"{n} patch{'es' if n != 1 else ''} differ in colour from {check['against']} "
                   f"(first: {check['patches'][0]}); marked in {check['picture']}")
    return out


def colour_check(source: Path, output: Path, picture: Path, curve: tuple | None = None,
                 feet: dict | None = None) -> dict:
    """The finished figure against the model its colour came from, drawn from eight sides in their base colour
    (`image_to_3dlab.colour_compare`), leaving out where the figure glows on purpose (its accents). A bake fault
    shows here and nowhere else: a fold in the atlas once put a dark, faceted patch on a cape's back that the
    numbers and a check for holes in motion both missed. `curve` (strength, pivot) puts the readability curve the
    figure got onto the source first, so a figure lightened on purpose is no fault (without it, 5 of 21 figures
    were flagged for exactly that). `feet` (the plan of `--feet-from`) gives the source the same feet first, so it
    stands like the figure. The marked picture is written only when a patch differs.
    """
    from image_to_3dlab import colour_compare as cc

    old, new = cc.read_model(source), cc.read_model(output)
    if curve and curve[0] and curve[1] is not None:
        old = cc.Model(old.positions, old.uvs, old.faces, old.part,
                       [np.round(curve_at(t / 255.0, curve[0], curve[1]) * 255).astype(np.uint8) for t in old.textures])
    if feet:
        old = cc.Model(feet_positions(old.positions, feet, up=1), old.uvs, old.faces, old.part, old.textures)
    patches = cc.marked_picture(old, new, picture, ignore=cc.read_glow(output))
    return {"against": Path(source).name, "patches": [p.describe() for p in patches],
            "picture": Path(picture).name if patches else None}


def blender_command(blender: Path, job: Path) -> list[str]:
    """Headless Blender running the Blender part on a job file; it fails loudly, never silently."""
    return [str(blender), "--background", "--python-exit-code", "1",
            "--python", str(SCRIPTS / "blender_game_ready.py"), "--", str(job)]


# --- the command ----------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:  # pragma: no cover - runs Blender; its parts are tested
    import subprocess
    import tempfile

    sys.path.insert(0, str(SCRIPTS.parent))
    from kimodo_retarget import map_skintokens_to_soma
    from rig_check import Y_UP, skeleton
    from unity_humanoid_names import engine_names, rename

    from image_to_3dlab.blender import find_blender, missing_help
    from image_to_3dlab.provenance import set_glb_generator, write_derived_sidecar

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="rigged (or animated) GLB from the auto-rig")
    parser.add_argument("output", type=Path, help="game-ready GLB to write")
    parser.add_argument("--blender", type=Path, help="Blender to use (default: I2L_BLENDER, then the usual places)")
    add_options(parser)
    args = parser.parse_args(argv)
    s = _to_settings(args)
    blender = args.blender or find_blender()
    if not blender:
        print(missing_help())
        return 1
    if args.output.resolve() == args.source.resolve():
        parser.error("write to a new file; the source stays as it is")

    parents, heads = skeleton(args.source)
    mapping, _ = map_skintokens_to_soma(parents, heads, up=Y_UP)
    unity = engine_names(parents, mapping, "unity")
    if "Hips" not in unity.values():
        print("no humanoid hips found: this needs a rigged humanoid from the auto-rig")
        return 1
    refusal = rig_refusal(missing_core_bones(unity))
    if refusal and not args.allow_missing_bones:
        print(f"{refusal}; nothing written")
        return 1
    plan = bone_plan(parents, unity, s["fingers"])
    names = {} if s["style"] == "keep" else engine_names(parents, mapping, s["style"])
    names = {b: n for b, n in names.items() if b not in plan}
    hips = next(b for b, n in unity.items() if n == "Hips")
    heads_off = glow_off_bones(parents, unity, s)  # the bake keeps the glow off these bones' skin
    glow_head = glow_head_bones(parents, unity, s)  # the bake marks the head, where a glow may stay alone
    if drop_hidden_refusal(s):
        parser.error(drop_hidden_refusal(s))
    if normal_smooth_refusal(s):
        parser.error(normal_smooth_refusal(s))
    if s["colour_from"] and not Path(s["colour_from"]).is_file():
        parser.error(f"--colour-from: not found: {s['colour_from']}")
    if s["mesh_from"] and not Path(s["mesh_from"]).is_file():
        parser.error(f"--mesh-from: not found: {s['mesh_from']}")
    if (s["head_protect"] > 0 or (s["head_texel"] != "auto" and head_texel_on(s))) and "Head" not in unity.values():
        print("note: no head bone found, so --head-protect and --head-texel change nothing")
    feet = None
    if not s["feet_from"] and s["feet"] != "off":
        found = finish_run_from_provenance(args.source)
        if found:
            s["feet_from"] = str(found)
            print(f"feet: the Finish run from the rig's provenance: {found.name}")
    if s["feet_from"] and s["feet"] != "off":
        try:
            outline = outline_parts(Path(s["feet_from"]))
        except FileNotFoundError as error:
            parser.error(f"--feet-from: {error}")
        feet = feet_plan(outline["parts"], s["feet"], s["height"], s)
        print("feet: " + (f"{feet['mode']} at {feet['at']:.1%} of the height ({feet['parts']} part(s) below the "
                          "pictures' feet)" if feet else "nothing below the pictures' feet to fix"))

    face_pts = None
    if s["keep_normals"] and s["keep_normals_face"]:
        if not Path(s["keep_normals_face"]).is_file():
            parser.error(f"--keep-normals-face: not found: {s['keep_normals_face']}")
        face_pts = face_points(Path(s["keep_normals_face"]), Path(s["mesh_from"] or args.source))
        print(f"keep normals: only on the grafted face ({len(face_pts)} points) and round its seam")
    with tempfile.TemporaryDirectory() as tmp:
        job = Path(tmp) / "job.json"
        raw = Path(tmp) / "raw.glb"
        report_path = Path(tmp) / "report.json"
        job.write_text(json.dumps({"source": str(args.source.resolve()), "output": str(raw), "report": str(report_path),
                                   "work": tmp, "name": args.output.stem, "hips": hips, "merge": plan, "head_bones": heads_off, "glow_head_bones": glow_head,
                                   "hand_bones": protect_hand_bones(parents, unity, s),
                                   "hand_planes": mask_planes(s) if protect_hand_bones(parents, unity, s) else [],
                                   "all_head_bones": head_bones(parents, unity), "veto_poses": veto_poses(unity),
                                   "check_poses": check_poses(unity) if s["pose_check"] else [],
                                   "pose_picture": str(args.output.with_suffix(".pose.png").resolve()),
                                   "feet": feet, "feet_bones": [b for b, n in unity.items() if n in FEET_BONES],
                                   "face_points": None if face_pts is None else face_pts.tolist(), "settings": s}, indent=1))
        run = subprocess.run(blender_command(Path(blender), job), capture_output=True, text=True, check=False)
        if run.returncode != 0 or not raw.is_file():
            print(run.stdout[-4000:])
            print(run.stderr[-4000:])
            print("Blender stopped; nothing written")
            return 1
        report = json.loads(report_path.read_text())
        feet = (report.get("feet") or {}).get("plan", feet)
        if (report.get("feet") or {}).get("cleared"):
            print("feet: " + report["feet"]["cleared"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(rename(raw.read_bytes(), names))
    set_glb_generator(args.output)
    write_derived_sidecar(args.source, args.output, operation="game_ready")
    report["bones_named"] = len(names)
    report["bones_merged"] = len(plan)
    report["missing_core_bones"] = missing_core_bones(unity)
    report["style"] = s["style"]
    if s["colour_check"]:
        made = report.get("colour") or {}
        report["colour_check"] = colour_check(Path(s["colour_from"] or args.source), args.output,
                                              args.output.with_suffix(".colour.png"),
                                              (made.get("readability", 0), made.get("readability_pivot")), feet)
    report["problems"] = problems(report, s["max_influences"], s["height"])
    report["settings"] = {k: v for k, v in s.items() if k != "glow"} | {
        "glow": ["#" + "".join(f"{round(c * 255):02x}" for c in g) for g in s["glow"]]}
    out_report = args.output.with_suffix(".report.json")
    out_report.write_text(json.dumps(report, indent=1))
    print(f"{report['triangles']} triangles, {report['materials']} material, atlas {s['atlas']} "
          f"({report['texels_per_cm']:.1f} texels per cm, {report['atlas_covered'] * 100:.0f} % covered, "
          f"{report['texels_twice'] * 100:.1f} % painted twice, {report['uv_islands']} islands), "
          f"{report['bones']} bones ({len(names)} named, {len(plan)} merged), "
          f"height {report['height']:.2f} m, {len(report['clips'])} move(s)")
    for line in report["problems"] or ["ready: nothing an engine would trip over"]:
        print("  " + line)
    glow = glow_note(report.get("colour") or {})
    if glow:
        print("  " + glow)
    print(f"wrote {args.output} and {out_report.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
