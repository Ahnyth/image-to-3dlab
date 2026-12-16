"""Tests for `image_to_3dlab/motion_check.py`: a figure posed, and the skin that is drawn into spikes found.

The limits come from this table (2026-12-16; "before" is the figure straight from the game step, "after" the same one
with `figure_tidy.bring_strays_home`; a spike is an edge between bones `FAR_HOPS` or more apart that grows by 12 cm or
more, at 1.8 m, to at least 6 times its length; the longest is the growth of an edge drawn out to 4 times or more):

    figure             spikes before   longest   spikes after   longest   seen in the game's clips
    skin_brawler_b               563     80 cm              0      8 cm   grey spikes from both fists to the hip -> clean
    brawler_b                     39     29 cm              0      3 cm   shreds under both gauntlets -> clean
    skin_brawler_c                10     25 cm              0      0 cm   a line from one claw tip to the thigh -> clean
    skin_guardian_b                3     21 cm              3     21 cm   clean: a fur cape from the shoulder to the leg
    gunner_j                       0     14 cm              0     14 cm   clean
    gunner_i (long coat)           0      9 cm              0      9 cm   clean
    skin_brawler_a                 0      7 cm              0      7 cm   clean
    skin_hunter_c (long coat)      0      0 cm              0      0 cm   clean
    skin_summoner_c (long coat)    0      0 cm              0      0 cm   clean

and 24 more finished figures of the same game, long accepted: 0 spikes on 23 (the Swordsinger's longest 6 cm), 3 on one
(a wide sleeve hanging to the hip, longest 24 cm). So 4 to 9 spikes is the gap below "look" (the limit is 6), 11 to 38 the one below
"fail" (20), and 24 to 29 cm the one for a single long edge (30 cm: a lone edge must be plainly longer than a sleeve's).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from test_figure_check import model_of
from test_figure_tidy import _tube

from image_to_3dlab import figure_check as fc
from image_to_3dlab import motion_check as mc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

JOINTS = {"Hips": (0, 1.0, 0), "Spine": (0, 1.1, 0), "Chest": (0, 1.25, 0), "UpperChest": (0, 1.35, 0),
          "Head": (0, 1.55, 0)}
PARENTS = {"Hips": None, "Spine": "Hips", "Chest": "Spine", "UpperChest": "Chest", "Head": "UpperChest"}
for side, x in (("Left", 1), ("Right", -1)):
    JOINTS |= {f"{side}Shoulder": (0.08 * x, 1.42, 0), f"{side}UpperArm": (0.2 * x, 1.4, 0),
               f"{side}LowerArm": (0.24 * x, 1.12, 0), f"{side}Hand": (0.26 * x, 0.88, 0),
               f"{side}UpperLeg": (0.1 * x, 0.95, 0), f"{side}LowerLeg": (0.1 * x, 0.5, 0)}
    PARENTS |= {f"{side}Shoulder": "UpperChest", f"{side}UpperArm": f"{side}Shoulder",
                f"{side}LowerArm": f"{side}UpperArm", f"{side}Hand": f"{side}LowerArm",
                f"{side}UpperLeg": "Hips", f"{side}LowerLeg": f"{side}UpperLeg"}
NAMES = list(JOINTS)


def person(extra=()) -> fc.Figure:
    """A body of tubes, each hard on its bone: trunk, head, and on each side an arm with its fist beside the thigh.
    EXTRA are more (points, triangles, weights by bone)."""
    parts = [((0, 0), 0.15, 0.95, 1.45, "Spine"), ((0, 0), 0.1, 1.55, 1.8, "Head")]
    for side, x in (("Left", 1), ("Right", -1)):
        parts += [((0.2 * x, 0), 0.05, 1.12, 1.4, f"{side}UpperArm"), ((0.24 * x, 0), 0.045, 0.88, 1.12, f"{side}LowerArm"),
                  ((0.26 * x, 0), 0.05, 0.74, 0.88, f"{side}Hand"), ((0.1 * x, 0), 0.08, 0.0, 0.95, f"{side}UpperLeg")]
    points, faces, weights = [], [], []
    for centre, radius, low, high, bone in parts:
        p, _, f = _tube(centre, radius, low, high)
        row = np.zeros((len(p), len(NAMES)))
        row[:, NAMES.index(bone)] = 1.0
        extra = [*extra, (p, f, row)]
    for p, f, w in extra:
        faces.append(np.asarray(f) + sum(len(q) for q in points))
        points.append(p)
        weights.append(w)
    model = model_of(np.concatenate(points), np.concatenate(faces))
    return fc.Figure(model, {k: np.array(v, float) for k, v in JOINTS.items()}, NAMES, np.concatenate(weights),
                     None, PARENTS)


def on_the_thigh(figure, where, share=1.0):
    """FIGURE with SHARE of the points WHERE (a mask of the left fist's) on the left thigh's bone."""
    figure.weights[where] *= 1 - share
    figure.weights[where, NAMES.index("LeftUpperLeg")] += share
    return figure


def left_fist(figure):
    return figure.weights[:, NAMES.index("LeftHand")] > 0.5


def test_a_figure_whose_parts_hang_on_their_own_bones_passes():
    found = mc.motion(person())
    assert (found.status, found.edges) == ("pass", 0) and found.result().status == "pass"


def test_a_patch_of_the_fist_on_the_leg_fails_and_is_named():
    """The Eisenmoench: at rest nothing shows, the arm goes up and the patch stays at the hip."""
    figure = person()
    at = figure.model.positions
    found = mc.motion(on_the_thigh(figure, left_fist(figure) & (at[:, 0] < 0.25) & (np.abs(at[:, 1] - 0.81) < 0.04)))
    assert found.status == "fail" and found.edges >= mc.SPIKES_FAIL and found.longest > 50
    assert [p["between"] for p in found.places] == ["left hand and left thigh"]
    assert "the left hand and left thigh" in found.words and found.pose in found.words
    picture = np.asarray(mc.worst_picture(figure, found, 240)).astype(int)
    assert ((picture[..., 0] > 200) & (picture[..., 1] < 90)).sum() > 100            # the red box round the spikes


def test_one_claw_tip_on_the_thigh_is_worth_a_look():
    figure = person()
    fist = np.flatnonzero(left_fist(figure))
    tip = np.zeros(len(figure.weights), bool)
    tip[fist[len(fist) // 2]] = True
    found = mc.motion(on_the_thigh(figure, tip, share=0.4))
    assert found.status == "look" and mc.SPIKES_LOOK <= found.edges < mc.SPIKES_FAIL


def cape(rows: int, hard: bool) -> tuple:
    """A cloth from the left shoulder down to the thigh, its weights going over evenly (or at one line: HARD)."""
    down = np.linspace(0, 1, rows)
    p = np.array([(x, 1.42 - 0.75 * t, -0.2) for t in down for x in np.linspace(0.0, 0.25, 4)])
    f = [(i * 4 + k, i * 4 + k + 1, i * 4 + k + 4) for i in range(rows - 1) for k in range(3)]
    f += [(i * 4 + k + 1, i * 4 + k + 5, i * 4 + k + 4) for i in range(rows - 1) for k in range(3)]
    w = np.zeros((len(p), len(NAMES)))
    t = np.repeat(down, 4)
    t = (t > 0.5).astype(float) if hard else t
    w[:, NAMES.index("LeftShoulder")], w[:, NAMES.index("LeftUpperLeg")] = 1 - t, t
    return p, f, w


def test_a_cape_from_the_shoulder_to_the_leg_stretches_and_passes():
    """The Frostwaechter's fur: far bones joined on purpose, every edge a bit longer, none a multiple of itself."""
    found = mc.motion(person([cape(16, hard=False)]))
    assert found.status == "pass", found.words


def test_a_cloth_that_tears_at_one_line_does_not():
    assert mc.motion(person([cape(40, hard=True)])).status == "look"


def test_without_a_persons_skeleton_nothing_is_posed():
    figure = person()
    figure.names = [f"bone_{i}" for i in range(len(NAMES))]
    assert mc.motion(figure).status == "info"
    assert mc.motion(fc.Figure(figure.model, {}, [], None)).status == "info"


def test_the_poses_are_the_game_steps_own():
    """One set of moves for the holes in motion (Blender, game_ready.py) and the torn skin."""
    import game_ready as gr

    assert {k.replace("_", " "): v for k, v in {**gr.CHECK_POSES, **gr.VETO_POSES}.items()} == mc.POSES
    assert {k: (x, z, -y) for k, (x, y, z) in gr.AXES.items()} == mc.AXES


def test_figure_check_asks_it_and_shows_the_worst_pose(tmp_path, monkeypatch):
    figure = person()
    figure = on_the_thigh(figure, left_fist(figure) & (figure.model.positions[:, 0] < 0.25))
    monkeypatch.setattr(fc, "read_figure", lambda path: figure)
    checked = fc.check(tmp_path / "monk.glb")
    result = next(r for r in checked.results if r.name == "skin in motion")
    assert result.status == "fail" and checked.failed
    page = fc.write_report([checked], tmp_path / "out").read_text(encoding="utf-8")
    assert "monk_motion.jpg" in page and (tmp_path / "out/monk_motion.jpg").is_file()
