"""Tests for `image_to_3dlab/figure_check.py`: a game figure checked the way a second reviewer looks.

The faults it measures were each found by a person first (a hand with a digit too many, a neck
that reads as a pale ring, a loose flake under a hat's brim). These tests build small shapes
with exactly that fault, and the same shape without it.
"""

from __future__ import annotations

import io
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from image_to_3dlab import colour_compare as cc
from image_to_3dlab import figure_check as fc

REPO = Path(__file__).resolve().parents[1]

_BOX_FACES = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                       [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])


def box(lo, hi):
    """A closed box from corner LO to corner HI, its faces wound outward."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    p = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float)
    return p, _BOX_FACES.copy()


def join(*boxes):
    points, faces = [], []
    for p, f in boxes:
        faces.append(f + sum(len(q) for q in points))
        points.append(p)
    return np.concatenate(points), np.concatenate(faces)


def model_of(points, faces, colour=(200, 160, 140)) -> cc.Model:
    tex = np.full((4, 4, 3), colour, np.uint8)
    return cc.Model.single(points, np.full((len(points), 2), 0.5), faces, tex)


def hand_figure(digits: int, fused: bool = False) -> fc.Figure:
    """A hand hanging down from a wrist at the origin: a palm, a thumb that branches off near the
    wrist, and DIGITS fingers below the palm (one block when FUSED)."""
    parts = [box((-0.05, -0.08, -0.01), (0.05, 0.0, 0.01)),          # the palm
             box((0.055, -0.07, -0.008), (0.07, -0.03, 0.008))]      # the thumb, off the palm's side
    if fused:
        parts.append(box((-0.05, -0.18, -0.01), (0.05, -0.08, 0.01)))
    else:
        width = 0.1 / digits
        for k in range(digits):
            x = -0.05 + k * width
            parts.append(box((x + 0.15 * width, -0.18, -0.008), (x + 0.85 * width, -0.075, 0.008)))
    # a bridge from the thumb to the palm keeps it one piece with the hand
    parts.append(box((0.045, -0.06, -0.006), (0.06, -0.045, 0.006)))
    p, f = join(*parts)
    weights = np.ones((len(p), 1))
    return fc.Figure(model_of(p, f), {"LeftHand": np.zeros(3)}, ["LeftHand"], weights)


def test_a_cut_through_separate_bars_counts_each_bar():
    p, f = join(*[box((x, 0, 0), (x + 0.6, 1, 0.5)) for x in (0.0, 1.0, 2.0)])
    assert fc.section_pieces(p, f, (0, 0.5, 0), (0, 1, 0), 0.02) == 3


def test_bars_that_touch_are_one_piece():
    p, f = join(box((0, 0, 0), (1, 1, 0.5)), box((1, 0, 0), (2, 1, 0.5)))
    assert fc.section_pieces(p, f, (0, 0.5, 0), (0, 1, 0), 0.02) == 1


def test_a_five_digit_hand_passes_and_shows_four_fingers_in_a_cut():
    r = fc.fingers(hand_figure(4))
    assert r.status == "pass" and "left hand 4" in r.value


def test_a_hand_with_a_digit_too_many_fails():
    r = fc.fingers(hand_figure(5))
    assert r.status == "fail" and "left hand 5" in r.value


def test_a_mitten_is_pointed_at():
    r = fc.fingers(hand_figure(4, fused=True))
    assert r.status == "look"


def armoured_hand(plates: bool = True, claws: bool = False) -> fc.Figure:
    """`hand_figure(4)` with a plate standing off the back of each finger (an armoured glove: a cut there shows eight
    parts) and, with CLAWS, a claw past each finger's tip."""
    base = hand_figure(4)
    parts = [(base.model.positions, base.model.faces)]
    for k in range(4):
        x = -0.05 + k * 0.025
        if plates:
            parts.append(box((x + 0.006, -0.14, 0.011), (x + 0.019, -0.10, 0.016)))
        if claws:
            parts.append(box((x + 0.008, -0.20, 0.012), (x + 0.017, -0.17, 0.016)))
    p, f = join(*parts)
    return fc.Figure(model_of(p, f), {"LeftHand": np.zeros(3)}, ["LeftHand"], np.ones((len(p), 1)))


def raw_of(figure: fc.Figure, scale: float = 40.0, shift=(3.0, 1.0, -2.0)) -> cc.Model:
    """FIGURE's model as its raw model came: at another size and place (the game step rescales)."""
    m = figure.model
    return model_of(m.positions * scale + np.array(shift), m.faces)


@pytest.mark.parametrize("make", [lambda: hand_figure(4), lambda: hand_figure(3)])
def test_a_hand_without_a_finger_too_many_that_shows_what_its_raw_model_shows_passes(make):
    figure = make()
    raw = fc.raw_finger_cuts(figure, raw_of(figure))
    assert raw["left"] == fc.finger_cuts(figure)["left"]
    r = fc.fingers(figure, raw_cuts=raw)
    assert r.status == "pass"


@pytest.mark.parametrize("make", [lambda: hand_figure(5), lambda: armoured_hand(),
                                  lambda: armoured_hand(plates=False, claws=True), lambda: armoured_hand(claws=True)])
def test_a_finger_too_many_that_the_raw_model_shows_too_says_to_make_the_raw_model_anew(make):
    # the Swordsinger's two raw models had six fingers on each hand already, and the check let them pass as the raw
    # model's own (round 43): a finger too many is pointed at whatever the raw shows, and says where it comes from
    figure = make()
    most = max(fc.finger_cuts(figure)["left"])
    r = fc.fingers(figure, raw_cuts=fc.raw_finger_cuts(figure, raw_of(figure)))
    assert r.status == "fail"
    assert r.value == f"left hand {most}; the raw model shows the same: make the raw model anew"


@pytest.mark.parametrize("make", [lambda: hand_figure(5), lambda: armoured_hand()])
def test_a_finger_too_many_that_the_raw_model_lacks_says_assetfurnace_made_it(make):
    figure = make()
    most = max(fc.finger_cuts(figure)["left"])
    r = fc.fingers(figure, raw_cuts=fc.raw_finger_cuts(figure, raw_of(hand_figure(4))))
    assert r.status == "fail"
    assert r.value == f"left hand {most}; the raw model shows 4 there: AssetFurnace made it"


def test_each_hand_names_where_its_finger_too_many_comes_from():
    six, five = [5] * 6 + [4] * 10, [4] * 16
    both = fc.fingers(None, cuts={"left": six, "right": six}, raw_cuts={"left": six, "right": six})
    assert (both.status, both.value) == (
        "fail", "left hand 5, right hand 5; the raw model shows the same: make the raw model anew")
    apart = fc.fingers(None, cuts={"left": six, "right": six}, raw_cuts={"left": six, "right": five})
    assert apart.value == ("left hand 5, right hand 5; the raw model's left hand shows the same: make the raw model "
                           "anew; the raw model's right hand shows 4 there: AssetFurnace made it")
    one = fc.fingers(None, cuts={"left": six, "right": five}, raw_cuts={"left": [6] * 16, "right": five})
    assert (one.status, one.value) == (
        "fail", ("left hand 5, right hand 4 in 16 of 16 cuts; the raw model's left hand shows 6 there: make the raw "
                 "model anew"))


def test_a_finger_too_many_without_its_raw_model_keeps_the_old_words():
    r = fc.fingers(hand_figure(5))
    assert (r.status, r.value) == ("fail", "left hand 5") and "raw" not in r.limit


def test_a_hand_with_fewer_parts_than_its_raw_model_is_still_pointed_at():
    mitten, raw = hand_figure(4, fused=True), hand_figure(4)
    r = fc.fingers(mitten, raw_cuts=fc.raw_finger_cuts(mitten, raw_of(raw)))
    assert r.status == "look" and "its raw model 4" in r.value


def tipped_hand(parted: float) -> fc.Figure:
    """A hand whose four fingers are one block from the palm down and part only over their last PARTED metres."""
    tips = -0.18 + parted
    parts = [box((-0.05, -0.08, -0.01), (0.05, 0.0, 0.01)),                    # the palm
             box((-0.05, tips, -0.01), (0.05, -0.075, 0.01))]                    # the fingers grown together
    for k in range(4):
        x = -0.05 + k * 0.025
        parts.append(box((x + 0.004, -0.18, -0.008), (x + 0.021, tips + 0.001, 0.008)))
    p, f = join(*parts)
    return fc.Figure(model_of(p, f), {"LeftHand": np.zeros(3)}, ["LeftHand"], np.ones((len(p), 1)))


def test_a_hand_whose_four_fingers_part_in_one_cut_alone_is_pointed_at():
    # the Arkan-Duellant's glove showed its 4 in only 1-2 of 16 cuts, and the game step's thinning joined two of its
    # fingers (3 per cut on the game figure, round 32): a five-digit hand shows the 4 in at least 2 of the 16 cuts
    one = fc.fingers(tipped_hand(0.012))                     # only the cut nearest the tips falls among parted fingers
    assert one.status == "look" and "left hand 4 in 1 of 16 cuts" in one.value
    two = fc.fingers(tipped_hand(0.021))
    assert two.status == "pass" and "left hand 4 in 2 of 16 cuts" in two.value
    assert "at least 2 of 16 cuts" in two.limit


def test_the_finger_rule_wants_four_in_two_cuts_and_never_five():
    assert fc.hand_status([3] * 15 + [4]) == "look"
    assert fc.hand_status([3] * 14 + [4, 4]) == "pass"
    assert fc.hand_status([4] * 15 + [5]) == "fail"
    assert fc.hand_status([3] * 16) == "look" and fc.hand_status([]) == "look"
    assert fc.FINGER_CUTS == 16 and fc.FINGER_CUTS_NEEDED == 2


def test_a_figure_without_a_skin_is_not_counted():
    p, f = box((0, 0, 0), (1, 1, 1))
    r = fc.fingers(fc.Figure(model_of(p, f), {}, [], None))
    assert r.status == "info"


def flake_figure(with_flake: bool) -> fc.Figure:
    parts = [box((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5))]
    if with_flake:
        parts.append(box((0.1, 0.1, 0.55), (0.14, 0.14, 0.58)))    # a chip floating in front
    p, f = join(*parts)
    return fc.Figure(model_of(p, f), {}, [], None)


def test_a_loose_chip_in_sight_is_pointed_at_and_a_clean_model_passes():
    for with_flake, status in ((True, "look"), (False, "pass")):
        figure = flake_figure(with_flake)
        views = {"front": fc.draw(figure, "front", (0, 0, 1), (0, 0, 0), 0.8, 320)}
        r = fc.flakes(figure, views)
        assert r.status == status
        assert len(r.spots) == (1 if with_flake else 0)


def test_pieces_are_welded_by_position_and_measured_by_area():
    p, f = join(box((0, 0, 0), (1, 1, 1)), box((3, 0, 0), (3.5, 0.5, 0.5)))
    piece, area = fc.pieces(model_of(p, f))
    assert len(area) == 2 and sorted(area) == pytest.approx([1.5, 6.0])
    assert len(piece) == len(f)


def neck_view(step: float) -> fc.View:
    """A front view of a neck of skin, with a level step of STEP in lightness half way down."""
    size = 80
    rgb = np.zeros((size, size, 3))
    lab_light, lab_dark = 70.0, 70.0 - step
    rows = np.arange(size)
    light = np.where(rows < size // 2, lab_light, lab_dark)
    grey = np.array([cc.lab(np.full(3, g / 100.0))[0] for g in range(101)])
    rgb[:] = (np.interp(light, grey, np.arange(101)) / 100.0)[:, None, None]
    covered = np.zeros((size, size), bool)
    covered[:, 20:60] = True
    point = np.zeros((size, size, 3))
    point[..., 1] = (1.0 - rows / size)[:, None]                        # y falls down the picture
    normal = np.zeros((size, size, 3))
    normal[..., 2] = 1.0
    return fc.View("front", np.array([0.0, 0.0, 1.0]), rgb, covered, np.where(covered, 0, -1), normal, point,
                   np.zeros((size, size), bool), 1.0 / size)


def test_a_hard_level_step_around_the_neck_fails_and_an_even_neck_passes():
    head = fc.Head(np.array([0.0, 0.5, 0.0]), 0.5, 0.0, 0.9, 1.2, 0.5)
    for step, status in ((25.0, "fail"), (0.0, "pass")):
        v = neck_view(step)
        skin = cc.lab(v.rgb[10, 30][None])[0]
        r = fc.neck_ring({"front": v, "from below": v}, skin, head)
        assert r.status == status, r.message


def test_holes_in_motion_come_from_game_readys_report(tmp_path):
    report = tmp_path / "fig.report.json"
    report.write_text(json.dumps({"pose_check": {"poses": 4, "hole_px": 20, "hole_px_left": 0}}))
    assert fc.pose_holes(report).status == "pass"
    report.write_text(json.dumps({"pose_check": {"poses": 4, "hole_px": 20, "hole_px_left": 3}}))
    assert fc.pose_holes(report).status == "fail"
    assert fc.pose_holes(tmp_path / "missing.json").status == "info"


def skinned_glb(points, faces, joints: dict, weight_to: int = 0) -> bytes:
    """A GLB with one skinned mesh: every vertex weighted fully to joint WEIGHT_TO."""
    binary, views, accessors = b"", [], []

    def add(data: bytes) -> int:
        nonlocal binary
        binary += b"\0" * (-len(binary) % 4)
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)})
        binary += data
        return len(views) - 1

    n = len(points)
    for data, kind, count, typ in (
            (points.astype(np.float32).tobytes(), 5126, n, "VEC3"),
            (np.full((n, 2), 0.5, np.float32).tobytes(), 5126, n, "VEC2"),
            (faces.astype(np.uint32).tobytes(), 5125, faces.size, "SCALAR"),
            (np.tile(np.array([weight_to, 0, 0, 0], np.uint8), (n, 1)).tobytes(), 5121, n, "VEC4"),
            (np.tile(np.array([255, 0, 0, 0], np.uint8), (n, 1)).tobytes(), 5121, n, "VEC4")):
        accessor = {"bufferView": add(data), "componentType": kind, "count": count, "type": typ}
        if typ == "VEC3":
            accessor["min"], accessor["max"] = points.min(0).tolist(), points.max(0).tolist()
        if kind == 5121 and accessors and accessors[-1]["componentType"] == 5121:
            accessor["normalized"] = True
        accessors.append(accessor)
    buf = io.BytesIO()
    from PIL import Image
    Image.fromarray(np.full((4, 4, 3), (200, 160, 140), np.uint8)).save(buf, "PNG")
    image = add(buf.getvalue())
    names = list(joints)
    nodes = [{"mesh": 0, "skin": 0}] + [{"name": k, "translation": list(map(float, v))} for k, v in joints.items()]
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}],
           "nodes": nodes, "skins": [{"joints": list(range(1, len(names) + 1))}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1, "JOINTS_0": 3,
                                                      "WEIGHTS_0": 4}, "indices": 2, "material": 0}]}],
           "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
           "textures": [{"source": 0}], "images": [{"bufferView": image, "mimeType": "image/png"}],
           "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(binary)}]}
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    binary += b"\0" * (-len(binary) % 4)
    chunks = struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(binary), b"BIN\0") + binary
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks


def test_a_skinned_glb_reads_its_joints_and_weights(tmp_path):
    p, f = box((-0.2, 0.0, -0.1), (0.2, 1.8, 0.1))
    path = tmp_path / "figure.glb"
    path.write_bytes(skinned_glb(p, f, {"Hips": (0, 1.0, 0), "Head": (0, 1.6, 0)}, weight_to=1))
    figure = fc.read_figure(path)
    assert figure.names == ["Hips", "Head"]
    assert figure.joints["Head"] == pytest.approx([0, 1.6, 0])
    assert figure.owned_by("Head") == pytest.approx(np.ones(len(p)))
    assert figure.height == pytest.approx(1.8)


def test_the_script_writes_a_report_and_compares_with_the_version_before(tmp_path):
    p, f = box((-0.2, 0.0, -0.1), (0.2, 1.8, 0.1))
    old, new = tmp_path / "old.glb", tmp_path / "new.glb"
    old.write_bytes(skinned_glb(p, f, {"Hips": (0, 1.0, 0), "Head": (0, 1.6, 0)}))
    new.write_bytes(skinned_glb(p, f, {"Hips": (0, 1.0, 0), "Head": (0, 1.6, 0)}))
    out = tmp_path / "check"
    done = subprocess.run([sys.executable, str(REPO / "scripts" / "figure_check.py"), str(old), str(new),
                           "--series", "--out", str(out), "--size", "96"], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    report = json.loads((out / "report.json").read_text())
    assert set(report) == {"old", "new"}
    checks = [r["check"] for r in report["new"]["results"]]
    assert "colour against the version before" in checks and "fingers" in checks
    assert (out / "index.html").read_text(encoding="utf-8").count("<img") >= 2


def test_a_colour_change_is_a_spot_to_look_at_unless_the_look_should_stay(tmp_path):
    p, f = box((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5))
    old = fc.Figure(model_of(p, f, (200, 160, 140)), {}, [], None)
    new = fc.Figure(model_of(p, f, (60, 40, 30)), {}, [], None)
    assert fc.colour_against(old, new).status == "look"
    assert fc.colour_against(old, new, same_look=True).status == "fail"
    assert fc.colour_against(old, old, same_look=True).status == "pass"


# --- a raw rig: hands found by the skeleton's shape, not by name ---------------------------------------------------


def rigged_glb(points, faces, parents: dict, heads: dict, owner: np.ndarray) -> bytes:
    """A GLB with one mesh skinned to a joint tree (PARENTS: name -> parent name, HEADS: name -> world position), each
    vertex weighted fully to the joint OWNER names (an index into HEADS' order), as a raw Rig output is: bones
    named bone_0 ... in no telling order."""
    names = list(heads)
    binary, views, accessors = b"", [], []

    def add(data: bytes) -> int:
        nonlocal binary
        binary += b"\0" * (-len(binary) % 4)
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)})
        binary += data
        return len(views) - 1

    n = len(points)
    joints = np.zeros((n, 4), np.uint8)
    joints[:, 0] = owner
    for data, kind, count, typ in (
            (points.astype(np.float32).tobytes(), 5126, n, "VEC3"),
            (np.full((n, 2), 0.5, np.float32).tobytes(), 5126, n, "VEC2"),
            (faces.astype(np.uint32).tobytes(), 5125, faces.size, "SCALAR"),
            (joints.tobytes(), 5121, n, "VEC4"),
            (np.tile(np.array([255, 0, 0, 0], np.uint8), (n, 1)).tobytes(), 5121, n, "VEC4")):
        accessor = {"bufferView": add(data), "componentType": kind, "count": count, "type": typ}
        if typ == "VEC3":
            accessor["min"], accessor["max"] = points.min(0).tolist(), points.max(0).tolist()
        if kind == 5121 and accessors and accessors[-1]["componentType"] == 5121:
            accessor["normalized"] = True
        accessors.append(accessor)
    buf = io.BytesIO()
    from PIL import Image
    Image.fromarray(np.full((4, 4, 3), (200, 160, 140), np.uint8)).save(buf, "PNG")
    image = add(buf.getvalue())
    index = {name: i + 1 for i, name in enumerate(names)}
    nodes = [{"mesh": 0, "skin": 0}]
    for name in names:
        parent = parents[name]
        local = np.asarray(heads[name], float) - (np.asarray(heads[parent], float) if parent else 0.0)
        node = {"name": name, "translation": local.tolist()}
        kids = [index[c] for c, p in parents.items() if p == name]
        if kids:
            node["children"] = kids
        nodes.append(node)
    roots = [0] + [index[name] for name in names if parents[name] is None]
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": roots}],
           "nodes": nodes, "skins": [{"joints": [index[name] for name in names]}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1, "JOINTS_0": 3,
                                                      "WEIGHTS_0": 4}, "indices": 2, "material": 0}]}],
           "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
           "textures": [{"source": 0}], "images": [{"bufferView": image, "mimeType": "image/png"}],
           "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(binary)}]}
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    binary += b"\0" * (-len(binary) % 4)
    chunks = struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(binary), b"BIN\0") + binary
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks


def test_a_raw_rigs_hands_are_found_by_the_skeletons_shape_and_counted(tmp_path):
    from test_hero_parts import stick_figure

    parents, heads, role = stick_figure()
    names = list(heads)
    hand = hand_figure(4)                     # five digits hanging from a wrist at the origin
    body_p, body_f = box((-0.15, 0.1, -0.1), (0.15, 1.5, 0.1))
    hand_p = hand.model.positions + heads[role["Rhand"]]
    points, faces = join((body_p, body_f), (hand_p, hand.model.faces))
    owner = np.r_[np.full(len(body_p), names.index(role["hips"])), np.full(len(hand_p), names.index(role["Rhand"]))]
    path = tmp_path / "rigged.glb"
    path.write_bytes(rigged_glb(points, faces, parents, heads, owner))
    figure = fc.read_figure(path)
    assert "RightHand" not in figure.joints and figure.parents[role["Rhand"]] == role["Rfa"]
    found = fc.hand(figure, "Right")
    assert found is not None and found[0].sum() == len(hand_p)
    assert np.allclose(found[1], heads[role["Rhand"]])
    result = fc.fingers(figure)
    assert result.status == "pass" and "right hand 4" in result.value


def test_a_long_thumb_reaching_among_the_fingers_is_no_sixth_finger():
    # Hero hands draw the hand flat with the thumb spread: a cut below the knuckles catches its tip beside the four
    # fingers, set apart from their row (the Sorcerer's grafted hands: five pieces in two cuts, five digits all told)
    parts = [box((-0.05, -0.08, -0.01), (0.05, 0.0, 0.01))]                     # the palm
    for k in range(4):
        x = -0.05 + k * 0.025
        parts.append(box((x + 0.004, -0.18, -0.008), (x + 0.021, -0.075, 0.008)))
    parts.append(box((0.078, -0.13, -0.008), (0.093, -0.03, 0.008)))           # the thumb, long, beside the hand
    parts.append(box((0.045, -0.06, -0.006), (0.082, -0.045, 0.006)))          # joined to the palm
    p, f = join(*parts)
    figure = fc.Figure(model_of(p, f), {"LeftHand": np.zeros(3)}, ["LeftHand"], np.ones((len(p), 1)))
    assert fc.fingers(figure).status == "pass"
    five = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0], [40.0, 0.0]])
    assert fc.digits_in_cut(five) == 5                                        # evenly spaced: a digit too many
    assert fc.digits_in_cut(np.r_[five[:4], [[70.0, 5.0]]]) == 4               # one set apart: the thumb's tip


# --- feet: a boot set as a straight shaft has lost its foot (the Hero chain's boots, 2026-11-24) ------------------

def legs_figure(toe: float) -> fc.Figure:
    """Two shins 0.9 tall standing apart, each on a foot reaching TOE ahead of the shin's front (0: a stilt)."""
    parts = []
    for x in (-0.15, 0.05):
        parts.append(box((x, 0.05, -0.05), (x + 0.1, 0.9, 0.05)))              # the shin
        parts.append(box((x, 0.0, -0.06), (x + 0.1, 0.05, 0.05 + toe)))       # the foot
    parts.append(box((-0.2, 0.9, -0.1), (0.2, 1.8, 0.1)))                     # the body above
    p, f = join(*parts)
    return fc.Figure(model_of(p, f), {}, [], None)


def test_a_foot_forward_is_measured_from_the_ankle():
    good, stilt = fc.feet(legs_figure(0.10)), fc.feet(legs_figure(0.0))
    assert good.status == stilt.status == "info"
    assert good.value == pytest.approx(0.10 / 1.8, abs=0.006)
    assert abs(stilt.value) < 0.006


def test_feet_that_lost_their_toes_fail_against_the_version_before():
    before, after = legs_figure(0.10), legs_figure(0.0)
    assert fc.feet_against(before, after).status == "fail"
    assert fc.feet_against(before, legs_figure(0.09)).status == "pass"    # a little shorter is no lost foot
    assert fc.feet_against(after, after).status == "pass"                # a figure in a robe stays as it was


def test_a_stage_fails_only_on_what_got_clearly_worse():
    now = [fc.Result("jagged outline", "fail", 2.4, "-", "12 notches"), fc.Result("loose flakes", "look", 1, "-", ""),
           fc.Result("fingers", "fail", 3, "-", "")]
    was = {"jagged outline": fc.Result("jagged outline", "look", 0.4, "-", ""),
           "loose flakes": fc.Result("loose flakes", "look", 1, "-", "")}
    out = {r.name: r for r in fc.against(now, was)}
    assert out["jagged outline"].status == "fail" and "worse than the version before (0.4)" in out["jagged outline"].message
    assert out["loose flakes"].status == "pass"
    assert "fingers" not in out                                          # not a look the stage is judged by


def grid_box(n=8, half=(0.2, 0.9, 0.15), centre=(0.0, 0.9, 0.0)):
    """A closed box of n x n squares a side, faces wound outward, and each face's side as (axis, sign)."""
    points, faces, sides = [], [], []
    for axis in range(3):
        u_axis, v_axis = [a for a in range(3) if a != axis]
        for sign in (-1.0, 1.0):
            s = np.linspace(-1.0, 1.0, n + 1)
            uu, vv = np.meshgrid(s, s, indexing="ij")
            p = np.zeros((n + 1, n + 1, 3))
            p[..., axis], p[..., u_axis], p[..., v_axis] = sign, uu, vv
            base = sum(len(q) for q in points)
            idx = base + np.arange((n + 1) * (n + 1)).reshape(n + 1, n + 1)
            for i in range(n):
                for j in range(n):
                    a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
                    for tri in ((a, b, c), (a, c, d)):
                        faces.append(tri)
                        sides.append((axis, sign))
            points.append(p.reshape(-1, 3))
    v = np.concatenate(points) * np.array(half) + np.array(centre)
    f = np.array(faces)
    n_ = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    out = np.array([[sign if k == axis else 0.0 for k in range(3)] for axis, sign in sides])
    flip = (n_ * out).sum(axis=1) < 0
    f[flip] = f[flip][:, ::-1]
    return v, f, np.array(sides)


def test_see_through_counts_what_a_game_shows_through_a_hole_from_each_side():
    # skin_sorcerer_c's face stage cut a hole through the back hair: from behind, with back faces culled, 223 pixels of
    # its shape model showed the inside of the head (round 27); the count takes seconds where the game step takes ten
    # minutes (round 28 of the AssetFurnace Support notes)
    v, f, sides = grid_box()
    whole = model_of(v, f)
    assert fc.see_through(whole) == {"front": 0, "back": 0, "left": 0, "right": 0}
    middle = v[f].mean(axis=1)
    hole = (sides[:, 0] == 2) & (sides[:, 1] < 0) & (np.abs(middle[:, 0]) < 0.08) & (np.abs(middle[:, 1] - 0.9) < 0.3)
    holed = model_of(v, f[~hole])
    counts = fc.see_through(holed)
    assert counts["back"] > 100                                  # through the hole onto the front wall's back
    assert counts["front"] == 0 and counts["left"] == 0 and counts["right"] == 0


def test_see_through_against_fails_a_stage_that_opens_a_hole():
    v, f, sides = grid_box()
    middle = v[f].mean(axis=1)
    hole = (sides[:, 0] == 2) & (sides[:, 1] < 0) & (np.abs(middle[:, 0]) < 0.08) & (np.abs(middle[:, 1] - 0.9) < 0.3)
    result = fc.see_through_against(model_of(v, f), model_of(v, f[~hole]))
    assert result.status == "fail" and "back" in result.message
    assert fc.see_through_against(model_of(v, f[~hole]), model_of(v, f[~hole])).status == "pass"   # there before


def test_the_head_is_drawn_twice_as_large_for_the_eye():
    # three light specks under skin_sorcerer_c's brim showed only on an enlarged picture (round 27); the report adds the
    # head's views at twice the size beside the measured ones (round 28 of the AssetFurnace Support notes)
    v, f, _ = grid_box()
    figure = fc.Figure(model_of(v, f), joints={}, names=[], weights=None)
    head = fc.find_head(figure)
    close = fc.close_head_views(figure, head, 64)
    assert close and all(view.rgb.shape[:2] == (128, 128) for view in close.values())
    assert set(close) == set(fc.head_views(figure, head, 64))


def slanted_hand(fingers, reach=0.03):
    """A hand whose FINGERS (how wide each is, in shares of the palm) part one below the other, as curled ones do: no
    level cut meets them all, a slanted one does."""
    parts = [box((-0.05, -0.05, -0.01), (0.05, 0.0, 0.01)), box((0.045, -0.06, -0.006), (0.06, -0.02, 0.006))]
    x = -0.05
    for k, wide in enumerate(fingers):
        top = -0.07 - 0.028 * k
        parts.append(box((x, top, -0.01), (x + wide * 0.1, -0.04, 0.01)))                      # grown together so far
        parts.append(box((x + 0.12 * wide * 0.1, top - reach - 0.012, -0.007), (x + 0.88 * wide * 0.1, top + 0.001, 0.007)))
        x += wide * 0.1
    p, f = join(*parts)
    return fc.Figure(model_of(p, f), {"LeftHand": np.zeros(3)}, ["LeftHand"], np.ones((len(p), 1)))


def test_curled_fingers_on_no_one_level_are_counted_at_a_slant():
    """Seven of nine finished heroes got "look at: fingers" though two reviewers counted four and a thumb on every hand."""
    hand = slanted_hand([0.25] * 4)
    assert fc.fingers(hand).status == "look"                                  # the plain rule, as the chain's gate asks it
    result = fc.fingers(hand, closer=True)
    assert result.status == "pass" and "4 side by side" in result.value


@pytest.mark.parametrize("widths, status", [([1 / 3] * 3, "look"), ([0.25, 0.5, 0.25], "look"), ([0.2] * 5, "fail")])
def test_the_slant_finds_no_finger_that_is_not_there(widths, status):
    """A finger missing, two grown together, one too many: each still speaks up."""
    assert fc.fingers(slanted_hand(widths), closer=True).status == status


def test_a_mitten_stays_a_mitten_at_every_slant():
    assert fc.fingers(hand_figure(4, fused=True), closer=True).status == "look"


def test_a_closed_fist_is_named_and_not_counted():
    """The Eisenmoench's gauntlets: thick, the fingers folded back over the palm, no air between them. One block instead
    of four fingers still speaks up."""
    def fist(fingers):
        parts = [box((-0.05, -0.1, -0.02), (0.05, 0.0, 0.01))]                                 # the back of the hand
        wide = 0.1 / fingers
        for x in -0.05 + wide * np.arange(fingers):
            parts += [box((x, -0.12, -0.02), (x + wide, -0.1, 0.05)), box((x, -0.11, 0.03), (x + wide, -0.08, 0.05))]
        parts += [box((-0.05, -0.02 * k, -0.02), (0.05, 0.02 - 0.02 * k, 0.01)) for k in range(3)]     # the wrist
        p, f = join(*parts)
        return fc.Figure(model_of(p, f), {"LeftHand": np.zeros(3)}, ["LeftHand"], np.ones((len(p), 1)))

    result = fc.fingers(fist(4), closer=True)
    assert result.status == "info" and "closed" in result.value
    assert fc.fingers(fist(1), closer=True).status == "look"


def test_a_hands_close_views_draw_the_hand_alone():
    # the second reviewer of round 28: "inside" looked through the body and showed the other hand's back, and "tips"
    # only the cape and the bracer; the palm was never shown. A hand's views draw its own triangles only
    hand_p, hand_f = box((0.5, 0.8, -0.05), (0.6, 0.9, 0.05))
    body_p, body_f = box((0.0, 0.6, -0.2), (0.3, 1.2, 0.2))          # between the hand and a camera at -x
    points, faces = join((hand_p, hand_f), (body_p, body_f))
    model = model_of(points, faces)
    model.textures = [np.full((4, 4, 3), (200, 160, 140), np.uint8), np.full((4, 4, 3), (20, 20, 200), np.uint8)]
    model.part = np.r_[np.zeros(len(hand_f), np.int64), np.ones(len(body_f), np.int64)]
    figure = fc.Figure(model, joints={}, names=[], weights=None)
    inside = np.array([-1.0, 0.0, 0.0])                                # the camera on the body's side of the hand
    whole = fc.draw(figure, "inside", inside, (0.55, 0.85, 0.0), 0.2, 64)
    alone = fc.draw(figure, "inside", inside, (0.55, 0.85, 0.0), 0.2, 64,
                    only=np.r_[np.ones(len(hand_f), bool), np.zeros(len(body_f), bool)])
    middle = (32, 32)
    assert whole.rgb[middle][2] > 0.5                                  # the body in front: blue
    assert alone.rgb[middle][0] > 0.6 and alone.rgb[middle][2] < 0.6   # the hand alone: its skin


# --- the face seam: a face grafted on as a piece of its own (Hero face) -----------------------------------------------

def plate(x0, x1, y0, y1, z, n=24, hole=None):
    """A grid of triangles at depth Z facing the camera (+Z), from (X0, Y0) to (X1, Y1), N squares a side; HOLE
    ((x0, x1, y0, y1)) leaves the squares inside it out, so their outline is an open edge."""
    xs, ys = np.linspace(x0, x1, n + 1), np.linspace(y0, y1, n + 1)
    gx, gy = np.meshgrid(xs, ys)
    p = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)], axis=1)
    i = np.arange(gx.size).reshape(gy.shape)
    a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, :-1], i[1:, 1:]
    keep = np.ones(a.shape, bool)
    if hole is not None:
        mx, my = (gx[:-1, :-1] + gx[:-1, 1:]) / 2, (gy[:-1, :-1] + gy[1:, :-1]) / 2
        keep = ~((mx > hole[0]) & (mx < hole[1]) & (my > hole[2]) & (my < hole[3]))
    f = np.concatenate([np.stack([a, b, d], -1)[keep], np.stack([a, d, c], -1)[keep]])
    return p, f


def faced_figure(face_z: float, face_hole: bool = False) -> fc.Figure:
    """A body standing to 1.85 (its front at z 0.05 the head's inside), the head's front (z 0.1) a sheet of its own with
    a window cut out round the face, and the face as a piece of its own at FACE_Z under that window, reaching a little
    past it (a Hero face); FACE_HOLE leaves a hole in the face where one looks at the head's inside, 5 cm behind."""
    body = box((-0.2, 0.0, -0.1), (0.2, 1.85, 0.05))
    front = plate(-0.1, 0.1, 1.55, 1.85, 0.1, hole=(-0.05, 0.05, 1.62, 1.78))
    face = plate(-0.056, 0.056, 1.612, 1.788, face_z, n=20, hole=(-0.02, 0.0, 1.66, 1.68) if face_hole else None)
    p, f = join(body, front, face)
    weights = np.zeros((len(p), 2))
    weights[:, 1] = p[:, 1] > 1.56
    weights[:, 0] = 1 - weights[:, 1]
    return fc.Figure(model_of(p, f), {"Neck": np.array([0.0, 1.55, 0.0]), "Head": np.array([0.0, 1.6, 0.0])},
                     ["Neck", "Head"], weights)


def test_a_face_of_its_own_is_found_and_a_figure_without_one_is_not_checked():
    figure = faced_figure(0.099)
    face = fc.face_piece(figure, fc.find_head(figure))
    middle = figure.model.positions[figure.model.faces[face]].mean(axis=1)
    assert face.sum() == 2 * 20 * 20 and np.allclose(middle[:, 2], 0.099)
    p, f = box((-0.2, 0.0, -0.1), (0.2, 1.85, 0.1))                    # head and body one piece, as built
    plain = fc.Figure(model_of(p, f), figure.joints, figure.names, np.c_[p[:, 1] <= 1.56, p[:, 1] > 1.56] * 1.0)
    assert fc.face_piece(plain, fc.find_head(plain)) is None
    assert fc.face_seam(plain, fc.find_head(plain)).status == "info"


def test_a_cut_edge_hanging_over_the_face_fails_and_one_lying_on_it_passes():
    # the Nachtschwinge v19b: the old cheek's cut edge stood up to 2.5 cm in front of its new face, a light line down
    # the cheek and a gap to see into the head from the side (round 28 of the AssetFurnace Support notes)
    hanging = fc.face_seam(faced_figure(0.075), fc.find_head(faced_figure(0.075)))
    assert hanging.status == "fail" and "hangs" in hanging.message
    lying = fc.face_seam(faced_figure(0.099), fc.find_head(faced_figure(0.099)))
    assert lying.status == "pass", lying.message


def test_a_hole_in_the_face_showing_the_head_behind_it_fails():
    # skin_sorcerer_c's jaw patches: where the new face fell into the head, the front showed the old head's inside
    holed = faced_figure(0.099, face_hole=True)
    result = fc.face_seam(holed, fc.find_head(holed))
    assert result.status == "fail" and "hole" in result.message


def lowered(figure: fc.Figure, drop: float) -> fc.Figure:
    """FIGURE with its neck and head joints DROP lower: a rig whose head joint sits at the neck's foot."""
    joints = {name: np.asarray(at, float) - np.array([0.0, drop, 0.0]) for name, at in figure.joints.items()}
    return fc.Figure(figure.model, joints, figure.names, figure.weights)


def test_a_face_far_above_a_low_head_joint_is_found_and_its_seam_checked():
    # base_runeblade and base_summoner (A8 package 1, round 34 of the AssetFurnace Support notes): their rigs' head
    # joint sits 11 and 5 cm under the grafted face, so the face was looked for on the neck and its seam never checked
    figure = lowered(faced_figure(0.099), 0.12)
    joint = fc._joint_head(figure)
    assert joint.chin + 0.55 * joint.size < 1.612                      # the face's middle is looked for under it
    face = fc.face_piece(figure, joint)
    assert face is not None and face.sum() == 2 * 20 * 20
    lying = fc.face_seam(figure, fc.find_head(figure))
    assert lying.status == "pass", lying.message
    hanging = lowered(faced_figure(0.075), 0.12)
    result = fc.face_seam(hanging, fc.find_head(hanging))
    assert result.status == "fail" and "hangs" in result.message


def test_a_hat_of_its_own_over_a_low_head_joint_is_no_face():
    # looking higher up the head for a face must not take a hat built as a piece of its own for one: a face is a sheet
    # facing the front, a hat is not
    p, f = join(box((-0.2, 0.0, -0.1), (0.2, 1.85, 0.1)), box((-0.15, 1.85, -0.15), (0.15, 2.0, 0.15)))
    weights = np.c_[p[:, 1] <= 1.56, p[:, 1] > 1.56] * 1.0
    figure = fc.Figure(model_of(p, f), {"Neck": np.array([0.0, 1.43, 0.0]), "Head": np.array([0.0, 1.48, 0.0])},
                       ["Neck", "Head"], weights)
    assert fc.face_piece(figure, fc.find_head(figure)) is None
    assert fc.face_seam(figure, fc.find_head(figure)).status == "info"


def test_the_head_close_views_are_framed_on_a_face_far_above_a_low_head_joint():
    # base_runeblade and base_summoner (A8, round 34 of the AssetFurnace Support notes): every head close view was
    # framed on the rig's head joint at the neck's foot and showed the neck and collar and the face's lowest 1-4 cm
    figure = lowered(faced_figure(0.099), 0.12)                        # joint 1.48, the face 1.612-1.788
    head = fc.find_head(figure)
    lower, upper = head.centre[1] - head.half, head.centre[1] + head.half
    assert head.chin == pytest.approx(1.612) and head.neck_low == pytest.approx(1.48)
    assert lower <= 1.48 and upper >= 1.612 + 0.7 * 0.176              # from the neck's foot to above the eyes
    front = fc.head_views(figure, head)["front"]
    face = fc.face_piece(figure, head)
    assert face is not None and face.sum() == 2 * 20 * 20
    on_joint = fc.head_views(figure, fc._joint_head(figure))["front"]
    assert face[on_joint.face[on_joint.covered]].mean() == 0           # the joint's frame showed the neck alone ...
    assert face[front.face[front.covered]].mean() > 0.12               # ... this one the face (0.11 m of a 0.28 m view)
    assert fc.face_seam(figure, head).status == "pass"


def test_a_head_joint_that_frames_the_head_keeps_its_frame():
    # the Waechter's joint sits inside its face, darkmage_e's 0.14 of its head under it: their frames stay the joint's
    for figure in (faced_figure(0.099), lowered(faced_figure(0.099), -0.05)):
        joint, neck = figure.joints["Head"], figure.joints["Neck"]
        size = min(1.85 - joint[1], 2.6 * (joint[1] - neck[1]), 0.16 * 1.85)
        head = fc.find_head(figure)
        assert head.low_joint is None and head.chin == joint[1] and head.neck_low == neck[1]
        assert head.size == pytest.approx(size) and head.half == pytest.approx((joint[1] + 0.85 * size - neck[1]) / 2)


def test_the_version_before_on_the_same_low_rig_is_measured_in_the_faces_frame():
    # the in-game base_runeblade v17a has no grafted face of its own: on the same rig it is measured where the new
    # figure's face is, so "worse than the version before" compares the same place
    after = lowered(faced_figure(0.099), 0.12)
    p, f = box((-0.2, 0.0, -0.1), (0.2, 1.85, 0.1))
    before = fc.Figure(model_of(p, f), after.joints, after.names, np.c_[p[:, 1] <= 1.44, p[:, 1] > 1.44] * 1.0)
    assert fc.find_head(before).low_joint is None                       # alone it has nothing to find the face by
    for pair in ((after, before), (before, after)):
        head, was = fc.heads(*pair)
        assert was is head and head.chin == pytest.approx(1.612)
    other = lowered(before, 0.05)                                       # another rig: its own frame
    head, was = fc.heads(after, other)
    assert was.chin == pytest.approx(other.joints["Head"][1]) and head.chin == pytest.approx(1.612)


# --- the shape in the light: lit against unlit (TODO 211) ----------------------------------------------------------

def ball(radius, centre, rings=40, segments=60):
    """A closed UV sphere, faces out, with its own smooth normals."""
    v = [[0.0, radius, 0.0]]
    for i in range(1, rings):
        t = np.pi * i / rings
        for j in range(segments):
            ph = 2 * np.pi * j / segments
            v.append([radius * np.sin(t) * np.sin(ph), radius * np.cos(t), radius * np.sin(t) * np.cos(ph)])
    v.append([0.0, -radius, 0.0])
    f = [[0, 1 + j, 1 + (j + 1) % segments] for j in range(segments)]
    for i in range(rings - 2):
        a, b = 1 + i * segments, 1 + (i + 1) * segments
        for j in range(segments):
            j1 = (j + 1) % segments
            f += [[a + j, b + j, b + j1], [a + j, b + j1, a + j1]]
    last, end = 1 + (rings - 2) * segments, len(v) - 1
    f += [[last + j, end, last + (j + 1) % segments] for j in range(segments)]
    v = np.asarray(v)
    return v + np.asarray(centre), np.asarray(f), v / radius


def lit_figure(tilt_degrees: float = 0.0) -> fc.Figure:
    """A body and a ball head (0.1 round, its middle at 1.65), painted skin, drawn with its smooth normals; TILT turns
    the normals on the chin's front down by that much, as the first Nachtschwinge v19h's coarse chin, pulled back by
    the seam's target, tilted away from the light and drew a dark grey patch the paint did not have (D288)."""
    head_p, head_f, head_n = ball(0.1, (0.0, 1.65, 0.0))
    body_p, body_f = box((-0.2, 0.0, -0.1), (0.2, 1.5, 0.1))
    body_n = np.tile([0.0, 0.0, 1.0], (len(body_p), 1))
    if tilt_degrees:
        chin = (head_p[:, 1] < 1.65 - 0.035) & (head_p[:, 1] > 1.65 - 0.075) & (np.abs(head_p[:, 0]) < 0.03) & \
               (head_p[:, 2] > 0)
        a = np.radians(tilt_degrees)
        turn = np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]])
        head_n = head_n.copy()
        head_n[chin] = head_n[chin] @ turn.T
    p, f = join((head_p, head_f), (body_p, body_f))
    weights = np.zeros((len(p), 2))
    weights[:len(head_p), 1] = 1.0
    weights[len(head_p):, 0] = 1.0
    figure = fc.Figure(model_of(p, f, colour=(225, 185, 155)),
                       {"Neck": np.array([0.0, 1.5, 0.0]), "Head": np.array([0.0, 1.56, 0.0])}, ["Neck", "Head"],
                       weights)
    figure.normals = np.concatenate([head_n, body_n])
    return figure


def test_the_light_finds_a_patch_the_paint_does_not_have_against_the_version_before():
    smooth, tilted = lit_figure(), lit_figure(tilt_degrees=50.0)
    head = fc.find_head(tilted)
    found = fc.light_on_shape(tilted, head, before=smooth)
    assert found.status == "fail" and "darker" in found.message
    assert found.spots and all(view in dict(fc.LIT_VIEWS) for view, _ in found.spots)
    assert fc.light_on_shape(smooth, fc.find_head(smooth), before=smooth).status == "pass"
    alone = fc.light_on_shape(tilted, head)
    assert alone.status in ("info", "look") and alone.value > 0                # without a version before: counted


def temple_figure(hair_on_stripe: bool, turned: bool = True) -> fc.Figure:
    """`lit_figure`'s ball head with a stripe up its front left whose surface turns away from the front-left camera
    by 50 degrees (TURNED), as a temple under a hair lock does; each triangle carries its own corners, so the turn
    stays on the stripe. With HAIR_ON_STRIPE the stripe is painted dark hair, else skin like the rest."""
    head_p, head_f, head_n = ball(0.1, (0.0, 1.65, 0.0), rings=80, segments=120)
    tri = head_p[head_f]
    mid = tri.mean(axis=1)
    stripe = (np.abs(mid[:, 0] + 0.035) < 0.005) & (mid[:, 2] > 0) & (np.abs(mid[:, 1] - 1.66) < 0.03)
    corners = head_n[head_f].copy()
    if turned:
        a = np.radians(50.0)
        turn = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        corners[stripe] = corners[stripe] @ turn.T
    body_p, body_f = box((-0.2, 0.0, -0.1), (0.2, 1.5, 0.1))
    n = len(tri) * 3
    p = np.concatenate([tri.reshape(-1, 3), body_p])
    f = np.concatenate([np.arange(n).reshape(-1, 3), body_f + n])
    part = np.zeros(len(f), np.int64)
    if hair_on_stripe:
        part[:len(tri)][stripe] = 1
    textures = [np.full((4, 4, 3), (225, 185, 155), np.uint8), np.full((4, 4, 3), (25, 22, 30), np.uint8)]
    weights = np.zeros((len(p), 2))
    weights[:n, 1] = 1.0
    weights[n:, 0] = 1.0
    figure = fc.Figure(cc.Model(p, np.full((len(p), 2), 0.5), f, part, textures),
                       {"Neck": np.array([0.0, 1.5, 0.0]), "Head": np.array([0.0, 1.56, 0.0])}, ["Neck", "Head"],
                       weights)
    figure.normals = np.concatenate([corners.reshape(-1, 3), np.tile([0.0, 0.0, 1.0], (len(body_p), 1))])
    return figure


def test_a_repaint_over_an_unchanged_shape_is_no_new_patch_in_the_light():
    """The Arkan-Duellant's game figure (AssetFurnace Support round 33): the game step painted a temple under a hair
    lock its own skin where the approved version had carried the lock's dark, with the same vertices and normals.
    Turned away from the front-left camera, the newly skin-coloured temple lies darker than the skin round it, and the
    check failed it as a new patch: the paint had changed, not the shape, and the light is about the shape."""
    before, after = temple_figure(hair_on_stripe=True), temple_figure(hair_on_stripe=False)
    head = fc.find_head(after)
    alone = fc.light_on_shape(after, head)
    assert alone.value > 0                                                    # the stripe shows in the light
    result = fc.light_on_shape(after, head, before=before)
    assert result.status == "pass", result.message


def test_a_shape_turned_away_under_a_repaint_is_still_a_new_patch():
    """The same repaint over a stripe whose shape turned at the same time (the version before was smooth there):
    the light shows what the version before's shape did not, so it fails."""
    before = temple_figure(hair_on_stripe=True, turned=False)
    after = temple_figure(hair_on_stripe=False)
    result = fc.light_on_shape(after, fc.find_head(after), before=before)
    assert result.status == "fail" and "darker" in result.message, result.message


def test_a_glb_is_drawn_with_its_own_normals_and_smooth_ones_where_it_has_none(tmp_path):
    p, f = box((-0.2, 0.0, -0.1), (0.2, 1.8, 0.1))
    path = tmp_path / "figure.glb"
    path.write_bytes(skinned_glb(p, f, {"Hips": (0, 1.0, 0), "Head": (0, 1.6, 0)}, weight_to=1))
    figure = fc.read_figure(path)
    assert figure.normals.shape == (len(p), 3)
    assert np.allclose(np.linalg.norm(figure.normals, axis=1), 1.0)
    corner = figure.normals[np.argmax(p @ [1.0, 1.0, 1.0])]            # a box's corner: shared by three faces
    assert (corner > 0.01).all()                                       # ... mixed from all three, not one face's


def test_the_head_stage_is_judged_on_the_face_seam_and_the_light_as_the_final_check_is(monkeypatch, tmp_path):
    # the Arkan-Duellant's head builds passed the chain's head check and failed figure_check's face seam (181 and 274
    # see-through pixels beside the face, limit 60) and its light on the shape: one measure for both
    seam = fc.Result("face seam", "fail", 274, "60 px", "274 see-through pixels beside the face")
    light = fc.Result("light on the shape", "pass", 0.0, "1 %", "no new patch")
    monkeypatch.setattr(fc, "read_figure", lambda path: path.name)
    monkeypatch.setattr(fc, "find_head", lambda figure: f"head of {figure}")
    monkeypatch.setattr(fc, "head_views", lambda figure, head, size: {})
    monkeypatch.setattr(fc, "_head_checks", lambda figure, head, views: [])
    monkeypatch.setattr(fc, "against", lambda now, was: [])
    seen = {}
    monkeypatch.setattr(fc, "face_seam", lambda figure, head, size=320: seen.setdefault("seam", (figure, head)) and seam)
    monkeypatch.setattr(fc, "light_on_shape", lambda figure, head, before=None, size=320:
                        seen.setdefault("light", (figure, before)) and light)
    out = fc.stage_against("head", tmp_path / "before.glb", tmp_path / "after.glb")
    assert out == [seam, light]
    assert seen == {"seam": ("after.glb", "head of after.glb"), "light": ("after.glb", "before.glb")}
