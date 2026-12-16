"""Tests for the four repairs of a figure made elsewhere (`image_to_3dlab/figure_tidy.py`).

Each builds a small figure with exactly the fault the running game showed (hard weights between the legs under a long
coat, a glow at a UV island's edge, bones merged away but left in the file) and fails without its repair.
"""

from __future__ import annotations

import io
import itertools

import numpy as np
import pytest
from PIL import Image

from image_to_3dlab import figure_tidy as ft
from image_to_3dlab.glb_turn import build_glb, parse_glb

JOINTS = {"Hips": (0, 1.0, 0), "LeftUpperLeg": (0.1, 0.93, 0), "LeftLowerLeg": (0.12, 0.52, 0),
          "RightUpperLeg": (-0.1, 0.93, 0), "RightLowerLeg": (-0.12, 0.52, 0)}
PARENT = {"Hips": None, "LeftUpperLeg": "Hips", "LeftLowerLeg": "LeftUpperLeg", "RightUpperLeg": "Hips",
          "RightLowerLeg": "RightUpperLeg"}


class Glb:
    """A GLB put together accessor by accessor."""

    def __init__(self):
        self.binary = bytearray()
        self.doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": []}], "nodes": [], "bufferViews": [],
                    "accessors": []}

    def view(self, data: bytes) -> int:
        self.binary += b"\0" * (-len(self.binary) % 4)
        self.doc["bufferViews"].append({"buffer": 0, "byteOffset": len(self.binary), "byteLength": len(data)})
        self.binary += data
        return len(self.doc["bufferViews"]) - 1

    def accessor(self, values, kind: str, dtype: str) -> int:
        values = np.asarray(values, dtype)
        code = {"<f4": 5126, "<u2": 5123, "<u4": 5125, "u1": 5121}[dtype]
        self.doc["accessors"].append({"bufferView": self.view(values.tobytes()), "componentType": code,
                                      "count": len(values), "type": kind})
        return len(self.doc["accessors"]) - 1

    def picture(self, rgb) -> int:
        buffer = io.BytesIO()
        Image.fromarray(np.asarray(rgb, np.uint8)).save(buffer, "PNG")
        self.doc.setdefault("images", []).append({"bufferView": self.view(buffer.getvalue()), "mimeType": "image/png"})
        self.doc.setdefault("textures", []).append({"source": len(self.doc["images"]) - 1})
        return len(self.doc["textures"]) - 1

    def done(self) -> bytes:
        self.doc["buffers"] = [{"byteLength": len(self.binary)}]
        return build_glb(self.doc, bytes(self.binary))


def _tube(centre, radius, low, high, rings=14, around=24, outward=True):
    """Points, normals and triangles of an upright tube."""
    angle = np.linspace(0, 2 * np.pi, around, endpoint=False)
    level = np.linspace(low, high, rings)
    a, h = np.meshgrid(angle, level)
    n = np.stack([np.sin(a), np.zeros_like(a), np.cos(a)], -1).reshape(-1, 3)
    p = n * radius + np.stack([np.full(a.size, centre[0]), h.ravel(), np.full(a.size, centre[1])], -1)
    i = np.arange(rings - 1)[:, None] * around + np.arange(around)
    j = np.arange(rings - 1)[:, None] * around + (np.arange(around) + 1) % around
    f = np.concatenate([np.stack([i, j, j + around], -1).reshape(-1, 3),
                        np.stack([i, j + around, i + around], -1).reshape(-1, 3)])
    return p, n if outward else -n, f if outward else f[:, ::-1]


def _trousers():
    """A closed trouser shape as an auto-rig weights it: an ellipse whose two halves hang wholly on one leg each."""
    p, n, f = _tube((0, 0), 1.0, 0.7, 1.02, rings=24, around=48)
    p = p * [0.2, 1, 0.085]
    p[:, 2] += 0.004 * np.sin(60 * p[:, 0]) * np.cos(70 * p[:, 1])        # crumpled a little, as generated cloth is
    n = n / [0.2, 1, 0.085]
    return p, n / np.linalg.norm(n, axis=1, keepdims=True), f


def figure(coat: bool = True):
    """(glb, points, which points are the coat's inside)."""
    parts = [_trousers()]
    if coat:                                   # the coat's inner face hangs 5 mm in front of the trousers
        p, n, f = _trousers()
        parts.append(((p * [1.05, 1, 1.06]), -n, f[:, ::-1]))
    points = np.concatenate([p for p, _, _ in parts])
    normals = np.concatenate([n for _, n, _ in parts])
    start = np.cumsum([0] + [len(p) for p, _, _ in parts])
    faces = np.concatenate([f + s for (_, _, f), s in zip(parts, start)])
    names = list(JOINTS)
    joints = np.zeros((len(points), 4), int)
    joints[:, 0] = np.where(points[:, 0] >= 0, names.index("LeftUpperLeg"), names.index("RightUpperLeg"))
    weights = np.tile([1.0, 0, 0, 0], (len(points), 1))
    g = Glb()
    prim = {"attributes": {"POSITION": g.accessor(points, "VEC3", "<f4"), "NORMAL": g.accessor(normals, "VEC3", "<f4"),
                           "JOINTS_0": g.accessor(joints, "VEC4", "<u2"),
                           "WEIGHTS_0": g.accessor(weights, "VEC4", "<f4")},
            "indices": g.accessor(faces.reshape(-1, 1), "SCALAR", "<u4")}
    inverse = np.tile(np.eye(4), (len(names), 1, 1))
    inverse[:, :3, 3] = -np.array([JOINTS[k] for k in names])
    g.doc["nodes"] = [{"name": k, "children": [names.index(c) for c in names if PARENT[c] == k]} for k in names]
    for node in g.doc["nodes"]:
        if not node["children"]:
            del node["children"]
    g.doc["nodes"].append({"name": "body", "mesh": 0, "skin": 0})
    g.doc["scenes"][0]["nodes"] = [0, len(names)]
    g.doc["meshes"] = [{"primitives": [prim]}]
    g.doc["skins"] = [{"joints": list(range(len(names))), "skeleton": 0,
                       "inverseBindMatrices": g.accessor(inverse.transpose(0, 2, 1).reshape(-1, 16), "MAT4", "<f4")}]
    inner = np.arange(len(points)) >= start[1]
    return g.done(), points, inner


def _skin(glb):
    doc, binary = parse_glb(glb)
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    j, w = (ft.read_accessor(doc, binary, attrs[k]) for k in ("JOINTS_0", "WEIGHTS_0"))
    names = [doc["nodes"][i]["name"] for i in doc["skins"][0]["joints"]]
    dense = np.zeros((len(j), len(names)))
    for k in range(4):
        np.add.at(dense, (np.arange(len(j)), j[:, k].astype(int)), w[:, k])
    return names, dense


ARM = ["Hips", "Spine", "Chest", "Shoulder", "UpperArm", "LowerArm", "Hand", "UpperLeg"]
APART = ft._hops({**{b: a for a, b in itertools.pairwise(ARM[:7])}, "Hips": None, "UpperLeg": "Hips"}, ARM)


def _sleeve():
    """A closed strip of skin from the chest down the arm to the fist, each ring on its bone, and its triangles."""
    _, _, f = _tube((0, 0), 1.0, 0.0, 1.0, rings=28, around=12)
    bone = np.clip(np.arange(28) // 5 + 1, 1, 6)                           # Spine .. Hand, the fist has three rings
    weights = np.zeros((28 * 12, len(ARM)))
    weights[np.arange(28 * 12), np.repeat(bone, 12)] = 1.0
    return f, weights, np.repeat(np.arange(28), 12), np.tile(np.arange(12), 28)


def test_a_patch_of_the_fist_on_the_leg_comes_back_to_the_hand():
    # the Iron Monk (D381): a fist beside the thigh, its back on the leg's bone: the raised arm drew spikes to the hip
    f, good, ring, at = _sleeve()
    bad, patch = good.copy(), (ring == 26) & (at < 4)
    bad[patch] = np.eye(len(ARM))[ARM.index("UpperLeg")]
    beside = ((ring == 26) & (at == 4)) | ((ring == 22) & (at == 9))        # at the patch, and up on the forearm
    bad[beside] = 0.7 * good[beside] + 0.3 * np.eye(len(ARM))[ARM.index("UpperLeg")]
    out, found = ft.home_weights(f, bad, APART)
    assert np.allclose(out, good, atol=1e-6)
    assert found["patches"] == 1 and found["points"] == patch.sum() and found["rinsed"] == 2
    assert found["torn_edges_before"] > 0 and found["torn_edges"] == 0


def test_limbs_that_grew_together_are_counted_and_left_alone():
    # the fist's last ring grown onto the spine's first: one surface through the arm, so no patch is a stray
    f, good, ring, _ = _sleeve()
    last, start = np.flatnonzero(ring == 27), np.flatnonzero(ring == 0)
    f = np.concatenate([f, np.stack([last, np.roll(last, 1), start], -1)])
    out, found = ft.home_weights(f, good, APART)
    assert np.allclose(out, good) and found["patches"] == 0 and found["torn_edges"] > 0


def test_a_patch_on_a_near_bone_is_a_blend_and_stays():
    f, good, ring, at = _sleeve()
    mixed, patch = good.copy(), (ring >= 25) & (ring < 27) & (at < 4)
    mixed[patch] = np.eye(len(ARM))[ARM.index("UpperArm")]
    out, found = ft.home_weights(f, mixed, APART)
    assert np.allclose(out, mixed) and found["torn_edges_before"] == found["rinsed"] == 0


def test_a_claw_tip_with_a_share_of_the_thigh_lets_it_go_and_a_cape_keeps_its_blend():
    # the Demon Fist (D381): one claw tip with 30 % of the thigh's bone drew a line across the picture
    f, good, ring, at = _sleeve()
    leg = np.eye(len(ARM))[ARM.index("UpperLeg")]
    claw, tip = good.copy(), (ring == 27) & (at == 3)
    claw[tip] = 0.7 * good[tip] + 0.3 * leg
    out, found = ft.home_weights(f, claw, APART)
    assert np.allclose(out, good, atol=1e-6) and found["rinsed"] == 1 and found["patches"] == 0
    cape = good.copy()                                                     # the hand's skin runs on into the leg's
    cape[ring == 25], cape[ring == 26] = 0.6 * good[25 * 12] + 0.4 * leg, 0.4 * good[25 * 12] + 0.6 * leg
    cape[ring == 27] = leg
    loop = np.concatenate([f, np.stack([np.flatnonzero(ring == 27), np.roll(np.flatnonzero(ring == 27), 1),
                                        np.flatnonzero(ring == 0)], -1)])
    kept, _ = ft.home_weights(loop, np.where((ring >= 25)[:, None], cape, good), APART)
    assert np.allclose(kept[ring == 25], cape[ring == 25], atol=1e-6)


def test_the_repair_writes_the_weights_back_into_the_file():
    glb, points, _ = figure(coat=False)
    doc, binary = parse_glb(glb)
    doc["nodes"][4]["children"] = [6]                                      # a chain long enough below the right knee
    doc["nodes"] += [{"name": "RightFoot", "children": [7]}, {"name": "RightToes"}]
    doc["skins"][0]["joints"] += [6, 7]
    g = Glb()
    g.doc, g.binary = doc, bytearray(binary)
    inverse = np.tile(np.eye(4), (7, 1, 1))
    doc["skins"][0]["inverseBindMatrices"] = g.accessor(inverse.transpose(0, 2, 1).reshape(-1, 16), "MAT4", "<f4")
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    joints = ft.read_accessor(doc, g.binary, attrs["JOINTS_0"])
    patch = (points[:, 0] > 0.12) & (np.abs(points[:, 1] - 0.86) < 0.04)
    joints[patch, 0] = 6
    ft.write_accessor(doc, g.binary, attrs["JOINTS_0"], joints)
    out, report = ft.bring_strays_home(g.done())
    names, weights = _skin(out)
    assert patch.any() and report["changed"] == patch.sum() and report["torn_edges"] == 0
    assert np.allclose(weights[patch][:, names.index("LeftUpperLeg")], 1, atol=1e-5)
    assert ft.bring_strays_home(out)[0] == out


def test_the_legs_inner_surface_goes_over_into_the_hips():
    glb, points, inner = figure()
    out, report = ft.soften_between_legs(glb)
    names, weights = _skin(out)
    assert np.allclose(weights.sum(1), 1, atol=1e-5)
    crotch = ~inner & (np.abs(points[:, 0]) < 0.02) & (np.abs(points[:, 1] - 0.9) < 0.04)
    assert crotch.any() and weights[crotch, names.index("Hips")].min() > 0.15
    both = weights[crotch][:, [names.index("LeftUpperLeg"), names.index("RightUpperLeg")]]
    assert np.abs(both[:, 0] - both[:, 1]).max() < 0.7                     # was 1: all of it on one leg
    (part,) = report["parts"]
    assert part["kept"] in ("blend 1", "blend 0.5") and part["folds_after"] < 0.8 * part["folds_before"]


def test_a_coats_inner_face_is_not_dragged_along():
    glb, _, inner = figure()
    before, after = _skin(glb)[1], _skin(ft.soften_between_legs(glb)[0])[1]
    assert np.array_equal(before[inner], after[inner])
    assert not np.array_equal(before[~inner], after[~inner])


def test_a_blend_that_folds_more_is_not_kept(monkeypatch):
    monkeypatch.setattr(ft, "folds", lambda points, faces, where: 1.0)
    glb, _, _ = figure()
    out, report = ft.soften_between_legs(glb)
    assert out == glb and report["changed"] == 0 and report["why"] == "no try folds less"


def test_a_figure_without_legs_comes_back_as_it_was():
    g = Glb()
    g.doc["nodes"] = [{"name": "rock"}]
    glb = g.done()
    assert ft.soften_between_legs(glb) == (glb, {"changed": 0, "why": "no skeleton"})


# --- the glow map ---

def _square(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float) / 64, np.array([[0, 1, 2], [0, 2, 3]])


def test_a_glow_at_an_islands_edge_fades_before_the_dark_island_beside_it():
    (a, fa), (b, fb) = _square(4, 4, 30, 60), _square(32, 4, 60, 60)      # two texels apart
    islands = ft.uv_islands(np.concatenate([a, b]), np.concatenate([fa, fb + 4]), 64)
    assert set(np.unique(islands)) == {0, 1, 2}
    glow = np.zeros((64, 64, 3))
    glow[20:40, 22:33] = 1.0                                              # runs up to the edge and over the gap
    glow[islands == 2] = 0.0
    spill = ft.halo_spill(glow, islands, 4)
    out, numbers = ft.faded_glow(glow, islands, 4)
    assert spill > 0.05 and ft.halo_spill(out, islands, 4) == 0
    assert out[30, 24].max() == 1.0                                       # away from the edge it stays
    assert out[:, 31].max() == 0 and numbers["faded_texels"] > 0          # the space between is dark


def test_a_line_that_goes_on_in_the_next_island_keeps_its_light():
    (a, fa), (b, fb) = _square(4, 4, 30, 60), _square(32, 4, 60, 60)
    islands = ft.uv_islands(np.concatenate([a, b]), np.concatenate([fa, fb + 4]), 64)
    glow = np.where(islands[..., None] > 0, 1.0, 0.0) * np.ones(3)
    out, numbers = ft.faded_glow(glow, islands, 4)
    assert numbers["faded_texels"] == 0 and numbers["light_kept"] == 1.0
    assert np.array_equal(out[islands > 0], glow[islands > 0])


def glowing(size: int = 64) -> bytes:
    (a, fa), (b, fb) = _square(4, 4, 30, 60), _square(32, 4, 60, 60)
    uv, faces = np.concatenate([a, b]), np.concatenate([fa, fb + 4])
    g = Glb()
    prim = {"attributes": {"POSITION": g.accessor(np.c_[uv, np.zeros(len(uv))], "VEC3", "<f4"),
                           "TEXCOORD_0": g.accessor(uv, "VEC2", "<f4")},
            "indices": g.accessor(faces.reshape(-1, 1), "SCALAR", "<u2"), "material": 0}
    paint = np.full((size, size, 3), 90)
    light = np.zeros((size, size, 3))
    light[20:40, 22:31] = 255
    g.doc["materials"] = [{"pbrMetallicRoughness": {"baseColorTexture": {"index": g.picture(paint)}},
                           "emissiveTexture": {"index": g.picture(light)}}]
    g.doc["meshes"] = [{"primitives": [prim]}]
    g.doc["nodes"] = [{"mesh": 0, "name": "body"}]
    g.doc["scenes"][0]["nodes"] = [0]
    return g.done()


def test_the_glow_map_in_the_file_is_the_one_that_changes():
    glb = glowing()
    out, numbers = ft.glow_gap(glb, gap=64)                               # 4 texels on a 64 map
    assert numbers["gap_texels"] == 4 and numbers["spill_before"] > 0 == numbers["spill_after"]
    old, new = parse_glb(glb), parse_glb(out)
    pictures = [[d["bufferViews"][i["bufferView"]] for i in d["images"]] for d, _ in (old, new)]
    paint = [b[v["byteOffset"]:v["byteOffset"] + v["byteLength"]] for (_, b), (v, _) in zip((old, new), pictures)]
    assert paint[0] == paint[1]
    assert ft.glow_gap(figure()[0])[1] == {"why": "no glow map"}


# --- unused data ---

def with_leftovers() -> bytes:
    """`glowing` after an edit: a merged bone's node, an old accessor and the picture that was swapped out."""
    doc, binary = parse_glb(glowing())
    g = Glb()
    g.doc, g.binary = doc, bytearray(binary)
    g.doc["nodes"].insert(0, {"name": "LeftIndexTip"})
    g.doc["scenes"][0]["nodes"] = [1]
    g.accessor(np.zeros((500, 4)), "VEC4", "<f4")
    g.view(b"\1" * 9000)
    return g.done()


def test_what_nothing_refers_to_leaves_the_file():
    glb = with_leftovers()
    out, report = ft.drop_unused(glb)
    assert report["dropped"] == {"nodes": 1, "accessors": 1, "bufferViews": 2}
    assert len(glb) - len(out) > 17000
    doc, binary = parse_glb(out)
    assert [n["name"] for n in doc["nodes"]] == ["body"] and doc["scenes"][0]["nodes"] == [0]
    clean, data = parse_glb(glowing())
    for key in ("POSITION", "TEXCOORD_0"):
        assert np.array_equal(ft.read_accessor(doc, binary, doc["meshes"][0]["primitives"][0]["attributes"][key]),
                              ft.read_accessor(clean, data, clean["meshes"][0]["primitives"][0]["attributes"][key]))
    assert doc["materials"] == clean["materials"] and len(doc["images"]) == 2
    assert ft.drop_unused(out) == (out, {"dropped": {}, "bytes_before": len(out), "bytes_after": len(out)})


def test_a_skins_joints_and_a_clip_stay_whole():
    glb, _, _ = figure()
    doc, binary = parse_glb(glb)
    g = Glb()
    g.doc, g.binary = doc, bytearray(binary)
    time, turn = g.accessor([[0.0], [1.0]], "SCALAR", "<f4"), g.accessor(np.eye(4)[[3, 3]], "VEC4", "<f4")
    g.doc["nodes"] = [{"name": "gone"}] + [
        {**n, **({"children": [c + 1 for c in n["children"]]} if "children" in n else {})} for n in g.doc["nodes"]]
    g.doc["scenes"][0]["nodes"] = [1, 6]
    g.doc["skins"][0] |= {"joints": [1, 2, 3, 4, 5], "skeleton": 1}
    g.doc["animations"] = [{"samplers": [{"input": time, "output": turn}] * 2,
                            "channels": [{"sampler": 0, "target": {"node": 0, "path": "rotation"}},
                                         {"sampler": 1, "target": {"node": 3, "path": "rotation"}}]}]
    out, report = ft.drop_unused(g.done())
    new, _ = parse_glb(out)
    assert report["dropped"]["nodes"] == 1
    assert [new["nodes"][j]["name"] for j in new["skins"][0]["joints"]] == list(JOINTS)
    (clip,) = new["animations"]
    assert len(clip["channels"]) == len(clip["samplers"]) == 1
    assert new["nodes"][clip["channels"][0]["target"]["node"]]["name"] == "LeftLowerLeg"
    assert np.array_equal(_skin(out)[1], _skin(glb)[1])


@pytest.mark.parametrize("extension", ["KHR_draco_mesh_compression", "KHR_materials_variants"])
def test_a_file_with_references_it_cannot_follow_is_left_alone(extension):
    doc, binary = parse_glb(with_leftovers())
    glb = build_glb({**doc, "extensionsUsed": [extension]}, binary)
    out, report = ft.drop_unused(glb)
    assert out == glb and extension in report["why"]


def test_tidy_runs_all_four():
    out, report = ft.tidy(figure()[0])
    assert report["between_legs"]["changed"] > 0 and report["glow_gap"] == {"why": "no glow map"}
    assert set(report) == {"strays", "between_legs", "glow_gap", "unused"} and parse_glb(out)[0]["skins"]
