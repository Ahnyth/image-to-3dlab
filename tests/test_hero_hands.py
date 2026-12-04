"""Hero hands: finding the wrist, cutting it straight, putting a built hand on and stitching it, counting fingers.

The shapes here are small synthetic stand-ins for what the Revolverheld's rig, mittens and built hands showed
(2026-11-22): an arm whose narrowest section lies between a cuff and the palm, a built hand that is two skins
joined only at its cuff's open top, a drawing whose fingers have to be counted. The graft's claim is tested as a
mesh property: after the stitch, every edge is shared by exactly two faces, so there is no gap and no overlap.
"""
from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from image_to_3dlab import hero_hands as hh

# --- shapes -------------------------------------------------------------------------------------------------


def turned(profile, ring=24, squash=(1.0, 1.0)):
    """A closed surface of revolution round the y axis: PROFILE is (y, radius) from the top down, the last
    radius 0 (a tip). Squash scales x and z (a flat hand). Faces face out."""
    rings = []
    for y, r in profile:
        a = np.linspace(0, 2 * np.pi, ring, endpoint=False)
        rings.append(np.stack([r * np.cos(a) * squash[0], np.full(ring, y), r * np.sin(a) * squash[1]], 1))
    vertices = [np.array([[0.0, profile[0][0], 0.0]])]          # top cap's centre
    faces = []
    for k, points in enumerate(rings[:-1]):
        vertices.append(points)
    tip = len(rings) - 1
    base = 1
    for j in range(ring):                                        # the top cap
        faces.append([0, base + (j + 1) % ring, base + j])
    for k in range(tip - 1):
        a0, b0 = base + k * ring, base + (k + 1) * ring
        for j in range(ring):
            j1 = (j + 1) % ring
            faces += [[a0 + j, a0 + j1, b0 + j], [a0 + j1, b0 + j1, b0 + j]]
    vertices.append(np.array([[0.0, profile[-1][0], 0.0]]))
    last, end = base + (tip - 1) * ring, sum(len(v) for v in vertices) - 1
    for j in range(ring):
        faces.append([last + j, last + (j + 1) % ring, end])
    return np.concatenate(vertices), np.array(faces)


def closed_edges(vertices, faces):
    """(edges used by other than two faces, directed edges used twice) of a mesh welded by position."""
    group = hh.weld_groups(vertices)
    f = group[np.asarray(faces)]
    directed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    directed = directed[directed[:, 0] != directed[:, 1]]
    _, counts = np.unique(np.sort(directed, 1), axis=0, return_counts=True)
    _, same = np.unique(directed, axis=0, return_counts=True)
    return int((counts != 2).sum()), int((same > 1).sum())


# Top down: forearm, a wider cuff, the wrist (narrowest), the palm, the fingers' taper to a tip.
ARM = [(0.30, 0.030), (0.20, 0.030), (0.15, 0.030), (0.149, 0.040), (0.10, 0.040), (0.099, 0.022),
       (0.08, 0.022), (0.06, 0.030), (0.02, 0.028), (-0.02, 0.012), (-0.05, 0.0)]
# A built hand, ten times the size, fingers down: cuff, wrist, palm, tip.
HAND = [(0.50, 0.20), (0.30, 0.20), (0.299, 0.12), (0.25, 0.12), (0.10, 0.16), (-0.10, 0.12), (-0.40, 0.0)]


def figure_arm(x=-0.2):
    """A right arm hanging straight down at X, its hand flat (palm to the body), as the figure's part with one-hot
    weights: joint 1 the forearm (above the rig's wrist joint at y 0.12), joint 2 the hand."""
    v, f = turned(ARM)
    hand = v[:, 1] < 0.12
    v[hand, 0] *= 0.6                                         # the old mitten is flat: its thin side faces x
    v[:, 0] += x
    dense = np.zeros((len(v), 3))
    dense[np.arange(len(v)), np.where(hand, 2, 1)] = 1.0
    uvs = np.stack([v[:, 0], v[:, 1]], 1)
    return {"positions": v, "faces": f, "uvs": uvs, "dense": dense}


def built_hand(double=True):
    """A built hand in Pixal3D's frame (fingers down, back of the hand to +Z, flat in Z). DOUBLE adds the second
    skin Pixal3D makes, 2 % inside, joined to the outer one only at the cuff's open top."""
    v, f = turned(HAND, squash=(1.0, 0.5))
    if not double:
        return {"positions": v, "faces": f, "uvs": v[:, :2].copy()}
    inner_v, inner_f = turned([(y, r) for y, r in HAND[:-1]] + [(-0.39, 0.0)], squash=(0.98, 0.49))
    ring = 24
    outer_top, inner_top = 1, len(v) + 1
    keep = np.flatnonzero((f != 0).all(axis=1))               # open both tops: drop their caps ...
    inner_keep = np.flatnonzero((inner_f != 0).all(axis=1))
    faces = [f[keep], inner_f[inner_keep][:, ::-1] + len(v)]  # ... the inner skin faces inward ...
    for j in range(ring):                                     # ... and join them at the rim
        a, b = outer_top + j, outer_top + (j + 1) % ring
        c, d = inner_top + j, inner_top + (j + 1) % ring
        faces.append(np.array([[a, c, b], [b, c, d]]))
    v = np.concatenate([v, inner_v])
    return {"positions": v, "faces": np.concatenate(faces), "uvs": v[:, :2].copy()}


def touching_walls(profile, touch, shrink=0.9, squash=(1.0, 0.5), ring=24):
    """Pixal3D's double wall, as the Waechter's gauntlet build has it: an inner skin SHRINK times the outer one,
    facing inward, joined to the outer at the open top. Between the heights TOUCH (high, low) its side at angle 0
    lies on the outer skin, so the two walls share a line there and a section's walk can run round both in one go
    (their turns cancel). PROFILE is (y, radius) from the top down, the last radius 0 (a tip)."""
    def rings(scale, shifted):
        out = []
        for y, r in profile[:-1]:
            a = np.linspace(0, 2 * np.pi, ring, endpoint=False)
            x0 = (1 - scale) * r * squash[0] if shifted and touch[1] <= y <= touch[0] else 0.0
            out.append(np.stack([x0 + scale * r * np.cos(a) * squash[0], np.full(ring, y),
                                 scale * r * np.sin(a) * squash[1]], 1))
        return out

    outer, inner = rings(1.0, False), rings(shrink, True)
    n = len(outer)
    tip_y = profile[-1][0]
    v = np.concatenate([*outer, *inner, [[0.0, tip_y, 0.0]], [[0.0, tip_y + 0.01, 0.0]]])
    o, i = 0, n * ring                                       # first ids of the outer and inner rings
    tip_o, tip_i = 2 * n * ring, 2 * n * ring + 1
    faces = []
    for k in range(n - 1):
        for j in range(ring):
            j1 = (j + 1) % ring
            a, b, c, d = o + k * ring + j, o + k * ring + j1, o + (k + 1) * ring + j, o + (k + 1) * ring + j1
            faces += [[a, b, c], [b, d, c]]
            a, b, c, d = i + k * ring + j, i + k * ring + j1, i + (k + 1) * ring + j, i + (k + 1) * ring + j1
            faces += [[a, c, b], [b, c, d]]                  # the inner skin faces inward
    for j in range(ring):
        j1 = (j + 1) % ring
        faces.append([o + (n - 1) * ring + j, o + (n - 1) * ring + j1, tip_o])
        faces.append([i + (n - 1) * ring + j1, i + (n - 1) * ring + j, tip_i])
        a, b, c, d = o + j, o + j1, i + j, i + j1             # the open top joins the two skins
        faces += [[a, c, b], [b, c, d]]
    return {"positions": v, "faces": np.array(faces), "uvs": v[:, :2].copy()}


# --- mesh pieces --------------------------------------------------------------------------------------------

def test_weld_groups_joins_vertices_at_one_place():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0], [1, 1e-9, 0]], float)
    g = hh.weld_groups(v)
    assert g[0] == g[2] and g[1] == g[3] and g[0] != g[1]


def test_chain_loops_walks_closed_loops_and_keeps_open_chains():
    loops = hh.chain_loops([[0, 1], [1, 2], [2, 0], [5, 6], [6, 7], [7, 5], [10, 11], [11, 12]])
    as_sets = sorted(sorted(loop.tolist()) for loop in loops)
    assert as_sets == [[0, 1, 2], [5, 6, 7], [10, 11, 12]]
    open_chain = next(loop for loop in loops if 10 in loop)
    assert open_chain.tolist() == [10, 11, 12]                # walked from its free end


def test_section_of_a_turned_tube_is_one_circle():
    v, f = turned(ARM, ring=48)
    points, faces, _ = hh.weld(v, f)
    loops = hh.section_loops(points, faces, [0, 0.25, 0], [0, -1, 0])
    assert len(loops) == 1
    assert hh.loop_area(loops[0], [0, 1, 0]) == pytest.approx(np.pi * 0.030 ** 2, rel=0.01)


def test_clip_splits_triangles_on_the_plane_and_mixes_the_uvs():
    v, f = turned(ARM)
    uvs = np.stack([v[:, 1], v[:, 0]], 1)                     # u = height: linear, so a cut keeps it exact
    out_v, out_f, (out_uv,), rim = hh.clip(v, f, [0, 0.0, 0], [0, -1, 0], attributes=(uvs,))
    used = np.unique(out_f)
    assert (out_v[used, 1] >= -1e-12).all()                   # nothing below the plane kept
    on_plane = np.unique(rim)
    assert np.allclose(out_v[on_plane, 1], 0.0) and np.allclose(out_uv[on_plane, 0], 0.0)
    loops = hh.chain_loops(rim)
    assert len(loops) == 1 and len(loops[0]) == 48            # one rim, a point per crossed edge (sides, diagonals)


def test_clip_keeps_faces_it_may_not_cut():
    v, f = turned(ARM)
    middle = v[f].mean(axis=1)
    cuttable = middle[:, 0] < 0                               # only the arm's -x half may be cut
    out_v, out_f, _, _ = hh.clip(v, f, [0, 0.0, 0], [0, -1, 0], cuttable)
    kept_below = out_v[out_f].mean(axis=1)
    assert (kept_below[:, 1] < 0).any() and (kept_below[kept_below[:, 1] < -1e-9, 0] > 0).all()


def test_a_uv_seam_across_the_cut_still_gives_one_rim():
    v, f = turned(ARM)
    # split every vertex at x > 0 into its own copy for the faces on the +z side: a seam along the ring
    seam = (v[:, 0] > 0) & (np.abs(v[:, 2]) < 1e-9)
    copies = np.flatnonzero(seam)
    v2 = np.concatenate([v, v[copies]])
    lookup = np.arange(len(v))
    lookup[copies] = len(v) + np.arange(len(copies))
    f2 = f.copy()
    upper = v[f].mean(axis=1)[:, 2] > 0
    f2[upper] = lookup[f[upper]]
    out_v, _, _, rim = hh.clip(v2, f2, [0, 0.0, 0], [0, -1, 0])
    ids, loop = hh.rim_loop(out_v, rim, [0, 1, 0], [0, 0, 0])
    assert len(ids) == 48 and hh.loop_area(loop, [0, 1, 0]) > 0      # as without the seam: one welded rim


def test_outer_wall_drops_the_second_skin_once_cut_below_its_rim():
    hand = built_hand()
    axis = np.array([0.0, -1.0, 0.0])
    part, rim = hh.cut_part(hand, [0, 0.2, 0], -axis)        # keep the fingers' side
    keep = hh.outer_wall(part["positions"], part["faces"], rim, axis)
    single, _ = hh.cut_part(built_hand(double=False), [0, 0.2, 0], -axis)
    assert keep.sum() == len(single["faces"])                # exactly the outer skin's faces ...
    kept = part["positions"][np.unique(part["faces"][keep])]
    assert np.isclose(np.abs(kept[:, 0]).max(), np.abs(single["positions"][:, 0]).max())   # ... not the inner


# --- the wrist ----------------------------------------------------------------------------------------------

def test_seam_index_skips_a_gap_between_fingers():
    # arm -> cuff -> wrist -> palm -> fingers (several pieces) with a deep gap two sections wide -> tip
    areas = [3.0, 3.0, 5.0, 5.0, 2.0, 2.0, 2.2, 3.0, 3.2, 1.0, 1.0, 0.7, 0.7, 1.0, 1.0, 0.4, 0.1]
    counts = [1] * 9 + [4] * 8
    assert hh.seam_index(areas, counts) in (4, 5)
    assert hh.seam_index(areas) in (11, 12)                # without the pieces, the gap would pass for a wrist


def test_seam_index_takes_the_wrist_below_the_cuff_not_the_sleeve_above_it():
    # a drawn hand with a long sleeve (the Revolverheld's seed-4 drawing): sleeve narrowing to a valley, a cuff,
    # the wrist, the palm. By area the sleeve's valley is the deeper one; the wrist is the one above the hand.
    areas = [0.136, 0.131, 0.124, 0.117, 0.111, 0.1085, 0.1085, 0.110, 0.122, 0.140, 0.140, 0.137,
             0.102, 0.082, 0.065, 0.070, 0.078, 0.085, 0.090, 0.087, 0.078, 0.06, 0.04, 0.02]
    counts = [1] * 21 + [5, 5, 4]
    assert hh.seam_index(areas, counts) in (14, 15)


def test_pieces_counts_outlines_side_by_side_not_one_inside_another_nor_specks():
    def ring(cx, r, n=16):
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return np.stack([cx + r * np.cos(a), np.zeros(n), r * np.sin(a)], 1)

    axis = [0, 1, 0]
    assert hh.pieces([ring(0, 1.0), ring(0, 0.98)], axis) == 1          # a double wall: one piece
    assert hh.pieces([ring(-3, 0.5), ring(-1, 0.5), ring(1, 0.5), ring(3, 0.5)], axis) == 4   # four fingers
    assert hh.pieces([ring(0, 1.0), ring(2.5, 0.01)], axis) == 1        # a speck beside the wrist


def shuffled(part, seed):
    """PART with its faces in another order: where two walls share a line, the order decides whether a section's
    walk switches walls there, as it does in a real build."""
    order = np.random.default_rng(seed).permutation(len(part["faces"]))
    return {**part, "faces": part["faces"][order]}


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_a_sections_area_is_what_its_outer_wall_encloses_however_the_walls_touch(seed):
    # the Waechter's gauntlet build: where its two walls touch, one walk ran round both and their areas cancelled
    # (0.009 where the outline enclosed about 0.05), elsewhere the inner wall's area was added; the wrist was taken
    # at such a false valley, on the knuckle plate
    tube = shuffled(touching_walls([(0.3, 0.1), (0.2, 0.1), (0.1, 0.1), (0.0, 0.1), (-0.1, 0.0)], touch=(0.3, 0.0),
                                   squash=(1.0, 1.0), ring=48), seed)
    points, faces, _ = hh.weld(tube["positions"], tube["faces"])
    areas, counts = hh.profile(points, faces, [0, 0.3, 0], [0, -1, 0], np.linspace(0.05, 0.25, 5))
    assert np.allclose(areas, np.pi * 0.1 ** 2, rtol=0.05), areas
    assert counts.tolist() == [1] * 5


def arc(mask, centre, radius, start, end, thickness=3):
    """A thin open shell's section drawn into MASK: a circle's arc from START to END degrees."""
    import cv2

    cv2.ellipse(mask, centre, (radius, radius), 0, start, end, 1, thickness)
    return mask


def test_a_lip_hanging_round_the_wrist_is_not_a_piece_of_its_own():
    # the Waechter's build: the cuff's lip hangs round the wrist, open on one side; it took the wrist's section to
    # two pieces, and the one-piece rule skipped the real wrist
    import cv2

    mask = np.zeros((200, 200), np.uint8)
    cv2.circle(mask, (100, 100), 40, 1, -1)
    arc(mask, (100, 100), 60, 30, 330)
    found = hh.mask_pieces(mask.astype(bool))
    assert len(found["areas"]) == 1 and found["areas"][0] == pytest.approx(np.pi * 40 ** 2, rel=0.05)
    assert not found["hollow"].any()


def test_a_shell_open_toward_a_hollow_counts_as_what_it_encloses():
    # the Waechter's build: its knuckle plate is a shell open toward an empty palm; filled from outside it read a
    # tenth of the hand's width, and the wrist was taken there
    mask = arc(np.zeros((200, 200), np.uint8), (100, 100), 60, 30, 330)
    found = hh.mask_pieces(mask.astype(bool))
    assert len(found["areas"]) == 1 and found["areas"][0] > 0.8 * np.pi * 60 ** 2
    assert found["hollow"].tolist() == [True]


def c_shell(y_top, y_bottom, radius, thickness=0.01, gap_deg=80, steps=24):
    """A closed shell whose sections are a C: a palm built as a plate round an empty inside, open on one side."""
    a = np.radians(np.linspace(gap_deg / 2, 360 - gap_deg / 2, steps))
    ring = np.concatenate([np.stack([radius * np.cos(a), radius * np.sin(a)], 1),
                           np.stack([(radius - thickness) * np.cos(a[::-1]), (radius - thickness) * np.sin(a[::-1])],
                                    1)])
    n = len(ring)
    top = np.stack([ring[:, 0], np.full(n, y_top), ring[:, 1]], 1)
    bottom = np.stack([ring[:, 0], np.full(n, y_bottom), ring[:, 1]], 1)
    faces = []
    for j in range(n):                                       # the walls, facing out of the C's outline
        j1 = (j + 1) % n
        faces += [[j, n + j, j1], [j1, n + j, n + j1]]
    for j in range(steps - 1):                               # the ends, as a strip between the two arcs
        o0, o1, i0, i1 = j, j + 1, n - 1 - j, n - 2 - j
        faces += [[o0, o1, i0], [o1, i1, i0], [n + o0, n + i0, n + o1], [n + o1, n + i0, n + i1]]
    return np.concatenate([top, bottom]), np.array(faces)


def hand_with_palm(hollow):
    """A built hand fingers down: a cuff and a wrist turned in one piece, a palm (HOLLOW: a C-shaped shell round an
    empty inside, as the Waechter's gauntlet build had it; else solid) and four fingers."""
    import trimesh

    v, f = turned([(0.50, 0.20), (0.30, 0.20), (0.299, 0.12), (0.17, 0.12), (0.169, 0.0)], ring=48)
    parts = [trimesh.Trimesh(v, f, process=False)]
    if hollow:
        parts.append(trimesh.Trimesh(*c_shell(0.16, -0.10, 0.16), process=False))
    else:
        parts.append(trimesh.creation.cylinder(0.16, 0.26, sections=48,
                                               transform=trimesh.transformations.rotation_matrix(np.pi / 2,
                                                                                                 (1, 0, 0))))
        parts[-1].apply_translation((0, 0.03, 0))
    for x in (-0.12, -0.04, 0.04, 0.12):
        parts.append(trimesh.creation.box((0.06, 0.28, 0.06),
                                          trimesh.transformations.translation_matrix((x, -0.25, 0))))
    hand = trimesh.util.concatenate(parts)
    return np.asarray(hand.vertices), np.asarray(hand.faces)


def test_a_lip_beside_the_cut_or_a_fingertip_cap_is_not_a_hollow_palm():
    # the Waechter's second gauntlet build (drawing 3, seed 7) was turned away at 10 %: its open shells were a thin
    # strip of the cuff's lip beside the solid hand at the cut, and a fingertip's cap; its palm is solid
    import trimesh

    v, f = hand_with_palm(False)
    lip_v, lip_f = c_shell(0.16, 0.10, 0.20, gap_deg=300)                     # a 60 degree strip beside the palm
    cap_v, cap_f = c_shell(-0.39, -0.41, 0.03, thickness=0.004)               # a fingertip's open cap
    cap_v[:, 0] += 0.12
    hand = trimesh.util.concatenate([trimesh.Trimesh(v, f, process=False),
                                     trimesh.Trimesh(lip_v, lip_f, process=False),
                                     trimesh.Trimesh(cap_v, cap_f, process=False)])
    own = hh.hand_wrist(np.asarray(hand.vertices), np.asarray(hand.faces))
    assert own["hollow"] <= hh.HOLLOW_LIMIT, own["hollow"]


def test_hand_wrist_tells_a_palm_built_hollow():
    # Pixal3D built the Waechter's gauntlet palm as a plate round an empty inside, and the hole showed on the
    # figure's palm; such a build has open shells in its sections below the wrist, a good one none
    for hollow in (True, False):
        own = hh.hand_wrist(*hand_with_palm(hollow))
        assert own["found"] and 0.10 < own["cut"][1] < 0.299
        assert (own["hollow"] > hh.HOLLOW_LIMIT) == hollow, own["hollow"]


@pytest.mark.parametrize("seed", [2, 3, 4, 5])
def test_hand_wrist_finds_the_cuff_when_the_walls_touch_in_the_palm(seed):
    hand = shuffled(touching_walls(HAND, touch=(0.10, -0.10)), seed)
    own = hh.hand_wrist(hand["positions"], hand["faces"])
    assert own["found"] and 0.15 < own["cut"][1] < 0.299      # below the cuff, not in the palm


def test_seam_index_keeps_a_wrist_one_section_wide():
    # the Revolverheld's left wrist: narrow for one section below the cuff, a wide median hid it
    areas = [3.6, 3.6, 4.3, 5.1, 3.9, 1.96, 1.70, 1.15, 1.24, 1.33, 1.41, 1.48, 1.54, 1.50, 1.3, 0.9, 0.4]
    assert hh.seam_index(areas) in (7, 8)


def test_seam_index_says_none_without_a_wrist():
    assert hh.seam_index([3.0, 2.8, 2.6, 2.4, 2.0, 1.0, 0.2]) is None


# the Arkan-Duellant's right arm as the figure's wrist search saw it (section areas in 1e-3, pieces): the sleeve's
# cuff, its mouth, a wrist 1.13 times narrower than the mitten below it, the mitten, the fingers
DUELLANT_AREAS = [2.34, 2.23, 2.14, 2.06, 2.00, 2.00, 2.02, 2.06, 2.09, 2.12, 2.15, 2.19, 2.23, 2.26, 2.16, 1.73,
                  1.49, 1.18, 1.16, 1.21, 1.25, 1.28, 1.31, 1.33, 1.34, 1.34, 1.35, 1.34, 1.33, 1.32, 1.31, 1.29,
                  1.26, 1.22, 1.17, 1.14, 1.10, 1.04, 0.98, 0.90, 0.83, 0.78, 0.71, 0.65, 0.61, 0.55, 0.49, 0.48,
                  0.48, 0.48, 0.47, 0.46, 0.44, 0.43, 0.41, 0.35, 0.30, 0.25, 0.24, 0.21, 0.14, 0.07]
DUELLANT_PIECES = [1] * 34 + [2] * 9 + [1] * 2 + [2] * 2 + [1] * 8 + [2] * 2 + [1] * 3 + [2] * 2


def test_seam_index_takes_a_shallow_wrist_under_a_cuff():
    # the mitten is only 1.13 times wider than the wrist, under SEAM_RISE: no wrist showed, the arm was cut halfway
    # along the hand and the old mitten's top half stayed under the sleeve as a second cuff round the new hand
    assert hh.seam_index(DUELLANT_AREAS, DUELLANT_PIECES) in (17, 18)


def test_seam_index_takes_no_shallow_valley_past_halfway():
    # a dip among a mitten's fingers past halfway along the profile is no wrist, however deep the cuff above it
    assert hh.seam_index([2.4, 2.4, 2.3, 2.3, 2.2, 2.2, 2.1, 2.0, 1.4, 1.4, 1.5, 1.5, 1.0, 0.5]) is None


def test_limb_seam_cuts_a_mitten_arm_just_below_its_cuff_not_halfway_along_the_hand():
    v, f = turned([(0.30, 0.030), (0.20, 0.030), (0.199, 0.045), (0.15, 0.045), (0.149, 0.030), (0.13, 0.030),
                   (0.08, 0.0318), (0.00, 0.0318), (-0.10, 0.025), (-0.20, 0.0)])
    seam = hh.limb_seam(v, f, np.array([0.0, 0.30, 0.0]), np.array([0.0, -1.0, 0.0]), 0.5)
    assert seam["found"] and 0.12 < seam["cut"][1] < 0.15, seam["cut"]


def test_figure_wrist_cuts_below_the_cuff_and_turns_the_back_out():
    arm = figure_arm()
    plan = hh.figure_wrist(arm["positions"], arm["faces"], arm["dense"].argmax(1), 1, [2],
                           np.array([-0.2, 0.30, 0]), np.array([-0.2, 0.12, 0]), "right")
    assert plan["found"]
    assert 0.06 < plan["cut"][1] < 0.099                      # below the cuff's rim at 0.099, above the palm
    assert np.allclose(plan["fingers"], [0, -1, 0], atol=0.05)
    assert plan["back"][0] < -0.95                            # a right hand at -x: its back faces out, -x
    assert plan["turn_check_deg"] < 10                        # the old mitten's palm faces the body too
    assert plan["length"] == pytest.approx(plan["cut"][1] + 0.05, rel=0.1)


def test_seam_index_takes_no_valley_past_its_last():
    # a knuckle crease near the tips is a valley like a wrist: past LAST it is not taken
    areas = [3.0, 2.8, 2.6, 2.4, 2.2, 2.0, 1.0, 1.0, 1.0, 1.5, 1.5, 0.5, 0.2]
    assert hh.seam_index(areas) in (6, 7, 8)
    assert hh.seam_index(areas, last=5) is None


# the Jaeger's right arm as the figure's wrist search saw it: a mitten narrowing all the way from the rig's wrist joint
# (y 0.12) to its tips, with a knuckle crease a fifth of the hand's length from them
MITTEN_KNUCKLES = [(0.30, 0.040), (0.12, 0.034), (0.00, 0.030), (-0.04, 0.027), (-0.05, 0.020), (-0.06, 0.025),
                   (-0.09, 0.018), (-0.10, 0.0)]


def test_figure_wrist_takes_no_knuckle_crease_for_the_wrist_and_cuts_at_the_rigs_wrist():
    # the Jaeger's right hand and both of the Runenklinge's: the crease 2.2 cm from the tips was taken for the wrist,
    # 7 cm past the rig's wrist joint; the new hand was sized to the fingers, a third of the old hand, and set on the
    # old palm, where the chain's count (16 cuts over the old hand's 10 cm) found 2-3 fingers per cut
    v, f = turned(MITTEN_KNUCKLES)
    hand = v[:, 1] < 0.12
    v[hand, 0] *= 0.6
    v[:, 0] += -0.2
    dense = np.zeros((len(v), 3))
    dense[np.arange(len(v)), np.where(hand, 2, 1)] = 1.0
    plan = hh.figure_wrist(v, f, dense.argmax(1), 1, [2], np.array([-0.2, 0.30, 0]), np.array([-0.2, 0.12, 0]),
                           "right")
    assert not plan["found"]                                  # no wrist shows: the flag still says so
    assert 0.09 < plan["cut"][1] < 0.125, plan["cut"]         # at the rig's wrist joint, not halfway nor at the crease
    assert plan["length"] > 0.18


def test_figure_back_puts_the_thumb_forward_on_both_hands():
    fingers = hh.unit([-0.5, -0.85, 0.0])
    right = hh.figure_back(fingers, "right")
    assert np.allclose(np.cross(right, fingers), [0, 0, 1], atol=1e-9)       # thumb = back x fingers, forward
    left = hh.figure_back(hh.unit([0.5, -0.85, 0.0]), "left")
    assert left[0] > 0 and right[0] < 0                                       # both backs face out


def test_placement_puts_seam_fingers_and_back_where_asked():
    tf = hh.placement(np.array([1.0, 2.0, 3.0]), np.array([0, -1.0, 0]), np.array([0, 0, 1.0]), 10.0,
                      np.array([-0.2, 0.1, 0.0]), hh.unit([-0.3, -0.9, 0.3]), hh.unit([-0.95, 0.31, 0.0]), 0.5)
    assert np.allclose(hh.moved(tf, [[1.0, 2.0, 3.0]])[0], [-0.2, 0.1, 0.0])
    turn = tf[:3, :3] / 0.05
    assert np.linalg.det(turn) == pytest.approx(1.0)
    assert np.allclose(turn @ [0, -1.0, 0], hh.unit([-0.3, -0.9, 0.3]))


def test_mirror_x_keeps_a_closed_hand_facing_out():
    v, f = turned(HAND)
    mv, mf, _ = hh.mirror_x(v, f)

    def volume(vertices, faces):
        a, b, c = (vertices[faces[:, k]] for k in range(3))
        return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)

    assert volume(mv, mf) == pytest.approx(volume(v, f)) and volume(v, f) > 0


def test_blend_wrist_scales_the_rim_and_fades_out():
    ring = np.stack([np.cos(np.linspace(0, 6, 12)), np.zeros(12), np.sin(np.linspace(0, 6, 12))], 1)
    points = np.concatenate([ring, ring + [0, -1.0, 0], ring + [0, -3.0, 0]])
    eased = hh.blend_wrist(points, np.zeros(3), [0, -1, 0], np.zeros(3), np.array([0.5, 0, 0]), 1.2, 2.0)
    assert np.allclose(np.hypot(eased[:12, 0] - 0.5, eased[:12, 2]), 1.2)   # the rim: wider, centred anew
    assert np.allclose(eased[24:], points[24:])                             # past the span: untouched


# --- the stitch ---------------------------------------------------------------------------------------------

def test_bridge_closes_two_rims_into_one_tube():
    a = np.stack([np.cos(np.linspace(0, 2 * np.pi, 20, endpoint=False)), np.zeros(20),
                  np.sin(np.linspace(0, 2 * np.pi, 20, endpoint=False))], 1)
    b = 0.8 * np.stack([np.cos(np.linspace(0, 2 * np.pi, 13, endpoint=False)), np.full(13, -0.1 / 0.8),
                        np.sin(np.linspace(0, 2 * np.pi, 13, endpoint=False))], 1)[::-1]   # turns the other way
    triangles = hh.bridge(a, b, [0, 1, 0])
    assert len(triangles) == 20 + 13
    edges = {}
    for tri in triangles:
        for k in range(3):
            edge = (tuple(tri[k]), tuple(tri[(k + 1) % 3]))
            edges[edge] = edges.get(edge, 0) + 1
    # every rim edge is walked once, against its own rim's direction
    assert all(edges.get(((0, (i + 1) % 20), (0, i))) == 1 for i in range(20))
    assert all(edges.get(((1, (j + 1) % 13), (1, j))) == 1 for j in range(13))


def test_graft_model_leaves_one_closed_surface_with_no_gap_and_no_overlap():
    arm = figure_arm()
    bone = arm["dense"].argmax(1)
    plan = hh.figure_wrist(arm["positions"], arm["faces"], bone, 1, [2], np.array([-0.2, 0.30, 0]),
                           np.array([-0.2, 0.12, 0]), "right")
    hand = built_hand(double=True)
    own = hh.hand_wrist(hand["positions"], hand["faces"])
    assert own["found"] and 0.15 < own["cut"][1] < 0.299 and own["back"][2] > 0.9   # below the cuff
    tf = hh.placement(own["centre"], own["fingers"], own["back"], own["length"],
                      plan["centre"], plan["fingers"], plan["back"], plan["length"])
    body, hands, report = hh.graft_model(arm, bone, {"right": plan}, {"right": {"part": hand, "tf": tf}})
    # the old hand is gone: no body vertex past the cut
    assert ((body["positions"] - plan["cut"]) @ plan["axis"]).max() < 1e-9
    v = np.concatenate([body["positions"], hands["positions"]])
    f = np.concatenate([body["faces"], hands["faces"] + len(body["positions"])])
    assert closed_edges(v, f) == (0, 0)                     # one closed surface, faces turned alike
    side = report["right"]
    assert side["rim_pieces"] == 1 and not side["rims_turn_alike"]
    assert 0.7 < side["wrist_ratio"] < 1.4
    # each stitch triangle is painted from one point of the hand: never blended across the texture's islands
    band = hands["faces"][-side["stitch_faces"]:]
    uv = hands["uvs"][band]
    assert np.allclose(uv[:, 0], uv[:, 1]) and np.allclose(uv[:, 0], uv[:, 2])
    assert np.isin(uv[:, 0], hands["uvs"][:-3 * side["stitch_faces"]]).all()
    # the new hand reaches as far as the old one did, and moves with the hand bone
    tip = ((hands["positions"] - plan["cut"]) @ plan["axis"]).max()
    assert tip == pytest.approx(((arm["positions"] - plan["cut"]) @ plan["axis"]).max(), rel=0.1)
    assert hands["dense"][hands["positions"][:, 1] < 0.0].argmax(1).tolist() == [2] * int(
        (hands["positions"][:, 1] < 0.0).sum())


def _graft_setup(width=1.0):
    """The test arm, its wrist's plan, a built hand (its wrist and palm WIDTH as wide round its own axis) and the
    transform putting it on."""
    arm = figure_arm()
    bone = arm["dense"].argmax(1)
    plan = hh.figure_wrist(arm["positions"], arm["faces"], bone, 1, [2], np.array([-0.2, 0.30, 0]),
                           np.array([-0.2, 0.12, 0]), "right")
    hand = built_hand(double=True)
    own = hh.hand_wrist(hand["positions"], hand["faces"])
    tf = hh.placement(own["centre"], own["fingers"], own["back"], own["length"],
                      plan["centre"], plan["fingers"], plan["back"], plan["length"])
    p = hand["positions"] - own["centre"]
    along = np.outer(p @ own["axis"], own["axis"])
    return arm, bone, plan, {**hand, "positions": own["centre"] + along + width * (p - along)}, tf


def test_a_hand_much_narrower_than_the_cut_comes_out_of_it_as_from_a_cuff():
    # the Arkan-Duellant (round 32): no wrist showed on its arm, the cut ran through the sleeve's mouth, about 1.5
    # times as wide as the glove's wrist; stretched to it over a quarter of the hand, the glove's top lay across the
    # palm as a loose flap and showed from the fingertips as a sheet. Unstretched, the stitch closes the cuff flat
    arm, bone, plan, thin, tf = _graft_setup(0.6)
    placed, _ = hh.hand_onto(thin, tf, plan, hh.GAP_SHARE * plan["length"])
    body, hands, report = hh.graft_model(arm, bone, {"right": plan}, {"right": {"part": thin, "tf": tf}})
    side = report["right"]
    assert side["wrist_ratio"] > hh.CUFF_RATIO and side["wrist_eased"] == 1.0, side
    mine = len(hands["positions"]) - 3 * side["stitch_faces"]          # the band's corners come after the hand's
    assert np.allclose(hands["positions"][:mine], placed["positions"])   # the hand stays as it was put
    v = np.concatenate([body["positions"], hands["positions"]])
    f = np.concatenate([body["faces"], hands["faces"] + len(body["positions"])])
    assert closed_edges(v, f) == (0, 0)                     # the flat ring closes the cuff round the wrist


def test_a_hand_near_the_cuts_width_is_still_eased_into_it():
    arm, bone, plan, hand, tf = _graft_setup()
    _, _, report = hh.graft_model(arm, bone, {"right": plan}, {"right": {"part": hand, "tf": tf}})
    side = report["right"]
    assert side["wrist_ratio"] <= hh.CUFF_RATIO and side["wrist_eased"] == side["wrist_ratio"], side


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_a_hand_whose_walls_touch_at_the_cut_is_stitched_to_its_outer_wall(seed):
    # the Waechter's gauntlet build (drawing 3, seed 7) has its two walls fused all down the hand: the cut's rim
    # walked into the inner wall and broke into seven loops, the arm was stitched to one a tenth the wrist's size and
    # the wrist eased 3.1x
    arm = figure_arm()
    bone = arm["dense"].argmax(1)
    plan = hh.figure_wrist(arm["positions"], arm["faces"], bone, 1, [2], np.array([-0.2, 0.30, 0]),
                           np.array([-0.2, 0.12, 0]), "right")
    hand = shuffled(touching_walls(HAND, touch=(0.50, -0.30)), seed)
    own = hh.hand_wrist(hand["positions"], hand["faces"])
    tf = hh.placement(own["centre"], own["fingers"], own["back"], own["length"],
                      plan["centre"], plan["fingers"], plan["back"], plan["length"])
    _, _, report = hh.graft_model(arm, bone, {"right": plan}, {"right": {"part": hand, "tf": tf}})
    assert 0.7 < report["right"]["wrist_ratio"] < 1.4, report["right"]
    assert report["right"]["rim_share"] > 0.9, report["right"]


def test_rim_share_tells_a_wrist_of_open_plates_from_a_tube():
    # the Waechter's gauntlet build (drawing 3, seed 7): at the figure's cut its wrist was overlapping open plates,
    # the rim closed a seventh of the section, and the arm was stitched to that seventh, eased 3.5x
    import trimesh

    arm = figure_arm()
    bone = arm["dense"].argmax(1)
    plan = hh.figure_wrist(arm["positions"], arm["faces"], bone, 1, [2], np.array([-0.2, 0.30, 0]),
                           np.array([-0.2, 0.12, 0]), "right")
    shares = {}
    for plates in (True, False):
        v, f = hand_with_palm(False)
        if plates:                                            # the wrist's tube replaced by an open plate
            keep = ~((v[f].mean(axis=1)[:, 1] > 0.17) & (v[f].mean(axis=1)[:, 1] < 0.30))
            mesh = trimesh.Trimesh(v, f[keep], process=False)
            plate_v, plate_f = c_shell(0.30, 0.17, 0.12, gap_deg=140)
            mesh = trimesh.util.concatenate([mesh, trimesh.Trimesh(plate_v, plate_f, process=False)])
            v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
        hand = {"positions": v, "faces": f}
        tf = hh.placement(np.array([0.0, 0.25, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0]), 0.65,
                          plan["centre"], plan["fingers"], plan["back"], plan["length"])
        shares[plates] = hh.rim_share(hand, tf, plan, hh.GAP_SHARE * plan["length"])
    assert shares[False] > hh.RIM_LIMIT and shares[True] < 0.5, shares


def test_a_mirrored_hand_on_the_left_arm_also_closes_and_faces_out():
    arm = figure_arm(x=0.2)                                   # the figure's left arm, at +x
    bone = arm["dense"].argmax(1)
    plan = hh.figure_wrist(arm["positions"], arm["faces"], bone, 1, [2], np.array([0.2, 0.30, 0]),
                           np.array([0.2, 0.12, 0]), "left")
    assert plan["back"][0] > 0.95                             # a left hand's back faces out, +x
    hand = built_hand(double=True)
    hand["positions"], hand["faces"], _ = hh.mirror_x(hand["positions"], hand["faces"])
    own = hh.hand_wrist(hand["positions"], hand["faces"])
    tf = hh.placement(own["centre"], own["fingers"], own["back"], own["length"],
                      plan["centre"], plan["fingers"], plan["back"], plan["length"])
    assert np.linalg.det(tf[:3, :3]) > 0                      # a turn, never a mirror, onto the figure
    body, hands, report = hh.graft_model(arm, bone, {"left": plan}, {"left": {"part": hand, "tf": tf}})
    v = np.concatenate([body["positions"], hands["positions"]])
    f = np.concatenate([body["faces"], hands["faces"] + len(body["positions"])])
    assert closed_edges(v, f) == (0, 0) and not report["left"]["rims_turn_alike"]


def test_the_arms_inner_skin_cut_at_the_wrist_is_dropped():
    # the Waechter's shape model has an inner skin a few millimetres inside its outer one (Finish's remesh); cut at the
    # wrist, the forearm's part of it came loose as a piece of its own, its open edge just inside the stitch, and the
    # game figure showed bits of it on the forearm above each new hand
    arm = figure_arm()
    v, f = turned([(y, 0.85 * r) for y, r in ARM])                # the inner skin, facing inward, open at the
    f = f[(f != 0).all(axis=1)]                                    # top: it meets the outer skin at the tip alone
    v[v[:, 1] < 0.12, 0] *= 0.6
    v[:, 0] += -0.2
    inner = {"positions": v, "faces": f[:, ::-1], "uvs": v[:, :2].copy(),
             "dense": np.eye(3)[np.where(v[:, 1] < 0.12, 2, 1)]}
    body = {k: np.concatenate([arm[k], inner[k] if k != "faces" else inner[k] + len(arm["positions"])])
            for k in ("positions", "faces", "uvs", "dense")}
    bone = body["dense"].argmax(1)
    plan = hh.figure_wrist(arm["positions"], arm["faces"], arm["dense"].argmax(1), 1, [2],
                           np.array([-0.2, 0.30, 0]), np.array([-0.2, 0.12, 0]), "right")
    hand = built_hand(double=False)
    own = hh.hand_wrist(hand["positions"], hand["faces"])
    tf = hh.placement(own["centre"], own["fingers"], own["back"], own["length"],
                      plan["centre"], plan["fingers"], plan["back"], plan["length"])
    out, _, report = hh.graft_model(body, bone, {"right": plan}, {"right": {"part": hand, "tf": tf}})
    labels = hh.components(out["faces"], hh.weld_groups(out["positions"]))
    assert labels.max() == 0                                       # the outer arm alone, the inner skin gone
    assert report["right"]["inner_dropped"] > 0


def test_graft_model_cuts_only_the_arm_it_was_told():
    arm = figure_arm()
    coat = figure_arm(x=0.2)                                  # another limb beside it, same heights, bone 0
    v = np.concatenate([arm["positions"], coat["positions"]])
    f = np.concatenate([arm["faces"], coat["faces"] + len(arm["positions"])])
    dense = np.concatenate([arm["dense"], np.eye(3)[np.zeros(len(coat["positions"]), int)]])
    body = {"positions": v, "faces": f, "dense": dense}
    bone = dense.argmax(1)
    plan = hh.figure_wrist(arm["positions"], arm["faces"], arm["dense"].argmax(1), 1, [2],
                           np.array([-0.2, 0.30, 0]), np.array([-0.2, 0.12, 0]), "right")
    hand = built_hand(double=False)
    own = hh.hand_wrist(hand["positions"], hand["faces"])
    tf = hh.placement(own["centre"], own["fingers"], own["back"], own["length"],
                      plan["centre"], plan["fingers"], plan["back"], plan["length"])
    out, _, _ = hh.graft_model(body, bone, {"right": plan}, {"right": {"part": hand, "tf": tf}})
    beside = out["positions"][out["positions"][:, 0] > 0.1]
    assert beside[:, 1].min() == pytest.approx(-0.05)       # the other limb keeps its tip


def test_arm_stub_takes_the_cuff_above_the_cut_and_not_the_limb_beside_it():
    arm = figure_arm()
    coat = figure_arm(x=-0.1)                                 # another limb 10 cm beside it
    body = {"positions": np.concatenate([arm["positions"], coat["positions"]]),
            "faces": np.concatenate([arm["faces"], coat["faces"] + len(arm["positions"])])}
    plan = hh.figure_wrist(arm["positions"], arm["faces"], arm["dense"].argmax(1), 1, [2],
                           np.array([-0.2, 0.30, 0]), np.array([-0.2, 0.12, 0]), "right")
    stub = hh.arm_stub(body, plan)
    above = (stub["positions"] - plan["cut"]) @ plan["axis"]
    assert len(stub["faces"]) and above.max() <= 1e-9
    assert above.min() > -hh.FOREARM_SHARE * plan["length"] - 0.02
    assert (np.abs(stub["positions"][:, 0] + 0.2) < 0.05).all()   # all on this arm


def test_wrist_density_is_the_arms_faces_per_area_round_its_seam():
    arm = figure_arm()
    bone = arm["dense"].argmax(1)
    plan = hh.figure_wrist(arm["positions"], arm["faces"], bone, 1, [2], np.array([-0.2, 0.30, 0]),
                           np.array([-0.2, 0.12, 0]), "right")
    near = hh.arm_faces(arm["positions"], arm["faces"], bone, plan)
    expected = near.sum() / hh.surface_area(arm["positions"], arm["faces"][near])
    assert hh.wrist_density(arm["positions"], arm["faces"], bone, {"right": plan}) == pytest.approx(expected)
    # the same arm with every triangle split in four is four times as dense
    v, f = arm["positions"], arm["faces"]
    mids = {}

    def mid(a, b):
        key = (min(a, b), max(a, b))
        if key not in mids:
            mids[key] = len(v) + len(mids)
        return mids[key]

    finer = []
    for a, b, c in f:
        ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
        finer += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
    points = np.concatenate([v, [(v[a] + v[b]) / 2 for a, b in mids]])
    bone4 = np.concatenate([bone, [bone[a] for a, _ in mids]])
    # (within 10 %: the region round the seam takes a face by its middle, and halves change which ones fall in)
    assert hh.wrist_density(points, np.array(finer), bone4, {"right": plan}) == pytest.approx(4 * expected, rel=0.1)


def test_spread_area_sizes_a_clean_up_by_where_its_faces_land():
    # the Waechter's first sized hands came out twice as fine as the figure: a clean-up of the whole build spends
    # more of its faces on the curved fingers than on the flat cuff the cut takes away
    area = hh.spread_area(below_faces=6000, below_area=0.02, total_faces=18000)
    assert area == pytest.approx(0.06)                               # a third of the faces below the cut
    assert hh.hand_faces(35000, area) * 6000 / 18000 == pytest.approx(35000 * 0.02, rel=0.25)


def test_hand_faces_make_the_hand_as_fine_as_the_figure_round_it():
    # the Waechter's shape model (35,000 triangles a unit of area) took a raw hand at 10 million: game_ready's thinning
    # stopped at 37,887 triangles instead of 14,000
    assert hh.hand_faces(35000, 0.08) == 3000                      # 2,800 rounded up to 500s
    assert hh.hand_faces(35000, 0.08, detail=2) == 6000
    assert hh.hand_faces(100, 0.08) == hh.LEAST_HAND_FACES         # never so few that the fingers melt


# --- skin weights -------------------------------------------------------------------------------------------

def test_dense_and_top_weights_round_trip_and_cap_at_four():
    joints = np.array([[0, 3, 5, 0], [1, 2, 3, 4]])
    weights = np.array([[0.5, 0.25, 0.25, 0.0], [0.4, 0.3, 0.2, 0.1]])
    dense = hh.dense_weights(joints, weights, 6)
    assert dense[0, [0, 3, 5]].tolist() == [0.5, 0.25, 0.25]
    dense[1, 5] = 0.5                                         # five influences now
    j, w = hh.top_weights(dense)
    assert np.allclose(w.sum(1), 1.0) and 5 in j[1] and 4 not in j[1]


def test_borrowed_weights_come_from_the_nearest_old_point():
    old = np.array([[0, 0, 0], [0, -1.0, 0]])
    dense = np.array([[1.0, 0.0], [0.0, 1.0]])
    got = hh.borrowed_weights(np.array([[0, -0.9, 0], [0.1, 0.1, 0]]), old, dense)
    assert got.tolist() == [[0.0, 1.0], [1.0, 0.0]]


# --- the rig ------------------------------------------------------------------------------------------------

def stick_figure():
    """A glTF (Y-up) humanoid facing +Z, in SkinTokens' tree shape with five fingers a hand; names shuffled."""
    order = []
    parents, heads = {}, {}
    names = iter(f"bone_{n}" for n in np.random.default_rng(1).permutation(100))
    role = {}

    def add(key, parent, pos):
        role[key] = next(names)
        parents[role[key]] = role.get(parent)
        heads[role[key]] = np.array(pos, float)
        order.append(key)

    add("hips", None, (0, 1.0, 0)); add("s1", "hips", (0, 1.1, 0)); add("s2", "s1", (0, 1.2, 0))
    add("chest", "s2", (0, 1.35, 0)); add("neck", "chest", (0, 1.5, 0)); add("head", "neck", (0, 1.6, 0))
    for side, sx in (("L", 1.0), ("R", -1.0)):        # facing +Z the figure's left is +X
        add(f"{side}sh", "chest", (0.05 * sx, 1.45, 0)); add(f"{side}arm", f"{side}sh", (0.15 * sx, 1.45, 0))
        add(f"{side}fa", f"{side}arm", (0.4 * sx, 1.2, 0)); add(f"{side}hand", f"{side}fa", (0.55 * sx, 0.95, 0))
        for k in range(5):
            z = 0.03 - 0.015 * k
            add(f"{side}f{k}a", f"{side}hand", (0.58 * sx, 0.92 - 0.02 * (k == 0), z))
            add(f"{side}f{k}b", f"{side}f{k}a", (0.60 * sx, 0.89, z))
            add(f"{side}f{k}c", f"{side}f{k}b", (0.62 * sx, 0.86, z))
        add(f"{side}leg", "hips", (0.1 * sx, 0.95, 0)); add(f"{side}shin", f"{side}leg", (0.1 * sx, 0.5, 0))
        add(f"{side}foot", f"{side}shin", (0.1 * sx, 0.08, 0))
        add(f"{side}toe", f"{side}foot", (0.1 * sx, 0.02, 0.12))
    return parents, heads, role


def test_arm_bones_finds_each_hand_by_the_tree_and_the_figures_own_side():
    parents, heads, role = stick_figure()
    arms, frame = hh.arm_bones(parents, heads)
    assert arms["right"]["hand"] == role["Rhand"] and arms["right"]["forearm"] == role["Rfa"]
    assert arms["left"]["hand"] == role["Lhand"]
    assert len(arms["right"]["below"]) == 15 and role["Rf2c"] in arms["right"]["below"]
    assert np.allclose(frame[:, 2], [0, 0, 1], atol=1e-6)     # it faces +Z


def test_hand_points_hold_the_hand_and_the_cuff_above_it():
    arm = figure_arm()
    bone = arm["dense"].argmax(1)
    plan = hh.figure_wrist(arm["positions"], arm["faces"], bone, 1, [2], np.array([-0.2, 0.30, 0]),
                           np.array([-0.2, 0.12, 0]), "right")
    points = hh.hand_points(arm["positions"], bone, plan)
    assert points[:, 1].min() == pytest.approx(-0.05)
    assert plan["cut"][1] < points[:, 1].max() < plan["cut"][1] + hh.FOREARM_SHARE * plan["length"] + 1e-9


# --- the picture side ---------------------------------------------------------------------------------------

def hand_mask(digits=5, thumb=True, gap=14):
    """A flat hand seen from its back, fingers down: a sleeve band on top, a palm, fingers, a shorter thumb."""
    import cv2

    mask = np.zeros((400, 400), np.uint8)
    cv2.rectangle(mask, (120, 0), (280, 60), 1, -1)                           # sleeve
    cv2.rectangle(mask, (130, 60), (270, 200), 1, -1)                         # palm
    fingers = digits - (1 if thumb else 0)
    width = (140 - gap * (fingers - 1)) // fingers
    for k in range(fingers):
        x0 = 130 + k * (width + gap)
        length = 120 if k in (1, 2) else 100
        cv2.rectangle(mask, (x0, 200), (x0 + width, 200 + length), 1, -1)
    if thumb:
        pts = np.array([[270, 110], [300, 160], [320, 215], [300, 225], [262, 170]], np.int32)
        cv2.fillConvexPoly(mask, pts, 1)
    return mask


def test_digit_count_finds_five_digits_and_one_thumb():
    result = hh.digit_count(hand_mask())
    assert (result["digits"], result["thumbs"], result["ok"]) == (5, 1, True)


def test_digit_count_rejects_six_digits_and_a_mitten():
    assert hh.digit_count(hand_mask(digits=6))["digits"] == 6
    assert not hh.digit_count(hand_mask(digits=6))["ok"]
    mitten = hand_mask(digits=5, gap=0)
    assert not hh.digit_count(mitten)["ok"]


def flat_hand(thumb="right", thumb_length=105, splay=False, fingers=4):
    """A flat hand from its back, fingers down, with control over the thumb: its side ('right', 'left', 'both' or
    None), its length (as long as the fingers is allowed) and a little finger splayed outward at the other end."""
    import cv2

    mask = np.zeros((440, 520), np.uint8)
    width, gap, left = 26, 12, 170
    right = left + fingers * (width + gap) - gap                              # the palm is as wide as the fingers
    cv2.rectangle(mask, (left - 10, 0), (right + 10, 60), 1, -1)              # sleeve
    cv2.rectangle(mask, (left, 60), (right, 200), 1, -1)                      # palm, knuckles at y = 200

    def digit(base, tip):                                                     # a digit with a round tip
        cv2.line(mask, base, tip, 1, width)
        cv2.circle(mask, tip, width // 2, 1, -1)

    for k in range(fingers):
        x = left + k * (width + gap) + width // 2
        if splay and k == 0:                                                  # the little finger leans out
            digit((x, 196), (x - 40, 290))
        else:
            digit((x, 196), (x, 200 + (110 if 0 < k < fingers - 1 else 90)))
    for side in (("right", "left") if thumb == "both" else (thumb,) if thumb else ()):
        # a thumb grows from the palm's side well above the knuckles, so its cleft runs deep toward the wrist
        base, tip = (right + 5, 135), (right + 25 + int(0.35 * thumb_length), 135 + thumb_length)
        if side == "left":
            base, tip = (left + right - base[0], base[1]), (left + right - tip[0], tip[1])
        digit(base, tip)
    return mask


def test_a_thumb_as_long_as_the_fingers_is_found_by_its_deep_cleft():
    # the length rule took this for a sixth finger's row without a thumb; its cleft says thumb
    result = hh.digit_count(flat_hand(thumb_length=190))
    assert (result["digits"], result["thumbs"], result["thumb_at"], result["ok"]) == (5, 1, "right", True)


def test_a_splayed_little_finger_is_not_a_second_thumb():
    # the length rule read the short, outward little finger of good drawings as a second thumb
    result = hh.digit_count(flat_hand(splay=True))
    assert (result["digits"], result["thumbs"], result["ok"]) == (5, 1, True)


def test_two_deep_clefts_are_two_thumbs():
    result = hh.digit_count(flat_hand(thumb="both", fingers=3))
    assert result["thumbs"] == 2 and not result["ok"]


def test_a_thumb_on_the_side_the_editor_was_not_told_fails():
    assert hh.digit_count(flat_hand(), thumb_side="right")["ok"]
    left = hh.digit_count(flat_hand(thumb="left"), thumb_side="right")
    assert left["thumb_at"] == "left" and not left["ok"]


def test_five_fingers_in_a_row_have_no_thumb():
    result = hh.digit_count(flat_hand(thumb=None, fingers=5))
    assert result["thumbs"] == 0 and not result["ok"]


def test_plated_fingers_count_as_fingers():
    # a gauntlet's fingers are rows of plates: the outline narrows at every joint and widens at every plate's rim
    import cv2

    mask = flat_hand()
    for x in (183, 221, 259, 297):                                            # each finger's middle
        for y in (235, 270):                                                  # two joints a finger
            cv2.rectangle(mask, (x - 13, y - 2), (x - 10, y + 2), 0, -1)      # a notch on each side ...
            cv2.rectangle(mask, (x + 10, y - 2), (x + 13, y + 2), 0, -1)
            cv2.rectangle(mask, (x - 16, y + 4), (x + 16, y + 7), 1, -1)      # ... and a plate's rim below it
    result = hh.digit_count(mask)
    assert (result["digits"], result["thumbs"], result["ok"]) == (5, 1, True)


def test_count_built_counts_plated_fingers_from_all_round():
    # the Waechter's builds: each finger three plates round a thinner under-glove, a gap at every joint
    import trimesh

    move = trimesh.transformations.translation_matrix
    parts = [trimesh.creation.box((0.30, 0.20, 0.08), move((0, 0.1, 0))),
             trimesh.creation.box((0.34, 0.12, 0.06), move((0, 0.26, 0)))]
    for k, x in enumerate((-0.12, -0.04, 0.04, 0.12)):
        length = 0.30 if k in (1, 2) else 0.24
        parts.append(trimesh.creation.box((0.035, length, 0.035), move((x, -length / 2, 0))))      # the under-glove
        plate = length / 3
        for j in range(3):
            parts.append(trimesh.creation.box((0.055, plate - 0.012, 0.05),
                                              move((x, -(j + 0.5) * plate, 0.006))))           # a plate, a gap
    thumb = trimesh.creation.box((0.05, 0.16, 0.05))
    thumb.apply_transform(trimesh.transformations.rotation_matrix(0.7, (0, 0, 1)))
    thumb.apply_translation((0.21, 0.02, 0))
    parts.append(thumb)
    hand = trimesh.util.concatenate(parts)
    result = hh.count_built(hand.vertices, hand.faces, [0, -1, 0])
    assert result["ok"], result


def test_views_count_takes_the_views_that_see_the_most_digits():
    assert hh.views_count([(3, 0), (5, 1), (5, 1), (4, 1), (5, 0)]) == {
        "digits": 5, "thumbs": 1, "ok": True, "per_view": [3, 5, 5, 4, 5]}
    assert not hh.views_count([(6, 1), (6, 1), (5, 1)])["ok"]


def test_silhouette_fills_whole_triangles_large_and_tiny():
    big = hh.silhouette(np.array([[10, 10], [90, 10], [10, 90]], float), np.array([[0, 1, 2]]), 100)
    assert big.sum() == pytest.approx(0.5 * 80 * 80, rel=0.05)
    grid = np.stack(np.meshgrid(np.arange(20, 60, 0.7), np.arange(20, 60, 0.7)), -1).reshape(-1, 2)
    n = int(np.sqrt(len(grid)))
    tris = [[i * n + j, i * n + j + 1, (i + 1) * n + j] for i in range(n - 1) for j in range(n - 1)]
    tris += [[i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j] for i in range(n - 1) for j in range(n - 1)]
    tiny = hh.silhouette(grid, np.array(tris), 100)
    assert tiny[25:55, 25:55].all()                         # sub-pixel triangles leave no pinholes


def test_count_built_counts_a_built_hand_from_all_round():
    import trimesh

    parts = [trimesh.creation.box((0.30, 0.20, 0.08), trimesh.transformations.translation_matrix((0, 0.1, 0))),
             trimesh.creation.box((0.34, 0.12, 0.06), trimesh.transformations.translation_matrix((0, 0.26, 0)))]
    for k, x in enumerate((-0.12, -0.04, 0.04, 0.12)):
        length = 0.30 if k in (1, 2) else 0.24
        parts.append(trimesh.creation.box((0.05, length, 0.05),
                                          trimesh.transformations.translation_matrix((x, -length / 2, 0))))
    thumb = trimesh.creation.box((0.05, 0.16, 0.05))
    thumb.apply_transform(trimesh.transformations.rotation_matrix(0.7, (0, 0, 1)))
    thumb.apply_translation((0.21, 0.02, 0))
    parts.append(thumb)
    hand = trimesh.util.concatenate(parts)
    result = hh.count_built(hand.vertices, hand.faces, [0, -1, 0])
    assert result["ok"], result


def test_hand_prompt_names_the_thumbs_side_and_the_look():
    right = hh.hand_prompt("right", "black fingerless gloves.")
    assert "thumb on the right side" in right and "far left" in right and "black fingerless gloves." in right
    left = hh.hand_prompt("left")
    assert "thumb on the left side" in left and hh.DEFAULT_LOOK in left


def test_crop_box_is_square_padded_and_inside():
    x0, y0, x1, y1 = hh.crop_box(np.array([5.0, 100.0]), np.array([600.0, 700.0]), 768, 1376)
    assert x1 - x0 == y1 - y0 == round(100 * hh.HAND_CROP_PAD)
    assert x0 == 0 and y1 <= 1376


# --- GLB in and out -----------------------------------------------------------------------------------------

def tiny_glb(skinned=True, with_image=True):
    """A one-triangle GLB, optionally skinned to two joints and painted with a 1x1 PNG."""
    import io

    from PIL import Image

    from image_to_3dlab.glb_turn import build_glb

    blob = bytearray()
    views, accessors = [], []

    def add(array, component, kind, extra=None):
        data = np.ascontiguousarray(array).tobytes()
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob.extend(data)
        accessors.append({"bufferView": len(views) - 1, "componentType": component, "type": kind,
                          "count": int(len(array)), **(extra or {})})
        return len(accessors) - 1

    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    attributes = {"POSITION": add(pos, 5126, "VEC3", {"min": [0, 0, 0], "max": [1, 1, 0]}),
                  "TEXCOORD_0": add(np.array([[0, 0], [1, 0], [0, 1]], np.float32), 5126, "VEC2")}
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
           "nodes": [{"mesh": 0}], "materials": [{"name": "paint"}]}
    if skinned:
        attributes["JOINTS_0"] = add(np.array([[0, 1, 0, 0]] * 3, np.uint8), 5121, "VEC4")
        attributes["WEIGHTS_0"] = add(np.array([[0.75, 0.25, 0, 0]] * 3, np.float32), 5126, "VEC4")
        bind = add(np.tile(np.eye(4, dtype=np.float32).reshape(1, 16), (2, 1)), 5126, "MAT4")
        doc["nodes"] = [{"mesh": 0, "skin": 0}, {"name": "root", "children": [2]}, {"name": "tip"}]
        doc["scenes"] = [{"nodes": [0, 1]}]
        doc["skins"] = [{"joints": [1, 2], "inverseBindMatrices": bind}]
    if with_image:
        png = io.BytesIO()
        Image.new("RGB", (1, 1), (200, 30, 30)).save(png, "PNG")
        data = png.getvalue()
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob.extend(data)
        doc["images"] = [{"bufferView": len(views) - 1, "mimeType": "image/png"}]
        doc["samplers"] = [{}]
        doc["textures"] = [{"source": 0, "sampler": 0}]
        doc["materials"] = [{"name": "paint", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]
    doc["meshes"] = [{"primitives": [{"attributes": attributes, "indices": add(np.array([0, 1, 2], np.uint16),
                                                                                5123, "SCALAR"),
                                      "material": 0}]}]
    doc["bufferViews"], doc["accessors"] = views, accessors
    doc["buffers"] = [{"byteLength": len(blob)}]
    return build_glb(doc, bytes(blob))


def test_read_part_reads_a_skinned_model_as_dense_weights():
    doc, _, part = hh.read_part(tiny_glb())
    assert part["faces"].tolist() == [[0, 1, 2]] and part["positions"].shape == (3, 3)
    assert np.allclose(part["dense"], [[0.75, 0.25]] * 3)
    assert part["material"][2] == 0 and len(doc["skins"][0]["joints"]) == 2


def test_read_part_refuses_a_model_moved_by_its_node():
    from image_to_3dlab.glb_turn import build_glb, parse_glb

    doc, binary = parse_glb(tiny_glb(skinned=False))
    doc["nodes"][0]["translation"] = [1, 0, 0]
    with pytest.raises(ValueError, match="frame"):
        hh.read_part(build_glb(doc, binary))


def test_regraft_keeps_the_skeleton_and_carries_each_parts_paint():
    from image_to_3dlab.glb_turn import parse_glb

    template = tiny_glb()
    _, _, body = hh.read_part(template)
    hand_doc, hand_bin, _ = hh.read_part(tiny_glb(skinned=False))
    hand = {"positions": np.array([[0, 0, 1.0], [1, 0, 1], [0, 1, 1]]), "faces": np.array([[0, 1, 2]]),
            "uvs": np.zeros((3, 2)), "dense": np.array([[0.0, 1.0]] * 3), "material": (hand_doc, hand_bin, 0)}
    out = hh.regraft_glb(template, [hh.finish_part(body), hh.finish_part(hand, smooth=True)])
    doc, binary = parse_glb(out)
    assert len(doc["meshes"][0]["primitives"]) == 2 and doc["skins"][0]["joints"] == [1, 2]
    bind = doc["accessors"][doc["skins"][0]["inverseBindMatrices"]]
    view = doc["bufferViews"][bind["bufferView"]]
    assert np.allclose(np.frombuffer(binary, np.float32, 32, view.get("byteOffset", 0)),
                       np.tile(np.eye(4).reshape(16), 2))
    assert len(doc["materials"]) == 2 and len(doc["images"]) == 2
    second = doc["meshes"][0]["primitives"][1]
    from image_to_3dlab.hero import _accessor

    assert _accessor(doc, binary, second["attributes"]["JOINTS_0"])[0, 0] == 1
    assert json.loads(json.dumps(doc))                       # plain JSON all through
    assert struct.unpack_from("<I", out, 0)[0] == 0x46546C67


# --- the hand's paint matched to the figure's ------------------------------------------------------------------

def mixed(skin, dark, skin_share, count=2000, seed=0):
    """COUNT paint samples: SKIN_SHARE of them near SKIN, the rest near DARK (RGB 0-255), with a little noise."""
    rng = np.random.default_rng(seed)
    n = int(count * skin_share)
    rows = np.vstack([np.tile(skin, (n, 1)), np.tile(dark, (count - n, 1))]).astype(float)
    return np.clip(rows + rng.normal(0, 2.0, rows.shape), 0, 255)


def test_tone_curves_bring_the_built_hands_paint_to_the_figures():
    # the summoner (round 28 of the AssetFurnace Support notes): its old hand's skin L*a*b* 69/7/13 and its wrap
    # L* 24; Pixal3D's clean-up painted the new hand 59/17/24 and its wrap L* 7.5, darker and far more saturated
    old = mixed((190, 163, 145), (62, 58, 60), 0.75)
    new = mixed((184, 130, 100), (20, 18, 19), 0.71, seed=1)
    curves = hh.tone_curves(new, old)
    skin, wrap = hh.toned(np.array([[184.0, 130, 100]]), curves), hh.toned(np.array([[20.0, 18, 19]]), curves)
    assert np.abs(hh.to_lab(skin) - hh.to_lab(np.array([[190.0, 163, 145]]))).max() < 4
    assert np.abs(hh.to_lab(wrap) - hh.to_lab(np.array([[62.0, 58, 60]]))).max() < 6
    shades = hh.toned(np.array([[150.0, 105, 80], [184, 130, 100], [215, 160, 130]]), curves)
    assert np.all(np.diff(hh.to_lab(shades)[:, 0]) > 0)      # the detail stays: lighter stays lighter


def test_a_lifted_black_keeps_its_own_contrast():
    # the summoner's wrap (round 28): quantile curves took its near-black (L* 3-12) onto the figure's dark grey (L*
    # 15-35) and doubled its contrast, and the atlas's blocks showed as grey squares on the back of the hand; a tone is
    # moved, not stretched
    rng = np.random.default_rng(5)
    old = np.vstack([mixed((190, 163, 145), (62, 58, 60), 0.75), np.tile([[45.0, 42, 44], [80, 75, 78]], (300, 1))])
    new = np.vstack([mixed((184, 130, 100), (20, 18, 19), 0.71, seed=1),
                     np.clip(np.tile([[10.0, 10, 10], [32, 30, 31]], (300, 1)) + rng.normal(0, 1, (600, 3)), 0, 255)])
    curves = hh.tone_curves(new, old)
    dark = hh.to_lab(hh.toned(np.array([[12.0, 12, 12], [30, 29, 29]]), curves))[:, 0]
    before = hh.to_lab(np.array([[12.0, 12, 12], [30, 29, 29]]))[:, 0]
    assert dark.min() > before.min() + 8                                   # lifted toward the figure's dark grey
    assert dark[1] - dark[0] < 1.35 * (before[1] - before[0])               # its own contrast about kept


def test_a_lifted_black_shows_no_colour_blotches_its_black_hid():
    # the summoner's wrap (round 28): near-black, Pixal3D's atlas holds brown and teal blotches no one sees; lifted to
    # the figure's dark grey they showed as brown and teal patches on the back of the hand. A tone's colour may vary
    # no more than the figure's own hand's does there
    rng = np.random.default_rng(7)
    old = np.vstack([mixed((190, 163, 145), (62, 60, 64), 0.75), np.clip(rng.normal(62, 1.0, (400, 3)), 0, 255)])
    shades = hh.to_rgb(np.array([[6.0, 5, 5], [6, -5, -5], [6, 0, 0]]))           # brown, teal, black: one L*
    blotched = np.repeat(shades, 300, axis=0) + rng.normal(0, 0.3, (900, 3))
    new = np.vstack([mixed((184, 130, 100), (14, 14, 14), 0.71, seed=1), np.clip(blotched, 0, 255)])
    curves = hh.tone_curves(new, old)
    brown, teal, _ = hh.to_lab(hh.toned(shades, curves))
    before = hh.to_lab(shades)
    assert brown[0] > before[0, 0] + 10                                        # lifted toward the dark grey
    assert np.hypot(*(brown[1:] - teal[1:])) < 0.5 * np.hypot(*(before[0, 1:] - before[1, 1:]))


def test_tone_curves_leave_alike_paint_alone():
    old = mixed((190, 163, 145), (62, 58, 60), 0.75)
    curves = hh.tone_curves(mixed((190, 163, 145), (62, 58, 60), 0.75, seed=3), old)
    rgb = np.array([[190.0, 163, 145], [62, 58, 60], [120, 100, 90]])
    assert np.abs(hh.toned(rgb, curves) - rgb).max() < 4


def test_lab_round_trip():
    rgb = np.array([[0.0, 0, 0], [255, 255, 255], [190, 163, 145], [20, 200, 40]])
    assert np.allclose(hh.to_rgb(hh.to_lab(rgb)), rgb, atol=0.5)


def painted_glb(colour, size=4):
    """A one-triangle GLB whose base colour is a SIZE x SIZE picture of COLOUR, behind EXT_texture_webp as
    Pixal3D's clean-up writes it, with a second texture (a normal map) the material also names."""
    import io

    from PIL import Image

    from image_to_3dlab.glb_turn import build_glb, parse_glb

    doc, binary = parse_glb(tiny_glb(skinned=False))
    blob = bytearray(binary)
    for name, fill in (("albedo", colour), ("normal", (128, 128, 255))):
        out = io.BytesIO()
        Image.new("RGB", (size, size), fill).save(out, "WEBP", lossless=True)
        blob.extend(b"\0" * (-len(blob) % 4))
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(out.getvalue())})
        blob.extend(out.getvalue())
        doc["images"].append({"bufferView": len(doc["bufferViews"]) - 1, "mimeType": "image/webp", "name": name})
        doc["textures"].append({"sampler": 0, "extensions": {"EXT_texture_webp": {"source": len(doc["images"]) - 1}}})
    doc["extensionsUsed"] = ["EXT_texture_webp"]
    doc["materials"] = [{"name": "hand", "pbrMetallicRoughness": {"baseColorTexture": {"index": 1}},
                         "normalTexture": {"index": 2}}]
    doc["buffers"][0]["byteLength"] = len(blob)
    return build_glb(doc, bytes(blob))


def test_part_paint_reads_the_base_colour_at_each_face():
    _, _, part = hh.read_part(painted_glb((184, 130, 100)))
    assert np.allclose(hh.part_paint(part), [[184, 130, 100]], atol=1)
    _, _, plain = hh.read_part(tiny_glb(skinned=False, with_image=False))
    assert hh.part_paint(plain) is None                       # no picture: nothing to match


def test_retinted_material_maps_only_the_base_colour_and_writes_through_regraft():
    from image_to_3dlab.glb_turn import parse_glb

    old = mixed((190, 163, 145), (62, 58, 60), 1.0)
    new = mixed((184, 130, 100), (20, 18, 19), 1.0, seed=1)
    _, _, hand = hh.read_part(painted_glb((184, 130, 100)))
    hand["material"] = hh.retinted(hand["material"], hh.tone_curves(new, old))
    assert np.abs(hh.part_paint(hand)[0] - [190, 163, 145]).max() < 6
    template = tiny_glb()
    _, _, body = hh.read_part(template)
    hand.update(dense=np.array([[0.0, 1.0]] * 3))
    doc, _ = parse_glb(hh.regraft_glb(template, [hh.finish_part(body), hh.finish_part(hand)]))
    material = doc["materials"][doc["meshes"][0]["primitives"][1]["material"]]
    normal = doc["textures"][material["normalTexture"]["index"]]
    assert doc["images"][normal["extensions"]["EXT_texture_webp"]["source"]]["name"] == "normal"   # kept as it was
    _, _, again = hh.read_part(hh.regraft_glb(template, [hh.finish_part(hand)]))
    assert np.abs(hh.part_paint(again)[0] - [190, 163, 145]).max() < 6


def test_old_hand_faces_are_the_ones_the_cut_takes():
    positions = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0.0, -2, 0], [1, -2, 0], [0, -3, 0]])
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    bone = np.array([0, 0, 0, 1, 1, 1])
    plan = {"arm": [1], "centre": np.array([0.0, -2, 0]), "reach": 5.0, "cut": np.array([0.0, -1, 0]),
            "axis": np.array([0.0, -1, 0])}
    assert hh.old_hand_faces(positions, faces, bone, {"right": plan}).tolist() == [False, True]


def test_top_weights_fill_four_pairs_for_a_skeleton_of_two_bones():
    # a two-bone test skeleton wrote two joints a vertex into glTF's VEC4: the file read back garbage
    joints, weights = hh.top_weights(np.array([[0.25, 0.75], [1.0, 0.0]]))
    assert joints.shape == weights.shape == (2, 4)
    assert joints[0, :2].tolist() == [1, 0] and np.allclose(weights.sum(axis=1), 1)


def test_drawing_paint_reads_the_subject_from_the_kept_cut_out(tmp_path):
    from PIL import Image

    Image.new("RGB", (8, 8), (128, 128, 128)).save(tmp_path / "d.png")
    cut = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    cut.paste((190, 163, 145, 255), (2, 2, 6, 6))
    cut.save(tmp_path / "d__matted.png")
    paint = hh.drawing_paint(tmp_path / "d.png")
    assert paint.shape == (16, 3) and np.allclose(paint, [190, 163, 145])      # the grey around it left out
    assert hh.drawing_paint(tmp_path / "gone.png") is None


# --- the drawn hand's colour against the picture's (round 32) ---------------------------------------------------
# The Arkan-Duellant's picture shows a black glove; every drawing the picture editor made of it showed a bare hand, the
# stage kept them by their finger count alone, and the finished figure got skin-coloured hands (D300).

SKIN = (224, 172, 140)       # a stylized skin tone
GLOVE = (28, 28, 32)         # a black glove


def pixels(*colours):
    """RGB rows: COLOURS as (rgb, count) pairs."""
    return np.concatenate([np.tile(np.array(c, float), (n, 1)) for c, n in colours])


def test_hand_colour_tells_a_black_glove_from_bare_skin():
    glove = hh.hand_colour(pixels((GLOVE, 900), ((70, 70, 80), 100)))           # with its sheen
    skin = hh.hand_colour(pixels((SKIN, 950), ((140, 90, 70), 50)))             # with the shade between the fingers
    assert glove["skin"] < hh.GLOVE_SKIN <= skin["skin"]
    verdict = hh.colour_check(glove, skin)
    assert not verdict["ok"] and verdict["de"] > hh.HAND_DE_LIMIT and "black" in verdict["why"]
    assert hh.colour_check(glove, hh.hand_colour(pixels(((45, 45, 52), 1000))))["ok"]     # the same glove, lit flat
    assert hh.colour_check(skin, hh.hand_colour(pixels(((240, 196, 168), 1000))))["ok"]   # the same skin, lighter
    assert hh.hand_colour(pixels((SKIN, 5))) is None                                     # too few pixels to tell


def test_without_the_pictures_hand_the_colour_check_passes_every_drawing():
    assert hh.colour_check(None, hh.hand_colour(pixels((SKIN, 500))))["ok"]


def test_colour_words_name_a_glove_plainly():
    def words(rgb):
        return hh.colour_words(hh.to_lab([rgb])[0])

    assert words(GLOVE) == "black"
    assert words((120, 20, 25)) == "dark red"
    assert words((110, 70, 40)) == "brown"
    assert words((235, 235, 235)) == "white"
    assert words((40, 70, 170)) == "dark blue"
    assert words((70, 120, 230)) == "blue"


def test_the_prompt_asks_to_keep_a_glove_and_never_says_skin():
    gloved = hh.hand_prompt("right", glove="black")
    assert "black glove" in gloved and "no bare skin" in gloved and "skin like in the reference" not in gloved
    assert "thumb on the right side" in gloved
    assert hh.hand_prompt("right", "red mittens.", glove="black").count("red mittens.") == 1   # the caller's words
    assert hh.hand_prompt("left") == hh.HAND_PROMPT.format(side="left", thumb="left", other="right",
                                                           surface=hh.BARE_SURFACE, look=hh.DEFAULT_LOOK)


def test_the_pictures_hand_is_the_figures_hand_projected_and_cut_to_the_subject():
    subject = np.zeros((100, 100), bool)
    subject[10:90, 30:70] = True                                   # the sleeve above, the hand below
    ys, xs = np.mgrid[50:80, 35:60]                                # the old hand's points past the wrist, projected
    mask = hh.picture_hand_mask(xs.ravel()[::5].astype(float), ys.ravel()[::5].astype(float), subject)
    assert mask[52:78, 37:56].mean() > 0.95                        # sparse points fill the hand ...
    assert not mask[:48].any() and not mask[:, :33].any()          # ... and it grows no farther: not the sleeve
    assert not mask[:, 70:].any()                                  # nothing off the subject


def test_a_drawings_hand_is_below_its_sleeve():
    mask = hand_mask().astype(bool)                                # sleeve rows 0-60, palm to 200, fingers to 320
    rows = np.nonzero(hh.drawing_hand_mask(mask).any(axis=1))[0]
    assert rows.min() >= 140 and rows.max() == 320
    assert (hh.drawing_hand_mask(mask) <= mask).all()


def test_a_new_hand_keeps_its_old_hands_share_of_the_game_figure():
    # #313: the Beschwoerer's built hands, spared by the game step's thinning at the figure's density, kept 2,547 of
    # its 14,000 triangles (its old hands 277) and its chest and shoulders were thinned 1,331 -> 610
    assert hh.hand_budget(1434, 40010, 14000) == 502          # what an even thinning leaves the old hand
    assert hh.hand_budget(0, 40010, 14000) == 1
    # the clean-up whose hand below the cut keeps the budget: rounded up to FACES_STEP, never under the least
    assert hh.budget_size(300, 0.25) == 1500
    assert hh.budget_size(400, 0.25) == 2000
    assert hh.budget_size(10, 0.25) == hh.LEAST_HAND_FACES


def test_a_hand_whose_fingers_merge_is_cleaned_up_finer_step_by_step():
    assert hh.finer_size(1000, 20000) == 1500
    assert hh.finer_size(1500, 20000) == 2500                  # 2,250 rounded up to FACES_STEP
    assert hh.finer_size(15000, 20000) == 20000                # never past the reference clean-up
    assert hh.finer_size(20000, 20000) is None


def test_a_drawn_hand_lighter_than_the_pictures_is_matched_to_the_pictures_tone():
    # the Waechter's drawing drew the dark gauntlet silver (its hand L* 60.3, the picture's 51.9, v17a's 45-52): the
    # new hands were painted to the drawing and lit 13 colour patches (A8 round 34, helper handpaint)
    import pytest

    assert hh.drawn_tone_shift({"lab": [51.9, 2.0, 3.0]}, {"lab": [60.3, 1.0, 1.0]}) == pytest.approx(-8.4)
    assert hh.drawn_tone_shift(None, {"lab": [60.3, 1.0, 1.0]}) == 0.0
    assert hh.drawn_tone_shift({"lab": [51.9, 2.0, 3.0]}, None) == 0.0
    rgb = np.array([[150, 140, 130], [90, 80, 70], [200, 190, 180]] * 20, float)
    moved = hh.to_lab(hh.shifted_paint(rgb, -8.4))
    assert np.median(moved[:, 0]) == pytest.approx(np.median(hh.to_lab(rgb)[:, 0]) - 8.4, abs=0.3)
    assert np.allclose(np.median(moved[:, 1:], axis=0), np.median(hh.to_lab(rgb)[:, 1:], axis=0), atol=1.0)
    assert hh.shifted_paint(rgb, 0.0) is rgb


def pictured_material(rgb):
    """A material (document, binary, index), as `read_part` gives it, whose base colour is the picture RGB (H x W x 3)."""
    import io

    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(np.asarray(rgb, np.uint8), "RGB").save(out, "PNG")
    png = out.getvalue()
    doc = {"asset": {"version": "2.0"}, "buffers": [{"byteLength": len(png)}],
           "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(png)}],
           "images": [{"bufferView": 0, "mimeType": "image/png", "name": "albedo"}], "textures": [{"source": 0}],
           "materials": [{"name": "hand", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]}
    return doc, png, 0


def plate(top_z, bottom_z, top_uv, bottom_uv, picture):
    """A hand as a plate over x, y in 0..1: its back (normal +z) at TOP_Z, its palm (normal -z) at BOTTOM_Z, each side
    mapped by its own (u0, v0, u_span, v_span) into PICTURE."""
    corners = np.array([[0.0, 0.0], [1, 0], [1, 1], [0, 1]])
    positions = np.vstack([np.c_[corners, np.full(4, top_z)], np.c_[corners, np.full(4, bottom_z)]])
    uvs = np.vstack([[u + su * x, v + sv * y] for (u, v, su, sv) in (top_uv, bottom_uv) for x, y in corners])
    normals = np.repeat([[0.0, 0, 1], [0.0, 0, -1]], 4, axis=0)
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]])
    return {"positions": positions, "faces": faces, "normals": normals, "uvs": uvs,
            "material": pictured_material(picture)}


GLOVE, RUNE, BUILT = (20, 20, 26), (40, 200, 255), (15, 15, 15)


def test_markings_are_the_vivid_minority_of_a_hands_paint():
    # the Sturmmagier's glowing blue rune on its black glove (round 34): a marking; the glove's grey shading is not, and
    # a second colour covering half the hand is the hand's own (bare fingers, a two-tone glove), which the drawing keeps
    rune = np.array([GLOVE] * 95 + [RUNE] * 5, float)
    assert hh.markings(rune).sum() == 5 and hh.markings(rune)[-5:].all()
    assert not hh.markings(np.array([GLOVE] * 90 + [(70, 70, 74)] * 10, float)).any()
    assert not hh.markings(np.array([GLOVE] * 50 + [(200, 40, 40)] * 50, float)).any()


def test_carried_markings_land_on_the_built_hands_side_that_faces_the_same_way():
    # the old hand's rune on its back (x 0.6-0.9, y 0.2-0.5) goes onto the built hand's back there; its palm, nearer
    # to the old back than to the old palm, stays as built: a marking only crosses to a side facing the same way
    old_picture = np.zeros((64, 64, 3), np.uint8) + np.array(GLOVE, np.uint8)
    old_picture[int(0.23 * 64):int(0.50 * 64), int(0.29 * 64):int(0.41 * 64)] = RUNE
    old = plate(0.01, -0.01, (0.05, 0.05, 0.4, 0.9), (0.55, 0.05, 0.4, 0.9), old_picture)
    samples = hh.hand_samples(old)
    assert samples is not None and samples["mark"].any()
    new = plate(0.02, 0.005, (0.05, 0.05, 0.9, 0.4), (0.05, 0.55, 0.9, 0.4),
                np.zeros((64, 64, 3), np.uint8) + np.array(BUILT, np.uint8))
    material, painted = hh.carry_markings(new, samples, reach=0.1)
    assert painted > 0
    _, image = hh._base_texture(material[0], material[2])
    out = np.asarray(hh._picture(material[0], material[1], image).convert("RGB"), float)
    inside = out[int(0.16 * 64):int(0.22 * 64), int(0.64 * 64):int(0.80 * 64)]
    assert np.abs(inside.reshape(-1, 3).mean(axis=0) - RUNE).max() < 8         # the rune, on the back where it was
    assert np.abs(out[int(0.1 * 64):int(0.4 * 64), int(0.1 * 64):int(0.4 * 64)] - BUILT).max() < 2   # the rest: as built
    palm = out[int(0.55 * 64):, :]
    assert (palm[..., 2] - palm[..., 0] < 30).all()                            # nothing blue on the palm
    assert hh.carry_markings(new, {**samples, "mark": np.zeros_like(samples["mark"])}, reach=0.1)[1] == 0


HALO = (24, 56, 72)   # the rune's glow fading into the glove: a fifth of the way from GLOVE to RUNE


def test_a_markings_paler_glow_comes_along_where_it_rings_the_marking():
    # the Sturmmagier's rune came back a third of its size (round 34, a8hands2): only its vivid core counted as a
    # marking and the paler glow round it (about 20 L*a*b* from the glove) stayed behind. The glow next to the core
    # comes along; the same colour far from any marking, a grey highlight and the glove itself do not.
    points = np.array([[0.0, 0, 0], [0.002, 0, 0], [0.004, 0, 0], [0.05, 0, 0], [0.003, 0.001, 0], [0.001, 0.002, 0]]
                      + [[0.03 + 0.001 * i, 0.03, 0] for i in range(40)])
    colours = np.array([RUNE, HALO, HALO, HALO, (60, 60, 60), GLOVE] + [GLOVE] * 40, float)
    mark = hh.markings(colours)
    assert mark.tolist()[:6] == [True, False, False, False, False, False]
    halo = hh.marking_halo(points, colours, mark, reach=0.01)
    assert halo.tolist()[:6] == [False, True, True, False, False, False]
    assert not halo[6:].any()
    assert not hh.marking_halo(points, colours, np.zeros(len(colours), bool), reach=0.01).any()
    # hand_samples takes the glow along when given a reach, and only then
    old_picture = np.zeros((64, 64, 3), np.uint8) + np.array(GLOVE, np.uint8)
    old_picture[20:40, 20:40] = HALO
    old_picture[26:34, 26:34] = RUNE
    old = plate(0.01, -0.01, (0.0, 0.0, 1.0, 0.5), (0.0, 0.5, 1.0, 0.5), old_picture)
    core, ringed = hh.hand_samples(old), hh.hand_samples(old, halo_reach=0.2)
    assert ringed["mark"].sum() > 2 * core["mark"].sum() > 0


def test_the_built_hands_take_the_figures_own_lightness_when_it_agrees_with_the_picture():
    # the Waechter's built hands came out whitish (L* 65 against v17a's 47, the picture's gauntlet 52) with dark
    # blotches: matched to a drawing that drew the dark gauntlet silver (round 34, a8hands2). Their lightness goes to
    # the figure's own hands' when those agree with the picture's hand, else to the picture's; their spread is damped
    # toward the old hands' (blotches the old hand never had), never widened
    rng = np.random.default_rng(0)
    new = np.r_[rng.normal(65, 4, 950), rng.normal(35, 3, 50)]
    old = rng.normal(47, 3, 1000)
    level = hh.hand_level(new, old, picture=52.0)
    assert level["source"] == "figure" and level["to"] == pytest.approx(np.median(old))
    assert hh.TONE_LEVEL_GAIN <= level["gain"] < 1.0
    moved = hh.levelled_l(new, level)
    assert np.median(moved) == pytest.approx(47, abs=1.0)
    assert (moved < np.median(moved) - 20).mean() < 0.01
    far = hh.hand_level(new, old + 30, picture=52.0)     # an old hand far from the picture's: the picture's lightness
    assert far["source"] == "picture" and far["to"] == 52.0 and far["gain"] == 1.0
    assert hh.hand_level(new, None, picture=None) is None
    assert hh.hand_level(new, None, picture=52.0)["to"] == 52.0
    assert hh.hand_level(new, old[:5], picture=None) is None          # too few old samples to tell a tone
    assert hh.hand_level(rng.normal(47, 2, 500), old, picture=None)["gain"] == 1.0   # never widened
    # applied to a material: L* moved, a* and b* kept
    picture = np.zeros((8, 8, 3), np.uint8) + np.array((170, 160, 150), np.uint8)
    material = hh.levelled(pictured_material(picture), {"from": 66.0, "to": 47.0, "gain": 1.0, "source": "figure"})
    _, image = hh._base_texture(material[0], material[2])
    out = hh.to_lab(np.asarray(hh._picture(material[0], material[1], image).convert("RGB"), float).reshape(-1, 3))
    before = hh.to_lab(picture.reshape(-1, 3).astype(float))
    assert np.median(out[:, 0]) == pytest.approx(before[0, 0] - 19.0, abs=1.0)
    assert np.allclose(out[:, 1:], before[:, 1:], atol=2.5)
