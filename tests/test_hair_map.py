"""Tests for `image_to_3dlab/hair_map.py`: where a figure's hair is in its front picture.

A colour rule cannot tell a figure's hair from a collar of the same red that touches it (the Daemonenhexer's red rule
lit 48 % of the figure). These tests draw small figures: a skin face on a grey backdrop, hair round its top and sides
falling past the chin, and a collar and coat of the hair's very colour that touch the hair. The hair must be found,
the collar must stay dark.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from image_to_3dlab import hair_map as hm

REPO = Path(__file__).resolve().parents[1]

BACKDROP = (205, 207, 210)
SKIN = (214, 170, 140)
HAIR = (120, 28, 32)          # dark red hair ...
HAIR_DARK = (92, 20, 24)      # ... with darker strands
COLLAR = (124, 30, 34)        # the collar: the hair's very colour (delta E about 1) ...
COLLAR_EDGE = (60, 12, 14)    # ... behind a dark outline where it meets the hair


def _figure(width: int = 240, height: int = 420) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(picture, hair truth, collar and coat) of a small figure: face, hair falling past the chin on both sides,
    a collar and coat of the hair's colour touching the hair's ends."""
    image = Image.new("RGB", (width, height), BACKDROP)
    draw = ImageDraw.Draw(image)
    hair = Image.new("L", (width, height), 0)
    hdraw = ImageDraw.Draw(hair)
    cloth = Image.new("L", (width, height), 0)
    cdraw = ImageDraw.Draw(cloth)
    # the coat and collar: from below the chin down, the hair's colour, outlined
    cdraw.polygon([(70, 150), (170, 150), (200, 410), (40, 410)], fill=255)
    draw.polygon([(70, 150), (170, 150), (200, 410), (40, 410)], fill=COLLAR, outline=COLLAR_EDGE)
    draw.line([(70, 150), (40, 410)], fill=COLLAR_EDGE, width=2)
    draw.line([(170, 150), (200, 410)], fill=COLLAR_EDGE, width=2)
    # the hair: a cap over the head and two locks down beside the face, over the collar's top
    for shape in ([(72, 40), (168, 40), (176, 70), (64, 70)], [(60, 55), (84, 55), (86, 175), (58, 175)],
                  [(156, 55), (180, 55), (182, 175), (154, 175)]):
        hdraw.polygon(shape, fill=255)
        draw.polygon(shape, fill=HAIR)
    for x in range(60, 182, 5):         # strands: darker lines down the hair
        for y in range(40, 176):
            if hair.getpixel((x, y)):
                draw.point((x, y), fill=HAIR_DARK)
    # dark outlines where the locks lie over the collar
    for x0, x1 in ((58, 86), (154, 182)):
        draw.line([(x0, 175), (x1, 175)], fill=COLLAR_EDGE, width=2)
        draw.line([(x0, 150), (x0, 175)], fill=COLLAR_EDGE, width=1)
        draw.line([(x1, 150), (x1, 175)], fill=COLLAR_EDGE, width=1)
    # the face between the locks, the neck below it
    draw.ellipse([86, 62, 154, 150], fill=SKIN)
    draw.rectangle([104, 140, 136, 158], fill=SKIN)
    draw.ellipse([100, 92, 112, 98], fill=(40, 40, 40))     # eyes
    draw.ellipse([128, 92, 140, 98], fill=(40, 40, 40))
    truth = np.asarray(hair) > 0
    face = np.zeros(truth.shape, bool)
    face[62:151, 86:155] = True
    truth = truth & ~np.asarray(_face_mask(width, height))
    cloth_mask = (np.asarray(cloth) > 0) & ~(np.asarray(hair) > 0)
    return np.asarray(image), truth, cloth_mask


def _face_mask(width: int, height: int) -> np.ndarray:
    m = Image.new("L", (width, height), 0)
    d = ImageDraw.Draw(m)
    d.ellipse([86, 62, 154, 150], fill=255)
    d.rectangle([104, 140, 136, 158], fill=255)
    return np.asarray(m) > 0


def test_hair_touching_a_collar_of_its_colour_splits():
    picture, truth, cloth = _figure()
    result = hm.hair_map(picture)
    lit = result.mask
    recall = (lit & truth).sum() / truth.sum()
    on_cloth = (lit & cloth).sum() / cloth.sum()
    assert recall > 0.7, recall              # a lock over the collar is partly lost to it (0.77)
    assert on_cloth < 0.03, on_cloth          # the collar and coat, of the hair's colour, stay dark
    assert not (lit & _face_mask(*picture.shape[1::-1])).any()


def test_the_face_is_found_and_a_given_box_is_used():
    picture, truth, _ = _figure()
    found = hm.hair_map(picture)
    x0, y0, x1, _ = found.face
    assert 80 <= x0 <= 95 and 145 <= x1 <= 160 and 55 <= y0 <= 75
    given = hm.hair_map(picture, face_box=(86, 62, 155, 151))
    assert given.face == (86, 62, 155, 151)
    assert "face found from the skin" not in given.notes
    assert (given.mask & truth).sum() / truth.sum() > 0.7


def test_a_cut_out_alpha_is_the_figure():
    picture, _, _ = _figure()
    alpha = np.zeros(picture.shape[:2], np.uint8)
    alpha[30:300, 40:200] = 255
    result = hm.hair_map(picture, alpha)
    assert result.figure.sum() == (alpha > 127).sum()
    assert not result.mask[300:].any()


def test_backdrop_is_not_the_figure():
    picture, truth, cloth = _figure()
    figure = hm.figure_mask(hm.to_lab(picture))
    assert not figure[:20].any() and not figure[:, :20].any()
    assert figure[truth].mean() > 0.99 and figure[cloth].mean() > 0.99


def test_no_face_gives_an_empty_map_and_says_why():
    picture = np.full((200, 120, 3), BACKDROP, np.uint8)
    picture[40:180, 30:90] = HAIR
    result = hm.hair_map(picture)
    assert not result.mask.any()
    assert result.notes and "no face" in result.notes[0]


def test_score_counts_sure_pixels_only():
    truth = np.zeros((10, 10), np.uint8)
    truth[:5] = 255                      # 50 hair
    truth[5] = 128                       # 10 unsure: skipped
    traps = np.zeros((10, 10), bool)
    traps[8] = True                      # 10 traps
    mask = np.zeros((10, 10), bool)
    mask[:4] = True                      # 40 of the hair
    mask[5] = True                       # the unsure row: no harm
    mask[8, :2] = True                   # 2 trap pixels
    s = hm.score(mask, truth, traps)
    assert s["recall"] == 0.8
    assert s["precision"] == 40 / 42
    assert s["trap_share"] == 0.2


def test_script_writes_mask_overlay_and_scores(tmp_path):
    picture, truth, cloth = _figure()
    Image.fromarray(picture).save(tmp_path / "doll_front.png")
    Image.fromarray(np.where(truth, 255, 0).astype(np.uint8)).save(tmp_path / "doll_hair.png")
    Image.fromarray(np.where(cloth, 255, 0).astype(np.uint8)).save(tmp_path / "doll_traps.png")
    out = tmp_path / "out"
    run = subprocess.run([sys.executable, str(REPO / "scripts" / "hair_map.py"), str(tmp_path / "doll_front.png"),
                          "--out", str(out), "--score"], capture_output=True, text=True, cwd=REPO)
    assert run.returncode == 0, run.stderr
    mask = np.asarray(Image.open(out / "doll_front_hair.png"))
    assert mask.dtype == np.uint8 and mask.shape == truth.shape
    assert (out / "doll_front_overlay.jpg").exists()
    table = (out / "hair_map_scores.md").read_text(encoding="utf-8")
    assert "| doll |" in table and "recall" in table


def _feathered() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(picture, hair truth, feather) of a figure whose hair has a feather of its very colour sticking out past the
    skull, joined to it, its vane finely barred (the Nachtschwinge's feathers, round 33)."""
    image = Image.new("RGB", (240, 420), BACKDROP)
    draw = ImageDraw.Draw(image)
    draw.polygon([(70, 156), (170, 156), (200, 410), (40, 410)], fill=(60, 70, 110))       # a blue coat
    hair = Image.new("L", (240, 420), 0)
    hdraw = ImageDraw.Draw(hair)
    feather = Image.new("L", (240, 420), 0)
    colour = (34, 48, 40)
    for shape in ([(66, 34), (174, 34), (182, 74), (58, 74)], [(56, 54), (86, 54), (86, 132), (58, 132)],
                  [(154, 54), (184, 54), (182, 132), (154, 132)]):
        hdraw.polygon(shape, fill=255)
        draw.polygon(shape, fill=colour)
    vane = [(176, 60), (192, 44), (218, 24), (224, 32), (204, 54), (184, 72)]
    ImageDraw.Draw(feather).polygon(vane, fill=255)
    draw.polygon(vane, fill=colour)
    picture = np.asarray(image).copy()
    on_vane = (np.asarray(feather) > 0) & ~(np.asarray(hair) > 0)
    yy, xx = np.mgrid[:420, :240]
    picture[on_vane & ((xx + yy) % 3 == 0)] = (70, 92, 80)      # barbs: fine light and dark lines
    picture[on_vane & ((xx + yy) % 3 == 1)] = (24, 34, 28)
    image = Image.fromarray(picture)
    draw = ImageDraw.Draw(image)
    draw.ellipse([86, 62, 154, 150], fill=SKIN)
    draw.rectangle([104, 140, 136, 158], fill=SKIN)
    draw.ellipse([100, 92, 112, 98], fill=(40, 40, 40))
    draw.ellipse([128, 92, 140, 98], fill=(40, 40, 40))
    truth = (np.asarray(hair) > 0) & ~_face_mask(240, 420)
    return np.asarray(image), truth, on_vane


def test_a_finely_barred_feather_of_the_hairs_colour_past_the_skull_is_no_hair():
    picture, truth, feather = _feathered()
    result = hm.hair_map(picture)
    lit = result.mask
    assert (lit & feather).sum() / feather.sum() < 0.15      # the first version lit 78 % of it
    assert (lit & truth).sum() / truth.sum() > 0.85
    assert any("ornaments" in note for note in result.notes)


def test_the_faces_grey_shade_is_its_skin_through_soft_shading_only():
    tone = hm.to_lab(np.array([214.0, 170.0, 140.0]))
    lab = np.zeros((40, 30, 3))
    lab[:] = tone
    for y in range(20):                                   # rows 0-19: from a grey shadow softly to the lit skin
        t = y / 19
        lab[y] = (1 - t) * np.array([tone[0], 0.0, 0.0]) + t * tone
    lab[:, :6] = (tone[0] - 6, -2.0, -14.0)                # a bluish grey lock beside it, behind its outline
    skin = hm.skin_of(lab, tone)
    face = np.zeros(skin.shape, bool)
    face[25:35, 10:20] = True
    own = hm.own_skin(lab, skin, face, tone, np.ones(skin.shape, bool))
    assert own[:5, 10:].all()                             # the grey forehead is skin
    assert not own[:, :6].any()                           # the lock is not
    assert not skin[:5, 10:].any()                        # (the lit skin's test alone missed the forehead)


def test_sheen_is_a_lighter_paler_tone_of_the_hair_between_its_strands():
    hair = hm.to_lab(np.array([30.0, 16.0, 16.0]))
    tones = hm.to_lab(np.array([[78.0, 66.0, 74.0],       # the grey-violet reflection on black hair
                                [200.0, 196.0, 200.0],    # a white highlight
                                [150.0, 40.0, 50.0],      # a lit band of more colour: cloth
                                [12.0, 10.0, 10.0]]))     # darker than the hair: no sheen
    assert hm.sheen_of(tones, hair).tolist() == [True, True, False, False]
    strands = np.zeros((9, 30), bool)
    strands[:, 5:8] = strands[:, 16:19] = True
    between = hm._between(strands, 6)
    assert between[4, 10:14].all() and not between[4, 22:].any()
