"""Tests for `image_to_3dlab/batch_overview.py`: one picture for a whole batch, and only the real doubts in it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from test_figure_check import model_of
from test_motion_check import left_fist, on_the_thigh, person

from image_to_3dlab import batch_overview as bo
from image_to_3dlab import figure_check as fc


def checked(*results, figure=None) -> fc.Checked:
    return fc.Checked(Path("monk.glb"), list(results), {}, figure=figure)


def test_a_hint_the_raw_model_shows_too_is_no_doubt(monkeypatch):
    """The Sturmschuetze's and the Daemonenjaeger's spiky hair: "jagged outline" on the raw model and on the figure."""
    figure = person()
    hint = fc.Result("jagged outline", "look", 0.9, "-", "12 notches")
    asked = []

    def before(there, head, views):
        asked.append(there)
        return [fc.Result("jagged outline", "look", before.value, "-", "")]

    monkeypatch.setattr(fc, "_head_checks", before)
    found = checked(hint, fc.Result("open edges", "info", 40, "-", ""), figure=figure)
    found.head = fc.find_head(figure)
    raw = model_of(figure.model.positions * 0.5 + 3, figure.model.faces)
    before.value = 0.8
    assert bo.doubts(found, raw) == []
    assert np.allclose(asked[0].model.positions, figure.model.positions)                # measured in the figure's frame
    before.value = 0.1
    assert [w for w, _ in bo.doubts(found, raw)] == ["the head's outline is more jagged than the raw model's"]


def test_every_fault_is_told_in_plain_words():
    found = bo.doubts(checked(fc.Result("holes in motion", "fail", 31, "0", ""),
                              fc.Result("skin in motion", "fail", 563, "-", "skin is drawn into spikes between ..."),
                              fc.Result("fingers", "look", "left hand 3 (fewer at every slant too)", "-", "")),
                      game={"colour_check": {"patches": ["back"]}, "problems": ["2 materials"]})
    assert [w for w, _ in found] == [
        "31 see-through pixels when it moves", "skin is drawn into spikes between ...",
        "fingers missing or grown together (left hand 3 (fewer at every slant too))",
        "1 patch(es) in another colour than the raw model", "2 materials"]


def test_a_finger_too_many_is_looked_at_and_says_where_it_comes_from():
    six = [5] * 6 + [4] * 10
    raw = fc.fingers(None, cuts={"left": six, "right": six}, raw_cuts={"left": six, "right": six})
    made = fc.fingers(None, cuts={"left": six, "right": six}, raw_cuts={"left": [4] * 16, "right": [4] * 16})
    assert [w for w, _ in bo.doubts(checked(raw))] == [
        ("a hand with a finger too many (left hand 5, right hand 5; the raw model shows the same: make the raw model "
         "anew)")]
    assert [w for w, _ in bo.doubts(checked(made))] == [
        "a hand with a finger too many (left hand 5, right hand 5; the raw model shows 4 there: AssetFurnace made it)"]


def test_a_torn_hand_is_not_called_a_hand_with_a_finger_too_many():
    """The Eisenmoench before the repair: its right hand showed five pieces, for half of it hung on the thigh's bone."""
    torn = fc.Result("skin in motion", "fail", 563, "-", "skin is drawn into spikes between the left hand and left thigh")
    found = bo.doubts(checked(fc.Result("fingers", "fail", "right hand 5", "-", ""), torn))
    assert [r for _, r in found] == [torn]


def test_the_overview_shows_every_figure_with_the_doubtful_ones_first(tmp_path):
    def tiles(*colours):
        out = {}
        for k, colour in enumerate(colours):
            file = tmp_path / f"{colour}_{k}.png".replace("#", "")
            Image.new("RGB", (40, 40), colour).save(file)
            out[f"tile {k}"] = str(file)
        return out

    good = {"name": "good", "verdict": "ready", "why": "", "facts": "14,200 triangles", "tiles": tiles(*["#00ff00"] * 4)}
    entries = [good | {"name": f"good_{i}"} for i in range(3)] + [
        {"name": "monk", "verdict": "look", "why": "skin is drawn into spikes " * 20, "facts": "",
         "tiles": tiles(*["#ff00ff"] * 5)},
        {"name": "guard", "verdict": "failed", "why": "no skeleton", "facts": "", "tiles": {"raw": None}}]
    path = bo.overview(tmp_path / "report/overview.jpg", entries, "3 ready, 1 to look at: monk, 1 failed: guard", tile=60)
    picture = np.asarray(Image.open(path)).astype(int)
    pink = (picture[..., 0] > 200) & (picture[..., 2] > 200) & (picture[..., 1] < 90)
    green = (picture[..., 1] > 200) & (picture[..., 0] < 90)
    assert pink.sum() > 5 * 40 * 40 * 0.7 and green.sum() > 12 * 40 * 40 * 0.7              # every tile, the fifth too
    assert np.nonzero(pink)[0].max() < np.nonzero(green)[0].max()                            # the doubt above the good


def test_the_doubts_place_is_shown_close_up(tmp_path):
    figure = person()
    figure = on_the_thigh(figure, left_fist(figure))
    result = fc.Result("fingers", "look", "left hand 4 in 3 of 16 cuts, right hand 3 (fewer at every slant too)", "-", "")
    found = checked(result, figure=figure)
    tile = fc.draw(figure, "x", (0, 0, 1), (0, 0.8, 0), 1.0, 20)
    found.views = {"hands": {"left hand outside": tile, "right hand outside": tile, "right hand inside": tile}}
    assert bo.close_picture(found, [("", result)]).size == (40, 20)                          # the right hand's two views
    assert bo.close_picture(found, [("", None)]) is None
