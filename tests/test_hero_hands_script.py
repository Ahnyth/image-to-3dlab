"""The Hero hands command's own logic: what it checks before starting, and the licence record it keeps.

The heavy steps (the picture editor, Pixal3D, its clean-up) run real models and are exercised by hand; these pin
the cheap parts that decide whether a run starts at all and what its result's licence record says.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts import hero_hands


def test_hero_hands_stops_before_any_work_when_a_part_is_missing(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(hero_hands, "needed_parts", lambda: {"Pixal3D (3D models)": tmp_path / "gone"})
    monkeypatch.setattr(hero_hands, "picture_engine",
                        lambda: (None, "the picture editor (FLUX.2 klein, edit mode) is not set up"))
    code = hero_hands.main([str(tmp_path / "rigged.glb"), str(tmp_path / "front.png"), "--out", str(tmp_path / "run")])
    err = capsys.readouterr().err
    assert code == 2
    assert "Pixal3D (3D models)" in err and "picture editor" in err and "nothing was downloaded" in err
    assert not (tmp_path / "run").exists()                   # nothing started, nothing written


def test_a_builds_drawing_joins_the_licence_ancestry(tmp_path):
    from image_to_3dlab.provenance import write_derived_sidecar

    # shaped as viewer/image_api.provenance writes it: "output" is a bare file name, and it once stopped the run
    drawing = {"schema_version": 1, "kind": "generated-image", "model": {"id": "flux2-klein-4b"},
               "license": {"name": "Apache-2.0", "classification": "commercial-clear",
                           "inherited_by_derivatives": "yours"}, "output": "right_draw_s3.png"}
    (tmp_path / "right_draw_s3.provenance.json").write_text(json.dumps(drawing))
    record = hero_hands._picture_record(tmp_path / "right_draw_s3_b42.glb")
    assert record["classification"] == "commercial-clear" and record["license"]["name"] == "Apache-2.0"
    assert hero_hands._picture_record(tmp_path / "left_draw_s1_b7.glb") is None
    model, result = tmp_path / "rigged.glb", tmp_path / "rigged_hands.glb"
    model.write_bytes(b"a")
    result.write_bytes(b"b")
    source = {"license": {"name": "MIT"}, "output": {"classification": "commercial-clear"}}
    sidecar = write_derived_sidecar(model, result, operation="hero_hands", source_record=source,
                                    component_records=[record])
    written = json.loads(sidecar.read_text(encoding="utf-8"))
    assert written["output"]["classification"] == "commercial-clear"
    assert "Apache-2.0" in written["license"]["name"] and written["components"][0]["license"] == "Apache-2.0"


def test_the_defaults_are_round_22s_tested_ones():
    # 2 of 8 drawings had five digits, and both seeds built them right (round 22 of the AssetFurnace Support notes)
    assert (hero_hands.TRIES, hero_hands.KEEP, hero_hands.SEEDS) == (8, 2, (42, 7))


def test_a_build_with_a_hole_for_a_palm_is_not_kept(tmp_path):
    # Pixal3D built the Waechter's first gauntlet as a plate round an empty inside: five digits and a thumb, and a
    # hole where the palm should be, which showed on the figure
    raw = tmp_path / "right_draw_s3_b42.glb"
    counted = raw.with_suffix(".count.json")
    five = {"digits": 5, "thumbs": 1, "ok": True, "per_view": [5, 3, 2]}
    counted.write_text(json.dumps({**five, "hollow": 0.184}))
    assert not hero_hands.build_count(raw)["kept"]
    counted.write_text(json.dumps({**five, "hollow": 0.0}))
    assert hero_hands.build_count(raw)["kept"]
    counted.write_text(json.dumps({**five, "ok": False, "digits": 4, "hollow": 0.0}))
    assert not hero_hands.build_count(raw)["kept"]


def test_each_model_takes_the_hand_at_the_size_its_density_asks(monkeypatch, tmp_path):
    from tests.test_hero_hands import tiny_glb

    raw, reference = tmp_path / "right_draw_s3_b42.glb", tmp_path / "right_draw_s3_b42_clean20k.glb"
    raw.write_bytes(tiny_glb(skinned=False))                    # one triangle
    asked = []
    monkeypatch.setattr(hero_hands, "clean_hand", lambda run, path, faces: asked.append(faces) or tmp_path / "c.glb")
    hand = {"raw": raw, "reference": reference}
    assert hero_hands.glb_faces(raw) == 1
    assert hero_hands.hand_size(None, hand, 3000, rigged=True) == raw           # not finer than the raw build
    hand["raw_faces"] = 960058                                                  # a real raw build's size
    assert hero_hands.hand_size(None, hand, 3000, rigged=False) == tmp_path / "c.glb" and asked == [3000]
    # --hand-detail 0: as before the option, the reference clean-up for the rigged model, the raw for the others
    assert hero_hands.hand_size(None, hand, None, rigged=True) == reference
    assert hero_hands.hand_size(None, hand, None, rigged=False) == raw


def test_a_build_whose_wrist_will_not_close_is_not_kept(tmp_path):
    # the Waechter's gauntlet build (drawing 3, seed 7) counted five digits and a thumb with a solid palm, but at the
    # figure's cut its wrist was open plates: the stitch closed a seventh of it; the next build is tried instead
    import argparse

    folder = tmp_path / "hands"
    folder.mkdir()
    five = {"digits": 5, "thumbs": 1, "ok": True, "per_view": [5, 3, 2], "hollow": 0.0}
    four = {**five, "digits": 4, "ok": False}
    for name, count in (("right_draw_s3_b7", five), ("right_draw_s3_b42", four), ("right_draw_s6_b7", four),
                        ("right_draw_s6_b42", five)):
        (folder / f"{name}.glb").write_bytes(b"built")                    # built already: nothing is run
        (folder / f"{name}.count.json").write_text(json.dumps(count))
    run = hero_hands.Run(tmp_path)
    args = argparse.Namespace(seeds=[7, 42])
    drawings = [folder / "right_draw_s3.png", folder / "right_draw_s6.png"]
    asked = []

    def fits(raw):
        asked.append(raw.name)
        return 0.13 if "s3" in raw.name else 0.99

    assert hero_hands.build_hand(run, "right", drawings, folder, args, fits) == folder / "right_draw_s6_b42.glb"
    assert asked == ["right_draw_s3_b7.glb", "right_draw_s6_b42.glb"]
    assert "closes only 13%" in (tmp_path / "run.log").read_text(encoding="utf-8")


def test_both_hands_of_one_build_share_one_clean_up(tmp_path):
    # a left hand mirrored from the right asked for 33k faces where the right asked for 32k: two clean-ups of one build
    one, other = tmp_path / "right_draw_s6_b42.glb", tmp_path / "left_draw_s2_b7.glb"
    hands = {"right": {"raw": one, "area": 0.08}, "left": {"raw": one, "area": 0.085}}
    sizes = hero_hands.clean_sizes(35000, hands, 1.0)
    assert sizes["right"] == sizes["left"] == 3000
    hands["left"]["raw"] = other                                              # --left own: a build of its own
    assert hero_hands.clean_sizes(35000, hands, 1.0) == {"right": 3000, "left": 3000}
    hands["left"]["area"] = 0.2
    assert hero_hands.clean_sizes(35000, hands, 1.0) == {"right": 3000, "left": 7000}
    assert hero_hands.clean_sizes(35000, hands, 0.0) == {"right": None, "left": None}


def test_a_step_that_always_runs_forgets_its_old_notes(tmp_path):
    run = hero_hands.Run(tmp_path)
    run.current = "check"
    run.flag("the grafted right hand counts 5 digits and 2 thumb(s)")
    run.current = "draw"
    run.flag("the picture editor failed on seed 3")
    again = hero_hands.Run(tmp_path)                          # a rerun reads the notes back from disk ...
    hero_hands.fresh(again, "check")                          # ... and the check runs again
    assert again.unsure == ["the picture editor failed on seed 3"]
    assert "check" not in json.loads((tmp_path / "unsure.json").read_text(encoding="utf-8"))


def drawn(tmp_path, colour, name="right_draw_s2"):
    """A drawing on grey and the cut-out Pixal3D keeps beside it: COLOUR where the subject is."""
    from PIL import Image

    picture = Image.new("RGB", (8, 8), (128, 128, 128))
    picture.paste(colour, (2, 2, 6, 6))
    picture.save(tmp_path / f"{name}.png")
    cut = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    cut.paste((*colour, 255), (2, 2, 6, 6))
    cut.save(tmp_path / f"{name}__matted.png")
    return tmp_path / f"{name}.png"


def test_the_new_hands_take_their_drawings_tone(monkeypatch, tmp_path):
    # the summoner (round 28 of the AssetFurnace Support notes): Pixal3D's clean-up painted the new skin 59/17/24
    # (L*a*b*) where the drawing and the figure's own hands were 69/7/13
    from image_to_3dlab import hero_hands as hh
    from tests.test_hero_hands import painted_glb

    _, _, built = hh.read_part(painted_glb((184, 130, 100)))
    _, _, both = hh.read_part(painted_glb((184, 130, 100)))
    monkeypatch.setattr(hh, "TONE_LEAST_FACES", 1)
    run = hero_hands.Run(tmp_path)
    figure = np.array([[190.0, 163, 145]])
    toned = hero_hands.match_paint(run, tmp_path / "figure_hands.glb", built, drawn(tmp_path, (190, 163, 145)), both,
                                   figure)
    medians = toned["paint_lab_median"]
    assert toned["paint"] == "matched"
    assert np.abs(np.subtract(medians["matched"], medians["drawing"])).max() < 2
    assert np.abs(np.subtract(medians["built"], medians["drawing"])).max() > 8
    assert medians["figure"] == np.round(hh.to_lab(figure)[0], 1).tolist()      # reported beside it
    assert "the drawing's" in (tmp_path / "run.log").read_text(encoding="utf-8")


def test_hands_without_paint_to_match_are_kept(tmp_path):
    from image_to_3dlab import hero_hands as hh
    from tests.test_hero_hands import tiny_glb

    _, _, plain = hh.read_part(tiny_glb(skinned=False, with_image=False))
    run = hero_hands.Run(tmp_path)
    kept = hero_hands.match_paint(run, tmp_path / "f.glb", plain, drawn(tmp_path, (190, 163, 145)), dict(plain))
    assert kept["paint"].startswith("kept")


def test_a_build_names_its_drawing():
    assert hero_hands.drawing_of(Path("hands/right_draw_s2_b42.glb")) == Path("hands/right_draw_s2.png")
    assert hero_hands.drawing_of(Path("hands/left_draw_s10_b7_clean6500.glb")).name.startswith("left_draw_s10")


def test_a_drawing_is_kept_only_when_its_hand_has_the_pictures_colour(tmp_path, monkeypatch):
    # the Arkan-Duellant's black glove came back as a bare hand from every drawing, and the finger count kept them;
    # the colour of each drawing's hand is now held against the picture's (round 32)
    from types import SimpleNamespace

    import image_api

    from image_to_3dlab import hero_hands as hh

    for name in ("resolve_weights", "resolve_vision"):
        monkeypatch.setattr(image_api, name, lambda engine: None)
    glove = {"lab": [15.3, 0.5, -1.3], "skin": 0.0, "pixels": 1732}
    skin = {"lab": [70.0, 14.0, 22.0], "skin": 0.9, "pixels": 9000}
    prompt = hh.hand_prompt("right", None, "black")
    (tmp_path / "right_reference.png").write_bytes(b"made before")
    for seed, colour in ((1, skin), (2, {**glove, "lab": [24.0, 1.0, -2.0]}), (3, skin)):
        drawing = tmp_path / f"right_draw_s{seed}.png"
        drawing.write_bytes(b"drawn before")
        drawing.with_suffix(".provenance.json").write_text(json.dumps({"prompt": prompt}))
        drawing.with_suffix(".count.json").write_text(json.dumps(
            {"digits": 5, "thumbs": 1, "ok": True, "rule": "cleft", "colour": colour}))
    said = []
    run = SimpleNamespace(say=said.append, flag=said.append)
    args = SimpleNamespace(look=None, tries=3, keep=2)
    kept, missed = hero_hands.draw_hands(run, "right", tmp_path / "up.png", tmp_path, args, None, glove)
    assert [p.name for p in kept] == ["right_draw_s2.png"]
    assert [p.name for p in missed] == ["right_draw_s1.png", "right_draw_s3.png"]
    assert any("black glove" in line for line in said)


def test_a_drawing_made_with_another_prompt_is_stale(tmp_path):
    # a rerun after the prompt changed (a glove asked for) must not keep the bare hands drawn before
    drawing = tmp_path / "right_draw_s1.png"
    drawing.write_bytes(b"drawn")
    assert not hero_hands.stale(drawing, "any")                      # no licence record: nothing to compare
    drawing.with_suffix(".provenance.json").write_text(json.dumps({"prompt": "bare hand"}))
    assert hero_hands.stale(drawing, "black glove") and not hero_hands.stale(drawing, "bare hand")


def test_a_coarse_clean_up_off_its_builds_frame_gives_way_to_a_finer_one(tmp_path, monkeypatch):
    # the Arkan-Duellant's glove build cleaned up to 3,000 faces sat 3.7 % off its build (allowed 3 %): the thin
    # fingers shrank under the decimation, and the chain's hands stage stopped (round 32); a finer clean-up is made
    # instead, and one off at every size up to the reference still stops the stage
    from types import SimpleNamespace

    from image_to_3dlab import pixal3d_native as native

    asked = []

    def replay_command(dump, replay, faces, atlas):
        asked.append(faces)
        return [str(replay), str(faces)]

    def run_command(command, required=True):
        Path(command[0]).write_bytes(command[1].encode())
        return True

    monkeypatch.setattr(native, "replay_command", replay_command)
    monkeypatch.setattr(native, "convert_replay_glb", lambda data: data)
    monkeypatch.setattr(native, "glb_bounds", lambda data: data)
    monkeypatch.setattr(native, "frame_problem", lambda built, clean: "3.7% off" if clean == b"3000" else None)
    run = SimpleNamespace(run=run_command, say=lambda line: None, flag=lambda line: None)
    raw = tmp_path / "right_draw_s2_b42.glb"
    raw.write_bytes(b"raw")
    assert hero_hands.clean_hand(run, raw, 3000).name == "right_draw_s2_b42_clean6k.glb" and asked == [3000, 6000]
    monkeypatch.setattr(native, "frame_problem", lambda built, clean: "off")
    other = tmp_path / "right_draw_s3_b42.glb"
    other.write_bytes(b"raw")
    with pytest.raises(SystemExit):
        hero_hands.clean_hand(run, other, 3000)


def _builds_and_checks(tmp_path, counts_by_try):
    """A fake build queue per source and a fake chain count per graft: try N's count is COUNTS_BY_TRY[N - 1]."""
    queue = {side: [tmp_path / f"{side}_draw_s{s}_b{seed}.glb" for s in (2, 3) for seed in (42, 7)]
             for side in ("right", "left")}
    grafted = []

    def build(source, rejected):
        return next((b for b in queue[source] if b not in rejected), None)

    def graft(chosen):
        grafted.append(dict(chosen))
        return tmp_path / f"figure_{len(grafted)}.glb"

    def check(figure):
        counts = counts_by_try[int(figure.stem.rsplit("_", 1)[1]) - 1]      # a side's count, or (4, cuts showing it)
        text = ", ".join(f"{side} hand {n}" for side, n in counts.items())
        ok = {side: n == 4 if isinstance(n, int) else n[1] >= 2 for side, n in counts.items()}
        return all(ok.values()) and len(counts) == 2, text, ok

    return queue, grafted, build, graft, check


def test_a_build_the_chains_finger_count_would_drop_is_swapped_for_the_next(tmp_path):
    # round 32: the chain dropped the Arkan-Duellant's hand stage, 3 and 3 per cut where a five-digit hand shows 4;
    # the same drawing and seed built alone counted 4 and 4, so Pixal3D's build differs from run to run, and the
    # stage handed on a build with two glove fingers fused
    queue, grafted, build, graft, check = _builds_and_checks(
        tmp_path, [{"left": 3, "right": 3}, {"left": 4, "right": 4}])
    run = hero_hands.Run(tmp_path / "run")
    chosen, tries = hero_hands.counted_builds(run, ["right"], {"right": "right", "left": "right"}, build, graft,
                                              check)
    assert chosen == {"right": queue["right"][1]} and tries == 2
    assert [g["right"] for g in grafted] == queue["right"][:2]
    log = (tmp_path / "run" / "run.log").read_text(encoding="utf-8")
    assert "right_draw_s2_b42.glb" in log and "left hand 3, right hand 3" in log and "2 build(s)" in log


def test_with_own_left_hands_only_the_side_that_counts_wrong_takes_its_next_build(tmp_path):
    queue, grafted, build, graft, check = _builds_and_checks(
        tmp_path, [{"left": 3, "right": 4}, {"left": 5, "right": 4}, {"left": 4, "right": 4}])
    run = hero_hands.Run(tmp_path / "run")
    chosen, tries = hero_hands.counted_builds(run, ["right", "left"], {"right": "right", "left": "left"}, build,
                                              graft, check)
    assert tries == 3 and chosen == {"right": queue["right"][0], "left": queue["left"][2]}
    assert {g["right"] for g in grafted} == {queue["right"][0]}            # the right build was kept throughout


def test_the_stage_stops_when_no_build_left_counts_as_the_chain_wants(tmp_path):
    _, grafted, build, graft, check = _builds_and_checks(tmp_path, [{"left": 3, "right": 3}] * 4)
    run = hero_hands.Run(tmp_path / "run")
    with pytest.raises(SystemExit, match="--seeds"):
        hero_hands.counted_builds(run, ["right"], {"right": "right", "left": "right"}, build, graft, check)
    assert len(grafted) == 4                                                # every build of both drawings tried


def test_the_cut_check_is_the_chains_own_finger_count(monkeypatch, tmp_path):
    from image_to_3dlab import figure_check as fc

    seen = []
    cuts = {"left": [3] * 16, "right": [3] * 12 + [4] * 4}
    monkeypatch.setattr(fc, "read_figure", lambda path: seen.append(path) or "figure")
    monkeypatch.setattr(fc, "finger_cuts", lambda figure: cuts)
    kept, why, ok = hero_hands.cut_check(tmp_path / "rigged_hands.glb")
    assert seen == [tmp_path / "rigged_hands.glb"]
    assert not kept and ok == {"left": False, "right": True} and "left hand 3, right hand 4" in why
    cuts["left"] = [3] * 15 + [4]              # the Arkan-Duellant's glove: its 4 in one cut alone (round 32)
    kept, why, ok = hero_hands.cut_check(tmp_path / "rigged_hands.glb")
    assert not kept and ok == {"left": False, "right": True} and "left hand 4 in 1 of 16 cuts" in why
    cuts["left"] = [3] * 14 + [4, 4]
    kept, _, ok = hero_hands.cut_check(tmp_path / "rigged_hands.glb")
    assert kept and ok == {"left": True, "right": True}


def test_a_side_whose_four_shows_in_one_cut_alone_takes_its_next_build(tmp_path):
    # the Arkan-Duellant's left glove counted 4 in 1 of 16 cuts and the game step's thinning joined two fingers (D314):
    # the stage takes the next build for that side, not for both
    queue, grafted, build, graft, check = _builds_and_checks(
        tmp_path, [{"left": (4, 1), "right": 4}, {"left": (4, 3), "right": 4}])
    run = hero_hands.Run(tmp_path / "run")
    chosen, tries = hero_hands.counted_builds(run, ["right", "left"], {"right": "right", "left": "left"}, build,
                                              graft, check)
    assert tries == 2 and chosen == {"right": queue["right"][0], "left": queue["left"][1]}
    assert {g["right"] for g in grafted} == {queue["right"][0]}            # the right build was kept throughout


def test_when_every_build_of_the_kept_drawings_is_dropped_one_more_drawing_is_built_from(tmp_path):
    # round 32: both kept glove drawings of the Arkan-Duellant drew the middle and ring fingers pressed together, and
    # all four builds counted 3 per cut; six of the eight drawings --tries allows were never made
    drawings = [tmp_path / "right_draw_s2.png", tmp_path / "right_draw_s3.png"]
    asked = []

    def build_one(kept):
        return tmp_path / "right_draw_s5_b42.glb" if kept[-1].name == "right_draw_s5.png" else None

    def draw_more(keep):
        asked.append(keep)
        return [*drawings, tmp_path / "right_draw_s5.png"][:keep]

    kept = list(drawings)
    assert hero_hands.build_or_draw(build_one, draw_more, kept) == tmp_path / "right_draw_s5_b42.glb"
    assert asked == [3] and kept[-1].name == "right_draw_s5.png"


def test_no_build_is_left_once_the_tries_have_drawn_no_more(tmp_path):
    kept = [tmp_path / "right_draw_s2.png"]
    assert hero_hands.build_or_draw(lambda k: None, lambda keep: list(kept), kept) is None


def test_the_rigged_models_hands_are_cleaned_up_to_their_budget():
    # #313: the rigged model's new hands are thinned to their old hands' share before the game step, which spares them
    raw = Path("right_draw_s2_b42.glb")
    hands = {"right": {"raw": raw, "below_share": 0.25}, "left": {"raw": raw, "below_share": 0.25}}
    sizes = hero_hands.budget_sizes({"right": 6500, "left": 6500}, hands, {"right": 300, "left": 400})
    assert sizes == {"right": 2000, "left": 2000}             # one size for both sides of one build
    assert hero_hands.budget_sizes({"right": 1000, "left": 1000}, hands, {"right": 300, "left": 400}) == {
        "right": 1000, "left": 1000}                          # a figure coarser than the budget keeps its own size
    assert hero_hands.budget_sizes({"right": None, "left": None}, hands, {"right": 300, "left": 400}) == {
        "right": None, "left": None}                          # --hand-detail 0: as built


def test_a_hand_that_overshoots_its_budget_is_cleaned_up_once_more_by_its_measured_share():
    # the Beschwoerer (round 34): a 3,000-face clean-up kept about 580 faces a hand against budgets of 340 and 329; a
    # small clean-up spends a larger share on the hand than the reference the size was planned from
    raw = Path("right_draw_s2_b42.glb")
    hands = {"right": {"raw": raw}, "left": {"raw": raw}}
    budgets = {"right": 340, "left": 329}
    sizes = {"right": 3000, "left": 3000}
    assert hero_hands.tighter_sizes(sizes, {"right": 580, "left": 600}, budgets, hands) == {"right": 2000, "left": 2000}
    assert hero_hands.tighter_sizes(sizes, {"right": 400, "left": 400}, budgets, hands) is None     # within the slack
    assert hero_hands.tighter_sizes({"right": 1000, "left": 1000}, {"right": 580, "left": 600}, budgets,
                                    hands) is None                           # the clean-up's floor: nothing smaller
    one = hero_hands.tighter_sizes(sizes, {"right": 580, "left": 400}, budgets, hands)
    assert one is None                                       # one build, one size: the side within keeps it larger
    assert hero_hands.tighter_sizes({"right": None, "left": None}, {"right": 580}, budgets, hands) is None


def _sized_grafts(passes_from: dict):
    asked = []

    def put_on(sizes):
        used = sizes or {"right": 1000, "left": 1000}
        asked.append(dict(used))
        return used, used

    def check(used):
        counts = {side: used[side] >= passes_from[side] for side in used}
        return all(counts.values()), "left hand 4 in 1 of 16 cuts", counts

    return asked, put_on, check


def test_a_budgeted_hand_whose_fingers_merge_keeps_more_triangles_until_they_hold(tmp_path):
    # the Jaeger's mirrored hand (D359): 4 fingers in 1 of 16 cuts at the 1,000-face clean-up, 4 in 2 at 20,000
    asked, put_on, check = _sized_grafts({"right": 2500, "left": 2000})
    run = hero_hands.Run(tmp_path / "run")
    sizes = hero_hands.fit_budget(run, put_on, check, {"right": "right", "left": "right"}, 20000)
    assert sizes == {"right": 2500, "left": 2500}
    assert [a["right"] for a in asked] == [1000, 1500, 2500]
    assert "cleaned up again at 1500" in (tmp_path / "run" / "run.log").read_text(encoding="utf-8")


def test_only_the_side_whose_fingers_merge_is_made_finer_and_never_past_the_reference(tmp_path):
    asked, put_on, check = _sized_grafts({"right": 1000, "left": 99999})
    sizes = hero_hands.fit_budget(hero_hands.Run(tmp_path / "run"), put_on, check,
                                  {"right": "right", "left": "left"}, 3000)
    assert sizes == {"right": 1000, "left": 3000}             # the left never holds: the build is dropped after
    assert [a["left"] for a in asked] == [1000, 1500, 2500, 3000]


def test_the_paint_match_records_the_tone_shift_it_applied(monkeypatch, tmp_path):
    import numpy as np

    from image_to_3dlab import hero_hands as hh

    grey = np.full((200, 3), 120.0)
    targets = []
    monkeypatch.setattr(hh, "part_paint", lambda part: grey)
    monkeypatch.setattr(hh, "drawing_paint", lambda drawing: grey)
    monkeypatch.setattr(hh, "tone_curves", lambda new, ref: targets.append(ref) or {})
    monkeypatch.setattr(hh, "retinted", lambda material, curves: material)
    toned = hero_hands.match_paint(hero_hands.Run(tmp_path / "run"), tmp_path / "f.glb", {}, tmp_path / "d.png",
                                   {"material": None}, None, -8.4)
    assert toned["tone_shift"] == -8.4
    assert np.median(hh.to_lab(targets[0])[:, 0]) == pytest.approx(np.median(hh.to_lab(grey)[:, 0]) - 8.4, abs=0.3)


def test_the_model_the_game_step_thins_takes_the_budgeted_hands():
    # the Beschwoerer's game step thins its --mesh-from model (v15), not the rigged one: a budget on the rigged
    # model's hands alone left the game figure's hands at 1,220 and 1,351 triangles, as before
    fitted = {"right": 3000, "left": 3000}
    assert hero_hands.game_sizes(Path("C:/w/v15.glb"), Path("C:/w/v15.glb"), fitted) == fitted
    assert hero_hands.game_sizes(Path("C:/w/paint.glb"), Path("C:/w/v15.glb"), fitted) is None
    assert hero_hands.game_sizes(Path("C:/w/v15.glb"), None, fitted) is None


def test_the_new_hands_paint_is_levelled_to_the_figures_own_hands(tmp_path):
    # the Waechter (round 34, a8hands2): the new hands whitish against the figure's own dark steel; the hands stage
    # levels them to the old hands (their markings left out) and records it for hands.json
    from image_to_3dlab import hero_hands as hh
    from tests.test_hero_hands import GLOVE, RUNE, plate

    old_picture = np.zeros((64, 64, 3), np.uint8) + np.array((60, 62, 66), np.uint8)
    old_picture[2:6, 2:6] = RUNE
    samples = hh.hand_samples(plate(0.01, -0.01, (0.0, 0.0, 1.0, 0.5), (0.0, 0.5, 1.0, 0.5), old_picture))
    both = plate(0.02, 0.005, (0.0, 0.0, 1.0, 0.5), (0.0, 0.5, 1.0, 0.5),
                 np.zeros((64, 64, 3), np.uint8) + np.array((170, 170, 172), np.uint8))
    run = hero_hands.Run(tmp_path)
    record = hero_hands.level_paint(run, tmp_path / "f.glb", both, samples, picture=30.0)
    assert record["level"]["source"] == "figure"
    after = hh.part_paint(both)
    assert np.median(hh.to_lab(after)[:, 0]) == pytest.approx(np.median(hh.to_lab(np.array([(60, 62, 66)], float))[:, 0]),
                                                              abs=1.5)
    assert hero_hands.level_paint(run, tmp_path / "f.glb", plate(0.02, 0.0, (0, 0, 1, .5), (0, .5, 1, .5),
                                  np.zeros((8, 8, 3), np.uint8) + np.array(GLOVE, np.uint8)), None, None) == {}
