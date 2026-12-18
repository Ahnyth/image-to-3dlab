"""Tests for the one command over raw models (`scripts/foreign_model.py`, `image_to_3dlab/foreign_model.py`).

The rig and Blender are stubs: what is held here is which model becomes which figure, the options each step gets, what a
rerun keeps, and that one figure's failure never stops the others.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from test_figure_tidy import Glb, figure, glowing

from image_to_3dlab import foreign_model as fm

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "viewer")]

import foreign_model as cli


def block(size=(1.0, 2.0, 0.5), shift=(0.0, 0.0, 0.0)) -> bytes:
    """A closed box as a GLB."""
    corners = (np.array(np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij")).reshape(3, -1).T - 0.5) * size + shift
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                      [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    g = Glb()
    g.doc["meshes"] = [{"primitives": [{"attributes": {"POSITION": g.accessor(corners, "VEC3", "<f4")},
                                        "indices": g.accessor(faces.reshape(-1, 1), "SCALAR", "<u2")}]}]
    g.doc["nodes"] = [{"mesh": 0}]
    g.doc["scenes"][0]["nodes"] = [0]
    return g.done()


@pytest.fixture
def raws(tmp_path):
    """Two figures' folders as an owner keeps them: pictures above, the model in a folder of its own below."""
    root = tmp_path / "Meine Vorlagen"
    for name in ("02 Jäger - Süd", "03 Bär"):
        model = root / name / "Fertiges 50k Model"
        model.mkdir(parents=True)
        (root / name / "vorne.jpg").write_bytes(b"jpg")
        (root / name / "hinten.jpg").write_bytes(b"jpg")
        (model / "20261212_98d5.glb").write_bytes(block())
    return root


def figures_file(raws, **second) -> Path:
    path = raws / "figures.json"
    path.write_text(json.dumps({"defaults": {"glow_max_width": 4, "glow_not_on_head": True}, "figures": [
        {"name": "hunter", "folder": "02 Jäger - Süd", "height": 1.95, "glow": ["#29e6ff", "#ff2448"]},
        {"name": "bear", "folder": "03 Bär", "rig": False, "triangles": 4500, "height": 0.8, **second}]}),
        encoding="utf-8")
    return path


# --- which model becomes which figure ---

def test_a_figure_is_named_after_the_folder_its_pictures_lie_in(raws):
    figures, left = fm.plan(fm.find_models([raws]))
    assert [f.name for f in figures] == ["02_jaeger_sued", "03_baer"] and left == []
    assert figures[0].drawing.name == "vorne.jpg" and figures[0].rig


def test_the_figures_file_names_them_and_leaves_the_rest_out(raws):
    extra = raws / "nicht" / "x.glb"
    extra.parent.mkdir()
    extra.write_bytes(block())
    figures, left = fm.plan(fm.find_models([raws]), fm.read_figures(figures_file(raws)))
    assert [(f.name, f.height, f.rig) for f in figures] == [("hunter", 1.95, True), ("bear", 0.8, False)]
    assert figures[0].source.name == "20261212_98d5.glb" and left == [extra.resolve()]
    assert fm.plan([], fm.read_figures(figures_file(raws)), only=["bear"])[0][0].name == "bear"


@pytest.mark.parametrize(("change", "words"), [
    ({"higth": 2}, "higth"), ({"name": "Bär"}, "a-z"), ({"name": "hunter"}, "two figures"),
    ({"folder": "nowhere"}, "0 GLB files"), ({"fine": "gone.glb"}, "fine is not there")])
def test_a_wrong_figures_file_says_what_is_wrong(raws, change, words):
    with pytest.raises(ValueError, match=words):
        fm.plan([], fm.read_figures(figures_file(raws, **change)))


def test_the_game_step_takes_paint_and_normals_from_the_raw_model(raws):
    hunter, bear = fm.plan([], fm.read_figures(figures_file(raws)))[0]
    import game_ready
    import prop_ready

    options = fm.game_options(hunter)
    s = game_ready.settings(options)                      # every option is one the game step knows
    assert s["colour_from"] == s["normal_from"] == str(hunter.source) and s["normal_smooth"] == 62
    assert (s["height"], s["decimate_to"], s["fingers"], s["drop_hidden"]) == (1.95, 14200, "merge", True)
    assert len(s["glow"]) == 2 and s["glow_max_width"] == 4 and s["glow_not_on_head"]
    assert game_ready.settings(fm.game_options(hunter, Path("fine.glb")))["normal_from"] == "fine.glb"
    args = prop_ready.build_parser().parse_args(["in.glb", "out", *fm.prop_options(bear)])
    assert (args.name, args.height, args.front, args.lods, args.collider) == ("bear", 0.8, "+z", "", "none")


# --- the finer model ---

def test_a_sharp_models_own_paint_glows_unless_the_figure_says_no(tmp_path):
    """Round 38: a bolt's white core became a yellow blob. The whole batch had to ask for its own paint by hand."""
    def options(**more):
        return fm.game_options(fm.Figure("a", tmp_path / "a.glb", glow=["#ffd83a"], **more))

    assert options().count("--glow-own-paint") == 1
    assert options(options=["--glow-own-paint"]).count("--glow-own-paint") == 1             # an older figures file
    assert "--glow-own-paint" not in options(glow_own_paint=False)
    assert "--glow-own-paint" not in fm.game_options(fm.Figure("a", tmp_path / "a.glb"))     # nothing glows


def test_a_finer_model_of_another_shape_is_refused_with_both_sizes():
    raw = (np.array([-0.5, -1, -0.25]), np.array([0.5, 1, 0.25]))
    scale, shift = fm.fit_fine(raw, (np.array([9.0, 0, 0]), np.array([11.0, 4, 1])))    # twice as large, elsewhere
    assert scale == 0.5 and np.allclose(shift, [-5, -1, -0.25])
    with pytest.raises(ValueError, match=r"0\.500 x 1\.000 x 0\.250 .* 0\.500 x 1\.000 x 0\.400"):
        fm.fit_fine(raw, (np.zeros(3), np.array([1.0, 2, 0.8])))


def test_a_finer_model_elsewhere_is_put_in_the_raw_ones_place(tmp_path):
    raw, fine = tmp_path / "raw.glb", tmp_path / "fine.glb"
    raw.write_bytes(block())
    fine.write_bytes(block((2, 4, 1), (3, 1, 0)))
    runner = cli.Runner(tmp_path / "out")
    moved = runner.finer(fm.Figure("a", raw, fine=fine))
    assert moved != fine and np.allclose(fm.bounds(moved), fm.bounds(raw), atol=1e-5)
    fine.write_bytes(block())
    assert runner.finer(fm.Figure("a", raw, fine=fine)) == fine


def test_split_normals_are_joined_below_the_angle_and_a_real_edge_stays(tmp_path):
    import test_figure_tidy as t

    points, _, faces = t._tube((0, 0), 1.0, 0.0, 1.0, rings=2, around=24)      # 15 degrees between its sides
    g = Glb()
    corners = points[faces].reshape(-1, 3)                                      # every triangle flat and alone
    flat = np.repeat(np.cross(*(points[faces[:, k]] - points[faces[:, 0]] for k in (1, 2))), 3, axis=0)
    g.doc["meshes"] = [{"primitives": [{"attributes": {"POSITION": g.accessor(corners, "VEC3", "<f4"),
                                                        "NORMAL": g.accessor(flat, "VEC3", "<f4")}}]}]
    g.doc["nodes"], g.doc["scenes"][0]["nodes"] = [{"mesh": 0}], [0]

    def normals(glb):
        doc, binary = fm.parse_glb(glb)
        attrs = doc["meshes"][0]["primitives"][0]["attributes"]
        return (__import__("image_to_3dlab.figure_tidy", fromlist=["x"]).read_accessor(doc, binary, attrs[k])
                for k in ("POSITION", "NORMAL"))

    at, normal = normals(fm.smoothed_glb(g.done()))
    assert (normal * (at * [1, 0, 1])).sum(1).min() > 0.99                      # they point out from the middle
    at, normal = normals(fm.smoothed_glb(block()))
    assert np.allclose(np.sort(np.abs(normal), axis=1), [0, 0, 1], atol=1e-5)   # a box keeps its edges


def test_a_raw_models_own_hard_edge_under_the_angle_stays_hard():
    # Hy3D's armour plates and claws bend 20 to 62 degrees, their normals split there: joined, they baked round and
    # read as extra fingertips (round 43); an eight-sided tube's sides stand 45 degrees apart
    import test_figure_tidy as t

    points, _, faces = t._tube((0, 0), 1.0, 0.0, 1.0, rings=2, around=8)
    g = Glb()
    corners = points[faces].reshape(-1, 3)
    flat = np.cross(*(points[faces[:, k]] - points[faces[:, 0]] for k in (1, 2)))
    flat = np.repeat(flat / np.linalg.norm(flat, axis=1, keepdims=True), 3, axis=0)
    g.doc["meshes"] = [{"primitives": [{"attributes": {"POSITION": g.accessor(corners, "VEC3", "<f4"),
                                                        "NORMAL": g.accessor(flat, "VEC3", "<f4")}}]}]
    g.doc["nodes"], g.doc["scenes"][0]["nodes"] = [{"mesh": 0}], [0]
    from image_to_3dlab.figure_tidy import read_accessor

    def normal(glb):
        doc, binary = fm.parse_glb(glb)
        return read_accessor(doc, binary, doc["meshes"][0]["primitives"][0]["attributes"]["NORMAL"])

    side = np.abs(flat[:, 1]) < 0.5                                             # the tube's sides, not its caps
    kept, joined = normal(fm.smoothed_glb(g.done())), normal(fm.smoothed_glb(g.done(), crease=None))
    assert np.allclose(np.abs(kept[side]), np.abs(flat[side]), atol=1e-4)       # each side flat, its edges hard
    assert not np.allclose(np.abs(joined[side]), np.abs(flat[side]), atol=1e-2)  # before: shaded round


def test_a_prop_is_made_hard_along_its_raw_models_edges_before_its_normals_are_baked(tmp_path, monkeypatch):
    # a thinned prop is shaded round everywhere; a plate's rim or a claw the raw model draws hard stays hard (#352)
    monkeypatch.setattr("image_to_3dlab.blender.find_blender", lambda: Path("blender"))
    raw = tmp_path / "pup.glb"
    steps = cli.finish_commands(fm.Figure(name="pup", source=raw, rig=False), tmp_path, raw)
    words = [what for what, _, _ in steps]
    hard = words.index("made hard along the raw model's own hard edges")
    assert words[hard - 1:hard + 2] == ["thinned", words[hard], "its normals baked"]
    thin, command, made = steps[hard - 1][2], [str(c) for c in steps[hard][1]], steps[hard][2]
    assert command[2:4] == [str(thin), str(tmp_path / "game")] and command[command.index("--harden-along") + 1] == str(raw)
    assert float(command[command.index("--crease-reach") + 1]) == fm.PROP_CREASE_REACH
    assert str(made) in [str(c) for c in steps[hard + 1][1]] and str(thin) not in [str(c) for c in steps[hard + 1][1]]


# --- the run ---

@pytest.fixture
def stubs(monkeypatch):
    """The tools' commands, noted and answered with a model instead of run."""
    calls = []

    def call(self, command, log, what, gpu, cwd=REPO, env=None):
        command = [str(c) for c in command]
        calls.append((what, gpu, command))
        if "demo.py" in command:
            Path(command[command.index("--output") + 1]).write_bytes(figure()[0])
        elif any(c.endswith("game_ready.py") for c in command):
            Path(command[3]).write_bytes(figure()[0])
        elif any(c.endswith("prop_ready.py") for c in command) and "--harden-along" in command:
            (Path(command[3]) / f"{command[5]}.glb").write_bytes(block())
        elif any(c.endswith("prop_ready.py") for c in command):
            (Path(command[3]) / f"{command[5]}_LOD0.glb").write_bytes(glowing())
        elif any("blender_" in c for c in command):
            out = command[command.index("--") + (2 if "blender_retopo_bake.py" in " ".join(command) else 3)]
            Path(out).write_bytes(block())

    import autorig_api as rigger

    monkeypatch.setattr(cli.Runner, "call", call)
    monkeypatch.setattr(rigger, "installed", lambda: True)
    monkeypatch.setattr(rigger, "ensure_port_patch", lambda: None)
    monkeypatch.setattr(rigger, "ensure_diffusers", lambda: None)
    monkeypatch.setattr(rigger, "rig_fit", lambda glb: {"humanoid": True})
    monkeypatch.setattr("image_to_3dlab.blender.find_blender", lambda: Path("blender"))
    monkeypatch.setattr(cli, "look_at", lambda f, glb, folder: {"failed": [], "look": [], "words": "passed", "page": None})
    return calls


def test_the_rig_stage_does_only_the_skeletons_and_the_finish_stage_the_rest(raws, tmp_path, stubs):
    out, file = tmp_path / "out", figures_file(raws)
    assert cli.main(["--figures", str(file), "--out", str(out), "--stage", "finish", "--only", "hunter"]) == 1
    assert "run --stage rig first" in json.loads((out / "hunter/figure.json").read_text(encoding="utf-8"))["why"]
    assert cli.main(["--figures", str(file), "--out", str(out), "--stage", "rig"]) == 0
    assert [(what, gpu) for what, gpu, _ in stubs] == [("rig hunter", True), ("rig hunter", False)]   # no bear
    rig_input = stubs[0][2][stubs[0][2].index("--input") + 1]
    assert Path(rig_input).is_file() and rig_input.isascii()
    stubs.clear()
    assert cli.main(["--figures", str(file), "--out", str(out), "--stage", "finish", "--cpu"]) == 0
    assert [(what, gpu) for what, gpu, _ in stubs] == [
        ("thinned and baked hunter", False), ("thinned bear", False),
        ("made hard along the raw model's own hard edges bear", False), ("its normals baked bear", False),
        ("made game-ready bear", False)]
    assert (out / "hunter/hunter.glb").is_file() and (out / "bear/bear.glb").is_file()
    report = json.loads((out / "report/report.json").read_text(encoding="utf-8"))["figures"]
    assert [r["status"] for r in report] == ["finished", "finished"]
    assert report[0]["joints"] == 5 and report[1]["joints"] == "none" and "->" in report[1]["spill"]
    assert report[0]["legs"].startswith("folds ")
    assert "hunter.glb" in (out / "report/index.html").read_text(encoding="utf-8")


def test_a_rerun_keeps_what_is_done_until_an_input_changes(raws, tmp_path, stubs):
    out, file = tmp_path / "out", figures_file(raws)
    argv = ["--figures", str(file), "--out", str(out)]
    assert cli.main(argv) == 0
    stubs.clear()
    assert cli.main(argv) == 0 and stubs == []
    assert cli.main([*argv, "--fresh", "--only", "bear"]) == 0 and {w.split()[-1] for w, _, _ in stubs} == {"bear"}
    stubs.clear()
    figures_file(raws, height=0.9)
    assert cli.main(argv) == 0 and {what.split()[-1] for what, _, _ in stubs} == {"bear"}
    stubs.clear()
    next((raws / "02 Jäger - Süd").rglob("*.glb")).write_bytes(block((1, 2.5, 0.5)))
    assert cli.main(argv) == 0 and [what for what, _, _ in stubs][0] == "rig hunter"


def test_one_figures_failure_never_stops_the_others_and_is_named(raws, tmp_path, stubs, monkeypatch, capsys):
    real = cli.Runner.call

    def broken(self, command, log, what, gpu, **more):
        if what == "rig hunter":
            raise cli.StepFailed("the auto-rig failed (exit 1)")
        real(self, command, log, what, gpu, **more)

    monkeypatch.setattr(cli.Runner, "call", broken)
    out = tmp_path / "out"
    assert cli.main([str(raws), "--figures", str(figures_file(raws)), "--out", str(out)]) == 1
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last == "1 ready, 1 failed: hunter (the auto-rig failed (exit 1))"
    assert (out / "bear/bear.glb").is_file() and not (out / "hunter/hunter.glb").exists()


def test_a_model_that_has_its_skeleton_skips_the_rig_stage(tmp_path, stubs):
    raw, rigged = tmp_path / "raw.glb", tmp_path / "rigged.glb"
    raw.write_bytes(block())
    rigged.write_bytes(figure()[0])
    out = tmp_path / "out"
    assert cli.main([str(raw), "--rigged", str(rigged), "--out", str(out)]) == 0
    assert [what for what, _, _ in stubs] == ["thinned and baked raw"]
    assert stubs[0][2][2] == str(rigged.resolve())


def test_a_dry_run_lists_everything_and_runs_nothing(raws, tmp_path, stubs, capsys):
    out = tmp_path / "out"
    assert cli.main(["--figures", str(figures_file(raws)), "--out", str(out), "--dry-run"]) == 0
    text = capsys.readouterr().out
    assert stubs == [] and not out.exists()
    assert "2 figures; nothing was run" in text and "demo.py" in text and "prop_ready.py" in text


def test_the_steps_on_the_processor_leave_the_card_alone(tmp_path, monkeypatch):
    seen = {}

    def fake(command, **options):
        seen.update(options)
        return type("Done", (), {"returncode": 0})()

    monkeypatch.setattr(cli.subprocess, "run", fake)
    lock = tmp_path / "lock"
    cli.Runner(tmp_path, [lock], cpu=True).call(["x"], tmp_path / "a.log", "bake", gpu=False)
    assert seen["env"]["I2L_BLENDER_DEVICE"] == "cpu" and not lock.exists()
    from image_to_3dlab.blender import bake_kinds

    assert bake_kinds(seen["env"]) == () and "OPTIX" in bake_kinds({})


def test_a_failed_step_names_its_last_line_and_log(tmp_path):
    with pytest.raises(cli.StepFailed, match=r"bake failed \(exit 3\): no paint; see .*a\.log"):
        cli.Runner(tmp_path).call([sys.executable, "-c", "print('no paint'); raise SystemExit(3)"], tmp_path / "a.log",
                                  "bake", gpu=False)


def test_mesh_facts_count_what_a_raw_model_holds(tmp_path):
    path = tmp_path / "box.glb"
    path.write_bytes(block())
    facts = fm.mesh_facts(path)
    assert (facts["triangles"], facts["points"], facts["pieces"], facts["open_edges"]) == (12, 8, 1, 0)
    path.write_bytes(figure()[0])
    facts = fm.mesh_facts(path)
    assert facts["pieces"] == 2 and facts["skins"] == 1 and facts["points_with_bad_weights"] == 0


# --- the verdict ---

def test_every_figure_gets_one_verdict_a_program_can_read(tmp_path):
    """ArcherSoul's takeover step and the studio's add-on read exactly these keys."""
    names = ["good", "monk", "guard", "waiting"]
    for name in names:
        (tmp_path / f"{name}.glb").write_bytes(block())
    figures = [fm.Figure(n, tmp_path / f"{n}.glb") for n in names]
    made = str(tmp_path / "good.glb")
    states = {"good": {"status": "finished", "glb": made, "check": {"doubts": [], "look": ["open edges"]}},
              "monk": {"status": "finished", "glb": made, "check": {"doubts": ["skin runs from the fist to the hip"]}},
              "guard": {"status": "failed", "glb": made, "why": "no skeleton"}, "waiting": {"status": "rigged"}}
    picture = tmp_path / "report/overview.jpg"
    page = fm.write_report(tmp_path / "report", figures, states, overview=picture)
    data = json.loads((tmp_path / "report/report.json").read_text(encoding="utf-8"))
    assert [(f["verdict"], f["why"], f["file"]) for f in data["figures"]] == [
        ("ready", "", made), ("look", "skin runs from the fist to the hip", made), ("failed", "no skeleton", ""),
        ("failed", "not finished yet: only its skeleton is made", "")]
    assert data["overview"] == str(picture)
    assert data["summary"] == ("1 ready, 1 to look at: monk (skin runs from the fist to the hip), "
                               "1 failed: guard (no skeleton), 1 not finished yet: waiting")
    text = page.read_text(encoding="utf-8")
    assert data["summary"] in text and "overview.jpg" in text


def test_a_figure_checked_by_an_older_version_keeps_its_doubts():
    assert fm.verdict({"status": "finished", "check": {"failed": [], "look": ["fingers"]}}) == ("look", "fingers")


def test_the_report_covers_every_figure_of_the_folder(raws, tmp_path, stubs, monkeypatch, capsys):
    """Round 38's report held gunner_j alone: the last run had been one with --only."""
    out, file = tmp_path / "out", figures_file(raws)
    assert cli.main(["--figures", str(file), "--out", str(out)]) == 0
    looked = []
    monkeypatch.setattr(cli, "look_at", lambda f, glb, folder: looked.append(f.name) or {"doubts": [], "words": "passed"})
    stubs.clear()

    def report():
        data = json.loads((out / "report/report.json").read_text(encoding="utf-8"))
        return data["summary"], [(f["name"], f["verdict"]) for f in data["figures"]]

    both = ("2 ready", [("hunter", "ready"), ("bear", "ready")])
    assert cli.main(["--figures", str(file), "--out", str(out), "--only", "bear"]) == 0
    assert report() == both and looked == [] and stubs == []                     # the saved checks
    assert capsys.readouterr().out.strip().endswith("2 ready")
    for name in ("hunter", "bear"):                                              # an older version made them both
        path = out / name / "figure.json"
        state = json.loads(path.read_text(encoding="utf-8"))
        del state["steps"]["check"], state["figure"]
        path.write_text(json.dumps(state), encoding="utf-8")
    assert cli.main([str(raws / "03 Bär"), "--out", str(out)]) == 0               # another run, no figures file
    assert report() == ("3 ready", [("03_baer", "ready"), ("bear", "ready"), ("hunter", "ready")])
    assert looked == ["03_baer", "bear", "hunter"] and "its skeleton" not in capsys.readouterr().out


# --- runs alone ---

def painted(colour, share: float):
    """A wall in dull grey with SHARE of it in COLOUR."""
    from test_figure_check import model_of

    model = model_of(np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float), np.array([[0, 1, 2], [0, 2, 3]]))
    model.uvs = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)
    model.textures = [np.full((200, 200, 3), (120, 110, 105), np.uint8)]
    model.textures[0][:round(200 * share)] = colour
    return model


def test_a_bright_accent_is_suggested_a_large_part_and_dull_paint_are_not():
    (found,) = fm.suggest_glow(painted((41, 230, 255), 0.02))
    assert found == "#29e6ff"
    (red,) = fm.suggest_glow(painted((255, 30, 40), 0.02))                     # red lies on both sides of 0 degrees
    assert red.startswith("#ff")
    assert fm.suggest_glow(painted((41, 230, 255), 0.3)) == []                 # a blue coat
    assert fm.suggest_glow(painted((90, 60, 40), 0.02)) == []


def test_a_first_figures_file_is_written_and_can_be_run(raws, tmp_path, stubs, monkeypatch, capsys):
    monkeypatch.setattr(fm, "suggest_glow", lambda model: ["#29e6ff"])
    assert cli.main([str(raws), "--write-figures"]) == 0
    data = json.loads((raws / "figures.json").read_text(encoding="utf-8"))
    assert [(f["name"], f["height"], f["glow"]) for f in data["figures"]] == [
        ("02_jaeger_sued", 1.8, ["#29e6ff"]), ("03_baer", 1.8, ["#29e6ff"])]
    assert "suggested" in data["figures"][0]["note"] and "correct" in data["about"] and stubs == []
    assert data["figures"][0]["source"].startswith("02 Jäger - Süd/")
    assert cli.main([str(raws), "--write-figures"]) == 1                       # never over a file someone corrected
    assert "is there already" in capsys.readouterr().err
    assert cli.main(["--figures", str(raws / "figures.json"), "--out", str(tmp_path / "out")]) == 0
    assert "--glow-own-paint" in next(c for _, _, c in stubs if "game_ready.py" in " ".join(c))


@pytest.fixture
def asleep(monkeypatch):
    """The hibernation replaced, and its pause without waiting; what was done is noted."""
    done = []
    monkeypatch.setattr(cli, "hibernate", lambda: done.append("hibernated") or 0)
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: done.append(seconds))
    monkeypatch.setattr(cli.os, "name", "nt")
    return done


def test_the_computer_hibernates_after_the_report_and_the_pause(raws, tmp_path, stubs, asleep, capsys):
    out = tmp_path / "out"
    assert cli.main([str(raws), "--out", str(out), "--then", "hibernate"]) == 0
    assert asleep == [1] * 120 + ["hibernated"] and (out / "report/report.json").is_file()
    said = capsys.readouterr()
    assert said.out.strip().endswith("2 ready") and "stay_awake" in said.err


def test_a_key_file_or_ctrl_c_keeps_it_awake(tmp_path, asleep, monkeypatch, capsys):
    (tmp_path / "stay_awake").write_text("")
    assert cli.then_hibernate(tmp_path) is False and not (tmp_path / "stay_awake").exists()

    def stop(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli.time, "sleep", stop)
    assert cli.then_hibernate(tmp_path) is False and asleep == []
    assert "Ctrl+C" in (tmp_path / "run.log").read_text(encoding="utf-8")


def test_a_run_that_breaks_still_hibernates_and_writes_why(raws, tmp_path, stubs, asleep, monkeypatch):
    monkeypatch.setattr(cli, "run", lambda *a: 1 / 0)
    out = tmp_path / "out"
    assert cli.main([str(raws), "--out", str(out), "--then", "hibernate"]) == 1
    assert asleep[-1] == "hibernated" and "ZeroDivisionError" in (out / "run.log").read_text(encoding="utf-8")


def test_hibernation_elsewhere_is_refused_before_anything_runs(raws, tmp_path, stubs, monkeypatch, capsys):
    monkeypatch.setattr(cli, "os", type("Other", (), {"name": "posix"}))
    with pytest.raises(SystemExit):
        cli.main([str(raws), "--out", str(tmp_path / "out"), "--then", "hibernate"])
    assert "not supported" in capsys.readouterr().err and stubs == []


def test_after_the_rig_stage_the_figures_wait_and_nothing_is_called_a_failure(raws, tmp_path, stubs, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(cli.batch_overview, "overview", lambda path, entries, line: seen.append(entries) or path)
    assert cli.main([str(raws), "--out", str(tmp_path / "out"), "--stage", "rig"]) == 0
    assert capsys.readouterr().out.strip().endswith("0 ready, 2 not finished yet: 02_jaeger_sued, 03_baer")
    assert {e["verdict"] for e in seen[-1]} == {"waiting"} and "only its skeleton" in seen[-1][0]["why"]
