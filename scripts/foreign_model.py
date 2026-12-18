#!/usr/bin/env python3
"""Turn a folder of raw models made elsewhere (Hy3D, a shop, a sculpt) into finished game figures, all in one run,
with a verdict for each and one picture of them all.

    python scripts/foreign_model.py FOLDER_OR_GLB ... --out DIR [--figures figures.json] [--only NAME ...]
        [--stage rig|finish|all] [--rigged GLB] [--gpu-lock DIR ...] [--cpu] [--fresh] [--dry-run]
        [--then hibernate]
    python scripts/foreign_model.py FOLDER_OR_GLB ... --write-figures [FILE]

Each GLB goes through the steps a figure built here goes through, and is checked:

  rig      the auto-rig the studio runs (SkinTokens, then the skin-weight clean-up): the only step that needs the
           graphics card. `--stage rig` does it for every figure, one after the other, `--stage finish` all the rest,
           so the card is busy once and shortly.
  finish   `game_ready.py` on the rigged model: thinned, one 2048 texture baked from the raw model's own paint and
           normals, real size, engine bone names, glow. Then four repairs on the result (`figure_tidy.py`): the skin
           weights between the legs go over into the hips, the glow map keeps a dark gap to every other UV island,
           and what nothing in the file uses is dropped.
           A figure without a skeleton ("rig": false: an animal a game moves itself, a thing) is thinned and baked by
           Finish's two Blender steps and made game-ready by `prop_ready.py`.
  check    `figure_check.py` on the finished figure, posed as a game moves it too (without a skeleton: its colours
           against the raw model's), and what the file holds: triangles, joints, sound weights, open edges. One verdict
           comes out: "ready", "look: why" or "failed: why".

The figures file names each figure and says what the folder cannot. Paths are relative to the file:

    {"defaults": {"glow_max_width": 4},
     "figures": [{"name": "guard", "folder": "raw/01 Guard", "height": 1.9, "glow": ["#29e6ff"]},
                 {"name": "pup", "source": "raw/pup.glb", "rig": false, "height": 0.8, "triangles": 4500}]}

Each takes "source" (its GLB) or "folder" (the folder its one GLB lies in), and if wanted "rigged" (the same model
with its skeleton: no rig step), "fine" (the same model with many more triangles: the normal map is baked from it),
"height", "triangles", "glow", "glow_max_width", "glow_not_on_head", "glow_own_paint" (false: the accents are painted
flat in the glow's colour), "glow_gap", "fingers", "atlas", "game_texture", "front" (a figure without a skeleton),
"drawing", "note" (words for a person, not read) and "options" (more options for the game step). Without a figures
file every GLB found is made with the defaults, named after the folder its pictures lie in; `--write-figures` writes a
first one to correct (names, the default height, the glow the paint suggests) and makes nothing. An animal's eyes and
spots are wider than lines: give it "glow_max_width": 0 where the defaults keep a figure's glow to thin lines.

Writes DIR/<name>/<name>.glb with its report, one folder a step beside it, and DIR/report about every figure of DIR,
also those an earlier run made: `overview.jpg` (the one picture to look at: raw and finished, front, back and moving,
with each verdict), index.html and report.json (for a program: "summary", "overview", and per figure "verdict" ready,
look or failed, "why", "file"). The last line printed is the summary. A rerun keeps every step whose inputs did not
change (`--fresh`: none). A figure that fails never stops the others; it is named at the end and the exit code is 1.

`--then hibernate` (Windows) puts the computer into hibernation two minutes after everything is written; a file
DIR/stay_awake, made at any time, or Ctrl+C stops it.

`--cpu` bakes on the processor at low priority, so the graphics card stays free (not for the rig step).
The thinking part lives in `image_to_3dlab/foreign_model.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "viewer"), str(REPO / "scripts")]

from hero_chain import LOCK_MINUTES, _fingerprint, _last_line, gpu_locks
from PIL import Image

from image_to_3dlab import batch_overview, figure_tidy, processes
from image_to_3dlab import foreign_model as fm
from image_to_3dlab.blender import DEVICE_VAR, bake_kinds
from image_to_3dlab.provenance import write_provenance

PYTHON = Path(sys.executable)
SCRIPTS = REPO / "scripts"
STAGES = ("rig", "finish", "all")
STEP_HOURS = 2.0                    # a step that runs longer is stopped
CHECK_VERSION = 3                   # raised with every new check: a figure checked by an older one is checked again
HIBERNATE_SECONDS = 120             # the pause before --then hibernate, to stop it
STAY_AWAKE = "stay_awake"           # ... by a file of this name in the output folder
SMALL_FIT = 1e-3                    # a finer model this close to the raw one's place needs no moving


class StepFailed(Exception):
    """A step of one figure failed; its words go into the report."""


def low_priority() -> dict:
    """subprocess options that let everything else on the machine go first."""
    if os.name == "nt":
        return {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS}
    return {"preexec_fn": lambda: os.nice(10)}  # pragma: no cover - not Windows


class Runner:
    """Runs the figures' steps and writes down what each did (<out>/<name>/figure.json)."""

    def __init__(self, out: Path, locks: list[Path] = (), cpu: bool = False, lock_minutes: float = LOCK_MINUTES,
                 fresh: bool = False):
        self.out, self.locks, self.cpu, self.lock_minutes = Path(out), list(locks), cpu, lock_minutes
        self.fresh = fresh
        self.started = time.time()
        self.states: dict[str, dict] = {}

    def say(self, text: str, plain: bool = False) -> None:
        line = text if plain else f"[{time.time() - self.started:6.0f}s] {text}"
        print(line, flush=True)
        self.out.mkdir(parents=True, exist_ok=True)
        with open(self.out / "run.log", "a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    # --- what a figure's run wrote down ---

    def folder(self, figure: fm.Figure) -> Path:
        return self.out / figure.name

    def state(self, figure: fm.Figure) -> dict:
        if figure.name not in self.states:
            path = self.folder(figure) / "figure.json"
            self.states[figure.name] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        return self.states[figure.name]

    def note(self, figure: fm.Figure, /, **values) -> None:
        state = self.state(figure)
        state.update(values)
        self.folder(figure).mkdir(parents=True, exist_ok=True)
        (self.folder(figure) / "figure.json").write_text(json.dumps(state, indent=1, default=str), encoding="utf-8")

    def kept(self, figure: fm.Figure, step: str, fingerprint: dict, *files: Path) -> bool:
        """Whether STEP was done before on the same inputs and its FILES are still there."""
        before = None if self.fresh else self.state(figure).get("steps", {}).get(step)
        return before is not None and before["fingerprint"] == fingerprint and all(Path(f).is_file() for f in files)

    def done(self, figure: fm.Figure, step: str, fingerprint: dict, started: float) -> None:
        steps = dict(self.state(figure).get("steps", {}))
        steps[step] = {"fingerprint": fingerprint, "seconds": round(time.time() - started, 1)}
        self.note(figure, steps=steps, seconds=round(sum(s["seconds"] for s in steps.values()), 1))

    # --- running a tool ---

    def call(self, command: list, log: Path, what: str, gpu: bool, cwd: Path = REPO, env: dict | None = None) -> None:
        """Run COMMAND with its output in LOG, on the graphics card only under the locks; StepFailed when it fails."""
        command = [str(c) for c in command]
        log.parent.mkdir(parents=True, exist_ok=True)
        environ = processes.child_env(**(env or {}), **({DEVICE_VAR: "cpu"} if self.cpu else {}))
        locked = gpu_locks(self.locks, what, self.lock_minutes * 60) if gpu and self.locks else nullcontext()
        with locked, open(log, "a", encoding="utf-8") as handle:
            handle.write(subprocess.list2cmdline(command) + "\n")
            handle.flush()
            try:
                code = subprocess.run(command, cwd=str(cwd), env=environ, stdout=handle, stderr=subprocess.STDOUT,
                                      timeout=STEP_HOURS * 3600, check=False,
                                      **(low_priority() if self.cpu else {})).returncode
            except subprocess.TimeoutExpired:
                raise StepFailed(f"{what} ran longer than {STEP_HOURS:g} hours and was stopped; see {log}") from None
        if code != 0:
            raise StepFailed(f"{what} failed (exit {code}): {_last_line(log)}; see {log}")

    # --- rig ---

    def rig(self, figure: fm.Figure) -> Path:
        """The raw model with the auto-rig's skeleton."""
        import autorig_api as rigger

        source, result = rig_files(self.folder(figure), figure)
        fingerprint = _fingerprint({}, [figure.source], {"step": "rig"})
        if self.kept(figure, "rig", fingerprint, result):
            self.say(f"{figure.name}: rig kept from the run before")
            return result
        if not rigger.installed():
            raise StepFailed("the auto-rig is not installed (studio: Setup & Status, or scripts/bootstrap_autorig.py)")
        started = time.time()
        source.parent.mkdir(parents=True, exist_ok=True)
        result.parent.mkdir(parents=True, exist_ok=True)
        data = figure.source.read_bytes()
        source.write_bytes(data)                       # copied: a path with umlauts or spaces trips the rigger
        result.unlink(missing_ok=True)
        for note in (rigger.ensure_port_patch(), rigger.ensure_diffusers()):
            if note:
                self.say(f"{figure.name}: {note}")
        log, env = self.folder(figure) / "rig" / "rig.log", {"HF_HUB_OFFLINE": "1", **rigger.rig_ports()}
        making = result.with_name("making.glb")        # named as finished only once it is
        making.unlink(missing_ok=True)
        for number, (command, cwd) in enumerate(rigger.rig_commands(source, making)):
            self.say(f"{figure.name}: {'the auto-rig' if number == 0 else 'the skin weights cleaned'}")
            self.call(command, log, f"rig {figure.name}", gpu=number == 0, cwd=Path(cwd), env=env)
        if not making.is_file():
            raise StepFailed(f"the auto-rig wrote no model; see {log}")
        making.replace(result)
        record = rigger.rig_record(figure.source.name, data, rigger.source_record_for(figure.source),
                                   "a model made elsewhere")
        write_provenance(result.with_suffix(".provenance.json"), record)
        fit = rigger.rig_fit(result)
        if not fit.get("humanoid"):
            raise StepFailed(f"the skeleton is no person's ({fit.get('message', 'unreadable')}); a figure that is none "
                             "takes \"rig\": false")
        self.done(figure, "rig", fingerprint, started)
        return result

    # --- finish ---

    def finer(self, figure: fm.Figure) -> Path | None:
        """The finer model, in the raw one's place (a moved copy when it lies elsewhere or is another size)."""
        if figure.fine is None:
            return None
        raw = fm.bounds(figure.source)
        try:
            scale, shift = fm.fit_fine(raw, fm.bounds(figure.fine))
        except ValueError as error:
            raise StepFailed(str(error)) from None
        height = float(raw[1][1] - raw[0][1])
        if abs(scale - 1) < SMALL_FIT and max(abs(v) for v in shift) < SMALL_FIT * height:
            return figure.fine
        moved = self.folder(figure) / "input" / "fine.glb"
        moved.parent.mkdir(parents=True, exist_ok=True)
        moved.write_bytes(fm.moved_glb(figure.fine.read_bytes(), scale, shift))
        return moved

    def finish(self, figure: fm.Figure) -> Path:
        """The finished figure from its rigged model, or from the raw one when it gets no skeleton."""
        folder = self.folder(figure)
        result = folder / f"{figure.name}.glb"
        base = figure.source
        if figure.rig:
            base = figure.rigged or rig_files(folder, figure)[1]
            if not base.is_file():
                raise StepFailed("it has no skeleton yet: run --stage rig first")
        settings = {k: str(v) for k, v in vars(figure).items() if k not in ("drawing", "name", "glow_own_paint")}
        if figure.rig and figure.glow and figure.glow_own_paint and "--glow-own-paint" not in figure.options:
            settings["options"] = str([*figure.options, "--glow-own-paint"])
        fingerprint = _fingerprint({}, [p for p in (base, figure.source, figure.fine) if p], {"step": "finish", **settings})
        if self.kept(figure, "finish", fingerprint, result):
            self.say(f"{figure.name}: finished in the run before")
            return result
        started = time.time()
        result.unlink(missing_ok=True)
        made = folder / "game" / f"{figure.name}.glb"
        made.parent.mkdir(parents=True, exist_ok=True)
        made.unlink(missing_ok=True)
        fine = self.finer(figure)
        if not figure.rig:                             # the game step smooths its normal source itself
            smooth = folder / "input" / "smooth.glb"
            smooth.parent.mkdir(parents=True, exist_ok=True)
            smooth.write_bytes(fm.smoothed_glb((fine or figure.source).read_bytes()))
            fine = smooth
        commands = finish_commands(figure, folder, base, fine)
        gpu = figure.rig and not self.cpu and bool(bake_kinds())      # the prop route bakes on the processor anyway
        for what, command, written in commands:
            self.say(f"{figure.name}: {what}")
            self.call(command, folder / "game" / "finish.log", f"{what} {figure.name}", gpu=gpu)
            if not written.is_file():
                raise StepFailed(f"{what} wrote no model; see {folder / 'game' / 'finish.log'}")
        glb, report = figure_tidy.tidy(commands[-1][2].read_bytes(), figure.glow_gap)
        self.say(f"{figure.name}: {tidy_words(report)}")
        result.write_bytes(glb)
        for suffix in (".report.json", ".provenance.json", ".prop.json", ".pose.png", ".colour.png"):
            for beside in (made.with_suffix(suffix), made.with_name(figure.name + suffix)):
                if beside.is_file():
                    shutil.copy2(beside, result.with_name(figure.name + suffix))
                    break
        self.note(figure, tidy=report, glow_share=glow_share(folder / "game", figure), glb=str(result))
        self.done(figure, "finish", fingerprint, started)
        return result

    # --- check ---

    def check(self, figure: fm.Figure) -> dict:
        """What a second look finds on the finished figure, and what its file holds."""
        glb = self.folder(figure) / f"{figure.name}.glb"
        fingerprint = _fingerprint({}, [glb], {"step": "check", "version": CHECK_VERSION})
        saved = self.state(figure).get("check") or {}
        if self.kept(figure, "check", fingerprint, *(saved.get("tiles") or {}).values()):
            return saved
        self.say(f"{figure.name}: checked, still and moving")
        started = time.time()
        facts = fm.mesh_facts(glb)
        if facts.get("points_with_bad_weights"):
            raise StepFailed(f"{facts['points_with_bad_weights']} points of the finished figure have broken skin weights")
        if figure.rig and facts.get("skins") != 1:
            raise StepFailed("the finished figure has no skeleton")
        page_folder = self.folder(figure) / "check"
        looked = look_at(figure, glb, page_folder)
        self.note(figure, facts=facts, raw=fm.mesh_facts(figure.source) if figure.source.is_file() else {}, check=looked,
                  glb=str(glb))
        self.done(figure, "check", fingerprint, started)
        return looked

    def batch(self, made: list[fm.Figure], listed: list[fm.Figure]) -> list[fm.Figure]:
        """Every figure of the batch folder, in the figures file's order (LISTED): those MADE by this run and those an
        earlier run left there, so the report always tells about all of them."""
        there = {p.parent.name for p in self.out.glob("*/figure.json")} | {f.name for f in made}
        known = {f.name: f for f in [*listed, *made]}                  # this run's settings win
        order = [f.name for f in [*listed, *made] if f.name in there]
        out = []
        for name in dict.fromkeys([*order, *sorted(there)]):
            if name not in known:
                path = self.out / name
                state = json.loads((path / "figure.json").read_text(encoding="utf-8"))
                known[name] = fm.remembered(name, path, state)
            out.append(known[name])
        return out


def raw_tile(figure: fm.Figure, folder: Path) -> str | None:
    """The raw model's picture for a figure no check has drawn (it failed, or only has its skeleton)."""
    file = folder / "check" / "overview_raw.png"
    if not figure.source.is_file():
        return None
    if not file.is_file() or file.stat().st_mtime < figure.source.stat().st_mtime:
        from image_to_3dlab import colour_compare as cc

        file.parent.mkdir(parents=True, exist_ok=True)
        batch_overview.view(cc.read_model(figure.source), batch_overview.FRONTS[figure.front]).save(file)
    return str(file)


def write_batch(runner: Runner, figures: list[fm.Figure]) -> tuple[Path, str]:
    """(the page, the one line) that tell about FIGURES: the overview picture, index.html and report.json."""
    states = {f.name: runner.state(f) for f in figures}
    line, entries = fm.summary([f.name for f in figures], states), []
    for figure in figures:
        state = states[figure.name]
        word, why = fm.verdict(state)
        tiles = (state.get("check") or {}).get("tiles") if word != "failed" else None
        if not tiles:
            try:
                tiles = {"raw": raw_tile(figure, runner.folder(figure))}
            except Exception as error:                     # a file no program reads is named by its failure already
                tiles = {"raw": None}
                why = why or str(error)
        triangles = (state.get("facts") or {}).get("triangles") if word != "failed" else None
        if word == "failed" and state.get("status") != "failed":
            word = "waiting"
        entries.append({"name": figure.name, "verdict": word, "why": why, "tiles": tiles,
                        "facts": f"{triangles:,} triangles" if triangles else ""})
    folder = runner.out / "report"
    picture = batch_overview.overview(folder / "overview.jpg", entries, line)
    return fm.write_report(folder, figures, states, overview=picture), line


def rig_files(folder: Path, figure: fm.Figure) -> tuple[Path, Path]:
    """(the raw model's copy, the rigged model) in a figure's run FOLDER."""
    return folder / "input" / "source.glb", folder / "rig" / f"{figure.name}_rigged.glb"


def finish_commands(figure: fm.Figure, folder: Path, base: Path, fine: Path | None = None) -> list[tuple]:
    """[(what it does, its command, the file it writes)] that make the game figure from BASE."""
    made = folder / "game" / f"{figure.name}.glb"
    if figure.rig:
        return [("thinned and baked", [PYTHON, SCRIPTS / "game_ready.py", base, made, *fm.game_options(figure, fine)],
                 made)]
    from finish_props import ANGLE
    from retopo_repaint import bake_command, retopo_command

    from image_to_3dlab.blender import find_blender

    blender = find_blender()
    if blender is None:
        raise StepFailed("needs Blender 4.2 or newer: set I2L_BLENDER")
    thin, hard, detailed = (folder / "game" / f"{name}.glb" for name in ("thin", "hard", "detail"))
    return [("thinned", retopo_command(base, thin, figure.triangles, figure.atlas, ANGLE, fm.PROP_VOXEL, 0.0,
                                       0.8, 1.45, blender=blender), thin),
            ("made hard along the raw model's own hard edges",          # a plate's rim or a claw stays hard (#352)
             [PYTHON, SCRIPTS / "prop_ready.py", thin, folder / "game", "--name", "hard", "--harden-along", base,
              "--crease-reach", str(fm.PROP_CREASE_REACH)], hard),
            ("its normals baked", bake_command(fine or base, hard, detailed, figure.atlas, blender=blender), detailed),
            ("made game-ready", [PYTHON, SCRIPTS / "prop_ready.py", detailed, folder / "game",
                                 *fm.prop_options(figure)], folder / "game" / f"{figure.name}_LOD0.glb")]


def glow_share(folder: Path, figure: fm.Figure) -> float:
    """How much of the figure's paint glows, from the game step's own report."""
    report = folder / (f"{figure.name}.report.json" if figure.rig else f"{figure.name}.prop.json")
    if not report.is_file():
        return 0.0
    data = json.loads(report.read_text(encoding="utf-8"))
    return float((data.get("colour") or {}).get("glow_share") or 0.0) if figure.rig else float(
        (data.get("lods") or [{}])[0].get("glow_share") or 0.0)


def tidy_words(report: dict) -> str:
    """What the four repairs did, in one line."""
    legs, gap, unused, strays = (report[k] for k in ("between_legs", "glow_gap", "unused", "strays"))
    words = [f"{strays['changed']} points on a far bone brought home"] if strays["changed"] else []
    if strays["torn_edges"]:
        words.append(f"{strays['torn_edges']} edges still join far bones (a cape, or two limbs grown together: the motion "
                     "check tells)")
    words += [f"between the legs {legs['changed']} points blended" if legs["changed"] else
             f"between the legs as it was ({legs['why']})"]
    words.append(f"{gap['faded_texels']} of {gap['glowing_texels']} glowing texels faded at an island's edge "
                 f"(a halo of {gap['gap_texels']} texels fell on other parts with {gap['spill_before']:.1%}, now "
                 f"{gap['spill_after']:.1%})" if "spill_before" in gap else gap.get("why", "no glow map"))
    if "bytes_before" in unused:
        words.append(f"{(unused['bytes_before'] - unused['bytes_after']) / 1e6:.1f} MB of unused data dropped")
    return "; ".join(words)


def look_at(figure: fm.Figure, glb: Path, folder: Path) -> dict:
    """figure_check on a figure with a skeleton; without one its colours against the raw model's. "doubts" is what a
    person should look at, in plain words, "tiles" its pictures for the batch's overview."""
    from image_to_3dlab import colour_compare as cc
    from image_to_3dlab import figure_check as fc

    folder.mkdir(parents=True, exist_ok=True)
    raw = cc.read_model(figure.source) if figure.source.is_file() else None
    game = glb.with_name(f"{figure.name}.report.json" if figure.rig else f"{figure.name}.prop.json")
    game = json.loads(game.read_text(encoding="utf-8")) if game.is_file() else {}
    tiles = {"raw": batch_overview.view(raw, batch_overview.FRONTS[figure.front]) if raw else None}
    if figure.rig:
        checked = fc.check(glb, raw=raw)
        found = batch_overview.doubts(checked, raw, game)
        page = fc.write_report([checked], folder, f"Check: {figure.name}")
        model, patches = checked.figure.model, glb.with_name(f"{figure.name}.colour.png")
        moving = {f"moving: {words.split('(')[-1].rstrip(')')}": picture
                  for words, picture in checked.pictures.values()}
        more = {"failed": [r.name for r in checked.results if r.status == "fail"],
                "look": [r.name for r in checked.results if r.status == "look"],
                "results": [r.as_dict() for r in checked.results]}
        close = batch_overview.close_picture(checked, found, patches)
    else:
        model, page = cc.read_model(glb), folder / f"{figure.name}_colour.png"
        page.unlink(missing_ok=True)
        wrong = cc.marked_picture(raw, model, page, ignore=cc.read_glow(glb)) if raw else []
        found = batch_overview.doubts(fc.Checked(glb, [], {}), None,
                                      {"colour_check": {"patches": wrong}, "problems": game.get("problems")})
        moving = {"left side": batch_overview.view(model, (1.0, 0.0, 0.0))}
        more = {"failed": [], "look": [str(p) for p in wrong]}
        close = Image.open(page) if wrong else None
        page = page if page.is_file() else None
    tiles |= {"front": batch_overview.view(model, (0.0, 0.0, 1.0)), "back": batch_overview.view(model, (0.0, 0.0, -1.0)),
              **moving, "look here": close}
    words = [w for w, _ in found]
    return {"doubts": words, "words": "look: " + "; ".join(words) if words else "passed",
            "page": str(page) if page else None, "tiles": batch_overview.save(tiles, folder), **more}


def show_plan(figures: list[fm.Figure], runner: Runner, stage: str) -> None:
    """Every figure and the commands its steps would run; nothing runs."""
    import autorig_api as rigger

    for figure in figures:
        folder = runner.folder(figure)
        size = f"{figure.height:g} m" if figure.height else "its own size" if not figure.rig else "1.8 m"
        print(f"\n{figure.name}: {figure.source}\n  {size}, about {figure.triangles} triangles, texture {figure.atlas}, "
              f"glow {', '.join(figure.glow) or 'none'}, "
              + ("no skeleton" if not figure.rig else f"skeleton from {figure.rigged}" if figure.rigged else "auto-rig")
              + (f", normal map from {figure.fine}" if figure.fine else ""))
        source, rigged = rig_files(folder, figure)
        commands = []
        if figure.rig and not figure.rigged and stage in ("rig", "all"):
            commands += [("rig", command) for command, _ in rigger.rig_commands(source, rigged)]
        if stage in ("finish", "all"):
            base = (figure.rigged or rigged) if figure.rig else figure.source
            commands += [("finish", command) for _, command, _ in finish_commands(figure, folder, base, figure.fine)]
        for step, command in commands:
            print(f"  {step}: {subprocess.list2cmdline([str(c) for c in command])}")


def run(figures: list[fm.Figure], runner: Runner, stage: str = "all", listed: list[fm.Figure] = ()) -> int:
    """Every figure through STAGE's steps, then one report on the whole batch folder (LISTED: every figure of the
    figures file, also those `--only` left out); 1 when one is not where the stage should have brought it."""
    trouble: dict[str, str] = {}
    for figure in figures:
        runner.note(figure, figure={k: v for k, v in asdict(figure).items() if k != "name"})

    def attempt(figure: fm.Figure, what: str, step) -> None:
        try:
            step(figure)
        except (Exception, SystemExit) as error:          # one figure's trouble is never the others'
            why = str(error) or type(error).__name__
            if not isinstance(error, StepFailed):
                why = f"{type(error).__name__}: {why}"
            trouble[figure.name] = why
            runner.note(figure, status="failed", why=why)
            runner.say(f"{figure.name}: {what} FAILED: {why}")

    def finish_and_check(figure: fm.Figure) -> None:
        runner.finish(figure)
        looked = runner.check(figure)
        runner.note(figure, status="finished", why="")
        runner.say(f"{figure.name}: finished, {runner.state(figure)['facts']['triangles']} triangles; {looked['words']}")

    for figure in figures:
        if stage in ("rig", "all") and figure.rig and figure.rigged is None:
            attempt(figure, "rig", runner.rig)
            if figure.name not in trouble and runner.state(figure).get("status") != "finished":
                runner.note(figure, status="rigged", why="")
    for figure in figures:
        if stage in ("finish", "all") and figure.name not in trouble:
            attempt(figure, "finish", finish_and_check)
            write_batch(runner, runner.batch(figures, listed))     # after each figure: a run broken off tells too
    made = {f.name for f in figures} if stage != "rig" else set()
    for figure in runner.batch(figures, listed):           # a figure finished before: its saved check, or a new one
        if figure.name not in made and runner.state(figure).get("status") == "finished":
            attempt(figure, "check", runner.check)
    page, line = write_batch(runner, runner.batch(figures, listed))
    runner.say(f"report {page}; all in one picture: {page.with_name('overview.jpg')}")
    runner.say(line, plain=True)
    return 1 if trouble else 0


def hibernate() -> int:  # pragma: no cover - never in a test
    return subprocess.run(["shutdown", "/h"], check=False).returncode


def then_hibernate(out: Path, seconds: int = HIBERNATE_SECONDS) -> bool:
    """Hibernate after SECONDS unless the file OUT/stay_awake or Ctrl+C stops it; whether it was done. Its words go to
    the error stream, so the summary stays the last line of the output."""
    key = out / STAY_AWAKE

    def say(text: str) -> None:
        print(text, file=sys.stderr, flush=True)
        with open(out / "run.log", "a", encoding="utf-8") as handle:
            handle.write(text + "\n")

    say(f"everything is written; this computer hibernates in {seconds} seconds. To stop it: Ctrl+C, or a file {key}")
    try:
        for _ in range(seconds):
            if key.exists():
                key.unlink()                               # it counts once, not for the next run
                say(f"it stays awake: {key} was there")
                return False
            time.sleep(1)
    except KeyboardInterrupt:
        say("it stays awake: Ctrl+C")
        return False
    say("hibernating now")
    code = hibernate()
    if code:
        say(f"Windows refused the hibernation (exit {code}); `powercfg /h on` in an administrator's window allows it")
    return code == 0


def write_figures(models: list[Path], file: Path | None, paths: list[Path]) -> int:
    """`--write-figures`: a first figures file for MODELS, beside them when FILE is not named."""
    first = paths[0].resolve()
    file = (file or (first if first.is_dir() else first.parent) / "figures.json").resolve()
    if file.exists():
        print(f"{file} is there already; name another file or take it away", file=sys.stderr)
        return 1
    figures, _ = fm.plan(models)
    if not figures:
        print("no GLB found", file=sys.stderr)
        return 1
    file.parent.mkdir(parents=True, exist_ok=True)
    data = fm.suggested_figures(figures, file.parent, lambda text: print(text, flush=True))
    file.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(figures)} figures written to {file}: correct the names, heights and glow colours, then run it with "
          "--figures")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", type=Path, nargs="*", metavar="FOLDER_OR_GLB",
                        help="raw models, or folders searched for them (with --figures: may be left out)")
    parser.add_argument("--out", type=Path, help="where the finished figures go")
    parser.add_argument("--figures", type=Path, help="the figures file: names, sizes, glow (see above)")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="only these figures")
    parser.add_argument("--stage", choices=STAGES, default="all",
                        help="rig: only the skeletons (graphics card); finish: everything after them (default all)")
    parser.add_argument("--rigged", type=Path, metavar="GLB", help="the one figure's model with its skeleton: no rig step")
    parser.add_argument("--gpu-lock", type=Path, action="append", default=[], metavar="DIR",
                        help="a lock folder every step on the graphics card takes first (repeatable)")
    parser.add_argument("--lock-minutes", type=float, default=LOCK_MINUTES, help="how long a step waits for a lock")
    parser.add_argument("--cpu", action="store_true",
                        help="bake on the processor at low priority: slower, and the graphics card stays free")
    parser.add_argument("--fresh", action="store_true",
                        help="make the stage's steps again, also those done before (after an update of AssetFurnace)")
    parser.add_argument("--dry-run", action="store_true", help="list the figures and their commands, run nothing")
    parser.add_argument("--write-figures", type=Path, nargs="?", const=True, metavar="FILE",
                        help="write a first figures file for the models found, to correct by hand (default: figures.json "
                             "in their folder), and make nothing")
    parser.add_argument("--then", choices=("hibernate",),
                        help="hibernate: the computer goes into hibernation two minutes after everything is written "
                             "(Windows); a file stay_awake in --out, or Ctrl+C, stops it")
    args = parser.parse_args(argv)
    if args.write_figures:
        if not args.models:
            parser.error("--write-figures needs the folder with the models")
        try:
            return write_figures(fm.find_models(args.models), None if args.write_figures is True else args.write_figures,
                                 args.models)
        except ValueError as error:
            parser.error(str(error))
    if args.out is None:
        parser.error("--out DIR says where the finished figures go")
    if args.then and os.name != "nt":
        parser.error("--then hibernate is not supported on this system, only on Windows")
    if not args.models and not args.figures:
        parser.error("name a folder or a GLB, or give --figures")
    try:
        models, entries = fm.find_models(args.models), fm.read_figures(args.figures) if args.figures else None
        figures, left = fm.plan(models, entries, args.only, args.rigged)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))
    try:
        listed = fm.plan(models, entries)[0] if args.only else figures
    except ValueError:                                     # one this run does not make has lost a file: no matter here
        listed = figures
    if not figures:
        parser.error("no model to make: no GLB found" + (", or none the figures file names" if args.figures else ""))
    runner = Runner(args.out.resolve(), [p.resolve() for p in args.gpu_lock], args.cpu, args.lock_minutes, args.fresh)
    if args.dry_run:
        for model in left:
            print(f"left out, not in the figures file: {model}")
        show_plan(figures, runner, args.stage)
        print(f"\n{len(figures)} figures; nothing was run")
        return 0
    for model in left:
        runner.say(f"left out, not in the figures file: {model}")
    try:
        code = run(figures, runner, args.stage, listed)
    except Exception:
        if not args.then:
            raise
        runner.say(traceback.format_exc())                 # nobody is there to see it: written down, then to sleep
        code = 1
    if args.then:
        then_hibernate(runner.out)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
