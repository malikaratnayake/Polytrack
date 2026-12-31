"""The ``polytrack`` command.

    polytrack init my_project.yaml     make a project file by answering a few questions
    polytrack check my_project.yaml    look for problems before a long run
    polytrack run my_project.yaml      track every video (run it again to continue)
    polytrack status my_project.yaml   which videos are finished
    polytrack export my_project.yaml   make visits.csv and summary.csv again
    polytrack stitch my_project.yaml   rejoin tracks that were split when an insect was hidden
    polytrack tool NAME ...            the other tools (polytrack tool lists them)

Every command takes a project file or a complete YAML config. The older form,
``polytrack --config my_config.yaml ...``, keeps working (see main.py).
"""

from __future__ import annotations

import argparse
import os
import re
import runpy
import sys
from pathlib import Path

import yaml

from polytrack import run_control


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in COMMANDS:
        try:
            code = COMMANDS[argv[0]](argv[1:])
        except SystemExit as exc:
            if not isinstance(exc.code, str):
                raise
            print(exc.code, file=sys.stderr)
            code = run_control.EXIT_SETUP
        except KeyboardInterrupt:
            code = run_control.EXIT_INTERRUPTED
        if code:
            sys.exit(code)
        return
    if argv == ["--help-all"]:
        argv = ["--config", "", "--help"]
    if argv and argv[0].startswith("-") and argv[0] not in ("-h", "--help"):
        _run_engine(argv)
        return
    print(__doc__)
    if argv and argv[0] not in ("-h", "--help"):
        print(f"Unknown command: {argv[0]}", file=sys.stderr)
        sys.exit(run_control.EXIT_SETUP)


def _run_engine(argv: list[str]) -> None:
    from polytrack import main as engine       # loads OpenCV and the detectors
    engine.cli_main(argv)


def _parser(command: str, description: str) -> argparse.ArgumentParser:
    return argparse.ArgumentParser(prog=f"polytrack {command}", description=description)


# ------------------------------------------------------------------- init

def _ask(question: str, default: str = "") -> str:
    try:
        answer = input(f"{question}{f' [{default}]' if default else ''}: ").strip()
    except EOFError:
        answer = ""
    # A path dragged into a terminal arrives quoted, or with escaped spaces.
    if len(answer) > 1 and answer[0] == answer[-1] and answer[0] in "'\"":
        answer = answer[1:-1]
    elif os.name != "nt":
        answer = re.sub(r"\\(.)", r"\1", answer)
    return answer or default


def model_class_names(path: str | Path) -> dict[int, str] | None:
    """{class id: name} stored in a YOLO model; None if they cannot be read."""
    if Path(path).suffix.lower() != ".pt":
        return None
    try:
        from ultralytics import YOLO
        return {int(k): str(v) for k, v in dict(YOLO(str(path)).names).items()}
    except Exception:
        return None


def _label(name: str) -> str:
    """A class name that is safe in a file name (tracks are named after it)."""
    return re.sub(r"[^\w-]+|_", "-", name.strip()).strip("-") or "insect"


def _choose_classes(model: str, wanted: str | None, what: str, interactive: bool) -> tuple[list[str], list[int]]:
    names = model_class_names(model)
    if not names:
        if wanted:
            raise SystemExit(f"The class names in {model} cannot be read, so --{what} cannot be used. Leave it out, "
                             "then set the labels and classes in the project file.")
        print(f"The class names in {model} cannot be read; tracking class 0 as '{what[:-1]}'. "
              "Edit labels and classes in the project file if that is wrong.")
        return [what[:-1]], [0]
    if wanted is None and interactive and len(names) > 1:
        print(f"This model recognises: {', '.join(names.values())}")
        wanted = _ask(f"Which {what} are you looking for? (comma-separated)", "all")
    if not wanted or wanted.strip().lower() == "all":
        chosen = list(names)
    else:
        by_name = {n.lower(): i for i, n in names.items()}
        asked = [w.strip() for w in wanted.split(",") if w.strip()]
        unknown = [w for w in asked if w.lower() not in by_name]
        if unknown:
            raise SystemExit(f"{model} does not recognise {', '.join(unknown)}. It knows: {', '.join(names.values())}")
        chosen = list(dict.fromkeys(by_name[w.lower()] for w in asked))
    return [_label(names[i]) for i in chosen], chosen


def _existing(path: str, what: str) -> str:
    full = Path(path).expanduser().resolve()
    if not full.exists():
        raise SystemExit(f"The {what} does not exist: {full}")
    return str(full)


def init(argv: list[str]) -> int:
    ap = _parser("init", "Make a project file. Questions you do not answer with an option are asked.")
    ap.add_argument("project", nargs="?", default="polytrack_project.yaml", help="file to write")
    ap.add_argument("--videos", help="a video, or a folder of videos")
    ap.add_argument("--output", help="folder for the results")
    ap.add_argument("--model", help="insect detection model (.pt, .onnx or .pth)")
    ap.add_argument("--motion-only", action="store_true", help="find insects by movement alone, without a model")
    ap.add_argument("--insects", help="insects to track, by the model's names, comma-separated (default: all)")
    ap.add_argument("--flower-model", help="flower detection model; turns on flower visits")
    ap.add_argument("--flowers", help="flowers to track, by the model's names (default: all)")
    ap.add_argument("--preset", action="append", default=[], help="e.g. windy_site; can be given more than once")
    ap.add_argument("--force", action="store_true", help="replace an existing project file")
    args = ap.parse_args(argv)

    from polytrack.config import presets, project
    path = Path(args.project).expanduser()
    if path.suffix.lower() not in (".yaml", ".yml"):
        path = path.with_name(path.name + ".yaml")
    if path.exists() and not args.force:
        raise SystemExit(f"{path} already exists. Choose another name, or use --force to replace it.")
    for name in args.preset:
        presets.resolve_preset(name)

    ask = sys.stdin.isatty()
    videos = args.videos or (_ask("Where are your videos? (a folder, or one video)") if ask else "")
    if not videos:
        raise SystemExit("Say where your videos are with --videos.")
    videos = _existing(videos, "video folder")
    from polytrack.videos import find_videos
    if not find_videos(videos).videos:
        raise SystemExit(f"No videos found in {videos}.")

    # Named after the videos: two sites side by side must not share one folder.
    beside = str(Path(videos).parent / f"{Path(videos).stem if Path(videos).is_file() else Path(videos).name}_results")
    output = args.output or (_ask("Where should the results go?", beside) if ask else beside)
    model = args.model
    if not model and not args.motion_only:
        model = _ask("Insect detection model file (leave empty to use movement alone)") if ask else ""
        if not model and not ask:
            raise SystemExit("Give an insect detection model with --model, or use --motion-only.")
    flower_model = args.flower_model
    if not flower_model and ask and _ask("Do you want to record flower visits? (yes/no)", "no").lower() in ("y", "yes"):
        flower_model = _ask("Flower detection model file")
        if not flower_model:
            raise SystemExit("Recording flower visits needs a flower detection model. Nothing was written.")

    changes: dict = {"directories": {"source": videos, "output": str(Path(output).expanduser().resolve())}}
    if model:
        model = _existing(model, "insect model")
        labels, classes = _choose_classes(model, args.insects, "insects", ask)
        n = len(classes)
        changes["insect_tracking"] = {
            "labels": labels, "classes": classes,
            "detector_properties": {"dl_detection": {
                "model": model, "detection_confidence": [0.2] * n, "detection_confidence_floor": [0.05] * n}}}
    else:
        changes["insect_tracking"] = {"detectors": ["fgbg_detection"]}
    if flower_model:
        flower_model = _existing(flower_model, "flower model")
        labels, classes = _choose_classes(flower_model, args.flowers, "flowers", ask)
        changes["flower_tracking"] = {"track": True, "labels": labels, "classes": classes,
                                      "detector_properties": {"model": flower_model}}

    data = {project.MARKER: 1, **({"presets": args.preset} if args.preset else {}),
            **project.relative(changes, path.parent)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Polytrack project. Only settings that differ from the defaults are listed here.\n"
                "# Every setting: https://github.com/malikaratnayake/Polytrack/blob/main/docs/configuration.md\n")
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
    print(f"\nWrote {path}\nNext:  polytrack check \"{path}\"\n       polytrack run \"{path}\"")
    return 0


# ------------------------------------------------------------- check, run

def check(argv: list[str]) -> int:
    ap = _parser("check", "Look for problems before a long run. Exit code 1 if something needs fixing.")
    ap.add_argument("project")
    args = ap.parse_args(argv)
    from polytrack.config.lint import lint
    from polytrack.config.project import load_config
    config = load_config(args.project)
    problems, warnings = [], []

    from polytrack import main as engine
    from polytrack.videos import find_videos
    try:
        engine.validate_config(engine.Config(config["directories"]), engine.Config(config["insect_tracking"]),
                               engine.Config(config["flower_tracking"]), args.project, config)
        engine.check_output_folder(config["directories"].get("output"), create=False)
    except SystemExit as exc:
        problems.append(str(exc.code))
    source = config["directories"].get("source") or ""
    videos = find_videos(source).videos if source else []
    try:
        engine.flower_annotations(engine.Config(config["flower_tracking"]), videos)
    except SystemExit as exc:
        if not any("annotation_directory" in p for p in problems):
            problems.append(str(exc.code))
    warnings += [f"{where}: {message}" for level, where, message in lint(config) if level == "warn"]

    from polytrack.detection_backends import BACKEND_YOLO, UnsupportedArchitectureError, resolve_backend
    insects, flowers = config["insect_tracking"], config["flower_tracking"]
    uses = [("insect", insects, (insects.get("detector_properties") or {}).get("dl_detection") or {},
             "dl_detection" in (insects.get("detectors") or [])),
            ("flower", flowers, flowers.get("detector_properties") or {},
             flowers.get("track") and flowers.get("position_source", "detection") == "detection")]
    for what, section, detector, used in uses:
        model = detector.get("model") or ""
        names = model_class_names(model) if used and Path(model).is_file() else None
        if not names:
            if used and Path(model).is_file() and Path(model).suffix.lower() == ".pt":
                try:
                    if resolve_backend(detector.get("architecture"), model) == BACKEND_YOLO:
                        problems.append(f"The {what} model cannot be read: {model}")
                except UnsupportedArchitectureError:
                    pass                 # reported above
            continue
        labels, classes = section.get("labels") or [], section.get("classes") or []
        print(f"{what.capitalize()} model: " + ", ".join(
            f"{label} = {names.get(c, '?')}" for label, c in zip(labels, classes)))
        for c in classes:
            if c not in names:
                problems.append(f"{what}_tracking.classes: the {what} model has no class {c}. "
                                f"It has: {', '.join(f'{i} {n}' for i, n in names.items())}")
        if len(labels) != len(classes):
            problems.append(f"{what}_tracking: {len(labels)} labels but {len(classes)} classes")

    from polytrack.video_check import check_video
    start = config["source"].get("start_frame")
    start = start if isinstance(start, int) else 0       # anything else was reported above
    minutes = 0.0
    for video in videos:
        r = check_video(video)
        if r["fps"] > 0:
            minutes += r["frames"] / r["fps"] / 60
        if 0 < r["frames"] < start:
            problems.append(f"{Path(video).name}: the start frame {start} is past its end ({r['frames']} frames)")
        for issue in r["issues"]:
            (warnings if r["ok"] else problems).append(f"{Path(video).name}: {issue}")
    if source and Path(source).exists() and not videos:
        problems.append(f"No videos found in {source}")
    print(f"{len(videos)} video(s), about {minutes:.0f} minutes in total")
    for text in problems:
        print(f"PROBLEM  {text}")
    for text in warnings:
        print(f"Warning  {text}")
    print("Fix the problems above before running." if problems else "Ready to run.")
    return 1 if problems else 0


def run(argv: list[str]) -> int:
    ap = _parser("run", "Track every video, then make the tables. Finished videos are skipped, so running it "
                        "again continues where it stopped. Other options are those of 'polytrack --help-all'.")
    ap.add_argument("project")
    if argv and argv[0].startswith("-") and argv[0] not in ("-h", "--help"):
        raise SystemExit("Put the project file first: polytrack run PROJECT.yaml [options]")
    ap.add_argument("--again", action="store_true", help="track finished videos again, for example with new settings")
    ap.add_argument("--workers", type=int, default=1, help="videos to track at the same time (default 1)")
    args, more = ap.parse_known_args(argv)
    given = any(a in ("--skip-existing", "--override-output") for a in more)
    _run_engine(["--config", args.project, "--num-workers", str(args.workers),
                 *([] if given else ["--override-output" if args.again else "--skip-existing"]), *more])
    return 0


# ------------------------------------------- status, stitch, export, tools

def _results_folders(project_or_folder: str) -> tuple[list[Path], dict | None]:
    """(results folders, config or None) for a project file or a results folder.
    Without an output folder, results are beside the videos, in several places."""
    path = Path(project_or_folder).expanduser()
    if path.is_dir():
        return [path / "Polytrack" if (path / "Polytrack").is_dir() else path], None
    from polytrack.config.project import load_config
    from polytrack.videos import find_videos, output_root
    config = load_config(path)
    source, output = config["directories"].get("source") or "", config["directories"].get("output")
    roots = {output_root(source, output)} if str(output or "").strip() else \
        {output_root(v, None) for v in find_videos(source).videos}
    found = sorted(r for r in roots if r.is_dir())
    if not found:
        raise SystemExit(f"There are no results yet in {output or source}.")
    return found, config


def status(argv: list[str]) -> int:
    ap = _parser("status", "Which videos are finished.")
    ap.add_argument("project")
    args = ap.parse_args(argv)
    from collections import Counter

    from polytrack.config.project import load_config
    from polytrack.results_folder import FolderLock
    from polytrack.run_summary import output_is_complete, output_is_finished
    from polytrack.video_check import check_video
    from polytrack.videos import output_folders
    directories = load_config(args.project)["directories"]
    source = directories.get("source") or ""
    folders = output_folders(source, directories.get("output")) if source else {}
    if not folders:
        raise SystemExit(f"No videos found in {source or '(no folder set)'}.")
    counts: Counter = Counter()
    for video, folder in folders.items():
        lock = FolderLock(folder)
        if lock.path.exists() and lock.in_use():
            state = "running"
        elif output_is_finished(folder):
            state = "finished" if output_is_complete(folder) else "incomplete"
        else:
            state = "stopped" if folder.is_dir() else "not started" if check_video(video)["ok"] else "unreadable"
        counts[state] += 1
        print(f"{state:<12} {os.path.relpath(video, source) if Path(source).is_dir() else Path(video).name}")
    print(f"\n{len(folders)} video(s): " + ", ".join(f"{n} {state}" for state, n in counts.items()))
    return 0


def stitch(argv: list[str]) -> int:
    ap = _parser("stitch", "Rejoin tracks that were split when an insect was hidden for a while. The original "
                           "tracks are kept; the tables are made again from the rejoined ones.")
    ap.add_argument("project", help="a project file, or a results folder (then with default settings)")
    args = ap.parse_args(argv)
    from polytrack.run_summary import output_is_finished
    from polytrack.track_stitching import stitch_settings, stitch_video, video_folders
    roots, config = _results_folders(args.project)
    settings = stitch_settings(config or {})
    folders = [f for root in roots for f in video_folders(root)]
    finished = [f for f in folders if output_is_finished(f)]
    if len(finished) < len(folders):
        print(f"{len(folders) - len(finished)} unfinished video(s) left out")
    results, failed = [], 0
    for folder in finished:
        try:
            results.append(stitch_video(folder, *settings))
        except (ValueError, TypeError, OSError) as exc:
            failed += 1
            print(f"PROBLEM  {folder.name} was not stitched: {exc}", file=sys.stderr)
    before, after = sum(r.tracklets for r in results), sum(r.tracks for r in results)
    print(f"{len(results)} video(s): {before} tracks became {after}")
    return _export(roots, None) or int(failed > 0)


def export(argv: list[str]) -> int:
    ap = _parser("export", "Make visits.csv and summary.csv again from the tracks of every video.")
    ap.add_argument("project", help="a project file, or a results folder")
    ap.add_argument("--to", help="folder to write them to (default: the results folder)")
    args = ap.parse_args(argv)
    return _export(_results_folders(args.project)[0], args.to)


def _export(roots: list[Path], to: str | None) -> int:
    from polytrack.tables import write_tables
    if to and len(roots) > 1:
        raise SystemExit("These results are in several folders, so --to cannot be used. Export each folder on its own.")
    for root in roots:
        try:
            done = write_tables(root, to, rebuild=True)
        except FileExistsError as exc:
            raise SystemExit(f"{exc}.") from None
        except OSError as exc:
            raise SystemExit(f"The tables could not be written ({exc}). If one is open in Excel, close it and "
                             "try again.") from None
        if not done["videos"]:
            raise SystemExit(f"There are no Polytrack results in {root}.")
        for again, first in done["duplicates"]:
            print(f"Warning: {again} is the same recording as {first} and is counted once")
        print(f"{done['videos']} video(s), {done['visits']} flower visits: visits.csv and summary.csv in {done['folder']}")
    return 0


def tool(argv: list[str]) -> int:
    from polytrack.resources import tools_dir
    folder = tools_dir()
    names = sorted(p.stem for p in folder.glob("*.py") if not p.stem.startswith("_"))
    if not argv or argv[0] in ("-h", "--help"):
        print("polytrack tool NAME --help shows how to use one:\n  " + "\n  ".join(names))
        return 0
    if argv[0] not in names:
        raise SystemExit(f"There is no tool called {argv[0]}. There are: {', '.join(names)}")
    sys.argv = [f"polytrack tool {argv[0]}", *argv[1:]]
    runpy.run_path(str(folder / f"{argv[0]}.py"), run_name="__main__")
    return 0


COMMANDS = {"init": init, "check": check, "run": run, "status": status,
            "stitch": stitch, "export": export, "tool": tool}


if __name__ == "__main__":
    main()
