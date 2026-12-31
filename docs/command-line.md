# Command line

The commands do everything the desktop app does, with the same project files and
the same results. For a first run, see the [README](../README.md#quick-start).

| Command | What it does |
|---|---|
| `polytrack init PROJECT.yaml` | Make a project file. Asks what it needs, or takes `--videos`, `--output`, `--model` (or `--motion-only`), `--insects`, `--flower-model`, `--preset` |
| `polytrack check PROJECT.yaml` | Check settings, models and every video before a run |
| `polytrack run PROJECT.yaml` | Track every video, skipping finished ones. `--again` tracks them all again, `--workers 2` does two at a time |
| `polytrack status PROJECT.yaml` | Which videos are finished |
| `polytrack export PROJECT.yaml` | Make `visits.csv` and `summary.csv` again |
| `polytrack stitch PROJECT.yaml` | Rejoin tracks that were split when an insect was hidden |
| `polytrack tool NAME` | The [other tools](tools.md); `polytrack tool` lists them |

Every command takes a project file or a complete YAML config. `status`, `export`
and `stitch` do not need a graphics card.

## All options

The form used by earlier versions keeps working, and `polytrack run` accepts the
same options:

```
polytrack --config PATH [--input-dir PATH] [--output-dir PATH]
          [--override-output | --skip-existing] [--start-frame N] [--max-frames N]
          [--num-workers N] [--gpu-ids 0,1,2] [--preset NAME ...]
          [--record-detections DIR | --replay-detections DIR]
```

- `--config` takes a config whose `directories.source` is a video file or a
  folder of videos (`.mp4`, `.mov`, `.avi`, `.mkv`, `.mts` and similar, in
  upper or lower case). If the folder itself has no videos, its sub-folders are
  searched, and the output keeps the same sub-folders.
- `--input-dir` / `--output-dir` override the folders in the config.
- `--skip-existing` skips videos that already have a finished output and
  redoes interrupted ones, so a stopped batch can simply be restarted.
  `--override-output` reprocesses everything. Earlier results are deleted only
  once the new ones are complete; until then they are kept in a `_previous`
  folder next to the video's output folder.
- `--max-frames N` tracks only N frames of each video, to try settings quickly.
- `--num-workers N` processes N videos at once, each in its own process. The
  GPU is idle for much of a single video, so this scales batch throughput
  almost linearly on one GPU. `--gpu-ids 0,1` spreads workers over several
  GPUs.
- `--preset NAME` layers a partial config from `config/presets/` on top
  (`windy_site`, `shaky_camera`, `small_distant_insects`), or a path to your
  own YAML overlay. It can be given more than once.
- `--record-detections` / `--replay-detections` save detector output once and
  re-run tracking from it, for fast experiments with tracking settings.

## Stopping, and how a run ended

Ctrl-C (or a cluster time limit) ends the whole batch after saving the tracks
found so far. Run the same command with `--skip-existing` to continue.

At the end, Polytrack says how many videos were *done*, *skipped*, *incomplete*
(the file could not be read to its end) or *failed*, and why. Scripts can use the
exit code:

| Code | Meaning |
|---|---|
| 0 | Every video was processed or skipped (check the summary for incomplete ones) |
| 1 | At least one video failed; the others were processed |
| 2 | Nothing was run: a mistake in the settings, or no videos found |
| 130 | Stopped by the user |
| 143 | Stopped by the system, such as a cluster time limit |

Run `polytrack --help-all` for details. For a SLURM cluster, see [the cluster guide](cluster.md) and
[`examples/run_tracking.slurm`](../examples/run_tracking.slurm).
