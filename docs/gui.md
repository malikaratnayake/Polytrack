# Desktop app guide

The app goes from a folder of videos to a table of flower visits, without typing
a path or editing a file. It runs the same tracker as the `polytrack` command on
the same project file, so both give identical results.

- [Install and start](#install-and-start)
- [Your first result](#your-first-result)
- [The steps](#the-steps): [Setup](#setup), [Check](#check), [Run](#run), [Review](#review), [Results](#results)
- [Settings](#settings)
- [Text size, colours and keyboard](#text-size-colours-and-keyboard)
- [Improve the detection from your answers](#improve-the-detection-from-your-answers)
- [Troubleshooting](#troubleshooting)

## Install and start

```bash
pip install -e ".[ui]"
polytrack-ui
```

`polytrack-ui my_project.yaml` opens a project directly.

## Your first result

Click **Try the sample** on the Home page. Polytrack draws a short video of insects
on strawberry flowers, puts it in `Polytrack sample` in your Documents folder, and
opens it. Press **Looks good, run all videos**, then **See results**. It takes about a
minute, and needs no recognition file.

For your own videos, click **New project**.

## The steps

The steps are on the left. A tick means the step is finished for every video that can be opened. You can go back
to any step, and to Home by clicking **Polytrack** at the top.

### Setup

Three questions:

1. **Where are your videos?** Choose a folder, one video, or drop either on the
   window. Your videos are never changed.
2. **What are you looking for?**
   - **Particular insects** needs a *recognition file* (also called a model, usually
     ending in `.pt`) that has learned what your insects look like. Tick the kinds you
     want. If you have none, **Download the starter file** opens the published one for
     honeybees, syrphids, Lepidoptera and vespids.
   - **Anything that moves** needs no file. It also follows leaves and shadows, and
     cannot tell which insect it is, so everything it finds is marked unsure.
3. **Do you want to record flower visits?** This needs a recognition file for your
   flowers.

The project is saved as one small file beside your videos. Results go to a folder
beside them too, unless you choose another.

### Check

Polytrack tracks 20 seconds of one video, so that you see a mistake now and not after
a night of tracking. Every insect should have a box and a path. Say what you see:

| Answer | What Polytrack does |
|---|---|
| **Looks right** | Nothing changes |
| **Missing insects** | Accepts weaker evidence, and checks again |
| **Too many false ones** | Asks for stronger evidence, and checks again |
| **Windy site** | Uses the settings for moving plants, and checks again |

It then tells you how many insects it finds now, and which settings changed. **Go back
to the original settings** undoes all of it. **Ignore an area** lets you draw a box over
something that disturbs, such as a flapping label. **Try another part of the video**
moves to a different 20 seconds. Nothing is saved until you press **Looks good, run all
videos**.

### Run

One bar for the whole run and a line for each video. You can pause, or stop and
continue another day: finished videos are kept, and the one that was interrupted is
tracked again from its start. If you close the window, Polytrack asks, saves, and
then quits.

- **Done in part**: the file could not be read to its end; the part before that was tracked.
- **Did not work**: the reason is on the line. The other videos are not affected.
- If settings changed since a video was tracked, the page says so. **Track finished
  videos again** makes the results comparable.

**Show details** has the number of videos to track at the same time (2 to 4 is often
faster on a computer with a graphics card), the command that runs this project without
the app, and all messages.

### Review

Plays the clip of each insect Polytrack was unsure about, and says why.

| Answer | Key | In the results |
|---|---|---|
| **Insect** | J | Counted as confirmed |
| **Not an insect** | L | Left out, with its visits |
| **Unsure** | K | Counted as unsure |

Space plays and pauses. After an answer the next insect opens. Every answer is saved at
once, and you can change it: **Back to the last answer** (Ctrl or ⌘ with Z) returns to the
previous insect, and **Answered** or **All** in the list shows the others. If you track the
videos again, an answer is kept where the same insect is found again.

You do not have to answer all of them. Confirmed and unsure insects are always shown
separately.

### Results

The number of visits and insects, the insects of each kind, activity over time, and
visits by flower. Click a kind, or double-click a flower, to see the clips behind the
number. Activity is shown by hour of the day if every file name contains the time of
recording (such as `Site_20260512_091530.mp4`).

**Export spreadsheets** asks before it replaces older ones. It saves `visits.csv` and `summary.csv` where you like; they are in
the results folder as well. [Understanding your results](results.md) explains every
column. Visit counts are provisional: read that page before you publish.

## Settings

Most projects need no changes here. Changes are saved when you leave the page; **Undo my
changes** goes back to how it was when you opened it.

- The settings you see first are the ones a project cannot do without.
- **Fine-tune** shows settings you may want to change after your first results.
- **Expert settings** shows everything, including the inner workings of the tracking.

Point at the small **i** after a name for the full explanation. The [configuration
reference](configuration.md) lists every setting.

## Text size, colours and keyboard

The **View** menu has larger and smaller text (Ctrl or ⌘ with + and −) and a light or dark
appearance. The app works from the keyboard: Tab moves, Space or Enter presses, and the
arrow keys choose within a list. Only drawing an area to ignore needs a mouse; its position
can also be typed in Settings, under Insects.

## Improve the detection from your answers

For advanced users: **Tools › Improve the detection from your answers** opens a window with
the measurements behind every track.

- **Evaluate & tune** compares Polytrack's decisions with your answers and proposes
  settings. The ones you tick are saved in the project; track the videos again to use them.
  A few dozen answers of each kind is a useful start.
- **Create dataset** exports the insects you confirmed as a YOLO training dataset, to train
  a recognition file on your own site. Keep some videos out of it to test the new file.

`polytrack tool evaluate_annotations` and `polytrack tool export_dataset` do the same on the
command line.

## Troubleshooting

- **The app does not start, or `No module named PySide6`**: install the app with
  `pip install -e ".[ui]"`.
- **On Linux, Qt reports a missing platform plugin**: install the system libraries Qt
  needs (for example `libegl1` and `libgl1` on Ubuntu).
- **The spreadsheets could not be brought up to date**: one is open in Excel. Close it and
  open Results again.
- **"holds the results of a different video"**: two recordings have the same file name,
  which happens when cameras restart their numbering. Use a separate results folder for
  each camera or card.
- **"contains the results of another video"**: a video and a folder of videos share a
  name. Rename one of them, or use another results folder.
- **"another Polytrack run is processing this video"**: wait for that run, or stop it. The
  message names a file to delete if you are sure none is running.
