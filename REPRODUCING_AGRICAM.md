# Reproducing the AGRICAM paper analysis

This release, **Polytrack 5.1.0**, is the version of Polytrack used to analyse
the videos in the AGRICAM paper (analysis run in September 2026):

> **[TO FILL IN: paper citation and DOI]**

The tracking code is unchanged from the version used for the paper. This
release only adds this guide, `CITATION.cff`, and the paper's settings as
`config/config.yaml`, with file paths replaced by placeholders. Later versions
of Polytrack track differently; use this tag (`v5.1.0`) to reproduce the
paper's results.

## What you need

- **Videos:** the AGRICAM recordings. **[TO FILL IN: dataset name, DOI and the
  folder within it.]**
- **Two detection models** (RF-DETR), from **[TO FILL IN: where the weights
  are published, e.g. the AGRICAM dataset's `rf-detr_models/` folder, with
  DOI]**:
  - `honeybees-rfdetrS-28Aug.pt`: insect detector (RF-DETR small)
  - `blueberryflowers-rfdetrL-28Aug.pt`: blueberry flower detector (RF-DETR
    large)
- The TRAIT trajectory model is included in this repository
  (`models/trait/`); nothing to download.
- Python 3.10 and a GPU are recommended. The analysis was run on an NVIDIA GPU
  on a SLURM cluster. It also runs on a CPU or Apple Silicon (MPS), more
  slowly. `device: auto` picks CUDA, then MPS, then CPU.

## Steps

```bash
git clone https://github.com/malikaratnayake/Polytrack.git
cd Polytrack
git checkout v5.1.0

python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Edit `config/config.yaml` and set the two model paths:

```yaml
insect_tracking:
  detector_properties:
    dl_detection:
      model: /path/to/models/honeybees-rfdetrS-28Aug.pt
flower_tracking:
  detector_properties:
    model: /path/to/models/blueberryflowers-rfdetrL-28Aug.pt
```

Then run Polytrack on the videos. `--input-dir` and `--output-dir` replace the
two directory paths in the config:

```bash
python src/main.py --config config/config.yaml \
    --input-dir /path/to/AGRICAM/videos/ \
    --output-dir /path/to/output/
```

Add `--num-workers N --gpu-ids 0,1` to process several videos at once.
`run_tracking.slurm` is an example SLURM job script.

## Settings that are present but not used

Two entries in `config/config.yaml` were not used in the paper run, so you
don't need to supply them:

- `insect_tracking.detector_properties.secondary_verification.model`:
  secondary verification is not enabled (it is not listed in
  `insect_tracking.detectors`).
- `flower_tracking.annotation_directory`: flower positions come from the
  flower detector (`position_source: detection`), not from annotation files.

## Notes

- Dependencies: `requirements.txt` pins most packages. `ultralytics` and
  `rfdetr` are given as minimum versions, so a much newer release of either
  could give slightly different detections.
  **[OPTIONAL: add the exact versions used for the paper, e.g. from
  `pip freeze` in the original environment.]**
- The comments in `config/config.yaml` record why each tuned value was chosen.
- For current Polytrack features and fixes, use the latest release on `main`.
  It is not expected to give the same numbers as the paper.
