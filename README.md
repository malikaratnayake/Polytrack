# Polytrack

> **Polytrack 5.1.0: the AGRICAM paper version.** This release is the version of Polytrack used for the AGRICAM paper analysis. `config/config.yaml` holds the paper's settings. See [REPRODUCING_AGRICAM.md](REPRODUCING_AGRICAM.md) to reproduce the results. For the current version of Polytrack, use the [`main` branch](https://github.com/malikaratnayake/Polytrack) and its latest release.

## Introduction

Polytrack is designed to track multiple species of insect pollinators in diverse natural habitats or outdoor agricultural settings, monitoring their pollination behaviour in real-time. To achieve this, Polytrack uses a combination of foreground-background segmentation and deep learning-based object detection for accurate tracking.

### About this version
 This version of Polytrack (v3) will be continuously monitored and updated to incorporate new features and implement bug fixes. For previous versions of this software associated with publications, please refer to the repositories [Polytrack2.0](https://github.com/malikaratnayake/Polytrack2.0) and [Polytrack v1](https://github.com/malikaratnayake/Polytrack_v1).

### What's New

- **Pluggable detection backends:** Insect and flower detection can each run on Ultralytics YOLO (v8 through YOLO26) or [RF-DETR](https://github.com/roboflow/rf-detr) - set `architecture: auto|yolo|rfdetr` per model (auto infers it from the weights file extension: `.pt`/`.onnx`/`.engine` for YOLO, `.pth` for RF-DETR). See `src/detection_backends.py` for the full contract between backends and the tracker.
- **Enhanced object detection and streamlined integration:** Powered by Ultralytics YOLO for improved tracking and easier implementation.
- **Specialized models for targeted tracking:** Offers separate models for insect tracking and flower tracking, tailored to specific use cases.
- **Simplified workflow:** A more intuitive and efficient user experience.
- **Additional insect verification:** A larger model with higher recall and precision can be used to verify new insect detections, minimising false positive track generation.
- **Motion compression video track reconstruction:** Explore the ability to reconstruct tracks from motion compression-based videos generated using [EcoMotionZip](https://github.com/malikaratnayake/EcoMotionZip).

## Installation and Dependencies

Polytrack utilizes OpenCV for image processing, and either Ultralytics YOLO or RF-DETR for deep learning-based object detection. Dependencies related to this code are provided in the requirements.txt and environment_polytrack.yml files (`rfdetr` is only required if you use an RF-DETR model - see `architecture` below).

### Training an object detection model

Polytrack uses an Ultralytics YOLO or RF-DETR object detection model to accurately detect insects and flowers in videos. It offers the option to use separate models for insect and flower detection, enabling the use of existing annotated datasets. For more information on training a model, refer to the tutorials below.

- [How to Train YOLOv8 Object Detection on a Custom Dataset](https://blog.roboflow.com/how-to-train-yolov8-on-a-custom-dataset/)
- [Model Training with Ultralytics YOLO](https://docs.ultralytics.com/modes/train/)
- [Training RF-DETR on a Custom Dataset](https://github.com/roboflow/rf-detr#training)

Alternatively, you can download a pre-trained YOLOv8 model for detecting four insect types (Honeybee, Syrphids, Lepidoptera, and Vespids) and strawberry flowers [here.](https://drive.google.com/drive/folders/1yklR4kOtzVzgwknWcgWC7yKiby1JMjBt?usp=sharing). This model is associated with the research article [Spatial monitoring and insect behavioural analysis using computer vision for precision pollination](https://link.springer.com/article/10.1007/s11263-022-01715-4) and the [Spatial monitoring and insect behavioural analysis dataset](https://doi.org/10.26180/21533760).

## Usage

### Desktop UI

Polytrack ships a PySide6 desktop UI covering the full workflow in three stages - Setup, Processing, and Validation:

```
pip install -r requirements.txt -r requirements-ui.txt
python src/polytrack_ui.py
```

Setup builds/edits a run config; Processing launches `src/main.py` on it with a live console and preview; Validation reviews the tracked output it produced (or any prior run's output), ranked highest-confidence-first, letting you label tracks as insect/not_insect and, once a few are labelled, evaluate Polytrack's own track-level signals (the DL-verified flag, TRAIT's score) against those labels and apply a tuned threshold back into the config with one click.

requirements-ui.txt is kept separate from requirements.txt so a headless install (e.g. on a cluster node running `src/main.py` directly) never needs Qt.

### CLI

Code related to the core functionality of the Polytrack algorithm is located in the folder `polytrack` within this repository.

 Tracking parameters and working directories for the code can be specified in the file `./config.json`. Users have the option to specify either a single input video or a collection of videos. Descriptions of each tracking parameter are provided alongside its corresponding value.

 After declaring the relevant parameters, navigate to the root folder of the repository and use the following command to execute Polytrack:

```
python PolyTrack.py 
```

## Output

Polytrack will output the following tracking-related files. The output directory can be specified in the config file.

* Insect movement tracks with flower visit information (one track per detected insect)
* Snapshots of detected insects (for species verification, if required)
* Flower tracks
* Final positions of flowers (for visualisations)
  
In addition to the files mentioned above, users can choose to output a tracking video by selecting the appropriate option in the `config.json` file. This video will include only the instances where an insect is being tracked.


## Contact

If there are any inquiries, please don't hesitate to contact me at Malika DOT Ratnayake AT monash DOT edu.
 
## References
 
[1] The YOLOv8 component of this repository was adopted from [Model Training with Ultralytics YOLO](https://docs.ultralytics.com/modes/train/).

[2] Ratnayake, M. N., Amarathunga, D. C., Zaman, A., Dyer, A. G., & Dorin, A. (2023). [Spatial monitoring and insect behavioural analysis using computer vision for precision pollination.](https://rdcu.be/c0BsR) International Journal of Computer Vision, 131(3), 591-606.

[3] Ratnayake, M. N., Dyer, A. G., & Dorin, A. (2021). [Towards computer vision and deep learning facilitated pollination monitoring for agriculture.](https://openaccess.thecvf.com/content/CVPR2021W/AgriVision/html/Ratnayake_Towards_Computer_Vision_and_Deep_Learning_Facilitated_Pollination_Monitoring_for_CVPRW_2021_paper.html) In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition (pp. 2921-2930).

[4] Ratnayake, M. N., Dyer, A. G., & Dorin, A. (2021). [Tracking individual honeybees among wildflower clusters with computer vision-facilitated pollinator monitoring.](https://doi.org/10.1371/journal.pone.0239504) Plos one, 16(2), e0239504.

