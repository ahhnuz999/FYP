# Deepfake Detection FYP

This project contains a preprocessing and dataset-preparation pipeline for authorised real and manipulated videos. It uses OpenCV and MTCNN to extract face crops and metadata. It is not a trained classifier and does not predict whether media is real or fake.

## Existing preprocessing functionality

- OpenCV video input and frame sampling.
- MTCNN face detection with automatic CUDA/CPU selection.
- Largest-face selection or optional all-face extraction.
- 224 x 224 (configurable) face crops.
- Bounding boxes, detection confidence, frame index, timestamp, and CSV metadata.
- Optional annotated preview video.

## Folder structure

```text
data/input/real/       # permitted, correctly labelled real videos
data/input/fake/       # permitted, correctly labelled manipulated videos
data/processed/faces/real/
data/processed/faces/fake/
data/processed/metadata.csv
data/processed/video_summary.csv
outputs/graphs/
outputs/reports/
```

Only MP4, AVI, MOV, and MKV files supported by OpenCV are discovered.

## Add videos

Place authorised real videos in `data/input/real/` and correctly labelled manipulated videos in `data/input/fake/`. Do not assume unknown videos are real or fake. Empty folders are handled as empty datasets.

## Single-video preprocessing

The original command remains supported:

```powershell
python main.py --video data/input/sample.mp4 --output outputs/sample_run --frame-step 10 --save-annotated
```

Additional options include `--keep-all-faces`, `--image-size`, and `--min-face-size`.

## Labelled batch preprocessing

```powershell
python main.py --batch --frame-step 10
```

Custom folders can be supplied without editing source code:

```powershell
python main.py --batch --real-input C:\path\to\real --fake-input C:\path\to\fake --frame-step 10
```

Batch mode writes `data/processed/metadata.csv`, `data/processed/video_summary.csv`, and face crops under `data/processed/faces/real` and `fake`. A video that fails is recorded in the summary.

## Dataset analysis

```powershell
python src/analysis.py --project-root .
```

Graphs are written to `outputs/graphs/` and the text report to `outputs/reports/dataset_statistics.txt`.

## DataLoader demonstration

```powershell
python -m src.dataset --project-root . --metadata data/processed/metadata.csv --batch-size 4
```

## Tests

```powershell
python -m pytest tests
```

The test suite uses temporary files and does not require external datasets or GPU hardware.

## Output metadata

Metadata fields are `video_name`, `label`, `label_id`, `frame_index`, `timestamp_seconds`, `face_index`, `x1`, `y1`, `x2`, `y2`, `confidence`, and `face_image`. Labels come only from the parent input folder. MTCNN confidence is face-detection confidence, not deepfake confidence.

## Limitations

- No classifier, prediction, or training is implemented.
- Processing quality depends on MTCNN/OpenCV support and the available compute environment.
- Dataset statistics should not be interpreted until authorised, correctly labelled videos are supplied.
- Large videos, crops, and generated outputs should remain excluded from GitHub.
