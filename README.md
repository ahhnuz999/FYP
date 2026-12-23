# Deepfake Detection FYP — Starter Pipeline

This starter project performs the first practical preprocessing milestone:

1. Opens a video using OpenCV.
2. Samples frames at a configurable interval.
3. Detects faces using MTCNN.
4. Resizes and saves face crops.
5. Records frame index, timestamp, bounding box, and detector confidence in `metadata.csv`.
6. Optionally saves a preview video with face boxes.

**This is a preprocessing pipeline, not a trained deepfake classifier.** It does not decide whether a video is real or fake.

## 1. Activate the Python 3.11 environment

From the project folder in PowerShell:

```powershell
.\.venv311\Scripts\Activate.ps1
```

If PowerShell says script execution is disabled, run this for the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv311\Scripts\Activate.ps1
```

## 2. Check the environment

```powershell
python check_environment.py
```

## 3. Add a test video

Put a video you are allowed to use in:

```text
data/input/
```

For example:

```text
data/input/sample.mp4
```

Use a short video first (around 5–15 seconds). Do not begin with the full DFDC dataset.

## 4. Run the pipeline

```powershell
python main.py --video data/input/sample.mp4 --output outputs/sample_run --frame-step 10 --save-annotated
```

To process every frame:

```powershell
python main.py --video data/input/sample.mp4 --output outputs/every_frame --frame-step 1
```

To save every detected face rather than only the largest face per sampled frame:

```powershell
python main.py --video data/input/sample.mp4 --output outputs/all_faces --frame-step 10 --keep-all-faces
```

## 5. Expected output

```text
outputs/
  sample_run/
    metadata.csv
    annotated_preview.mp4
    faces/
      sample_frame_000000_face_00.jpg
      sample_frame_000010_face_00.jpg
      ...
```

The preview video is optional. The CSV contains the saved face crop path and its source frame information.

## 6. Useful notes

- `--frame-step 10` means process every tenth frame, not every tenth second.
- MTCNN confidence is confidence that a face was detected; it is **not** a real/fake probability.
- A frame may contain no detectable face. That is normal.
- Detection can be slower on CPU. The script automatically selects CUDA if PyTorch can access it.
- Keep the original video and note where it came from. Only use media you have permission to process.
- Do not claim that this pipeline detects deepfakes. The next milestone is preparing labelled data and training/evaluating a classifier.
