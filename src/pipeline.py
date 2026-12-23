import csv
import hashlib
from pathlib import Path

import cv2
import torch
from PIL import Image
from facenet_pytorch import MTCNN


SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
METADATA_FIELDS = [
    "video_name", "label", "label_id", "frame_index", "timestamp_seconds",
    "face_index", "x1", "y1", "x2", "y2", "confidence", "face_image",
]


def choose_device():
    """Use the NVIDIA GPU when PyTorch can access it; otherwise use the CPU."""
    if torch.cuda.is_available():
        print(f"[INFO] CUDA is available: {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    print("[INFO] CUDA is not available. Running on CPU.")
    return torch.device("cpu")


def create_mtcnn(device, min_face_size):
    """Create the MTCNN face detector."""
    return MTCNN(
        image_size=160, margin=20, min_face_size=min_face_size,
        thresholds=[0.6, 0.7, 0.7], factor=0.709,
        post_process=False, keep_all=True, device=device,
    )


def label_id(label):
    """Map a dataset label to its numeric identifier."""
    mapping = {"real": 0, "fake": 1}
    if label not in mapping:
        raise ValueError(f"Invalid label '{label}'. Expected 'real' or 'fake'.")
    return mapping[label]


def discover_videos(input_dir):
    """Return supported videos in a labelled input directory."""
    input_dir = Path(input_dir)
    if not input_dir.exists():
        return []
    return sorted(
        (path for path in input_dir.iterdir()
         if path.is_file() and path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS),
        key=lambda path: path.name.lower(),
    )


def discover_batch_videos(project_root):
    """Discover real and fake videos below a project's data/input directory."""
    project_root = Path(project_root)
    videos = []
    for label in ("real", "fake"):
        for video in discover_videos(project_root / "data" / "input" / label):
            videos.append((label, video))
    return videos


def _relative_path(path, project_root):
    path = Path(path)
    try:
        return path.resolve().relative_to(Path(project_root).resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def process_video(
    video_path, output_dir, frame_step=10, image_size=224, min_face_size=40,
    keep_all_faces=False, save_annotated=False, label=None, faces_dir=None,
    metadata_path=None, project_root=None,
):
    """Process one video and return a result dictionary."""
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    faces_dir = Path(faces_dir) if faces_dir is not None else output_dir / "faces"
    faces_dir.mkdir(parents=True, exist_ok=True)
    project_root = Path(project_root) if project_root is not None else Path.cwd()
    metadata_path = (
        Path(metadata_path) if metadata_path is not None
        else output_dir / "metadata.csv"
    )
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    numeric_label = ""
    if label is not None:
        numeric_label = label_id(label)

    device = choose_device()
    detector = create_mtcnn(device, min_face_size)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Video: {video_path.name}")
    print(f"[INFO] Resolution: {width}x{height}; FPS: {fps:.2f}; frames: {total_frames}")

    preview_writer = None
    if save_annotated:
        preview_path = output_dir / "annotated_preview.mp4"
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        safe_fps = fps if fps and fps > 0 else 25.0
        preview_writer = cv2.VideoWriter(
            str(preview_path), cv2.VideoWriter_fourcc(*"mp4v"),
            safe_fps, (width, height),
        )

    saved_faces = 0
    processed_frames = 0
    frame_index = 0
    video_key = hashlib.sha1(str(video_path.resolve()).encode("utf-8")).hexdigest()[:8]

    with metadata_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=METADATA_FIELDS)
        writer.writeheader()
        while True:
            success, frame_bgr = capture.read()
            if not success:
                break
            if frame_index % frame_step == 0:
                processed_frames += 1
                pil_image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                boxes, probabilities = detector.detect(pil_image)
                detections = []
                if boxes is not None and len(boxes) > 0:
                    for original_face_index, box in enumerate(boxes):
                        confidence = (
                            float(probabilities[original_face_index])
                            if probabilities is not None else 0.0
                        )
                        if confidence == confidence:
                            detections.append((box, confidence, original_face_index))
                if detections and not keep_all_faces:
                    detections = [max(detections, key=lambda item:
                        max(0, item[0][2] - item[0][0]) *
                        max(0, item[0][3] - item[0][1]))]

                for saved_face_index, (box, confidence, original_face_index) in enumerate(detections):
                    x1, y1, x2, y2 = [int(round(v)) for v in box]
                    x1 = max(0, min(x1, width - 1))
                    y1 = max(0, min(y1, height - 1))
                    x2 = max(x1 + 1, min(x2, width))
                    y2 = max(y1 + 1, min(y2, height))
                    crop = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
                    if crop.size == 0:
                        continue
                    crop_image = Image.fromarray(crop).resize(
                        (image_size, image_size), Image.Resampling.BILINEAR
                    )
                    filename = (
                        f"{video_path.stem}_{video_key}_frame_{frame_index:06d}"
                        f"_face_{saved_face_index:02d}.jpg"
                    )
                    face_path = faces_dir / filename
                    crop_image.save(face_path, quality=95)
                    timestamp = frame_index / fps if fps and fps > 0 else 0.0
                    writer.writerow({
                        "video_name": video_path.name,
                        "label": label or "",
                        "label_id": numeric_label,
                        "frame_index": frame_index,
                        "timestamp_seconds": round(timestamp, 4),
                        "face_index": saved_face_index,
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "confidence": round(confidence, 6),
                        "face_image": _relative_path(face_path, project_root),
                    })
                    saved_faces += 1
                    if preview_writer is not None:
                        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
            if preview_writer is not None:
                preview_writer.write(frame_bgr)
            frame_index += 1

    capture.release()
    if preview_writer is not None:
        preview_writer.release()
    print("\n[COMPLETE]")
    print(f"Frames read: {frame_index}")
    print(f"Frames processed: {processed_frames}")
    print(f"Face crops saved: {saved_faces}")
    print(f"Metadata: {metadata_path.resolve()}")
    print(f"Face images: {faces_dir.resolve()}")
    if save_annotated:
        print(f"Annotated preview: {(output_dir / 'annotated_preview.mp4').resolve()}")

    return {
        "video_name": video_path.name, "label": label or "", "label_id": numeric_label,
        "fps": fps, "width": width, "height": height, "total_frames": total_frames,
        "processed_frames": processed_frames, "detected_faces": saved_faces,
        "processing_status": "success",
    }


def write_csv(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def process_batch(project_root, frame_step=10, image_size=224, min_face_size=40,
                  keep_all_faces=False, real_input=None, fake_input=None):
    """Process labelled real/fake videos and aggregate metadata and summaries."""
    project_root = Path(project_root)
    processed_dir = project_root / "data" / "processed"
    faces_root = processed_dir / "faces"
    aggregate_path = processed_dir / "metadata.csv"
    summary_path = processed_dir / "video_summary.csv"
    temp_dir = processed_dir / ".batch_metadata"
    temp_dir.mkdir(parents=True, exist_ok=True)

    summary_fields = [
        "video_name", "label", "label_id", "fps", "width", "height",
        "total_frames", "processed_frames", "detected_faces", "processing_status",
    ]
    summaries = []
    aggregate_rows = []
    project_root = Path(project_root)
    real_input = Path(real_input) if real_input is not None else project_root / "data" / "input" / "real"
    fake_input = Path(fake_input) if fake_input is not None else project_root / "data" / "input" / "fake"
    if not real_input.is_absolute():
        real_input = project_root / real_input
    if not fake_input.is_absolute():
        fake_input = project_root / fake_input
    batch_videos = [(label, video) for label, folder in (
        ("real", real_input), ("fake", fake_input)
    ) for video in discover_videos(folder)]
    for label, video in batch_videos:
        try:
            faces_dir = faces_root / label
            temp_metadata = temp_dir / f"{hashlib.sha1(str(video).encode()).hexdigest()}.csv"
            result = process_video(
                video, processed_dir, frame_step=frame_step, image_size=image_size,
                min_face_size=min_face_size, keep_all_faces=keep_all_faces,
                label=label, faces_dir=faces_dir, metadata_path=temp_metadata,
                project_root=project_root,
            )
            summaries.append({key: result[key] for key in summary_fields if key in result})
            if temp_metadata.exists():
                with temp_metadata.open(newline="", encoding="utf-8") as csv_file:
                    aggregate_rows.extend(csv.DictReader(csv_file))
        except Exception as error:
            summaries.append({
                "video_name": video.name, "label": label, "label_id": label_id(label),
                "fps": "", "width": "", "height": "", "total_frames": "",
                "processed_frames": "", "detected_faces": 0,
                "processing_status": f"failed: {error}",
            })
            print(f"[ERROR] Failed to process {video}: {error}")

    write_csv(aggregate_path, METADATA_FIELDS, aggregate_rows)
    write_csv(summary_path, summary_fields, summaries)
    print(f"\n[BATCH COMPLETE] Metadata: {aggregate_path}")
    print(f"[BATCH COMPLETE] Video summary: {summary_path}")
    print(f"[BATCH COMPLETE] Real videos: {sum(r['label'] == 'real' for r in summaries)}")
    print(f"[BATCH COMPLETE] Fake videos: {sum(r['label'] == 'fake' for r in summaries)}")
    print(f"[BATCH COMPLETE] Failed videos: {sum(str(r['processing_status']).startswith('failed') for r in summaries)}")
    return aggregate_path, summary_path
