import csv
from pathlib import Path

import cv2
import torch
from PIL import Image
from facenet_pytorch import MTCNN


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
        image_size=160,
        margin=20,
        min_face_size=min_face_size,
        thresholds=[0.6, 0.7, 0.7],
        factor=0.709,
        post_process=False,
        keep_all=True,
        device=device,
    )


def process_video(
    video_path,
    output_dir,
    frame_step=10,
    image_size=224,
    min_face_size=40,
    keep_all_faces=False,
    save_annotated=False,
):
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    faces_dir = output_dir / "faces"
    faces_dir.mkdir(parents=True, exist_ok=True)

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

    metadata_path = output_dir / "metadata.csv"
    preview_writer = None

    if save_annotated:
        preview_path = output_dir / "annotated_preview.mp4"
        safe_fps = fps if fps and fps > 0 else 25.0
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        preview_writer = cv2.VideoWriter(
            str(preview_path), fourcc, safe_fps, (width, height)
        )

    saved_faces = 0
    processed_frames = 0
    frame_index = 0

    with metadata_path.open("w", newline="", encoding="utf-8") as csv_file:
        fieldnames = [
            "video_name", "frame_index", "timestamp_seconds",
            "face_index", "x1", "y1", "x2", "y2", "confidence",
            "face_image"
        ]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

        while True:
            success, frame_bgr = capture.read()
            if not success:
                break

            should_process = (frame_index % frame_step == 0)
            if should_process:
                processed_frames += 1
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(frame_rgb)

                boxes, probabilities = detector.detect(pil_image)

                if boxes is not None and len(boxes) > 0:
                    detections = []
                    for face_i, box in enumerate(boxes):
                        probability = (
                            float(probabilities[face_i])
                            if probabilities is not None else 0.0
                        )
                        if probability != probability:  # NaN guard
                            continue
                        detections.append((box, probability, face_i))

                    if not keep_all_faces and detections:
                        detections = [
                            max(
                                detections,
                                key=lambda item: max(0, item[0][2] - item[0][0])
                                * max(0, item[0][3] - item[0][1])
                            )
                        ]

                    for saved_face_index, (box, confidence, original_face_index) in enumerate(detections):
                        x1, y1, x2, y2 = [int(round(v)) for v in box]
                        x1 = max(0, min(x1, width - 1))
                        y1 = max(0, min(y1, height - 1))
                        x2 = max(x1 + 1, min(x2, width))
                        y2 = max(y1 + 1, min(y2, height))

                        crop = frame_rgb[y1:y2, x1:x2]
                        if crop.size == 0:
                            continue

                        crop_image = Image.fromarray(crop).resize(
                            (image_size, image_size), Image.Resampling.BILINEAR
                        )
                        filename = (
                            f"{video_path.stem}_frame_{frame_index:06d}"
                            f"_face_{saved_face_index:02d}.jpg"
                        )
                        face_path = faces_dir / filename
                        crop_image.save(face_path, quality=95)

                        timestamp = frame_index / fps if fps and fps > 0 else 0.0
                        writer.writerow({
                            "video_name": video_path.name,
                            "frame_index": frame_index,
                            "timestamp_seconds": round(timestamp, 4),
                            "face_index": saved_face_index,
                            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                            "confidence": round(confidence, 6),
                            "face_image": str(face_path.as_posix()),
                        })
                        saved_faces += 1

                        if preview_writer is not None:
                            cv2.rectangle(
                                frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2
                            )

            if preview_writer is not None:
                preview_writer.write(frame_bgr)

            frame_index += 1
            if frame_index % 100 == 0:
                print(f"[INFO] Read {frame_index}/{total_frames} frames...")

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
