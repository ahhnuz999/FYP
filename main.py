import argparse
from pathlib import Path

from src.pipeline import process_video


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract video frames, detect faces with MTCNN, and save face crops."
    )
    parser.add_argument("--video", required=True, help="Path to an input video.")
    parser.add_argument("--output", default="outputs/run_001", help="Output directory.")
    parser.add_argument(
        "--frame-step", type=int, default=10,
        help="Process every Nth frame. Use 1 to process every frame."
    )
    parser.add_argument("--image-size", type=int, default=224, help="Output face crop size.")
    parser.add_argument(
        "--min-face-size", type=int, default=40,
        help="MTCNN minimum face size in pixels."
    )
    parser.add_argument(
        "--keep-all-faces", action="store_true",
        help="Save all detected faces. Default: save only the largest face per frame."
    )
    parser.add_argument(
        "--save-annotated", action="store_true",
        help="Also save a preview video with detected face boxes."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    video_path = Path(args.video)

    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path.resolve()}")
    if args.frame_step < 1:
        raise ValueError("--frame-step must be at least 1.")
    if args.image_size < 1:
        raise ValueError("--image-size must be at least 1.")

    process_video(
        video_path=video_path,
        output_dir=Path(args.output),
        frame_step=args.frame_step,
        image_size=args.image_size,
        min_face_size=args.min_face_size,
        keep_all_faces=args.keep_all_faces,
        save_annotated=args.save_annotated,
    )


if __name__ == "__main__":
    main()
