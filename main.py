import argparse
from pathlib import Path

from src.pipeline import process_batch, process_video


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract video frames and detect faces with MTCNN."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--video", help="Path to an input video (single-video mode).")
    mode.add_argument("--batch", action="store_true", help="Process labelled real/fake folders.")
    parser.add_argument("--output", default="outputs/run_001", help="Single-video output directory.")
    parser.add_argument(
        "--frame-step",
        nargs="?",
        type=int,
        const=10,
        default=10,
        help="Process every Nth frame (default: 10).",
    )
    parser.add_argument("--image-size", type=int, default=224, help="Output face crop size.")
    parser.add_argument("--min-face-size", type=int, default=40, help="MTCNN minimum face size.")
    parser.add_argument("--keep-all-faces", action="store_true", help="Save all detected faces.")
    parser.add_argument("--save-annotated", action="store_true", help="Save an annotated preview.")
    parser.add_argument("--real-input", default="data/input/real", help="Batch real-video directory.")
    parser.add_argument("--fake-input", default="data/input/fake", help="Batch fake-video directory.")
    return parser, parser.parse_args()


def main():
    parser, args = parse_args()
    if args.frame_step < 1:
        parser.error("--frame-step must be at least 1.")
    if args.image_size < 1:
        parser.error("--image-size must be at least 1.")

    project_root = Path(__file__).resolve().parent
    if args.batch:
        process_batch(
            project_root, frame_step=args.frame_step, image_size=args.image_size,
            min_face_size=args.min_face_size, keep_all_faces=args.keep_all_faces,
            real_input=args.real_input, fake_input=args.fake_input,
        )
        return

    video_path = Path(args.video)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path.resolve()}")
    process_video(
        video_path=video_path, output_dir=Path(args.output),
        frame_step=args.frame_step, image_size=args.image_size,
        min_face_size=args.min_face_size, keep_all_faces=args.keep_all_faces,
        save_annotated=args.save_annotated, project_root=project_root,
    )


if __name__ == "__main__":
    main()
