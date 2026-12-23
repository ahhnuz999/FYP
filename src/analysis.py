import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


SUMMARY_COLUMNS = ["video_name", "label", "label_id", "fps", "width", "height",
                   "total_frames", "processed_frames", "detected_faces", "processing_status"]
METADATA_COLUMNS = ["video_name", "label", "label_id", "frame_index", "timestamp_seconds",
                    "face_index", "x1", "y1", "x2", "y2", "confidence", "face_image"]


def read_csv(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV not found: {path}")
    frame = pd.read_csv(path)
    if frame.empty:
        return frame
    return frame


def successful_videos(summary):
    if "processing_status" not in summary:
        return summary.iloc[0:0]
    return summary[summary["processing_status"].astype(str).str.lower().eq("success")]


def analyze(project_root):
    project_root = Path(project_root)
    summary_path = project_root / "data" / "processed" / "video_summary.csv"
    metadata_path = project_root / "data" / "processed" / "metadata.csv"
    summary = read_csv(summary_path)
    metadata = read_csv(metadata_path)
    successful = successful_videos(summary)

    real_videos = int((successful["label"].astype(str) == "real").sum()) if "label" in successful else 0
    fake_videos = int((successful["label"].astype(str) == "fake").sum()) if "label" in successful else 0
    failed = int(summary["processing_status"].astype(str).str.startswith("failed").sum()) if "processing_status" in summary else 0
    detected = int(successful["detected_faces"].fillna(0).sum()) if "detected_faces" in successful else 0
    no_faces = int((successful["detected_faces"].fillna(0) <= 0).sum()) if "detected_faces" in successful else 0
    real_faces = int((metadata["label"].astype(str) == "real").sum()) if "label" in metadata else 0
    fake_faces = int((metadata["label"].astype(str) == "fake").sum()) if "label" in metadata else 0
    sampled_frames = int(successful["processed_frames"].fillna(0).sum()) if "processed_frames" in successful else 0

    stats = {
        "Total real videos": real_videos,
        "Total fake videos": fake_videos,
        "Total processed videos": len(successful),
        "Total sampled frames": sampled_frames,
        "Total detected face crops": detected,
        "Videos with no faces detected": no_faces,
        "Failed videos": failed,
        "Real face images": real_faces,
        "Fake face images": fake_faces,
    }
    graph_dir = project_root / "outputs" / "graphs"
    report_dir = project_root / "outputs" / "reports"
    graph_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    def save_bar(filename, labels, values, title):
        fig, ax = plt.subplots()
        ax.bar(labels, values)
        ax.set_title(title)
        ax.set_ylabel("Count")
        fig.tight_layout()
        fig.savefig(graph_dir / filename)
        plt.close(fig)

    save_bar("video_distribution.png", ["Real", "Fake"], [real_videos, fake_videos],
             "Real vs fake video distribution")
    save_bar("face_distribution.png", ["Real", "Fake"], [real_faces, fake_faces],
             "Real vs fake extracted face distribution")
    detected_videos = len(successful) - no_faces
    save_bar("face_detection_status.png", ["Detected faces", "No faces"],
             [detected_videos, no_faces], "Videos with/without detected faces")

    report_path = report_dir / "dataset_statistics.txt"
    report_path.write_text(
        "\n".join(f"{name}: {value}" for name, value in stats.items()) + "\n",
        encoding="utf-8",
    )
    print(f"[COMPLETE] Report: {report_path}")
    return stats


def parse_args():
    parser = argparse.ArgumentParser(description="Analyse processed labelled dataset CSV files.")
    parser.add_argument("--project-root", default=".", help="Project root directory.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    analyze(args.project_root)
