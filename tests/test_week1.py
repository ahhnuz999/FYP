import csv
import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import FaceDataset, create_dataloader
from src.pipeline import discover_videos, label_id, METADATA_FIELDS


def test_label_mapping():
    assert label_id("real") == 0
    assert label_id("fake") == 1


@pytest.mark.parametrize("label", ["unknown", "", "Real"])
def test_invalid_label(label):
    with pytest.raises(ValueError):
        label_id(label)


def test_metadata_fields_and_generation(tmp_path):
    csv_path = tmp_path / "metadata.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METADATA_FIELDS)
        writer.writeheader()
        writer.writerow({field: "" for field in METADATA_FIELDS})
    assert METADATA_FIELDS == list(pd.read_csv(csv_path).columns)


def test_video_summary_generation(tmp_path):
    from src.pipeline import write_csv

    fields = ["video_name", "processing_status"]
    path = tmp_path / "video_summary.csv"
    write_csv(path, fields, [{"video_name": "x.mp4", "processing_status": "success"}])
    assert pd.read_csv(path).iloc[0]["processing_status"] == "success"


def test_dataset_image_loading_and_dimensions(tmp_path):
    image_path = tmp_path / "face.jpg"
    Image.new("RGB", (100, 80), (10, 20, 30)).save(image_path)
    metadata = tmp_path / "metadata.csv"
    pd.DataFrame([{"label_id": 0, "face_image": image_path.name}]).to_csv(metadata, index=False)
    dataset = FaceDataset(metadata, tmp_path)
    image, label = dataset[0]
    assert tuple(image.shape) == (3, 224, 224)
    assert image.dtype.is_floating_point
    assert label.item() == 0


def test_dataloader_shapes(tmp_path):
    for index in range(2):
        Image.new("RGB", (30, 30), (index * 50, 0, 0)).save(tmp_path / f"{index}.jpg")
    pd.DataFrame([
        {"label_id": 0, "face_image": "0.jpg"},
        {"label_id": 1, "face_image": "1.jpg"},
    ]).to_csv(tmp_path / "metadata.csv", index=False)
    loader = create_dataloader(tmp_path / "metadata.csv", tmp_path, batch_size=2, shuffle=False)
    images, labels = next(iter(loader))
    assert tuple(images.shape) == (2, 3, 224, 224)
    assert tuple(labels.shape) == (2,)


def test_missing_image_error(tmp_path):
    pd.DataFrame([{"label_id": 0, "face_image": "missing.jpg"}]).to_csv(
        tmp_path / "metadata.csv", index=False
    )
    dataset = FaceDataset(tmp_path / "metadata.csv", tmp_path)
    with pytest.raises(FileNotFoundError):
        dataset[0]


def test_empty_dataset(tmp_path):
    pd.DataFrame(columns=["label_id", "face_image"]).to_csv(tmp_path / "metadata.csv", index=False)
    dataset = FaceDataset(tmp_path / "metadata.csv", tmp_path)
    assert len(dataset) == 0


def test_batch_input_discovery(tmp_path):
    real = tmp_path / "real"
    fake = tmp_path / "fake"
    real.mkdir()
    fake.mkdir()
    (real / "one.mp4").touch()
    (real / "ignore.txt").touch()
    (fake / "two.mkv").touch()
    assert [p.name for p in discover_videos(real)] == ["one.mp4"]
    assert [p.name for p in discover_videos(fake)] == ["two.mkv"]
