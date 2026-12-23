import argparse
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class FaceDataset(Dataset):
    def __init__(self, metadata_csv, project_root=".", image_size=224):
        self.metadata_csv = Path(metadata_csv)
        self.project_root = Path(project_root)
        if not self.metadata_csv.is_file():
            raise FileNotFoundError(f"Metadata CSV not found: {self.metadata_csv}")
        self.metadata = pd.read_csv(self.metadata_csv)
        if "label_id" not in self.metadata.columns or "face_image" not in self.metadata.columns:
            raise ValueError("Metadata CSV must contain 'label_id' and 'face_image'.")
        self.image_size = image_size
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, index):
        row = self.metadata.iloc[index]
        try:
            label = int(row["label_id"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid label_id at metadata row {index}: {row['label_id']}") from error
        if label not in (0, 1):
            raise ValueError(f"Invalid label_id at metadata row {index}: {label}")

        image_path = Path(str(row["face_image"]))
        if not image_path.is_absolute():
            image_path = self.project_root / image_path
        if not image_path.is_file():
            raise FileNotFoundError(f"Face image missing for metadata row {index}: {image_path}")
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as error:
            raise RuntimeError(f"Corrupted or unreadable face image: {image_path}") from error
        return self.transform(image), torch.tensor(label, dtype=torch.long)


def create_dataloader(metadata_csv, project_root=".", batch_size=4, shuffle=True, image_size=224):
    dataset = FaceDataset(metadata_csv, project_root, image_size)
    if len(dataset) == 0:
        raise ValueError("Metadata CSV contains no dataset samples.")
    return DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=shuffle)


def parse_args():
    parser = argparse.ArgumentParser(description="Demonstrate the processed face DataLoader.")
    parser.add_argument("--metadata", default="data/processed/metadata.csv")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--no-shuffle", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    metadata = Path(args.metadata)
    root = Path(args.project_root)
    if not metadata.is_absolute():
        metadata = root / metadata
    loader = create_dataloader(metadata, root, args.batch_size, not args.no_shuffle)
    images, labels = next(iter(loader))
    print(f"Dataset length: {len(loader.dataset)}")
    print(f"Image batch shape: {list(images.shape)}")
    print(f"Label batch shape: {list(labels.shape)}")
    print(f"Labels: {labels.tolist()}")
    print(f"Image dtype: {images.dtype}")


if __name__ == "__main__":
    main()
