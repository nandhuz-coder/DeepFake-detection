from pathlib import Path

import cv2
import torch

from torch.utils.data import Dataset


class DeepfakeDataset(Dataset):

    def __init__(self, real_dir, fake_dir, transform=None):

        self.real_dir = Path(real_dir)
        self.fake_dir = Path(fake_dir)
        self.transform = transform

        self.samples = []

        supported_extensions = {
            ".jpg", ".jpeg", ".png"
        }

        # Real images: label 0
        for image_path in self.real_dir.rglob("*"):

            if image_path.suffix.lower() in supported_extensions:
                self.samples.append((image_path, 0))

        # Fake images: label 1
        for image_path in self.fake_dir.rglob("*"):

            if image_path.suffix.lower() in supported_extensions:
                self.samples.append((image_path, 1))

        if not self.samples:
            raise ValueError("No images found in dataset folders.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(
                f"Could not read image: {image_path}"
            )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        image = cv2.resize(
            image,
            (224, 224)
        )

        image = torch.from_numpy(
            image.copy()
        ).permute(2, 0, 1).float() / 255.0

        if self.transform is not None:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)