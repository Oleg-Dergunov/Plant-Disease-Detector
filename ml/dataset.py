"""Load the PlantVillage photos listed in ml/splits/split.csv."""
import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

SPLIT_FILE = Path(__file__).parent / "splits" / "split.csv"


class PlantVillage(Dataset):
    """Photos of one set: "train", "val" or "test"."""

    def __init__(self, data_dir, set_name, transform):
        self.data_dir = Path(data_dir)
        self.transform = transform

        with open(SPLIT_FILE, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        # The position of a class in this list is its number in the model
        self.classes = sorted({row["class"] for row in rows})
        self.files = [(row["class"], row["file"])
                      for row in rows if row["set"] == set_name]
        self.labels = [self.classes.index(class_name)
                       for class_name, _ in self.files]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        class_name, file_name = self.files[index]
        with Image.open(self.data_dir / class_name / file_name) as image:
            return self.transform(image), self.labels[index]
