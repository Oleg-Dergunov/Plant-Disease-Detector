"""
Evaluate the trained models.

Usage (from the repository root):
    python ml/evaluate.py val --data <colour images> --models models --out ml/results
    python ml/evaluate.py test --data <colour images> --models models --out ml/results \
        --photos data/test_photos

"val" chooses the confidence threshold of each model and saves thresholds.csv.
"test" uses these thresholds on the PlantVillage test set, the real-world photos
and the out-of-scope photos.
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models

from dataset import PlantVillage
from download_test_photos import field_path, out_of_scope_path, read_list
from preprocessing import eval_transform

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODEL_NAMES = ["baseline", "version_a", "version_b"]
KEPT_SHARE = 0.95
RECOGNITION_ONLY = {"Blueberry", "Orange", "Raspberry", "Soybean", "Squash"}


class PhotoFiles(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return eval_transform(image), 0


def load_model(path, device):
    saved = torch.load(path, map_location="cpu")
    model = models.mobilenet_v3_large()
    model.classifier[3] = nn.Linear(model.classifier[3].in_features,
                                    len(saved["classes"]))
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval(), saved


@torch.no_grad()
def predict(model, photos, device, workers):
    """Return the predicted class number and the confidence for every photo."""
    predictions, confidences = [], []
    for images, _ in DataLoader(photos, 64, num_workers=workers):
        confidence, prediction = model(images.to(device)).softmax(dim=1).max(dim=1)
        predictions.append(prediction.cpu())
        confidences.append(confidence.cpu())
    return torch.cat(predictions).numpy(), torch.cat(confidences).double().numpy()


def choose_threshold(confidences):
    """The highest threshold (3 decimals) that keeps KEPT_SHARE of the photos."""
    lowest_kept = np.sort(confidences)[math.floor(len(confidences) * (1 - KEPT_SHARE))]
    return math.floor(lowest_kept * 1000) / 1000


def crop_of(class_name):
    return class_name.split("___")[0]


def share(values):
    return f"{np.mean(values):.4f}"


def write_rows(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def show(rows):
    for key in rows[0]:
        print(f"{key:32}" + "".join(f"{row[key]!s:>12}" for row in rows))


# ---------- Validation ----------

def run_validation(args, device):
    photos = PlantVillage(args.data, "val", eval_transform)
    labels = np.array(photos.labels)
    rows = []
    for name in MODEL_NAMES:
        model, saved = load_model(args.models / f"{name}.pt", device)
        check_classes(name, saved, photos.classes)
        predictions, confidences = predict(model, photos, device, args.workers)
        correct = predictions == labels
        threshold = choose_threshold(confidences)
        accepted = confidences >= threshold
        rows.append({
            "model": name,
            "threshold": threshold,
            "val_accuracy": share(correct),
            "val_accuracy_in_training": f"{saved['val_accuracy']:.4f}",
            "val_accepted": share(accepted),
            "val_accuracy_when_accepted": share(correct[accepted]),
        })
    write_rows(args.out / "thresholds.csv", rows)
    show(rows)


def check_classes(name, saved, classes):
    if saved["classes"] != classes:
        raise SystemExit(f"{name} was trained on other classes")


# ---------- Test ----------

def run_test(args, device):
    with open(args.out / "thresholds.csv", newline="") as f:
        thresholds = {row["model"]: float(row["threshold"]) for row in csv.DictReader(f)}

    test_set = PlantVillage(args.data, "test", eval_transform)
    classes = test_set.classes
    test_labels = np.array(test_set.labels)

    field_rows = read_list("field_photos.csv")
    field_labels = np.array([classes.index(row["class"]) for row in field_rows])
    field_set = PhotoFiles([field_path(args.photos, n)
                            for n in range(1, len(field_rows) + 1)])

    other_rows = read_list("out_of_scope_photos.csv")
    other_kinds = np.array([row["kind"] for row in other_rows])
    other_set = PhotoFiles([out_of_scope_path(args.photos, n)
                            for n in range(1, len(other_rows) + 1)])

    crops = np.array([crop_of(name) for name in classes])
    recognition_only = np.isin(crops[field_labels], list(RECOGNITION_ONLY))

    summary, photo_rows, confidence_groups = [], [], {}
    for name in MODEL_NAMES:
        model, saved = load_model(args.models / f"{name}.pt", device)
        check_classes(name, saved, classes)
        threshold = thresholds[name]

        # PlantVillage test set
        predictions, confidences = predict(model, test_set, device, args.workers)
        correct = predictions == test_labels
        accepted = confidences >= threshold
        save_per_class(args.out / f"{name}_per_class.csv", classes, test_labels, predictions)
        save_confusion_matrix(args.out / f"{name}_confusion.png", name, classes,
                              test_labels, predictions)

        # Real-world photos
        field_predictions, field_confidences = predict(model, field_set, device, args.workers)
        field_correct = field_predictions == field_labels
        field_crop_correct = crops[field_predictions] == crops[field_labels]
        field_accepted = field_confidences >= threshold

        # Out-of-scope photos
        other_predictions, other_confidences = predict(model, other_set, device, args.workers)
        refused = other_confidences < threshold

        summary.append({
            "model": name,
            "threshold": threshold,
            "test_photos": len(test_labels),
            "test_accuracy": share(correct),
            "test_macro_f1": f"{f1_score(test_labels, predictions, average='macro', zero_division=0):.4f}",
            "test_accepted": share(accepted),
            "test_accuracy_when_accepted": share(correct[accepted]),
            "field_photos": len(field_labels),
            "field_accuracy": share(field_correct),
            "field_crop_accuracy": share(field_crop_correct),
            "field_accuracy_disease_crops": share(field_correct[~recognition_only]),
            "field_accuracy_single_class_crops": share(field_correct[recognition_only]),
            "field_accepted": share(field_accepted),
            "field_accuracy_when_accepted": share(field_correct[field_accepted]),
            "field_correct_but_refused": int((field_correct & ~field_accepted).sum()),
            "field_wrong_but_accepted": int((~field_correct & field_accepted).sum()),
            "out_of_scope_photos": len(refused),
            "out_of_scope_refused": share(refused),
            "plants_refused": share(refused[other_kinds == "plants"]),
            "scenes_refused": share(refused[other_kinds == "scenes"]),
        })
        photo_rows += [
            {"model": name, "set": "field", "photo": number, "true": classes[label],
             "predicted": classes[prediction], "confidence": f"{confidence:.4f}"}
            for number, (label, prediction, confidence) in enumerate(
                zip(field_labels, field_predictions, field_confidences), start=1)]
        photo_rows += [
            {"model": name, "set": "out_of_scope", "photo": number, "true": row["name"],
             "predicted": classes[prediction], "confidence": f"{confidence:.4f}"}
            for number, (row, prediction, confidence) in enumerate(
                zip(other_rows, other_predictions, other_confidences), start=1)]
        confidence_groups[name] = {
            "PlantVillage test": confidences,
            "real-world": field_confidences,
            "out-of-scope": other_confidences,
        }

    write_rows(args.out / "evaluation.csv", summary)
    write_rows(args.out / "extra_photos_predictions.csv", photo_rows)
    save_confidence_chart(args.out / "confidence.png", confidence_groups, thresholds)
    show(summary)


def save_per_class(path, classes, labels, predictions):
    precision, recall, f1, photos = precision_recall_fscore_support(
        labels, predictions, labels=range(len(classes)), average=None, zero_division=0)
    write_rows(path, [
        {"class": name, "precision": f"{p:.4f}", "recall": f"{r:.4f}",
         "f1": f"{f:.4f}", "photos": n}
        for name, p, r, f, n in zip(classes, precision, recall, f1, photos)])


def save_confusion_matrix(path, title, classes, labels, predictions):
    counts = confusion_matrix(labels, predictions, labels=range(len(classes)))
    shares = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    names = [name.replace("___", ": ").replace("_", " ") for name in classes]

    fig, ax = plt.subplots(figsize=(15, 14))
    image = ax.imshow(shares, cmap="Greens", vmin=0, vmax=1)
    for row, column in zip(*np.nonzero(counts)):
        ax.text(column, row, counts[row, column], ha="center", va="center", fontsize=6,
                color="white" if shares[row, column] > 0.5 else "black")
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set(xlabel="Predicted", ylabel="True", title=f"{title}, PlantVillage test set")
    fig.colorbar(image, ax=ax, shrink=0.7, label="Share of the true class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_confidence_chart(path, confidence_groups, thresholds):
    colors = ["#2a7d3f", "#d98200", "#5a5fc7"]
    fig, axes = plt.subplots(1, len(confidence_groups), figsize=(15, 4), sharey=True)
    for ax, (name, groups) in zip(axes, confidence_groups.items()):
        for (label, values), color in zip(groups.items(), colors):
            ax.plot(np.sort(values), np.arange(1, len(values) + 1) / len(values),
                    label=label, color=color, linewidth=2)
        ax.axvline(thresholds[name], color="black", linestyle="--", linewidth=1,
                   label=f"threshold {thresholds[name]:.3f}")
        ax.set(title=name, xlabel="Confidence", xlim=(0, 1), ylim=(0, 1))
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("Share of photos below this confidence")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["val", "test"])
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--photos", type=Path, default=Path("data/test_photos"))
    parser.add_argument("--out", type=Path, default=Path("ml/results"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    if args.step == "val":
        run_validation(args, device)
    else:
        run_test(args, device)


if __name__ == "__main__":
    main()
