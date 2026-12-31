"""
Train the baseline model (phase 1).

MobileNetV3-Large, pre-trained on ImageNet, gets a new classifier for the 38
PlantVillage classes. The rest of the network is frozen, so only the classifier
learns. Phase 2 will continue from this model and fine-tune more layers.

Usage (from the repository root):
    python ml/train.py --data <PlantVillage colour images> --out models

Output:
    <out>/baseline.pt       the best model and the list of classes
    <out>/baseline_log.csv  results of every epoch
"""
import argparse
import csv
import time
from collections import Counter
from pathlib import Path

import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import models

from dataset import PlantVillage
from preprocessing import eval_transform, train_transform

SEED = 42


def build_model(num_classes):
    model = models.mobilenet_v3_large(
        weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)

    for parameter in model.features.parameters():
        parameter.requires_grad = False
    return model


def class_weights(labels, num_classes):
    """Rare classes get a larger weight, so mistakes on them cost more."""
    counts = Counter(labels)
    return torch.tensor([len(labels) / (num_classes * counts[c])
                         for c in range(num_classes)])


def train_one_epoch(model, loader, loss_function, optimizer, device):
    model.train()
    # Frozen layers must stay in eval mode, or BatchNorm would still change
    model.features.eval()

    total_loss, seen = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        loss = loss_function(model(images), labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(labels)
        seen += len(labels)
    return total_loss / seen


@torch.no_grad()
def evaluate(model, loader, loss_function, device):
    """Return loss, accuracy and macro-F1 (all classes count equally)."""
    model.eval()
    outputs, labels = [], []
    for images, batch_labels in loader:
        outputs.append(model(images.to(device)).cpu())
        labels.append(batch_labels)
    outputs, labels = torch.cat(outputs), torch.cat(labels)

    loss = loss_function.cpu()(outputs, labels).item()
    loss_function.to(device)
    predictions = outputs.argmax(dim=1)
    accuracy = (predictions == labels).float().mean().item()
    macro_f1 = f1_score(labels, predictions, average="macro", zero_division=0)
    return loss, accuracy, macro_f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("models"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3,
                        help="stop after this many epochs without improvement")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0,
                        help="use only N photos per set, for a quick check")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    train_set = PlantVillage(args.data, "train", train_transform)
    val_set = PlantVillage(args.data, "val", eval_transform)
    classes = train_set.classes
    weights = class_weights(train_set.labels, len(classes))

    if args.limit:
        train_set, val_set = [
            Subset(s, torch.randperm(len(s))[:args.limit].tolist())
            for s in (train_set, val_set)]
    print(f"{len(train_set)} train photos, {len(val_set)} val photos, "
          f"{len(classes)} classes")

    train_loader = DataLoader(train_set, args.batch, shuffle=True,
                              num_workers=args.workers)
    val_loader = DataLoader(val_set, args.batch, num_workers=args.workers)

    # A quick check that the photos are normalised: mean near 0, std near 1
    batch, _ = next(iter(val_loader))
    print(f"One batch: min {batch.min():.2f}, max {batch.max():.2f}, "
          f"mean {batch.mean():.2f}, std {batch.std():.2f}")

    model = build_model(len(classes)).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {sum(p.numel() for p in trainable):,} of "
          f"{sum(p.numel() for p in model.parameters()):,}")

    loss_function = nn.CrossEntropyLoss(weight=weights).to(device)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)

    args.out.mkdir(parents=True, exist_ok=True)
    best_loss, epochs_without_improvement = float("inf"), 0

    with open(args.out / "baseline_log.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_loss", "val_loss", "val_accuracy",
                      "val_macro_f1", "seconds"])

        for epoch in range(1, args.epochs + 1):
            start = time.time()
            train_loss = train_one_epoch(model, train_loader, loss_function,
                                         optimizer, device)
            val_loss, accuracy, macro_f1 = evaluate(model, val_loader,
                                                    loss_function, device)
            seconds = time.time() - start
            log.writerow([epoch, f"{train_loss:.4f}", f"{val_loss:.4f}",
                          f"{accuracy:.4f}", f"{macro_f1:.4f}", f"{seconds:.0f}"])
            f.flush()

            improved = val_loss < best_loss
            print(f"Epoch {epoch}: train loss {train_loss:.3f}, "
                  f"val loss {val_loss:.3f}, accuracy {accuracy:.1%}, "
                  f"macro-F1 {macro_f1:.3f}, {seconds:.0f}s"
                  f"{'  <- best, saved' if improved else ''}", flush=True)

            if improved:
                best_loss, epochs_without_improvement = val_loss, 0
                torch.save({"state_dict": model.state_dict(), "classes": classes,
                            "epoch": epoch, "val_loss": val_loss,
                            "val_accuracy": accuracy, "val_macro_f1": macro_f1},
                           args.out / "baseline.pt")
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement == args.patience:
                    print("No improvement, stopping early")
                    break

    print("Saved to", args.out)


if __name__ == "__main__":
    main()
