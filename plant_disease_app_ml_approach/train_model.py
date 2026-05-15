"""
train_model.py
==============
Trains a ResNet50 CNN on the PlantVillage dataset using transfer learning.
Saves: plant_model.pth (weights) and class_names.json (label map)

Usage:
    python train_model.py --data_dir "C:/PlantVillage" --epochs 10
    python train_model.py --data_dir "C:/PlantVillage" --epochs 2 --batch 16  (quick test)
"""

import os
import json
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

# ── Arguments ─────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Train plant disease classifier on PlantVillage dataset")
parser.add_argument("--data_dir", required=True,
                    help="Path to PlantVillage folder (contains 38 disease subfolders)")
parser.add_argument("--epochs",   type=int, default=10,
                    help="Number of training epochs (default: 10)")
parser.add_argument("--batch",    type=int, default=32,
                    help="Batch size (default: 32, reduce to 8-16 if out of memory)")
parser.add_argument("--output",   default="plant_model.pth",
                    help="Output model filename (default: plant_model.pth)")
parser.add_argument("--lr",       type=float, default=0.001,
                    help="Learning rate (default: 0.001)")
args = parser.parse_args()

# ── Device ────────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"\n{'='*55}")
print(f"  Plant Disease Classifier — Training")
print(f"{'='*55}")
print(f"  Device  : {device}")
print(f"  Data    : {args.data_dir}")
print(f"  Epochs  : {args.epochs}")
print(f"  Batch   : {args.batch}")
print(f"  Output  : {args.output}")
print(f"{'='*55}\n")

if not os.path.isdir(args.data_dir):
    raise FileNotFoundError(f"Dataset folder not found: {args.data_dir}")

# ── Data Transforms ───────────────────────────────────────────────────────────
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(p=0.1),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ── Load Dataset ──────────────────────────────────────────────────────────────
print("Scanning dataset folders...")
full_dataset = datasets.ImageFolder(root=args.data_dir)

class_names = full_dataset.classes
num_classes = len(class_names)
total_images = len(full_dataset)

print(f"\nFound {total_images:,} images across {num_classes} classes:\n")
for i, name in enumerate(class_names):
    count = sum(1 for _, label in full_dataset.samples if label == i)
    bar = "█" * (count // 100)
    print(f"  [{i:02d}] {name:<50} {count:>5} {bar}")

# Save class names to JSON
with open("class_names.json", "w") as f:
    json.dump(class_names, f, indent=2)
print(f"\n✅ Saved class_names.json ({num_classes} classes)\n")

# ── Train / Validation Split ──────────────────────────────────────────────────
train_size = int(0.8 * total_images)
val_size   = total_images - train_size

train_dataset, val_dataset = random_split(
    full_dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

# Apply transforms
train_dataset.dataset.transform = train_transform
val_dataset.dataset.transform   = val_transform

train_loader = DataLoader(
    train_dataset, batch_size=args.batch,
    shuffle=True, num_workers=0, pin_memory=False
)
val_loader = DataLoader(
    val_dataset, batch_size=args.batch,
    shuffle=False, num_workers=0, pin_memory=False
)

print(f"Train : {train_size:,} images ({len(train_loader)} batches)")
print(f"Val   : {val_size:,} images ({len(val_loader)} batches)\n")

# ── Model: ResNet50 with Transfer Learning ────────────────────────────────────
print("Loading pretrained ResNet50 (ImageNet weights)...")
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)

# Freeze all convolutional layers — only train the classifier head
for param in model.parameters():
    param.requires_grad = False

# Replace final FC layer with our custom classifier
model.fc = nn.Sequential(
    nn.Dropout(p=0.3),
    nn.Linear(2048, 512),
    nn.ReLU(inplace=True),
    nn.Dropout(p=0.2),
    nn.Linear(512, num_classes)
)

model = model.to(device)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(f"Trainable params : {trainable:,} / {total_params:,} total\n")

# ── Loss, Optimizer, Scheduler ────────────────────────────────────────────────
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=args.lr, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", patience=2, factor=0.5
)

# ── Training Loop ─────────────────────────────────────────────────────────────
best_val_acc  = 0.0
best_epoch    = 0
history       = []

print("Starting training...\n")

for epoch in range(1, args.epochs + 1):
    print(f"Epoch {epoch}/{args.epochs}  (lr={optimizer.param_groups[0]['lr']:.6f})")
    print("-" * 50)

    # ── Train ──
    model.train()
    train_loss, train_correct = 0.0, 0

    for images, labels in tqdm(train_loader, desc="  Train", ncols=70, unit="batch"):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss    += loss.item() * images.size(0)
        train_correct += (outputs.argmax(dim=1) == labels).sum().item()

    train_loss /= train_size
    train_acc   = train_correct / train_size

    # ── Validate ──
    model.eval()
    val_loss, val_correct = 0.0, 0

    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="  Val  ", ncols=70, unit="batch"):
            images, labels = images.to(device), labels.to(device)
            outputs        = model(images)
            loss           = criterion(outputs, labels)

            val_loss    += loss.item() * images.size(0)
            val_correct += (outputs.argmax(dim=1) == labels).sum().item()

    val_loss /= val_size
    val_acc   = val_correct / val_size

    scheduler.step(val_loss)

    history.append({
        "epoch": epoch,
        "train_loss": round(train_loss, 4),
        "train_acc":  round(train_acc * 100, 2),
        "val_loss":   round(val_loss, 4),
        "val_acc":    round(val_acc * 100, 2),
    })

    print(f"\n  Train → Loss: {train_loss:.4f}  Acc: {train_acc*100:.2f}%")
    print(f"  Val   → Loss: {val_loss:.4f}  Acc: {val_acc*100:.2f}%")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_epoch   = epoch
        torch.save({
            "epoch":       epoch,
            "model_state": model.state_dict(),
            "val_acc":     val_acc,
            "train_acc":   train_acc,
            "num_classes": num_classes,
            "class_names": class_names,
        }, args.output)
        print(f"  ✅ Best model saved → {args.output}  (val acc: {val_acc*100:.2f}%)")
    print()

# ── Final Summary ─────────────────────────────────────────────────────────────
print("=" * 55)
print("  TRAINING COMPLETE")
print("=" * 55)
print(f"  Best Validation Accuracy : {best_val_acc*100:.2f}% (epoch {best_epoch})")
print(f"  Model saved to           : {args.output}")
print(f"  Class map saved to       : class_names.json")
print()
print("  Epoch History:")
print(f"  {'Epoch':<8} {'Train Acc':>10} {'Val Acc':>10} {'Val Loss':>10}")
print("  " + "-" * 42)
for h in history:
    marker = " ←best" if h["epoch"] == best_epoch else ""
    print(f"  {h['epoch']:<8} {h['train_acc']:>9}%  {h['val_acc']:>9}%  {h['val_loss']:>10}{marker}")
print("=" * 55)
print("\nNext step: run the prediction app")
print("  uvicorn main_ml:app --reload --port 8000\n")