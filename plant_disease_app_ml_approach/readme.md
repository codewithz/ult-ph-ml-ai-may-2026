# Plant Disease Detection — ML Training Approach
## Train a Real CNN Model on the PlantVillage Dataset

**Duration:** 90–120 minutes  
**Level:** Intermediate  
**End Result:** A custom-trained CNN image classifier deployed as a FastAPI app — upload a leaf image, get a disease prediction from YOUR trained model  
**Stack:** Python · PyTorch · torchvision · FastAPI · PlantVillage Dataset  

---

## How This Differs from the GPT-4o Approach

| | GPT-4o Vision App | This ML Approach |
|---|---|---|
| Training required | ❌ No | ✅ Yes (you train it) |
| Uses your dataset images | ❌ No | ✅ Yes — all of them |
| Works offline | ❌ No (needs Azure) | ✅ Yes |
| Explains reasoning | ✅ Yes | ❌ No (just a label + score) |
| Cost per prediction | Azure tokens | Free (local) |
| Accuracy on PlantVillage | ~85–90% | ~95%+ (fine-tuned ResNet) |
| Setup time | 10 min | 60–90 min |

**Use this approach when:** you want a fast, offline, cost-free classifier that runs on your own hardware using the actual dataset images.

---

## What You Will Build

```
PlantVillage Dataset (images on disk)
          │
          ▼
    train_model.py          ← splits data, trains ResNet50, saves model
          │
          ▼
  plant_model.pth           ← your trained model weights file
  class_names.json          ← maps index → disease class name
          │
          ▼
    main_ml.py              ← FastAPI app that loads your model
          │
          ▼
  http://localhost:8000     ← upload image → get prediction
```

---

## Part 0 — Prerequisites (5 min)

### Required
- [ ] Python 3.10+ installed
- [ ] PlantVillage dataset downloaded from Kaggle
- [ ] ~4 GB free disk space
- [ ] 8 GB RAM minimum (16 GB recommended for training)

### Optional but faster
- [ ] NVIDIA GPU with CUDA (training takes 10 min vs 60 min on CPU)

### Download the Dataset

1. Go to: https://www.kaggle.com/datasets/emmarex/plantdisease
2. Click **Download** (you need a free Kaggle account)
3. Extract the ZIP — you'll get a folder structure like:

```
PlantVillage/
├── Pepper__bell___Bacterial_spot/
│   ├── 0a1d0b9b-d41b-4e7a-b7a1.jpg
│   ├── 0a2e1c3d-e52c-4f8b-a9c2.jpg
│   └── ... (997 images)
├── Pepper__bell___healthy/
│   └── ... (1478 images)
├── Potato___Early_blight/
│   └── ... (1000 images)
├── Tomato_Late_blight/
│   └── ... (1909 images)
└── ... (38 folders total, ~54,000 images)
```

---

## Part 1 — Set Up the Environment (10 min)

### 1.1 — Create Project Folder

```
plant_disease_ml/
├── train_model.py       ← training script (provided)
├── main_ml.py           ← FastAPI prediction app (provided)
├── index.html           ← same UI from previous lab
├── requirements_ml.txt  ← ML-specific dependencies
├── .env                 ← not needed (no Azure!)
├── plant_model.pth      ← created after training
└── class_names.json     ← created after training
```

### 1.2 — Create Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 1.3 — Install Dependencies

```bash
pip install -r requirements_ml.txt
```

**requirements_ml.txt contents:**
```
fastapi==0.111.0
uvicorn[standard]==0.29.0
torch==2.3.0
torchvision==0.18.0
Pillow==10.3.0
python-multipart==0.0.9
tqdm==4.66.4
```

> ⚠️ **PyTorch install note:** If you have an NVIDIA GPU, install the CUDA version instead:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
> ```
> Check your CUDA version with: `nvidia-smi`

---

## Part 2 — Training Script Explained (15 min)

Save this as `train_model.py`:

```python
"""
train_model.py
==============
Trains a ResNet50 CNN on the PlantVillage dataset using transfer learning.
Saves: plant_model.pth (weights) and class_names.json (label map)

Usage:
    python train_model.py --data_dir "C:/PlantVillage" --epochs 10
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
parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", required=True,
                    help="Path to PlantVillage folder (contains 38 subfolders)")
parser.add_argument("--epochs",   type=int, default=10,
                    help="Number of training epochs (default: 10)")
parser.add_argument("--batch",    type=int, default=32,
                    help="Batch size (default: 32, reduce to 16 if out of memory)")
parser.add_argument("--output",   default="plant_model.pth",
                    help="Output model file name")
args = parser.parse_args()

# ── Device ────────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n{'='*50}")
print(f"  Device: {device}")
print(f"  Data:   {args.data_dir}")
print(f"  Epochs: {args.epochs}")
print(f"{'='*50}\n")

# ── Data Transforms ───────────────────────────────────────────────────────────
# Training: augment images to prevent overfitting
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),          # ResNet expects 224x224
    transforms.RandomHorizontalFlip(),      # randomly flip left-right
    transforms.RandomRotation(15),          # random rotation ±15 degrees
    transforms.ColorJitter(                 # vary brightness/contrast
        brightness=0.2, contrast=0.2,
        saturation=0.2
    ),
    transforms.ToTensor(),
    transforms.Normalize(                   # ImageNet mean/std (required for pretrained ResNet)
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

# Validation: no augmentation, just resize and normalize
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

# ── Load Dataset ──────────────────────────────────────────────────────────────
print("Loading dataset...")
full_dataset = datasets.ImageFolder(root=args.data_dir)

class_names = full_dataset.classes
num_classes = len(class_names)
print(f"Found {len(full_dataset)} images across {num_classes} classes\n")

# Print all classes
for i, name in enumerate(class_names):
    count = sum(1 for _, label in full_dataset.samples if label == i)
    print(f"  [{i:02d}] {name:<50} {count} images")
print()

# Save class names for use during prediction
with open("class_names.json", "w") as f:
    json.dump(class_names, f, indent=2)
print("Saved: class_names.json\n")

# ── Train/Validation Split (80/20) ────────────────────────────────────────────
total      = len(full_dataset)
train_size = int(0.8 * total)
val_size   = total - train_size

train_dataset, val_dataset = random_split(
    full_dataset, [train_size, val_size],
    generator=torch.Generator().manual_seed(42)  # reproducible split
)

# Apply correct transforms to each split
train_dataset.dataset.transform = train_transform
val_dataset.dataset.transform   = val_transform

train_loader = DataLoader(train_dataset, batch_size=args.batch,
                          shuffle=True,  num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=args.batch,
                          shuffle=False, num_workers=2, pin_memory=True)

print(f"Train: {train_size} images | Validation: {val_size} images")
print(f"Batches per epoch: {len(train_loader)}\n")

# ── Model: ResNet50 with Transfer Learning ────────────────────────────────────
print("Loading pretrained ResNet50...")
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)

# Freeze all layers except the final classifier
for param in model.parameters():
    param.requires_grad = False

# Replace the final fully-connected layer for our number of classes
# ResNet50 has 2048 features in its last layer
model.fc = nn.Sequential(
    nn.Dropout(p=0.3),              # dropout to reduce overfitting
    nn.Linear(2048, 512),           # intermediate layer
    nn.ReLU(),
    nn.Dropout(p=0.2),
    nn.Linear(512, num_classes)     # output: one score per disease class
)

model = model.to(device)
print(f"Model ready. Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}\n")

# ── Loss & Optimizer ──────────────────────────────────────────────────────────
criterion = nn.CrossEntropyLoss()

# Only optimize the new fc layers (frozen layers have requires_grad=False)
optimizer = optim.Adam(model.fc.parameters(), lr=0.001)

# Reduce learning rate when validation loss plateaus
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', patience=2, factor=0.5, verbose=True
)

# ── Training Loop ─────────────────────────────────────────────────────────────
best_val_acc = 0.0

for epoch in range(1, args.epochs + 1):
    print(f"Epoch {epoch}/{args.epochs}")
    print("-" * 40)

    # ── Train phase ──
    model.train()
    train_loss, train_correct = 0.0, 0

    for images, labels in tqdm(train_loader, desc="  Training", unit="batch"):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss    += loss.item() * images.size(0)
        train_correct += (outputs.argmax(1) == labels).sum().item()

    train_loss /= train_size
    train_acc   = train_correct / train_size

    # ── Validation phase ──
    model.eval()
    val_loss, val_correct = 0.0, 0

    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="  Validating", unit="batch"):
            images, labels = images.to(device), labels.to(device)
            outputs        = model(images)
            loss           = criterion(outputs, labels)

            val_loss    += loss.item() * images.size(0)
            val_correct += (outputs.argmax(1) == labels).sum().item()

    val_loss /= val_size
    val_acc   = val_correct / val_size

    scheduler.step(val_loss)

    print(f"\n  Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
    print(f"  Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc*100:.2f}%")

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            "epoch":       epoch,
            "model_state": model.state_dict(),
            "val_acc":     val_acc,
            "num_classes": num_classes,
            "class_names": class_names,
        }, args.output)
        print(f"  ✅ New best model saved → {args.output} (val acc: {val_acc*100:.2f}%)")
    print()

print("=" * 50)
print(f"Training complete!")
print(f"Best validation accuracy: {best_val_acc*100:.2f}%")
print(f"Model saved to: {args.output}")
print(f"Class map saved to: class_names.json")
print("=" * 50)
```

---

## Part 3 — Run Training (20–60 min)

### 3.1 — Basic Training Command

```bash
python train_model.py --data_dir "C:\PlantVillage" --epochs 10
```

Replace `C:\PlantVillage` with the actual path where you extracted the dataset.

**Mac/Linux example:**
```bash
python train_model.py --data_dir "/home/user/PlantVillage" --epochs 10
```

### 3.2 — Training Options

| Flag | Default | Description |
|---|---|---|
| `--data_dir` | *(required)* | Path to PlantVillage folder |
| `--epochs` | 10 | Training rounds (more = better, slower) |
| `--batch` | 32 | Images per batch (reduce to 16 if memory error) |
| `--output` | `plant_model.pth` | Output model filename |

### 3.3 — Quick Test (2 epochs, small batch)

If you want to verify everything works before full training:

```bash
python train_model.py --data_dir "C:\PlantVillage" --epochs 2 --batch 16
```

### 3.4 — What You'll See

```
==================================================
  Device: cuda          ← or "cpu" if no GPU
  Data:   C:\PlantVillage
  Epochs: 10
==================================================

Loading dataset...
Found 54306 images across 38 classes

  [00] Apple___Apple_scab                           630 images
  [01] Apple___Black_rot                            621 images
  [02] Apple___Cedar_apple_rust                     275 images
  ...
  [37] Tomato___healthy                             1591 images

Saved: class_names.json

Train: 43444 images | Validation: 10862 images

Loading pretrained ResNet50...
Model ready. Trainable parameters: 1,576,490

Epoch 1/10
----------------------------------------
  Training: 100%|████████| 1358/1358 [08:23<00:00]
  Validating: 100%|████████| 340/340 [01:45<00:00]

  Train Loss: 0.4821 | Train Acc: 85.23%
  Val   Loss: 0.1934 | Val   Acc: 94.12%
  ✅ New best model saved → plant_model.pth (val acc: 94.12%)
```

### 3.5 — Expected Training Time

| Hardware | Time per Epoch | 10 Epochs |
|---|---|---|
| NVIDIA GPU (RTX 3060+) | ~3–5 min | ~30–50 min |
| Apple M1/M2 | ~8–12 min | ~80–120 min |
| CPU only (i7) | ~25–40 min | ~4–7 hours |

> **Tip for CPU users:** Use `--epochs 3` for a quick demo. Accuracy will be ~88% instead of 95%, but the app will still work well.

### 3.6 — Output Files After Training

```
plant_disease_ml/
├── plant_model.pth      ← your trained model (~100 MB)
└── class_names.json     ← maps index 0–37 to disease names
```

---

## Part 4 — Prediction App (10 min)

Save this as `main_ml.py`:

```python
"""
main_ml.py
==========
FastAPI app that loads your trained plant_model.pth and predicts
plant diseases from uploaded images — no internet or Azure required.

Run:
    uvicorn main_ml:app --reload --port 8000
"""

import os
import json
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from io import BytesIO
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pathlib import Path

# ── Load Model ────────────────────────────────────────────────────────────────
MODEL_PATH      = "plant_model.pth"
CLASS_MAP_PATH  = "class_names.json"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}\n"
        "Run train_model.py first to generate the model file."
    )

# Load class names
with open(CLASS_MAP_PATH) as f:
    CLASS_NAMES = json.load(f)

NUM_CLASSES = len(CLASS_NAMES)
device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Rebuild the same architecture used during training
model = models.resnet50(weights=None)
model.fc = nn.Sequential(
    nn.Dropout(p=0.3),
    nn.Linear(2048, 512),
    nn.ReLU(),
    nn.Dropout(p=0.2),
    nn.Linear(512, NUM_CLASSES)
)

# Load saved weights
checkpoint = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(checkpoint["model_state"])
model.to(device)
model.eval()

print(f"Model loaded — {NUM_CLASSES} classes — device: {device}")
print(f"Best validation accuracy: {checkpoint.get('val_acc', 0)*100:.2f}%")

# ── Image Preprocessing ───────────────────────────────────────────────────────
# Must match the val_transform used during training
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

# ── FastAPI App ───────────────────────────────────────────────────────────────
app = FastAPI(title="Plant Disease Detector — Custom ML Model")

def parse_class_name(raw: str) -> dict:
    """
    Convert folder name to readable plant + disease.
    Example: 'Tomato___Late_blight' → {plant: 'Tomato', disease: 'Late Blight'}
    """
    parts  = raw.replace("___", "|").replace("__", "|").replace("_", " ").split("|")
    plant  = parts[0].strip().title() if len(parts) > 0 else raw
    disease = parts[1].strip().title() if len(parts) > 1 else "Unknown"
    return {"plant": plant, "disease": disease}

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    html_path = Path(__file__).parent / "index.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text())
    return HTMLResponse("<h1>index.html not found</h1>")

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    """Predict plant disease from uploaded image."""
    allowed = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
    if file.content_type not in allowed:
        raise HTTPException(400, f"Invalid type: {file.content_type}")

    # Read and preprocess image
    image_bytes = await file.read()
    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Could not read image file")

    tensor = preprocess(image).unsqueeze(0).to(device)  # add batch dim

    # Run inference
    with torch.no_grad():
        outputs     = model(tensor)
        probs       = torch.softmax(outputs, dim=1)[0]
        top5_probs, top5_idx = torch.topk(probs, 5)

    # Build top-5 predictions
    predictions = []
    for prob, idx in zip(top5_probs.tolist(), top5_idx.tolist()):
        raw   = CLASS_NAMES[idx]
        parts = parse_class_name(raw)
        predictions.append({
            "rank":       len(predictions) + 1,
            "class_raw":  raw,
            "plant":      parts["plant"],
            "condition":  parts["disease"],
            "confidence": round(prob * 100, 2),
            "is_healthy": "healthy" in raw.lower(),
        })

    top = predictions[0]

    return JSONResponse({
        "success":         True,
        "filename":        file.filename,
        "plant":           top["plant"],
        "condition":       top["condition"],
        "confidence":      top["confidence"],
        "confidence_pct":  f"{top['confidence']}%",
        "is_healthy":      top["is_healthy"],
        "top5":            predictions,
        "model_info": {
            "type":        "ResNet50 (custom trained)",
            "classes":     NUM_CLASSES,
            "device":      str(device),
            "val_accuracy": f"{checkpoint.get('val_acc', 0)*100:.1f}%"
        }
    })

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model": "ResNet50",
        "classes": NUM_CLASSES,
        "device": str(device)
    }

@app.get("/classes")
async def get_classes():
    """Return all 38 disease classes."""
    classes = []
    for i, name in enumerate(CLASS_NAMES):
        parts = parse_class_name(name)
        classes.append({
            "index":   i,
            "raw":     name,
            "plant":   parts["plant"],
            "disease": parts["disease"]
        })
    return {"total": NUM_CLASSES, "classes": classes}
```

---

## Part 5 — Run the Prediction App (5 min)

### 5.1 — Start the Server

```bash
uvicorn main_ml:app --reload --port 8000
```

You should see:
```
Model loaded — 38 classes — device: cuda
Best validation accuracy: 95.43%
INFO:     Uvicorn running on http://127.0.0.1:8000
```

### 5.2 — Open the Browser

Go to: **http://localhost:8000**

Upload any PlantVillage image and click **Analyze Disease**.

The app now uses **your trained model** — not GPT-4o.

### 5.3 — What the Response Looks Like

```json
{
  "success": true,
  "filename": "tomato_leaf.jpg",
  "plant": "Tomato",
  "condition": "Late Blight",
  "confidence": 97.43,
  "confidence_pct": "97.43%",
  "is_healthy": false,
  "top5": [
    { "rank": 1, "plant": "Tomato", "condition": "Late Blight",   "confidence": 97.43 },
    { "rank": 2, "plant": "Tomato", "condition": "Early Blight",  "confidence": 1.82  },
    { "rank": 3, "plant": "Tomato", "condition": "Leaf Mold",     "confidence": 0.51  },
    { "rank": 4, "plant": "Tomato", "condition": "Target Spot",   "confidence": 0.18  },
    { "rank": 5, "plant": "Tomato", "condition": "Healthy",       "confidence": 0.06  }
  ],
  "model_info": {
    "type": "ResNet50 (custom trained)",
    "classes": 38,
    "device": "cuda",
    "val_accuracy": "95.4%"
  }
}
```

---

## Part 6 — Test with Dataset Images (10 min)

Pick images from different folders in your PlantVillage directory and test them:

| Folder to pick from | Expected Prediction |
|---|---|
| `Tomato___Late_blight/` | Tomato — Late Blight |
| `Apple___Apple_scab/` | Apple — Apple Scab |
| `Corn___Common_rust/` | Corn — Common Rust |
| `Potato___Early_blight/` | Potato — Early Blight |
| `Tomato___healthy/` | Tomato — Healthy |
| `Pepper__bell___healthy/` | Pepper Bell — Healthy |

### Accuracy Expectations

| Condition | Accuracy |
|---|---|
| PlantVillage test images | ~93–96% |
| Real field photos (your own) | ~70–85% |
| Blurry / poor lighting images | ~50–70% |

> PlantVillage images are lab-quality photos. Real field photos vary more — this is normal for all plant disease models.

---

## Part 7 — Combine Both Approaches (Optional)

You can run **both apps together** — ML model for fast classification, GPT-4o for treatment advice:

```python
# In main_ml.py — after getting the ML prediction, call GPT-4o for advice
from openai import AzureOpenAI

def get_treatment_advice(plant: str, disease: str) -> str:
    client = AzureOpenAI(
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_version="2024-02-15-preview",
    )
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": f"My {plant} plant has {disease}. Give me 3 treatment steps and 2 prevention tips. Be concise."
        }],
        max_tokens=300
    )
    return response.choices[0].message.content
```

This gives you the **best of both worlds**:
- ResNet50 handles fast, accurate classification (your trained model)
- GPT-4o handles the treatment Q&A (no vision cost since ML did the detection)

---

## Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `FileNotFoundError: plant_model.pth` | Training not done yet | Run `train_model.py` first |
| `CUDA out of memory` | Batch too large for GPU | Add `--batch 8` or `--batch 4` |
| `ModuleNotFoundError: torch` | PyTorch not installed | Run `pip install torch torchvision` |
| Very low accuracy (<50%) | Wrong data_dir path | Check folder has 38 subfolders |
| Training stuck at same loss | Learning rate too high | Add `--epochs 5` and check transforms |
| `PIL: cannot identify image` | Corrupted image in dataset | Delete corrupted file, re-run |
| Model loads but wrong predictions | Architecture mismatch | Ensure `main_ml.py` matches training arch |

---

## Summary

In this lab you:

1. Downloaded and explored the PlantVillage dataset (54,000 images, 38 classes)
2. Trained a **ResNet50 CNN** using transfer learning on your local machine
3. Achieved ~93–96% validation accuracy across all 38 disease classes
4. Built a **FastAPI prediction app** that loads your saved model
5. Tested predictions using real PlantVillage images
6. Learned the tradeoffs between custom ML models and GPT-4o Vision

**Key files produced:**
- `plant_model.pth` — your trained model weights
- `class_names.json` — the 38 class label map
- `train_model.py` — reusable training script
- `main_ml.py` — production-ready prediction API