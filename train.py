import os
import cv2
import torch
import random
import numpy as np
from tqdm import tqdm
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import kagglehub
from facenet_pytorch import MTCNN

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print(f"🔧 Using device: {device}")

# ==============================
# DOWNLOAD DATASET
# ==============================
print("📥 Downloading dataset...")
path = kagglehub.dataset_download(
    "sanikatiwarekar/deep-fake-detection-dfd-entire-original-dataset"
)
print(f"📂 Dataset path: {path}")

# ==============================
# CREATE DATASET FOLDER
# ==============================
os.makedirs("dataset/real", exist_ok=True)
os.makedirs("dataset/fake", exist_ok=True)

# ==============================
# FACE DETECTOR (MTCNN)
# ==============================
mtcnn = MTCNN(keep_all=False, select_largest=True, post_process=False, device="cpu")

# ==============================
# EXTRACT FRAMES (more frames per video)
# ==============================
def extract(video_path, label, max_frames=15):
    """Extract face frames from video, saving to dataset folder."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return 0

    # Sample frames evenly across the video
    step = max(1, total_frames // max_frames)
    saved = 0

    for frame_idx in range(0, total_frames, step):
        if saved >= max_frames:
            break

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            continue

        # Try face detection with MTCNN
        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            boxes, _ = mtcnn.detect(rgb)

            if boxes is not None and len(boxes) > 0:
                box = boxes[0]
                x1, y1, x2, y2 = [int(b) for b in box]

                # Add margin around face
                w, h = x2 - x1, y2 - y1
                margin = int(0.2 * max(w, h))

                y1_m = max(0, y1 - margin)
                x1_m = max(0, x1 - margin)
                y2_m = min(frame.shape[0], y2 + margin)
                x2_m = min(frame.shape[1], x2 + margin)

                if y2_m > y1_m and x2_m > x1_m:
                    frame = frame[y1_m:y2_m, x1_m:x2_m]
        except Exception as e:
            print(f"⚠️ Warning during extract face detection: {e}")

        frame = cv2.resize(frame, (224, 224))

        name = f"{label}_{random.randint(0, 9999999):07d}.jpg"
        cv2.imwrite(f"dataset/{label}/{name}", frame)
        saved += 1

    cap.release()
    return saved

# ==============================
# LOAD VIDEOS
# ==============================
print("🎬 Scanning for videos...")
videos = []
for root, _, files in os.walk(path):
    for f in files:
        if f.endswith(".mp4"):
            videos.append(os.path.join(root, f))

print(f"   Found {len(videos)} videos")

# ==============================
# BUILD LARGER DATASET (more frames)
# ==============================
# Check existing images
existing_real = len(os.listdir("dataset/real"))
existing_fake = len(os.listdir("dataset/fake"))
print(f"   Existing: {existing_real} real, {existing_fake} fake")

MAX = 500  # Extract more images per class

if existing_real < MAX or existing_fake < MAX:
    real_count, fake_count = existing_real, existing_fake

    for vid in tqdm(videos, desc="Extracting frames"):
        if "manipulated" in vid.lower():
            if fake_count >= MAX:
                continue
            label = "fake"
        else:
            if real_count >= MAX:
                continue
            label = "real"

        saved = extract(vid, label, max_frames=15)

        if label == "real":
            real_count += saved
        else:
            fake_count += saved

        if real_count >= MAX and fake_count >= MAX:
            break

    print(f"✅ Dataset: {real_count} real, {fake_count} fake images")
else:
    print(f"✅ Dataset already has enough images: {existing_real} real, {existing_fake} fake")

# ==============================
# IMAGENET NORMALIZATION STATS
# ==============================
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ==============================
# DATASET CLASS WITH AUGMENTATION
# ==============================
class DeepfakeDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.data = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        img = cv2.imread(self.data[i])
        if img is None:
            # Return a black image if file is corrupted
            img = np.zeros((224, 224, 3), dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transform:
            from PIL import Image
            img = Image.fromarray(img)
            img = self.transform(img)
        return img, self.labels[i]

# ==============================
# BUILD TRANSFORMS
# ==============================
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.RandomGrayscale(p=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    transforms.RandomErasing(p=0.1),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# ==============================
# LOAD ALL IMAGES
# ==============================
print("📷 Loading image paths...")
all_paths, all_labels = [], []

for cls in ["real", "fake"]:
    folder = f"dataset/{cls}"
    for img in os.listdir(folder):
        if img.endswith((".jpg", ".jpeg", ".png")):
            all_paths.append(os.path.join(folder, img))
            all_labels.append(0 if cls == "real" else 1)

print(f"   Total images: {len(all_paths)}")

# Shuffle together
combined = list(zip(all_paths, all_labels))
random.shuffle(combined)
all_paths, all_labels = zip(*combined)
all_paths, all_labels = list(all_paths), list(all_labels)

# ==============================
# TRAIN / VAL SPLIT (80/20)
# ==============================
split_idx = int(0.8 * len(all_paths))
train_paths, val_paths = all_paths[:split_idx], all_paths[split_idx:]
train_labels, val_labels = all_labels[:split_idx], all_labels[split_idx:]

train_dataset = DeepfakeDataset(train_paths, train_labels, transform=train_transform)
val_dataset = DeepfakeDataset(val_paths, val_labels, transform=val_transform)

print(f"   Train: {len(train_dataset)} | Val: {len(val_dataset)}")

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0, pin_memory=True)

# ==============================
# MODEL — EfficientNet-B0 (better than ResNet-18)
# ==============================
print("🧠 Building model...")
try:
    model = models.efficientnet_b0(weights="DEFAULT")
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    model_name = "EfficientNet-B0"
except Exception:
    # Fallback to ResNet-50
    model = models.resnet50(weights="DEFAULT")
    model.fc = nn.Linear(model.fc.in_features, 2)
    model_name = "ResNet-50"

model = model.to(device)
print(f"   Using {model_name}")

# ==============================
# FREEZE EARLY LAYERS (fine-tune strategy)
# ==============================
# Freeze all layers first
for param in model.parameters():
    param.requires_grad = False

# Unfreeze classifier / last layers
if "EfficientNet" in model_name:
    for param in model.classifier.parameters():
        param.requires_grad = True
    # Unfreeze last few blocks
    for param in model.features[-3:].parameters():
        param.requires_grad = True
else:
    for param in model.fc.parameters():
        param.requires_grad = True
    for param in model.layer4.parameters():
        param.requires_grad = True
    for param in model.layer3.parameters():
        param.requires_grad = True

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"   Trainable: {trainable:,} / {total:,} parameters")

# ==============================
# OPTIMIZER & SCHEDULER
# ==============================
optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-3,
    weight_decay=1e-4
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=1e-6)
loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

# ==============================
# TRAINING LOOP WITH VALIDATION
# ==============================
EPOCHS = 20
best_val_acc = 0.0
patience = 5
patience_counter = 0

print(f"\n🚀 Training for {EPOCHS} epochs...")
print("=" * 60)

for epoch in range(EPOCHS):
    # ---- TRAIN ----
    model.train()
    train_loss = 0.0
    train_preds, train_true = [], []

    for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]", leave=False):
        x = x.to(device)
        y = torch.tensor(y, dtype=torch.long).to(device)

        optimizer.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * x.size(0)
        preds = out.argmax(dim=1).cpu().numpy()
        train_preds.extend(preds)
        train_true.extend(y.cpu().numpy())

    scheduler.step()

    train_loss /= len(train_dataset)
    train_acc = accuracy_score(train_true, train_preds)

    # ---- VALIDATE ----
    model.eval()
    val_loss = 0.0
    val_preds, val_true = [], []

    with torch.no_grad():
        for x, y in tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]", leave=False):
            x = x.to(device)
            y = torch.tensor(y, dtype=torch.long).to(device)

            out = model(x)
            loss = loss_fn(out, y)

            val_loss += loss.item() * x.size(0)
            preds = out.argmax(dim=1).cpu().numpy()
            val_preds.extend(preds)
            val_true.extend(y.cpu().numpy())

    val_loss /= len(val_dataset)
    val_acc = accuracy_score(val_true, val_preds)
    val_prec = precision_score(val_true, val_preds, zero_division=0)
    val_rec = recall_score(val_true, val_preds, zero_division=0)
    val_f1 = f1_score(val_true, val_preds, zero_division=0)

    lr = optimizer.param_groups[0]["lr"]
    print(f"Epoch {epoch+1:2d}/{EPOCHS} | "
          f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
          f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
          f"P: {val_prec:.3f} R: {val_rec:.3f} F1: {val_f1:.3f} | "
          f"LR: {lr:.6f}")

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "model.pth")
        print(f"   💾 Saved best model (val_acc={val_acc:.4f})")
        patience_counter = 0
    else:
        patience_counter += 1

    # Early stopping
    if patience_counter >= patience:
        print(f"\n⏹️  Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
        break

# ==============================
# FINAL EVALUATION
# ==============================
print("\n" + "=" * 60)
print("📊 Final Evaluation on Validation Set")
print("=" * 60)

# Load best model
model.load_state_dict(torch.load("model.pth", map_location=device))
model.eval()

val_preds, val_true, val_probs = [], [], []

with torch.no_grad():
    for x, y in val_loader:
        x = x.to(device)
        y = torch.tensor(y, dtype=torch.long).to(device)

        out = model(x)
        probs = torch.softmax(out, dim=1)

        val_preds.extend(out.argmax(dim=1).cpu().numpy())
        val_true.extend(y.cpu().numpy())
        val_probs.extend(probs[:, 1].cpu().numpy())

final_acc = accuracy_score(val_true, val_preds)
final_prec = precision_score(val_true, val_preds, zero_division=0)
final_rec = recall_score(val_true, val_preds, zero_division=0)
final_f1 = f1_score(val_true, val_preds, zero_division=0)
cm = confusion_matrix(val_true, val_preds)

print(f"  Accuracy:  {final_acc:.4f} ({final_acc*100:.2f}%)")
print(f"  Precision: {final_prec:.4f}")
print(f"  Recall:    {final_rec:.4f}")
print(f"  F1 Score:  {final_f1:.4f}")
print(f"\n  Confusion Matrix:")
print(f"               Predicted")
print(f"              Real  Fake")
print(f"  Actual Real  {cm[0][0]:4d}  {cm[0][1]:4d}")
print(f"  Actual Fake  {cm[1][0]:4d}  {cm[1][1]:4d}")
print(f"\n  Best Val Accuracy: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
print(f"\n✅ model.pth saved — ready for deployment!")