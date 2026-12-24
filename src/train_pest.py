import random
from pathlib import Path
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms, models
from PIL import Image


# =====================================================
# 1. CONFIGURATION
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_DIR / "data" / "processed" / "pest"
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints" / "pest"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = CHECKPOINT_DIR / "best_model.pth"

IMAGE_SIZE = 160
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.0005
MIN_TRAIN_IMAGES = 20
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 55)
print("        PEST CLASSIFICATION - EDGE AI")
print("=" * 55)
print(f"Device: {DEVICE}")

if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# =====================================================
# 2. IMAGE TRANSFORMS
# =====================================================

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


# =====================================================
# 3. FILTER RARE CLASSES
# =====================================================

train_dir = DATA_DIR / "train"
val_dir = DATA_DIR / "val"
test_dir = DATA_DIR / "test"

for folder in [train_dir, val_dir, test_dir]:
    if not folder.is_dir():
        raise FileNotFoundError(
            f"Dataset folder missing: {folder}"
        )


def count_images(folder):
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    return sum(
        1 for item in folder.iterdir()
        if item.is_file() and item.suffix.lower() in extensions
    )


all_train_classes = sorted(
    folder.name
    for folder in train_dir.iterdir()
    if folder.is_dir()
)

class_names = [
    name for name in all_train_classes
    if count_images(train_dir / name) >= MIN_TRAIN_IMAGES
]

if len(class_names) < 2:
    raise RuntimeError(
        "At least two classes with sufficient training images are required."
    )

class_to_idx = {
    name: index for index, name in enumerate(class_names)
}

print(f"\nMinimum training images per class: {MIN_TRAIN_IMAGES}")
print(f"Selected classes: {len(class_names)}")
print(f"Filtered classes: {len(all_train_classes) - len(class_names)}")

print("\nSelected classes:")
for name in class_names:
    print(f"  {name}: {count_images(train_dir / name)} training crops")


# =====================================================
# 4. CUSTOM DATASET
# =====================================================

class PestDataset(Dataset):

    def __init__(self, folder, class_to_idx, transform):
        self.samples = []
        self.transform = transform
        self.class_to_idx = class_to_idx

        valid_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

        for class_name, label in class_to_idx.items():
            class_folder = folder / class_name

            if not class_folder.is_dir():
                continue

            for image_path in class_folder.iterdir():
                if (
                    image_path.is_file()
                    and image_path.suffix.lower() in valid_extensions
                ):
                    self.samples.append((image_path, label))

        if not self.samples:
            raise RuntimeError(
                f"No usable images found in {folder}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]

        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                image = self.transform(image)
        except Exception as error:
            raise RuntimeError(
                f"Cannot read image: {image_path}"
            ) from error

        return image, label


train_dataset = PestDataset(
    train_dir, class_to_idx, train_transform
)

val_dataset = PestDataset(
    val_dir, class_to_idx, eval_transform
)

test_dataset = PestDataset(
    test_dir, class_to_idx, eval_transform
)

print("\nDataset summary:")
print(f"Training crops: {len(train_dataset)}")
print(f"Validation crops: {len(val_dataset)}")
print(f"Testing crops: {len(test_dataset)}")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)


# =====================================================
# 5. CREATE MODEL
# =====================================================

model = models.mobilenet_v3_small(weights=None)

input_features = model.classifier[-1].in_features

model.classifier[-1] = nn.Linear(
    input_features,
    len(class_names)
)

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.01
)

best_val_accuracy = 0.0


# =====================================================
# 6. TRAINING AND VALIDATION
# =====================================================

def run_epoch(loader, training):
    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            if training:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    average_loss = total_loss / max(total, 1)
    accuracy = 100.0 * correct / max(total, 1)

    return average_loss, accuracy


print("\nStarting training...\n")

for epoch in range(EPOCHS):

    train_loss, train_accuracy = run_epoch(
        train_loader, training=True
    )

    val_loss, val_accuracy = run_epoch(
        val_loader, training=False
    )

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Accuracy: {train_accuracy:.2f}% | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.2f}%"
    )

    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "class_to_idx": class_to_idx,
                "image_size": IMAGE_SIZE,
                "architecture": "mobilenet_v3_small",
                "best_val_accuracy": best_val_accuracy,
            },
            MODEL_PATH
        )

        print("  Best model saved!")


# =====================================================
# 7. TEST BEST MODEL
# =====================================================

print("\nLoading best checkpoint for final testing...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])

test_loss, test_accuracy = run_epoch(
    test_loader, training=False
)

print("\n" + "=" * 55)
print("             FINAL RESULTS")
print("=" * 55)

print(f"Classes trained: {len(class_names)}")
print(f"Best validation accuracy: {best_val_accuracy:.2f}%")
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.2f}%")
print(f"Saved model: {MODEL_PATH}")

print("\nPest model training completed!")