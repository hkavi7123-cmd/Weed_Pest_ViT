from pathlib import Path
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from tqdm import tqdm

ROOT = Path("data/processed/weed")
OUT = Path("checkpoints/weed")
OUT.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])
eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

train_ds = datasets.ImageFolder(ROOT / "train", transform=train_tf)
val_ds = datasets.ImageFolder(ROOT / "val", transform=eval_tf)

if len(train_ds.classes) != 16 or train_ds.classes != val_ds.classes:
    raise ValueError("Train/validation class folders do not match!")

print("Classes:", len(train_ds.classes))
print("Train images:", len(train_ds))
print("Validation images:", len(val_ds))

with open(OUT / "class_names.json", "w", encoding="utf-8") as f:
    json.dump(train_ds.classes, f, ensure_ascii=False, indent=2)

train_loader = DataLoader(
    train_ds, batch_size=8, shuffle=True, num_workers=0,
    pin_memory=(device.type == "cuda")
)
val_loader = DataLoader(
    val_ds, batch_size=8, shuffle=False, num_workers=0,
    pin_memory=(device.type == "cuda")
)

weights = None
model = mobilenet_v3_small(weights=None)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(train_ds.classes))
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
best_acc = 0.0
epochs = 10

for epoch in range(epochs):
    model.train()
    train_loss, train_correct, train_total = 0.0, 0, 0

    for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} train"):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=(device.type == "cuda")):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        train_loss += loss.item() * labels.size(0)
        train_correct += (outputs.argmax(1) == labels).sum().item()
        train_total += labels.size(0)

    model.eval()
    val_correct, val_total, val_loss = 0, 0, 0.0
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} val"):
            images, labels = images.to(device), labels.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=(device.type == "cuda")):
                outputs = model(images)
                loss = criterion(outputs, labels)
            val_loss += loss.item() * labels.size(0)
            val_correct += (outputs.argmax(1) == labels).sum().item()
            val_total += labels.size(0)

    train_acc = train_correct / train_total
    val_acc = val_correct / val_total
    print(
        f"Epoch {epoch+1}: train_loss={train_loss/train_total:.4f}, "
        f"train_acc={train_acc:.4f}, val_loss={val_loss/val_total:.4f}, "
        f"val_acc={val_acc:.4f}"
    )

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save({
            "model_state_dict": model.state_dict(),
            "class_to_idx": train_ds.class_to_idx,
            "model_name": "mobilenet_v3_small",
            "best_val_accuracy": best_acc,
        }, OUT / "best_model.pth")
        print("Saved best checkpoint.")

print(f"Training complete. Best validation accuracy: {best_acc:.4f}")
print("Checkpoint:", (OUT / "best_model.pth").resolve())

