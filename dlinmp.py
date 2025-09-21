import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error
from torch.cuda.amp import GradScaler, autocast

# =========================
# CONFIG
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32
IMG_SIZE = 224
EPOCHS = 30
DATA_DIR = r"C:\Users\Apoorva\Downloads\archive (15)\signatures"
PATIENCE = 7  # Early stopping patience
NUM_CLASSES = 2

# =========================
# DATASET & AUGMENTATION
# =========================
transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
    transforms.RandomGrayscale(p=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

full_dataset = datasets.ImageFolder(root=DATA_DIR, transform=transform)
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# =========================
# MODELS
# =========================
class CNNClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * (IMG_SIZE // 4) * (IMG_SIZE // 4), 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, NUM_CLASSES)
        )

    def forward(self, x):
        return self.fc(self.conv(x))


def get_resnet18(num_classes=NUM_CLASSES):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False  # freeze backbone
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.fc.in_features, num_classes)
    )
    return model


def get_efficientnet(num_classes=NUM_CLASSES):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    for param in model.features.parameters():
        param.requires_grad = False
    model.classifier[1] = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.classifier[1].in_features, num_classes)
    )
    return model

# =========================
# TRAIN FUNCTION WITH AMP + LR SCHEDULER + EARLY STOP
# =========================
def train_model(model, train_loader, val_loader, epochs=EPOCHS, lr=1e-3, patience=PATIENCE):
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)  # L2 regularization
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    scaler = GradScaler()

    best_val_f1 = 0
    counter = 0
    
    train_metrics = {"acc": [], "prec": [], "rec": [], "f1": [], "mse": []}
    val_metrics = {"acc": [], "prec": [], "rec": [], "f1": [], "mse": []}

    for epoch in range(epochs):
        # ===== Training =====
        model.train()
        all_preds, all_labels = [], []
        running_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            with autocast():  # mixed precision
                outputs = model(imgs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            running_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
        
        # Training metrics
        train_acc = accuracy_score(all_labels, all_preds)
        train_prec = precision_score(all_labels, all_preds, average="macro")
        train_rec = recall_score(all_labels, all_preds, average="macro")
        train_f1 = f1_score(all_labels, all_preds, average="macro")
        train_mse = mean_squared_error(all_labels, all_preds)
        
        train_metrics["acc"].append(train_acc)
        train_metrics["prec"].append(train_prec)
        train_metrics["rec"].append(train_rec)
        train_metrics["f1"].append(train_f1)
        train_metrics["mse"].append(train_mse)
        
        # ===== Validation =====
        model.eval()
        val_preds, val_labels = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                outputs = model(imgs)
                preds = torch.argmax(outputs, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())
        
        val_acc = accuracy_score(val_labels, val_preds)
        val_prec = precision_score(val_labels, val_preds, average="macro")
        val_rec = recall_score(val_labels, val_preds, average="macro")
        val_f1 = f1_score(val_labels, val_preds, average="macro")
        val_mse = mean_squared_error(val_labels, val_preds)
        
        val_metrics["acc"].append(val_acc)
        val_metrics["prec"].append(val_prec)
        val_metrics["rec"].append(val_rec)
        val_metrics["f1"].append(val_f1)
        val_metrics["mse"].append(val_mse)

        print(f"Epoch {epoch+1}/{epochs} | "
              f"Train F1: {train_f1:.4f} | Val F1: {val_f1:.4f} | "
              f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

        # Scheduler step
        scheduler.step(val_f1)

        # Early stopping
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            counter = 0
            torch.save(model.state_dict(), "best_model.pth")
        else:
            counter += 1
            if counter >= patience:
                print("Early stopping triggered!")
                break

    # Load best model
    model.load_state_dict(torch.load("best_model.pth"))
    return model, train_metrics, val_metrics


# =========================
# MAIN SCRIPT
# =========================
if __name__ == "__main__":
    # Pick a model
    model = get_resnet18()  # or CNNClassifier(), get_efficientnet()
    
    model, train_metrics, val_metrics = train_model(model, train_loader, val_loader)

    # Plot F1 over epochs
    plt.plot(train_metrics["f1"], label="Train F1")
    plt.plot(val_metrics["f1"], label="Val F1")
    plt.xlabel("Epoch")
    plt.ylabel("F1 Score")
    plt.legend()
    plt.show()
