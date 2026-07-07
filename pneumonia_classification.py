# -*- coding: utf-8 -*-
"""
================================================================================
 TUGAS: Klasifikasi Biner Citra X-Ray Pneumonia Menggunakan PneumoniaMNIST
 Perbandingan Empat Model Deep Learning:
   Baseline CNN, Enhanced CNN, ResNet-18, dan DenseNet-121

 Mata Kuliah : Computer Vision / Deep Learning
 Tanggal     : April 2026
================================================================================
 Script ini dirancang untuk dijalankan di Google Colab atau lingkungan Python dengan GPU.
 Pastikan runtime diatur ke GPU (Runtime > Change runtime type > GPU).
================================================================================
"""

# ==============================================================================
# BAGIAN 1: INSTALASI DAN IMPORT LIBRARY
# ==============================================================================

# Install library medmnist jika belum tersedia
# !pip install medmnist

import os
import copy
from pathlib import Path
import time
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torchvision.models as models

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)

import medmnist
from medmnist import PneumoniaMNIST

print(f"PyTorch version : {torch.__version__}")
print(f"MedMNIST version: {medmnist.__version__}")
print(f"GPU tersedia    : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Nama GPU        : {torch.cuda.get_device_name(0)}")

# ==============================================================================
# BAGIAN 2: KONFIGURASI DAN SEED
# ==============================================================================

# Seed untuk reproduksibilitas
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Hyperparameter
BATCH_SIZE = 64
NUM_EPOCHS = 20
LEARNING_RATE = 1e-3
PATIENCE = 5  # untuk early stopping
IMG_SIZE = 28  # ukuran asli PneumoniaMNIST
IMG_SIZE_PRETRAINED = 224  # ukuran input untuk model pretrained
NUM_CLASSES = 2  # normal vs pneumonia
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


OUTPUT_DIR = Path("outputs")
MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")

for directory in (OUTPUT_DIR, MODEL_DIR, RESULTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

print(f"\nDevice: {DEVICE}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Epochs: {NUM_EPOCHS}")
print(f"Learning rate: {LEARNING_RATE}")

# ==============================================================================
# BAGIAN 3: DOWNLOAD DAN EKSPLORASI DATASET
# ==============================================================================

print("\n" + "=" * 60)
print("MEMUAT DATASET PneumoniaMNIST")
print("=" * 60)

# Transform untuk model CNN (Baseline & Enhanced) — ukuran asli 28x28
transform_cnn = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])

# Transform untuk model pretrained (ResNet-18 & DenseNet-121) — resize ke 224x224, 3 channel
transform_pretrained = transforms.Compose([
    transforms.Resize((IMG_SIZE_PRETRAINED, IMG_SIZE_PRETRAINED)),
    transforms.Grayscale(num_output_channels=3),  # konversi 1-channel ke 3-channel
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# Augmentasi untuk training pretrained models
transform_pretrained_train = transforms.Compose([
    transforms.Resize((IMG_SIZE_PRETRAINED, IMG_SIZE_PRETRAINED)),
    transforms.Grayscale(num_output_channels=3),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# Load dataset dengan transform CNN
train_dataset_cnn = PneumoniaMNIST(split='train', transform=transform_cnn, download=True)
val_dataset_cnn = PneumoniaMNIST(split='val', transform=transform_cnn, download=True)
test_dataset_cnn = PneumoniaMNIST(split='test', transform=transform_cnn, download=True)

# Load dataset dengan transform pretrained
train_dataset_pre = PneumoniaMNIST(split='train', transform=transform_pretrained_train, download=True)
val_dataset_pre = PneumoniaMNIST(split='val', transform=transform_pretrained, download=True)
test_dataset_pre = PneumoniaMNIST(split='test', transform=transform_pretrained, download=True)

print(f"\nJumlah data training  : {len(train_dataset_cnn)}")
print(f"Jumlah data validasi  : {len(val_dataset_cnn)}")
print(f"Jumlah data testing   : {len(test_dataset_cnn)}")
print(f"Ukuran citra asli     : 28 x 28 (grayscale)")
print(f"Kelas                 : 0 = Normal, 1 = Pneumonia")

# DataLoader untuk CNN
train_loader_cnn = DataLoader(train_dataset_cnn, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
val_loader_cnn = DataLoader(val_dataset_cnn, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
test_loader_cnn = DataLoader(test_dataset_cnn, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

# DataLoader untuk pretrained
train_loader_pre = DataLoader(train_dataset_pre, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
val_loader_pre = DataLoader(val_dataset_pre, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
test_loader_pre = DataLoader(test_dataset_pre, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

# ==============================================================================
# BAGIAN 4: VISUALISASI CONTOH DATA
# ==============================================================================

print("\n" + "=" * 60)
print("VISUALISASI CONTOH DATA")
print("=" * 60)

fig, axes = plt.subplots(2, 5, figsize=(12, 5))
fig.suptitle("Contoh Citra PneumoniaMNIST", fontsize=14, fontweight='bold')

label_names = {0: "Normal", 1: "Pneumonia"}

for i in range(10):
    img, label = train_dataset_cnn[i]
    ax = axes[i // 5][i % 5]
    ax.imshow(img.squeeze(), cmap='gray')
    ax.set_title(label_names[int(label)], fontsize=10)
    ax.axis('off')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "contoh_data.png", dpi=150, bbox_inches='tight')
plt.show()

# Distribusi kelas
train_labels = np.array([int(train_dataset_cnn[i][1]) for i in range(len(train_dataset_cnn))])
unique, counts = np.unique(train_labels, return_counts=True)

fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar([label_names[u] for u in unique], counts, color=['#4C72B0', '#DD8452'])
ax.set_title("Distribusi Kelas pada Data Training", fontweight='bold')
ax.set_ylabel("Jumlah Sampel")
for bar, count in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
            str(count), ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "distribusi_kelas.png", dpi=150, bbox_inches='tight')
plt.show()

print(f"Normal    : {counts[0]} sampel")
print(f"Pneumonia : {counts[1]} sampel")

# ==============================================================================
# BAGIAN 5: DEFINISI ARSITEKTUR MODEL
# ==============================================================================

print("\n" + "=" * 60)
print("DEFINISI ARSITEKTUR MODEL")
print("=" * 60)

# --- Model 1: Baseline CNN ---
class BaselineCNN(nn.Module):
    """
    CNN sederhana sebagai baseline.
    Terdiri dari 2 blok konvolusi + 2 fully connected layer.
    Tanpa batch normalization atau dropout, agar menjadi pembanding paling dasar.
    """
    def __init__(self):
        super(BaselineCNN, self).__init__()
        self.features = nn.Sequential(
            # Blok 1: Conv -> ReLU -> MaxPool
            nn.Conv2d(1, 16, kernel_size=3, padding=1),  # 28x28 -> 28x28
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 28x28 -> 14x14

            # Blok 2: Conv -> ReLU -> MaxPool
            nn.Conv2d(16, 32, kernel_size=3, padding=1),  # 14x14 -> 14x14
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 14x14 -> 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 64),
            nn.ReLU(),
            nn.Linear(64, NUM_CLASSES),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# --- Model 2: Enhanced CNN ---
class EnhancedCNN(nn.Module):
    """
    CNN yang lebih baik dari baseline.
    Menggunakan batch normalization, dropout, dan blok konvolusi lebih dalam (3 blok).
    Dirancang untuk menunjukkan peningkatan performa dibanding baseline.
    """
    def __init__(self):
        super(EnhancedCNN, self).__init__()
        self.features = nn.Sequential(
            # Blok 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 28x28 -> 14x14

            # Blok 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 14x14 -> 7x7

            # Blok 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),                 # 7x7 -> 1x1
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, NUM_CLASSES),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# --- Model 3: ResNet-18 (Pretrained) ---
def build_resnet18():
    """
    ResNet-18 pretrained dari ImageNet.
    Layer fully connected terakhir diganti agar sesuai dengan jumlah kelas (2).
    Input harus 3-channel dan 224x224.
    """
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # Freeze beberapa layer awal (opsional, untuk mempercepat training)
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze layer4 dan fc agar tetap bisa di-finetune
    for param in model.layer4.parameters():
        param.requires_grad = True

    # Ganti fully connected layer terakhir
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(num_features, NUM_CLASSES),
    )

    return model


# --- Model 4: DenseNet-121 (Pretrained) ---
def build_densenet121():
    """
    DenseNet-121 pretrained dari ImageNet.
    Classifier terakhir diganti untuk binary classification.
    DenseNet-121 relevan karena banyak digunakan dalam studi klasifikasi
    citra toraks (mis. CheXNet) dan memiliki ekstraksi fitur yang efisien.
    """
    model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)

    # Freeze sebagian besar layer
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze denseblock4 dan classifier
    for param in model.features.denseblock4.parameters():
        param.requires_grad = True

    # Ganti classifier
    num_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(num_features, NUM_CLASSES),
    )

    return model

# Inisialisasi model
model_baseline = BaselineCNN().to(DEVICE)
model_enhanced = EnhancedCNN().to(DEVICE)
model_resnet = build_resnet18().to(DEVICE)
model_densenet = build_densenet121().to(DEVICE)

# Hitung jumlah parameter
def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

for name, m in [("Baseline CNN", model_baseline), ("Enhanced CNN", model_enhanced),
                ("ResNet-18", model_resnet), ("DenseNet-121", model_densenet)]:
    total, trainable = count_params(m)
    print(f"{name:15s} — Total param: {total:>10,} | Trainable: {trainable:>10,}")

# ==============================================================================
# BAGIAN 6: FUNGSI TRAINING DAN EVALUASI
# ==============================================================================

print("\n" + "=" * 60)
print("FUNGSI TRAINING DAN EVALUASI")
print("=" * 60)

def train_model(model, train_loader, val_loader, model_name,
                num_epochs=NUM_EPOCHS, lr=LEARNING_RATE, patience=PATIENCE):
    """
    Fungsi untuk melatih model dengan early stopping dan model checkpoint.

    Args:
        model: model PyTorch
        train_loader: DataLoader training
        val_loader: DataLoader validasi
        model_name: nama model (string)
        num_epochs: jumlah epoch maksimum
        lr: learning rate
        patience: jumlah epoch tanpa perbaikan sebelum berhenti

    Returns:
        model terbaik, history training
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5,
                                                      patience=2, verbose=True)

    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': []
    }

    best_val_loss = float('inf')
    best_model_wts = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0
    start_time = time.time()

    print(f"\n{'='*50}")
    print(f"Training {model_name}")
    print(f"{'='*50}")

    for epoch in range(num_epochs):
        # --- Training phase ---
        model.train()
        running_loss = 0.0
        running_correct = 0
        total_samples = 0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.squeeze().long().to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            running_correct += (preds == labels).sum().item()
            total_samples += images.size(0)

        epoch_train_loss = running_loss / total_samples
        epoch_train_acc = running_correct / total_samples

        # --- Validation phase ---
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(DEVICE)
                labels = labels.squeeze().long().to(DEVICE)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += images.size(0)

        epoch_val_loss = val_loss / val_total
        epoch_val_acc = val_correct / val_total

        # Simpan history
        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(epoch_val_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_acc'].append(epoch_val_acc)

        # Learning rate scheduler
        scheduler.step(epoch_val_loss)

        # Early stopping check
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
            marker = " *** best ***"
        else:
            epochs_no_improve += 1
            marker = ""

        print(f"Epoch [{epoch+1:02d}/{num_epochs}] "
              f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.4f} | "
              f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.4f}{marker}")

        if epochs_no_improve >= patience:
            print(f"\nEarly stopping pada epoch {epoch+1} (patience={patience})")
            break

    elapsed = time.time() - start_time
    print(f"Training selesai dalam {elapsed:.1f} detik")

    # Load bobot terbaik
    model.load_state_dict(best_model_wts)
    return model, history


def evaluate_model(model, test_loader, model_name):
    """
    Evaluasi model pada test set.
    Menghitung accuracy, precision, recall, F1-score, dan AUC.
    Mengembalikan dictionary metrik dan prediksi.
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            labels = labels.squeeze().long().to(DEVICE)

            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average='binary', zero_division=0)
    rec = recall_score(all_labels, all_preds, average='binary', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='binary', zero_division=0)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = 0.0

    print(f"\n{'='*50}")
    print(f"Hasil Evaluasi: {model_name}")
    print(f"{'='*50}")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    print(f"AUC       : {auc:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(all_labels, all_preds,
                                target_names=['Normal', 'Pneumonia']))

    metrics = {
        'model_name': model_name,
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1_score': f1,
        'auc': auc,
    }

    return metrics, all_preds, all_labels, all_probs

# ==============================================================================
# BAGIAN 7: TRAINING SEMUA MODEL
# ==============================================================================

print("\n" + "=" * 60)
print("TRAINING SEMUA MODEL")
print("=" * 60)

# Training Baseline CNN
model_baseline, hist_baseline = train_model(
    model_baseline, train_loader_cnn, val_loader_cnn, "Baseline CNN"
)

# Training Enhanced CNN
model_enhanced, hist_enhanced = train_model(
    model_enhanced, train_loader_cnn, val_loader_cnn, "Enhanced CNN"
)

# Training ResNet-18
model_resnet, hist_resnet = train_model(
    model_resnet, train_loader_pre, val_loader_pre, "ResNet-18",
    lr=1e-4  # learning rate lebih kecil untuk fine-tuning
)

# Training DenseNet-121
model_densenet, hist_densenet = train_model(
    model_densenet, train_loader_pre, val_loader_pre, "DenseNet-121",
    lr=1e-4  # learning rate lebih kecil untuk fine-tuning
)

# ==============================================================================
# BAGIAN 8: EVALUASI SEMUA MODEL PADA TEST SET
# ==============================================================================

print("\n" + "=" * 60)
print("EVALUASI PADA TEST SET")
print("=" * 60)

results = {}

metrics_bl, preds_bl, labels_bl, probs_bl = evaluate_model(
    model_baseline, test_loader_cnn, "Baseline CNN")
results['Baseline CNN'] = metrics_bl

metrics_en, preds_en, labels_en, probs_en = evaluate_model(
    model_enhanced, test_loader_cnn, "Enhanced CNN")
results['Enhanced CNN'] = metrics_en

metrics_rn, preds_rn, labels_rn, probs_rn = evaluate_model(
    model_resnet, test_loader_pre, "ResNet-18")
results['ResNet-18'] = metrics_rn

metrics_dn, preds_dn, labels_dn, probs_dn = evaluate_model(
    model_densenet, test_loader_pre, "DenseNet-121")
results['DenseNet-121'] = metrics_dn

# ==============================================================================
# BAGIAN 9: TABEL PERBANDINGAN PERFORMA
# ==============================================================================

print("\n" + "=" * 60)
print("TABEL PERBANDINGAN PERFORMA 4 MODEL")
print("=" * 60)

print(f"\n{'Model':<15} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'AUC':>10}")
print("-" * 70)
for name in ['Baseline CNN', 'Enhanced CNN', 'ResNet-18', 'DenseNet-121']:
    r = results[name]
    print(f"{name:<15} {r['accuracy']:>10.4f} {r['precision']:>10.4f} "
          f"{r['recall']:>10.4f} {r['f1_score']:>10.4f} {r['auc']:>10.4f}")


# Save current-run metrics to CSV.
results_df = pd.DataFrame([
    {
        "Model": name,
        "Accuracy": results[name]["accuracy"],
        "Precision": results[name]["precision"],
        "Recall": results[name]["recall"],
        "F1": results[name]["f1_score"],
        "AUC": results[name]["auc"],
    }
    for name in ["Baseline CNN", "Enhanced CNN", "ResNet-18", "DenseNet-121"]
])

results_df.to_csv(
    RESULTS_DIR / "model_comparison_current_run.csv",
    index=False,
)
print(f"Saved current-run metrics to {RESULTS_DIR / 'model_comparison_current_run.csv'}")

# ==============================================================================
# BAGIAN 10: VISUALISASI CONFUSION MATRIX
# ==============================================================================

print("\n" + "=" * 60)
print("CONFUSION MATRIX")
print("=" * 60)

fig, axes = plt.subplots(1, 4, figsize=(20, 4))
fig.suptitle("Confusion Matrix — Perbandingan 4 Model", fontsize=14, fontweight='bold')

all_data = [
    ("Baseline CNN", preds_bl, labels_bl),
    ("Enhanced CNN", preds_en, labels_en),
    ("ResNet-18", preds_rn, labels_rn),
    ("DenseNet-121", preds_dn, labels_dn),
]

for idx, (name, preds, labels) in enumerate(all_data):
    cm = confusion_matrix(labels, preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                xticklabels=['Normal', 'Pneumonia'],
                yticklabels=['Normal', 'Pneumonia'])
    axes[idx].set_title(name, fontweight='bold')
    axes[idx].set_xlabel('Prediksi')
    axes[idx].set_ylabel('Aktual')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix_all.png", dpi=150, bbox_inches='tight')
plt.show()

# ==============================================================================
# BAGIAN 11: GRAFIK TRAINING LOSS DAN ACCURACY
# ==============================================================================

print("\n" + "=" * 60)
print("GRAFIK TRAINING")
print("=" * 60)

histories = {
    'Baseline CNN': hist_baseline,
    'Enhanced CNN': hist_enhanced,
    'ResNet-18': hist_resnet,
    'DenseNet-121': hist_densenet,
}

fig, axes = plt.subplots(2, 4, figsize=(20, 8))
fig.suptitle("Kurva Training dan Validasi — 4 Model", fontsize=14, fontweight='bold')

colors = {'train': '#2196F3', 'val': '#FF5722'}

for idx, (name, hist) in enumerate(histories.items()):
    # Loss
    axes[0][idx].plot(hist['train_loss'], label='Train', color=colors['train'])
    axes[0][idx].plot(hist['val_loss'], label='Val', color=colors['val'])
    axes[0][idx].set_title(f'{name}\nLoss', fontweight='bold')
    axes[0][idx].set_xlabel('Epoch')
    axes[0][idx].set_ylabel('Loss')
    axes[0][idx].legend()
    axes[0][idx].grid(True, alpha=0.3)

    # Accuracy
    axes[1][idx].plot(hist['train_acc'], label='Train', color=colors['train'])
    axes[1][idx].plot(hist['val_acc'], label='Val', color=colors['val'])
    axes[1][idx].set_title(f'{name}\nAccuracy', fontweight='bold')
    axes[1][idx].set_xlabel('Epoch')
    axes[1][idx].set_ylabel('Accuracy')
    axes[1][idx].legend()
    axes[1][idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "training_curves.png", dpi=150, bbox_inches='tight')
plt.show()

# ==============================================================================
# BAGIAN 12: KURVA ROC
# ==============================================================================

print("\n" + "=" * 60)
print("KURVA ROC")
print("=" * 60)

fig, ax = plt.subplots(figsize=(7, 6))

roc_data = [
    ("Baseline CNN", labels_bl, probs_bl),
    ("Enhanced CNN", labels_en, probs_en),
    ("ResNet-18", labels_rn, probs_rn),
    ("DenseNet-121", labels_dn, probs_dn),
]

line_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

for (name, labels, probs), color in zip(roc_data, line_colors):
    fpr, tpr, _ = roc_curve(labels, probs)
    auc_val = roc_auc_score(labels, probs)
    ax.plot(fpr, tpr, color=color, label=f'{name} (AUC = {auc_val:.4f})')

ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random (AUC = 0.5)')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('Kurva ROC — Perbandingan 4 Model', fontweight='bold')
ax.legend(loc='lower right')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "roc_curve.png", dpi=150, bbox_inches='tight')
plt.show()

# ==============================================================================
# BAGIAN 13: SIMPAN MODEL TERBAIK
# ==============================================================================

print("\n" + "=" * 60)
print("MENYIMPAN MODEL TERBAIK")
print("=" * 60)

# Tentukan model terbaik berdasarkan F1-score
best_name = max(results, key=lambda k: results[k]['f1_score'])
print(f"Model terbaik berdasarkan F1-Score: {best_name}")
print(f"F1-Score: {results[best_name]['f1_score']:.4f}")

# Simpan semua model
torch.save(model_baseline.state_dict(), MODEL_DIR / "baseline_cnn.pth")
torch.save(model_enhanced.state_dict(), MODEL_DIR / "enhanced_cnn.pth")
torch.save(model_resnet.state_dict(), MODEL_DIR / "resnet18_pneumonia.pth")
torch.save(model_densenet.state_dict(), MODEL_DIR / "densenet121_pneumonia.pth")
print("Semua model telah disimpan.")

# ==============================================================================
# BAGIAN 14: RINGKASAN AKHIR
# ==============================================================================

print("\n" + "=" * 70)
print("RINGKASAN AKHIR PERBANDINGAN MODEL")
print("=" * 70)
print(f"\n{'Model':<15} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'AUC':>10}")
print("-" * 70)
for name in ['Baseline CNN', 'Enhanced CNN', 'ResNet-18', 'DenseNet-121']:
    r = results[name]
    print(f"{name:<15} {r['accuracy']:>10.4f} {r['precision']:>10.4f} "
          f"{r['recall']:>10.4f} {r['f1_score']:>10.4f} {r['auc']:>10.4f}")

print(f"\n>>> Model terbaik: {best_name} <<<")
print(f">>> F1-Score: {results[best_name]['f1_score']:.4f} | AUC: {results[best_name]['auc']:.4f} <<<")
print("\nSelesai. Semua hasil telah disimpan.")
