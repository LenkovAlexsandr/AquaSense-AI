import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import glob
import json
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
import albumentations as A
from tqdm import tqdm

# ==========================================
# 1. КОНФИГУРАЦИЯ
# ==========================================
CONFIG = {
    "tra_scene_dir": "dset-s2/tra_scene",
    "tra_truth_dir": "dset-s2/tra_truth",
    "val_scene_dir": "dset-s2/val_scene",
    "val_truth_dir": "dset-s2/val_truth",
    "output_dir": "outputs",
    "encoder": "resnet18",
    "patch_size": 256,          # Размер квадратного фрагмента для обучения
    "patches_per_scene": 16,    # Сколько случайных фрагментов брать с каждой сцены за 1 эпоху
    "val_crop_size": 512,       # Размер центрального окна для быстрой валидации
    "batch_size": 16,
    "epochs": 30,
    "lr": 1e-3,
    "num_workers": 4,           # На Windows 0 работает стабильнее всего
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}

os.makedirs(CONFIG["output_dir"], exist_ok=True)


# ==========================================
# 2. ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ==========================================
def get_paired_files(scene_dir, truth_dir):
    scenes = sorted(glob.glob(os.path.join(scene_dir, "*.tif")))
    truths = sorted(glob.glob(os.path.join(truth_dir, "*.tif")))

    if len(scenes) == 0 or len(truths) == 0:
        raise FileNotFoundError(f"Не найдены .tif файлы в {scene_dir} или {truth_dir}")
    if len(scenes) != len(truths):
        raise ValueError(f"Не совпадает количество снимков ({len(scenes)}) и масок ({len(truths)})!")

    return scenes, truths


def compute_channel_stats(scene_paths):
    """Вычисляет mean и std по каналам строго на обучающей выборке (tra_scene)."""
    channel_sums = None
    channel_sq_sums = None
    total_pixels = 0

    for p in tqdm(scene_paths, desc="Расчёт статистик каналов (tra_scene)"):
        with rasterio.open(p) as src:
            img = np.nan_to_num(src.read().astype(np.float64), nan=0.0)
            c, h, w = img.shape
            if channel_sums is None:
                channel_sums = np.zeros(c, dtype=np.float64)
                channel_sq_sums = np.zeros(c, dtype=np.float64)

            channel_sums += img.sum(axis=(1, 2))
            channel_sq_sums += (img ** 2).sum(axis=(1, 2))
            total_pixels += h * w

    means = channel_sums / total_pixels
    stds = np.sqrt(np.maximum(channel_sq_sums / total_pixels - means ** 2, 1e-8))
    return means.tolist(), stds.tolist()


# ==========================================
# 3. DATASET С НАРЕЗКОЙ ПАТЧЕЙ ОДИНАКОВОГО РАЗМЕРА
# ==========================================
class S2WaterDataset(Dataset):
    def __init__(self, scene_paths, truth_paths, means, stds, is_train=True, patch_size=256, patches_per_scene=16, val_crop_size=512):
        self.scene_paths = scene_paths
        self.truth_paths = truth_paths
        self.means = np.array(means, dtype=np.float32)[:, None, None]
        self.stds = np.array(stds, dtype=np.float32)[:, None, None]
        self.is_train = is_train
        self.patches_per_scene = patches_per_scene if is_train else 1

        if is_train:
            self.transform = A.Compose([
                A.PadIfNeeded(min_height=patch_size, min_width=patch_size, border_mode=0, value=0, mask_value=0),
                A.RandomCrop(height=patch_size, width=patch_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
            ])
        else:
            self.transform = A.Compose([
                A.PadIfNeeded(min_height=val_crop_size, min_width=val_crop_size, border_mode=0, value=0, mask_value=0),
                A.CenterCrop(height=val_crop_size, width=val_crop_size),
            ])

    def __len__(self):
        return len(self.scene_paths) * self.patches_per_scene

    def __getitem__(self, idx):
        scene_idx = idx % len(self.scene_paths)

        with rasterio.open(self.scene_paths[scene_idx]) as src:
            image = np.nan_to_num(src.read().astype(np.float32), nan=0.0)  # (C, H, W)

        with rasterio.open(self.truth_paths[scene_idx]) as msrc:
            raw_mask = msrc.read(1)
            mask = (raw_mask > 0).astype(np.float32)

        # Нормализация по статистикам tra_scene
        image = (image - self.means) / (self.stds + 1e-6)

        # Albumentations работает с форматом (H, W, C)
        img_hwc = np.transpose(image, (1, 2, 0))
        aug = self.transform(image=img_hwc, mask=mask)
        image = np.transpose(aug["image"], (2, 0, 1))
        mask = aug["mask"]

        return torch.tensor(image, dtype=torch.float32), torch.tensor(mask, dtype=torch.float32)


# ==========================================
# 4. ФУНКЦИЯ ПОТЕРЬ И МЕТРИКИ
# ==========================================
class BCEDiceLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        logits = logits.squeeze(1)
        bce_loss = self.bce(logits, targets)

        probs = torch.sigmoid(logits)
        inter = (probs * targets).sum(dim=(1, 2))
        union = probs.sum(dim=(1, 2)) + targets.sum(dim=(1, 2))
        dice_loss = 1.0 - ((2.0 * inter + 1e-6) / (union + 1e-6)).mean()

        return 0.5 * bce_loss + 0.5 * dice_loss


def compute_batch_stats(logits, targets, threshold=0.5):
    probs = torch.sigmoid(logits.squeeze(1))
    preds = (probs >= threshold).long()
    targs = targets.long()

    tp = ((preds == 1) & (targs == 1)).sum().item()
    fp = ((preds == 1) & (targs == 0)).sum().item()
    fn = ((preds == 0) & (targs == 1)).sum().item()
    tn = ((preds == 0) & (targs == 0)).sum().item()
    return tp, fp, fn, tn


# ==========================================
# 5. ОСНОВНОЙ ЦИКЛ ОБУЧЕНИЯ
# ==========================================
def main():
    print(f"Устройство вычислений: {CONFIG['device']}")
    tra_scenes, tra_truths = get_paired_files(CONFIG["tra_scene_dir"], CONFIG["tra_truth_dir"])
    val_scenes, val_truths = get_paired_files(CONFIG["val_scene_dir"], CONFIG["val_truth_dir"])

    with rasterio.open(tra_scenes[0]) as src:
        in_channels = src.count
    print(f"Обнаружено каналов: {in_channels} | Train сцен: {len(tra_scenes)} | Val сцен: {len(val_scenes)}")

    means, stds = compute_channel_stats(tra_scenes)
    stats_path = os.path.join(CONFIG["output_dir"], "norm_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump({"in_channels": in_channels, "means": means, "stds": stds}, f, indent=4)

    train_ds = S2WaterDataset(
        tra_scenes, tra_truths, means, stds,
        is_train=True,
        patch_size=CONFIG["patch_size"],
        patches_per_scene=CONFIG["patches_per_scene"]
    )
    val_ds = S2WaterDataset(
        val_scenes, val_truths, means, stds,
        is_train=False,
        val_crop_size=CONFIG["val_crop_size"]
    )

    train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=CONFIG["num_workers"])
    val_loader = DataLoader(val_ds, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=CONFIG["num_workers"])

    model = smp.Unet(
        encoder_name=CONFIG["encoder"],
        encoder_weights="imagenet",
        in_channels=in_channels,
        classes=1
    ).to(CONFIG["device"])

    criterion = BCEDiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_iou = 0.0
    history = []
    best_model_path = os.path.join(CONFIG["output_dir"], "best_water_unet.pth")
    metrics_csv_path = os.path.join(CONFIG["output_dir"], "train_metrics.csv")

    for epoch in range(1, CONFIG["epochs"] + 1):
        model.train()
        train_loss = 0.0

        for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch:02d}/{CONFIG['epochs']} [Train]", leave=False):
            imgs, masks = imgs.to(CONFIG["device"]), masks.to(CONFIG["device"])
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # Валидация
        model.eval()
        val_loss = 0.0
        tp_sum, fp_sum, fn_sum, tn_sum = 0, 0, 0, 0

        with torch.no_grad():
            for imgs, masks in tqdm(val_loader, desc=f"Epoch {epoch:02d}/{CONFIG['epochs']} [Val]", leave=False):
                imgs, masks = imgs.to(CONFIG["device"]), masks.to(CONFIG["device"])
                logits = model(imgs)
                val_loss += criterion(logits, masks).item()
                tp, fp, fn, tn = compute_batch_stats(logits, masks)
                tp_sum += tp
                fp_sum += fp
                fn_sum += fn
                tn_sum += tn

        avg_val_loss = val_loss / len(val_loader)
        eps = 1e-6
        water_iou = tp_sum / (tp_sum + fp_sum + fn_sum + eps)
        water_dice = (2 * tp_sum) / (2 * tp_sum + fp_sum + fn_sum + eps)
        precision = tp_sum / (tp_sum + fp_sum + eps)
        recall = tp_sum / (tp_sum + fn_sum + eps)

        scheduler.step(water_iou)

        row = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 5),
            "val_loss": round(avg_val_loss, 5),
            "val_water_iou": round(water_iou, 5),
            "val_water_dice": round(water_dice, 5),
            "val_precision": round(precision, 5),
            "val_recall": round(recall, 5),
            "lr": optimizer.param_groups[0]["lr"]
        }
        history.append(row)
        pd.DataFrame(history).to_csv(metrics_csv_path, index=False)

        print(
            f"Epoch [{epoch:02d}/{CONFIG['epochs']}] | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
            f"Water IoU: {water_iou:.4f} | Dice: {water_dice:.4f} | "
            f"Prec: {precision:.4f} | Rec: {recall:.4f}"
        )

        if water_iou > best_iou:
            best_iou = water_iou
            torch.save(model.state_dict(), best_model_path)
            print(f"  --> Сохранена лучшая модель: {best_model_path} (IoU: {best_iou:.4f})")


if __name__ == "__main__":
    main()