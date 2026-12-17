import os
import glob
import json
import numpy as np
import pandas as pd
import rasterio
import torch
import segmentation_models_pytorch as smp
import matplotlib.pyplot as plt
from tqdm import tqdm

EVAL_CONFIG = {
    "val_scene_dir": "dset-s2/val_scene",
    "val_truth_dir": "dset-s2/val_truth",
    "output_dir": "outputs",
    "model_path": "outputs/best_water_unet.pth",
    "stats_path": "outputs/norm_stats.json",
    "encoder": "resnet18",
    "threshold": 0.5,
    "save_pred_tif": True,       # Сохранять ли предсказанные маски .tif
    "num_visual_samples": 5,     # Сколько худших и лучших примеров сохранить в PNG
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}


def compute_metrics_from_counts(tp, fp, fn, tn):
    eps = 1e-6
    iou = tp / (tp + fp + fn + eps)
    dice = (2 * tp) / (2 * tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)
    return {
        "water_iou": float(iou),
        "water_dice": float(dice),
        "precision": float(precision),
        "recall": float(recall),
        "pixel_accuracy": float(accuracy)
    }


def save_comparison_png(image_chw, gt_mask, pred_mask, filename, metrics_dict, save_path):
    """Сохраняет визуальное сравнение RGB + Эталон + Предсказание."""
    # Берем первые 3 канала для отображения (обычно B02, B03, B04 -> разворачиваем в RGB)
    if image_chw.shape[0] >= 3:
        rgb = np.stack([image_chw[2], image_chw[1], image_chw[0]], axis=-1)
    else:
        rgb = np.repeat(image_chw[0][..., None], 3, axis=-1)

    # Контрастное растяжение по 2-98 перцентилю для читаемости
    p2, p98 = np.percentile(rgb, (2, 98))
    rgb_norm = np.clip((rgb - p2) / (p98 - p2 + 1e-6), 0, 1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(rgb_norm)
    axes[0].set_title(f"Снимок: {filename}")
    axes[0].axis("off")

    axes[1].imshow(gt_mask, cmap="Blues", vmin=0, vmax=1)
    axes[1].set_title("Эталон (val_truth)")
    axes[1].axis("off")

    axes[2].imshow(pred_mask, cmap="Blues", vmin=0, vmax=1)
    axes[2].set_title(
        f"Предсказание модели\nIoU: {metrics_dict['water_iou']:.3f} | Dice: {metrics_dict['water_dice']:.3f}"
    )
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def evaluate():
    with open(EVAL_CONFIG["stats_path"], "r", encoding="utf-8") as f:
        stats = json.load(f)

    in_channels = stats["in_channels"]
    means = np.array(stats["means"], dtype=np.float32)[:, None, None]
    stds = np.array(stats["stds"], dtype=np.float32)[:, None, None]

    model = smp.Unet(
        encoder_name=EVAL_CONFIG["encoder"],
        encoder_weights=None,
        in_channels=in_channels,
        classes=1
    ).to(EVAL_CONFIG["device"])
    model.load_state_dict(torch.load(EVAL_CONFIG["model_path"], map_location=EVAL_CONFIG["device"]))
    model.eval()

    val_scenes = sorted(glob.glob(os.path.join(EVAL_CONFIG["val_scene_dir"], "*.tif")))
    val_truths = sorted(glob.glob(os.path.join(EVAL_CONFIG["val_truth_dir"], "*.tif")))

    pred_tif_dir = os.path.join(EVAL_CONFIG["output_dir"], "pred_masks")
    vis_dir = os.path.join(EVAL_CONFIG["output_dir"], "visual_examples")
    if EVAL_CONFIG["save_pred_tif"]:
        os.makedirs(pred_tif_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)

    per_image_records = []
    global_tp, global_fp, global_fn, global_tn = 0, 0, 0, 0
    cached_samples = []

    with torch.no_grad():
        for scene_path, truth_path in tqdm(zip(val_scenes, val_truths), total=len(val_scenes), desc="Оценка модели"):
            fname = os.path.basename(scene_path)

            with rasterio.open(scene_path) as src:
                profile = src.profile.copy()
                raw_img = src.read().astype(np.float32)
                raw_img = np.nan_to_num(raw_img, nan=0.0)

            with rasterio.open(truth_path) as msrc:
                gt_mask = (msrc.read(1) > 0).astype(np.uint8)

            norm_img = (raw_img - means) / (stds + 1e-6)
            tensor_img = torch.tensor(norm_img[None, ...], dtype=torch.float32).to(EVAL_CONFIG["device"])

            logits = model(tensor_img)
            probs = torch.sigmoid(logits).squeeze().cpu().numpy()
            pred_mask = (probs >= EVAL_CONFIG["threshold"]).astype(np.uint8)

            # Сохранение предсказанной маски в GeoTIFF с сохранением геопривязки
            if EVAL_CONFIG["save_pred_tif"]:
                out_tif = os.path.join(pred_tif_dir, f"pred_{fname}")
                profile.update(dtype=rasterio.uint8, count=1, compress="lzw")
                with rasterio.open(out_tif, "w", **profile) as dst:
                    dst.write(pred_mask, 1)

            # Подсчёт пиксельной статистики для текущего тайла
            tp = int(((pred_mask == 1) & (gt_mask == 1)).sum())
            fp = int(((pred_mask == 1) & (gt_mask == 0)).sum())
            fn = int(((pred_mask == 0) & (gt_mask == 1)).sum())
            tn = int(((pred_mask == 0) & (gt_mask == 0)).sum())

            global_tp += tp
            global_fp += fp
            global_fn += fn
            global_tn += tn

            m = compute_metrics_from_counts(tp, fp, fn, tn)
            water_pixels_gt = tp + fn
            water_pixels_pred = tp + fp

            record = {
                "filename": fname,
                "water_iou": round(m["water_iou"], 5),
                "water_dice": round(m["water_dice"], 5),
                "precision": round(m["precision"], 5),
                "recall": round(m["recall"], 5),
                "gt_water_pixels": water_pixels_gt,
                "pred_water_pixels": water_pixels_pred,
                "tp": tp,
                "fp": fp,
                "fn": fn
            }
            per_image_records.append(record)

            # Сохраняем в кэш снимки, где реально есть вода, для визуального разбора
            if water_pixels_gt > 50:
                cached_samples.append((m["water_iou"], fname, raw_img, gt_mask, pred_mask, m))

    # 1. Сохранение детального отчёта по каждому снимку (от худшего IoU к лучшему)
    df_per_img = pd.DataFrame(per_image_records).sort_values(by="water_iou", ascending=True)
    per_img_csv = os.path.join(EVAL_CONFIG["output_dir"], "eval_per_image.csv")
    df_per_img.to_csv(per_img_csv, index=False)

    # 2. Сохранение сводных метрик по всей валидационной выборке в JSON
    global_metrics = compute_metrics_from_counts(global_tp, global_fp, global_fn, global_tn)
    summary = {
        "total_images": len(val_scenes),
        "threshold": EVAL_CONFIG["threshold"],
        "global_metrics": {k: round(v, 5) for k, v in global_metrics.items()},
        "mean_image_iou": round(float(df_per_img["water_iou"].mean()), 5),
        "confusion_matrix_pixels": {
            "TP_water": global_tp,
            "FP_false_water": global_fp,
            "FN_missed_water": global_fn,
            "TN_background": global_tn
        }
    }
    summary_json = os.path.join(EVAL_CONFIG["output_dir"], "eval_summary.json")
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    # 3. Сохранение визуальных примеров (худшие и лучшие случаи)
    cached_samples.sort(key=lambda x: x[0])
    n = EVAL_CONFIG["num_visual_samples"]
    for idx, (_, fname, raw_img, gt_mask, pred_mask, m) in enumerate(cached_samples[:n]):
        save_comparison_png(
            raw_img, gt_mask, pred_mask, fname, m,
            os.path.join(vis_dir, f"worst_{idx+1}_{fname}.png")
        )
    for idx, (_, fname, raw_img, gt_mask, pred_mask, m) in enumerate(cached_samples[-n:]):
        save_comparison_png(
            raw_img, gt_mask, pred_mask, fname, m,
            os.path.join(vis_dir, f"best_{idx+1}_{fname}.png")
        )

    print("\n=== ИТОГОВЫЕ МЕТРИКИ НА ВАЛИДАЦИИ ===")
    print(json.dumps(summary["global_metrics"], indent=4))
    print(f"\nФайлы успешно сохранены в папку '{EVAL_CONFIG['output_dir']}/':")
    print(f"  1. Сводный отчёт:         {summary_json}")
    print(f"  2. Метрики по снимкам:    {per_img_csv}")
    print(f"  3. Маски GeoTIFF:         {pred_tif_dir}/")
    print(f"  4. Визуальный разбор PNG: {vis_dir}/")


if __name__ == "__main__":
    evaluate()