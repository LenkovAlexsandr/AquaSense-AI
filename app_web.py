import os
import io
import json
import base64
import numpy as np
import rasterio
from scipy import ndimage
import torch
import segmentation_models_pytorch as smp
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

app = FastAPI(title="Мониторинг открытых водных объектов (Sentinel-2)")

# Монтируем папку со статикой (HTML/CSS)
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

MODEL_PATH = "outputs/best_water_unet.pth"
STATS_PATH = "outputs/norm_stats.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Загрузка статистик и модели при старте сервера
with open(STATS_PATH, "r", encoding="utf-8") as f:
    STATS = json.load(f)

IN_CHANNELS = STATS["in_channels"]
MEANS = np.array(STATS["means"], dtype=np.float32)[:, None, None]
STDS = np.array(STATS["stds"], dtype=np.float32)[:, None, None]

MODEL = smp.Unet(
    encoder_name="resnet18",
    encoder_weights=None,
    in_channels=IN_CHANNELS,
    classes=1
).to(DEVICE)
MODEL.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
MODEL.eval()


def array_to_base64_png(arr_uint8):
    """Конвертирует RGB/RGBA numpy-массив в строку base64 для передачи в HTML."""
    img = Image.fromarray(arr_uint8)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def filter_small_objects(binary_mask, min_pixels=20):
    """Удаляет изолированные шумовые объекты меньше порога (20 px = 2000 м² для Sentinel-2)."""
    labeled, num_features = ndimage.label(binary_mask)
    if num_features == 0:
        return binary_mask
    sizes = ndimage.sum(binary_mask, labeled, range(1, num_features + 1))
    clean_mask = np.zeros_like(binary_mask)
    for idx, size in enumerate(sizes, start=1):
        if size >= min_pixels:
            clean_mask[labeled == idx] = 1
    return clean_mask


def compute_ndwi(raw_img):
    """
    Расчёт NDWI = (Green - NIR) / (Green + NIR).
    В стандартной 6-канальной сборке Sentinel-2:
    0: Blue (B02), 1: Green (B03), 2: Red (B04), 3: NIR (B08), 4: SWIR1 (B11), 5: SWIR2 (B12).
    """
    if raw_img.shape[0] >= 4:
        green = raw_img[1].astype(np.float32)
        nir = raw_img[3].astype(np.float32)
    else:
        green = raw_img[1].astype(np.float32)
        nir = raw_img[0].astype(np.float32)

    denom = green + nir
    ndwi = np.where(np.abs(denom) > 1e-6, (green - nir) / denom, 0.0)
    return np.clip(ndwi, -1.0, 1.0)


@app.get("/")
async def read_index():
    return FileResponse("static/index.html")


@app.post("/api/analyze")
async def analyze_tif(
    file: UploadFile = File(...),
    model_thresh: float = Form(0.50),
    ndwi_thresh: float = Form(0.05),
    min_area_m2: float = Form(2000.0)
):
    contents = await file.read()
    with rasterio.MemoryFile(contents) as memfile:
        with memfile.open() as src:
            raw_img = np.nan_to_num(src.read().astype(np.float32), nan=0.0)
            crs_str = str(src.crs) if src.crs else "Не задана (локальная сетка)"
            # Определяем площадь 1 пикселя в м² (по умолчанию 10x10 = 100 м² для Sentinel-2)
            res_x, res_y = src.res
            if src.crs and src.crs.is_projected and res_x > 0 and res_y > 0:
                px_area_m2 = float(abs(res_x * res_y))
            else:
                px_area_m2 = 100.0

    c, h, w = raw_img.shape
    if c < IN_CHANNELS:
        pad_c = np.zeros((IN_CHANNELS - c, h, w), dtype=np.float32)
        input_img = np.concatenate([raw_img, pad_c], axis=0)
    else:
        input_img = raw_img[:IN_CHANNELS]

    # 1. Инференс нейросети U-Net (с дополнением до кратности 32)
    norm_img = (input_img - MEANS) / (STDS + 1e-6)
    pad_h = (32 - h % 32) % 32
    pad_w = (32 - w % 32) % 32
    padded_img = np.pad(norm_img, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")

    tensor_img = torch.tensor(padded_img[None, ...], dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        logits = MODEL(tensor_img)
        probs = torch.sigmoid(logits).squeeze().cpu().numpy()[:h, :w]

    raw_model_mask = (probs >= model_thresh).astype(np.uint8)
    min_pixels = max(1, int(round(min_area_m2 / px_area_m2)))
    clean_model_mask = filter_small_objects(raw_model_mask, min_pixels=min_pixels)

    # 2. Спектральный индекс NDWI
    ndwi_map = compute_ndwi(raw_img)
    ndwi_mask = filter_small_objects((ndwi_map >= ndwi_thresh).astype(np.uint8), min_pixels=min_pixels)

    # === ИЗМЕНЕНИЕ: объединённая маска (вода, найденная либо U-Net, либо порогом NDWI) ===
    combined_mask = ((clean_model_mask == 1) | (ndwi_mask == 1)).astype(np.uint8)

    # 3. Расчёт площади по территориальным зонам (Запад / Восток + 4 квадранта)
    mid_x = w // 2
    mid_y = h // 2
    zones_def = [
        ("Зона 1: Западный сектор (West)", slice(0, h), slice(0, mid_x)),
        ("Зона 2: Восточный сектор (East)", slice(0, h), slice(mid_x, w)),
        ("Сектор NW (Северо-Запад)", slice(0, mid_y), slice(0, mid_x)),
        ("Сектор NE (Северо-Восток)", slice(0, mid_y), slice(mid_x, w)),
        ("Сектор SW (Юго-Запад)", slice(mid_y, h), slice(0, mid_x)),
        ("Сектор SE (Юго-Восток)", slice(mid_y, h), slice(mid_x, w)),
    ]

    zones_stats = []
    for z_name, sy, sx in zones_def:
        z_model = clean_model_mask[sy, sx]
        z_ndwi = ndwi_mask[sy, sx]
        z_total_px = z_model.size

        area_model_ha = (z_model.sum() * px_area_m2) / 10000.0
        area_ndwi_ha = (z_ndwi.sum() * px_area_m2) / 10000.0
        share_pct = (z_model.sum() / max(1, z_total_px)) * 100.0

        zones_stats.append({
            "zone": z_name,
            "total_area_ha": round((z_total_px * px_area_m2) / 10000.0, 2),
            "model_area_ha": round(float(area_model_ha), 2),
            "ndwi_area_ha": round(float(area_ndwi_ha), 2),
            "diff_ha": round(float(area_model_ha - area_ndwi_ha), 2),
            "water_share_pct": round(float(share_pct), 2)
        })

    # 4. Сравнение порога NDWI и модели U-Net на контрольных участках (4 контрольных окна + вся сцена)
    control_patches = [
        ("Контрольный участок №1 (Береговая линия NW)", slice(0, mid_y), slice(0, mid_x)),
        ("Контрольный участок №2 (Акватория NE)", slice(0, mid_y), slice(mid_x, w)),
        ("Контрольный участок №3 (Прибрежные тени SW)", slice(mid_y, h), slice(0, mid_x)),
        ("Контрольный участок №4 (Мелководье / русла SE)", slice(mid_y, h), slice(mid_x, w)),
        ("Итого по всей сцене", slice(0, h), slice(0, w)),
    ]

    comparison_stats = []
    for cp_name, sy, sx in control_patches:
        m_sub = clean_model_mask[sy, sx]
        n_sub = ndwi_mask[sy, sx]

        inter = int(((m_sub == 1) & (n_sub == 1)).sum())
        union = int(((m_sub == 1) | (n_sub == 1)).sum())
        only_model = int(((m_sub == 1) & (n_sub == 0)).sum())
        only_ndwi = int(((m_sub == 0) & (n_sub == 1)).sum())

        iou = inter / (union + 1e-6) if union > 0 else 1.0
        dice = (2 * inter) / (int(m_sub.sum()) + int(n_sub.sum()) + 1e-6) if union > 0 else 1.0

        comparison_stats.append({
            "patch_name": cp_name,
            "iou_agreement": round(float(iou), 4),
            "dice_agreement": round(float(dice), 4),
            "model_area_ha": round(float(m_sub.sum() * px_area_m2 / 10000.0), 2),
            "ndwi_area_ha": round(float(n_sub.sum() * px_area_m2 / 10000.0), 2),
            "only_model_ha": round(float(only_model * px_area_m2 / 10000.0), 2),
            "only_ndwi_ha": round(float(only_ndwi * px_area_m2 / 10000.0), 2),
        })

    # 5. Генерация изображений для визуализации в браузере
    if c >= 3:
        rgb = np.stack([raw_img[2], raw_img[1], raw_img[0]], axis=-1)
    else:
        rgb = np.repeat(raw_img[0][..., None], 3, axis=-1)

    p2, p98 = np.percentile(rgb, (2, 98))
    rgb_uint8 = (np.clip((rgb - p2) / (p98 - p2 + 1e-6), 0, 1) * 255).astype(np.uint8)

    # Наложение маски (ярко-голубой) — используем объединённую маску U-Net + NDWI
    overlay_model = rgb_uint8.astype(np.float32)
    blue = np.array([14, 165, 233], dtype=np.float32)
    # === ИЗМЕНЕНИЕ: подсвечиваем объединённую маску ===
    m3 = combined_mask[..., None].astype(np.float32)
    overlay_model = (overlay_model * (1 - 0.55 * m3) + blue * (0.55 * m3)).astype(np.uint8)

    # Карта расхождений: Зелёный = совпадение (U-Net + NDWI), Синий = только U-Net, Оранжевый = только NDWI (тени/мутность)
    diff_vis = rgb_uint8.copy()
    both = (clean_model_mask == 1) & (ndwi_mask == 1)
    m_only = (clean_model_mask == 1) & (ndwi_mask == 0)
    n_only = (clean_model_mask == 0) & (ndwi_mask == 1)

    diff_vis[both] = [16, 185, 129]     # Изумрудный (согласие)
    diff_vis[m_only] = [59, 130, 246]   # Синий (нашла только нейросеть)
    diff_vis[n_only] = [249, 115, 22]   # Оранжевый (выделил только порог NDWI)

    # === ИЗМЕНЕНИЕ: итоговая бинарная маска (U-Net + NDWI) ===
    pure_mask_rgb = np.stack([combined_mask * 255] * 3, axis=-1).astype(np.uint8)

    return JSONResponse({
        "meta": {
            "filename": file.filename,
            "width": w,
            "height": h,
            "channels": c,
            "crs": crs_str,
            "px_area_m2": px_area_m2,
            "raw_water_px": int(raw_model_mask.sum()),
            "clean_water_px": int(clean_model_mask.sum()),
            "total_model_area_ha": round(float(clean_model_mask.sum() * px_area_m2 / 10000.0), 2),
            "total_ndwi_area_ha": round(float(ndwi_mask.sum() * px_area_m2 / 10000.0), 2),
            # === ИЗМЕНЕНИЕ: площадь объединённой маски U-Net + NDWI ===
            "total_combined_area_ha": round(float(combined_mask.sum() * px_area_m2 / 10000.0), 2),
        },
        "zones": zones_stats,
        "comparison": comparison_stats,
        "images": {
            "rgb": array_to_base64_png(rgb_uint8),
            "overlay_model": array_to_base64_png(overlay_model),
            "pure_mask": array_to_base64_png(pure_mask_rgb),
            "diff_map": array_to_base64_png(diff_vis)
        }
    })