import os
import json
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import rasterio
import torch
import segmentation_models_pytorch as smp
from PIL import Image, ImageTk


class WaterSegmentationApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Детектор открытых водных объектов (Sentinel-2 U-Net)")
        self.root.geometry("1200x720")
        self.root.configure(bg="#1e1e2e")

        # Пути к весам и статистикам из обучения
        self.model_path = "outputs/best_water_unet.pth"
        self.stats_path = "outputs/norm_stats.json"
        self.encoder = "resnet18"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Переменные состояния
        self.model = None
        self.in_channels = 6
        self.means = None
        self.stds = None

        self.current_rgb_pil = None
        self.current_probs = None
        self.current_pred_mask = None
        self.current_profile = None
        self.current_filepath = None

        self._setup_ui()
        self._load_model()

        self.model_path = "outputs/best_water_unet.pth"
        self.stats_path  = "outputs/norm_stats.json"

    def _setup_ui(self):
        # Верхняя панель управления
        top_frame = tk.Frame(self.root, bg="#2a2a3c", pady=10, padx=15)
        top_frame.pack(fill=tk.X)

        btn_style = {"font": ("Segoe UI", 10, "bold"), "relief": tk.FLAT, "padx": 14, "pady": 6, "cursor": "hand2"}

        self.btn_open = tk.Button(
            top_frame, text="📂 Загрузить снимок (.tif / .png / .jpg)",
            bg="#4a90e2", fg="white", command=self.load_image, **btn_style
        )
        self.btn_open.pack(side=tk.LEFT, padx=(0, 10))

        self.btn_save_png = tk.Button(
            top_frame, text="💾 Сохранить маску (PNG)",
            bg="#3b8260", fg="white", state=tk.DISABLED, command=self.save_mask_png, **btn_style
        )
        self.btn_save_png.pack(side=tk.LEFT, padx=(0, 10))

        self.btn_save_tif = tk.Button(
            top_frame, text="🌍 Сохранить GeoTIFF (QGIS)",
            bg="#7c5295", fg="white", state=tk.DISABLED, command=self.save_mask_tif, **btn_style
        )
        self.btn_save_tif.pack(side=tk.LEFT, padx=(0, 20))

        # Ползунок порога вероятности
        tk.Label(top_frame, text="Порог уверенности:", bg="#2a2a3c", fg="#cdd6f4", font=("Segoe UI", 10)).pack(side=tk.LEFT)
        self.thresh_var = tk.DoubleVar(value=0.50)
        self.thresh_scale = ttk.Scale(
            top_frame, from_=0.10, to=0.90, variable=self.thresh_var,
            orient=tk.HORIZONTAL, length=160, command=self.on_threshold_change
        )
        self.thresh_scale.pack(side=tk.LEFT, padx=8)

        self.thresh_label = tk.Label(top_frame, text="0.50", bg="#2a2a3c", fg="#89b4fa", font=("Segoe UI", 10, "bold"), width=4)
        self.thresh_label.pack(side=tk.LEFT)

        # Чекбокс наложения маски
        self.overlay_var = tk.BooleanVar(value=True)
        self.chk_overlay = tk.Checkbutton(
            top_frame, text="Наложить маску на фото", variable=self.overlay_var,
            bg="#2a2a3c", fg="#cdd6f4", selectcolor="#1e1e2e", activebackground="#2a2a3c",
            font=("Segoe UI", 10), command=self.update_display
        )
        self.chk_overlay.pack(side=tk.RIGHT)

        # Основная рабочая область (два холста: слева оригинал, справа результат)
        canvas_frame = tk.Frame(self.root, bg="#1e1e2e", padx=15, pady=15)
        canvas_frame.pack(fill=tk.BOTH, expand=True)

        left_box = tk.LabelFrame(
            canvas_frame, text=" Исходный снимок ", bg="#1e1e2e", fg="#cdd6f4",
            font=("Segoe UI", 10, "bold"), bd=1, relief=tk.GROOVE
        )
        left_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))
        self.lbl_orig = tk.Label(left_box, bg="#181825", text="Загрузите файл для анализа", fg="#6c7086", font=("Segoe UI", 12))
        self.lbl_orig.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        right_box = tk.LabelFrame(
            canvas_frame, text=" Результат сегментации (Открытая вода) ", bg="#1e1e2e", fg="#89b4fa",
            font=("Segoe UI", 10, "bold"), bd=1, relief=tk.GROOVE
            )
        right_box.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(8, 0))
        self.lbl_pred = tk.Label(right_box, bg="#181825", text="Здесь появится маска воды", fg="#6c7086", font=("Segoe UI", 12))
        self.lbl_pred.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Нижняя строка состояния и статистики
        self.status_bar = tk.Label(
            self.root, text="Инициализация модели...", bg="#2a2a3c", fg="#a6adc8",
            font=("Segoe UI", 10), anchor=tk.W, padx=15, pady=6
        )
        self.status_bar.pack(fill=tk.X, side=tk.BOTTOM)

    def _load_model(self):
        if not os.path.exists(self.model_path) or not os.path.exists(self.stats_path):
            messagebox.showerror(
                "Файлы модели не найдены",
                f"Не найдены {self.model_path} или {self.stats_path}.\nСначала запустите train.py!"
            )
            self.status_bar.config(text="Ошибка: веса модели не найдены.")
            return

        with open(self.stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)

        self.in_channels = stats["in_channels"]
        self.means = np.array(stats["means"], dtype=np.float32)[:, None, None]
        self.stds = np.array(stats["stds"], dtype=np.float32)[:, None, None]

        self.model = smp.Unet(
            encoder_name=self.encoder,
            encoder_weights=None,
            in_channels=self.in_channels,
            classes=1
        ).to(self.device)
        self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        self.model.eval()

        self.status_bar.config(
            text=f"Модель готова к работе | Устройство: {self.device.upper()} | Ожидаемое число каналов: {self.in_channels}"
        )

    def _make_rgb_preview(self, image_chw):
        """Создаёт красивое RGB-изображение для отображения в окне из многоканального массива."""
        c = image_chw.shape[0]
        if c >= 3:
            # В Sentinel-2 порядок обычно B02(Blue), B03(Green), B04(Red)
            rgb = np.stack([image_chw[2], image_chw[1], image_chw[0]], axis=-1)
        else:
            rgb = np.repeat(image_chw[0][..., None], 3, axis=-1)

        p2, p98 = np.percentile(rgb, (2, 98))
        rgb_norm = np.clip((rgb - p2) / (p98 - p2 + 1e-6), 0, 1)
        return Image.fromarray((rgb_norm * 255).astype(np.uint8))

    def load_image(self):
        if self.model is None:
            return

        file_path = filedialog.askopenfilename(
            title="Выберите спутниковый снимок или изображение",
            filetypes=[
                ("Все поддерживаемые", "*.tif *.tiff *.png *.jpg *.jpeg"),
                ("GeoTIFF снимки", "*.tif *.tiff"),
                ("Изображения PNG/JPG", "*.png *.jpg *.jpeg")
            ]
        )
        if not file_path:
            return

        self.current_filepath = file_path
        self.status_bar.config(text=f"Обработка файла: {os.path.basename(file_path)}...")
        self.root.update_idletasks()

        try:
            ext = os.path.splitext(file_path)[1].lower()
            if ext in [".tif", ".tiff"]:
                with rasterio.open(file_path) as src:
                    self.current_profile = src.profile.copy()
                    raw_img = np.nan_to_num(src.read().astype(np.float32), nan=0.0)
                self.current_rgb_pil = self._make_rgb_preview(raw_img)
            else:
                self.current_profile = None
                pil_img = Image.open(file_path).convert("RGB")
                self.current_rgb_pil = pil_img
                # Переводим RGB в (3, H, W)
                arr_hwc = np.array(pil_img, dtype=np.float32)
                raw_img = np.transpose(arr_hwc, (2, 0, 1))
                # Меняем порядок каналов на B, G, R как в Sentinel-2
                raw_img = raw_img[::-1, :, :]

            # Приводим число каналов к тому, на котором обучалась модель (например, 6)
            c, h, w = raw_img.shape
            if c < self.in_channels:
                pad_channels = np.zeros((self.in_channels - c, h, w), dtype=np.float32)
                input_img = np.concatenate([raw_img, pad_channels], axis=0)
            elif c > self.in_channels:
                input_img = raw_img[:self.in_channels]
            else:
                input_img = raw_img

            # Нормализация
            if ext in [".tif", ".tiff"]:
                norm_img = (input_img - self.means) / (self.stds + 1e-6)
            else:
                # Для обычных 8-битных картинок [0..255] приводим к Z-score без завышения масштаба
                norm_img = (input_img - input_img.mean(axis=(1, 2), keepdims=True)) / (
                    input_img.std(axis=(1, 2), keepdims=True) + 1e-6
                )

            # Дополняем размер до кратности 32 (для снимков ЛЮБОГО размера)
            pad_h = (32 - h % 32) % 32
            pad_w = (32 - w % 32) % 32
            padded_img = np.pad(norm_img, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")

            tensor_img = torch.tensor(padded_img[None, ...], dtype=torch.float32).to(self.device)
            with torch.no_grad():
                logits = self.model(tensor_img)
                probs = torch.sigmoid(logits).squeeze().cpu().numpy()[:h, :w]

            self.current_probs = probs
            self.btn_save_png.config(state=tk.NORMAL)
            self.btn_save_tif.config(state=tk.NORMAL if self.current_profile is not None else tk.DISABLED)

            self.update_display()

        except Exception as e:
            messagebox.showerror("Ошибка при обработке", str(e))
            self.status_bar.config(text="Ошибка при обработке изображения.")

    def on_threshold_change(self, _=None):
        val = self.thresh_var.get()
        self.thresh_label.config(text=f"{val:.2f}")
        if self.current_probs is not None:
            self.update_display()

    def update_display(self):
        if self.current_probs is None or self.current_rgb_pil is None:
            return

        thresh = self.thresh_var.get()
        self.current_pred_mask = (self.current_probs >= thresh).astype(np.uint8)

        # Расчёт статистики
        h, w = self.current_pred_mask.shape
        water_px = int(self.current_pred_mask.sum())
        total_px = h * w
        water_pct = (water_px / total_px) * 100.0
        # Для Sentinel-2 (1 пиксель = 10x10 м = 100 м² = 0.01 га)
        area_ha = water_px * 0.01

        fname = os.path.basename(self.current_filepath)
        self.status_bar.config(
            text=f"Файл: {fname} ({w}×{h} px) | Найдено воды: {water_px:,} px ({water_pct:.2f}%) | "
                 f"Оценка площади (при 10м/px): {area_ha:.2f} га"
        )

        # Формируем картинку результата (чистая маска или наложение голубым цветом)
        if self.overlay_var.get():
            base = np.array(self.current_rgb_pil, dtype=np.float32)
            blue_tint = np.zeros_like(base)
            blue_tint[..., 0] = 0     # R
            blue_tint[..., 1] = 170   # G
            blue_tint[..., 2] = 255   # B

            mask_3d = self.current_pred_mask[..., None].astype(np.float32)
            blended = base * (1.0 - 0.55 * mask_3d) + blue_tint * (0.55 * mask_3d)
            res_pil = Image.fromarray(blended.astype(np.uint8))
        else:
            res_pil = Image.fromarray((self.current_pred_mask * 255).astype(np.uint8))

        # Масштабируем под размер окна с сохранением пропорций
        box_w = max(self.lbl_orig.winfo_width() - 10, 450)
        box_h = max(self.lbl_orig.winfo_height() - 10, 450)

        orig_resized = self._resize_keep_aspect(self.current_rgb_pil, box_w, box_h)
        res_resized = self._resize_keep_aspect(res_pil, box_w, box_h)

        self.tk_orig = ImageTk.PhotoImage(orig_resized)
        self.tk_res = ImageTk.PhotoImage(res_resized)

        self.lbl_orig.config(image=self.tk_orig, text="")
        self.lbl_pred.config(image=self.tk_res, text="")

    @staticmethod
    def _resize_keep_aspect(pil_img, max_w, max_h):
        w, h = pil_img.size
        scale = min(max_w / w, max_h / h)
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        return pil_img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    def save_mask_png(self):
        if self.current_pred_mask is None:
            return
        save_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            initialfile=f"mask_{os.path.splitext(os.path.basename(self.current_filepath))[0]}.png",
            filetypes=[("PNG изображение", "*.png")]
        )
        if save_path:
            Image.fromarray((self.current_pred_mask * 255).astype(np.uint8)).save(save_path)
            messagebox.showinfo("Сохранено", f"Маска успешно сохранена в PNG:\n{save_path}")

    def save_mask_tif(self):
        if self.current_pred_mask is None or self.current_profile is None:
            return
        save_path = filedialog.asksaveasfilename(
            defaultextension=".tif",
            initialfile=f"mask_{os.path.splitext(os.path.basename(self.current_filepath))[0]}.tif",
            filetypes=[("GeoTIFF растр", "*.tif")]
        )
        if save_path:
            profile = self.current_profile.copy()
            profile.update


if __name__ == "__main__":
    root = tk.Tk()
    app = WaterSegmentationApp(root)
    root.mainloop()