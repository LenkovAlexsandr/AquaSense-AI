import os
import glob
import rasterio

def stack_tiffs():
    input_dir = 'input'
    output_dir = 'output'
    output_filename = 'Sentinel-2.tiff'

    # Создаем папку output, если её нет
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, output_filename)

    # Ищем все .tiff файлы в папке input и сортируем их
    # Сортировка важна, чтобы каналы шли в правильном порядке (B02, B03, B04...)
    tif_files = sorted(glob.glob(os.path.join(input_dir, '*.tiff')))

    if not tif_files:
        print(f"В папке '{input_dir}' не найдено файлов .tiff")
        return

    print(f"Найдено файлов для объединения: {len(tif_files)}")

    # Открываем первый файл, чтобы взять базовые метаданные (размер, проекция, тип данных)
    with rasterio.open(tif_files[0]) as src:
        meta = src.meta
        width = src.width
        height = src.height
        dtype = src.dtypes[0] 

    # Обновляем метаданные для итогового многоканального файла
    meta.update({
        "driver": "GTiff",
        "count": len(tif_files), # Количество слоев (каналов)
        "dtype": dtype,
        "compress": "deflate" # Сжатие без потерь (уменьшит размер файла)
    })

    # Создаем итоговый файл и записываем в него данные
    with rasterio.open(output_path, "w", **meta) as dest:
        for i, tif_path in enumerate(tif_files, start=1):
            with rasterio.open(tif_path) as src:
                # ВАЖНАЯ ПРОВЕРКА: размеры всех файлов должны совпадать
                if src.width != width or src.height != height:
                    print(f"\nОШИБКА: Размеры файла {os.path.basename(tif_path)} ({src.width}x{src.height}) "
                          f"не совпадают с первым файлом ({width}x{height}).")
                    print("Скорее всего, у вас каналы с разным пространственным разрешением.")
                    return

                # Читаем данные из текущего файла и пишем их в нужный слой итогового
                dest.write(src.read(1), i)
                print(f"Успешно добавлен слой {i}: {os.path.basename(tif_path)}")

    print(f"\nГотово! Файл сохранен: {output_path}")

if __name__ == "__main__":
    stack_tiffs()