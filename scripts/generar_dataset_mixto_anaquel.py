"""
Generador Automatizado de Escenas Densas Mixtas (Fresco + Podrido) para Reentrenamiento / Fine-Tuning.
Resuelve el problema estructural detectado en `Fresh and Rottten Vegetable.v10-yolov8.yolov11`:
- El dataset original tiene 58.8% de imágenes con 1 solo objeto y 0.0% de imágenes que mezclen
  frutas/verduras Frescas y Podridas en la misma fotografía.
- Este script extrae recortes reales de objetos Frescos (`classes 0..4`) y Podridos (`classes 5..9`)
  del propio dataset y compone nuevas imágenes sintéticas de anaqueles/cajas densas (de 6 a 16 objetos por imagen)
  donde coexisten productos frescos con productos podridos infiltrados, generando sus etiquetas `.txt` en formato YOLO
  exacto y agregándolas a `train/images` y `train/labels` (con prefijo `synth_mixed_`).
"""

import os
import glob
import random
from typing import List, Tuple, Dict
import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(ROOT_DIR, "Fresh and Rottten Vegetable.v10-yolov8.yolov11")


def extract_crop_bank(split: str = "train", max_per_class: int = 120) -> Dict[int, List[np.ndarray]]:
    """Extrae un banco de recortes reales por cada una de las 10 clases desde las imágenes de un solo objeto."""
    img_dir = os.path.join(DATASET_DIR, split, "images")
    lbl_dir = os.path.join(DATASET_DIR, split, "labels")
    bank: Dict[int, List[np.ndarray]] = {i: [] for i in range(10)}

    label_files = glob.glob(os.path.join(lbl_dir, "*.txt"))
    random.shuffle(label_files)

    for lf in label_files:
        if os.path.basename(lf).startswith("synth_mixed_"):
            continue
        if all(len(bank[c]) >= max_per_class for c in range(10)):
            break

        with open(lf, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]

        # Preferimos imágenes limpias de 1 a 3 objetos para que los recortes no estén ocluidos
        if not (1 <= len(lines) <= 3):
            continue

        base_name = os.path.splitext(os.path.basename(lf))[0]
        img_path = None
        for ext in (".jpg", ".jpeg", ".png"):
            candidate = os.path.join(img_dir, base_name + ext)
            if os.path.exists(candidate):
                img_path = candidate
                break
        if not img_path:
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue
        h_img, w_img = img.shape[:2]

        for line in lines:
            parts = line.split()
            if len(parts) < 5:
                continue
            cid = int(parts[0])
            if len(bank[cid]) >= max_per_class:
                continue
            xc, yc, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            x1 = max(0, int((xc - bw / 2.0) * w_img))
            y1 = max(0, int((yc - bh / 2.0) * h_img))
            x2 = min(w_img, int((xc + bw / 2.0) * w_img))
            y2 = min(h_img, int((yc + bh / 2.0) * h_img))
            if (x2 - x1) >= 40 and (y2 - y1) >= 40:
                bank[cid].append(img[y1:y2, x1:x2].copy())

    return bank


def compose_dense_mixed_scene(
    bank: Dict[int, List[np.ndarray]],
    canvas_size: int = 640,
    min_objects: int = 6,
    max_objects: int = 14,
) -> Tuple[np.ndarray, List[str]]:
    """
    Crea un lienzo de 640x640 con textura de caja/anaquel y coloca una cuadrícula orgánica
    de entre 6 y 14 frutas/verduras mezclando obligatoriamente ejemplares Frescos y Podridos
    (tanto de la misma especie como multi-especie).
    """
    # Fondo tipo madera/anaquel con variación de iluminación
    bg_color = np.array([random.randint(145, 210), random.randint(165, 220), random.randint(180, 235)], dtype=np.uint8)
    canvas = np.full((canvas_size, canvas_size, 3), bg_color, dtype=np.uint8)
    noise = np.random.randint(-12, 12, (canvas_size, canvas_size, 3), dtype=np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Elegir si la escena es de un solo tipo de verdura (ej. caja de zanahorias frescas + zanahorias podridas)
    # o anaquel mixto (tomates, pepinos, papas, pimientos, zanahorias)
    same_produce_mode = random.random() < 0.65
    produce_idx = random.randint(0, 4)  # 0:Carrot, 1:Cucumber, 2:Pepper, 3:Potato, 4:Tomato

    grid_cols = random.choice([3, 4])
    grid_rows = random.choice([2, 3, 4])
    cell_w = canvas_size // grid_cols
    cell_h = canvas_size // grid_rows

    cells = [(r, c) for r in range(grid_rows) for c in range(grid_cols)]
    random.shuffle(cells)
    num_objs = min(len(cells), random.randint(min_objects, max_objects))
    selected_cells = cells[:num_objs]

    yolo_labels: List[str] = []

    for idx, (r, c) in enumerate(selected_cells):
        # Garantizar que al menos el 30%-50% sean podridas y el resto frescas en la misma imagen
        is_rotten = (idx % 3 == 0) or (random.random() < 0.35)
        if same_produce_mode:
            cid = (produce_idx + 5) if is_rotten else produce_idx
        else:
            p_i = random.randint(0, 4)
            cid = (p_i + 5) if is_rotten else p_i

        if not bank[cid]:
            continue
        crop = random.choice(bank[cid]).copy()

        # Aumentación geométrica ligera (flip horizontal/vertical)
        if random.random() < 0.5:
            crop = cv2.flip(crop, 1)
        if random.random() < 0.3:
            crop = cv2.flip(crop, 0)

        # Escalar recorte para caber en la celda con un ligero jitter natural
        target_w = random.randint(int(cell_w * 0.68), int(cell_w * 0.94))
        target_h = random.randint(int(cell_h * 0.68), int(cell_h * 0.94))
        resized = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA)

        max_dx = max(1, cell_w - target_w)
        max_dy = max(1, cell_h - target_h)
        x1 = c * cell_w + random.randint(0, max_dx)
        y1 = r * cell_h + random.randint(0, max_dy)
        x2 = min(canvas_size, x1 + target_w)
        y2 = min(canvas_size, y1 + target_h)

        # Suavizado de bordes (alpha blending elíptico suave) para evitar artefactos de borde rectangular duro
        rh, rw = y2 - y1, x2 - x1
        patch = resized[:rh, :rw]
        mask = np.zeros((rh, rw), dtype=np.float32)
        cv2.ellipse(mask, (rw // 2, rh // 2), (int(rw * 0.48), int(rh * 0.48)), 0, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (11, 11), 4)[..., None]
        # Mantener al menos 85% en el interior y fundir el 15% del borde exterior
        mask = np.clip(mask + 0.35, 0.0, 1.0)

        roi_bg = canvas[y1:y2, x1:x2].astype(np.float32)
        blended = (patch.astype(np.float32) * mask + roi_bg * (1.0 - mask)).astype(np.uint8)
        canvas[y1:y2, x1:x2] = blended

        # Calcular coordenadas normalizadas YOLO: class_id xc yc w h
        xc_norm = ((x1 + x2) / 2.0) / canvas_size
        yc_norm = ((y1 + y2) / 2.0) / canvas_size
        w_norm = (x2 - x1) / float(canvas_size)
        h_norm = (y2 - y1) / float(canvas_size)
        yolo_labels.append(f"{cid} {xc_norm:.6f} {yc_norm:.6f} {w_norm:.6f} {h_norm:.6f}")

    return canvas, yolo_labels


def generate_mixed_dataset(num_train: int = 800, num_valid: int = 120):
    if not os.path.exists(DATASET_DIR):
        raise FileNotFoundError(f"No se encontró la carpeta del dataset en: {DATASET_DIR}")

    print("[1/3] Extrayendo banco de recortes reales de las 10 clases (Fresh & Rotten)...")
    bank = extract_crop_bank("train", max_per_class=100)
    for cid, items in bank.items():
        print(f"  - Clase {cid}: {len(items)} recortes extraídos")

    for split, count in [("train", num_train), ("valid", num_valid)]:
        img_out_dir = os.path.join(DATASET_DIR, split, "images")
        lbl_out_dir = os.path.join(DATASET_DIR, split, "labels")
        print(f"[2/3] Generando {count} escenas densas mixtas (Fresco + Podrido) en '{split}'...")
        for i in range(1, count + 1):
            scene, labels = compose_dense_mixed_scene(bank)
            fname = f"synth_mixed_{i:04d}"
            cv2.imwrite(os.path.join(img_out_dir, fname + ".jpg"), scene, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            with open(os.path.join(lbl_out_dir, fname + ".txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(labels) + "\n")

    print(f"[3/3] ¡Listo! Se agregaron {num_train} imágenes mixtas a train y {num_valid} a valid.")


if __name__ == "__main__":
    generate_mixed_dataset(num_train=600, num_valid=100)
