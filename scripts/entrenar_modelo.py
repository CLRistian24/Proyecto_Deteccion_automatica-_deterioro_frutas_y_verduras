"""
Script de Fine-Tuning (Ajuste Fino) sobre Escenas Densas Mixtas (Fresco + Podrido).
Parte de tu modelo `best.pt` ya entrenado (50 épocas) y lo ajusta durante 15–20 épocas
con hiperparámetros específicos para escenas con muchas frutas mezclando estados Fresco y Podrido:
- `mosaic=1.0`, `mixup=0.25`, `copy_paste=0.3`: Fuerza al modelo a ver múltiples frutas frescas y podridas juntas.
- `close_mosaic=0`: CRÍTICO. Evita que en las últimas épocas se apague el mosaico y el modelo caiga en el sesgo de "toda la foto es fresca o toda es podrida".
- `scale=0.75`: Entrena al modelo para reconocer frutas tanto grandes (primer plano) como pequeñas (en anaquel lleno).
"""

import os
from ultralytics import YOLO

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_YAML = os.path.join(
    ROOT_DIR,
    "Fresh and Rottten Vegetable.v10-yolov8.yolov11",
    "data.yaml",
)
BASE_WEIGHTS = os.path.join(ROOT_DIR, "best.pt")


def train_model(
    data_yaml: str = DEFAULT_DATA_YAML,
    weights: str = BASE_WEIGHTS,
    epochs: int = 20,
    batch: int = 32,
    imgsz: int = 640,
    device: str = "0",
):
    model = YOLO(weights)
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        optimizer="AdamW",
        lr0=0.0015,
        lrf=0.05,
        mosaic=1.0,
        mixup=0.25,
        copy_paste=0.30,
        close_mosaic=0,   # No apagar mosaic al final para mantener mezcla Fresco+Podrido
        scale=0.75,       # Mejorar detección de frutas pequeñas en escenas llenas
        cls=1.2,          # Mayor peso a la pérdida de clasificación (Fresh vs Rotten)
        amp=True,
        project="freshguard_training",
        name="yolov11n_mixed_dense_v02",
    )
    return results


if __name__ == "__main__":
    import torch
    dev = "0" if torch.cuda.is_available() else "cpu"
    print(f"Iniciando Fine-Tuning desde {BASE_WEIGHTS} en dispositivo '{dev}'...")
    print("Tip: En Google Colab con GPU T4 (device='0') estas 20 épocas toman ~7 minutos.")
    train_model(device=dev)
