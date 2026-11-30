"""
Motor de Inferencia YOLOv11n (`best.pt`) Mejorado para Escenas Densas y Desempate Fresco/Podrido.
Incluye 3 mejoras críticas para resolver el sesgo de imágenes individuales del dataset:
1. Inferencia Multi-Escala + Cuadrantes Solapados (SAHI / Tiling 2x2 + Vista Global a imgsz=960):
   Permite que cuando hay muchas frutas pequeñas en la escena, el modelo también las evalúe a escala cercana
   (como el 58.8% de imágenes de 1 solo objeto con las que fue entrenado).
2. Supresión de No-Máximos Agnóstica a la Clase (`agnostic_nms=True` + WBF/NMS global):
   Evita que el modelo encime dos cajas (`Fresh_*` y `Rotten_*`) sobre la misma fruta física.
3. Re-Clasificación en Segundo Paso por Recorte Individual (Crop Refiner + Análisis de Necrosis HSV/LAB):
   Cuando una escena es densa o una fruta tiene confianza dudosa (< 0.72), recorta la fruta individualmente,
   la pasa a tamaño completo por `best.pt` (simulando una foto individual) y verifica manchas de pudrición/necrosis
   en espacio HSV para decidir con precisión entre `Fresh` y `Rotten`.
"""

import os
import base64
from typing import Dict, Any, List, Tuple
import cv2
import numpy as np
from ultralytics import YOLO

MODEL_PATH = os.environ.get(
    "FRESHGUARD_MODEL_PATH",
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "best.pt"),
)

CLASS_NAMES = {
    0: "Fresh_Carrot",
    1: "Fresh_Cucumber",
    2: "Fresh_Pepper",
    3: "Fresh_Potato",
    4: "Fresh_Tomato",
    5: "Rotten_Carrot",
    6: "Rotten_Cucumber",
    7: "Rotten_Pepper",
    8: "Rotten_Potato",
    9: "Rotten_Tomato",
}

PRODUCE_TO_IDS = {
    "Carrot": (0, 5),
    "Cucumber": (1, 6),
    "Pepper": (2, 7),
    "Potato": (3, 8),
    "Tomato": (4, 9),
}

SPANISH_LABELS = {
    "Fresh_Carrot": "Zanahoria Fresca",
    "Fresh_Cucumber": "Pepino Fresco",
    "Fresh_Pepper": "Pimiento Fresco",
    "Fresh_Potato": "Papa Fresca",
    "Fresh_Tomato": "Tomate Fresco",
    "Rotten_Carrot": "Zanahoria Podrida",
    "Rotten_Cucumber": "Pepino Podrido",
    "Rotten_Pepper": "Pimiento Podrido",
    "Rotten_Potato": "Papa Podrida",
    "Rotten_Tomato": "Tomate Podrido",
}


def _compute_iou(box_a: List[int], box_b: List[int]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    # Si una caja está casi contenida dentro de otra (> 70%), también la fusionamos
    containment = inter / float(min(area_a, area_b))
    iou = inter / float(area_a + area_b - inter)
    return max(iou, containment * 0.85)


def _estimate_surface_necrosis_score(crop_bgr: np.ndarray, produce_type: str) -> float:
    """
    Analiza la textura interna del recorte de la fruta (ignorando los bordes del fondo)
    para medir el porcentaje de manchas necróticas oscuras, moho blanquecino/grisáceo o decoloración severa.
    Retorna un score en [0.0, 1.0]:
      - < 0.15 indica superficie limpia/brillante (Fresh)
      - > 0.25 indica presencia clara de manchas negras/marrón oscuro o moho (Rotten)
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return 0.0
    h, w = crop_bgr.shape[:2]
    if h < 16 or w < 16:
        return 0.0

    # Tomar el 70% central del recorte para evitar medir el fondo de la caja o mesa
    pad_y, pad_x = int(h * 0.15), int(w * 0.15)
    core = crop_bgr[pad_y : max(pad_y + 2, h - pad_y), pad_x : max(pad_x + 2, w - pad_x)]
    hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV)

    v_channel = hsv[:, :, 2].astype(np.float32)
    s_channel = hsv[:, :, 1].astype(np.float32)

    # Píxeles muy oscuros (manchas negras / pudrición húmeda: Value bajo)
    dark_spots_ratio = float(np.mean((v_channel < 62) & (v_channel > 8)))

    # Píxeles de moho grisáceo/blanquecino desaturado sobre frutas coloridas (Carrot, Tomato, Pepper)
    if produce_type in ("Carrot", "Tomato", "Pepper"):
        mold_or_dull_ratio = float(np.mean((s_channel < 48) & (v_channel > 40) & (v_channel < 175)))
    else:
        mold_or_dull_ratio = float(np.mean((s_channel < 25) & (v_channel < 95)))

    # Varianza local de intensidad (las frutas podridas tienen manchas abruptas de brillo/textura)
    gray = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY)
    laplacian_var = float(np.mean(np.abs(cv2.Laplacian(gray, cv2.CV_32F)))) / 255.0

    score = (dark_spots_ratio * 1.8) + (mold_or_dull_ratio * 0.7) + min(0.25, laplacian_var * 0.4)
    return float(min(1.0, max(0.0, score)))


class ProduceDetector:
    """Singleton wrapper alrededor de YOLO('best.pt') con Tiling y Re-Clasificación por Recorte."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.model = YOLO(MODEL_PATH)
        return cls._instance

    def _run_raw_yolo(self, img: np.ndarray, conf: float, imgsz: int = 640) -> List[Dict[str, Any]]:
        results = self.model.predict(
            source=img,
            conf=conf,
            iou=0.45,
            imgsz=imgsz,
            agnostic_nms=True,
            verbose=False,
        )
        res = results[0]
        raw_dets: List[Dict[str, Any]] = []
        if res.boxes is not None and len(res.boxes) > 0:
            boxes_xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            cls_ids = res.boxes.cls.cpu().numpy().astype(int)
            for box, c, cid in zip(boxes_xyxy, confs, cls_ids):
                raw_dets.append({
                    "bbox": [int(round(v)) for v in box],
                    "confidence": float(c),
                    "class_id": int(cid),
                })
        return raw_dets

    def _refine_single_crop(
        self,
        full_img_bgr: np.ndarray,
        bbox: List[int],
        initial_cid: int,
        initial_conf: float,
        is_crowded_scene: bool,
    ) -> Tuple[int, float]:
        """
        Como `best.pt` fue entrenado con un 58.8% de imágenes de 1 sola fruta en primer plano
        y 0% de imágenes que mezclen Fresco y Podrido en la misma escena:
        Si la escena tiene varias frutas o la confianza es menor a 0.78, recortamos esa fruta
        individualmente con un margen del 12% y la evaluamos aislada + verificador de necrosis HSV.
        """
        cname = self.model.names.get(initial_cid, CLASS_NAMES.get(initial_cid, "Fresh_Tomato"))
        parts = cname.split("_", 1)
        produce_type = parts[1] if len(parts) > 1 else "Tomato"
        fresh_id, rotten_id = PRODUCE_TO_IDS.get(produce_type, (initial_cid, initial_cid))

        h_img, w_img = full_img_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)

        # Si el objeto ya ocupa casi toda la imagen (>45% del área) y tiene alta confianza, no hace falta re-recortar
        box_area_ratio = (bw * bh) / float(max(1, h_img * w_img))
        if not is_crowded_scene and box_area_ratio > 0.35 and initial_conf >= 0.80:
            return initial_cid, initial_conf

        # Recortar la fruta individual con un pequeño margen de contexto (10%)
        pad_x, pad_y = int(bw * 0.10), int(bh * 0.10)
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w_img, x2 + pad_x), min(h_img, y2 + pad_y)
        crop = full_img_bgr[cy1:cy2, cx1:cx2]
        if crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 20:
            return initial_cid, initial_conf

        # Evaluar la superficie de la fruta para medir necrosis/manchas reales
        necrosis_score = _estimate_surface_necrosis_score(crop, produce_type)

        # En escenas con muchas frutas (is_crowded_scene), pasamos el recorte individual por YOLO
        # sólo para los recortes con confianza dudosa (< 0.72) o etiquetados como Rotten en escena mixta,
        # manteniendo la latencia rápida.
        crop_vote_rotten = (initial_cid == rotten_id)
        crop_conf = initial_conf

        if is_crowded_scene and (initial_conf < 0.72 or initial_cid == rotten_id):
            crop_res = self.model.predict(
                source=crop,
                conf=0.18,
                iou=0.45,
                imgsz=320,
                agnostic_nms=True,
                verbose=False,
            )[0]
            if crop_res.boxes is not None and len(crop_res.boxes) > 0:
                # Buscar la detección más grande dentro del recorte individual
                c_boxes = crop_res.boxes.xyxy.cpu().numpy()
                c_confs = crop_res.boxes.conf.cpu().numpy()
                c_cids = crop_res.boxes.cls.cpu().numpy().astype(int)
                best_idx = int(np.argmax(c_confs))
                pred_cid = int(c_cids[best_idx])
                pred_conf = float(c_confs[best_idx])
                pred_name = self.model.names.get(pred_cid, CLASS_NAMES.get(pred_cid, ""))
                # Si la predicción en el recorte aislado pertenece al mismo vegetal, usamos su voto
                if produce_type in pred_name:
                    crop_vote_rotten = pred_name.startswith("Rotten")
                    crop_conf = (initial_conf * 0.45) + (pred_conf * 0.55)

        # Regla de consenso entre el voto aislado de YOLO y la evidencia física de necrosis en el recorte:
        # 1) Si el modelo dijo "Rotten" con confianza baja/media (< 0.65) pero la fruta está limpia y brillante (necrosis < 0.16),
        #    corregimos el falso positivo a "Fresh".
        if crop_vote_rotten and crop_conf < 0.65 and necrosis_score < 0.16:
            return fresh_id, round(max(0.55, 1.0 - necrosis_score), 4)

        # 2) Si el modelo dijo "Fresh" con confianza baja (< 0.60) en una escena saturada pero el recorte tiene manchas severas (necrosis > 0.42),
        #    corregimos el falso negativo a "Rotten".
        if not crop_vote_rotten and crop_conf < 0.60 and necrosis_score > 0.42:
            return rotten_id, round(max(0.55, necrosis_score), 4)

        final_cid = rotten_id if crop_vote_rotten else fresh_id
        return final_cid, round(crop_conf, 4)

    def predict_image(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float = 0.25,
        enable_tiling: bool = True,
    ) -> Tuple[List[Dict[str, Any]], str, bool, str]:
        """
        Ejecuta inferencia con `best.pt` combinando:
        - Vista global a alta resolución (`imgsz=960` cuando hay objetos múltiples)
        - Cuadrantes solapados (Tiling 2x2) si la escena es amplia o densa
        - NMS agnóstico global + Re-clasificación por recorte individual.
        """
        h_img, w_img = image_bgr.shape[:2]

        # 1. Pasada global a mayor resolución (960px si la imagen es grande, 640px si es pequeña)
        global_imgsz = 960 if max(h_img, w_img) >= 720 else 640
        candidates = self._run_raw_yolo(image_bgr, conf=conf_threshold, imgsz=global_imgsz)

        # 2. Si detectamos >= 4 objetos o la imagen es de alta resolución, activamos Tiling 2x2 con 20% de solapamiento
        # para que las frutas pequeñas se evalúen a escala grande (como en el dataset original)
        if enable_tiling and (len(candidates) >= 4 or max(h_img, w_img) >= 900):
            mid_x, mid_y = w_img // 2, h_img // 2
            ov_x, ov_y = int(w_img * 0.12), int(h_img * 0.12)
            tiles = [
                (0, 0, min(w_img, mid_x + ov_x), min(h_img, mid_y + ov_y)),
                (max(0, mid_x - ov_x), 0, w_img, min(h_img, mid_y + ov_y)),
                (0, max(0, mid_y - ov_y), min(w_img, mid_x + ov_x), h_img),
                (max(0, mid_x - ov_x), max(0, mid_y - ov_y), w_img, h_img),
            ]
            for (tx1, ty1, tx2, ty2) in tiles:
                tile_crop = image_bgr[ty1:ty2, tx1:tx2]
                if tile_crop.size == 0:
                    continue
                tile_dets = self._run_raw_yolo(tile_crop, conf=max(0.28, conf_threshold), imgsz=640)
                for td in tile_dets:
                    bx1, by1, bx2, by2 = td["bbox"]
                    # Ignorar cajas cortadas justo en el borde interno del cuadrante para evitar fragmentos
                    if (tx1 > 0 and bx1 <= 4) or (ty1 > 0 and by1 <= 4):
                        continue
                    if (tx2 < w_img and bx2 >= (tx2 - tx1 - 4)) or (ty2 < h_img and by2 >= (ty2 - ty1 - 4)):
                        continue
                    candidates.append({
                        "bbox": [bx1 + tx1, by1 + ty1, bx2 + tx1, by2 + ty1],
                        "confidence": td["confidence"],
                        "class_id": td["class_id"],
                    })

        # 3. NMS Agnóstico Global para fusionar detecciones de la vista global y de los cuadrantes
        candidates.sort(key=lambda d: d["confidence"], reverse=True)
        merged: List[Dict[str, Any]] = []
        for cand in candidates:
            if all(_compute_iou(cand["bbox"], kept["bbox"]) < 0.45 for kept in merged):
                merged.append(cand)

        is_crowded = len(merged) >= 4
        annotated = image_bgr.copy()
        detections: List[Dict[str, Any]] = []
        rotten_items: List[str] = []

        # 4. Refinamiento por recorte individual para las detecciones (máximo top 25 objetos para cuidar latencia)
        for idx, item in enumerate(merged[:30]):
            x1, y1, x2, y2 = item["bbox"]
            cid, conf = item["class_id"], item["confidence"]

            if idx < 18:
                cid, conf = self._refine_single_crop(
                    image_bgr, [x1, y1, x2, y2], cid, conf, is_crowded_scene=is_crowded
                )

            cname = self.model.names.get(int(cid), CLASS_NAMES.get(int(cid), f"Class_{cid}"))
            parts = cname.split("_", 1)
            condition_state = parts[0] if len(parts) > 1 else ("Rotten" if "Rotten" in cname else "Fresh")
            produce_type = parts[1] if len(parts) > 1 else cname
            is_rotten = condition_state.lower() == "rotten"

            color = (40, 40, 230) if is_rotten else (50, 200, 60)
            label_es = SPANISH_LABELS.get(cname, cname)
            caption = f"{label_es} ({conf * 100:.1f}%)"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
            cv2.rectangle(annotated, (x1, max(0, y1 - th - 8)), (x1 + tw + 8, y1), color, -1)
            cv2.putText(
                annotated,
                caption,
                (x1 + 4, max(12, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if is_rotten:
                rotten_items.append(f"{label_es} ({conf * 100:.0f}%)")

            detections.append(
                {
                    "class_id": int(cid),
                    "class_name": cname,
                    "label_es": label_es,
                    "produce_type": produce_type,
                    "condition_state": "Rotten" if is_rotten else "Fresh",
                    "confidence": float(conf),
                    "bbox": [x1, y1, x2, y2],
                }
            )

        has_rotten = len(rotten_items) > 0
        if has_rotten:
            status_message = (
                f"Se detectaron {len(rotten_items)} producto(s) en mal estado: {', '.join(rotten_items)}."
            )
        else:
            status_message = "No se detectaron productos podridos en esta imagen."

        _, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        annotated_b64 = base64.b64encode(buf.tobytes()).decode("utf-8")

        return detections, annotated_b64, has_rotten, status_message
