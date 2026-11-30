"""
API Principal Esencial MVP v1.0 (FreshGuard Vision AI).
Cumple de forma limpia y directa con los requisitos del Tercer Parcial:
- Autenticación obligatoria por API Key (`X-API-Key` desde variable de entorno `FRESHGUARD_API_KEY`, Req. 8).
- Pipeline MLOps con versionado, compuerta de aceptación y monitoreo de deriva (`/api/v1/mlops/status`, Req. 2 y 5).
- FinOps operativo con costo diario/mensual por componente y alerta de presupuesto (`/api/v1/finops`, Req. 6).
- Medidor de uso facturable para 2 clientes con conciliación (`/api/v1/billing/reconcile/all`, Req. 7).
- Historial diario con reseteo automático por fecha (`/api/v1/history`).
"""

import os
import uuid
from datetime import datetime
from typing import List, Optional
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query, Header, Depends
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.database import init_db, get_connection, record_inspection, reset_history, log_system_error
from app.privacy import pseudonymize_identifier, anonymize_image_in_origin
from app.finops import FinOpsTracker, build_component_cost_breakdown
from app.detector import ProduceDetector, CLASS_NAMES
from app.billing import generate_monthly_statement, reconcile_two_clients
from app.mlops import get_mlops_status

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# La API Key se lee de variable de entorno (sin credenciales reales hardcodeadas en el repositorio, Req. 8).
# Para pruebas locales si no se define variable de entorno, acepta 'fg-token-demo-v1'.
EXPECTED_API_KEY = os.environ.get("FRESHGUARD_API_KEY", "fg-token-demo-v1")

app = FastAPI(
    title="FreshGuard Vision AI — MVP v1.0",
    description="MVP Operativo: YOLOv11n Fine-Tuned, MLOps Pipeline, Auth API Key, FinOps y Conciliación Facturable.",
    version="1.0.0",
)

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.on_event("startup")
def on_startup() -> None:
    init_db()


def verify_api_key(x_api_key: Optional[str] = Header(default=None)) -> str:
    """Verifica el token de acceso a la API (Requisito 8: Prueba de acceso no autorizado HTTP 401)."""
    if not x_api_key or x_api_key != EXPECTED_API_KEY:
        log_system_error("AUTH_401", f"Intento de acceso no autorizado con X-API-Key='{x_api_key}'")
        raise HTTPException(
            status_code=401,
            detail="Acceso no autorizado (HTTP 401): Header 'X-API-Key' inválido o ausente.",
        )
    return x_api_key


def _validate_and_decode_image(filename: str, raw_bytes: bytes) -> np.ndarray:
    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        log_system_error("FORMAT_422", f"Extensión inválida: {filename}")
        raise ValueError(
            f"Formato de archivo no soportado ('{ext}'). Usa una imagen: {sorted(ALLOWED_EXTENSIONS)}"
        )
    if not raw_bytes or len(raw_bytes) < 32:
        log_system_error("FORMAT_422", f"Archivo vacío: {filename}")
        raise ValueError("El archivo está vacío o incompleto.")

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        log_system_error("FORMAT_422", f"Binario corrupto: {filename}")
        raise ValueError("Imagen inválida o corrupta: no se pudo decodificar.")
    return img


@app.get("/", response_class=HTMLResponse)
def serve_dashboard():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>FreshGuard Vision AI MVP v1.0</h1>")


@app.get("/api/v1/health")
def health_check():
    mlops = get_mlops_status()
    return {
        "status": "ok",
        "version": "v1.0",
        "model": mlops["active_model_version"],
        "weights_sha256": mlops["active_weights_sha256"],
        "classes": CLASS_NAMES,
    }


@app.get("/api/v1/mlops/status")
def mlops_pipeline_status():
    """Estado del Pipeline MLOps: versionado, compuerta de aceptación y monitoreo de deriva (Req. 2 y 5)."""
    return get_mlops_status()


@app.post("/api/v1/reset")
def clear_database_history(_: str = Depends(verify_api_key)):
    reset_history()
    return {"status": "ok", "message": "Historial reiniciado a 0."}


@app.post("/api/v1/infer")
async def infer_single_image(
    file: UploadFile = File(...),
    store_id: str = Form("store-01"),
    camera_id: str = Form("cam-01"),
    conf_threshold: float = Form(0.25),
    _: str = Depends(verify_api_key),
):
    req_uuid = str(uuid.uuid4())
    camera_hash = pseudonymize_identifier(camera_id)
    tracker = FinOpsTracker(store_id=store_id, environment="prod", service="edge-inference")
    tracker.start()

    raw_bytes = await file.read()
    filename = file.filename or "captura.jpg"

    try:
        img_bgr = _validate_and_decode_image(filename, raw_bytes)
    except ValueError as err:
        raise HTTPException(
            status_code=422,
            detail={"status": "error", "filename": filename, "error": str(err)},
        )

    # 1. Anonimización en origen LFPDPPP (YuNet ONNX)
    anon_bgr, faces_blurred, face_boxes = anonymize_image_in_origin(img_bgr)

    # 2. Inferencia con YOLOv11n Fine-Tuned (`best.pt` v1.0)
    detector = ProduceDetector()
    detections, annotated_b64, has_rotten, status_msg = detector.predict_image(
        anon_bgr, conf_threshold=conf_threshold
    )

    # 3. Medición FinOps
    finops_data = tracker.stop(compute_device="Edge-CPU (YOLOv11n v1.0)")

    # 4. Guardar en Base de Datos
    insp_id = record_inspection(
        request_uuid=req_uuid,
        store_id=store_id,
        camera_hash=camera_hash,
        filename=filename,
        faces_blurred=faces_blurred,
        detections_list=detections,
        latency_ms=finops_data["processing_time_ms"],
        finops_data=finops_data,
    )

    fresh_cnt = sum(1 for d in detections if d["condition_state"] == "Fresh")
    rotten_cnt = sum(1 for d in detections if d["condition_state"] == "Rotten")

    return {
        "status": "success",
        "inspection_id": insp_id,
        "store_id": store_id,
        "privacy_lfpdppp": {
            "camera_id_pseudonymized": camera_hash,
            "faces_detected_and_blurred": faces_blurred,
            "face_boxes": face_boxes,
            "exif_metadata_stripped": True,
        },
        "summary": {
            "total_detected": len(detections),
            "fresh_in_frame": fresh_cnt,
            "rotten_count": rotten_cnt,
            "has_rotten": has_rotten,
            "status_message": status_msg,
        },
        "detections": detections,
        "finops": finops_data,
        "annotated_image_b64": annotated_b64,
    }


@app.post("/api/v1/infer/batch")
async def infer_batch_images(
    files: List[UploadFile] = File(...),
    store_id: str = Form("store-01"),
    camera_id: str = Form("cam-lote-01"),
    conf_threshold: float = Form(0.25),
    _: str = Depends(verify_api_key),
):
    camera_hash = pseudonymize_identifier(camera_id)
    detector = ProduceDetector()
    batch_results = []
    valid_count = 0
    invalid_count = 0

    for upload in files:
        req_uuid = str(uuid.uuid4())
        tracker = FinOpsTracker(store_id=store_id, environment="prod", service="edge-inference-batch")
        tracker.start()
        raw_bytes = await upload.read()
        fname = upload.filename or "archivo"

        try:
            img_bgr = _validate_and_decode_image(fname, raw_bytes)
            anon_bgr, faces_blurred, _ = anonymize_image_in_origin(img_bgr)
            detections, _, _, _ = detector.predict_image(anon_bgr, conf_threshold=conf_threshold)
            finops_data = tracker.stop(compute_device="Edge-CPU (YOLOv11n v1.0)")
            insp_id = record_inspection(
                request_uuid=req_uuid,
                store_id=store_id,
                camera_hash=camera_hash,
                filename=fname,
                faces_blurred=faces_blurred,
                detections_list=detections,
                latency_ms=finops_data["processing_time_ms"],
                finops_data=finops_data,
            )
            valid_count += 1
            batch_results.append({
                "filename": fname,
                "is_valid": True,
                "inspection_id": insp_id,
                "rotten_count": sum(1 for d in detections if d["condition_state"] == "Rotten"),
                "latency_ms": finops_data["processing_time_ms"],
            })
        except ValueError as err:
            invalid_count += 1
            batch_results.append({
                "filename": fname,
                "is_valid": False,
                "error": str(err),
            })

    return {
        "status": "batch_completed",
        "store_id": store_id,
        "total_files_received": len(files),
        "valid_processed": valid_count,
        "invalid_rejected": invalid_count,
        "results": batch_results,
    }


@app.get("/api/v1/history")
def get_detection_history(
    store_id: Optional[str] = Query(None),
    only_today: bool = Query(True),
    limit: int = Query(50, ge=1, le=500),
):
    conn = get_connection()
    cur = conn.cursor()
    today_str = datetime.now().strftime("%Y-%m-%d")

    date_filter = "WHERE date(created_at) = ?" if only_today else ""
    params_base = [today_str] if only_today else []

    cur.execute(
        """
        SELECT
            COUNT(*) AS today_inspections,
            COALESCE(SUM(rotten_count), 0) AS today_rotten_detected,
            COALESCE(SUM(faces_blurred), 0) AS today_faces_blurred,
            COALESCE(AVG(latency_ms), 0.0) AS today_avg_latency_ms
        FROM inspections
        WHERE date(created_at) = ?
        """,
        (today_str,),
    )
    daily_kpis = dict(cur.fetchone())
    daily_kpis["current_date"] = today_str

    # Conteo de errores hoy (para el Tablero de Administración, Req. 5)
    cur.execute(
        "SELECT COUNT(*) AS today_errors FROM system_errors WHERE date(created_at) = ?",
        (today_str,),
    )
    daily_kpis["today_errors"] = int(cur.fetchone()["today_errors"] or 0)

    if store_id:
        cur.execute(
            f"""
            SELECT detection_id, inspection_id, store_id, class_name,
                   produce_type, condition_state, confidence, created_at
            FROM detections
            WHERE condition_state = 'Rotten'
              AND store_id = ?
              {"AND date(created_at) = ?" if only_today else ""}
            ORDER BY detection_id DESC
            LIMIT ?
            """,
            ([store_id, today_str, limit] if only_today else [store_id, limit]),
        )
    else:
        cur.execute(
            f"""
            SELECT detection_id, inspection_id, store_id, class_name,
                   produce_type, condition_state, confidence, created_at
            FROM detections
            WHERE condition_state = 'Rotten'
              {"AND date(created_at) = ?" if only_today else ""}
            ORDER BY detection_id DESC
            LIMIT ?
            """,
            ([today_str, limit] if only_today else [limit]),
        )
    rotten_detections = [dict(r) for r in cur.fetchall()]

    cur.execute(
        f"""
        SELECT inspection_id, store_id, camera_hash, filename,
               faces_blurred, rotten_count, fresh_in_frame, latency_ms, created_at
        FROM inspections
        {date_filter}
        ORDER BY inspection_id DESC
        LIMIT ?
        """,
        [*params_base, limit],
    )
    inspections = [dict(r) for r in cur.fetchall()]
    conn.close()

    return {
        "daily_kpis": daily_kpis,
        "rotten_detections": rotten_detections,
        "recent_inspections": inspections,
    }


@app.get("/api/v1/finops")
def get_finops_telemetry(limit: int = Query(50, ge=1, le=200)):
    conn = get_connection()
    cur = conn.cursor()
    today_str = datetime.now().strftime("%Y-%m-%d")

    cur.execute(
        """
        SELECT * FROM finops_logs
        WHERE date(created_at) = ?
        ORDER BY finops_id DESC
        LIMIT ?
        """,
        (today_str, limit),
    )
    logs = [dict(r) for r in cur.fetchall()]

    cur.execute(
        """
        SELECT
            COUNT(*) AS measured_requests,
            COALESCE(AVG(processing_time_ms), 0.0) AS avg_processing_ms,
            COALESCE(AVG(total_unit_cost_mxn), 0.000153) AS avg_total_unit_cost_mxn
        FROM finops_logs
        WHERE date(created_at) = ?
        """,
        (today_str,),
    )
    summary = dict(cur.fetchone())
    conn.close()

    measured_cost = float(summary["avg_total_unit_cost_mxn"] or 0.000153)
    component_breakdown = build_component_cost_breakdown(measured_cost)

    return {
        "finops_summary": {
            **summary,
            "measured_unit_cost_mxn": round(measured_cost, 8),
        },
        "component_breakdown": component_breakdown,
        "logs": logs,
    }


@app.get("/api/v1/billing/reconcile/all")
def get_two_clients_reconciliation(period: str = Query("")):
    """Devuelve los 2 estados de cuenta (`store-01` y `store-02`) y su conciliación (Requisito 7)."""
    return reconcile_two_clients(period=period)


@app.get("/api/v1/billing/{store_id}")
def get_store_billing_statement(store_id: str, period: str = Query("")):
    try:
        return generate_monthly_statement(store_id=store_id, billing_period=period)
    except ValueError as err:
        raise HTTPException(status_code=404, detail=str(err))
