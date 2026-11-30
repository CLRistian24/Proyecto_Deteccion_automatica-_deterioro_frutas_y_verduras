"""
Capa de Persistencia y Esquema de Base de Datos (MVP v1.0).
Esquema simple y alineado a las Prácticas 2.2 y 2.3 ($1,600.00 MXN/mes por tienda):
1. stores: Catálogo de sucursales (tarifa oficial $1,600.00 MXN/mes, presupuesto OPEX mensual $307.67 MXN).
2. inspections: Registro de cada inspección válida realizada en el día.
3. detections: Historial de verduras detectadas (para consultar los hallazgos de verdura podrida del día).
4. finops_logs: Registro de tiempo, memoria RAM, costo unitario y etiquetas por componente.
5. system_errors: Registro simple de errores (intentos sin API Key 401 o archivos inválidos 422) para el Tablero de Administración (Req. 5 y 8).
"""

import os
import sqlite3
import json
from datetime import datetime
from typing import Dict, Any, List, Optional

DB_PATH = os.environ.get(
    "FRESHGUARD_DB_PATH",
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "freshguard_v02.db"),
)


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    """Inicializa las tablas y asegura la tarifa oficial de $1,600.00 MXN (Práctica 2.2 y 2.3)."""
    conn = get_connection()
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS stores (
            store_id TEXT PRIMARY KEY,
            store_name TEXT NOT NULL,
            client_rfc TEXT NOT NULL,
            plan_name TEXT NOT NULL DEFAULT 'Plan SaaS Cloud-Edge ($1,600/mes)',
            monthly_base_fee_mxn REAL NOT NULL DEFAULT 1600.00,
            included_units INTEGER NOT NULL DEFAULT 50000,
            overage_rate_mxn REAL NOT NULL DEFAULT 0.02,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS inspections (
            inspection_id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_uuid TEXT NOT NULL UNIQUE,
            store_id TEXT NOT NULL,
            camera_hash TEXT NOT NULL,
            filename TEXT NOT NULL,
            faces_blurred INTEGER NOT NULL DEFAULT 0,
            rotten_count INTEGER NOT NULL DEFAULT 0,
            fresh_in_frame INTEGER NOT NULL DEFAULT 0,
            latency_ms REAL NOT NULL DEFAULT 0.0,
            created_at TEXT NOT NULL,
            FOREIGN KEY (store_id) REFERENCES stores(store_id)
        );

        CREATE TABLE IF NOT EXISTS detections (
            detection_id INTEGER PRIMARY KEY AUTOINCREMENT,
            inspection_id INTEGER NOT NULL,
            store_id TEXT NOT NULL,
            class_id INTEGER NOT NULL,
            class_name TEXT NOT NULL,
            produce_type TEXT NOT NULL,
            condition_state TEXT NOT NULL,
            confidence REAL NOT NULL,
            bbox_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (inspection_id) REFERENCES inspections(inspection_id) ON DELETE CASCADE,
            FOREIGN KEY (store_id) REFERENCES stores(store_id)
        );

        CREATE TABLE IF NOT EXISTS finops_logs (
            finops_id INTEGER PRIMARY KEY AUTOINCREMENT,
            inspection_id INTEGER NOT NULL,
            store_id TEXT NOT NULL,
            processing_time_ms REAL NOT NULL,
            cpu_time_ms REAL NOT NULL,
            memory_mb REAL NOT NULL,
            edge_energy_cost_mxn REAL NOT NULL,
            cloud_amortized_cost_mxn REAL NOT NULL,
            total_unit_cost_mxn REAL NOT NULL,
            tag_project TEXT NOT NULL DEFAULT 'vision-frutas-verdura',
            tag_environment TEXT NOT NULL DEFAULT 'prod',
            tag_cost_center TEXT NOT NULL DEFAULT 'UPIIT-IA-7',
            tag_model_version TEXT NOT NULL DEFAULT 'v1.0',
            created_at TEXT NOT NULL,
            FOREIGN KEY (inspection_id) REFERENCES inspections(inspection_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS system_errors (
            error_id INTEGER PRIMARY KEY AUTOINCREMENT,
            error_type TEXT NOT NULL, -- 'AUTH_401' o 'FORMAT_422'
            detail TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        """
    )

    stores_seed = [
        ("store-01", "Sucursal 01 — Tlaxcala Centro", "SPT260101TLX", "Plan SaaS Cloud-Edge", 1600.00, 50000, 0.02),
        ("store-02", "Sucursal 02 — Apizaco", "SPA260102APZ", "Plan SaaS Cloud-Edge", 1600.00, 50000, 0.02),
        ("store-03", "Sucursal 03 — Chiautempan", "SPC260103CHP", "Plan SaaS Cloud-Edge", 1600.00, 50000, 0.02),
    ]
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for s in stores_seed:
        cur.execute(
            """
            INSERT OR REPLACE INTO stores
            (store_id, store_name, client_rfc, plan_name, monthly_base_fee_mxn, included_units, overage_rate_mxn, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (*s, now_iso),
        )

    conn.commit()
    conn.close()


def log_system_error(error_type: str, detail: str) -> None:
    """Registra errores de autenticación (401) o formato (422) para mostrarlos en el Tablero de Administración."""
    conn = get_connection()
    cur = conn.cursor()
    now_local = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cur.execute(
        "INSERT INTO system_errors (error_type, detail, created_at) VALUES (?, ?, ?)",
        (error_type, detail, now_local),
    )
    conn.commit()
    conn.close()


def reset_history() -> None:
    """Limpia los registros de inspecciones, detecciones, errores y FinOps."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM finops_logs;")
    cur.execute("DELETE FROM detections;")
    cur.execute("DELETE FROM inspections;")
    cur.execute("DELETE FROM system_errors;")
    conn.commit()
    conn.close()


def record_inspection(
    request_uuid: str,
    store_id: str,
    camera_hash: str,
    filename: str,
    faces_blurred: int,
    detections_list: List[Dict[str, Any]],
    latency_ms: float,
    finops_data: Optional[Dict[str, Any]],
) -> int:
    conn = get_connection()
    try:
        cur = conn.cursor()
        now_local = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        fresh_in_frame = sum(1 for d in detections_list if d["condition_state"] == "Fresh")
        rotten_count = sum(1 for d in detections_list if d["condition_state"] == "Rotten")

        cur.execute(
            """
            INSERT INTO inspections (
                request_uuid, store_id, camera_hash, filename,
                faces_blurred, rotten_count, fresh_in_frame, latency_ms, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                request_uuid,
                store_id,
                camera_hash,
                filename,
                faces_blurred,
                rotten_count,
                fresh_in_frame,
                round(latency_ms, 2),
                now_local,
            ),
        )
        inspection_id = cur.lastrowid

        for det in detections_list:
            cur.execute(
                """
                INSERT INTO detections (
                    inspection_id, store_id, class_id, class_name,
                    produce_type, condition_state, confidence, bbox_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    inspection_id,
                    store_id,
                    det["class_id"],
                    det["class_name"],
                    det["produce_type"],
                    det["condition_state"],
                    round(det["confidence"], 4),
                    json.dumps(det["bbox"]),
                    now_local,
                ),
            )

        if finops_data:
            cur.execute(
                """
                INSERT INTO finops_logs (
                    inspection_id, store_id, processing_time_ms, cpu_time_ms,
                    memory_mb, edge_energy_cost_mxn, cloud_amortized_cost_mxn,
                    total_unit_cost_mxn, tag_project, tag_environment,
                    tag_cost_center, tag_model_version, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    inspection_id,
                    store_id,
                    finops_data["processing_time_ms"],
                    finops_data["cpu_time_ms"],
                    finops_data["memory_mb"],
                    finops_data["edge_energy_cost_mxn"],
                    finops_data["cloud_amortized_cost_mxn"],
                    finops_data["total_unit_cost_mxn"],
                    finops_data["tags"]["Project"],
                    finops_data["tags"]["Environment"],
                    finops_data["tags"]["CostCenter"],
                    "v1.0",
                    now_local,
                ),
            )

        conn.commit()
        return int(inspection_id)
    finally:
        conn.close()
