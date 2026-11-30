"""
Módulo de Instrumentación FinOps Operativo y Etiquetas de Imputación (Requisito 6 — MVP v1.0).
Incluye:
- Medición en cada petición de tiempo total (ms), CPU (ms) y RAM (MB).
- Etiquetas de imputación obligatorias (Project, Environment, Component, StoreID, ModelVersion).
- Desglose de costo diario y mensual por componente (`Edge-Inference`, `DB-Storage`, `Cloud-MLOps`).
- Alerta por umbral de presupuesto mensual frente al OPEX de la Práctica 1.3 / 2.3 ($300.00 MXN local + $7.67 cloud/energía).
"""

import os
import time
from typing import Dict, Any

try:
    import resource
except ImportError:
    resource = None

try:
    import psutil
except ImportError:
    psutil = None

# Constantes financieras de las Prácticas 1.3, 2.2 y 2.3
CLOUD_ANNUAL_COST_MXN = 440.04           # Reentrenamiento semestral en nube ($36.67/mes * 12)
ANNUAL_VOLUME_IMAGES = 3_000_000         # 5 tiendas * 50,000 imgs/mes * 12 meses
CLOUD_AMORTIZED_PER_IMG_MXN = CLOUD_ANNUAL_COST_MXN / ANNUAL_VOLUME_IMAGES  # ~0.00014668 MXN

# Parámetros eléctricos del nodo Edge local (TDP 45W CPU @ tarifa comercial CFE $3.85/kWh)
EDGE_POWER_KW = 0.045
CFE_COMMERCIAL_TARIFF_MXN_KWH = 3.85
EDGE_COST_PER_SECOND_MXN = (EDGE_POWER_KW * CFE_COMMERCIAL_TARIFF_MXN_KWH) / 3600.0

# Presupuesto mensual operativo por tienda (Práctica 2.3: $300.00 OPEX local + $7.67 MLOps/Energía = $307.67 MXN)
MONTHLY_STORE_BUDGET_MXN = float(os.environ.get("FINOPS_MONTHLY_BUDGET_MXN", "307.67"))
TARIFF_MONTHLY_STORE_MXN = 1600.00


class FinOpsTracker:
    """Medidor por petición de inferencia."""

    def __init__(self, store_id: str = "store-01", environment: str = "prod", service: str = "edge-inference"):
        self.store_id = store_id
        self.environment = environment
        self.service = service
        self.t0_wall = 0.0
        self.t0_cpu = 0.0

    def start(self) -> None:
        self.t0_wall = time.perf_counter()
        self.t0_cpu = time.process_time()

    def stop(self, compute_device: str = "Edge-CPU (YOLOv11n v1.0)") -> Dict[str, Any]:
        wall_ms = (time.perf_counter() - self.t0_wall) * 1000.0
        cpu_ms = (time.process_time() - self.t0_cpu) * 1000.0

        if psutil is not None:
            memory_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)
        elif resource is not None:
            rusage = resource.getrusage(resource.RUSAGE_SELF)
            memory_mb = round(rusage.ru_maxrss / 1024.0, 2)
        else:
            memory_mb = 185.0

        edge_energy_cost_mxn = (wall_ms / 1000.0) * EDGE_COST_PER_SECOND_MXN
        total_unit_cost_mxn = CLOUD_AMORTIZED_PER_IMG_MXN + edge_energy_cost_mxn

        tags = {
            "Project": os.environ.get("FINOPS_TAG_PROJECT", "vision-frutas-verdura"),
            "Environment": self.environment,
            "Component": self.service,
            "CostCenter": os.environ.get("FINOPS_TAG_COST_CENTER", "UPIIT-IA-7"),
            "StoreID": self.store_id,
            "ModelVersion": "v1.0",
        }

        return {
            "processing_time_ms": round(wall_ms, 3),
            "cpu_time_ms": round(cpu_ms, 3),
            "memory_mb": memory_mb,
            "compute_device": compute_device,
            "edge_energy_cost_mxn": round(edge_energy_cost_mxn, 8),
            "cloud_amortized_cost_mxn": round(CLOUD_AMORTIZED_PER_IMG_MXN, 8),
            "total_unit_cost_mxn": round(total_unit_cost_mxn, 8),
            "tags": tags,
        }


def build_component_cost_breakdown(measured_unit_cost_mxn: float, monthly_inspections: int = 50000) -> Dict[str, Any]:
    """
    Calcula el costo diario y mensual por componente etiquetado y verifica la alerta por umbral de presupuesto
    comparado contra el OPEX de la Práctica 1.3 ($307.67/mes por tienda) y la tarifa de la Práctica 2.2 ($1,600.00/mes).
    """
    edge_unit = max(0.000001, measured_unit_cost_mxn - CLOUD_AMORTIZED_PER_IMG_MXN)
    monthly_edge_energy = round(monthly_inspections * edge_unit, 2)
    monthly_cloud_mlops = round(monthly_inspections * CLOUD_AMORTIZED_PER_IMG_MXN, 2)  # ~$7.33 MXN/tienda
    monthly_local_opex = 300.00  # Operación local y almacenamiento por tienda (Práctica 2.2 / 2.3)

    components = [
        {
            "component_tag": "component:edge-inference-node",
            "project_tag": "project:vision-frutas-verdura",
            "env_tag": "env:prod",
            "daily_cost_mxn": round(monthly_edge_energy / 30.0, 4),
            "monthly_cost_mxn": monthly_edge_energy,
            "description": "Consumo eléctrico CPU Edge local (50,000 inferencias/mes)",
        },
        {
            "component_tag": "component:cloud-mlops-retraining",
            "project_tag": "project:vision-frutas-verdura",
            "env_tag": "env:prod",
            "daily_cost_mxn": round(monthly_cloud_mlops / 30.0, 4),
            "monthly_cost_mxn": monthly_cloud_mlops,
            "description": "Reentrenamiento semestral GPU Cloud amortizado por tienda ($440.04/año entre 5 tiendas)",
        },
        {
            "component_tag": "component:local-db-and-support",
            "project_tag": "project:vision-frutas-verdura",
            "env_tag": "env:prod",
            "daily_cost_mxn": round(monthly_local_opex / 30.0, 4),
            "monthly_cost_mxn": monthly_local_opex,
            "description": "Persistencia SQLite/PostgreSQL local y mantenimiento operativo por tienda",
        },
    ]

    total_monthly_measured = round(monthly_edge_energy + monthly_cloud_mlops + monthly_local_opex, 2)
    total_daily_measured = round(total_monthly_measured / 30.0, 2)
    budget_usage_pct = round((total_monthly_measured / MONTHLY_STORE_BUDGET_MXN) * 100.0, 2)

    if budget_usage_pct > 100.0:
        alert_status = f"ALERTA PRESUPUESTO EXCEDIDO ({budget_usage_pct}% > 100%)"
    elif budget_usage_pct >= 90.0:
        alert_status = f"DENTRO DE PRESUPUESTO ({budget_usage_pct}% del límite OPEX ${MONTHLY_STORE_BUDGET_MXN} MXN)"
    else:
        alert_status = f"ÓPTIMO ({budget_usage_pct}% del presupuesto)"

    return {
        "components": components,
        "daily_total_mxn": total_daily_measured,
        "monthly_total_mxn": total_monthly_measured,
        "monthly_budget_limit_mxn": MONTHLY_STORE_BUDGET_MXN,
        "budget_usage_pct": budget_usage_pct,
        "budget_alert_status": alert_status,
        "practice_2_2_tariff_mxn": TARIFF_MONTHLY_STORE_MXN,
        "gross_margin_vs_tariff_pct": round(((TARIFF_MONTHLY_STORE_MXN - total_monthly_measured) / TARIFF_MONTHLY_STORE_MXN) * 100.0, 2),
    }
