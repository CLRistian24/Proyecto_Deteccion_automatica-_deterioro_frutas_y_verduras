"""
Módulo de Medidor de Uso Facturable, Estados de Cuenta y Conciliación (Requisito 7 — MVP v1.0).
- Usa la tarifa oficial de las Prácticas 2.2 y 2.3: $1,600.00 MXN mensuales por tienda (50,000 unidades incluidas).
- Genera el estado de cuenta mensual por cliente y concilia automáticamente:
  Unidades medidas en tabla `inspections` == Unidades registradas en `finops_logs` == Unidades en Factura (Diferencia = 0).
"""

from datetime import datetime
from typing import Dict, Any, List
from app.database import get_connection


def generate_monthly_statement(store_id: str = "store-01", billing_period: str = "") -> Dict[str, Any]:
    if not billing_period:
        billing_period = datetime.now().strftime("%Y-%m")

    conn = get_connection()
    cur = conn.cursor()

    cur.execute("SELECT * FROM stores WHERE store_id = ?", (store_id,))
    store_row = cur.fetchone()
    if not store_row:
        conn.close()
        raise ValueError(f"La sucursal '{store_id}' no existe.")

    store = dict(store_row)

    # 1. Conteo en tabla `inspections`
    cur.execute(
        """
        SELECT
            COUNT(*) AS billable_inspections,
            COALESCE(SUM(rotten_count), 0) AS total_rotten,
            COALESCE(SUM(faces_blurred), 0) AS total_faces_anonymized,
            COALESCE(AVG(latency_ms), 0.0) AS avg_latency_ms
        FROM inspections
        WHERE store_id = ? AND strftime('%Y-%m', created_at) = ?
        """,
        (store_id, billing_period),
    )
    usage = dict(cur.fetchone())

    # 2. Conteo en tabla `finops_logs` para Conciliación exacta (Requisito 7)
    cur.execute(
        """
        SELECT
            COUNT(*) AS finops_recorded_units,
            COALESCE(SUM(total_unit_cost_mxn), 0.0) AS measured_total_cost_mxn,
            COALESCE(AVG(total_unit_cost_mxn), 0.000153) AS measured_avg_unit_cost_mxn
        FROM finops_logs
        WHERE store_id = ? AND strftime('%Y-%m', created_at) = ?
        """,
        (store_id, billing_period),
    )
    finops = dict(cur.fetchone())

    # Desglose de verduras podridas por tipo
    cur.execute(
        """
        SELECT produce_type, COUNT(*) AS count
        FROM detections
        WHERE store_id = ? AND condition_state = 'Rotten' AND strftime('%Y-%m', created_at) = ?
        GROUP BY produce_type
        ORDER BY count DESC
        """,
        (store_id, billing_period),
    )
    rotten_breakdown = {row["produce_type"]: row["count"] for row in cur.fetchall()}
    conn.close()

    measured_units_db = int(usage["billable_inspections"] or 0)
    measured_units_finops = int(finops["finops_recorded_units"] or 0)
    billed_units = measured_units_db
    discrepancy = abs(measured_units_db - measured_units_finops)

    included_units = int(store["included_units"])
    base_fee = float(store["monthly_base_fee_mxn"])  # $1,600.00 MXN
    overage_rate = float(store["overage_rate_mxn"])

    overage_units = max(0, billed_units - included_units)
    overage_charge_mxn = round(overage_units * overage_rate, 2)

    subtotal_mxn = round(base_fee + overage_charge_mxn, 2)
    iva_mxn = round(subtotal_mxn * 0.16, 2)
    total_due_mxn = round(subtotal_mxn + iva_mxn, 2)

    measured_unit_cost = float(finops["measured_avg_unit_cost_mxn"] or 0.000153)
    projected_50k_cost_mxn = round(included_units * measured_unit_cost, 2)
    local_support_opex_mxn = 300.00  # Práctica 2.3: $300.00 MXN/mes variable por tienda
    total_monthly_cogs_mxn = round(local_support_opex_mxn + projected_50k_cost_mxn, 2)
    gross_margin_mxn = round(subtotal_mxn - total_monthly_cogs_mxn, 2)
    gross_margin_pct = round((gross_margin_mxn / subtotal_mxn) * 100.0, 2) if subtotal_mxn > 0 else 0.0

    return {
        "statement_folio": f"FG-{billing_period.replace('-', '')}-{store_id.upper()}",
        "issued_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "billing_period": billing_period,
        "client": {
            "store_id": store["store_id"],
            "store_name": store["store_name"],
            "rfc": store["client_rfc"],
            "plan_name": store["plan_name"],
        },
        "usage_metrics": {
            "billable_inspections": billed_units,
            "included_quota_units": included_units,
            "overage_units": overage_units,
            "rotten_items_count": int(usage["total_rotten"] or 0),
            "rotten_breakdown_by_produce": rotten_breakdown,
            "faces_anonymized_lfpdppp": int(usage["total_faces_anonymized"] or 0),
        },
        "reconciliation": {
            "measured_in_inspections_table": measured_units_db,
            "measured_in_finops_table": measured_units_finops,
            "invoiced_units": billed_units,
            "discrepancy_units": discrepancy,
            "status": "CONCILIADO (0 diferencias)" if discrepancy == 0 else f"DESFASE ({discrepancy} u)",
        },
        "charges_mxn": {
            "monthly_base_subscription": base_fee,
            "overage_unit_rate": overage_rate,
            "overage_charge": overage_charge_mxn,
            "subtotal": subtotal_mxn,
            "iva_16_pct": iva_mxn,
            "total_due": total_due_mxn,
        },
        "unit_economics_validation": {
            "paper_assumed_unit_cost_mxn": 0.00015000,
            "measured_finops_unit_cost_mxn": round(measured_unit_cost, 8),
            "projected_50k_imgs_infra_cost_mxn": projected_50k_cost_mxn,
            "store_local_support_opex_mxn": local_support_opex_mxn,
            "total_monthly_cogs_mxn": total_monthly_cogs_mxn,
            "gross_profit_per_store_mxn": gross_margin_mxn,
            "gross_margin_pct": gross_margin_pct,
        },
    }


def reconcile_two_clients(period: str = "") -> Dict[str, Any]:
    """Genera los estados de cuenta y tabla de conciliación para al menos 2 clientes (`store-01` y `store-02`)."""
    s1 = generate_monthly_statement("store-01", period)
    s2 = generate_monthly_statement("store-02", period)
    return {
        "period": s1["billing_period"],
        "clients": [s1, s2],
        "global_reconciliation_ok": (
            s1["reconciliation"]["discrepancy_units"] == 0
            and s2["reconciliation"]["discrepancy_units"] == 0
        ),
    }
