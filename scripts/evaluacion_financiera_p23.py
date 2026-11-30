#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Instituto Politécnico Nacional — UPIIT
Ingeniería en Inteligencia Artificial — 7.° Semestre
Formulación y Evaluación de Proyectos Informáticos
Práctica 2.3 — Evaluación Financiera del Proyecto: VAN, TIR, TREMA, WACC y PRD

Proyecto: Sistema de Visión por Computadora para la Detección de Deterioro en Frutas y Verduras
Equipo: 01 | Grupo: 7IM1
Integrantes (orden alfabético):
  - Leal Rivera Cristian (Boleta: 2024710015)
  - Sánchez Pertupe Zahir (Boleta: 2024710070)

Descripción:
  Script reproducible para el cálculo exacto del Flujo de Caja Neto (modelo de Baca Urbina),
  TREMA, WACC, Valor Actual Neto (VAN), Tasa Interna de Retorno (TIR por método numérico
  Newton-Raphson / bisección e interpolación lineal), TIRM, Periodo de Recuperación Simple (PRS)
  y Descontado (PRD), análisis de sensibilidad multi-escenario, comparación de decisiones de
  inversión, evaluación de alternativas mutuamente excluyentes y generación de gráficas para
  el reporte técnico en LaTeX.
"""

import math
from typing import List, Tuple, Dict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Configuración tipográfica institucional para figuras
plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
})

# ==============================================================================
# 1. PARÁMETROS BASE E INVERSIÓN INICIAL (PRÁCTICAS 1.3, 2.1 Y 2.2)
# ==============================================================================
TIPO_CAMBIO_MXN_USD = 18.00  # Declarado en Práctica 2.2, Sección 3.1

# Desglose de Inversión Inicial I0 (Práctica 1.3 / Práctica 2.1 Sección 1.5)
INVERSION_FIJA = 4500.00       # Kit hardware edge de pruebas, calibración y stock webcams SLA
INVERSION_DIFERIDA = 3476.53   # Integración prototipo, registro INDAUTOR y contratos LFPDPPP
CAPITAL_TRABAJO = 3788.27      # 1 mes exacto de OPEX operativo Año 1 (Tabla 6, Práctica 2.2)
I0 = INVERSION_FIJA + INVERSION_DIFERIDA + CAPITAL_TRABAJO  # $11,764.80 MXN

TASA_DEPRECIACION = 0.33       # 33% anual sobre activo fijo (Baca Urbina / LISR)
DEPRECIACION_ANUAL = round(INVERSION_FIJA * TASA_DEPRECIACION, 2)  # $1,485.00 MXN/año
VALOR_RESIDUAL_FIJO = round(INVERSION_FIJA * (1.0 - 3 * TASA_DEPRECIACION), 2)  # $45.00 MXN (1%)
VALOR_SALVAMENTO = round(VALOR_RESIDUAL_FIJO + CAPITAL_TRABAJO, 2)  # $3,833.27 MXN

TASA_ISR = 0.30                # 30% Impuesto Sobre la Renta (LISR México)

# Parámetros operativos y comerciales (Práctica 2.2, Tablas 6, 13, 14, 16 y 17)
PRECIO_MENSUAL_TIENDA = 1600.00
MESES_ANIO = 12
SOPORTE_ANUAL_FIJO = 27019.20        # 4 h/sem * 52/12 * $130/h * 12 meses
REENTRENAMIENTO_ANUAL_FIJO = 440.04  # MLOps semestral en nube amortizado ($36.67/mes * 12)
OPEX_FIJO_ANUAL = round(SOPORTE_ANUAL_FIJO + REENTRENAMIENTO_ANUAL_FIJO, 2)  # $27,459.24 MXN
COSTO_VAR_TIENDA_ANUAL = 300.00 * 12  # $3,600.00 MXN/tienda/año (operación local + reposición)
CAC_POR_ALTA = 2500.00               # $2,500.00 MXN por tienda nueva contratada

# ==============================================================================
# 2. TASAS DE DESCUENTO: TREMA Y WACC (SECCIONES II Y III)
# ==============================================================================
# Tasa libre de riesgo: Subasta primaria Cetes 364 días (Banco de México, SIE SF43942)
TASA_CETES_28D = 0.0622
TASA_LIBRE_RIESGO = 0.0712  # 7.12% anual (Cetes 364 días)

# Premio al riesgo de IA (p = 14.88%)
RIESGO_PRECISION_MODELO = 0.0550  # 5.50%: Riesgo de exactitud < 90% en campo y penalización SLA
RIESGO_OBSOLESCENCIA = 0.0450     # 4.50%: Obsolescencia de arquitectura YOLO y hardware edge
RIESGO_DATA_DRIFT = 0.0488        # 4.88%: Cambios estacionales, iluminación y pérdida de datos
PREMIO_RIESGO = round(RIESGO_PRECISION_MODELO + RIESGO_OBSOLESCENCIA + RIESGO_DATA_DRIFT, 4)

TREMA = round(TASA_LIBRE_RIESGO + PREMIO_RIESGO, 4)  # 22.00% real anual (precios constantes)
INFLACION_ESPERADA = 0.0375  # 3.75% expectativa inflación Banxico para nota de Fisher
TREMA_NOMINAL_FISHER = (1.0 + TREMA) * (1.0 + INFLACION_ESPERADA) - 1.0  # 26.575%

# Estructura de financiamiento y WACC (Sección III)
PROP_CAPITAL_PROPIO = 0.60   # E/V = 60% aportación socios ($7,058.88 MXN)
PROP_DEUDA = 0.40            # D/V = 40% crédito empresarial PyME ($4,705.92 MXN)
MONTO_CAPITAL_PROPIO = round(I0 * PROP_CAPITAL_PROPIO, 2)
MONTO_DEUDA = round(I0 * PROP_DEUDA, 2)

# Tasa de interés de crédito empresarial de referencia (Banxico RIB PyMEs — Microempresas)
COSTO_DEUDA_BRUTO = 0.1260   # Kd = 12.60% anual
COSTO_DEUDA_NETO = round(COSTO_DEUDA_BRUTO * (1.0 - TASA_ISR), 4)  # Kd(1-T) = 8.82%
KE = TREMA                   # Ke = TREMA = 22.00%
WACC = round(PROP_CAPITAL_PROPIO * KE + PROP_DEUDA * COSTO_DEUDA_NETO, 6)  # 16.728% (0.16728)


# ==============================================================================
# 3. FUNCIONES FINANCIERAS (FLUJO BACA URBINA, VAN, TIR, TIRM, PRD)
# ==============================================================================
def construir_flujo_baca_urbina(
    q_activas: List[int],
    n_altas: List[int],
    precio_mensual: float = PRECIO_MENSUAL_TIENDA,
    meses_anio1: int = 12,
    opex_fijo_extra_anio3: float = 0.0,
) -> Dict[str, List[float]]:
    """Construye la matriz de flujo de caja a 3 años según el modelo de Baca Urbina."""
    ingresos = []
    opex_fijo = []
    opex_var = []
    opex_cac = []
    opex_total = []
    depreciacion = []
    uai = []
    isr = []
    utilidad_neta = []
    fcn_operativo = []
    vs_lista = [0.0, 0.0, VALOR_SALVAMENTO]
    fcn_total = [-I0]

    for t in range(3):
        meses = meses_anio1 if t == 0 else 12
        ing_t = round(q_activas[t] * precio_mensual * meses, 2)
        fijo_t = round(OPEX_FIJO_ANUAL + (opex_fijo_extra_anio3 if t == 2 else 0.0), 2)
        var_t = round(q_activas[t] * COSTO_VAR_TIENDA_ANUAL, 2)
        cac_t = round(n_altas[t] * CAC_POR_ALTA, 2)
        opex_t = round(fijo_t + var_t + cac_t, 2)
        dep_t = DEPRECIACION_ANUAL
        uai_t = round(ing_t - opex_t - dep_t, 2)
        isr_t = round(max(0.0, uai_t * TASA_ISR), 2)
        un_t = round(uai_t - isr_t, 2)
        fcn_op_t = round(un_t + dep_t, 2)
        fcn_tot_t = round(fcn_op_t + vs_lista[t], 2)

        ingresos.append(ing_t)
        opex_fijo.append(fijo_t)
        opex_var.append(var_t)
        opex_cac.append(cac_t)
        opex_total.append(opex_t)
        depreciacion.append(dep_t)
        uai.append(uai_t)
        isr.append(isr_t)
        utilidad_neta.append(un_t)
        fcn_operativo.append(fcn_op_t)
        fcn_total.append(fcn_tot_t)

    return {
        "q_activas": q_activas,
        "n_altas": n_altas,
        "ingresos": ingresos,
        "opex_fijo": opex_fijo,
        "opex_var": opex_var,
        "opex_cac": opex_cac,
        "opex_total": opex_total,
        "depreciacion": depreciacion,
        "uai": uai,
        "isr": isr,
        "utilidad_neta": utilidad_neta,
        "fcn_operativo": fcn_operativo,
        "vs": vs_lista,
        "flujos": fcn_total,  # [Año 0, Año 1, Año 2, Año 3]
    }


def calcular_van(flujos: List[float], tasa: float) -> float:
    """Calcula el Valor Actual Neto (VAN) dada una lista de flujos [F0, F1, ..., Fn] y tasa."""
    return sum(f / ((1.0 + tasa) ** t) for t, f in enumerate(flujos))


def calcular_tir_numerica(flujos: List[float], tol: float = 1e-10, max_iter: int = 1000) -> float:
    """Calcula la TIR exacta por el método numérico de Newton-Raphson respaldado con bisección."""
    low, high = -0.90, 20.0
    for _ in range(max_iter):
        mid = (low + high) / 2.0
        van_mid = calcular_van(flujos, mid)
        if abs(van_mid) < tol:
            return mid
        if van_mid > 0:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def calcular_tirm(flujos: List[float], tasa_financiamiento: float, tasa_reinversion: float) -> float:
    """Calcula la Tasa Interna de Retorno Modificada (TIRM / MIRR)."""
    n = len(flujos) - 1
    vp_negativos = sum(abs(f) / ((1.0 + tasa_financiamiento) ** t) for t, f in enumerate(flujos) if f < 0)
    vf_positivos = sum(f * ((1.0 + tasa_reinversion) ** (n - t)) for t, f in enumerate(flujos) if f > 0)
    return (vf_positivos / vp_negativos) ** (1.0 / n) - 1.0


def calcular_recuperacion(flujos: List[float], tasa: float) -> Dict[str, object]:
    """Calcula la tabla de recuperación simple y descontada, con PRS y PRD por interpolación."""
    vp_flujos = [flujos[0]] + [flujos[t] / ((1.0 + tasa) ** t) for t in range(1, len(flujos))]
    acum_simple = []
    acum_desc = []
    s_simple = 0.0
    s_desc = 0.0
    for f, vp in zip(flujos, vp_flujos):
        s_simple += f
        s_desc += vp
        acum_simple.append(s_simple)
        acum_desc.append(s_desc)

    # Interpolación PRS
    prs = None
    for t in range(1, len(flujos)):
        if acum_simple[t - 1] < 0 <= acum_simple[t]:
            prs = (t - 1) + abs(acum_simple[t - 1]) / flujos[t]
            break

    # Interpolación PRD
    prd = None
    for t in range(1, len(flujos)):
        if acum_desc[t - 1] < 0 <= acum_desc[t]:
            prd = (t - 1) + abs(acum_desc[t - 1]) / vp_flujos[t]
            break

    return {
        "vp_flujos": vp_flujos,
        "acum_simple": acum_simple,
        "acum_desc": acum_desc,
        "prs": prs,
        "prd": prd,
    }


# ==============================================================================
# 4. EJECUCIÓN DE ESCENARIOS Y RESULTADOS NUMÉRICOS
# ==============================================================================
escenarios_config = {
    "Pesimista": {"q": [5, 7, 8], "n": [5, 3, 3]},
    "Moderado":  {"q": [5, 10, 20], "n": [5, 7, 12]},
    "Optimista": {"q": [5, 14, 29], "n": [5, 10, 16]},
}

resultados_escenarios = {}
for nombre, cfg in escenarios_config.items():
    matriz = construir_flujo_baca_urbina(cfg["q"], cfg["n"])
    flujos = matriz["flujos"]
    van_trema = calcular_van(flujos, TREMA)
    van_wacc = calcular_van(flujos, WACC)
    tir = calcular_tir_numerica(flujos)
    tirm_trema = calcular_tirm(flujos, WACC, TREMA)
    rec = calcular_recuperacion(flujos, TREMA)
    resultados_escenarios[nombre] = {
        "matriz": matriz,
        "van_trema": van_trema,
        "van_wacc": van_wacc,
        "tir": tir,
        "tirm": tirm_trema,
        "rec": rec,
    }

# Variante de sensibilidad Año 1 (9 meses de facturación, Sección 5.7 de Práctica 2.2) + Soporte doble Año 3
matriz_estres = construir_flujo_baca_urbina(
    [5, 10, 20], [5, 7, 12], meses_anio1=9, opex_fijo_extra_anio3=SOPORTE_ANUAL_FIJO
)
flujos_estres = matriz_estres["flujos"]
van_estres_trema = calcular_van(flujos_estres, TREMA)
van_estres_wacc = calcular_van(flujos_estres, WACC)
tir_estres = calcular_tir_numerica(flujos_estres)
rec_estres = calcular_recuperacion(flujos_estres, TREMA)

# Interpolación lineal de la TIR (Escenario Moderado) con dos tasas separadas <= 5 puntos porcentuales
flujos_mod = resultados_escenarios["Moderado"]["matriz"]["flujos"]
tir_exacta_mod = resultados_escenarios["Moderado"]["tir"]
i1_interp = 3.50  # 350.00% (VAN > 0)
i2_interp = 3.55  # 355.00% (VAN < 0, diferencia = 5.00 puntos porcentuales)
van_i1 = calcular_van(flujos_mod, i1_interp)
van_i2 = calcular_van(flujos_mod, i2_interp)
tir_interpolada = i1_interp + (i2_interp - i1_interp) * (van_i1 / (van_i1 - van_i2))
error_interp_pp = abs(tir_interpolada - tir_exacta_mod) * 100.0

# Comparación de dos decisiones de igual monto ($4,500.00 MXN) en Sección VII:
# Decisión 1: Reducir I0 en $4,500.00 MXN en t=0 (arrendar equipo de prueba sin impacto operativo adicional
#             o efecto directo de ahorro de $4,500 en t=0 sobre el flujo descontado a la TREMA).
MONTO_DECISION = 4500.00
# Caso puro de valor del dinero en el tiempo: +$4,500 en t=0 vs +$4,500 en t=3 (antes y después de ISR)
efecto_van_reducir_i0_puro = MONTO_DECISION  # En t=0 el factor (1+i)^0 = 1.0 -> +$4,500.00 en VAN
efecto_van_ingreso_anio3_bruto = MONTO_DECISION / ((1.0 + TREMA) ** 3)  # Sin ISR: $2,478.18
efecto_van_ingreso_anio3_neto = (MONTO_DECISION * (1.0 - TASA_ISR)) / ((1.0 + TREMA) ** 3)  # Con ISR 30%: $1,734.73

# Caso completo en matriz Baca Urbina (si reducir I0 en $4,500 elimina también la depreciación de $1,485/año y VS de $45):
flujos_dec1_completo = [
    -(I0 - MONTO_DECISION),
    flujos_mod[1] - DEPRECIACION_ANUAL * TASA_ISR,
    flujos_mod[2] - DEPRECIACION_ANUAL * TASA_ISR,
    flujos_mod[3] - DEPRECIACION_ANUAL * TASA_ISR - VALOR_RESIDUAL_FIJO,
]
van_dec1_completo = calcular_van(flujos_dec1_completo, TREMA)
delta_van_dec1_completo = van_dec1_completo - resultados_escenarios["Moderado"]["van_trema"]

flujos_dec2_completo = [
    flujos_mod[0],
    flujos_mod[1],
    flujos_mod[2],
    flujos_mod[3] + MONTO_DECISION * (1.0 - TASA_ISR),
]
van_dec2_completo = calcular_van(flujos_dec2_completo, TREMA)
delta_van_dec2_completo = van_dec2_completo - resultados_escenarios["Moderado"]["van_trema"]

# Alternativas mutuamente excluyentes (Sección VII):
# Alternativa A (Proyecto Base — Arquitectura Edge Propietaria con modelo YOLO local):
#   I0 = $11,764.80, Flujos = [$27,074.03, $78,174.03, $182,457.30]
# Alternativa B (Arquitectura Cloud API de Terceros — Modalidad Asset-Light con API Clarifai/Rekognition):
#   Menor inversión inicial I0_B = $3,500.00 MXN (sin compra de kit de hardware fijo de $4,500 ni desarrollo
#   de pipeline local; solo configuración de API y capital de trabajo mínimo), pero con costos variables
#   crecientes por llamada API en la nube ($900-$1,350/tienda/mes según Tabla 4 de Práctica 2.2) y límite de
#   escalabilidad comercial que reducen los flujos netos en los Años 1, 2 y 3:
I0_ALT_B = 3500.00
flujos_alt_b = [-I0_ALT_B, 15800.00, 34500.00, 56200.00]
flujos_incrementales_a_menos_b = [round(a - b, 2) for a, b in zip(flujos_mod, flujos_alt_b)]

van_alt_a = resultados_escenarios["Moderado"]["van_trema"]
tir_alt_a = resultados_escenarios["Moderado"]["tir"]
van_alt_b = calcular_van(flujos_alt_b, TREMA)
tir_alt_b = calcular_tir_numerica(flujos_alt_b)
van_incremental = calcular_van(flujos_incrementales_a_menos_b, TREMA)
tir_incremental = calcular_tir_numerica(flujos_incrementales_a_menos_b)


# ==============================================================================
# 5. GENERACIÓN DE GRÁFICAS PARA EL REPORTE TÉCNICO EN LATEX
# ==============================================================================
def generar_graficas() -> None:
    # --------------------------------------------------------------------------
    # Figura 1: Línea de tiempo de flujos de caja (Sección IV)
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    anios = [0, 1, 2, 3]
    flujos_op = [-I0, flujos_mod[1], flujos_mod[2], resultados_escenarios["Moderado"]["matriz"]["fcn_operativo"][2]]
    vs_bar = [0, 0, 0, VALOR_SALVAMENTO]

    colores_op = ["#B22222", "#1B4F72", "#1B4F72", "#1B4F72"]
    bars1 = ax.bar(anios, flujos_op, width=0.45, color=colores_op, edgecolor="black", linewidth=0.8, label="Flujo de Caja Operativo ($I_0$ / $FCN_t$)")
    bars2 = ax.bar(anios, vs_bar, width=0.45, bottom=flujos_op, color="#D4AC0D", edgecolor="black", linewidth=0.8, label="Valor de Salvamento ($VS$)")

    ax.axhline(0, color="black", linewidth=1.0)
    ax.set_xticks(anios)
    ax.set_xticklabels(["Año 0\n(Inversión $I_0$)", "Año 1\n(5 tiendas)", "Año 2\n(10 tiendas)", "Año 3\n(20 tiendas + $VS$)"])
    ax.set_ylabel("Flujo de Efectivo (MXN a precios constantes)")
    ax.set_title("Línea de Tiempo del Proyecto — Escenario Moderado (MXN)")
    ax.set_ylim(-38000, 240000)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    etiquetas = [
        f"-${abs(flujos_mod[0]):,.2f}",
        f"+${flujos_mod[1]:,.2f}",
        f"+${flujos_mod[2]:,.2f}",
        f"+${flujos_mod[3]:,.2f}\n(Op: ${flujos_op[3]:,.2f}\n+ VS: ${VALOR_SALVAMENTO:,.2f})",
    ]
    for idx, (x, y_tot) in enumerate(zip(anios, flujos_mod)):
        if y_tot < 0:
            ax.text(x, y_tot - 13000, etiquetas[idx], ha="center", va="top", fontsize=8.5, fontweight="bold", color="#8B0000")
        else:
            ax.text(x, y_tot + 5000, etiquetas[idx], ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0B3B59")

    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig("fig_linea_tiempo.pdf")
    plt.savefig("fig_linea_tiempo.png", dpi=300)
    plt.close(fig)

    # --------------------------------------------------------------------------
    # Figura 2: Perfil del VAN (Sección VII) — Rango 0%-40% y Vista Completa hasta TIR
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))

    # Panel A: Rango reglamentario de 0% a 40%
    tasas_0_40 = np.linspace(0.0, 0.40, 200)
    vans_0_40 = [calcular_van(flujos_mod, r) for r in tasas_0_40]
    ax1.plot(tasas_0_40 * 100, vans_0_40, color="#1B4F72", linewidth=2.2, label="Perfil del VAN(i)")
    ax1.axhline(0, color="black", linewidth=0.9, linestyle="-")

    van_en_wacc = resultados_escenarios["Moderado"]["van_wacc"]
    van_en_trema = resultados_escenarios["Moderado"]["van_trema"]
    ax1.scatter([WACC * 100], [van_en_wacc], color="#2E8B57", s=55, zorder=5)
    ax1.scatter([TREMA * 100], [van_en_trema], color="#D35400", s=55, zorder=5)
    ax1.axvline(WACC * 100, color="#2E8B57", linestyle="--", alpha=0.75, label=f"WACC = {WACC*100:.2f}% (VAN = ${van_en_wacc:,.2f})")
    ax1.axvline(TREMA * 100, color="#D35400", linestyle="--", alpha=0.75, label=f"TREMA = {TREMA*100:.2f}% (VAN = ${van_en_trema:,.2f})")

    ax1.annotate(f"WACC ({WACC*100:.2f}%)\n${van_en_wacc:,.0f}", xy=(WACC * 100, van_en_wacc),
                 xytext=(WACC * 100 - 11, van_en_wacc - 38000),
                 arrowprops=dict(arrowstyle="->", color="#2E8B57", lw=1.0), fontsize=8, fontweight="bold", color="#1E5E3A")
    ax1.annotate(f"TREMA ({TREMA*100:.2f}%)\n${van_en_trema:,.0f}", xy=(TREMA * 100, van_en_trema),
                 xytext=(TREMA * 100 + 2, van_en_trema + 18000),
                 arrowprops=dict(arrowstyle="->", color="#D35400", lw=1.0), fontsize=8, fontweight="bold", color="#A04000")

    ax1.set_title("(a) Perfil del VAN en el rango 0 % a 40 %")
    ax1.set_xlabel("Tasa de descuento $i$ (%)")
    ax1.set_ylabel("Valor Actual Neto — VAN (MXN)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=7.8)

    # Panel B: Rango extendido 0% a 420% mostrando cruce con VAN = 0 en la TIR
    tasas_ext = np.linspace(0.0, 4.20, 400)
    vans_ext = [calcular_van(flujos_mod, r) for r in tasas_ext]
    ax2.plot(tasas_ext * 100, vans_ext, color="#1B4F72", linewidth=2.0, label="Perfil del VAN(i)")
    ax2.axhline(0, color="black", linewidth=1.0)
    ax2.scatter([WACC * 100, TREMA * 100, tir_exacta_mod * 100], [van_en_wacc, van_en_trema, 0.0],
                color=["#2E8B57", "#D35400", "#B22222"], s=55, zorder=5)
    ax2.axvline(tir_exacta_mod * 100, color="#B22222", linestyle=":", linewidth=1.4, label=f"TIR exacta = {tir_exacta_mod*100:.2f}% (VAN = $0)")

    ax2.annotate(f"TIR = {tir_exacta_mod*100:.2f}%\n(Cruce VAN = $0)",
                 xy=(tir_exacta_mod * 100, 0), xytext=(tir_exacta_mod * 100 - 145, 55000),
                 arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.2), fontsize=8.5, fontweight="bold", color="#8B0000")

    ax2.set_title("(b) Vista completa hasta el cruce en TIR (0 % a 420 %)")
    ax2.set_xlabel("Tasa de descuento $i$ (%)")
    ax2.set_ylabel("Valor Actual Neto — VAN (MXN)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig("fig_perfil_van.pdf")
    plt.savefig("fig_perfil_van.png", dpi=300)
    plt.close(fig)

    # --------------------------------------------------------------------------
    # Figura 3: Sensibilidad por Escenario (Pesimista, Moderado, Optimista)
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    nombres_esc = ["Pesimista\n(Q3 = 8 tiendas)", "Moderado\n(Q3 = 20 tiendas)", "Optimista\n(Q3 = 29 tiendas)"]
    vans_t = [resultados_escenarios[k]["van_trema"] for k in ["Pesimista", "Moderado", "Optimista"]]
    vans_w = [resultados_escenarios[k]["van_wacc"] for k in ["Pesimista", "Moderado", "Optimista"]]

    x = np.arange(len(nombres_esc))
    w = 0.34
    b1 = ax.bar(x - w/2, vans_t, width=w, color="#1B4F72", edgecolor="black", label=f"VAN a la TREMA ({TREMA*100:.2f}%)")
    b2 = ax.bar(x + w/2, vans_w, width=w, color="#2E8B57", edgecolor="black", label=f"VAN al WACC ({WACC*100:.2f}%)")

    for b in b1:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, h + 4000, f"${h:,.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    for b in b2:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, h + 4000, f"${h:,.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(nombres_esc)
    ax.set_ylabel("Valor Actual Neto (MXN)")
    ax.set_title("Comparativa de VAN por Escenario de Mercado (Práctica 2.2 vs. Práctica 2.3)")
    ax.set_ylim(0, 325000)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig("fig_escenarios_sensibilidad.pdf")
    plt.savefig("fig_escenarios_sensibilidad.png", dpi=300)
    plt.close(fig)

    # --------------------------------------------------------------------------
    # Figura 4: Recta numérica ejecutiva de tasas y margen de seguridad (Sección VIII)
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.8, 2.5))
    ax.set_xlim(-15, 415)
    ax.set_ylim(0, 1.05)
    ax.axis("off")

    # Línea principal
    ax.annotate("", xy=(405, 0.48), xytext=(-5, 0.48),
                arrowprops=dict(arrowstyle="->", lw=2.0, color="#2C3E50"))

    # Segmento de margen de seguridad entre TREMA y TIR
    ax.plot([TREMA * 100, tir_exacta_mod * 100], [0.48, 0.48], color="#27AE60", linewidth=5.5, alpha=0.55)
    ax.text((TREMA * 100 + tir_exacta_mod * 100) / 2 + 15, 0.72,
            f"Margen de Seguridad respecto a TREMA: +{(tir_exacta_mod - TREMA)*100:.2f} pp\n"
            f"(Respecto a WACC: +{(tir_exacta_mod - WACC)*100:.2f} pp)",
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1E8449",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#EAFAF1", edgecolor="#27AE60", lw=1.0))

    # Puntos con callouts bien separados para evitar solapamiento
    puntos_callout = [
        (TASA_LIBRE_RIESGO * 100, (-2, 0.14), f"$i_{{rf}}$ (Cetes)\n{TASA_LIBRE_RIESGO*100:.2f}%", "#566573"),
        (WACC * 100, (18, 0.84), f"WACC\n{WACC*100:.2f}%", "#1E8449"),
        (TREMA * 100, (58, 0.14), f"TREMA ($K_e$)\n{TREMA*100:.2f}%", "#D35400"),
        (tir_exacta_mod * 100, (tir_exacta_mod * 100, 0.14), f"TIR del Proyecto\n{tir_exacta_mod*100:.2f}%", "#B22222"),
    ]
    for val_x, (txt_x, txt_y), texto, col in puntos_callout:
        ax.scatter([val_x], [0.48], color=col, s=75, zorder=6)
        ax.annotate(
            texto,
            xy=(val_x, 0.48),
            xytext=(txt_x, txt_y),
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=col,
            arrowprops=dict(arrowstyle="->", color=col, lw=1.1, shrinkA=2, shrinkB=4),
        )

    ax.set_title("Recta Numérica de Tasas de Referencia y Margen de Seguridad Financiero (%)", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig("fig_recta_dictamen.pdf")
    plt.savefig("fig_recta_dictamen.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    generar_graficas()
    print("=" * 78)
    print("RESUMEN DE VERIFICACIÓN FINANCIERA — PRÁCTICA 2.3")
    print("=" * 78)
    print(f"Inversión Inicial (I0):        ${I0:,.2f} MXN")
    print(f"  - Inversión Fija:            ${INVERSION_FIJA:,.2f} MXN (Depreciación 33% = ${DEPRECIACION_ANUAL:,.2f}/año)")
    print(f"  - Inversión Diferida:        ${INVERSION_DIFERIDA:,.2f} MXN")
    print(f"  - Capital de Trabajo:        ${CAPITAL_TRABAJO:,.2f} MXN")
    print(f"Valor de Salvamento (VS Año 3): ${VALOR_SALVAMENTO:,.2f} MXN (Residual fijo ${VALOR_RESIDUAL_FIJO:,.2f} + CT ${CAPITAL_TRABAJO:,.2f})")
    print("-" * 78)
    print(f"Tasa libre de riesgo (Cetes 364d): {TASA_LIBRE_RIESGO*100:.2f}% | Premio al riesgo (p): {PREMIO_RIESGO*100:.2f}%")
    print(f"TREMA (Ke, precios constantes):    {TREMA*100:.2f}% (Nominal Fisher con pi=3.75%: {TREMA_NOMINAL_FISHER*100:.3f}%)")
    print(f"Estructura de Capital:             Socios E = {PROP_CAPITAL_PROPIO*100:.0f}% (${MONTO_CAPITAL_PROPIO:,.2f}) | Deuda D = {PROP_DEUDA*100:.0f}% (${MONTO_DEUDA:,.2f})")
    print(f"Costo Deuda Kd bruto:              {COSTO_DEUDA_BRUTO*100:.2f}% | Kd neto (1-T): {COSTO_DEUDA_NETO*100:.2f}%")
    print(f"WACC exacto:                       {WACC*100:.4f}% ({WACC*100:.2f}%)")
    print("-" * 78)
    for nombre, res in resultados_escenarios.items():
        fl = res["matriz"]["flujos"]
        rec = res["rec"]
        print(f"ESCENARIO {nombre.upper()}:")
        print(f"  Flujos [0, 1, 2, 3]: {[round(x, 2) for x in fl]}")
        print(f"  Suma nominal sin descontar: ${sum(fl):,.2f} MXN")
        print(f"  VAN (TREMA 22.00%):         ${res['van_trema']:,.2f} MXN")
        print(f"  VAN (WACC 16.73%):          ${res['van_wacc']:,.2f} MXN")
        print(f"  TIR exacta:                 {res['tir']*100:.2f}%")
        print(f"  TIRM (fin=WACC, reinv=TREMA): {res['tirm']*100:.2f}%")
        print(f"  PRS (simple):               {rec['prs']:.4f} años ({rec['prs']*12:.2f} meses)")
        print(f"  PRD (descontado a TREMA):   {rec['prd']:.4f} años ({rec['prd']*12:.2f} meses)")
        print(f"  VP Flujos:                  {[round(x, 2) for x in rec['vp_flujos']]}")
        print(f"  VP Acumulado:               {[round(x, 2) for x in rec['acum_desc']]}")
    print("-" * 78)
    print("INTERPOLACIÓN LINEAL DE LA TIR (ESCENARIO MODERADO):")
    print(f"  i1 = {i1_interp*100:.2f}% -> VAN(i1) = ${van_i1:,.2f} MXN")
    print(f"  i2 = {i2_interp*100:.2f}% -> VAN(i2) = ${van_i2:,.2f} MXN")
    print(f"  TIR interpolada = {tir_interpolada*100:.2f}% | TIR exacta = {tir_exacta_mod*100:.2f}% | Error = {error_interp_pp:.4f} pp")
    print("-" * 78)
    print("SENSIBILIDAD DECISIONES DE IGUAL MONTO ($4,500.00 MXN):")
    print(f"  Efecto directo en VAN de reducir I0 en $4,500 (t=0):                +${efecto_van_reducir_i0_puro:,.2f} MXN")
    print(f"  Efecto en VAN de aumentar ingreso Año 3 en $4,500 (antes de ISR):   +${efecto_van_ingreso_anio3_bruto:,.2f} MXN")
    print(f"  Efecto en VAN de aumentar ingreso Año 3 en $4,500 (después de ISR): +${efecto_van_ingreso_anio3_neto:,.2f} MXN")
    print(f"  Efecto neto en matriz (reduciendo I0 y perdiendo escudo dep + VS):  +${delta_van_dec1_completo:,.2f} MXN")
    print("-" * 78)
    print("ALTERNATIVAS MUTUAMENTE EXCLUYENTES:")
    print(f"  Alternativa A (Edge Local propio): I0=${I0:,.2f}, Flujos={flujos_mod[1:]}, VAN(TREMA)=${van_alt_a:,.2f}, TIR={tir_alt_a*100:.2f}%")
    print(f"  Alternativa B (Cloud API 3ros):    I0=${I0_ALT_B:,.2f}, Flujos={flujos_alt_b[1:]}, VAN(TREMA)=${van_alt_b:,.2f}, TIR={tir_alt_b*100:.2f}%")
    print("-" * 78)
    print("VARIANTE ESTRÉS OPERATIVO (Año 1 con 9 meses facturación + Soporte doble en Año 3):")
    print(f"  Flujos: {flujos_estres}")
    print(f"  VAN(TREMA) = ${van_estres_trema:,.2f} | VAN(WACC) = ${van_estres_wacc:,.2f} | TIR = {tir_estres*100:.2f}% | PRD = {rec_estres['prd']:.4f} años")
