#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Práctica 3.1 — Cronograma Calendarizado, Línea Base y Riesgo con Simulación Monte Carlo
Proyecto: Sistema de Visión por Computadora para la Detección de Deterioro en Frutas y Verduras
Equipo 01 — Grupo 7IM1 (Leal Rivera Cristian, Sánchez Pertupe Zahir)
UPIIT - IPN | Formulación y Evaluación de Proyectos Informáticos

Semilla global: SEED = 42
Versiones verificadas del entorno:
  - Python:     3.12+
  - NumPy:      2.4.6
  - SciPy:      1.16.2
  - Matplotlib: 3.10.8
"""

import os
import json
import math
from datetime import date, timedelta

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_p31")

import numpy as np
from scipy.stats import norm, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch, FancyBboxPatch

SEED = 42
N_SIM = 10_000
MULTA_JORNADA = 1_200.00  # MXN por jornada hábil de atraso (5 tiendas piloto)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, "figuras")
os.makedirs(FIG_DIR, exist_ok=True)


# =============================================================================
# 1. CALENDARIO LABORAL (SECCIÓN I)
# =============================================================================
FERIADOS = {
    date(2026, 11, 16): "Conmemoración Revolución Mexicana (3.er lunes de nov., Art. 74 LFT)",
    date(2026, 12, 25): "Navidad (Art. 74 LFT)",
    date(2027, 1, 1):   "Año Nuevo (Art. 74 LFT)",
}

FECHA_ARRANQUE = date(2026, 11, 9)   # Lunes 9 de noviembre de 2026
FECHA_LIMITE_REF = date(2026, 12, 11)  # Viernes 11 de diciembre de 2026


def es_laborable(d: date) -> bool:
    return d.weekday() < 5 and d not in FERIADOS


def construir_calendario(inicio: date, num_jornadas: int = 60) -> list[date]:
    dias = []
    actual = inicio
    while len(dias) < num_jornadas:
        if es_laborable(actual):
            dias.append(actual)
        actual += timedelta(days=1)
    return dias


CALENDARIO = construir_calendario(FECHA_ARRANQUE, 60)


def intervalo_a_fechas(es_val: int, ef_val: int, cal: list[date] = CALENDARIO) -> tuple[date, date]:
    """Convención de clase: intervalo [ES, EF); abre en jornada ES+1 y cierra en jornada EF."""
    if ef_val <= es_val:
        f = cal[max(es_val - 1, 0)]
        return f, f
    return cal[es_val], cal[ef_val - 1]


def jornada_a_fecha_fin(jornada_ef: int, cal: list[date] = CALENDARIO) -> date:
    return cal[jornada_ef - 1]


def fecha_a_jornada(d: date, cal: list[date] = CALENDARIO) -> int:
    return cal.index(d) + 1


# =============================================================================
# 2. RED DE ACTIVIDADES DEL PROYECTO (TRAZABLE A PRÁCTICA 1.1 Y 1.2)
# =============================================================================
# Columnas: (id, nombre, paquete_edt, rol_raci, a, m, b, indices_predecesoras, fuente_riesgo)
ACTIVIDADES = [
    ("A", "Acta, requisitos y aprobación de alcance",   "1.1, 2.1–2.3", "LP",  1, 2, 3, [],       "Disponibilidad de propietarios para firmar alcance"),
    ("B", "Datasets públicos y captura piloto en tienda","3.1–3.2",     "ID",  2, 3, 5, [0],      "Permisos de captura en pasillo y condiciones de luz"),
    ("C", "Etiquetado, limpieza y partición dataset",   "3.3",          "ID",  3, 4, 7, [1],      "Reetiquetado cruzado (>=500 imgs/clase) e imgs borrosas"),
    ("D", "Diseño y entrenamiento modelo YOLO",         "4.1–4.2",      "IML", 4, 5, 9, [2],      "Contención de GPU y ajuste de hiperparámetros (>=3 corridas)"),
    ("E", "Evaluación y validación de métricas (>=90%)", "4.3",         "IML", 1, 2, 3, [3],      "Falsos positivos por reflejos en empaques plásticos"),
    ("F", "Diseño de interfaz UI/UX baja carga",        "5.1",          "UX",  2, 3, 5, [0],      "Iteraciones visuales sobre vistas de monitor e historial"),
    ("G", "Desarrollo backend y API local de ingesta",  "5.3",          "DEV", 4, 5, 9, [0],      "Serialización de inferencias y autenticación por roles (RNF-05)"),
    ("H", "Desarrollo frontend web responsivo",         "5.2",          "DEV", 5, 7, 12,[5, 6],   "Integración asíncrona de video/alertas en tiempo real"),
    ("I", "Módulo de notificaciones correo/push (<=30s)","6.1–6.3",     "DEV", 3, 5, 8, [6],      "Latencia de cola SMTP/push y reglas de umbral crítico"),
    ("J", "Integración cámaras edge y pruebas sistema", "7.1–7.2",      "QA",  2, 3, 5, [4, 7, 8],"Compatibilidad drivers USB/RTSP y recorte ROI anonimizado"),
    ("K", "Pruebas de aceptación con el cliente (UAT)", "7.3",          "QA",  1, 2, 4, [9],      "Agenda del gerente de sucursal y ajustes en sitio"),
    ("L", "Documentación técnica, entrega y cierre",    "8.1–8.3, 1.3", "LP",  1, 2, 3, [10],     "Revisión final de manuales y firma de acta administrativa"),
]

RUTAS = [
    ("R1: A → B → C → D → E → J → K → L", [0, 1, 2, 3, 4, 9, 10, 11]),
    ("R2: A → G → H → J → K → L",         [0, 6, 7, 9, 10, 11]),
    ("R3: A → F → H → J → K → L",         [0, 5, 7, 9, 10, 11]),
    ("R4: A → G → I → J → K → L",         [0, 6, 8, 9, 10, 11]),
]

HITOS = [
    ("H1", "Alcance y arquitectura aprobados",   2,  "Acta de constitución y matriz RNF v1.0 firmadas", "LP y Propietario (CLI)"),
    ("H2", "Modelo YOLO validado (>=90% exact.)",16, "Pesos .pt y matriz de confusión con exactitud >=90% en validación", "Ing. ML (IML) y QA"),
    ("H3", "Sistema edge-web-alertas integrado", 19, "Reporte 100% pruebas integrales aprobadas y alerta <=30 s", "Ing. de Pruebas (QA)"),
    ("H4", "Aceptación del prototipo (UAT)",     23, "Acta de aceptación en vivo firmada y prueba UX <15 min", "Gerente / Propietario (CLI)"),
]

# Caso de validación obligatorio EcoGuardian (Sesión 10)
ECOGUARDIAN = [
    ("A", "Requisitos y arquitectura", 3, 4, 6,  []),
    ("B", "Dataset y etiquetado",      4, 6, 9,  [0]),
    ("C", "Configuración en la nube",  3, 4, 6,  [0]),
    ("D", "Entrenamiento de YOLO",     6, 8, 12, [1]),
    ("E", "API de ingesta",            4, 5, 8,  [2]),
    ("F", "App móvil",                 10,12,16, [2]),
    ("G", "Integración edge–nube",     2, 3, 5,  [3, 4]),
    ("H", "Piloto y aceptación",       1, 2, 4,  [5, 6]),
]

# Paquetes de costo Nivel 2 de la EDT (Práctica 1.1 y 1.3: Base = $9,180.00; Contingencia 1.3 = $918.00; Gestión = $459.90 -> Total = $10,557.90)
COSTOS_EDT = [
    ("EDT 1", "Gestión del Proyecto",                  "LP",  680.0,   780.0,   980.0),
    ("EDT 2", "Elicitación y Análisis de Requisitos",  "LP",  580.0,   650.0,   820.0),
    ("EDT 3", "Recolección y Preparación de Datos",    "ID",  1300.0,  1560.0,  2250.0),
    ("EDT 4", "Desarrollo del Modelo de ML (YOLO)",    "IML", 1650.0,  1950.0,  2900.0),
    ("EDT 5", "Desarrollo de la Aplicación Web",       "DEV", 1550.0,  1820.0,  2550.0),
    ("EDT 6", "Desarrollo del Módulo de Notificaciones","DEV", 780.0,  910.0,   1250.0),
    ("EDT 7", "Integración y Pruebas del Sistema",     "QA",  820.0,   990.0,   1450.0),
    ("EDT 8", "Documentación y Cierre del Proyecto",   "LP",  450.0,   520.0,   680.0),
]


# =============================================================================
# 3. ALGORITMO CPM (PASE ADELANTE Y PASE ATRÁS)
# =============================================================================
def calcular_cpm(duraciones: list[int], preds_lista: list[list[int]]):
    n = len(duraciones)
    es = [0] * n
    ef = [0] * n
    for i in range(n):
        es[i] = 0 if not preds_lista[i] else max(ef[p] for p in preds_lista[i])
        ef[i] = es[i] + duraciones[i]

    t_fin = max(ef)
    succs = [[] for _ in range(n)]
    for i in range(n):
        for p in preds_lista[i]:
            succs[p].append(i)

    lf = [t_fin] * n
    ls = [0] * n
    for i in range(n - 1, -1, -1):
        lf[i] = t_fin if not succs[i] else min(ls[s] for s in succs[i])
        ls[i] = lf[i] - duraciones[i]

    ht = [ls[i] - es[i] for i in range(n)]
    hl = [(t_fin - ef[i]) if not succs[i] else (min(es[s] for s in succs[i]) - ef[i]) for i in range(n)]
    crit = [ht[i] == 0 for i in range(n)]
    return {"es": es, "ef": ef, "ls": ls, "lf": lf, "ht": ht, "hl": hl, "crit": crit, "T": t_fin}


# =============================================================================
# 4. SIMULACIÓN MONTE CARLO Y CÓPULA GAUSSIANA
# =============================================================================
def simular_red(tabla_acts, n_iter: int = N_SIM, seed: int = SEED, usar_max_fusions: bool = True):
    """Sorteo triangular por actividad con semilla fija y pase hacia adelante."""
    np.random.seed(seed)
    n_act = len(tabla_acts)
    # Columnas: a, m, b están en posiciones -4, -3, -2 o según tupla
    durs = np.column_stack([
        np.random.triangular(fila[4], fila[5], fila[6], n_iter)
        if len(fila) > 6 else np.random.triangular(fila[2], fila[3], fila[4], n_iter)
        for fila in tabla_acts
    ])
    preds_list = [fila[7] if len(fila) > 6 else fila[5] for fila in tabla_acts]

    ef = np.zeros_like(durs)
    for i in range(n_act):
        preds = preds_list[i]
        if not preds:
            es = np.zeros(n_iter)
        elif usar_max_fusions:
            es = np.max(ef[:, preds], axis=1)
        else:
            # Sesgo por ignorar el máximo en fusiones (tomar media de predecesoras)
            es = np.mean(ef[:, preds], axis=1)
        ef[:, i] = es + durs[:, i]

    T = np.max(ef, axis=1) if usar_max_fusions else ef[:, -1]
    return durs, ef, T


def inversa_triangular(u: np.ndarray, a: float, m: float, b: float) -> np.ndarray:
    fc = (m - a) / (b - a)
    return np.where(
        u < fc,
        a + np.sqrt(u * (b - a) * (m - a)),
        b - np.sqrt((1.0 - u) * (b - a) * (b - m)),
    )


def simular_copula_gaussiana(tabla_acts, rho: float = 0.6, n_iter: int = N_SIM, seed: int = SEED):
    """Cópula gaussiana equicorrelacionada: z_i = sqrt(rho)*z_0 + sqrt(1-rho)*eps_i."""
    rng = np.random.default_rng(seed)
    n_act = len(tabla_acts)
    z0 = rng.standard_normal((n_iter, 1))
    eps = rng.standard_normal((n_iter, n_act))
    z = np.sqrt(rho) * z0 + np.sqrt(1.0 - rho) * eps
    u = norm.cdf(z)

    durs = np.column_stack([
        inversa_triangular(u[:, i], fila[4], fila[5], fila[6])
        if len(fila) > 6 else inversa_triangular(u[:, i], fila[2], fila[3], fila[4])
        for i, fila in enumerate(tabla_acts)
    ])
    preds_list = [fila[7] if len(fila) > 6 else fila[5] for fila in tabla_acts]

    ef = np.zeros_like(durs)
    for i in range(n_act):
        preds = preds_list[i]
        es = np.zeros(n_iter) if not preds else np.max(ef[:, preds], axis=1)
        ef[:, i] = es + durs[:, i]
    return durs, ef, np.max(ef, axis=1)


def metricas_compromiso(T: np.ndarray, jornada_meta: int, multa_unit: float) -> dict:
    prob = float(np.mean(T <= jornada_meta) * 100.0)
    atrasos = np.maximum(np.ceil(T) - jornada_meta, 0.0)
    atraso_esp = float(np.mean(atrasos))
    multa_esp = atraso_esp * multa_unit
    return {"meta": jornada_meta, "prob": prob, "atraso_esp": atraso_esp, "multa_esp": multa_esp}


# =============================================================================
# 5. GENERACIÓN DE GRÁFICAS Y DIAGRAMAS DE GANTT
# =============================================================================
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
})

COLOR_CRIT = "#922B21"
COLOR_NOCRIT = "#1F618D"
COLOR_SLACK = "#AED6F1"
COLOR_PRON = "#D35400"
COLOR_HITO = "#B7950B"
COLOR_LIM = "#117A65"


ETIQUETAS_CORTAS = [
    "A · Acta, requisitos y alcance",
    "B · Datasets y captura piloto",
    "C · Etiquetado y limpieza dataset",
    "D · Arquitectura y entren. YOLO",
    "E · Evaluación de métricas (≥90%)",
    "F · Diseño de interfaz UI/UX",
    "G · Backend y API local ingesta",
    "H · Frontend web responsivo",
    "I · Módulo notificaciones (≤30 s)",
    "J · Integración cámaras y pruebas",
    "K · Pruebas de aceptación (UAT)",
    "L · Documentación, entrega y cierre",
]


def sombrear_no_laborables(ax, f_ini: date, f_fin: date):
    d = f_ini
    while d <= f_fin:
        if not es_laborable(d):
            color_franja = "#FADBD8" if d in FERIADOS else "#EAECEE"
            ax.axvspan(
                mdates.date2num(d) - 0.5,
                mdates.date2num(d) + 0.5,
                color=color_franja,
                alpha=0.75,
                zorder=0,
            )
        d += timedelta(days=1)


def graficar_gantt_base(cpm_base: dict):
    fig, ax = plt.subplots(figsize=(12.2, 6.4))
    f_min = date(2026, 11, 8)
    f_max = date(2026, 12, 14)
    sombrear_no_laborables(ax, f_min, f_max)

    n = len(ACTIVIDADES)
    y_positions = np.arange(n)[::-1]

    for idx, act in enumerate(ACTIVIDADES):
        y = y_positions[idx]
        es_i, ef_i = cpm_base["es"][idx], cpm_base["ef"][idx]
        ht_i = cpm_base["ht"][idx]
        es_crit = cpm_base["crit"][idx]

        f_s, f_e = intervalo_a_fechas(es_i, ef_i)
        x_start = mdates.date2num(f_s) - 0.4
        width = (mdates.date2num(f_e) + 0.4) - x_start

        color = COLOR_CRIT if es_crit else COLOR_NOCRIT
        ax.barh(y, width, left=x_start, height=0.56, color=color, edgecolor="white", linewidth=0.8, zorder=3)

        # Margen de holgura total en calendario laboral
        if ht_i > 0:
            _, f_lf = intervalo_a_fechas(es_i, ef_i + ht_i)
            s_left = mdates.date2num(f_e) + 0.4
            s_width = (mdates.date2num(f_lf) + 0.4) - s_left
            ax.barh(
                y, s_width, left=s_left, height=0.26,
                color=COLOR_SLACK, edgecolor="#2874A6", hatch="///", alpha=0.85, zorder=2
            )

        ax.text(
            x_start + width / 2, y,
            f"{act[0]} ({act[5]}j)",
            va="center", ha="center", color="white", fontsize=8, fontweight="bold", zorder=4
        )

    # Hitos como rombos de duración cero
    y_hitos = -1.05
    for h_id, h_nom, h_ef, _, _ in HITOS:
        f_h = jornada_a_fecha_fin(h_ef)
        xh = mdates.date2num(f_h) + 0.35
        ax.scatter([xh], [y_hitos], marker="D", s=85, color=COLOR_HITO, edgecolor="#1C2833", linewidth=1.0, zorder=5)
        ax.text(xh, y_hitos - 0.38, f"{h_id}\n({f_h.strftime('%d/%m')})", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#7D6608")

    # Fecha límite de referencia
    x_lim = mdates.date2num(FECHA_LIMITE_REF) + 0.4
    ax.axvline(x_lim, color=COLOR_LIM, linestyle="--", linewidth=1.8, zorder=4)
    ax.text(x_lim - 0.15, n - 0.35, "Fecha límite ref.\n11/dic/2026 (J24)", color=COLOR_LIM, ha="right", va="top", fontsize=8.3, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=COLOR_LIM, alpha=0.92))

    # Feriado etiqueta
    ax.text(mdates.date2num(date(2026, 11, 16)), n - 0.25, "Feriado\n16/nov", color="#922B21", ha="center", va="top", fontsize=7.5, fontweight="bold")

    yticks = list(y_positions) + [y_hitos]
    ylabels = list(ETIQUETAS_CORTAS) + ["Hitos de control (0j)"]
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=8.6)
    ax.set_ylim(-2.55, n + 0.35)
    ax.set_xlim(mdates.date2num(f_min) - 0.5, mdates.date2num(f_max) + 0.5)

    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%b"))
    plt.xticks(rotation=35, ha="right", fontsize=8)
    ax.grid(axis="x", linestyle=":", alpha=0.5, zorder=1)
    ax.set_title("Diagrama de Gantt — Línea Base v1.0 (Arranque: 09/nov/2026 | Fin base: 10/dic/2026, 23 jornadas)")

    leyenda = [
        Patch(facecolor=COLOR_CRIT, label="Actividad crítica (HT = 0)"),
        Patch(facecolor=COLOR_NOCRIT, label="Actividad no crítica (HT > 0)"),
        Patch(facecolor=COLOR_SLACK, edgecolor="#2874A6", hatch="///", label="Margen de holgura total (HT)"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=COLOR_HITO, markeredgecolor="#1C2833", markersize=8, label="Hito verificable (duración 0)"),
        Patch(facecolor="#EAECEE", label="Fin de semana (inhábil)"),
        Patch(facecolor="#FADBD8", label="Feriado oficial (16/nov/2026)"),
        plt.Line2D([0], [0], color=COLOR_LIM, linestyle="--", linewidth=1.8, label="Fecha límite (11/dic/2026)"),
    ]
    ax.legend(handles=leyenda, loc="lower left", bbox_to_anchor=(0.0, -0.23), ncol=4, fontsize=8, frameon=True)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"gantt_linea_base.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def exportar_mermaid_gantt(cpm_base: dict):
    lineas = [
        "gantt",
        "    title Línea Base v1.0 — Sistema de Visión por Computadora (UPIIT-IPN)",
        "    dateFormat  YYYY-MM-DD",
        "    axisFormat  %d/%m",
        "    excludes    weekends, 2026-11-16",
        "",
        "    section Ruta Crítica y Red",
    ]
    for idx, act in enumerate(ACTIVIDADES):
        f_s, f_e = intervalo_a_fechas(cpm_base["es"][idx], cpm_base["ef"][idx])
        tag = "crit, " if cpm_base["crit"][idx] else ""
        lineas.append(f"    {act[0]} - {act[1]} :{tag}{act[0].lower()}, {f_s.isoformat()}, {act[5]}d")
    lineas.append("")
    lineas.append("    section Hitos")
    for h_id, h_nom, h_ef, _, _ in HITOS:
        f_h = jornada_a_fecha_fin(h_ef)
        lineas.append(f"    {h_id} {h_nom} :milestone, {h_id.lower()}, {f_h.isoformat()}, 0d")
    with open(os.path.join(FIG_DIR, "gantt_linea_base.mmd"), "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")


def graficar_gantt_incidente_a(cpm_base: dict, cpm_inc_a: dict):
    fig, ax = plt.subplots(figsize=(12.2, 5.9))
    f_min = date(2026, 11, 8)
    f_max = date(2026, 12, 16)
    sombrear_no_laborables(ax, f_min, f_max)

    n = len(ACTIVIDADES)
    y_positions = np.arange(n)[::-1]

    for idx, act in enumerate(ACTIVIDADES):
        y = y_positions[idx]
        f_sb, f_eb = intervalo_a_fechas(cpm_base["es"][idx], cpm_base["ef"][idx])
        xb = mdates.date2num(f_sb) - 0.4
        wb = (mdates.date2num(f_eb) + 0.4) - xb

        f_sp, f_ep = intervalo_a_fechas(cpm_inc_a["es"][idx], cpm_inc_a["ef"][idx])
        xp = mdates.date2num(f_sp) - 0.4
        wp = (mdates.date2num(f_ep) + 0.4) - xp

        desplazada = (cpm_inc_a["ef"][idx] != cpm_base["ef"][idx])
        ax.barh(y + 0.17, wb, left=xb, height=0.30, color="#5D6D7E", alpha=0.85, label="Base" if idx == 0 else "", zorder=3)
        color_p = COLOR_PRON if desplazada else "#2E86C1"
        ax.barh(y - 0.17, wp, left=xp, height=0.30, color=color_p, alpha=0.95, zorder=3)

        if desplazada:
            ax.text(xp + wp + 0.18, y - 0.17, f"→ {f_ep.strftime('%d/%m')}", va="center", ha="left", fontsize=7.6, fontweight="bold", color=COLOR_PRON)

    x_lim = mdates.date2num(FECHA_LIMITE_REF) + 0.4
    ax.axvline(x_lim, color=COLOR_LIM, linestyle="--", linewidth=1.7, zorder=4)
    ax.text(x_lim - 0.15, n - 0.3, "Fecha límite\n11/dic/2026", color=COLOR_LIM, ha="right", va="top", fontsize=8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=COLOR_LIM))

    f_fin_p = jornada_a_fecha_fin(cpm_inc_a["T"])
    x_fin_p = mdates.date2num(f_fin_p) + 0.4
    ax.axvline(x_fin_p, color=COLOR_PRON, linestyle="-.", linewidth=1.6, zorder=4)
    ax.text(x_fin_p - 0.15, 5.6, f"Nuevo fin pronóstico\n{f_fin_p.strftime('%d/%m/%Y')} (J25)", color=COLOR_PRON, ha="right", va="center", fontsize=8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF5E7", edgecolor=COLOR_PRON))

    ax.set_yticks(y_positions)
    ax.set_yticklabels(ETIQUETAS_CORTAS, fontsize=8.6)
    ax.set_xlim(mdates.date2num(f_min) - 0.5, mdates.date2num(f_max) + 1.2)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%b"))
    plt.xticks(rotation=35, ha="right", fontsize=8)
    ax.grid(axis="x", linestyle=":", alpha=0.5, zorder=1)
    ax.set_title("Control del Cronograma — Incidente A: Atraso de +2 jornadas hábiles en D (Línea Base v1.0 vs. Pronóstico)")

    leyenda = [
        Patch(facecolor="#5D6D7E", label="Línea Base v1.0 congelada (fin: jue 10/dic, 23j)"),
        Patch(facecolor=COLOR_PRON, label="Pronóstico desplazado por Incidente A (+2j hábiles = +4d naturales → lun 14/dic)"),
        Patch(facecolor="#2E86C1", label="Pronóstico sin cambio respecto a Línea Base"),
        plt.Line2D([0], [0], color=COLOR_LIM, linestyle="--", linewidth=1.7, label="Fecha límite ref. (vie 11/dic)"),
    ]
    ax.legend(handles=leyenda, loc="lower left", bbox_to_anchor=(0.0, -0.22), ncol=2, fontsize=8.2, frameon=True)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"gantt_incidente_A.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def graficar_histograma_curva_s(T: np.ndarray, t_base: float, p50: float, p80: float, p95: float):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))

    # Panel (a): Histograma
    ax1.hist(T, bins=42, color="#2874A6", edgecolor="white", alpha=0.82, density=False)
    ax1.axvline(t_base, color=COLOR_CRIT, linestyle="--", linewidth=1.8, label=f"Línea base: {t_base:.0f} j (P={np.mean(T<=t_base)*100:.1f}%)")
    ax1.axvline(24.0, color=COLOR_LIM, linestyle="-.", linewidth=1.7, label=f"Fecha límite: 24 j (P={np.mean(T<=24)*100:.1f}%)")
    ax1.axvline(p50, color="#1F618D", linestyle="-", linewidth=1.6, label=f"P50: {p50:.2f} j")
    ax1.axvline(p80, color="#D35400", linestyle="-", linewidth=1.8, label=f"P80: {p80:.2f} j")
    ax1.axvline(p95, color="#6C3483", linestyle=":", linewidth=1.8, label=f"P95: {p95:.2f} j")
    ax1.set_title("(a) Histograma de duración total T (N = 10,000)")
    ax1.set_xlabel("Duración total T (jornadas hábiles)")
    ax1.set_ylabel("Frecuencia (iteraciones)")
    ax1.grid(alpha=0.3, linestyle=":")
    ax1.legend(fontsize=7.8, loc="upper right")

    # Panel (b): Curva S
    t_sorted = np.sort(T)
    cdf = np.arange(1, len(t_sorted) + 1) / len(t_sorted) * 100.0
    ax2.plot(t_sorted, cdf, color="#1B4F72", linewidth=2.2, label="Curva S simulada (Monte Carlo)")
    for val, perc, col, etiq in [
        (t_base, np.mean(T <= t_base) * 100, COLOR_CRIT, f"Base 23j ({np.mean(T<=t_base)*100:.1f}%)"),
        (24.0, np.mean(T <= 24) * 100, COLOR_LIM, f"Límite 24j ({np.mean(T<=24)*100:.1f}%)"),
        (p80, 80.0, "#D35400", f"P80 = {p80:.2f}j"),
        (p95, 95.0, "#6C3483", f"P95 = {p95:.2f}j"),
    ]:
        ax2.scatter([val], [perc], color=col, s=42, zorder=5)
        ax2.axhline(perc, color=col, linestyle=":", alpha=0.45)
        ax2.axvline(val, color=col, linestyle=":", alpha=0.45)

    ax2.annotate(f"P80 = {p80:.2f} j\n(Reserva = 5 j → J28)", xy=(p80, 80), xytext=(p80 + 1.1, 66),
                 arrowprops=dict(arrowstyle="->", color="#D35400"), fontsize=8, fontweight="bold", color="#D35400")
    ax2.annotate(f"Línea base (23 j)\nP = {np.mean(T<=23)*100:.2f}%", xy=(23, np.mean(T <= 23) * 100), xytext=(24.3, 12),
                 arrowprops=dict(arrowstyle="->", color=COLOR_CRIT), fontsize=8, fontweight="bold", color=COLOR_CRIT)

    ax2.set_title("(b) Curva S de probabilidad acumulada P(T ≤ t)")
    ax2.set_xlabel("Duración total T (jornadas hábiles)")
    ax2.set_ylabel("Probabilidad acumulada (%)")
    ax2.set_ylim(0, 102)
    ax2.grid(alpha=0.35, linestyle=":")
    ax2.legend(fontsize=8.2, loc="lower right")

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"mc_histograma_curva_s.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def graficar_tornado_spearman(correlaciones: list[tuple], cpm_base: dict):
    mapa_corto = {a[0]: ETIQUETAS_CORTAS[i] for i, a in enumerate(ACTIVIDADES)}
    orden = sorted(correlaciones, key=lambda x: x[2])
    etiquetas = [mapa_corto[c[0]] for c in orden]
    valores = [c[2] for c in orden]
    colores = [COLOR_CRIT if c[3] else COLOR_NOCRIT for c in orden]

    fig, ax = plt.subplots(figsize=(9.6, 4.9))
    bars = ax.barh(etiquetas, valores, color=colores, edgecolor="white", height=0.62)
    ax.axvline(0, color="#1C2833", linewidth=0.9)

    for b, val in zip(bars, valores):
        offset = 0.012 if val >= 0 else -0.012
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, b.get_y() + b.get_height() / 2, f"{val:+.3f}", va="center", ha=ha, fontsize=8.2, fontweight="bold")

    ax.set_xlim(min(valores) - 0.08, max(valores) + 0.09)
    ax.set_xlabel("Coeficiente de correlación de rangos de Spearman ρ(dᵢ, T)")
    ax.set_title("Análisis de Sensibilidad — Gráfico de Tornado (Correlación de Spearman con T)")
    ax.grid(axis="x", linestyle=":", alpha=0.45)

    leyenda = [
        Patch(facecolor=COLOR_CRIT, label="En ruta crítica determinista (Práctica 1.2)"),
        Patch(facecolor=COLOR_NOCRIT, label="Fuera de la ruta crítica determinista"),
    ]
    ax.legend(handles=leyenda, loc="lower right", fontsize=8.5)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"mc_tornado_spearman.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def graficar_comparativa_riesgo_y_costo(T_ind: np.ndarray, T_cop: np.ndarray, T_mit: np.ndarray, costos_tot: np.ndarray, costo_base: float, p80_costo: float):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5))

    for arr, lbl, col, ls in [
        (T_ind, f"Base independiente (P80={np.percentile(T_ind,80):.2f}j)", "#1F618D", "-"),
        (T_cop, f"Cópula gaussiana ρ=0.6 (P80={np.percentile(T_cop,80):.2f}j)", "#922B21", "--"),
        (T_mit, f"Post-mitigación D y C (P80={np.percentile(T_mit,80):.2f}j)", "#1E8449", "-."),
    ]:
        s = np.sort(arr)
        y = np.arange(1, len(s) + 1) / len(s) * 100.0
        ax1.plot(s, y, label=lbl, color=col, linestyle=ls, linewidth=2.0)

    ax1.axvline(24.0, color="#566573", linestyle=":", linewidth=1.4, label="Fecha límite ref. (24j)")
    ax1.axhline(80.0, color="#ABB2B9", linestyle=":", linewidth=1.1)
    ax1.set_title("(a) Comparativa de Curvas S: Independencia, Cópula y Mitigación")
    ax1.set_xlabel("Duración total T (jornadas hábiles)")
    ax1.set_ylabel("Probabilidad acumulada (%)")
    ax1.grid(alpha=0.35, linestyle=":")
    ax1.legend(fontsize=7.8, loc="lower right")

    ax2.hist(costos_tot, bins=40, color="#117A65", edgecolor="white", alpha=0.82)
    ax2.axvline(costo_base, color="#1C2833", linestyle="--", linewidth=1.7, label=f"Presupuesto base: ${costo_base:,.0f}")
    ax2.axvline(10_098.0, color="#2874A6", linestyle="-.", linewidth=1.7, label="Línea base P1.3 ($10,098)")
    ax2.axvline(p80_costo, color="#D35400", linestyle="-", linewidth=1.9, label=f"P80 Monte Carlo: ${p80_costo:,.2f}")
    ax2.axvline(10_557.90, color="#6C3483", linestyle=":", linewidth=1.8, label="Presupuesto autorizado P1.3 ($10,557.90)")
    ax2.set_title("(b) Simulación Monte Carlo del Costo Total EDT (MXN)")
    ax2.set_xlabel("Costo directo total simulado (MXN)")
    ax2.set_ylabel("Frecuencia (iteraciones)")
    ax2.grid(alpha=0.35, linestyle=":")
    ax2.legend(fontsize=7.6, loc="upper right")

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"mc_comparativa_riesgo_costo.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 6. EJECUCIÓN PRINCIPAL Y REPORTE DE RESULTADOS
# =============================================================================
def main():
    resultados = {}

    # --- SECCIÓN I: Verificación obligatoria del calendario ---
    f_ini_23, f_fin_23 = intervalo_a_fechas(0, 23)
    j_vie13 = fecha_a_jornada(date(2026, 11, 13))  # Jornada 5
    f_ini_3, f_fin_3 = intervalo_a_fechas(j_vie13 - 1, j_vie13 - 1 + 3)
    assert f_fin_23 == date(2026, 12, 10), f"Error verificación 23j: {f_fin_23}"
    assert f_fin_3 == date(2026, 11, 18), f"Error verificación 3j: {f_fin_3}"

    resultados["verificacion_calendario"] = {
        "caso_23j_inicio": f_ini_23.isoformat(),
        "caso_23j_fin": f_fin_23.isoformat(),
        "caso_3j_inicio": f_ini_3.isoformat(),
        "caso_3j_fin": f_fin_3.isoformat(),
        "jornada_limite_11dic": fecha_a_jornada(FECHA_LIMITE_REF),
    }

    # CPM Línea Base v1.0
    m_base = [a[5] for a in ACTIVIDADES]
    preds_proy = [a[7] for a in ACTIVIDADES]
    cpm_base = calcular_cpm(m_base, preds_proy)

    tabla_sec1 = []
    for i, a in enumerate(ACTIVIDADES):
        fi, ff = intervalo_a_fechas(cpm_base["es"][i], cpm_base["ef"][i])
        tabla_sec1.append({
            "id": a[0], "nombre": a[1], "edt": a[2], "rol": a[3],
            "m": a[5], "es": cpm_base["es"][i], "ef": cpm_base["ef"][i],
            "ls": cpm_base["ls"][i], "lf": cpm_base["lf"][i],
            "fecha_inicio": fi.isoformat(), "fecha_fin": ff.isoformat(),
            "ht": cpm_base["ht"][i], "hl": cpm_base["hl"][i], "critica": cpm_base["crit"][i],
        })
    resultados["cpm_base"] = cpm_base
    resultados["tabla_sec1"] = tabla_sec1

    # --- SECCIÓN II: Incidentes A y B ---
    # Incidente A: actividad crítica de mayor duración (D, índice 3, m=5) +2 jornadas -> 7
    m_inc_a = list(m_base)
    m_inc_a[3] += 2
    cpm_inc_a = calcular_cpm(m_inc_a, preds_proy)
    desplazadas_a = [
        ACTIVIDADES[i][0] for i in range(len(ACTIVIDADES))
        if (cpm_inc_a["es"][i] != cpm_base["es"][i] or cpm_inc_a["ef"][i] != cpm_base["ef"][i])
    ]

    # Incidente B: actividad no crítica G (índice 6, HT=2) se atrasa HT + 1 = 3 jornadas -> 8
    m_inc_b = list(m_base)
    m_inc_b[6] += cpm_base["ht"][6] + 1
    cpm_inc_b = calcular_cpm(m_inc_b, preds_proy)
    desplazadas_b = [
        ACTIVIDADES[i][0] for i in range(len(ACTIVIDADES))
        if (cpm_inc_b["es"][i] != cpm_base["es"][i] or cpm_inc_b["ef"][i] != cpm_base["ef"][i])
    ]

    resultados["incidentes"] = {
        "inc_A_T": cpm_inc_a["T"],
        "inc_A_fin": jornada_a_fecha_fin(cpm_inc_a["T"]).isoformat(),
        "inc_A_dias_nat": (jornada_a_fecha_fin(cpm_inc_a["T"]) - jornada_a_fecha_fin(cpm_base["T"])).days,
        "inc_A_desplazadas": desplazadas_a,
        "inc_B_T": cpm_inc_b["T"],
        "inc_B_fin": jornada_a_fecha_fin(cpm_inc_b["T"]).isoformat(),
        "inc_B_desplazadas": desplazadas_b,
    }

    # --- SECCIÓN III: Estimaciones de tres puntos y tres medias en Ruta Crítica ---
    idx_rc = [0, 1, 2, 3, 4, 9, 10, 11]
    suma_modas_rc = sum(ACTIVIDADES[i][5] for i in idx_rc)
    media_pert_rc = sum((ACTIVIDADES[i][4] + 4 * ACTIVIDADES[i][5] + ACTIVIDADES[i][6]) / 6.0 for i in idx_rc)
    media_tri_rc = sum((ACTIVIDADES[i][4] + ACTIVIDADES[i][5] + ACTIVIDADES[i][6]) / 3.0 for i in idx_rc)
    var_pert_rc = sum(((ACTIVIDADES[i][6] - ACTIVIDADES[i][4]) / 6.0) ** 2 for i in idx_rc)
    sd_pert_rc = math.sqrt(var_pert_rc)

    resultados["tres_medias_rc"] = {
        "suma_modas": suma_modas_rc,
        "pert": media_pert_rc,
        "triangular": media_tri_rc,
        "var_pert": var_pert_rc,
        "sd_pert": sd_pert_rc,
        "pert_p_le_23": float(norm.cdf((23.0 - media_pert_rc) / sd_pert_rc) * 100.0),
        "pert_p_le_24": float(norm.cdf((24.0 - media_pert_rc) / sd_pert_rc) * 100.0),
    }

    # --- SECCIÓN IV: Validación EcoGuardian y Simulación Monte Carlo del Proyecto ---
    _, _, T_eco = simular_red(ECOGUARDIAN, n_iter=N_SIM, seed=SEED)
    eco_val = {
        "media": float(np.mean(T_eco)),
        "p50": float(np.percentile(T_eco, 50)),
        "p80": float(np.percentile(T_eco, 80)),
        "p_le_23": float(np.mean(T_eco <= 23.0) * 100.0),
        "multa_23": metricas_compromiso(T_eco, 23, 15_000.0),
        "multa_26": metricas_compromiso(T_eco, 26, 15_000.0),
    }
    resultados["ecoguardian_base"] = eco_val

    durs_mc, ef_mc, T_mc = simular_red(ACTIVIDADES, n_iter=N_SIM, seed=SEED, usar_max_fusions=True)
    _, _, T_sin_max = simular_red(ACTIVIDADES, n_iter=N_SIM, seed=SEED, usar_max_fusions=False)
    # También suma solo de la ruta crítica determinista en las mismas 10,000 muestras
    T_solo_rc = np.sum(durs_mc[:, idx_rc], axis=1)

    cota_min_opt = max(sum(ACTIVIDADES[i][4] for i in r_idx) for _, r_idx in RUTAS)
    cota_max_pes = max(sum(ACTIVIDADES[i][6] for i in r_idx) for _, r_idx in RUTAS)
    assert T_mc.min() >= cota_min_opt and T_mc.max() <= cota_max_pes

    p50, p80, p90, p95 = [float(np.percentile(T_mc, q)) for q in (50, 80, 90, 95)]
    resultados["mc_proyecto"] = {
        "min": float(T_mc.min()),
        "media": float(T_mc.mean()),
        "std": float(T_mc.std(ddof=1)),
        "max": float(T_mc.max()),
        "p50": p50, "p80": p80, "p90": p90, "p95": p95,
        "p_le_23": float(np.mean(T_mc <= 23.0) * 100.0),
        "p_le_24": float(np.mean(T_mc <= 24.0) * 100.0),
        "cota_min_opt": cota_min_opt,
        "cota_max_pes": cota_max_pes,
        "media_sin_max_prom": float(T_sin_max.mean()),
        "p80_sin_max_prom": float(np.percentile(T_sin_max, 80)),
        "media_solo_rc": float(T_solo_rc.mean()),
        "p80_solo_rc": float(np.percentile(T_solo_rc, 80)),
    }

    # --- SECCIÓN V: Índice de criticidad y Tornado de Spearman ---
    dur_rutas = np.column_stack([np.sum(durs_mc[:, r_idx], axis=1) for _, r_idx in RUTAS])
    ganadora = np.argmax(dur_rutas, axis=1)
    criticidad_rutas = [
        {"ruta": nom, "indice_pct": float(np.mean(ganadora == k) * 100.0)}
        for k, (nom, _) in enumerate(RUTAS)
    ]
    correlaciones = []
    for i, a in enumerate(ACTIVIDADES):
        rho_s, _ = spearmanr(durs_mc[:, i], T_mc)
        correlaciones.append((a[0], a[1], float(rho_s), cpm_base["crit"][i]))

    resultados["criticidad_rutas"] = criticidad_rutas
    resultados["spearman"] = [
        {"id": c[0], "nombre": c[1], "rho": c[2], "crit_det": c[3]}
        for c in sorted(correlaciones, key=lambda z: abs(z[2]), reverse=True)
    ]

    # --- SECCIÓN VI: Reserva y tabla de compromiso ---
    res_p80 = int(math.ceil(p80 - cpm_base["T"]))
    res_p90 = int(math.ceil(p90 - cpm_base["T"]))
    j_p80 = cpm_base["T"] + res_p80
    j_p90 = cpm_base["T"] + res_p90

    tabla_compromiso = []
    for etiq, j_meta in [
        ("Línea base v1.0 (sin reserva)", 23),
        ("Fecha límite de referencia cliente", 24),
        ("Compromiso intermedio (+3 j)", 26),
        ("Fecha con reserva P80 (+5 j)", j_p80),
        ("Fecha con reserva P90 (+6 j)", j_p90),
    ]:
        mc_m = metricas_compromiso(T_mc, j_meta, MULTA_JORNADA)
        mc_m["etiqueta"] = etiq
        mc_m["fecha"] = jornada_a_fecha_fin(j_meta).isoformat()
        tabla_compromiso.append(mc_m)

    resultados["reservas_y_contrato"] = {
        "reserva_p80_j": res_p80,
        "jornada_p80": j_p80,
        "fecha_p80": jornada_a_fecha_fin(j_p80).isoformat(),
        "reserva_p90_j": res_p90,
        "jornada_p90": j_p90,
        "fecha_p90": jornada_a_fecha_fin(j_p90).isoformat(),
        "tabla_compromiso": tabla_compromiso,
    }

    # --- SECCIÓN VII: Robustez (20 semillas para N=100, 1000, 10000 y Cópula ρ=0.6) ---
    semillas_20 = [42 + 7 * k for k in range(20)]
    efecto_N = {}
    for n_prueba in (100, 1_000, 10_000):
        p80s = []
        for s in semillas_20:
            _, _, t_sub = simular_red(ACTIVIDADES, n_iter=n_prueba, seed=s)
            p80s.append(float(np.percentile(t_sub, 80)))
        efecto_N[str(n_prueba)] = {
            "media_p80": float(np.mean(p80s)),
            "min_p80": float(np.min(p80s)),
            "max_p80": float(np.max(p80s)),
            "rango_p80": float(np.max(p80s) - np.min(p80s)),
            "std_p80": float(np.std(p80s, ddof=1)),
        }

    _, _, T_eco_cop = simular_copula_gaussiana(ECOGUARDIAN, rho=0.6, n_iter=N_SIM, seed=SEED)
    _, _, T_proy_cop = simular_copula_gaussiana(ACTIVIDADES, rho=0.6, n_iter=N_SIM, seed=SEED)
    p80_cop = float(np.percentile(T_proy_cop, 80))
    p95_cop = float(np.percentile(T_proy_cop, 95))

    resultados["robustez"] = {
        "efecto_N": efecto_N,
        "ecoguardian_copula": {
            "media": float(T_eco_cop.mean()),
            "std": float(T_eco_cop.std(ddof=1)),
            "p80": float(np.percentile(T_eco_cop, 80)),
            "p95": float(np.percentile(T_eco_cop, 95)),
        },
        "proyecto_copula": {
            "media": float(T_proy_cop.mean()),
            "std": float(T_proy_cop.std(ddof=1)),
            "p80": p80_cop,
            "p95": p95_cop,
            "reserva_p80_j": int(math.ceil(p80_cop - cpm_base["T"])),
            "fecha_p80_cop": jornada_a_fecha_fin(cpm_base["T"] + int(math.ceil(p80_cop - cpm_base["T"]))).isoformat(),
        },
    }

    # --- SECCIÓN VIII: Respuestas al riesgo y simulación posterior ---
    # Mitigar D (4,5,9 -> 3,4,6; GPU cloud dedicada L4: $350 MXN) y C (3,4,7 -> 2,3,5; pre-etiquetado asistido: $300 MXN)
    acts_mit = list(ACTIVIDADES)
    acts_mit[2] = ("C", ACTIVIDADES[2][1], "3.3", "ID", 2, 3, 5, [1], ACTIVIDADES[2][8])
    acts_mit[3] = ("D", ACTIVIDADES[3][1], "4.1–4.2", "IML", 3, 4, 6, [2], ACTIVIDADES[3][8])
    cpm_mit = calcular_cpm([a[5] for a in acts_mit], preds_proy)
    _, _, T_mit = simular_red(acts_mit, n_iter=N_SIM, seed=SEED)

    p80_mit = float(np.percentile(T_mit, 80))
    p90_mit = float(np.percentile(T_mit, 90))
    res_mit_vs_base_v1 = max(int(math.ceil(p80_mit - cpm_base["T"])), 0)
    res_mit_vs_nueva_base = int(math.ceil(p80_mit - cpm_mit["T"]))
    costo_mitigacion = 350.0 + 300.0  # $650.00 MXN

    comp_mit_24 = metricas_compromiso(T_mit, 24, MULTA_JORNADA)
    comp_base_24 = metricas_compromiso(T_mc, 24, MULTA_JORNADA)
    comp_mit_26 = metricas_compromiso(T_mit, 26, MULTA_JORNADA)
    comp_base_26 = metricas_compromiso(T_mc, 26, MULTA_JORNADA)
    comp_mit_28 = metricas_compromiso(T_mit, 28, MULTA_JORNADA)
    comp_base_28 = metricas_compromiso(T_mc, 28, MULTA_JORNADA)

    resultados["mitigacion"] = {
        "costo_total_mit": costo_mitigacion,
        "nuevo_T_cpm": cpm_mit["T"],
        "media_mit": float(T_mit.mean()),
        "std_mit": float(T_mit.std(ddof=1)),
        "p80_mit": p80_mit,
        "p90_mit": p90_mit,
        "res_vs_v1": res_mit_vs_base_v1,
        "res_vs_nueva_base": res_mit_vs_nueva_base,
        "fecha_p80_mit": jornada_a_fecha_fin(int(math.ceil(p80_mit))).isoformat(),
        "meta_24_antes": comp_base_24, "meta_24_despues": comp_mit_24,
        "ahorro_multa_24": comp_base_24["multa_esp"] - comp_mit_24["multa_esp"],
        "meta_26_antes": comp_base_26, "meta_26_despues": comp_mit_26,
        "ahorro_multa_26": comp_base_26["multa_esp"] - comp_mit_26["multa_esp"],
        "meta_28_antes": comp_base_28, "meta_28_despues": comp_mit_28,
        "ahorro_multa_28": comp_base_28["multa_esp"] - comp_mit_28["multa_esp"],
    }

    # --- SECCIÓN IX: Extensión al costo (EDT) y recálculo del VAN (Práctica 2.3) ---
    np.random.seed(SEED)
    matriz_costos = np.column_stack([
        np.random.triangular(c[3], c[4], c[5], N_SIM) for c in COSTOS_EDT
    ])
    costos_tot = np.sum(matriz_costos, axis=1)
    presupuesto_base = sum(c[4] for c in COSTOS_EDT)  # $9,180.00 MXN
    reserva_p13 = 918.00                              # 10% en Práctica 1.3
    reserva_gestion_p13 = 459.90                      # Total autorizado P1.3 = $10,557.90
    p50_costo = float(np.percentile(costos_tot, 50))
    p80_costo = float(np.percentile(costos_tot, 80))
    p90_costo = float(np.percentile(costos_tot, 90))
    p95_costo = float(np.percentile(costos_tot, 95))
    reserva_mc_costo = p80_costo - presupuesto_base
    delta_reserva_costo = reserva_mc_costo - reserva_p13

    # Impacto sobre I0 y VAN de la Práctica 2.3:
    # I0 original (Práctica 2.3) = $11,764.80 MXN
    # Incremento en I0 (Inversión Diferida preoperativa): diferencial de reserva de costo MC + presupuesto de mitigación ($650.00)
    i0_original = 11_764.80
    delta_i0 = delta_reserva_costo + costo_mitigacion
    i0_actualizado = round(i0_original + delta_i0, 2)

    flujos_p23 = [27_074.03, 78_174.03, 182_457.30]
    trema = 0.2200
    wacc = 0.167280

    vp_trema = sum(f / ((1.0 + trema) ** (t + 1)) for t, f in enumerate(flujos_p23))
    vp_wacc = sum(f / ((1.0 + wacc) ** (t + 1)) for t, f in enumerate(flujos_p23))

    van_trema_orig = vp_trema - i0_original
    van_wacc_orig = vp_wacc - i0_original
    van_trema_nuevo = vp_trema - i0_actualizado
    van_wacc_nuevo = vp_wacc - i0_actualizado

    # Cálculo numérico rápido de nueva TIR por bisección
    lo, hi = 0.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val = -i0_actualizado + sum(f / ((1.0 + mid) ** (t + 1)) for t, f in enumerate(flujos_p23))
        if val > 0:
            lo = mid
        else:
            hi = mid
    tir_nueva = 0.5 * (lo + hi) * 100.0
    prd_nuevo = i0_actualizado / (flujos_p23[0] / (1.0 + trema))

    resultados["costo_y_van"] = {
        "presupuesto_base": presupuesto_base,
        "reserva_p13": reserva_p13,
        "autorizado_p13": presupuesto_base + reserva_p13 + reserva_gestion_p13,
        "min_costo": float(costos_tot.min()),
        "media_costo": float(costos_tot.mean()),
        "std_costo": float(costos_tot.std(ddof=1)),
        "p50_costo": p50_costo,
        "p80_costo": p80_costo,
        "p90_costo": p90_costo,
        "p95_costo": p95_costo,
        "max_costo": float(costos_tot.max()),
        "reserva_mc_costo": reserva_mc_costo,
        "delta_reserva_costo": delta_reserva_costo,
        "i0_original": i0_original,
        "delta_i0": delta_i0,
        "i0_actualizado": i0_actualizado,
        "van_trema_orig": van_trema_orig,
        "van_trema_nuevo": van_trema_nuevo,
        "van_wacc_orig": van_wacc_orig,
        "van_wacc_nuevo": van_wacc_nuevo,
        "tir_nueva_pct": tir_nueva,
        "prd_nuevo_anios": prd_nuevo,
    }

    # --- GENERAR TODAS LAS FIGURAS Y CÓDIGO MERMAID ---
    graficar_gantt_base(cpm_base)
    exportar_mermaid_gantt(cpm_base)
    graficar_gantt_incidente_a(cpm_base, cpm_inc_a)
    graficar_histograma_curva_s(T_mc, cpm_base["T"], p50, p80, p95)
    graficar_tornado_spearman(correlaciones, cpm_base)
    graficar_comparativa_riesgo_y_costo(T_mc, T_proy_cop, T_mit, costos_tot, presupuesto_base, p80_costo)

    # Impresión estructurada en consola
    print("=" * 76)
    print("PRÁCTICA 3.1 — RESUMEN EJECUTIVO DE SIMULACIÓN Y VERIFICACIONES (SEED = 42)")
    print("=" * 76)
    print(f"[1] Verificación Calendario 23j (09/nov): {f_fin_23} | 3j (13/nov): {f_fin_3}")
    print(f"[2] Línea Base v1.0: T = {cpm_base['T']} jornadas -> Fin: {jornada_a_fecha_fin(cpm_base['T'])}")
    print(f"[3] Incidente A (D +2j): T = {cpm_inc_a['T']}j -> Fin: {resultados['incidentes']['inc_A_fin']} (+{resultados['incidentes']['inc_A_dias_nat']} días nat.)")
    print(f"    Incidente B (G +3j): T = {cpm_inc_b['T']}j -> Fin: {resultados['incidentes']['inc_B_fin']}")
    print(f"[4] EcoGuardian validación: media={eco_val['media']:.2f}, P50={eco_val['p50']:.2f}, P80={eco_val['p80']:.2f}, P(T<=23)={eco_val['p_le_23']:.2f}%")
    print(f"    EcoGuardian multas ($15k): J23 atraso={eco_val['multa_23']['atraso_esp']:.2f}j (${eco_val['multa_23']['multa_esp']:,.0f}) | J26 P={eco_val['multa_26']['prob']:.1f}%, atraso={eco_val['multa_26']['atraso_esp']:.2f}j (${eco_val['multa_26']['multa_esp']:,.0f})")
    print(f"[5] Proyecto MC (N=10,000): media={T_mc.mean():.2f}, std={T_mc.std(ddof=1):.2f}, P50={p50:.2f}, P80={p80:.2f}, P90={p90:.2f}, P95={p95:.2f}")
    print(f"    P(T<=23 base) = {resultados['mc_proyecto']['p_le_23']:.2f}% | P(T<=24 límite) = {resultados['mc_proyecto']['p_le_24']:.2f}%")
    print(f"[6] Reserva P80 = {res_p80}j -> J{j_p80} ({resultados['reservas_y_contrato']['fecha_p80']}) | Reserva P90 = {res_p90}j -> J{j_p90} ({resultados['reservas_y_contrato']['fecha_p90']})")
    print(f"[7] Cópula EcoGuardian (ρ=0.6): media={T_eco_cop.mean():.2f}, std={T_eco_cop.std(ddof=1):.2f}, P80={np.percentile(T_eco_cop,80):.2f}, P95={np.percentile(T_eco_cop,95):.2f}")
    print(f"    Cópula Proyecto (ρ=0.6):    media={T_proy_cop.mean():.2f}, std={T_proy_cop.std(ddof=1):.2f}, P80={p80_cop:.2f}, P95={p95_cop:.2f}")
    print(f"[8] Post-mitigación (D y C, costo $650): P80={p80_mit:.2f}j, P(T<=24)={comp_mit_24['prob']:.2f}%, ahorro multa J24=${resultados['mitigacion']['ahorro_multa_24']:,.2f}")
    print(f"[9] Costo EDT MC: Base=${presupuesto_base:,.2f}, P80=${p80_costo:,.2f}, Reserva MC=${reserva_mc_costo:,.2f} (vs $918.00 P1.3)")
    print(f"    I0 actualizado=${i0_actualizado:,.2f} -> VAN(TREMA)=${van_trema_nuevo:,.2f} | VAN(WACC)=${van_wacc_nuevo:,.2f} | TIR={tir_nueva:.2f}%")
    print("=" * 76)


if __name__ == "__main__":
    main()
