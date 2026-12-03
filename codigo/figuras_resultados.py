"""Figuras de la sección 5 (resultados) a partir de los JSON de resultados."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AQUI = Path(__file__).resolve().parent
RES = AQUI.parent / "resultados"
FIG = AQUI.parent / "figuras"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
C = ["#0e7c66", "#b4531b", "#3d5a98", "#8a6d1f"]
R1 = json.loads((RES / "escenario1" / "resultados.json").read_text())
R2 = json.loads((RES / "escenario2" / "resultados.json").read_text())
MOD = ["Regresión logística", "Random Forest", "HistGradientBoosting", "XGBoost"]
CORTO = ["Reg. logística", "Random Forest", "HistGradBoost", "XGBoost"]

ETQ = {"PageValues": "Valor de página", "Month": "Mes", "ExitRates": "Tasa de salida", "ProductRelated_Duration": "Tiempo en productos",
       "TrafficType": "Tipo de tráfico", "ProductRelated": "Páginas de producto", "Administrative": "Páginas administrativas",
       "BounceRates": "Tasa de rebote", "Administrative_Duration": "Tiempo en administrativas", "VisitorType": "Tipo de visitante",
       "Region": "Región", "Browser": "Navegador", "OperatingSystems": "Sistema operativo", "SpecialDay": "Fecha especial",
       "Informational": "Páginas informativas", "Informational_Duration": "Tiempo en informativas", "Weekend": "Fin de semana",
       "tiempo_entrega": "Tiempo de entrega", "dias_despacho": "Días hasta despachar", "cuotas_medias": "Cuotas de pago",
       "dias_aprobacion": "Días de aprobación del pago", "indice": "Índice actual", "valoracion": "Valoración media",
       "plazo_prometido": "Plazo prometido", "pct_negativas": "% reseñas negativas", "n_pedidos": "Pedidos del trimestre",
       "puntualidad": "Puntualidad", "pct_interestatal": "% envíos a otro estado", "pct_boleto": "% pagos con boleto",
       "fotos_medias": "Fotos por producto", "desc_media": "Largo de la descripción", "recompra": "Recompra",
       "precio_medio": "Precio medio", "ratio_flete": "Flete / precio"}

# Figura: métricas del escenario 1 por subescenario
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for ax, s, t in zip(axs, ["S1", "S2", "S3"], ["S1: todas las variables", "S2: sin PageValues", "S3: temporal (nov–dic)"]):
    x = np.arange(4); w = 0.26
    for k, (met, nom) in enumerate([("f1", "F1"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]):
        v = [R1[s][m]["prueba_umbral"][met] for m in MOD]
        ax.bar(x + (k - 1) * w, v, w, label=nom, color=C[k])
        for xi, vi in zip(x + (k - 1) * w, v):
            ax.text(xi, vi + 0.01, f"{vi:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x, CORTO, rotation=20, fontsize=8); ax.set_title(t, fontsize=10); ax.set_ylim(0, 1.05); ax.grid(axis="y", alpha=.25)
axs[0].set_ylabel("Puntuación en prueba")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(FIG / "fig_e1_metricas.png", dpi=220); plt.close(fig)

# Figura: SHAP global escenario 1 (S1 y S2)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, k, t in zip(axs, ["shap_S1", "shap_S2"], ["S1: con PageValues", "S2: sin PageValues"]):
    it = list(R1[k].items())[:10][::-1]
    ax.barh([ETQ[a] for a, _ in it], [b for _, b in it], color=C[2]); ax.set_title(t, fontsize=10)
    ax.set_xlabel("|SHAP| medio (log-odds)"); ax.grid(axis="x", alpha=.25)
fig.tight_layout(); fig.savefig(FIG / "fig_e1_shap.png", dpi=220); plt.close(fig)

# Figura: escenario 2 — SHAP global y frecuencia de variables en contrafactuales
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.25, 1]})
it = list(R2["shap"].items())[:12][::-1]
axs[0].barh([ETQ.get(a, a) for a, _ in it], [b for _, b in it], color=C[2]); axs[0].set_title("C5: importancia SHAP global (XGBoost)", fontsize=10)
axs[0].set_xlabel("|SHAP| medio (log-odds)"); axs[0].grid(axis="x", alpha=.25)
fr = R2["contrafactuales"]["frecuencia_variables"]; n = R2["contrafactuales"]["contrafactuales"]
it = sorted(fr.items(), key=lambda kv: kv[1])
axs[1].barh([ETQ.get(a, a) for a, _ in it], [100 * b / n for _, b in it], color=C[0]); axs[1].set_title("C6: variables cambiadas por DiCE", fontsize=10)
axs[1].set_xlabel(f"% de los {n} contrafactuales"); axs[1].grid(axis="x", alpha=.25)
fig.tight_layout(); fig.savefig(FIG / "fig_e2_shap_cf.png", dpi=220); plt.close(fig)

# Figura: KPIs C3 alto vs bajo
kb = R2["kpi_alto_vs_bajo"]
pares = [("valoracion", "Valoración (1–5)", 1), ("pct_negativas", "% reseñas 1–2", 100), ("puntualidad", "Puntualidad %", 100),
         ("tiempo_entrega", "Entrega (días)", 1), ("dias_despacho", "Despacho (días)", 1), ("ticket", "Ticket (R$/10)", .1)]
fig, ax = plt.subplots(figsize=(9, 3.2)); x = np.arange(len(pares)); w = .38
b = [kb["0"][k] * f for k, _, f in pares]; a = [kb["1"][k] * f for k, _, f in pares]
ax.bar(x - w / 2, b, w, label="Rendimiento bajo", color=C[1]); ax.bar(x + w / 2, a, w, label="Rendimiento alto", color=C[0])
for xi, vi in list(zip(x - w / 2, b)) + list(zip(x + w / 2, a)):
    ax.text(xi, vi + 1, f"{vi:.1f}", ha="center", fontsize=7.5)
ax.set_xticks(x, [e for _, e, _ in pares], fontsize=8.5); ax.legend(frameon=False); ax.grid(axis="y", alpha=.25)
fig.tight_layout(); fig.savefig(FIG / "fig_e2_kpis.png", dpi=220); plt.close(fig)
print("figuras listas")
