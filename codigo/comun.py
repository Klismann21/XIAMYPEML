"""Utilidades compartidas por los dos escenarios de validación de XAI-EcoMYPE."""
import numpy as np
from sklearn.metrics import (f1_score, roc_auc_score, average_precision_score, precision_score,
                             recall_score, accuracy_score, brier_score_loss, confusion_matrix)

SEMILLA = 42


def metricas(y, p, umbral=0.5):
    """Métricas de clasificación binaria a partir de probabilidades."""
    yh = (p >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return {"f1": f1_score(y, yh, zero_division=0), "roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p), "precision": precision_score(y, yh, zero_division=0),
            "recall": recall_score(y, yh, zero_division=0), "exactitud": accuracy_score(y, yh),
            "brier": brier_score_loss(y, p), "umbral": float(umbral),
            "vn": int(tn), "fp": int(fp), "fn": int(fn), "vp": int(tp)}


def ic_bootstrap(y, p, umbral, n=1000, semilla=SEMILLA):
    """IC 95 % por bootstrap (percentil) de F1, ROC-AUC y PR-AUC en el conjunto de prueba."""
    r = np.random.default_rng(semilla)
    y, p = np.asarray(y), np.asarray(p)
    acum = {"f1": [], "roc_auc": [], "pr_auc": []}
    for _ in range(n):
        i = r.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        acum["f1"].append(f1_score(y[i], (p[i] >= umbral).astype(int), zero_division=0))
        acum["roc_auc"].append(roc_auc_score(y[i], p[i]))
        acum["pr_auc"].append(average_precision_score(y[i], p[i]))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in acum.items()}


def mejor_umbral(y, p):
    """Umbral que maximiza F1 sobre predicciones fuera de pliegue del entrenamiento (nunca sobre la prueba)."""
    candidatos = np.round(np.arange(0.05, 0.951, 0.01), 2)
    f1s = [f1_score(y, (p >= u).astype(int), zero_division=0) for u in candidatos]
    return float(candidatos[int(np.argmax(f1s))])
