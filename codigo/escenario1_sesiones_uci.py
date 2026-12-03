"""Escenario 1 de validación de XAI-EcoMYPE: predicción de compra por sesión (C1, C2, C4, C5).

Datos: UCI Online Shoppers Purchasing Intention (Sakar y Kastro, 2018), 12 330 sesiones reales.
Escenarios:
  S1  todas las variables (comparable con la literatura)
  S2  sin PageValues (predicción temprana: PageValues se calcula con el valor de las páginas que
      preceden a una transacción y puede adelantar la respuesta)
  S3  validación temporal: entrenamiento con febrero-octubre y prueba con noviembre-diciembre (sin Month)
Uso:  python escenario1_sesiones_uci.py  (lee ../data/online_shoppers_intention.csv)
"""
import json, time, platform, sys
from pathlib import Path
import numpy as np, pandas as pd, joblib
import sklearn, xgboost
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from xgboost import XGBClassifier
from comun import metricas, ic_bootstrap, mejor_umbral, SEMILLA

AQUI = Path(__file__).resolve().parent
DATOS = AQUI.parent / "data" / "online_shoppers_intention.csv"
SALIDA = AQUI.parent / "resultados" / "escenario1"
SALIDA.mkdir(parents=True, exist_ok=True)

REQUERIDAS = ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
              "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates", "PageValues",
              "SpecialDay", "Month", "OperatingSystems", "Browser", "Region", "TrafficType",
              "VisitorType", "Weekend", "Revenue"]
LOG = ["Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
       "ProductRelated", "ProductRelated_Duration", "PageValues"]
TASAS = ["BounceRates", "ExitRates", "SpecialDay"]
CATEG = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType"]
BINAR = ["Weekend"]


# ---------------- C1: adquisición y validación ----------------
def cargar():
    d = pd.read_csv(DATOS)
    faltan = [c for c in REQUERIDAS if c not in d.columns]
    if faltan:
        raise ValueError(f"Faltan columnas: {faltan}")
    return d


# ---------------- C2: preprocesamiento ----------------
def limpiar(d):
    informe = {"filas_iniciales": int(len(d)), "faltantes": int(d.isna().sum().sum()),
               "duplicados_exactos": int(d.duplicated().sum())}
    dup = d[d.duplicated(keep=False)]
    informe["duplicados_compras"] = int(d[d.duplicated()].Revenue.sum())
    informe["duplicados_sin_actividad"] = int((d[d.duplicated()][["Administrative_Duration", "Informational_Duration",
                                                                  "ProductRelated_Duration"]].sum(axis=1) == 0).sum())
    d = d.drop_duplicates().reset_index(drop=True)
    # rangos válidos
    neg = int((d[LOG + TASAS] < 0).sum().sum())
    fuera = int(((d[["BounceRates", "ExitRates"]] > 0.2) | (d[["BounceRates", "ExitRates"]] < 0)).sum().sum())
    d["Weekend"] = d["Weekend"].astype(int)
    d["Revenue"] = d["Revenue"].astype(int)
    for c in ["OperatingSystems", "Browser", "Region", "TrafficType"]:
        d[c] = d[c].astype(str)
    informe.update({"filas_finales": int(len(d)), "valores_negativos": neg, "tasas_fuera_de_0_0.2": fuera,
                    "compras": int(d.Revenue.sum()), "tasa_compra": float(d.Revenue.mean()),
                    "visitantes_recurrentes": float((d.VisitorType == "Returning_Visitor").mean())})
    return d, informe


def preprocesador(num_log, num_lin, categ, escalar):
    pasos_log = [("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"))]
    if escalar:
        pasos_log.append(("esc", StandardScaler()))
    transf = [("log", Pipeline(pasos_log), num_log)]
    if num_lin:
        transf.append(("lin", StandardScaler() if escalar else "passthrough", num_lin))
    transf.append(("cat", OneHotEncoder(min_frequency=0.01, handle_unknown="infrequent_if_exist",
                                        sparse_output=False), categ))
    return ColumnTransformer(transf, verbose_feature_names_out=True)


def modelos(num_log, num_lin, categ, razon):
    """C4: cuatro clasificadores con su rejilla de hiperparámetros y su tratamiento del desbalance."""
    pre = lambda esc: preprocesador(num_log, num_lin, categ, esc)
    return {
        "Regresión logística": (Pipeline([("pre", pre(True)), ("m", LogisticRegression(class_weight="balanced", max_iter=3000))]),
                                {"m__C": [0.01, 0.1, 1, 10]}),
        "Random Forest": (Pipeline([("pre", pre(False)), ("m", RandomForestClassifier(class_weight="balanced_subsample", random_state=SEMILLA, n_jobs=1))]),
                          {"m__n_estimators": [300], "m__max_depth": [8, 16, None], "m__min_samples_leaf": [1, 5]}),
        "HistGradientBoosting": (Pipeline([("pre", pre(False)), ("m", HistGradientBoostingClassifier(class_weight="balanced", random_state=SEMILLA))]),
                                 {"m__learning_rate": [0.05, 0.1], "m__max_leaf_nodes": [15, 31], "m__l2_regularization": [0.0, 1.0]}),
        "XGBoost": (Pipeline([("pre", pre(False)), ("m", XGBClassifier(scale_pos_weight=razon, eval_metric="logloss", random_state=SEMILLA, n_jobs=1, tree_method="hist"))]),
                    {"m__n_estimators": [200, 400], "m__max_depth": [3, 5], "m__learning_rate": [0.05, 0.1],
                     "m__subsample": [0.8], "m__colsample_bytree": [0.8]}),
    }


def correr(nombre, Xtr, ytr, Xte, yte, num_log, num_lin, categ):
    razon = float((ytr == 0).sum() / (ytr == 1).sum())
    cv = StratifiedKFold(5, shuffle=True, random_state=SEMILLA)
    res, ajustados = {}, {}
    for m, (pipe, rejilla) in modelos(num_log, num_lin, categ, razon).items():
        t0 = time.time()
        gs = GridSearchCV(pipe, rejilla, scoring="f1", cv=cv, n_jobs=1, refit=True)
        gs.fit(Xtr, ytr)
        oof = cross_val_predict(gs.best_estimator_, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
        u = mejor_umbral(ytr, oof)
        p = gs.best_estimator_.predict_proba(Xte)[:, 1]
        res[m] = {"mejores_parametros": {k.replace("m__", ""): v for k, v in gs.best_params_.items()},
                  "f1_cv": float(gs.best_score_), "f1_cv_de": float(gs.cv_results_["std_test_score"][gs.best_index_]),
                  "combinaciones": int(len(gs.cv_results_["params"])),
                  "prueba_050": metricas(yte, p, 0.5), "prueba_umbral": metricas(yte, p, u),
                  "ic95_umbral": ic_bootstrap(yte, p, u), "segundos": round(time.time() - t0, 1)}
        ajustados[m] = (gs.best_estimator_, p)
        print(f"[{nombre}] {m}: F1cv={gs.best_score_:.3f}  F1@0.5={res[m]['prueba_050']['f1']:.3f}  "
              f"F1@{u}={res[m]['prueba_umbral']['f1']:.3f}  AUC={res[m]['prueba_050']['roc_auc']:.3f}  "
              f"PR={res[m]['prueba_050']['pr_auc']:.3f}  {gs.best_params_}", flush=True)
    return res, ajustados, razon


def shap_xgb(pipe, X, n=500):
    """C5: TreeSHAP exacto de XGBoost sobre una muestra de la prueba."""
    import shap
    pre, m = pipe.named_steps["pre"], pipe.named_steps["m"]
    Xt = pre.transform(X.sample(min(n, len(X)), random_state=SEMILLA))
    nombres = [c.split("__", 1)[1] for c in pre.get_feature_names_out()]
    sv = shap.TreeExplainer(m).shap_values(Xt)
    # agrupar las columnas one-hot por variable original
    grupo = {}
    for j, c in enumerate(nombres):
        base = next((v for v in CATEG if c.startswith(v + "_")), c)
        grupo.setdefault(base, []).append(j)
    imp = {g: float(np.abs(sv[:, idx].sum(axis=1)).mean()) for g, idx in grupo.items()}
    return dict(sorted(imp.items(), key=lambda kv: -kv[1]))


def main():
    inicio = time.time()
    d, informe = limpiar(cargar())
    print(json.dumps(informe, indent=1))
    num_log_all, num_lin, categ = LOG, TASAS + BINAR, CATEG
    y = d.Revenue.values
    todas = num_log_all + num_lin + categ
    Xtr, Xte, ytr, yte = train_test_split(d[todas], y, test_size=0.2, stratify=y, random_state=SEMILLA)
    salida = {"limpieza": informe, "particion": {"entrenamiento": int(len(ytr)), "compras_entrenamiento": int(ytr.sum()),
              "prueba": int(len(yte)), "compras_prueba": int(yte.sum())}}

    # S1
    r1, a1, razon = correr("S1", Xtr, ytr, Xte, yte, num_log_all, num_lin, categ)
    salida["S1"] = r1
    salida["particion"]["razon_neg_pos"] = razon
    # S2 sin PageValues
    log2 = [c for c in num_log_all if c != "PageValues"]
    c2 = log2 + num_lin + categ
    r2, a2, _ = correr("S2", Xtr[c2], ytr, Xte[c2], yte, log2, num_lin, categ)
    salida["S2"] = r2
    # S3 temporal
    cat3 = [c for c in categ if c != "Month"]
    c3 = num_log_all + num_lin + cat3
    tr3 = ~d.Month.isin(["Nov", "Dec"])
    r3, a3, _ = correr("S3", d.loc[tr3, c3], y[tr3.values], d.loc[~tr3, c3], y[~tr3.values], num_log_all, num_lin, cat3)
    salida["S3"] = r3
    salida["particion"]["S3"] = {"entrenamiento": int(tr3.sum()), "tasa_entrenamiento": float(y[tr3.values].mean()),
                                 "prueba": int((~tr3).sum()), "tasa_prueba": float(y[~tr3.values].mean())}

    # C5: SHAP
    salida["shap_S1"] = shap_xgb(a1["XGBoost"][0], Xte)
    salida["shap_S2"] = shap_xgb(a2["XGBoost"][0], Xte[c2])
    salida["entorno"] = {"python": sys.version.split()[0], "sklearn": sklearn.__version__, "xgboost": xgboost.__version__,
                         "pandas": pd.__version__, "numpy": np.__version__, "so": platform.platform(),
                         "cpu": platform.processor() or "Intel Xeon 2.10 GHz (2 núcleos)", "minutos": round((time.time() - inicio) / 60, 1)}
    (SALIDA / "resultados.json").write_text(json.dumps(salida, indent=1, ensure_ascii=False, default=float))
    joblib.dump({"S1": {k: v[0] for k, v in a1.items()}, "S2": {k: v[0] for k, v in a2.items()},
                 "columnas_S1": todas, "columnas_S2": c2, "Xte": Xte, "yte": yte,
                 "p_S1": {k: v[1] for k, v in a1.items()}, "p_S2": {k: v[1] for k, v in a2.items()}}, SALIDA / "modelos.joblib")
    print("listo en", salida["entorno"]["minutos"], "min")


if __name__ == "__main__":
    main()
