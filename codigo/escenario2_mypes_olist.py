"""Escenario 2 de validación de XAI-EcoMYPE: rendimiento por vendedor y trimestre (C1-C6).

Datos: Brazilian E-Commerce Public Dataset by Olist (99 441 pedidos, 3 095 vendedores, 2016-2018).
Cada vendedor del marketplace se usa como aproximación de una MYPE que vende en línea.
  C3  KPIs por vendedor y trimestre -> índice de rendimiento (0-100) -> etiqueta alto/bajo (mediana del trimestre)
  C4  predice si el vendedor tendrá rendimiento ALTO el trimestre siguiente con lo observado en el actual
  C5  SHAP global y local del mejor modelo de árboles
  C6  contrafactuales DiCE limitados a variables que el vendedor controla, con rangos factibles
Uso:  python escenario2_mypes_olist.py  (lee ../data/olist/*.csv)
"""
import json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from xgboost import XGBClassifier
from comun import metricas, ic_bootstrap, mejor_umbral, SEMILLA

warnings.filterwarnings("ignore")
AQUI = Path(__file__).resolve().parent
D = AQUI.parent / "data" / "olist"
SALIDA = AQUI.parent / "resultados" / "escenario2"
SALIDA.mkdir(parents=True, exist_ok=True)
MIN_PEDIDOS = 5          # actividad mínima por trimestre para calcular KPIs estables

# KPI -> sentido (+1: más es mejor)
KPI_INDICE = {"valoracion": 1, "pct_negativas": -1, "puntualidad": 1, "tiempo_entrega": -1,
              "cancelacion": -1, "recompra": 1}
ACCIONABLES = {  # variable: (descripción, mínimo factible, máximo factible)
    "dias_despacho": ("días entre aprobación y entrega al transportista", 0.5, None),
    "plazo_prometido": ("plazo de entrega prometido (días)", 7.0, None),
    "ratio_flete": ("flete / precio", 0.03, None),
    "precio_medio": ("precio medio del ítem (R$)", None, None),
    "fotos_medias": ("fotos por producto", 1.0, 10.0),
    "desc_media": ("caracteres de la descripción", 100.0, 3000.0),
}


# ---------------- C1: adquisición e integración ----------------
def cargar():
    fechas = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
              "order_delivered_customer_date", "order_estimated_delivery_date"]
    o = pd.read_csv(D / "olist_orders_dataset.csv", parse_dates=fechas)
    it = pd.read_csv(D / "olist_order_items_dataset.csv")
    p = pd.read_csv(D / "olist_products_dataset.csv")
    r = pd.read_csv(D / "olist_order_reviews_dataset.csv")
    c = pd.read_csv(D / "olist_customers_dataset.csv")
    s = pd.read_csv(D / "olist_sellers_dataset.csv")
    pg = pd.read_csv(D / "olist_order_payments_dataset.csv")
    tablas = {"pedidos": o, "items": it, "productos": p, "resenas": r, "clientes": c, "vendedores": s, "pagos": pg}
    return tablas


# ---------------- C2: limpieza e integración ----------------
def integrar(t):
    o, it, p, r, c, s, pg = (t[k] for k in ["pedidos", "items", "productos", "resenas", "clientes", "vendedores", "pagos"])
    inf = {k: {"filas": int(len(v)), "duplicados": int(v.duplicated().sum())} for k, v in t.items()}
    inf["resenas"]["pedidos_con_varias_resenas"] = int(r.order_id.duplicated().sum())
    r = r.groupby("order_id", as_index=False).review_score.mean()           # una valoración por pedido
    pg = pg.groupby("order_id").agg(cuotas=("payment_installments", "max"),
                                     boleto=("payment_type", lambda x: int((x == "boleto").any()))).reset_index()
    p = p.rename(columns={"product_name_lenght": "nombre_len", "product_description_lenght": "desc_len",
                          "product_photos_qty": "fotos"})
    inf["productos"]["sin_descripcion"] = int(p.desc_len.isna().sum())
    for col in ["nombre_len", "desc_len", "fotos"]:
        p[col] = p[col].fillna(p[col].median())
    p["peso_kg"] = p.product_weight_g.fillna(p.product_weight_g.median()) / 1000
    it = it.merge(p[["product_id", "product_category_name", "nombre_len", "desc_len", "fotos", "peso_kg"]], on="product_id", how="left")
    # pedido-vendedor
    ps = it.groupby(["order_id", "seller_id"]).agg(precio=("price", "sum"), flete=("freight_value", "sum"),
                                                   items=("order_item_id", "count"), productos=("product_id", pd.Series.nunique),
                                                   categoria=("product_category_name", "first"), nombre_len=("nombre_len", "mean"),
                                                   desc_len=("desc_len", "mean"), fotos=("fotos", "mean"), peso_kg=("peso_kg", "mean")).reset_index()
    ps = ps.merge(o, on="order_id").merge(c[["customer_id", "customer_unique_id", "customer_state"]], on="customer_id") \
           .merge(s[["seller_id", "seller_state"]], on="seller_id").merge(r, on="order_id", how="left").merge(pg, on="order_id", how="left")
    ps["trimestre"] = ps.order_purchase_timestamp.dt.to_period("Q")
    dia = lambda a, b: (ps[b] - ps[a]).dt.total_seconds() / 86400
    ps["dias_aprobacion"] = dia("order_purchase_timestamp", "order_approved_at")
    ps["dias_despacho"] = dia("order_approved_at", "order_delivered_carrier_date")
    ps["tiempo_entrega"] = dia("order_purchase_timestamp", "order_delivered_customer_date")
    ps["plazo_prometido"] = dia("order_purchase_timestamp", "order_estimated_delivery_date")
    ps["a_tiempo"] = np.where(ps.order_delivered_customer_date.notna(),
                              (ps.order_delivered_customer_date.dt.normalize() <= ps.order_estimated_delivery_date).astype(float), np.nan)
    ps["cancelado"] = ps.order_status.isin(["canceled", "unavailable"]).astype(int)
    ps["interestatal"] = (ps.customer_state != ps.seller_state).astype(int)
    # inconsistencias temporales: fechas de despacho anteriores a la aprobación, etc.
    malas = (ps.dias_despacho < 0) | (ps.tiempo_entrega < 0)
    inf["integrado"] = {"pedido_vendedor": int(len(ps)), "pedidos": int(ps.order_id.nunique()),
                        "vendedores": int(ps.seller_id.nunique()), "fechas_inconsistentes": int(malas.sum())}
    ps.loc[ps.dias_despacho < 0, "dias_despacho"] = np.nan
    ps.loc[ps.tiempo_entrega < 0, ["tiempo_entrega", "a_tiempo"]] = np.nan
    # recompra: el cliente ya había comprado antes a ese mismo vendedor
    ps = ps.sort_values("order_purchase_timestamp")
    ps["recompra"] = (ps.groupby(["seller_id", "customer_unique_id"]).cumcount() > 0).astype(int)
    return ps, inf


# ---------------- C3: medición del rendimiento ----------------
def kpis(ps):
    g = ps.groupby(["seller_id", "trimestre"])
    k = g.agg(n_pedidos=("order_id", "nunique"), ventas=("precio", "sum"), flete_total=("flete", "sum"),
              valoracion=("review_score", "mean"), pct_negativas=("review_score", lambda x: float((x.dropna() <= 2).mean()) if x.notna().any() else np.nan),
              puntualidad=("a_tiempo", "mean"), tiempo_entrega=("tiempo_entrega", "mean"), cancelacion=("cancelado", "mean"),
              recompra=("recompra", "mean"), dias_despacho=("dias_despacho", "mean"), dias_aprobacion=("dias_aprobacion", "mean"),
              plazo_prometido=("plazo_prometido", "mean"), items=("items", "sum"), fotos_medias=("fotos", "mean"),
              desc_media=("desc_len", "mean"), nombre_medio=("nombre_len", "mean"), peso_medio=("peso_kg", "mean"),
              n_categorias=("categoria", "nunique"), cuotas_medias=("cuotas", "mean"), pct_boleto=("boleto", "mean"),
              pct_interestatal=("interestatal", "mean"), estado=("seller_state", "first")).reset_index()
    k["ticket"] = (k.ventas + k.flete_total) / k.n_pedidos
    k["precio_medio"] = k.ventas / k["items"]
    k["ratio_flete"] = k.flete_total / k.ventas
    k["vendedor_sp"] = (k.estado == "SP").astype(int)
    primera = ps.groupby("seller_id").trimestre.min()
    k["antiguedad_trim"] = (k.trimestre - k.seller_id.map(primera)).apply(lambda x: x.n)
    k = k[k.n_pedidos >= MIN_PEDIDOS].copy()
    # índice de rendimiento: promedio de percentiles dentro del trimestre (grupo de comparación)
    partes = []
    for kpi, signo in KPI_INDICE.items():
        v = k[kpi] * signo
        rk = v.groupby(k.trimestre).rank(pct=True)
        partes.append(rk.fillna(0.0))           # sin dato -> peor posición
    k["indice"] = 100 * pd.concat(partes, axis=1).mean(axis=1)
    k["alto"] = (k.indice >= k.groupby("trimestre").indice.transform("median")).astype(int)
    return k


VARIABLES = ["n_pedidos", "ticket", "precio_medio", "ratio_flete", "dias_aprobacion", "dias_despacho", "plazo_prometido",
             "fotos_medias", "desc_media", "nombre_medio", "peso_medio", "n_categorias", "cuotas_medias", "pct_boleto",
             "pct_interestatal", "vendedor_sp", "antiguedad_trim", "valoracion", "pct_negativas", "puntualidad",
             "tiempo_entrega", "cancelacion", "recompra", "indice"]


def pares(k):
    """Observación del trimestre t -> etiqueta del trimestre t+1 (mismo vendedor, ambos con actividad mínima)."""
    k = k.copy()
    k["t1"] = k.trimestre + 1
    sig = k[["seller_id", "trimestre", "alto", "indice"]].rename(columns={"trimestre": "t1", "alto": "alto_sig", "indice": "indice_sig"})
    pr = k.merge(sig, on=["seller_id", "t1"])
    for v in VARIABLES:
        pr[v] = pr[v].astype(float)
    med = pr[VARIABLES].median()
    pr[VARIABLES] = pr[VARIABLES].fillna(med)
    return pr, med


def modelos(razon):
    return {
        "Regresión logística": (Pipeline([("esc", StandardScaler()), ("m", LogisticRegression(class_weight="balanced", max_iter=3000))]),
                                {"m__C": [0.01, 0.1, 1, 10]}),
        "Random Forest": (Pipeline([("m", RandomForestClassifier(class_weight="balanced_subsample", random_state=SEMILLA, n_jobs=1))]),
                          {"m__n_estimators": [300], "m__max_depth": [4, 8, None], "m__min_samples_leaf": [1, 5, 10]}),
        "HistGradientBoosting": (Pipeline([("m", HistGradientBoostingClassifier(class_weight="balanced", random_state=SEMILLA))]),
                                 {"m__learning_rate": [0.03, 0.1], "m__max_leaf_nodes": [7, 15], "m__l2_regularization": [0.0, 1.0]}),
        "XGBoost": (Pipeline([("m", XGBClassifier(scale_pos_weight=razon, eval_metric="logloss", random_state=SEMILLA, n_jobs=1))]),
                    {"m__n_estimators": [150, 300], "m__max_depth": [2, 3, 4], "m__learning_rate": [0.03, 0.08],
                     "m__subsample": [0.8], "m__colsample_bytree": [0.8]}),
    }


# ---------------- C6: recomendación contrafactual ----------------
def contrafactuales(modelo, Xtr, ytr, Xte, p_te, umbral, n_casos=100, total=3):
    import dice_ml
    datos = dice_ml.Data(dataframe=pd.concat([Xtr, pd.Series(ytr, index=Xtr.index, name="alto_sig")], axis=1),
                         continuous_features=VARIABLES, outcome_name="alto_sig")
    exp = dice_ml.Dice(datos, dice_ml.Model(model=modelo, backend="sklearn"), method="random")
    candidatos = Xte[(p_te < umbral)].sample(n=min(n_casos, int((p_te < umbral).sum())), random_state=SEMILLA)
    mad = (Xtr[list(ACCIONABLES)] - Xtr[list(ACCIONABLES)].median()).abs().median().replace(0, 1e-6)
    filas, resumen, ejemplos = [], [], []
    for idx, x in candidatos.iterrows():
        rango = {}
        for v, (_, lo, hi) in ACCIONABLES.items():
            a = float(x[v])
            if v == "precio_medio":
                rango[v] = [0.8 * a, 1.2 * a]                 # ajuste de precio de hasta ±20 %
            elif hi is None:
                rango[v] = [min(lo, a), a]                    # despacho, plazo y flete solo pueden reducirse
            else:
                rango[v] = [a, max(hi, a)]                    # fotos y descripción solo pueden aumentar
        try:
            cf = exp.generate_counterfactuals(x.to_frame().T, total_CFs=total, desired_class=1,
                                              features_to_vary=list(ACCIONABLES), permitted_range=rango,
                                              random_seed=SEMILLA, verbose=False)
            df = cf.cf_examples_list[0].final_cfs_df
        except Exception as e:  # noqa: BLE001
            df = None
        if df is None or not len(df):
            resumen.append({"id": int(idx), "encontrados": 0})
            continue
        pcf = modelo.predict_proba(df[VARIABLES])[:, 1]
        for j, (_, c) in enumerate(df.iterrows()):
            cambios = {v: (float(x[v]), float(c[v])) for v in ACCIONABLES if abs(float(c[v]) - float(x[v])) > 1e-6 * max(1, abs(float(x[v])))}
            prox = float(sum(abs(b - a) / mad[v] for v, (a, b) in cambios.items()) / len(ACCIONABLES))
            dentro = all(rango[v][0] - 1e-6 <= b <= rango[v][1] + 1e-6 for v, (_, b) in cambios.items())
            filas.append({"id": int(idx), "p_inicial": float(modelo.predict_proba(x.to_frame().T[VARIABLES])[:, 1][0]),
                          "p_cf": float(pcf[j]), "valido": bool(pcf[j] >= umbral), "n_cambios": len(cambios),
                          "proximidad_mad": prox, "factible": dentro, "cambios": cambios})
        resumen.append({"id": int(idx), "encontrados": int(len(df))})
    f = pd.DataFrame(filas, columns=["id", "p_inicial", "p_cf", "valido", "n_cambios", "proximidad_mad", "factible", "cambios"])
    # diversidad: distancia media entre los contrafactuales del mismo caso (variables accionables, en MAD)
    div = []
    for i, grp in f.groupby("id"):
        if len(grp) < 2:
            continue
        vecs = [np.array([grp.iloc[k].cambios.get(v, (0, 0))[1] if v in grp.iloc[k].cambios else candidatos.loc[i, v] for v in ACCIONABLES]) for k in range(len(grp))]
        dist = [np.mean(np.abs(vecs[a] - vecs[b]) / mad.values) for a in range(len(vecs)) for b in range(a + 1, len(vecs))]
        div.append(np.mean(dist))
    frec = pd.Series([v for c in f.cambios for v in c]).value_counts().to_dict() if len(f) else {}
    ev = {"casos": int(len(candidatos)), "casos_con_cf": int(sum(r["encontrados"] > 0 for r in resumen)),
          "contrafactuales": int(len(f)), "validez": float(f.valido.mean()) if len(f) else 0.0,
          "factibilidad": float(f.factible.mean()) if len(f) else 0.0,
          "proximidad_media_mad": float(f.proximidad_mad.mean()) if len(f) else None,
          "esparsidad_media": float(f.n_cambios.mean()) if len(f) else None,
          "diversidad_media_mad": float(np.mean(div)) if div else None,
          "frecuencia_variables": {k: int(v) for k, v in frec.items()},
          "p_inicial_media": float(f.p_inicial.mean()) if len(f) else None, "p_cf_media": float(f.p_cf.mean()) if len(f) else None}
    # tres ejemplos legibles
    for i in f.id.unique()[:4]:
        ejemplos.append({"id": int(i), "x": {v: float(candidatos.loc[i, v]) for v in VARIABLES},
                         "cfs": f[f.id == i][["p_inicial", "p_cf", "cambios"]].to_dict("records")})
    return ev, ejemplos, f


def main():
    t0 = time.time()
    tablas = cargar()
    ps, inf = integrar(tablas)
    k = kpis(ps)
    pr, medianas = pares(k)
    print(json.dumps(inf, indent=1, default=str))
    trim = sorted(pr.trimestre.unique())
    print("pares por trimestre t:", pr.groupby("trimestre").size().to_dict())
    test_t = [pd.Period("2018Q1", "Q"), pd.Period("2018Q2", "Q")]
    tr, te = pr[~pr.trimestre.isin(test_t)], pr[pr.trimestre.isin(test_t)]
    Xtr, ytr, Xte, yte = tr[VARIABLES], tr.alto_sig.values, te[VARIABLES], te.alto_sig.values
    grupos = tr.seller_id.values
    razon = float((ytr == 0).sum() / (ytr == 1).sum())
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEMILLA)
    res, ajust = {}, {}
    for m, (pipe, rej) in modelos(razon).items():
        t1 = time.time()
        gs = GridSearchCV(pipe, rej, scoring="f1", cv=cv, n_jobs=1).fit(Xtr, ytr, groups=grupos)
        oof = cross_val_predict(gs.best_estimator_, Xtr, ytr, cv=cv, groups=grupos, method="predict_proba")[:, 1]
        u = mejor_umbral(ytr, oof)
        p = gs.best_estimator_.predict_proba(Xte)[:, 1]
        res[m] = {"mejores_parametros": {a.replace("m__", ""): b for a, b in gs.best_params_.items()},
                  "f1_cv": float(gs.best_score_), "f1_cv_de": float(gs.cv_results_["std_test_score"][gs.best_index_]),
                  "combinaciones": int(len(gs.cv_results_["params"])), "prueba_050": metricas(yte, p, 0.5),
                  "prueba_umbral": metricas(yte, p, u), "ic95_umbral": ic_bootstrap(yte, p, u), "segundos": round(time.time() - t1, 1)}
        ajust[m] = (gs.best_estimator_, p, u)
        print(f"{m}: F1cv={gs.best_score_:.3f} F1@0.5={res[m]['prueba_050']['f1']:.3f} AUC={res[m]['prueba_050']['roc_auc']:.3f} "
              f"PR={res[m]['prueba_050']['pr_auc']:.3f} u={u} F1u={res[m]['prueba_umbral']['f1']:.3f} {gs.best_params_}", flush=True)
    # línea base ingenua: el rendimiento alto se mantiene (alto_t -> alto_t+1)
    base = metricas(yte, te.alto.values.astype(float), 0.5)
    # C5: SHAP del XGBoost
    import shap
    xgb = ajust["XGBoost"][0].named_steps["m"]
    muestra = Xte.sample(min(600, len(Xte)), random_state=SEMILLA)
    sv = shap.TreeExplainer(xgb).shap_values(muestra)
    imp = dict(sorted({v: float(np.abs(sv[:, j]).mean()) for j, v in enumerate(VARIABLES)}.items(), key=lambda kv: -kv[1]))
    # C6: contrafactuales sobre el XGBoost (mismo modelo que se explica con SHAP)
    mod, p_xgb, u_xgb = ajust["XGBoost"]
    ev, ejemplos, tabla_cf = contrafactuales(mod, Xtr, ytr, Xte, p_xgb, u_xgb)
    print("C6:", json.dumps(ev, indent=1))
    # descriptivos C3
    desc = k.groupby("trimestre").agg(vendedores=("seller_id", "count"), indice_mediana=("indice", "median"),
                                      valoracion=("valoracion", "mean"), puntualidad=("puntualidad", "mean"),
                                      tiempo_entrega=("tiempo_entrega", "mean"), cancelacion=("cancelacion", "mean"),
                                      recompra=("recompra", "mean"), ticket=("ticket", "mean")).reset_index()
    desc["trimestre"] = desc.trimestre.astype(str)
    kpi_alto_bajo = k.groupby("alto")[list(KPI_INDICE) + ["ticket", "n_pedidos", "dias_despacho"]].mean().to_dict("index")
    salida = {"limpieza": inf, "min_pedidos": MIN_PEDIDOS, "vendedor_trimestres": int(len(k)), "vendedores_c3": int(k.seller_id.nunique()),
              "kpi_por_trimestre": desc.to_dict("records"), "kpi_alto_vs_bajo": kpi_alto_bajo,
              "pares": int(len(pr)), "pares_por_t": {str(a): int(b) for a, b in pr.groupby("trimestre").size().items()},
              "particion": {"entrenamiento": int(len(tr)), "altos_entrenamiento": int(ytr.sum()), "prueba": int(len(te)),
                            "altos_prueba": int(yte.sum()), "vendedores_entrenamiento": int(tr.seller_id.nunique()),
                            "vendedores_prueba": int(te.seller_id.nunique()), "razon_neg_pos": razon},
              "persistencia": {"p_alto_sig_si_alto": float(pr[pr.alto == 1].alto_sig.mean()), "p_alto_sig_si_bajo": float(pr[pr.alto == 0].alto_sig.mean())},
              "modelos": res, "linea_base_persistencia": base, "shap": imp, "contrafactuales": ev, "ejemplos_cf": ejemplos,
              "minutos": round((time.time() - t0) / 60, 1)}
    (SALIDA / "resultados.json").write_text(json.dumps(salida, indent=1, ensure_ascii=False, default=str))
    k.assign(trimestre=k.trimestre.astype(str)).to_csv(SALIDA / "kpis_vendedor_trimestre.csv", index=False)
    tabla_cf.to_csv(SALIDA / "contrafactuales.csv", index=False)
    joblib.dump({"modelos": {a: b[0] for a, b in ajust.items()}, "umbrales": {a: b[2] for a, b in ajust.items()},
                 "Xtr": Xtr, "ytr": ytr, "Xte": Xte, "yte": yte, "te": te, "medianas": medianas, "variables": VARIABLES}, SALIDA / "modelos.joblib")
    print("listo", salida["minutos"], "min")


if __name__ == "__main__":
    main()
