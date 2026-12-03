"""Exporta a JSON lo que necesita el artefacto web (C7): árboles XGBoost, preprocesamiento,
KPIs por vendedor, contrafactuales DiCE y métricas. Se ejecuta después de los dos escenarios."""
import ast, json, re
from pathlib import Path
import numpy as np, pandas as pd, joblib

AQUI = Path(__file__).resolve().parent
RES = AQUI.parent / "resultados"
WEB = AQUI.parent / "web"
WEB.mkdir(exist_ok=True)


def r(v, d=4):
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else round(float(v), d)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def arboles(xgb):
    booster = xgb.get_booster()
    cfg = json.loads(booster.save_config())
    bs = cfg["learner"]["learner_model_param"]["base_score"]
    base = float(re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", bs)[0])
    def compacto(n):
        if "leaf" in n:
            return {"l": round(n["leaf"], 8), "c": round(n["cover"], 4)}
        return {"f": n["split"], "t": n["split_condition"], "y": n["yes"], "m": n["missing"],
                "c": round(n["cover"], 4), "h": {str(h["nodeid"]): compacto(h) for h in n["children"]}}
    dump = [json.loads(t) for t in booster.get_dump(dump_format="json", with_stats=True)]
    return [compacto(t) for t in dump], base


def nombres_a_indices(arbs, nombres):
    idx = {n: i for i, n in enumerate(nombres)}
    def fix(n):
        if "l" in n:
            return n
        n["f"] = idx[n["f"]] if n["f"] in idx else int(n["f"][1:])
        for h in n["h"].values():
            fix(h)
        return n
    return [fix(a) for a in arbs]


def escenario1():
    M = joblib.load(RES / "escenario1" / "modelos.joblib")
    R = json.loads((RES / "escenario1" / "resultados.json").read_text())
    pipe = M["S1"]["XGBoost"]
    pre, xgb = pipe.named_steps["pre"], pipe.named_steps["m"]
    nombres = [c.split("__", 1)[1] for c in pre.get_feature_names_out()]
    arbs, base = arboles(xgb)
    arbs = nombres_a_indices(arbs, nombres)
    ohe = pre.named_transformers_["cat"]
    cats = []
    for col, cs, inf in zip(ohe.feature_names_in_, ohe.categories_, ohe.infrequent_categories_):
        inf = [] if inf is None else list(inf)
        cats.append({"col": col, "frecuentes": [str(c) for c in cs if c not in inf], "hay_otros": len(inf) > 0})
    log = list(pre.transformers_[0][2]); lin = list(pre.transformers_[1][2])
    Xte, yte = M["Xte"], M["yte"]
    p = M["p_S1"]["XGBoost"]
    ej = Xte.copy(); ej["Revenue"] = yte; ej["p_python"] = p
    ej = pd.concat([ej[ej.Revenue == 1].sample(60, random_state=1), ej[ej.Revenue == 0].sample(140, random_state=1)]).sample(frac=1, random_state=2)
    return {"log": log, "lin": lin, "cats": cats, "nombres": nombres, "arboles": arbs, "base_score": base,
            "umbral": R["S1"]["XGBoost"]["prueba_umbral"]["umbral"],
            "ejemplos": json.loads(ej.to_json(orient="records")), "resultados": R}


def escenario2():
    M = joblib.load(RES / "escenario2" / "modelos.joblib")
    R = json.loads((RES / "escenario2" / "resultados.json").read_text())
    xgb = M["modelos"]["XGBoost"].named_steps["m"]
    arbs, base = arboles(xgb)
    arbs = nombres_a_indices(arbs, M["variables"])
    te = M["te"].copy()
    te["p_python"] = M["modelos"]["XGBoost"].predict_proba(te[M["variables"]])[:, 1]
    te["trimestre"] = te.trimestre.astype(str)
    te["vid"] = te.index.astype(int)
    k = pd.read_csv(RES / "escenario2" / "kpis_vendedor_trimestre.csv")
    cf = pd.read_csv(RES / "escenario2" / "contrafactuales.csv")
    cf["cambios"] = cf.cambios.apply(ast.literal_eval)  # texto del CSV -> diccionario
    cols = ["vid", "seller_id", "trimestre", "alto", "indice", "alto_sig", "indice_sig", "p_python"] + M["variables"]
    cols = list(dict.fromkeys(cols))
    vend = json.loads(te[cols].to_json(orient="records", double_precision=15))
    for v in vend:
        v["alias"] = "V-" + v["seller_id"][:6].upper()
        v.pop("seller_id")
    kp = k[["seller_id", "trimestre", "n_pedidos", "ventas", "ticket", "valoracion", "pct_negativas", "puntualidad",
            "tiempo_entrega", "cancelacion", "recompra", "indice", "alto"]].round(4)
    kp["alias"] = "V-" + kp.seller_id.str[:6].str.upper()
    hist = json.loads(kp.drop(columns="seller_id").to_json(orient="records"))
    return {"variables": M["variables"], "arboles": arbs, "base_score": base, "umbral": float(M["umbrales"]["XGBoost"]),
            "vendedores": vend, "historial": hist, "contrafactuales": json.loads(cf.to_json(orient="records")),
            "medianas_entrenamiento": {a: r(b) for a, b in M["Xtr"].median().items()},
            "p10": {a: r(b) for a, b in M["Xtr"].quantile(0.05).items()}, "p90": {a: r(b) for a, b in M["Xtr"].quantile(0.95).items()},
            "resultados": R}


if __name__ == "__main__":
    datos = {"sesiones": escenario1(), "mypes": escenario2()}
    s = json.dumps(datos, ensure_ascii=False, separators=(",", ":"), default=lambda o: r(o))
    (WEB / "datos.json").write_text(s)
    # la misma información como script: así la página funciona también si se abre index.html con doble clic
    (WEB / "datos.js").write_text("window.DATOS = " + s + ";\n")
    print("datos.json", round(len(s) / 1e6, 2), "MB")
