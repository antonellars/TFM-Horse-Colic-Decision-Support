"""Búsqueda secuencial y evaluación externa agrupada de PEC3."""
import json
import warnings
from itertools import product
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.datos import OBJETIVO, PREDICTORES, SEMILLA, particiones_agrupadas, registros_particiones
from src.preprocesamiento import crear_preprocesador, estrategias_ausencias

PROTEINA = {"P1": "original", "P2": "division_hipotetica", "P3": "exclusion"}
FIJOS = {
    "logistica": dict(penalty="l2", solver="lbfgs", max_iter=2000, random_state=SEMILLA),
    "cart": dict(criterion="gini", random_state=SEMILLA),
    "random_forest": dict(n_estimators=200, bootstrap=True, criterion="gini",
                          random_state=SEMILLA, n_jobs=1),
}
REFERENCIAS = {
    "logistica": dict(C=1),
    "cart": dict(max_depth=5, min_samples_leaf=5),
    "random_forest": dict(max_depth=None, min_samples_leaf=2, max_features="sqrt"),
}
REJILLAS = {
    "logistica": [dict(C=c) for c in (0.1, 1, 10)],
    "cart": [dict(max_depth=p, min_samples_leaf=h) for p, h in product((3, 5, None), (2, 5))],
    "random_forest": [
        dict(max_depth=p, min_samples_leaf=h, max_features=f)
        for p, h, f in product((4, None), (2, 5), ("sqrt", 0.5))
    ],
}
ESTIMADORES = {
    "logistica": LogisticRegression, "cart": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
}


def elegir_umbral(y, probabilidad, especificidad_minima=0.60):
    fpr, sensibilidad, umbrales = roc_curve(y, probabilidad, drop_intermediate=False)
    especificidad = 1 - fpr
    candidatos = np.flatnonzero(especificidad >= especificidad_minima)
    mejor = max(candidatos, key=lambda i: (sensibilidad[i], especificidad[i], umbrales[i]))
    umbral = umbrales[mejor]
    if not np.isfinite(umbral):
        umbral = np.nextafter(probabilidad.max(), np.inf)
    return float(umbral)


def medir(y, probabilidad, umbral):
    clase = probabilidad >= umbral
    return {
        "sensibilidad": recall_score(y, clase),
        "especificidad": recall_score(y, clase, pos_label=0),
        "vpp": precision_score(y, clase, zero_division=0),
        "f1": f1_score(y, clase, zero_division=0),
        "roc_auc": roc_auc_score(y, probabilidad),
        "average_precision": average_precision_score(y, probabilidad),
        "balanced_accuracy": balanced_accuracy_score(y, clase),
        "brier": brier_score_loss(y, probabilidad),
    }


def crear_pipeline(modelo, proteina, estrategia, parametros):
    return Pipeline([
        ("preprocesamiento", crear_preprocesador(modelo, estrategia, PROTEINA[proteina])),
        ("modelo", ESTIMADORES[modelo](**FIJOS[modelo], **parametros)),
    ])


def evaluar_candidato(datos, divisiones, modelo, proteina, estrategia, parametros, externo, ajustes,
                      *, predictores=PREDICTORES, detener_ante_error=False):
    X, y = datos.loc[:, list(predictores)], datos[OBJETIVO]
    probabilidades = np.full(len(datos), np.nan)
    aucs = []
    for numero, (a, v) in enumerate(divisiones, 1):
        pipeline = crear_pipeline(modelo, proteina, estrategia, parametros)
        ficha = dict(modelo=modelo, externa=externo, interna=numero, proteina=proteina,
                     estrategia=estrategia, parametros=json.dumps(parametros, sort_keys=True))
        inicio = perf_counter()
        with warnings.catch_warnings(record=True) as avisos:
            warnings.simplefilter("always")
            try:
                pipeline.fit(X.iloc[a], y.iloc[a])
                probabilidades[v] = pipeline.predict_proba(X.iloc[v])[:, 1]
                auc = roc_auc_score(y.iloc[v], probabilidades[v])
            except Exception as error:
                ficha.update(estado="fallo", incidencia=f"{type(error).__name__}: {error}", roc_auc=None)
            else:
                aucs.append(auc)
                ficha.update(estado="correcto", incidencia="", roc_auc=auc)
        ficha.update(segundos=perf_counter()-inicio,
                     advertencias=" | ".join(str(a.message) for a in avisos),
                     avisos_convergencia=sum(issubclass(a.category, ConvergenceWarning) for a in avisos))
        ajustes.append(ficha)
        del pipeline
        if detener_ante_error and ficha["estado"] == "fallo":
            raise RuntimeError(f"Ajuste interno {numero}: {ficha['incidencia']}")
    media = float(np.mean(aucs)) if len(aucs) == len(divisiones) else np.nan
    return media, probabilidades


def seleccionar(datos, divisiones, modelo, externo, evaluaciones, ajustes, *,
                predictores=PREDICTORES, detener_ante_error=False, buscar_proteina=True):
    cache = {}

    def mejor(etapa, opciones):
        candidatos = []
        for proteina, estrategia, parametros in opciones:
            clave = (proteina, estrategia, json.dumps(parametros, sort_keys=True))
            reutilizado = clave in cache
            if not reutilizado:
                cache[clave] = evaluar_candidato(
                    datos, divisiones, modelo, proteina, estrategia, parametros, externo, ajustes,
                    predictores=predictores, detener_ante_error=detener_ante_error,
                )
            media, probabilidades = cache[clave]
            fila = dict(modelo=modelo, externa=externo, etapa=etapa, proteina=proteina,
                        estrategia=estrategia, parametros=clave[2], roc_auc_medio=media,
                        estado="correcto" if np.isfinite(media) else "fallo", reutilizado=reutilizado,
                        seleccionado=False)
            evaluaciones.append(fila)
            if np.isfinite(media):
                candidatos.append((media, (proteina, estrategia, parametros), probabilidades, fila))
        if not candidatos:
            raise RuntimeError(f"No hubo candidatos válidos para {modelo}, partición {externo}, etapa {etapa}.")
        _, configuracion, probabilidades, fila = max(candidatos, key=lambda candidato: candidato[0])
        fila["seleccionado"] = True
        return configuracion, probabilidades

    base = REFERENCIAS[modelo]
    # El orden de cada lista resuelve empates exactos. Se prueba primero la referencia.
    proteina = "P1"
    if buscar_proteina:
        (proteina, _, _), _ = mejor("proteina", [(p, "E1", base) for p in PROTEINA])
    (_, estrategia, _), _ = mejor("ausencias", [(proteina, e, base) for e in estrategias_ausencias])
    rejilla = [base, *(p for p in REJILLAS[modelo] if p != base)]
    return mejor("hiperparametros", [(proteina, estrategia, p) for p in rejilla])


def ejecutar_validacion(datos, externas, carpeta, carpeta_modelos):
    carpeta.mkdir(parents=True, exist_ok=True)
    carpeta_modelos.mkdir(parents=True, exist_ok=True)
    evaluaciones, ajustes, predicciones, metricas, seleccionadas, internas = [], [], [], [], [], []
    inicio = perf_counter()
    try:
        for i, (a, v) in enumerate(externas, 1):
            ajuste, validacion = datos.iloc[a], datos.iloc[v]
            divisiones = particiones_agrupadas(ajuste, 3)
            internas.append({"externa": i, "internas": registros_particiones(ajuste, divisiones)})
            Xv, yv = validacion.loc[:, list(PREDICTORES)], validacion[OBJETIVO]
            for modelo in ESTIMADORES:
                (proteina, estrategia, parametros), prob_interna = seleccionar(
                    ajuste, divisiones, modelo, i, evaluaciones, ajustes
                )
                umbral = elegir_umbral(ajuste[OBJETIVO], prob_interna)
                pipeline = crear_pipeline(modelo, proteina, estrategia, parametros)
                comienzo = perf_counter()
                with warnings.catch_warnings(record=True) as avisos:
                    warnings.simplefilter("always")
                    try:
                        pipeline.fit(ajuste.loc[:, list(PREDICTORES)], ajuste[OBJETIVO])
                        probabilidad = pipeline.predict_proba(Xv)[:, 1]
                    except Exception as error:
                        ajustes.append(dict(modelo=modelo, externa=i, interna=None, estado="fallo",
                                            incidencia=f"{type(error).__name__}: {error}",
                                            segundos=perf_counter()-comienzo,
                                            advertencias=" | ".join(str(a.message) for a in avisos),
                                            avisos_convergencia=sum(issubclass(a.category, ConvergenceWarning) for a in avisos)))
                        raise
                ajustes.append(dict(modelo=modelo, externa=i, interna=None, estado="correcto",
                                    segundos=perf_counter()-comienzo, incidencia="",
                                    advertencias=" | ".join(str(a.message) for a in avisos),
                                    avisos_convergencia=sum(issubclass(a.category, ConvergenceWarning) for a in avisos)))
                nombre = f"{modelo}_externa_{i}.joblib"
                joblib.dump(pipeline, carpeta_modelos / nombre)
                rendimiento_interno = medir(ajuste[OBJETIVO], prob_interna, umbral)
                seleccionadas.append(dict(modelo=modelo, externa=i, proteina=proteina, estrategia=estrategia,
                                          hiperparametros=json.dumps(parametros, sort_keys=True),
                                          umbral=umbral, sensibilidad_interna=rendimiento_interno["sensibilidad"],
                                          especificidad_interna=rendimiento_interno["especificidad"], pipeline=nombre))
                predicciones.append(pd.DataFrame({
                    "modelo": modelo, "externa": i, "registro": validacion.index,
                    "y_real": yv.to_numpy(), "probabilidad": probabilidad,
                    "umbral_interno": umbral, "clase_umbral_interno": (probabilidad >= umbral).astype(int),
                    "clase_umbral_05": (probabilidad >= 0.5).astype(int),
                }))
                for criterio, valor in (("interno", umbral), ("0.5", 0.5)):
                    metricas.append(dict(modelo=modelo, externa=i, criterio=criterio,
                                         umbral=valor, **medir(yv, probabilidad, valor)))
                print(f"Partición {i} · {modelo} · {proteina}/{estrategia} · umbral {umbral:.4f}", flush=True)
        oof = pd.concat(predicciones, ignore_index=True)
        assert len(oof) == 3 * len(datos)
        assert not oof.duplicated(["modelo", "registro"]).any()
        assert all(set(g.registro) == set(datos.index) for _, g in oof.groupby("modelo"))
    finally:
        tablas = {
            "candidatos": pd.DataFrame(evaluaciones), "ajustes": pd.DataFrame(ajustes),
            "seleccionadas": pd.DataFrame(seleccionadas), "metricas": pd.DataFrame(metricas),
            "predicciones_externas": pd.concat(predicciones, ignore_index=True) if predicciones else pd.DataFrame(),
        }
        for nombre, tabla in tablas.items():
            tabla.to_csv(carpeta / f"{nombre}.csv", index=False)
        (carpeta / "particiones_internas.json").write_text(json.dumps(internas, indent=2), encoding="utf-8")
        (carpeta / "ejecucion.json").write_text(json.dumps({
            "segundos": perf_counter()-inicio, "ajustes": len(ajustes), "semilla": SEMILLA,
            "versiones": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__,
                         "numpy": np.__version__, "joblib": joblib.__version__},
            "parametros_fijos": FIJOS,
        }, indent=2), encoding="utf-8")
    return tablas
