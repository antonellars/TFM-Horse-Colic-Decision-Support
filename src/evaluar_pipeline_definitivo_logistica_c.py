"""Evaluación única del pipeline congelado y análisis de las predicciones guardadas."""
from src.ajustar_pipeline_definitivo_logistica_c import (
    CORTE, RAIZ, SALIDA as MODELO, describir, guardar_json, leer_json, sha256,
)

from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)
from threadpoolctl import threadpool_info, threadpool_limits

from src.datos import GRUPO, OBJETIVO
from src.sensibilidad_pec3 import memoria_residente

SALIDA = RAIZ / "reports/evaluacion_final_logistica_c"
HUELLA = "bdf0049526fddc5790ef8b29e56f431229dff43c945031c7c6a0a57965928716"
UMBRALES = {"definitivo": CORTE, "convencional": 0.5}


def exportar(tabla, nombre):
    ruta = SALIDA / f"{nombre}.csv"
    temporal = ruta.with_suffix(".tmp")
    tabla.to_csv(temporal, index=False)
    temporal.replace(ruta)


def verificar_modelo():
    ruta = MODELO / "pipeline.joblib"
    meta = leer_json(MODELO / "metadatos.json")
    control = leer_json(MODELO / "punto_control.json")
    verificacion = leer_json(MODELO / "verificacion.json")
    firma = (ruta.stat().st_size, ruta.stat().st_mtime_ns)
    if not (sha256(ruta) == meta["sha256"] == control["sha256"] == verificacion["sha256"] == HUELLA
            and ruta.stat().st_mtime_ns <= (MODELO / "verificacion.json").stat().st_mtime_ns
            and control["estado"] == "completo" and control["fase"] == "verificado"
            and meta["artefacto"] == ruta.name and meta["objetivo"] == OBJETIVO
            and meta["significado_clases"] == {"0": "Sin lesión quirúrgica", "1": "Con lesión quirúrgica"}
            and (meta["familia"], meta["escenario"], meta["estrategia"], meta["umbral"],
                 meta["n_entrenamiento"]) == ("Regresión logística L2", "C", "E3", CORTE, 297)):
        raise ValueError("El artefacto o su configuración difieren del modelo congelado.")
    modelo = joblib.load(ruta)
    ficha = describir(modelo)
    hp = ficha["hiperparametros"]
    if (any(meta[k] != valor for k, valor in ficha.items())
            or [hp[k] for k in ("penalty", "solver", "C", "n_jobs")] != ["l2", "lbfgs", 0.1, 1]
            or len(ficha["retenidos"]) != 14 or len(ficha["columnas_transformadas_ordenadas"]) != 43
            or ficha["orden_clases"] != [0, 1] or len(meta["candidatos"]) != 17
            or ficha["entrada_ordenada"] != meta["candidatos"]):
        raise ValueError("El pipeline cargado no corresponde a los metadatos definitivos.")
    return ruta, firma, meta, modelo


def resumir(pred, prevalencia):
    y, p = pred.observado, pred.probabilidad
    auc, ap, brier = roc_auc_score(y, p), average_precision_score(y, p), brier_score_loss(y, p)
    constante = brier_score_loss(y, np.full(len(y), prevalencia))
    globales = {"n": len(y), "positivos": int(y.sum()), "negativos": int(y.eq(0).sum()),
                "roc_auc": auc, "average_precision": ap, "brier": brier,
                "brier_constante": constante, "prevalencia_desarrollo": prevalencia,
                "prevalencia_prueba": float(y.mean())}
    exportar(pd.DataFrame([globales]), "metricas_probabilisticas")
    exportar(pd.DataFrame([
        {"predictor": "logistica", "probabilidad_constante": None, "brier": brier},
        {"predictor": "constante_desarrollo", "probabilidad_constante": prevalencia, "brier": constante},
    ]), "comparacion_brier")
    filas = []
    for criterio, umbral in UMBRALES.items():
        vn, fp, fn, vp = confusion_matrix(y, pred[f"clase_{criterio}"], labels=[0, 1]).ravel()
        tasas = {"accuracy": (vp + vn, len(y)), "sensibilidad": (vp, vp + fn),
                 "especificidad": (vn, vn + fp), "vpp": (vp, vp + fp),
                 "vpn": (vn, vn + fn), "f1": (2 * vp, 2 * vp + fp + fn)}
        fila = {"criterio": criterio, "umbral": umbral, "vn": vn, "fp": fp, "fn": fn, "vp": vp}
        for metrica, (num, den) in tasas.items():
            fila.update({metrica: num / den if den else np.nan,
                         f"{metrica}_numerador": num, f"{metrica}_denominador": den})
        fila["balanced_accuracy"] = (fila["sensibilidad"] + fila["especificidad"]) / 2
        filas.append(fila)
    clasificacion = pd.DataFrame(filas)
    exportar(clasificacion, "metricas_clasificacion")
    exportar(clasificacion[["criterio", "umbral", "vn", "fp", "fn", "vp"]], "matrices_confusion")
    fpr, tpr, cortes = roc_curve(y, p, drop_intermediate=False)
    exportar(pd.DataFrame({"fpr": fpr, "tpr": tpr, "umbral": cortes}), "curva_roc")
    precision, recall, cortes = precision_recall_curve(y, p)
    exportar(pd.DataFrame({"sensibilidad": recall, "precision": precision,
                           "umbral": np.r_[cortes, np.nan]}), "curva_precision_recall")
    intervalos = pd.qcut(p, 5, duplicates="drop", labels=False)
    calibracion = pred.assign(intervalo=intervalos + 1).groupby("intervalo").agg(
        n=("observado", "size"), positivos=("observado", "sum"),
        probabilidad_media=("probabilidad", "mean"), proporcion_positiva=("observado", "mean"),
        probabilidad_minima=("probabilidad", "min"), probabilidad_maxima=("probabilidad", "max"),
    ).reset_index()
    exportar(calibracion, "calibracion")


def ejecutar():
    SALIDA.mkdir(parents=True, exist_ok=False)
    punto = SALIDA / "punto_control.json"
    control = {"estado": "en_curso", "fase": "verificacion_previa"}
    guardar_json(punto, control)
    inicio = perf_counter()
    tiempos = {}
    with warnings.catch_warnings(record=True) as avisos, threadpool_limits(limits=1):
        warnings.simplefilter("always")
        bibliotecas = threadpool_info()
        try:
            if any(b["num_threads"] != 1 for b in bibliotecas):
                raise RuntimeError("Alguna biblioteca numérica no está limitada a un hilo.")
            marca = perf_counter()
            ruta, firma, meta, modelo = verificar_modelo()
            tiempos["verificacion_previa"] = perf_counter() - marca
            guardar_json(SALIDA / "configuracion_congelada.json", meta)
            control.update(fase="modelo_verificado", sha256=HUELLA)
            guardar_json(punto, control)
            marca = perf_counter()
            datos = RAIZ / "data/processed"
            desarrollo = pd.read_csv(datos / "desarrollo_pec3.csv", usecols=["registro", GRUPO, OBJETIVO])
            prueba = pd.read_csv(datos / "prueba_pec3.csv")
            for tabla, n in ((desarrollo, 297), (prueba, 68)):
                if (len(tabla) != n or tabla[["registro", GRUPO, OBJETIVO]].isna().any().any()
                        or not tabla.registro.is_unique or set(tabla[OBJETIVO]) != {0, 1}
                        or not tabla.registro.between(1, 300 if n == 297 else 68).all()):
                    raise ValueError("Los registros, identificadores o etiquetas no son válidos.")
            solapamiento = set(desarrollo[GRUPO]) & set(prueba[GRUPO])
            if solapamiento:
                raise ValueError("Se detectó solapamiento hospitalario con desarrollo.")
            X = prueba.loc[:, meta["entrada_ordenada"]]
            p = modelo.predict_proba(X)[:, 1]
            if p.shape != (68,) or not np.isfinite(p).all() or not ((0 <= p) & (p <= 1)).all():
                raise ValueError("Probabilidades inválidas.")
            pred = pd.DataFrame({"registro": prueba.registro, "observado": prueba[OBJETIVO],
                                 "probabilidad": p})
            for criterio, corte in UMBRALES.items():
                pred[f"clase_{criterio}"] = (p >= corte).astype(int)
            exportar(pred, "predicciones")
            control.update(fase="predicciones_guardadas", n_predicciones=len(pred), grupos_solapados=0)
            guardar_json(punto, control)
            tiempos["lectura_prediccion_y_exportacion"] = perf_counter() - marca
            marca = perf_counter()
            exportadas = pd.read_csv(SALIDA / "predicciones.csv", float_precision="round_trip")
            pd.testing.assert_frame_equal(pred, exportadas.astype(pred.dtypes.to_dict()), check_exact=True)
            resumir(exportadas, float(desarrollo[OBJETIVO].mean()))
            if sha256(ruta) != HUELLA or firma != (ruta.stat().st_size, ruta.stat().st_mtime_ns):
                raise ValueError("El pipeline cambió durante la evaluación.")
            tiempos["metricas_y_verificacion_final"] = perf_counter() - marca
            control.update(estado="completo", fase="metricas_guardadas", sha256_final=HUELLA)
        except Exception as error:
            control.update(estado="fallo", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            guardar_json(SALIDA / "ejecucion.json", {
                **control, "segundos_total": perf_counter() - inicio, "segundos_por_fase": tiempos,
                **memoria_residente(), "bibliotecas": bibliotecas, "n_ajustes": 0,
                "advertencias": [f"{aviso.category.__name__}: {aviso.message}" for aviso in avisos],
            })
            guardar_json(punto, control)


if __name__ == "__main__":
    ejecutar()
