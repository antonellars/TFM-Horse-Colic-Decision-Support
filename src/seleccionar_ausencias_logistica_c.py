"""Selección agrupada de la estrategia de ausencias de la logística C."""
import json
import os
import warnings
from pathlib import Path
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits

from src.datos import GRUPO, OBJETIVO, PREDICTORES, SEMILLA, particiones_agrupadas, registros_particiones
from src.preprocesamiento import estrategias_ausencias
from src.sensibilidad_pec3 import EXCLUSIONES, memoria_residente
from src.validacion import REFERENCIAS, crear_pipeline, medir


RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / "reports" / "ajuste_definitivo_logistica_c" / "01_ausencias"


def guardar_json(ruta, contenido):
    temporal = ruta.with_suffix(".tmp")
    with temporal.open("w", encoding="utf-8") as archivo:
        json.dump(contenido, archivo, ensure_ascii=False, indent=2, allow_nan=False)
        archivo.flush()
        os.fsync(archivo.fileno())
    temporal.replace(ruta)


def evaluar(X, y, ajuste, validacion, estrategia, particion, *, parametros=None):
    inicio = perf_counter()
    ficha = {"estrategia": estrategia, "particion": particion,
             "n_ajuste": len(ajuste), "n_validacion": len(validacion)}
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        try:
            configuracion = REFERENCIAS["logistica"] if parametros is None else parametros
            pipeline = crear_pipeline("logistica", "P1", estrategia, {**configuracion, "n_jobs": 1})
            pipeline.fit(X.iloc[ajuste], y.iloc[ajuste])
            probabilidad = pipeline.predict_proba(X.iloc[validacion])[:, 1]
            pre = pipeline.named_steps["preprocesamiento"]
            retenidos = (pre.named_steps["seleccion"].columnas_conservadas_
                         if estrategia == "E3" else X.columns.tolist())
            transformados = pre.named_steps["columnas"].get_feature_names_out().tolist()
            y_val = y.iloc[validacion]
            metricas = medir(y_val, probabilidad, 0.5)
            metricas["accuracy"] = float(np.mean(y_val.to_numpy() == (probabilidad >= 0.5)))
            predicciones = [
                {"registro": int(registro), "observado": int(etiqueta), "probabilidad": float(prob)}
                for registro, etiqueta, prob in zip(y_val.index, y_val, probabilidad, strict=True)
            ]
            ficha.update(estado="completo", metricas=metricas, retenidos=retenidos,
                         columnas_transformadas=transformados, predicciones=predicciones)
        except Exception as error:
            ficha.update(estado="fallo", error=f"{type(error).__name__}: {error}")
    ficha.update(segundos=perf_counter() - inicio, **memoria_residente(),
                 advertencias=[f"{aviso.category.__name__}: {aviso.message}" for aviso in avisos])
    return ficha


def consolidar(resultados, candidatos):
    claves = ("estrategia", "particion")
    metricas = pd.DataFrame([
        {**{k: r[k] for k in (*claves, "n_ajuste", "n_validacion")}, **r["metricas"]}
        for r in resultados
    ])
    resumen = metricas.groupby("estrategia", sort=False)[list(resultados[0]["metricas"])].agg(["mean", "std"])
    resumen.columns = [f"{metrica}_{'media' if estadistico == 'mean' else 'de'}"
                       for metrica, estadistico in resumen.columns]
    seleccionada = max(estrategias_ausencias, key=lambda e: resumen.loc[e, "roc_auc_media"])
    predicciones = pd.DataFrame([
        {**{k: r[k] for k in claves}, **fila}
        for r in resultados for fila in r["predicciones"]
    ]).sort_values(["estrategia", "registro"])
    if len(predicciones) != 891 or predicciones.duplicated(["estrategia", "registro"]).any():
        raise ValueError("Las predicciones fuera de muestra no cubren cada registro una vez por estrategia.")
    retenidos = pd.DataFrame([
        {**{k: r[k] for k in claves}, "predictor": predictor, "retenido": predictor in r["retenidos"]}
        for r in resultados for predictor in candidatos
    ])
    metricas.to_csv(SALIDA / "metricas_particion.csv", index=False)
    resumen.to_csv(SALIDA / "metricas_resumen.csv")
    predicciones.to_csv(SALIDA / "predicciones_fuera_muestra.csv", index=False)
    retenidos.to_csv(SALIDA / "predictores_retenidos.csv", index=False)
    seleccion = {"estrategia": seleccionada, "C_referencia": 1, "n_ajustes": len(resultados),
                 "criterio": "ROC-AUC media; empate exacto por orden E1, E2, E3",
                 "umbral_descriptivo": 0.5, "resultados": resumen.reset_index().to_dict("records")}
    guardar_json(SALIDA / "seleccion.json", seleccion)
    return seleccion


def ejecutar():
    datos = pd.read_csv(RAIZ / "data" / "processed" / "desarrollo_pec3.csv", index_col="registro")
    if len(datos) != 297 or not datos.index.is_unique or datos[GRUPO].isna().any():
        raise ValueError("El conjunto de desarrollo no cumple las comprobaciones de integridad.")
    candidatos = [p for p in PREDICTORES if p not in EXCLUSIONES["C"]]
    X, y = datos[candidatos], datos[OBJETIVO]
    if len(candidatos) != 17 or set(y) != {0, 1}:
        raise ValueError("Los predictores o las clases no coinciden con el protocolo.")
    particiones = particiones_agrupadas(datos, 3)
    asignaciones = registros_particiones(datos, particiones)
    for ficha, (a, v) in zip(asignaciones, particiones, strict=True):
        ficha.update(grupos_solapados=len(set(datos.iloc[a][GRUPO]) & set(datos.iloc[v][GRUPO])),
                     clases_ajuste=y.iloc[a].value_counts().sort_index().to_dict(),
                     clases_validacion=y.iloc[v].value_counts().sort_index().to_dict())

    with threadpool_limits(limits=1):
        bibliotecas = threadpool_info()
        if any(b["num_threads"] != 1 for b in bibliotecas):
            raise RuntimeError("No se pudo limitar a uno todos los grupos de hilos detectados.")
        SALIDA.mkdir(parents=True, exist_ok=False)
        guardar_json(SALIDA / "particiones.json", {
            "divisor": "StratifiedGroupKFold", "n_splits": 3, "shuffle": True,
            "semilla": SEMILLA, "grupo": GRUPO, "particiones": asignaciones,
        })
        control = {"estado": "en_curso", "completados": [], "bibliotecas": bibliotecas}
        guardar_json(SALIDA / "punto_control.json", control)
        resultados = []
        for estrategia in estrategias_ausencias:
            for numero, (ajuste, validacion) in enumerate(particiones, 1):
                nombre = f"{estrategia}_particion_{numero}.json"
                control["en_curso"] = nombre
                guardar_json(SALIDA / "punto_control.json", control)
                ficha = evaluar(X, y, ajuste, validacion, estrategia, numero)
                guardar_json(SALIDA / nombre, ficha)
                if ficha["estado"] == "fallo":
                    control.update(estado="fallo", error=ficha["error"])
                    guardar_json(SALIDA / "punto_control.json", control)
                    raise RuntimeError(f"{nombre}: {ficha['error']}")
                resultados.append(ficha)
                control["completados"].append(nombre)
                control["en_curso"] = None
                guardar_json(SALIDA / "punto_control.json", control)
                print(f"{estrategia}, partición {numero}: ROC-AUC {ficha['metricas']['roc_auc']:.6f}", flush=True)

    seleccion = consolidar(resultados, candidatos)
    control.update(estado="completo", estrategia_seleccionada=seleccion["estrategia"])
    guardar_json(SALIDA / "punto_control.json", control)


if __name__ == "__main__":
    ejecutar()
