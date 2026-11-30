"""Selección agrupada de C para la logística L2 del escenario C con E3."""
from src.seleccionar_ausencias_logistica_c import (
    RAIZ, SALIDA as AUSENCIAS, evaluar, guardar_json,
)

import json

import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits

from src.datos import GRUPO, OBJETIVO, PREDICTORES, SEMILLA
from src.sensibilidad_pec3 import EXCLUSIONES
from src.validacion import FIJOS, REFERENCIAS, REJILLAS

SALIDA = AUSENCIAS.with_name("02_regularizacion")
ESTRATEGIA = "E3"
REFERENCIA = REFERENCIAS["logistica"]["C"]
VALORES_C = [REFERENCIA, *(p["C"] for p in REJILLAS["logistica"] if p["C"] != REFERENCIA)]


def leer_json(ruta):
    return json.loads(ruta.read_text(encoding="utf-8"))


def comprobar_predicciones(ficha, y_validacion):
    pred = ficha["predicciones"]
    if [(p["registro"], p["observado"]) for p in pred] != list(y_validacion.items()):
        raise ValueError(f"Registros o etiquetas distintos en la partición {ficha['particion']}.")
    if not all(0 <= p["probabilidad"] <= 1 for p in pred):
        raise ValueError("Se encontraron probabilidades fuera de [0, 1].")


def cargar_particiones(datos, asignaciones):
    protocolo = {"divisor": "StratifiedGroupKFold", "n_splits": 3,
                 "shuffle": True, "semilla": SEMILLA, "grupo": GRUPO}
    if any(asignaciones[k] != valor for k, valor in protocolo.items()):
        raise ValueError("El protocolo guardado difiere del aprobado.")
    fichas = asignaciones["particiones"]
    if [f["particion"] for f in fichas] != [1, 2, 3]:
        raise ValueError("Las tres particiones guardadas no se identificaron en el orden esperado.")
    if sorted(r for f in fichas for r in f["validacion"]) != sorted(datos.index):
        raise ValueError("La validación guardada no cubre exactamente los registros de desarrollo.")
    divisiones = []
    for ficha in fichas:
        if sorted(ficha["ajuste"] + ficha["validacion"]) != sorted(datos.index):
            raise ValueError("La partición guardada no divide exactamente los registros de desarrollo.")
        ajuste = datos.index.get_indexer(ficha["ajuste"])
        validacion = datos.index.get_indexer(ficha["validacion"])
        a, v = datos.iloc[ajuste], datos.iloc[validacion]
        if set(a[GRUPO]) & set(v[GRUPO]) or ficha["grupos_solapados"] != 0:
            raise ValueError("Hay solapamiento entre grupos hospitalarios.")
        for subconjunto, clave in ((a, "clases_ajuste"), (v, "clases_validacion")):
            clases = {str(k): n for k, n in subconjunto[OBJETIVO].value_counts().items()}
            if clases.keys() != {"0", "1"} or clases != ficha[clave]:
                raise ValueError("Las clases no coinciden con la partición guardada.")
        divisiones.append((ajuste, validacion))
    return divisiones


def metricas_fila(ficha):
    return {**{k: ficha[k] for k in ("C", "particion", "n_ajuste", "n_validacion", "origen")},
            **ficha["metricas"]}


def cargar_referencia(y, divisiones):
    seleccion = leer_json(AUSENCIAS / "seleccion.json")
    control = leer_json(AUSENCIAS / "punto_control.json")
    if (seleccion["estrategia"], seleccion["C_referencia"], control["estado"]) != (
            ESTRATEGIA, REFERENCIA, "completo"):
        raise ValueError("El bloque de ausencias no contiene la referencia aprobada.")
    previas = pd.read_csv(AUSENCIAS / "predicciones_fuera_muestra.csv", float_precision="round_trip")
    metricas = pd.read_csv(AUSENCIAS / "metricas_particion.csv", float_precision="round_trip")
    resultados = []
    for numero, (ajuste, validacion) in enumerate(divisiones, 1):
        nombre = f"{ESTRATEGIA}_particion_{numero}.json"
        ficha = leer_json(AUSENCIAS / nombre)
        if (nombre not in control["completados"] or
                (ficha["estado"], ficha["estrategia"], ficha["particion"],
                 ficha["n_ajuste"], ficha["n_validacion"]) !=
                ("completo", ESTRATEGIA, numero, len(ajuste), len(validacion))):
            raise ValueError(f"Punto de control de referencia inválido: {nombre}.")
        comprobar_predicciones(ficha, y.iloc[validacion])
        guardadas = previas.loc[(previas.estrategia == ESTRATEGIA) & (previas.particion == numero)]
        guardadas = guardadas.set_index("registro")[["observado", "probabilidad"]].sort_index()
        checkpoint = pd.DataFrame(ficha["predicciones"]).set_index("registro").sort_index()
        pd.testing.assert_frame_equal(guardadas, checkpoint, check_exact=True)
        fila = metricas.loc[(metricas.estrategia == ESTRATEGIA) & (metricas.particion == numero)]
        if len(fila) != 1 or fila[list(ficha["metricas"])].iloc[0].to_dict() != ficha["metricas"]:
            raise ValueError(f"Las métricas de referencia difieren en la partición {numero}.")
        resultados.append({**ficha, "C": REFERENCIA, "origen": "reutilizado"})
    return resultados


def consolidar(resultados, candidatos, y):
    metricas = pd.DataFrame([metricas_fila(f) for f in resultados])
    resumen = metricas.groupby("C", sort=False).agg(
        roc_auc_media=("roc_auc", "mean"), roc_auc_de=("roc_auc", "std"),
        brier_medio=("brier", "mean"),
    )
    elegido = max(VALORES_C, key=lambda c: resumen.loc[c, "roc_auc_media"])
    predicciones = pd.DataFrame([
        {"C": f["C"], "particion": f["particion"], **pred}
        for f in resultados for pred in f["predicciones"]
    ]).sort_values(["C", "registro"])
    for c in VALORES_C:
        filas = predicciones.loc[predicciones.C == c]
        if list(zip(filas.registro, filas.observado, strict=True)) != list(y.sort_index().items()):
            raise ValueError(f"C = {c} no cubre exactamente los registros y etiquetas esperados.")
    retenidos = pd.DataFrame([
        {"C": f["C"], "particion": f["particion"], "predictor": p, "retenido": p in f["retenidos"]}
        for f in resultados for p in candidatos
    ])
    metricas.to_csv(SALIDA / "metricas_particion.csv", index=False)
    resumen.to_csv(SALIDA / "metricas_resumen.csv")
    predicciones.to_csv(SALIDA / "predicciones_fuera_muestra.csv", index=False)
    retenidos.to_csv(SALIDA / "predictores_retenidos.csv", index=False)
    guardar_json(SALIDA / "seleccion.json", {
        "C_seleccionado": elegido, "estrategia": ESTRATEGIA,
        "justificacion": "Mayor ROC-AUC media en las tres particiones agrupadas de desarrollo.",
        "desempate_exacto": VALORES_C, "resultados": resumen.reset_index().to_dict("records"),
    })
    return elegido


def ejecutar():
    datos = pd.read_csv(RAIZ / "data" / "processed" / "desarrollo_pec3.csv", index_col="registro")
    candidatos = [p for p in PREDICTORES if p not in EXCLUSIONES["C"]]
    X, y = datos[candidatos], datos[OBJETIVO]
    if (len(datos) != 297 or not datos.index.is_unique or datos[GRUPO].isna().any()
            or len(candidatos) != 17 or set(y) != {0, 1}):
        raise ValueError("El conjunto de desarrollo no cumple las comprobaciones de integridad.")
    asignaciones = leer_json(AUSENCIAS / "particiones.json")
    divisiones = cargar_particiones(datos, asignaciones)
    referencia = cargar_referencia(y, divisiones)
    resultados = list(referencia)

    with threadpool_limits(limits=1):
        bibliotecas = threadpool_info()
        if any(b["num_threads"] != 1 for b in bibliotecas):
            raise RuntimeError("No se pudo limitar a uno todos los grupos de hilos detectados.")
        SALIDA.mkdir(parents=True, exist_ok=False)
        guardar_json(SALIDA / "particiones.json", asignaciones)
        guardar_json(SALIDA / "hiperparametros.json", {
            "orden_C": VALORES_C, "C_reutilizado": REFERENCIA, "estrategia": ESTRATEGIA,
            "configuracion_fija": {**FIJOS["logistica"], "n_jobs": 1},
            "umbral_descriptivo": 0.5,
        })
        control = {"estado": "en_curso", "completados": [], "bibliotecas": bibliotecas,
                   "reutilizados": [f"../01_ausencias/E3_particion_{i}.json" for i in range(1, 4)]}
        for c in VALORES_C[1:]:
            for numero, (ajuste, validacion) in enumerate(divisiones, 1):
                nombre = f"C_{c}_particion_{numero}.json"
                control["en_curso"] = nombre
                guardar_json(SALIDA / "punto_control.json", control)
                ficha = evaluar(X, y, ajuste, validacion, ESTRATEGIA, numero, parametros={"C": c})
                ficha.update(C=c, origen="ajuste_nuevo")
                if ficha["estado"] == "completo":
                    try:
                        comprobar_predicciones(ficha, y.iloc[validacion])
                        if ficha["retenidos"] != referencia[numero - 1]["retenidos"]:
                            raise ValueError("Los predictores retenidos difieren de la referencia E3.")
                    except ValueError as error:
                        ficha.update(estado="fallo", error=str(error))
                guardar_json(SALIDA / nombre, ficha)
                if ficha["estado"] == "fallo":
                    control.update(estado="fallo", error=ficha["error"])
                    guardar_json(SALIDA / "punto_control.json", control)
                    raise RuntimeError(f"{nombre}: {ficha['error']}")
                resultados.append(ficha)
                control["completados"].append(nombre)
                control["en_curso"] = None
                guardar_json(SALIDA / "punto_control.json", control)
                print(f"C={c}, partición {numero}: ROC-AUC {ficha['metricas']['roc_auc']:.6f}", flush=True)

    elegido = consolidar(resultados, candidatos, y)
    control.update(estado="completo", C_seleccionado=elegido)
    guardar_json(SALIDA / "punto_control.json", control)


if __name__ == "__main__":
    ejecutar()
