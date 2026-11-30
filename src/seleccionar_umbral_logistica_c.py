"""Selección del umbral a partir de las probabilidades exportadas en desarrollo."""
from src.seleccionar_regularizacion_logistica_c import (
    SALIDA as REGULARIZACION, cargar_particiones, comprobar_predicciones, leer_json,
)

from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve
from threadpoolctl import threadpool_info, threadpool_limits

from src.datos import OBJETIVO
from src.seleccionar_ausencias_logistica_c import RAIZ, guardar_json
from src.sensibilidad_pec3 import memoria_residente
from src.validacion import elegir_umbral, medir

SALIDA = REGULARIZACION.with_name("03_umbral")
MINIMO = 0.60
C = 0.1
ESTRATEGIA = "E3"


def recuperar():
    seleccion = leer_json(REGULARIZACION / "seleccion.json")
    control = leer_json(REGULARIZACION / "punto_control.json")
    if (seleccion["C_seleccionado"], seleccion["estrategia"],
            control["estado"], control["C_seleccionado"]) != (C, ESTRATEGIA, "completo", C):
        raise ValueError("La configuración exportada no coincide con E3 y C = 0,1.")
    origen = pd.read_csv(REGULARIZACION / "predicciones_fuera_muestra.csv", float_precision="round_trip")
    pred = origen.loc[origen.C.eq(C)].copy()
    columnas = ["registro", "observado", "probabilidad"]
    datos = pd.read_csv(RAIZ / "data/processed/desarrollo_pec3.csv", index_col="registro",
                        usecols=["registro", OBJETIVO, "hospital_number"])
    if (len(pred) != 297 or not pred.registro.is_unique or not datos.index.is_unique
            or set(pred.registro) != set(datos.index) or set(pred.observado) != {0, 1}
            or set(pred.particion) != {1, 2, 3} or datos.hospital_number.isna().any()
            or not np.isfinite(pred.probabilidad).all() or not pred.probabilidad.between(0, 1).all()):
        raise ValueError("La cobertura, las clases o las probabilidades exportadas no son válidas.")
    asignaciones = leer_json(REGULARIZACION / "particiones.json")
    divisiones = cargar_particiones(datos, asignaciones)
    for numero, (_, validacion) in enumerate(divisiones, 1):
        nombre = f"C_{C}_particion_{numero}.json"
        ficha = leer_json(REGULARIZACION / nombre)
        if (nombre not in control["completados"] or
                (ficha["C"], ficha["estrategia"], ficha["particion"], ficha["estado"]) !=
                (C, ESTRATEGIA, numero, "completo")):
            raise ValueError(f"No se verificó la configuración de {nombre}.")
        comprobar_predicciones(ficha, datos.iloc[validacion][OBJETIVO])
        guardadas = pred.loc[pred.particion.eq(numero), columnas].sort_values("registro")
        checkpoint = pd.DataFrame(ficha["predicciones"]).sort_values("registro")
        pd.testing.assert_frame_equal(guardadas.reset_index(drop=True),
                                      checkpoint.reset_index(drop=True), check_exact=True)
    pred["estrategia"] = ESTRATEGIA
    return pred


def candidatos(y, probabilidad, umbral):
    fpr, sensibilidad, cortes = roc_curve(y, probabilidad, drop_intermediate=False)
    cortes[0] = np.nextafter(probabilidad.max(), np.inf)
    tabla = pd.DataFrame({"umbral": cortes, "sensibilidad": sensibilidad, "especificidad": 1 - fpr})
    tabla["elegible"] = tabla.especificidad.ge(MINIMO)
    tabla["seleccionado"] = tabla.umbral.eq(umbral)
    mejor = tabla.loc[tabla.elegible].sort_values(
        ["sensibilidad", "especificidad", "umbral"], ascending=False).iloc[0]
    if mejor.umbral != umbral:
        raise ValueError("La tabla de candidatos no reproduce la selección aprobada.")
    return tabla


def comparar(pred, cortes):
    filas = []
    subconjuntos = [("acumulado", pred), *pred.groupby("particion", sort=True)]
    for criterio, umbral in cortes.items():
        pred[f"clase_{criterio}"] = pred.probabilidad.ge(umbral).astype(int)
        for ambito, registros in subconjuntos:
            y, prob = registros.observado, registros.probabilidad
            vn, fp, fn, vp = confusion_matrix(y, prob.ge(umbral), labels=[0, 1]).ravel()
            metricas = medir(y, prob, umbral)
            filas.append({
                "criterio": criterio, "umbral": umbral, "ambito": str(ambito), "n": len(y),
                **{k: metricas[k] for k in ("sensibilidad", "especificidad", "vpp", "f1", "balanced_accuracy")},
                "vn": vn, "fp": fp, "fn": fn, "vp": vp,
            })
    return pd.DataFrame(filas)


def ejecutar():
    SALIDA.mkdir(parents=True, exist_ok=False)
    control = {"estado": "en_curso"}
    guardar_json(SALIDA / "punto_control.json", control)
    inicio = perf_counter()
    with warnings.catch_warnings(record=True) as avisos, threadpool_limits(limits=1):
        warnings.simplefilter("always")
        bibliotecas = threadpool_info()
        try:
            if any(b["num_threads"] != 1 for b in bibliotecas):
                raise RuntimeError("No se pudo limitar a uno todos los grupos de hilos detectados.")
            pred = recuperar()
            y, probabilidad = pred.observado.to_numpy(), pred.probabilidad.to_numpy()
            umbral = elegir_umbral(y, probabilidad, especificidad_minima=MINIMO)
            tabla = candidatos(y, probabilidad, umbral)
            comparacion = comparar(pred, {"convencional": 0.5, "seleccionado": umbral})
            acumuladas = comparacion.loc[comparacion.ambito.eq("acumulado")]
            por_particion = comparacion.loc[comparacion.ambito.ne("acumulado")]
            medias = por_particion.groupby("criterio", sort=False)[
                ["sensibilidad", "especificidad", "vpp", "f1", "balanced_accuracy"]].mean()
            for nombre, salida in {
                "umbrales_candidatos": tabla, "comparacion_acumulada": acumuladas,
                "metricas_particion": por_particion, "medias_particion": medias.reset_index(),
                "predicciones_clasificadas": pred,
                "matrices_confusion": comparacion[["criterio", "ambito", "vn", "fp", "fn", "vp"]],
            }.items():
                salida.to_csv(SALIDA / f"{nombre}.csv", index=False)
            guardar_json(SALIDA / "seleccion.json", {
                "umbral": umbral, "umbral_convencional": 0.5, "estrategia": ESTRATEGIA, "C": C,
                "n_desarrollo": len(pred), "especificidad_minima": MINIMO, "n_candidatos": len(tabla),
                "justificacion": ("Máxima sensibilidad con especificidad ≥ 0,60. "
                                  "Desempates por mayor especificidad y mayor umbral."),
                "alcance": ("Selección interna en desarrollo. La especificidad mínima es un criterio "
                            "experimental sin validación clínica. Las métricas se obtuvieron con las "
                            "mismas predicciones utilizadas para seleccionar el umbral."),
            })
            control.update(estado="completo", umbral=umbral)
        except Exception as error:
            control.update(estado="fallo", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            guardar_json(SALIDA / "ejecucion.json", {
                **control, "segundos": perf_counter() - inicio, **memoria_residente(),
                "bibliotecas": bibliotecas, "n_ajustes": 0,
                "advertencias": [f"{a.category.__name__}: {a.message}" for a in avisos],
            })
            guardar_json(SALIDA / "punto_control.json", control)


if __name__ == "__main__":
    ejecutar()
