"""Preparación de los conjuntos de PEC3 y verificación de sus particiones."""
import json

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

OBJETIVO = "surgical_lesion"
GRUPO = "hospital_number"
SEMILLA = 42
PREDICTORES = (
    "age", "rectal_temperature", "pulse", "respiratory_rate",
    "temperature_extremities", "peripheral_pulse", "mucous_membranes",
    "capillary_refill_time", "pain", "peristalsis", "abdominal_distension",
    "nasogastric_tube", "nasogastric_reflux", "nasogastric_reflux_ph",
    "rectal_exam_feces", "abdomen", "packed_cell_volume", "total_protein",
    "abdominocentesis_appearance", "abdomcentesis_total_protein",
)


def preparar_conjuntos(raiz):
    columnas = [None, PREDICTORES[0], GRUPO, *PREDICTORES[1:], None, OBJETIVO]
    conjuntos = []
    for archivo in ("horse-colic.data", "horse-colic.test"):
        datos = pd.read_csv(raiz / "data" / "raw" / archivo, sep=r"\s+", header=None, na_values="?")
        if datos.shape[1] != 28:
            raise ValueError(f"El archivo {archivo} debe tener 28 campos.")
        datos = datos.iloc[:, [i for i, nombre in enumerate(columnas) if nombre is not None]]
        datos.columns = [nombre for nombre in columnas if nombre is not None]
        datos.index = pd.RangeIndex(1, len(datos) + 1, name="registro")
        datos[OBJETIVO] = datos[OBJETIVO].map({1: 1, 2: 0}).astype(int)
        conjuntos.append(datos.loc[:, [*PREDICTORES, GRUPO, OBJETIVO]])
    original, prueba = conjuntos
    desarrollo = original.loc[~original[GRUPO].isin(prueba[GRUPO])].copy()
    assert len(desarrollo) == 297 and len(prueba) == 68
    return desarrollo, prueba


def particiones_agrupadas(datos, n_splits):
    divisor = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEMILLA)
    particiones = tuple(divisor.split(datos.loc[:, list(PREDICTORES)], datos[OBJETIVO], datos[GRUPO]))
    for ajuste, validacion in particiones:
        a, v = datos.iloc[ajuste], datos.iloc[validacion]
        assert set(a[GRUPO]).isdisjoint(v[GRUPO])
        assert a[OBJETIVO].nunique() == v[OBJETIVO].nunique() == 2
    assert sorted(int(i) for _, val in particiones for i in val) == list(range(len(datos)))
    return particiones


def registros_particiones(datos, particiones):
    return [
        {"particion": numero, "ajuste": datos.index.take(ajuste).tolist(),
         "validacion": datos.index.take(validacion).tolist()}
        for numero, (ajuste, validacion) in enumerate(particiones, 1)
    ]


def cargar_desarrollo(raiz):
    carpeta = raiz / "data" / "processed"
    datos = pd.read_csv(carpeta / "desarrollo_pec3.csv", index_col="registro")
    assert datos.index.is_unique and len(datos) == 297
    particiones = particiones_agrupadas(datos, 5)
    guardadas = json.loads((carpeta / "particiones_externas_pec3.json").read_text(encoding="utf-8"))
    assert registros_particiones(datos, particiones) == guardadas
    return datos, particiones
