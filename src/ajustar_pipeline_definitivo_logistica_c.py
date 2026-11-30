"""Ajuste único y verificación técnica del pipeline definitivo en desarrollo."""
from src.seleccionar_ausencias_logistica_c import RAIZ, guardar_json

import hashlib
import platform
import warnings
from importlib.metadata import version
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits

from src.datos import OBJETIVO, PREDICTORES, SEMILLA
from src.seleccionar_regularizacion_logistica_c import SALIDA as REGULARIZACION, leer_json
from src.seleccionar_umbral_logistica_c import SALIDA as UMBRAL
from src.sensibilidad_pec3 import EXCLUSIONES, memoria_residente
from src.validacion import crear_pipeline

SALIDA = RAIZ / "models/ajuste_definitivo_logistica_c"
CORTE = 0.5643439782946691


def describir(pipeline):
    pre = pipeline.named_steps["preprocesamiento"]
    selector = pre.named_steps["seleccion"]
    columnas = pre.named_steps["columnas"]
    num = columnas.named_transformers_["numericas"]
    cat = columnas.named_transformers_["categoricas"]
    escala = num.named_steps["estandarizar"]
    one_hot = cat.named_steps["codificar"]
    configuracion_one_hot = {**one_hot.get_params(deep=False), "dtype": np.dtype(one_hot.dtype).name}
    numericas, categoricas = columnas.transformers_[0][2], columnas.transformers_[1][2]
    return {
        "entrada_ordenada": pipeline.feature_names_in_.tolist(),
        "retenidos": selector.columnas_conservadas_,
        "proporcion_ausente_tras_consistencia": selector.proporcion_ausente_.to_dict(),
        "umbral_maximo_ausencias": selector.umbral,
        "consistencia": pre.named_steps["consistencia"].kw_args,
        "columnas_transformadas_ordenadas": columnas.get_feature_names_out().tolist(),
        "categorias_one_hot": {
            p: valores.tolist() for p, valores in zip(
                categoricas, cat.named_steps["codificar"].categories_, strict=True)
        },
        "configuracion_one_hot": configuracion_one_hot,
        "imputacion": {
            "numericas": {"estrategia": "median", "valores": dict(zip(
                numericas, num.named_steps["imputar"].statistics_.tolist(), strict=True))},
            "categoricas": {"estrategia": "most_frequent", "valores": dict(zip(
                categoricas, cat.named_steps["imputar"].statistics_.tolist(), strict=True))},
            "conservar_columnas_vacias": num.named_steps["imputar"].keep_empty_features,
        },
        "escalado": {p: {"media": media, "escala": desv, "varianza": var}
                     for p, media, desv, var in zip(numericas, escala.mean_.tolist(),
                         escala.scale_.tolist(), escala.var_.tolist(), strict=True)},
        "configuracion_escalado": escala.get_params(deep=False),
        "hiperparametros": pipeline.named_steps["modelo"].get_params(deep=False),
        "orden_clases": pipeline.classes_.tolist(),
    }


def sha256(ruta):
    with ruta.open("rb") as archivo:
        return hashlib.file_digest(archivo, "sha256").hexdigest()


def ejecutar():
    seleccion = leer_json(UMBRAL / "seleccion.json")
    if (seleccion["estrategia"], seleccion["C"], seleccion["umbral"], seleccion["n_desarrollo"],
            leer_json(UMBRAL / "punto_control.json")["estado"]) != ("E3", 0.1, CORTE, 297, "completo"):
        raise ValueError("El punto de control no coincide con la configuración aprobada.")
    candidatos = [p for p in PREDICTORES if p not in EXCLUSIONES["C"]]
    datos = pd.read_csv(RAIZ / "data/processed/desarrollo_pec3.csv", index_col="registro",
                        usecols=["registro", *candidatos, OBJETIVO])
    X, y = datos[candidatos], datos[OBJETIVO]
    if len(datos) != 297 or not datos.index.is_unique or len(candidatos) != 17 or set(y) != {0, 1}:
        raise ValueError("Los registros, predictores o clases difieren del protocolo.")
    previos = pd.read_csv(UMBRAL / "predicciones_clasificadas.csv")
    pd.testing.assert_series_equal(y.sort_index(),
        previos.set_index("registro")["observado"].sort_index(), check_names=False)
    retenidos_cv = pd.read_csv(REGULARIZACION / "predictores_retenidos.csv")
    referencia = retenidos_cv.loc[retenidos_cv.C.eq(0.1) & retenidos_cv.retenido]

    SALIDA.mkdir(parents=True, exist_ok=False)
    ruta = SALIDA / "pipeline.joblib"
    punto = SALIDA / "punto_control.json"
    control = {"estado": "en_curso", "fase": "ajuste"}
    guardar_json(punto, control)
    inicio = perf_counter()
    tiempos = {}
    with warnings.catch_warnings(record=True) as avisos, threadpool_limits(limits=1):
        warnings.simplefilter("always")
        bibliotecas = threadpool_info()
        try:
            if any(b["num_threads"] != 1 for b in bibliotecas):
                raise RuntimeError("Alguna biblioteca numérica no está limitada a un hilo.")
            pipeline = crear_pipeline("logistica", "P1", "E3", {"C": 0.1, "n_jobs": 1})
            marca = perf_counter()
            pipeline.fit(X, y)
            tiempos["ajuste"] = perf_counter() - marca
            control.update(fase="ajuste_completado")
            guardar_json(punto, control)

            marca = perf_counter()
            ficha = describir(pipeline)
            retenidos = ficha["retenidos"]
            proporciones = ficha["proporcion_ausente_tras_consistencia"]
            limpio = pipeline.named_steps["preprocesamiento"].named_steps["consistencia"].transform(X)
            pd.testing.assert_frame_equal(limpio.drop(columns="capillary_refill_time"),
                                          X.drop(columns="capillary_refill_time"))
            if (proporciones != limpio.isna().mean().to_dict()
                    or retenidos != [p for p in candidatos if proporciones[p] <= 0.50]
                    or ficha["umbral_maximo_ausencias"] != 0.50):
                raise ValueError("La selección E3 no coincide con las ausencias de desarrollo.")
            descartados = [p for p in candidatos if p not in retenidos]
            transformadas = ficha["columnas_transformadas_ordenadas"]
            for p in (*EXCLUSIONES["C"], *descartados):
                if any(c.split("__", 1)[1] == p or c.split("__", 1)[1].startswith(p + "_")
                       for c in transformadas):
                    raise ValueError(f"El predictor excluido {p} aparece en el espacio transformado.")
            coinciden_cv = all(referencia.loc[referencia.particion.eq(i), "predictor"].tolist() == retenidos
                              for i in (1, 2, 3))
            temporal = ruta.with_suffix(".tmp")
            joblib.dump(pipeline, temporal, compress=3)
            temporal.replace(ruta)
            huella = sha256(ruta)
            tiempos["serializacion_e_inspeccion"] = perf_counter() - marca
            control.update(fase="serializado", sha256=huella)
            guardar_json(punto, control)

            marca = perf_counter()
            recuperado = joblib.load(ruta)
            original = pipeline.predict_proba(X)
            copia = recuperado.predict_proba(X)
            np.testing.assert_array_equal(original, copia)
            np.testing.assert_array_equal(pipeline.predict(X), recuperado.predict(X))
            if (ficha["orden_clases"] != [0, 1] or not np.isfinite(copia).all()
                    or not ((copia >= 0) & (copia <= 1)).all()):
                raise ValueError("Las clases o probabilidades del pipeline son inválidas.")
            np.testing.assert_allclose(copia.sum(axis=1), 1, rtol=0, atol=1e-15)
            clases = (copia[:, 1] >= CORTE).astype(int)
            np.testing.assert_array_equal(clases, (original[:, 1] >= CORTE).astype(int))
            np.testing.assert_array_equal(
                (np.array([np.nextafter(CORTE, -np.inf), CORTE, np.nextafter(CORTE, np.inf)])
                 >= CORTE).astype(int), [0, 1, 1])
            metadatos = {
                "familia": "Regresión logística L2", "escenario": "C", "estrategia": "E3",
                "umbral": CORTE, "regla_clasificacion": "1 si P(clase 1) >= umbral; 0 en otro caso",
                "objetivo": OBJETIVO, "significado_clases": {"0": "Sin lesión quirúrgica",
                                                           "1": "Con lesión quirúrgica"},
                "candidatos": candidatos, **ficha, "n_entrenamiento": len(X), "semilla": SEMILLA,
                "excluidos_escenario": {p: "Exclusión aprobada del escenario C" for p in EXCLUSIONES["C"]},
                "excluidos_e3": {p: {"motivo": "Más del 50 % de ausencias tras consistencia",
                                     "proporcion_ausente": proporciones[p]} for p in descartados},
                "retenidos_coinciden_con_validacion": coinciden_cv,
                "dependencias": {"python": platform.python_version(), **{
                    n: version(n) for n in ("numpy", "scipy", "pandas", "scikit-learn",
                                            "joblib", "threadpoolctl", "psutil")}},
                "seleccion": {
                    "validacion": "StratifiedGroupKFold, 3 particiones, shuffle=True, semilla 42",
                    "grupo": "hospital_number",
                    "ausencias": "E1, E2 y E3 con C = 1 por ROC-AUC media",
                    "regularizacion": "C = 0,1; 1 y 10 con E3 por ROC-AUC media",
                    "umbral": seleccion["justificacion"],
                },
                "entrada": {
                    "formato": "DataFrame con las 17 columnas candidatas en el orden indicado",
                    "ausencias": "np.nan; las columnas deben estar presentes incluso si falta su valor",
                    "numéricas": "Valores numéricos en la escala original del escenario C",
                    "categóricas": "Códigos numéricos UCI; OneHotEncoder ignora códigos no vistos",
                    "capillary_refill_time": "El código 3 se trata como ausente dentro del pipeline",
                    "identificadores": "registro y hospital_number se mantienen fuera de la entrada",
                    "salida": "Usar predict_proba en la columna de clase 1 y aplicar el umbral de metadatos",
                },
                "artefacto": ruta.name, "sha256": huella,
            }
            guardar_json(SALIDA / "metadatos.json", metadatos)
            relectura = leer_json(SALIDA / "metadatos.json")
            if relectura != metadatos or sha256(ruta) != relectura["sha256"] or describir(recuperado) != ficha:
                raise ValueError("La relectura de los metadatos o del pipeline no coincide con el original.")
            guardar_json(SALIDA / "verificacion.json", {
                "alcance": "Comprobación técnica en registros de entrenamiento",
                "n_registros": len(X), "probabilidades_exactas": True, "clases_nativas_exactas": True,
                "diferencia_maxima_probabilidad": float(np.max(np.abs(original - copia))),
                "clases_con_umbral_exactas": True, "frontera_umbral_verificada": True,
                "probabilidades_finitas_y_validas": True, "exclusiones_verificadas": True,
                "integridad_y_metadatos_verificados": True, "sha256": huella,
            })
            tiempos["verificacion"] = perf_counter() - marca
            control.update(estado="completo", fase="verificado")
        except Exception as error:
            control.update(estado="fallo", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            guardar_json(SALIDA / "ejecucion.json", {
                **control, "segundos_total": perf_counter() - inicio, "segundos_por_fase": tiempos,
                **memoria_residente(), "bibliotecas": bibliotecas,
                "advertencias": [f"{a.category.__name__}: {a.message}" for a in avisos],
            })
            guardar_json(punto, control)


if __name__ == "__main__":
    ejecutar()
