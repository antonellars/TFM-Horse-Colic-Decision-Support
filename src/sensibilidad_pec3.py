"""Análisis de sensibilidad complementario de PEC3."""
import json
import sys
import warnings
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_info, threadpool_limits

from src.datos import GRUPO, OBJETIVO, PREDICTORES
from src.validacion import crear_pipeline, elegir_umbral, medir, seleccionar

MODELOS = ("logistica", "random_forest")
EXCLUSIONES = {"B": ("abdomen",), "C": ("abdomen", "age", "total_protein")}
INFORMES = Path("reports/sensibilidad_pec3")
MODELOS_GUARDADOS = Path("models/sensibilidad_pec3")


def memoria_residente():
    try:
        memoria = psutil.Process().memory_info()
    except (psutil.Error, OSError, NotImplementedError):
        return dict(pico_residente_mib=None, residente_mib=None)
    pico = getattr(memoria, "peak_wset", None)
    return dict(pico_residente_mib=pico / 1024**2 if pico is not None else None,
                residente_mib=memoria.rss / 1024**2)


def particion_guardada(datos, ficha, numero):
    assert ficha["particion"] == numero
    ajuste, validacion = (datos.index.get_indexer(ficha[clave]) for clave in ("ajuste", "validacion"))
    assert np.array_equal(np.sort(np.r_[ajuste, validacion]), np.arange(len(datos)))
    assert set(datos.iloc[ajuste][GRUPO]).isdisjoint(datos.iloc[validacion][GRUPO])
    assert datos.iloc[ajuste][OBJETIVO].nunique() == datos.iloc[validacion][OBJETIVO].nunique() == 2
    return ajuste, validacion


def exportar(tabla, ruta):
    tabla.to_csv(ruta, index=False)
    leida = pd.read_csv(ruta, float_precision="round_trip")
    pd.testing.assert_frame_equal(tabla.mask(tabla.eq("")), leida, check_dtype=False, check_exact=True)


def ejecutar(escenario, modelo, externa):
    inicio = perf_counter()
    excluidas = set(EXCLUSIONES[escenario])
    predictores = tuple(variable for variable in PREDICTORES if variable not in excluidas)
    bloque = INFORMES / escenario / f"externa_{externa}" / modelo
    ruta_pipeline = MODELOS_GUARDADOS / escenario / f"{modelo}_externa_{externa}.joblib"
    if ruta_pipeline.exists():
        raise FileExistsError(ruta_pipeline)
    bloque.mkdir(parents=True, exist_ok=False)
    ajustes, candidatos = [], []
    try:
        datos = pd.read_csv("data/processed/desarrollo_pec3.csv", index_col="registro")
        assert len(datos) == 297 and datos.index.is_unique and len(predictores) == {"B": 19, "C": 17}[escenario]
        externas = json.loads(Path("data/processed/particiones_externas_pec3.json").read_text(encoding="utf-8"))
        internas = json.loads(Path("reports/modelado_pec3/particiones_internas.json").read_text(encoding="utf-8"))
        a, v = particion_guardada(datos, externas[externa - 1], externa)
        ajuste, validacion = datos.iloc[a], datos.iloc[v]
        ficha_interna = internas[externa - 1]
        assert ficha_interna["externa"] == externa and len(ficha_interna["internas"]) == 3
        divisiones = [particion_guardada(ajuste, ficha, i)
                     for i, ficha in enumerate(ficha_interna["internas"], 1)]
        assert np.array_equal(np.sort(np.concatenate([v for _, v in divisiones])), np.arange(len(ajuste)))
        config, prob_interna = seleccionar(
            ajuste, divisiones, modelo, externa, candidatos, ajustes,
            predictores=predictores, detener_ante_error=True, buscar_proteina=escenario == "B",
        )
        proteina, estrategia, parametros = config
        esperados = {"logistica": 21, "random_forest": 36}[modelo]
        assert len(ajustes) == esperados - (6 if escenario == "C" else 0)
        if escenario == "C":
            assert proteina == "P1" and all(fila["etapa"] != "proteina" for fila in candidatos)
        assert np.isfinite(prob_interna).all()
        umbral = elegir_umbral(ajuste[OBJETIVO], prob_interna)
        interno = medir(ajuste[OBJETIVO], prob_interna, umbral)
        assert interno["especificidad"] >= 0.60
        Xv, yv = validacion.loc[:, list(predictores)], validacion[OBJETIVO]
        pipeline = crear_pipeline(modelo, proteina, estrategia, parametros)
        inicio_externo = perf_counter()
        with warnings.catch_warnings(record=True) as avisos:
            warnings.simplefilter("always")
            pipeline.fit(ajuste.loc[:, list(predictores)], ajuste[OBJETIVO])
            prob = pipeline.predict_proba(Xv)[:, 1]
        segundos_externo = perf_counter() - inicio_externo
        assert np.isfinite(prob).all() and ((prob >= 0) & (prob <= 1)).all()
        ruta_pipeline.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, ruta_pipeline)
        del pipeline
        pipeline = joblib.load(ruta_pipeline)
        assert tuple(pipeline.feature_names_in_) == predictores
        transformador = pipeline.named_steps["preprocesamiento"].named_steps["columnas"]
        assert set(transformador.feature_names_in_).issubset(predictores)
        for nombre, rama, columnas in transformador.transformers_:
            if nombre != "remainder":
                assert set(columnas).issubset(predictores)
            if nombre == "ausencia":
                assert {columnas[i] for i in rama.features_}.isdisjoint(excluidas)
        nombres_transformados = transformador.get_feature_names_out().tolist()
        assert len(nombres_transformados) == pipeline.named_steps["modelo"].n_features_in_
        np.testing.assert_allclose(pipeline.predict_proba(Xv)[:, 1], prob, atol=1e-12, rtol=0)
        del pipeline
        claves = dict(modelo=modelo, externa=externa)
        predicciones = pd.DataFrame(dict(
            **claves, registro=validacion.index, y_real=yv.to_numpy(), probabilidad=prob,
            umbral_interno=umbral, clase_umbral_interno=(prob >= umbral).astype(int),
            clase_umbral_05=(prob >= 0.5).astype(int),
        ))
        folds = np.empty(len(ajuste), dtype=int)
        for numero, (_, v_interna) in enumerate(divisiones, 1):
            folds[v_interna] = numero
        oof = pd.DataFrame(dict(**claves, interna=folds, registro=ajuste.index,
                                y_real=ajuste[OBJETIVO].to_numpy(), probabilidad=prob_interna))
        metricas = []
        for criterio, corte in (("0.5", 0.5), ("interno", umbral)):
            vn, fp, fn, vp = confusion_matrix(yv, prob >= corte, labels=[0, 1]).ravel()
            metricas.append(dict(**claves, criterio=criterio, umbral=corte, VN=vn, FP=fp, FN=fn, VP=vp,
                                 **medir(yv, prob, corte)))
        for nombre, tabla in (("ajustes_busqueda", pd.DataFrame(ajustes)), ("candidatos", pd.DataFrame(candidatos)),
                              ("predicciones_externas", predicciones), ("predicciones_internas", oof),
                              ("metricas", pd.DataFrame(metricas))):
            exportar(tabla, bloque / f"{nombre}.csv")
        registro = dict(**claves, estado="completo", proteina=proteina, estrategia=estrategia,
                        busqueda_proteina=escenario == "B",
                        parametros=parametros, umbral=umbral, especificidad_interna=interno["especificidad"],
                        sensibilidad_interna=interno["sensibilidad"], ajustes_busqueda=len(ajustes),
                        reajustes_externos=1, ajustes_adicionales_umbral=0, segundos_externo=segundos_externo,
                        avisos_externos=[str(aviso.message) for aviso in avisos], pipeline=ruta_pipeline.as_posix(),
                        predictores=list(predictores), variables_transformadas=nombres_transformados,
                        segundos=perf_counter() - inicio, **memoria_residente())
        ruta = bloque / "ejecucion.json"
        ruta.write_text(json.dumps(registro, ensure_ascii=False, indent=2), encoding="utf-8")
        assert json.loads(ruta.read_text(encoding="utf-8")) == registro
        print(json.dumps(registro, ensure_ascii=False))
    except Exception as error:
        (bloque / "error.json").write_text(json.dumps({
            "estado": "incompleto", "error": f"{type(error).__name__}: {error}",
            "segundos": perf_counter() - inicio,
            **memoria_residente(),
            "ajustes_busqueda": ajustes,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        raise


def comparar():
    claves = ["modelo", "externa", "criterio"]
    original = pd.read_csv("reports/modelado_pec3/metricas.csv", dtype={"criterio": str})
    original = original.loc[original.modelo.isin(MODELOS)]
    pred_a = pd.read_csv("reports/modelado_pec3/predicciones_externas.csv")
    pred_a = pred_a.loc[pred_a.modelo.isin(MODELOS)]
    identidad = ["modelo", "externa", "registro", "y_real"]
    assert len(pred_a) == 594 and not pred_a.duplicated(["modelo", "registro"]).any()
    conteos = []
    for (modelo, externa), grupo in pred_a.groupby(["modelo", "externa"]):
        for criterio, columna in (("0.5", "clase_umbral_05"), ("interno", "clase_umbral_interno")):
            vn, fp, fn, vp = confusion_matrix(grupo.y_real, grupo[columna], labels=[0, 1]).ravel()
            conteos.append(dict(modelo=modelo, externa=externa, criterio=criterio, VN=vn, FP=fp, FN=fn, VP=vp))
    original = original.merge(pd.DataFrame(conteos), on=claves, validate="one_to_one")
    metricas = {"A": original}
    for escenario, esperados in (("B", 285), ("C", 225)):
        bloques = [INFORMES / escenario / f"externa_{i}" / modelo
                   for i in range(1, 6) for modelo in MODELOS]
        registros = [json.loads((bloque / "ejecucion.json").read_text(encoding="utf-8"))
                     for bloque in bloques]
        assert all(registro["estado"] == "completo" for registro in registros)
        assert [sum(registro[k] for registro in registros)
                for k in ("ajustes_busqueda", "reajustes_externos", "ajustes_adicionales_umbral")] == [esperados, 10, 0]
        predicciones = pd.concat([pd.read_csv(b / "predicciones_externas.csv") for b in bloques],
                                 ignore_index=True)
        pd.testing.assert_frame_equal(pred_a[identidad].reset_index(drop=True), predicciones[identidad])
        metricas[escenario] = pd.concat([pd.read_csv(b / "metricas.csv", dtype={"criterio": str})
                                       for b in bloques], ignore_index=True)
    columnas = ["roc_auc", "sensibilidad", "especificidad", "vpp", "f1", "balanced_accuracy",
                "average_precision", "brier"]
    cuentas = ["VN", "FP", "FN", "VP"]
    pares = []
    for referencia, comparado in (("A", "B"), ("A", "C"), ("B", "C")):
        izquierda, derecha = (metricas[escenario][claves + columnas + cuentas]
                               for escenario in (referencia, comparado))
        par = izquierda.merge(derecha, on=claves, suffixes=("_referencia", "_comparado"),
                              validate="one_to_one")
        assert len(par) == 20
        par.insert(0, "contraste", f"{comparado}-{referencia}")
        for nombre in columnas + cuentas:
            par[f"delta_{nombre}"] = par[f"{nombre}_comparado"] - par[f"{nombre}_referencia"]
        pares.append(par)
    acumuladas_a = pd.read_csv(
        "reports/tables/evaluacion_pec3/matrices_y_metricas_acumuladas.csv", dtype={"criterio": str},
    ).set_index(["modelo", "criterio"])
    resumen = []
    for escenario, tabla in metricas.items():
        for (modelo, criterio), grupo in tabla.groupby(["modelo", "criterio"]):
            assert len(grupo) == 5
            fila = dict(escenario=escenario, modelo=modelo, criterio=criterio)
            for nombre in columnas:
                fila[f"{nombre}_media"] = grupo[nombre].mean()
                fila[f"{nombre}_de"] = grupo[nombre].std()
            for cuenta in cuentas:
                valor = grupo[cuenta].sum()
                if escenario == "A":
                    assert valor == acumuladas_a.loc[(modelo, criterio), cuenta]
                fila[cuenta] = int(valor)
            resumen.append(fila)
    for nombre, tabla in (("diferencias_pareadas_A_B_C", pd.concat(pares, ignore_index=True)),
                          ("comparacion_A_B_C", pd.DataFrame(resumen))):
        ruta = INFORMES / f"{nombre}.csv"
        assert not ruta.exists()
        exportar(tabla, ruta)
    print("Comparación A, B y C verificada.")


if __name__ == "__main__":
    with threadpool_limits(limits=1), joblib.parallel_config(n_jobs=1):
        assert all(pool["num_threads"] == 1 for pool in threadpool_info())
        if sys.argv[1:] == ["comparar"]:
            comparar()
        else:
            escenario, modelo, externa = ["B", *sys.argv[1:]] if len(sys.argv) == 3 else sys.argv[1:]
            assert escenario in EXCLUSIONES and modelo in MODELOS and int(externa) in range(1, 6)
            ejecutar(escenario, modelo, int(externa))
