"""Evaluación de los cinco pipelines externos ya ajustados del escenario C."""
import json
import sys
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score, roc_curve
from threadpoolctl import threadpool_info, threadpool_limits

from src.datos import OBJETIVO, PREDICTORES
from src.sensibilidad_pec3 import exportar, memoria_residente
from src.validacion import FIJOS, medir

TABLAS = Path("reports/tables/evaluacion_logistica_c")
FIGURAS = Path("reports/figures/evaluacion_logistica_c")
ORIGEN = Path("reports/sensibilidad_pec3/C")
VARIABLES = tuple(x for x in PREDICTORES if x not in ("abdomen", "age", "total_protein"))
CORTES = {"0.5": "clase_umbral_05", "interno": "clase_umbral_interno"}
NIVELES = {
    "temperature_extremities": range(1, 5), "peripheral_pulse": range(1, 5),
    "mucous_membranes": range(1, 7), "capillary_refill_time": (1, 2), "pain": range(1, 6),
    "peristalsis": range(1, 5), "abdominal_distension": range(1, 5),
    "nasogastric_tube": (1, 2, 3), "nasogastric_reflux": (1, 2, 3),
    "rectal_exam_feces": range(1, 5), "abdominocentesis_appearance": (1, 2, 3),
}
UNIDADES = {"rectal_temperature": "°C", "pulse": "latidos/min", "nasogastric_reflux_ph": "unidad de pH"}


def contrastes(pre, columnas, beta, entrenamiento, numero):
    observados = pre.named_steps["consistencia"].transform(entrenamiento)
    ramas = {nombre: lista for nombre, _, lista in columnas.transformers_}
    escalador = columnas.named_transformers_["numericas"].named_steps["estandarizar"]
    filas = []
    for i, (variable, coef) in enumerate(zip(ramas["numericas"], beta[columnas.output_indices_["numericas"]], strict=True)):
        escala, unidad = escalador.scale_[i], UNIDADES.get(variable)
        variable_util = escalador.var_[i] > 0
        filas.append(dict(externa=numero, variable=variable, contraste="1 DE después de imputación", escala=escala,
                          unidad=unidad, estado="estimada" if variable_util else "sin variación",
                          or_estimado=np.exp(coef) if variable_util else np.nan,
                          or_por_unidad=np.exp(coef / escala) if variable_util and unidad else np.nan))
    codificador = columnas.named_transformers_["categoricas"].named_steps["codificar"]
    inicio = columnas.output_indices_["categoricas"].start
    for variable, niveles in zip(ramas["categoricas"], codificador.categories_, strict=True):
        coef = dict(zip(niveles, beta[inicio:inicio + len(niveles)], strict=True))
        inicio += len(niveles)
        ref = 2 if variable == "peristalsis" else 1
        valores = set(observados[variable].dropna())
        for nivel in sorted(set(NIVELES[variable]) | set(niveles)):
            estimacion = np.nan
            if nivel not in valores or nivel not in coef:
                estado = "categoría ausente"
            elif len(valores) <= 1:
                estado = "sin variación"
            elif ref not in valores or ref not in coef:
                estado = "referencia ausente"
            else:
                estado = "referencia" if nivel == ref else "estimada"
                estimacion = np.exp(coef[nivel] - coef[ref])
            filas.append(dict(externa=numero, variable=variable, categoría=nivel, referencia=ref,
                              contraste="categoría frente a referencia", estado=estado, or_estimado=estimacion))
    assert inicio == columnas.output_indices_["categoricas"].stop
    for variable in sorted(set(VARIABLES) - set(ramas["numericas"]) - set(ramas["categoricas"])):
        filas.append(dict(externa=numero, variable=variable, estado="excluida por E3"))
    return filas


def particion(numero):
    inicio = perf_counter()
    destino = TABLAS / f"externa_{numero}"
    destino.mkdir(parents=True, exist_ok=False)
    try:
        origen = ORIGEN / f"externa_{numero}" / "logistica"
        config = json.loads((origen / "ejecucion.json").read_bytes())
        ficha = json.loads(Path("data/processed/particiones_externas_pec3.json").read_bytes())[numero - 1]
        datos = pd.read_csv("data/processed/desarrollo_pec3.csv", index_col="registro")
        ajuste, validacion = (datos.loc[ficha[k]] for k in ("ajuste", "validacion"))
        X = validacion.loc[:, list(VARIABLES)]
        y = validacion[OBJETIVO]
        guardadas = pd.read_csv(origen / "predicciones_externas.csv", float_precision="round_trip")
        assert ficha["particion"] == config["externa"] == numero and config["estado"] == "completo"
        assert guardadas.registro.tolist() == X.index.tolist() and guardadas.y_real.tolist() == y.tolist()
        pipeline = joblib.load(config["pipeline"])
        modelo = pipeline.named_steps["modelo"]
        parametros = {**FIJOS["logistica"], **config["parametros"]}
        assert all(modelo.get_params()[k] == v for k, v in parametros.items())
        modelo.set_params(n_jobs=1)
        pre = pipeline.named_steps["preprocesamiento"]
        columnas = pre.named_steps["columnas"]
        assert modelo.classes_.tolist() == [0, 1] and tuple(pipeline.feature_names_in_) == VARIABLES
        assert columnas.get_feature_names_out().tolist() == config["variables_transformadas"]
        assert ("seleccion" in pre.named_steps) == (config["estrategia"] == "E3")
        assert "ausencia" not in columnas.named_transformers_
        prob = pipeline.predict_proba(X)[:, 1]
        np.testing.assert_allclose(prob, guardadas.probabilidad, atol=1e-12, rtol=0)
        assert guardadas.umbral_interno.eq(config["umbral"]).all()
        for criterio, clase in CORTES.items():
            np.testing.assert_array_equal(prob >= (0.5 if criterio == "0.5" else config["umbral"]), guardadas[clase])
        incluidas = set(columnas.feature_names_in_)
        rng = np.random.default_rng(42)
        indices = np.array([rng.permutation(len(X)) for _ in range(30)])
        auc = roc_auc_score(y, prob)
        filas = []
        for variable in VARIABLES:
            descensos = []
            for indices_lote in np.split(indices, 10):
                lote = pd.concat([X] * len(indices_lote), ignore_index=True)
                lote[variable] = X[variable].to_numpy()[indices_lote.ravel()]
                probabilidades = pipeline.predict_proba(lote)[:, 1].reshape(indices_lote.shape)
                descensos.extend(auc - roc_auc_score(y, p) for p in probabilidades)
            incluida = variable in incluidas
            if not incluida:
                np.testing.assert_allclose(descensos, 0, atol=1e-12, rtol=0)
            filas.append(dict(externa=numero, variable=variable, incluida=incluida,
                              importancia=np.mean(descensos) if incluida else np.nan,
                              de_repeticiones=np.std(descensos) if incluida else np.nan,
                              contribucion=np.mean(descensos) if incluida else 0.0))
        odds = contrastes(pre, columnas, modelo.coef_[0], ajuste.loc[:, list(VARIABLES)], numero)
        del pipeline
        exportar(pd.DataFrame(filas), destino / "permutacion.csv")
        exportar(pd.DataFrame(odds), destino / "odds_ratios.csv")
        registro = dict(externa=numero, estado="completo", estrategia=config["estrategia"], n=len(X),
                        excluidas=sorted(set(VARIABLES) - incluidas),
                        diferencia_maxima=float(np.max(np.abs(prob - guardadas.probabilidad))),
                        segundos=perf_counter() - inicio, **memoria_residente())
        punto = destino / "ejecucion.json"
        punto.write_text(json.dumps(registro, ensure_ascii=False, indent=2), encoding="utf-8")
        assert json.loads(punto.read_bytes()) == registro
        print(json.dumps(registro))
    except Exception as error:
        (destino / "error.json").write_text(json.dumps(dict(error=str(error), segundos=perf_counter()-inicio,
                                                             **memoria_residente())), encoding="utf-8")
        raise


def consolidar():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    FIGURAS.mkdir(parents=True, exist_ok=False)
    color = "#386B91"
    datos = pd.read_csv("data/processed/desarrollo_pec3.csv", index_col="registro")
    fichas = json.loads(Path("data/processed/particiones_externas_pec3.json").read_bytes())
    prevalencias = {f["particion"]: datos.loc[f["ajuste"], OBJETIVO].mean() for f in fichas}
    puntos = [TABLAS / f"externa_{i}" for i in range(1, 6)]
    assert all(json.loads((p / "ejecucion.json").read_bytes())["estado"] == "completo" for p in puntos)
    pred = pd.concat([pd.read_csv(ORIGEN / f"externa_{i}" / "logistica" / "predicciones_externas.csv",
                                  float_precision="round_trip") for i in range(1, 6)], ignore_index=True)
    assert len(pred) == 297 and pred.registro.is_unique and set(pred.registro) == set(datos.index)
    fig, ejes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    rejilla = np.linspace(0, 1, 101)
    interpoladas, brier, roc, metricas, acumuladas = [], [], [], [], []
    for externa, grupo in pred.groupby("externa"):
        y, prob = grupo.y_real, grupo.probabilidad
        fpr, tpr, _ = roc_curve(y, prob)
        auc = roc_auc_score(y, prob)
        ejes[1].plot(fpr, tpr, color=color, alpha=0.35, linestyle="--", label=f"P{externa} ({auc:.3f})")
        interpoladas.append(np.interp(rejilla, fpr, tpr))
        roc.extend(dict(curva=f"externa_{externa}", fpr=x, tpr=z) for x, z in zip(fpr, tpr, strict=True))
        prev = prevalencias[externa]
        brier.append(dict(externa=externa, roc_auc=auc, brier=brier_score_loss(y, prob),
                          prevalencia_ajuste=prev, brier_constante=brier_score_loss(y, np.full(len(y), prev))))
        guardadas = pd.read_csv(ORIGEN / f"externa_{externa}" / "logistica" / "metricas.csv", dtype={"criterio": str})
        for criterio, clase in CORTES.items():
            umbral = 0.5 if criterio == "0.5" else grupo.umbral_interno.iloc[0]
            valores = medir(y, prob, umbral)
            vn, fp, fn, vp = confusion_matrix(y, grupo[clase], labels=[0, 1]).ravel()
            original = guardadas.loc[guardadas.criterio.eq(criterio)].iloc[0]
            np.testing.assert_allclose(list(valores.values()), original[list(valores)].astype(float), atol=1e-12, rtol=0)
            assert [vn, fp, fn, vp] == original[["VN", "FP", "FN", "VP"]].tolist()
            metricas.append(dict(externa=externa, criterio=criterio, umbral=umbral, VN=vn, FP=fp, FN=fn, VP=vp, **valores))
    y, prob = pred.y_real, pred.probabilidad
    auc_acum = roc_auc_score(y, prob)
    fpr, tpr, _ = roc_curve(y, prob)
    ejes[0].plot(fpr, tpr, color=color, label=f"Logística L2 C ({auc_acum:.3f})")
    roc.extend(dict(curva="acumulada", fpr=x, tpr=z) for x, z in zip(fpr, tpr, strict=True))
    media, de = np.mean(interpoladas, axis=0), np.std(interpoladas, axis=0, ddof=1)
    ejes[1].plot(rejilla, media, color=color, label=f"Media ({np.mean([b['roc_auc'] for b in brier]):.3f})")
    ejes[1].fill_between(rejilla, (media-de).clip(0, 1), (media+de).clip(0, 1), color=color, alpha=.12)
    roc.extend(dict(curva="media", fpr=x, tpr=z, de_tpr=d) for x, z, d in zip(rejilla, media, de, strict=True))
    for ax, titulo in zip(ejes, ("ROC acumulada", "ROC por partición y media ± DE"), strict=True):
        ax.plot([0, 1], [0, 1], "--", color="grey")
        ax.set(title=titulo, xlabel="Tasa de falsos positivos", ylabel="Sensibilidad")
        ax.legend(loc="lower right", fontsize=8)
    fig_cal, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    bins, limites = pd.qcut(prob, q=5, labels=False, retbins=True, duplicates="drop")
    curva = pred.assign(intervalo=bins).groupby("intervalo").agg(
        n=("y_real", "size"), probabilidad_media=("probabilidad", "mean"), proporcion_positiva=("y_real", "mean"),
    ).reset_index()
    assert curva.n.sum() == 297
    curva["limite_inferior"] = limites[curva.intervalo]
    curva["limite_superior"] = limites[curva.intervalo + 1]
    curva["intervalo"] += 1
    curva["intervalos_efectivos"] = len(curva)
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.plot(curva.probabilidad_media, curva.proporcion_positiva, "o-", color=color)
    for punto in curva.itertuples():
        ax.annotate(f"n={punto.n}", (punto.probabilidad_media, punto.proporcion_positiva),
                    xytext=(4, 5), textcoords="offset points", fontsize=8)
    ax.set(title="Logística L2 · escenario C", xlabel="Probabilidad media",
           ylabel="Proporción positiva observada", xlim=(0, 1.04), ylim=(0, 1.05))
    fig_m, ejes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
    for ax, (criterio, clase) in zip(ejes, CORTES.items(), strict=True):
        matriz = confusion_matrix(y, pred[clase], labels=[0, 1])
        vn, fp, fn, vp = matriz.ravel()
        assert matriz.sum() == 297
        sens, esp = vp / (vp + fn), vn / (vn + fp)
        acumuladas.append(dict(criterio=criterio, VN=vn, FP=fp, FN=fn, VP=vp, sensibilidad=sens, especificidad=esp,
                               vpp=vp/(vp+fp) if vp+fp else 0, f1=2*vp/(2*vp+fp+fn), balanced_accuracy=(sens+esp)/2))
        ax.imshow(matriz, cmap="Blues", vmin=0, vmax=297)
        for i, j in np.ndindex(matriz.shape):
            ax.text(j, i, matriz[i, j], ha="center", va="center", color="white" if matriz[i, j] > 150 else "black")
        ax.set(title=f"Logística L2 C · {criterio}", xlabel="Clase predicha", ylabel="Clase real",
               xticks=[0, 1], yticks=[0, 1])
    perm = pd.concat([pd.read_csv(p / "permutacion.csv", float_precision="round_trip") for p in puntos])
    odds = pd.concat([pd.read_csv(p / "odds_ratios.csv", float_precision="round_trip") for p in puntos])
    assert len(perm) == 85 and not perm.duplicated(["externa", "variable"]).any()
    assert len(odds[["externa", "variable"]].drop_duplicates()) == 85
    resumen = perm.groupby("variable").agg(
        particiones_incluida=("incluida", "sum"), media_incluida=("importancia", "mean"),
        de_entre_particiones=("importancia", "std"), media_procedimiento=("contribucion", "mean"),
    )
    resumen["particiones_excluida"] = 5 - resumen.particiones_incluida
    fig_p, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    orden = resumen.sort_values("media_procedimiento")
    ax.barh([f"{v} ({n}/5)" for v, n in zip(orden.index, orden.particiones_incluida, strict=True)],
            orden.media_procedimiento, color=color)
    ax.axvline(0, color="grey", linewidth=1)
    ax.set(title="Logística L2 · escenario C", xlabel="Descenso medio de ROC-AUC")
    brier = pd.DataFrame(brier)
    resumen_brier = dict(auc_media=brier.roc_auc.mean(), auc_de=brier.roc_auc.std(), auc_acumulada=auc_acum,
                         brier_medio=brier.brier.mean(), brier_de=brier.brier.std(), brier_acumulado=brier_score_loss(y, prob),
                         brier_constante_medio=brier.brier_constante.mean(), brier_constante_de=brier.brier_constante.std(),
                         brier_constante_acumulado=brier_score_loss(y, pred.externa.map(prevalencias)))
    metricas = pd.DataFrame(metricas)
    resumen_metricas = metricas.groupby("criterio")[list(medir(y, prob, .5))].agg(["mean", "std"])
    resumen_metricas.columns = ["_".join(c) for c in resumen_metricas.columns]
    for nombre, tabla in (
        ("curvas_roc", pd.DataFrame(roc)), ("intervalos_calibracion", curva), ("brier_particion", brier),
        ("discriminacion_brier", pd.DataFrame([resumen_brier])), ("metricas_particion", metricas),
        ("metricas_media_de", resumen_metricas.reset_index()), ("matrices_acumuladas", pd.DataFrame(acumuladas)),
        ("permutacion_particion", perm), ("permutacion_resumen", resumen.reset_index()),
        ("odds_ratios_particion", odds),
    ):
        exportar(tabla.reset_index(drop=True), TABLAS / f"{nombre}.csv")
    for nombre, figura in (("curvas_roc", fig), ("curva_calibracion", fig_cal), ("matrices_confusion", fig_m),
                           ("importancia_permutacion", fig_p)):
        ruta = FIGURAS / f"{nombre}.png"
        figura.savefig(ruta, dpi=300)
        plt.close(figura)
        with Image.open(ruta) as imagen:
            assert imagen.format == "PNG" and all(abs(dpi - 300) < 0.1 for dpi in imagen.info["dpi"])
            imagen.verify()


if __name__ == "__main__":
    with threadpool_limits(limits=1), joblib.parallel_config(n_jobs=1):
        assert all(pool["num_threads"] == 1 for pool in threadpool_info())
        if sys.argv[1] == "consolidar":
            consolidar()
        else:
            particion(int(sys.argv[1]))
