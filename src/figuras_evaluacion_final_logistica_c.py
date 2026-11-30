"""Figuras de prueba a partir de las exportaciones de la evaluación única."""
from src.evaluar_pipeline_definitivo_logistica_c import RAIZ, SALIDA, UMBRALES, leer_json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

FIGURAS = RAIZ / "reports/figures/evaluacion_final_logistica_c"
AZUL, VERDE, GRIS, OCRE = "#386B91", "#3B7568", "#5C6470", "#A76535"
AMBITO = "Conjunto reservado de prueba · 68 registros"


def leer(nombre):
    return pd.read_csv(SALIDA / f"{nombre}.csv", float_precision="round_trip")


def eje(titulo):
    fig, ax = plt.subplots(figsize=(7.8, 4.7), layout="constrained")
    fig.suptitle(AMBITO, color=GRIS, fontsize=11)
    ax.set_title(titulo)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    return fig, ax


def guardar(fig, nombre):
    for extension in ("png", "svg"):
        fig.savefig(FIGURAS / f"{nombre}.{extension}", dpi=300, facecolor="white")
    plt.close(fig)


def generar():
    if leer_json(SALIDA / "punto_control.json")["estado"] != "completo":
        raise ValueError("La evaluación final debe estar consolidada.")
    FIGURAS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white",
                         "font.size": 11, "axes.titlesize": 13, "svg.fonttype": "none"})
    globales = leer("metricas_probabilisticas").iloc[0]
    with threadpool_limits(limits=1):
        roc = leer("curva_roc")
        fig, ax = eje("Curva ROC")
        ax.plot(roc.fpr, roc.tpr, color=AZUL, label=f"ROC-AUC = {globales.roc_auc:.3f}".replace(".", ","))
        ax.plot([0, 1], [0, 1], "--", color=GRIS, label="Referencia aleatoria")
        ax.set(xlabel="Tasa de falsos positivos", ylabel="Sensibilidad", xlim=(0, 1), ylim=(0, 1.03))
        ax.legend(loc="lower right", frameon=False)
        guardar(fig, "curva_roc")

        pr = leer("curva_precision_recall")
        fig, ax = eje("Curva precisión–sensibilidad")
        ax.step(pr.sensibilidad, pr.precision, where="post", color=AZUL,
                label=f"Average Precision = {globales.average_precision:.3f}".replace(".", ","))
        ax.axhline(globales.prevalencia_prueba, linestyle="--", color=GRIS,
                   label=f"Prevalencia en prueba = {globales.prevalencia_prueba:.3f}".replace(".", ","))
        ax.set(xlabel="Sensibilidad", ylabel="Precisión (VPP)", xlim=(0, 1), ylim=(0, 1.03))
        ax.legend(loc="lower left", frameon=False)
        guardar(fig, "curva_precision_recall")

        cal = leer("calibracion")
        fig, ax = eje(f"Calibración en {len(cal)} intervalos efectivos")
        ax.plot([0, 1], [0, 1], "--", color=GRIS, label="Calibración ideal")
        ax.plot(cal.probabilidad_media, cal.proporcion_positiva, "o-", color=AZUL,
                label=f"Brier = {globales.brier:.3f}".replace(".", ","))
        for fila in cal.itertuples():
            ax.annotate(f"n = {fila.n}", (fila.probabilidad_media, fila.proporcion_positiva),
                        xytext=(6, 1), textcoords="offset points", fontsize=9)
        ax.set(xlabel="Probabilidad media estimada", ylabel="Proporción observada de lesiones",
               xlim=(0, 1), ylim=(0, 1.03))
        ax.legend(loc="upper left", frameon=False)
        guardar(fig, "curva_calibracion")

        matrices = leer("matrices_confusion").set_index("criterio")
        fig, ejes = plt.subplots(1, 2, figsize=(8.6, 4.4), layout="constrained")
        fig.suptitle(f"Matrices de confusión · {AMBITO}", fontsize=12)
        maximo = matrices[["vn", "fp", "fn", "vp"]].to_numpy().max()
        titulos = {"definitivo": "Definitivo (0,5643)", "convencional": "Referencia (0,5)"}
        for ax, criterio in zip(ejes, UMBRALES, strict=True):
            matriz = matrices.loc[criterio, ["vn", "fp", "fn", "vp"]].to_numpy(dtype=int).reshape(2, 2)
            imagen = ax.imshow(matriz, cmap="Blues", vmin=0, vmax=maximo)
            for (i, j), valor in np.ndenumerate(matriz):
                ax.text(j, i, valor, ha="center", va="center",
                        color="white" if valor > maximo * .55 else "black")
            ax.set(title=titulos[criterio], xlabel="Clase predicha", ylabel="Clase real")
            ax.set_xticks([0, 1], ["Sin lesión", "Con lesión"])
            ax.set_yticks([0, 1], ["Sin lesión", "Con lesión"])
        fig.colorbar(imagen, ax=ejes, label="Registros")
        guardar(fig, "matrices_confusion")

        metricas = leer("metricas_clasificacion").set_index("criterio")
        nombres = ["accuracy", "sensibilidad", "especificidad", "vpp", "vpn", "f1", "balanced_accuracy"]
        fig, ax = eje("Métricas de clasificación por umbral")
        x = np.arange(len(nombres))
        for criterio, desplazamiento, color in (("definitivo", -.18, AZUL), ("convencional", .18, GRIS)):
            ax.bar(x + desplazamiento, metricas.loc[criterio, nombres], width=.36, color=color,
                   label=titulos[criterio])
        ax.set_xticks(x, ["Exactitud", "Sensib.", "Especif.", "VPP", "VPN", "F1", "Balanced\nAccuracy"])
        ax.set(ylim=(0, 1.05), ylabel="Proporción")
        ax.legend(frameon=False)
        guardar(fig, "metricas_clasificacion")

        pred = leer("predicciones")
        fig, ax = eje("Probabilidades estimadas por clase real")
        for clase, color, titulo in ((0, VERDE, "Sin lesión"), (1, AZUL, "Con lesión")):
            ax.hist(pred.loc[pred.observado.eq(clase), "probabilidad"], bins=np.linspace(0, 1, 16),
                    histtype="step", linewidth=1.8, color=color, label=titulo)
        ax.axvline(UMBRALES["definitivo"], color=OCRE, linestyle="-.", label=titulos["definitivo"])
        ax.axvline(UMBRALES["convencional"], color=GRIS, linestyle="--", label=titulos["convencional"])
        ax.set(xlim=(0, 1), xlabel="Probabilidad estimada de lesión quirúrgica",
               ylabel="Registros por intervalo")
        ax.legend(frameon=False)
        guardar(fig, "probabilidades_por_clase")


if __name__ == "__main__":
    generar()
