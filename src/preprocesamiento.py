"Preprocesamiento aprobado en el apartado 10 del notebook 02."
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

escenarios_proteina = ("original", "division_hipotetica", "exclusion")

def tratar_inconsistencias(datos, escenario_proteina):
    datos = datos.copy()
    datos["capillary_refill_time"] = datos["capillary_refill_time"].mask(
        datos["capillary_refill_time"].eq(3)
    )
    if escenario_proteina == "division_hipotetica":
        intervalo = datos["total_protein"].between(46, 89, inclusive="both")
        datos["total_protein"] = datos["total_protein"].where(
            ~intervalo, datos["total_protein"] / 10
        )
    elif escenario_proteina == "exclusion":
        datos = datos.drop(columns="total_protein")
    return datos

referencias_numericas = {
    "rectal_temperature": "37,8 °C (valor normal)",
    "pulse": "30–40 latidos/min (normal en adultos)",
    "respiratory_rate": "8–10 respiraciones/min (normal)",
    "nasogastric_reflux_ph": "0–14 (escala), 3–4 (normal)",
    "packed_cell_volume": "30–50 (normal)",
    "total_protein": "6–7,5 g/dL (normal)",
    "abdomcentesis_total_protein": "g/dL, sin intervalo documentado",
}

estrategias_ausencias = ("E1", "E2", "E3")

class SelectorPorAusencias(TransformerMixin, BaseEstimator):
    def __init__(self, umbral=0.50):
        self.umbral = umbral

    def fit(self, X, y=None):
        self.proporcion_ausente_ = X.isna().mean()
        self.columnas_conservadas_ = self.proporcion_ausente_.index[
            self.proporcion_ausente_.le(self.umbral)
        ].tolist()
        if not self.columnas_conservadas_:
            raise ValueError("Ningún predictor cumple el umbral de ausencias en esta partición.")
        return self

    def transform(self, X):
        check_is_fitted(self, "columnas_conservadas_")
        return X.loc[:, self.columnas_conservadas_]

def seleccionar_numericas(datos):
    return [columna for columna in datos if columna in referencias_numericas]

def seleccionar_categoricas(datos):
    return [columna for columna in datos if columna not in referencias_numericas]

def crear_preprocesador(modelo, estrategia="E1", escenario_proteina="original"):
    if modelo not in ("logistica", "cart", "random_forest"):
        raise ValueError(f"Modelo no reconocido: {modelo}")
    if estrategia not in estrategias_ausencias:
        raise ValueError(f"Estrategia no reconocida: {estrategia}")
    if escenario_proteina not in escenarios_proteina:
        raise ValueError(f"Escenario de proteína total no reconocido: {escenario_proteina}")

    pasos_numericos = [("imputar", SimpleImputer(strategy="median", keep_empty_features=True))]
    if modelo == "logistica":
        pasos_numericos.append(("estandarizar", StandardScaler()))

    categoricas = Pipeline([
        ("imputar", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("codificar", OneHotEncoder(handle_unknown="ignore")),
    ])
    ramas = [
        ("numericas", Pipeline(pasos_numericos), seleccionar_numericas),
        ("categoricas", categoricas, seleccionar_categoricas),
    ]
    if estrategia == "E2":
        ramas.append(("ausencia", MissingIndicator(features="all"), list))

    pasos = [("consistencia", FunctionTransformer(
        tratar_inconsistencias, kw_args={"escenario_proteina": escenario_proteina}
    ))]
    if estrategia == "E3":
        pasos.append(("seleccion", SelectorPorAusencias()))
    pasos.append(("columnas", ColumnTransformer(ramas)))
    return Pipeline(pasos)
