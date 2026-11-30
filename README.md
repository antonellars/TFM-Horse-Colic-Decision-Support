# TFM-Horse-Colic-Decision-Support

TFM de Antonella Ruiz Salazar sobre la predicción de lesiones quirúrgicas en caballos con cólico mediante modelos de clasificación supervisada. Los datos originales corresponden a [Horse Colic, UCI Machine Learning Repository](https://doi.org/10.24432/C58W23), de Mary McLeish y Matt Cecile, bajo licencia CC BY 4.0.

## Entorno

El entorno de referencia utiliza Python 3.12.7. Desde la raíz del proyecto se puede crear un entorno virtual e instalar las versiones registradas.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

En el editor se selecciona el intérprete del entorno como kernel. Los notebooks localizan la raíz desde el directorio de trabajo o sus directorios superiores mediante los nombres de los archivos de UCI en `data/raw/`.

## Orden de ejecución de PEC3

1. `notebooks/02_calidad_y_preprocesamiento.ipynb` comprueba la integridad, describe la calidad de los datos y define el protocolo. El cotejo externo de proteína total es complementario. Su obtención se documenta en [Datos externos](data/external/README.md). Si no se encuentran copias válidas, el notebook registra qué comprobaciones quedan sin ejecutar.
2. Se preparan los CSV de PEC3 y el archivo de particiones. El siguiente comando utiliza las funciones compartidas de `src/datos.py` y genera archivos en `data/processed/`. Los CSV conservan las ausencias y los identificadores de registro y hospital. Para proteger las exportaciones anteriores, el comando comprueba que las tres rutas estén libres antes de escribir.

```powershell
@'
from pathlib import Path
import json
from src.datos import preparar_conjuntos, particiones_agrupadas, registros_particiones

raiz = Path.cwd()
carpeta = raiz / "data" / "processed"
destinos = [carpeta / n for n in (
    "desarrollo_pec3.csv", "prueba_pec3.csv", "particiones_externas_pec3.json"
)]
if any(ruta.exists() for ruta in destinos):
    raise FileExistsError("Ya existe alguna exportación de PEC3. Se conservan los archivos existentes.")

desarrollo, prueba = preparar_conjuntos(raiz)
particiones = particiones_agrupadas(desarrollo, 5)
for ruta, datos in zip(destinos[:2], (desarrollo, prueba), strict=True):
    with ruta.open("x", encoding="utf-8", newline="") as archivo:
        datos.to_csv(archivo)
with destinos[2].open("x", encoding="utf-8") as archivo:
    json.dump(registros_particiones(desarrollo, particiones), archivo, indent=2)
'@ | .venv\Scripts\python.exe -
```

3. `notebooks/03_modelado_y_validacion.ipynb` carga solo desarrollo y verifica los registros de las cinco particiones externas. La validación anidada guarda las predicciones, métricas y configuraciones en `reports/modelado_pec3/`, y los 15 pipelines en `models/pec3/`. Al volver a ejecutar la búsqueda, se regeneran esos artefactos.
4. `notebooks/04_evaluacion_modelos.ipynb` carga las predicciones y los pipelines producidos por el notebook 03. Exporta las tablas en `reports/tables/evaluacion_pec3/` y las figuras en `reports/figures/evaluacion_pec3/`. Esta evaluación utiliza únicamente los registros de desarrollo.
5. `notebooks/05_sensibilidad_y_evaluacion_logistica_c.ipynb` reúne el análisis de sensibilidad A–B–C y la evaluación específica de la logística del escenario C.
6. `notebooks/06_ajuste_definitivo_logistica_c.ipynb` reúne la selección interna, el código de las siete figuras y el procedimiento de ajuste y verificación del pipeline definitivo.

Las versiones registradas permiten reproducir el entorno utilizado para guardar y cargar los pipelines. La ejecución se verificó con las bibliotecas ya instaladas. Queda pendiente comprobar una instalación desde cero mediante `requirements.txt`.

## Pipeline definitivo

Se ajustó una regresión logística L2 del escenario C con E3, C = 0,1 y solver `lbfgs` sobre los 297 registros de desarrollo. E3 retuvo 14 de los 17 predictores candidatos. Se comprobó que la copia serializada reprodujera exactamente las probabilidades del pipeline original en los registros de entrenamiento. Esta comprobación tuvo una finalidad técnica.

- [Pipeline serializado](models/ajuste_definitivo_logistica_c/pipeline.joblib) y [metadatos](models/ajuste_definitivo_logistica_c/metadatos.json).
- [Verificación técnica](models/ajuste_definitivo_logistica_c/verificacion.json), [registro de ejecución](models/ajuste_definitivo_logistica_c/ejecucion.json) y [punto de control](models/ajuste_definitivo_logistica_c/punto_control.json).
- [Resultados de selección interna](reports/ajuste_definitivo_logistica_c/) e [índice de figuras](reports/figures/ajuste_definitivo_logistica_c/indice_figuras.md).

### Entrada y salida para la futura integración

Se debe construir un `pandas.DataFrame` con las 17 columnas de `entrada_ordenada` de los metadatos. Los datos numéricos conservan la escala original del escenario C y las categorías usan los códigos numéricos de UCI. Las columnas deben estar presentes aunque su valor sea ausente (`np.nan`). El pipeline realiza el tratamiento de consistencia, la selección, la imputación, la codificación y el escalado. El identificador de registro, el hospital y la variable objetivo quedan fuera de la entrada.

La probabilidad de lesión quirúrgica se obtiene con `predict_proba` en la columna correspondiente a la clase 1. Se asigna la clase 1 si esa probabilidad es mayor o igual a `0.5643439782946691`, y la clase 0 en otro caso. La integración con Streamlit queda pendiente.

## Evaluación final en el conjunto reservado

Se realizó una única inferencia sobre los 68 registros reservados con el pipeline verificado y el umbral congelado. Se obtuvieron ROC-AUC de 0,7227, Average Precision de 0,7991 y Brier de 0,2096. Con el umbral definitivo se observaron 31 verdaderos positivos, 14 verdaderos negativos, 10 falsos negativos y 13 falsos positivos. Esta evaluación retrospectiva se presenta por separado de la validación anidada y la selección interna en desarrollo.

El procedimiento y los resultados se documentan en el notebook 06. Se guardaron las [predicciones, métricas y comprobaciones](reports/evaluacion_final_logistica_c/) y las [seis figuras de prueba](reports/figures/evaluacion_final_logistica_c/indice_figuras.md). El cierre formal de la fase experimental queda pendiente de aprobación.
