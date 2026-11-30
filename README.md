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
4. `notebooks/04_evaluacion_modelos.ipynb` carga las predicciones y los pipelines producidos por el notebook 03. Exporta las tablas en `reports/tables/evaluacion_pec3/` y las figuras en `reports/figures/evaluacion_pec3/`. Esta evaluación utiliza únicamente los registros de desarrollo. El ajuste definitivo y la evaluación de la configuración seleccionada en la prueba de UCI quedan pendientes.

Las versiones registradas permiten reproducir el entorno utilizado para guardar y cargar los pipelines. La ejecución se verificó con las bibliotecas ya instaladas. Queda pendiente comprobar una instalación desde cero mediante `requirements.txt`.
