# Datos externos para el cotejo de proteína total

Los archivos de esta carpeta permiten reproducir la comparación de `total_protein` del apartado 9.3 de `02_calidad_y_preprocesamiento.ipynb`. Se cotejaron versiones públicas de Horse Colic con el entrenamiento original para comprobar si conservaban las mediciones del tramo superior. Los datos originales del TFM se encuentran en `data/raw/` y los procesados, en `data/processed/`.

## Obtención y verificación de las copias

La comparación principal utiliza tres archivos. La comprobación exhaustiva añade cuatro copias que permiten verificar las equivalencias entre distribuciones. Desde la raíz del proyecto, la primera orden prepara la comparación principal y la segunda añade las copias de la comprobación exhaustiva.

```powershell
python data/external/descargar_fuentes.py
python data/external/descargar_fuentes.py --exhaustiva
```

Si se conservan los ZIP de la investigación, `--archivos-locales` permite reutilizarlos sin conexión. El argumento indica la carpeta que contiene los ZIP con los nombres recogidos en la tabla. La opción `--exhaustiva` también puede omitirse en este modo.

```powershell
python data/external/descargar_fuentes.py --archivos-locales "<carpeta con los ZIP>" --exhaustiva
```

El script verifica el SHA-256 de cada copia local. Si necesita obtener un archivo, lee el miembro correspondiente del ZIP y solo lo guarda cuando coincide con el hash de referencia. Los errores de acceso, las respuestas que requieren autenticación o aceptación de condiciones, los archivos ausentes y las diferencias de hash se notifican por fuente. Si una fuente requiere autenticación, la descarga se puede realizar desde su ficha oficial y utilizar después el ZIP en el modo local. El script devuelve un código distinto de cero cuando alguna fuente solicitada queda sin obtener.

La caché predeterminada se encuentra en `data/external/cache/horse-colic/`. Para utilizar otra carpeta, `--destino` indica dónde se guardan los archivos y `HORSE_COLIC_COMPARACION_DIR` indica al notebook dónde leerlos. Las rutas relativas de esta variable se interpretan desde la raíz del proyecto. El notebook comprueba los hashes sin realizar descargas. Si falta una copia válida, la tabla de estado registra qué cotejo quedó sin ejecutar. Los análisis sobre UCI se ejecutan con los archivos de `data/raw/`.

El script utiliza la biblioteca estándar de Python. El entorno de referencia del notebook es Python 3.12.7, pandas 2.2.2, IPython 8.27.0, Matplotlib 3.9.2 e ipykernel 6.28.0. La comprobación opcional del Excel de Ghorbani requiere `openpyxl` 3.1.5.

## Fuentes y archivos

Las rutas indicadas se refieren a la caché. Los hashes corresponden a los archivos extraídos y se calcularon sobre los bytes de las copias cotejadas. La versión de Kaggle figura en los metadatos de la distribución. Las URLs de GitHub identifican la revisión consultada mediante el identificador completo.

| Archivo en caché | Alcance y finalidad | ZIP local | Fuente y versión | SHA-256 |
| --- | --- | --- | --- | --- |
| `kaggle-yasser/horse.csv` | Principal. Cotejo de la distribución de 299 registros con el entrenamiento de UCI. | `kaggle.zip` | [Yasser, Kaggle v1](https://www.kaggle.com/api/v1/datasets/download/yasserh/horse-survival-dataset?datasetVersionNumber=1) | `20ff0ce2f5e8bea19f8482883b32970833d7a3f097e1cba0e1447202539bd0da` |
| `ghorbani/horseColic_out(space).csv` | Principal. Cotejo de las mediciones observadas en la versión con imputación. | `farid.zip` | [Ghorbani, revisión 7e906a3](https://codeload.github.com/Faridghr/horse-survival-data-mining/zip/7e906a37bd86201fa0e14b72c1503a2b440a796d) | `347ed2688dd99bdd66f61eec94b347a3a266d1ba34f30278ac74476c6f45f844` |
| `adegbehingbe/clean_train1s.csv` | Principal. Cotejo de la versión de entrenamiento exportada después de la limpieza. | `adeg.zip` | [Adegbehingbe, revisión c5d0f99](https://codeload.github.com/AdegbehingbeGodwin/Horse-Colic/zip/c5d0f99494521b8b8010eaf48e0b04c72f7b7d0b) | `654add73c2d825d25dedc7704af1f65db6b37fddd5a3d31eeb9ab1fd8fbcf79d` |
| `kaggle-uciml/horse.csv` | Exhaustiva. Equivalencia tabular con Yasser y cotejo de la fuente citada por Cihan. | `kaggle-uciml.zip` | [UCI Machine Learning, Kaggle v1](https://www.kaggle.com/api/v1/datasets/download/uciml/horse-colic?datasetVersionNumber=1) | `f79ceb40e0b3af711d7575b59a5d7c19a176c832fc23b78ffc5edf6cfbec9826` |
| `calcada/horse.csv` | Exhaustiva. Equivalencia tabular con Yasser. | `manuel.zip` | [Calçada, revisión 09fba6d](https://codeload.github.com/manuelcalcada/Horce-colic-dataset/zip/09fba6d461051ee32d112cad8db32813dd232611) | `6c7deb09b34244b3c8dc50d012de056ad8ce1068d638c0db22c6a54ad0491003` |
| `ghorbani/horseColic_out.xlsx` | Exhaustiva. Equivalencia de la proteína total entre el Excel y el CSV. | `farid.zip` | [Ghorbani, revisión 7e906a3](https://codeload.github.com/Faridghr/horse-survival-data-mining/zip/7e906a37bd86201fa0e14b72c1503a2b440a796d) | `1e0770df212c5b1558501973354192749051076fe467bca8f9b2bd6b7826a796` |
| `adegbehingbe/horse-colic.csv` | Exhaustiva. Equivalencia de los campos con el entrenamiento de UCI. | `adeg.zip` | [Adegbehingbe, revisión c5d0f99](https://codeload.github.com/AdegbehingbeGodwin/Horse-Colic/zip/c5d0f99494521b8b8010eaf48e0b04c72f7b7d0b) | `6ea4b4e9819f56dd021bea06d4a56c711825d0e6e33bc0cfc183f054fc4256d6` |

## Licencias y atribución

- **Datos originales.** McLeish, M. y Cecile, M. (1989). *Horse Colic*. UCI Machine Learning Repository. La ficha oficial indica CC BY 4.0. [Ficha y licencia de UCI](https://doi.org/10.24432/C58W23).
- **Distribuciones de Kaggle.** Las fichas de M Yasser H y de UCI Machine Learning declaran CC0: Public Domain. Se conserva la atribución a los autores del dataset original y a las distribuciones consultadas. [Yasser](https://www.kaggle.com/datasets/yasserh/horse-survival-dataset) · [UCI Machine Learning](https://www.kaggle.com/datasets/uciml/horse-colic).
- **Calçada y Ghorbani.** En las revisiones consultadas no se verificó un permiso explícito de redistribución de sus copias. El procedimiento conserva estas versiones como archivos locales obtenidos de la fuente pública. [Calçada](https://github.com/manuelcalcada/Horce-colic-dataset) · [Ghorbani](https://github.com/Faridghr/horse-survival-data-mining).
- **Adegbehingbe.** El repositorio incluye una licencia MIT y el aviso de copyright de Godwin (2022). Se mantiene la atribución a UCI para los datos de origen. [Repositorio](https://github.com/AdegbehingbeGodwin/Horse-Colic).

El [notebook de Yasser](https://www.kaggle.com/code/yasserh/horse-survival-prediction-top-ml-models), el [artículo de Cihan](https://doi.org/10.9775/kvfd.2023.30908) y el [artículo de Çetintav y Yalçın](https://doi.org/10.3390/ani15020126) se utilizaron para interpretar la comparación. Sus textos y códigos se consultaron como referencias.
