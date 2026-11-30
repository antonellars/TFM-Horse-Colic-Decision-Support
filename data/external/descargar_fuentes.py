"""Obtiene y verifica las copias externas utilizadas en el apartado 9.3."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile


class Fuente(NamedTuple):
    ruta: str
    archivo_zip: str
    miembro: str
    url: str
    sha256: str


def archivo_github(proyecto, revision):
    return f"https://codeload.github.com/{proyecto}/zip/{revision}"


URL_GHORBANI = archivo_github(
    "Faridghr/horse-survival-data-mining", "7e906a37bd86201fa0e14b72c1503a2b440a796d"
)
URL_ADEGBEHINGBE = archivo_github(
    "AdegbehingbeGodwin/Horse-Colic", "c5d0f99494521b8b8010eaf48e0b04c72f7b7d0b"
)
FUENTES = {
    "yasser": Fuente(
        "kaggle-yasser/horse.csv", "kaggle.zip", "horse.csv",
        "https://www.kaggle.com/api/v1/datasets/download/yasserh/horse-survival-dataset?datasetVersionNumber=1",
        "20ff0ce2f5e8bea19f8482883b32970833d7a3f097e1cba0e1447202539bd0da",
    ),
    "ghorbani_csv": Fuente(
        "ghorbani/horseColic_out(space).csv", "farid.zip", "dataset/horseColic_out(space).csv",
        URL_GHORBANI,
        "347ed2688dd99bdd66f61eec94b347a3a266d1ba34f30278ac74476c6f45f844",
    ),
    "adeg_limpio": Fuente(
        "adegbehingbe/clean_train1s.csv", "adeg.zip", "clean_train1s.csv",
        URL_ADEGBEHINGBE,
        "654add73c2d825d25dedc7704af1f65db6b37fddd5a3d31eeb9ab1fd8fbcf79d",
    ),
    "uciml": Fuente(
        "kaggle-uciml/horse.csv", "kaggle-uciml.zip", "horse.csv",
        "https://www.kaggle.com/api/v1/datasets/download/uciml/horse-colic?datasetVersionNumber=1",
        "f79ceb40e0b3af711d7575b59a5d7c19a176c832fc23b78ffc5edf6cfbec9826",
    ),
    "calcada": Fuente(
        "calcada/horse.csv", "manuel.zip", "Data/horse.csv",
        archivo_github("manuelcalcada/Horce-colic-dataset", "09fba6d461051ee32d112cad8db32813dd232611"),
        "6c7deb09b34244b3c8dc50d012de056ad8ce1068d638c0db22c6a54ad0491003",
    ),
    "ghorbani_excel": Fuente(
        "ghorbani/horseColic_out.xlsx", "farid.zip", "dataset/horseColic_out.xlsx",
        URL_GHORBANI,
        "1e0770df212c5b1558501973354192749051076fe467bca8f9b2bd6b7826a796",
    ),
    "adeg_original": Fuente(
        "adegbehingbe/horse-colic.csv", "adeg.zip", "horse-colic.csv",
        URL_ADEGBEHINGBE,
        "6ea4b4e9819f56dd021bea06d4a56c711825d0e6e33bc0cfc183f054fc4256d6",
    ),
}
PRINCIPALES = ("yasser", "ghorbani_csv", "adeg_limpio")
CACHE = Path("data") / "external" / "cache" / "horse-colic"


def leer_fuente(carpeta, clave):
    fuente = FUENTES[clave]
    try:
        datos = (carpeta / fuente.ruta).read_bytes()
    except FileNotFoundError:
        return None, "archivo local ausente"
    except OSError as error:
        return None, f"archivo local no legible ({error})"
    if sha256(datos).hexdigest() != fuente.sha256:
        return None, "SHA-256 distinto"
    return datos, None


def descargar(url):
    solicitud = Request(url, headers={"User-Agent": "Horse-Colic-reproducibilidad"})
    try:
        with urlopen(solicitud, timeout=30) as respuesta:
            datos = respuesta.read()
            inicio = datos[:256].lower().lstrip()
            if "text/html" in respuesta.headers.get("Content-Type", "") or inicio.startswith(
                (b"<!doctype html", b"<html")
            ):
                raise ValueError(
                    "El servidor devolvió una página web. La descarga puede requerir "
                    "autenticación o aceptación de condiciones."
                )
            return datos
    except HTTPError as error:
        if error.code in (401, 403):
            raise ValueError(f"Acceso restringido (HTTP {error.code}). Puede requerir autenticación.") from error
        raise ValueError(f"Fuente no disponible (HTTP {error.code}).") from error
    except URLError as error:
        raise ValueError(f"No se pudo acceder a la fuente ({error.reason}).") from error


def extraer_archivo(contenido, fuente):
    with ZipFile(BytesIO(contenido)) as paquete:
        miembros = [
            nombre for nombre in paquete.namelist()
            if nombre == fuente.miembro or nombre.endswith("/" + fuente.miembro)
        ]
        if len(miembros) != 1:
            raise ValueError(f"Se esperaba un único archivo {fuente.miembro} dentro del ZIP.")
        datos = paquete.read(miembros[0])
    obtenido = sha256(datos).hexdigest()
    if obtenido != fuente.sha256:
        raise ValueError(f"SHA-256 distinto. Esperado {fuente.sha256}, obtenido {obtenido}.")
    return datos


def guardar_archivo(ruta, datos):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=ruta.parent, delete=False) as archivo:
        provisional = Path(archivo.name)
        try:
            archivo.write(datos)
        except OSError:
            archivo.close()
            provisional.unlink(missing_ok=True)
            raise
    try:
        provisional.replace(ruta)
    finally:
        provisional.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exhaustiva", action="store_true", help="Obtiene también las cuatro copias adicionales.")
    parser.add_argument(
        "--archivos-locales", type=Path,
        help="Carpeta con los ZIP ya descargados. Con esta opción se trabaja sin conexión.",
    )
    parser.add_argument(
        "--destino", type=Path,
        default=Path(__file__).resolve().parents[2] / CACHE,
        help="Carpeta de destino. Por defecto se utiliza la caché del repositorio.",
    )
    args = parser.parse_args()

    paquetes = {}
    fallos = 0
    for clave in FUENTES if args.exhaustiva else PRINCIPALES:
        fuente = FUENTES[clave]
        _, motivo = leer_fuente(args.destino, clave)
        if motivo is None:
            print(f"Verificado: {fuente.ruta}")
            continue
        try:
            if fuente.archivo_zip not in paquetes:
                paquetes[fuente.archivo_zip] = (
                    (args.archivos_locales / fuente.archivo_zip).read_bytes()
                    if args.archivos_locales is not None else descargar(fuente.url)
                )
            datos = extraer_archivo(paquetes[fuente.archivo_zip], fuente)
            guardar_archivo(args.destino / fuente.ruta, datos)
        except (OSError, ValueError, BadZipFile) as error:
            print(f"No obtenido: {fuente.ruta}. {error} Fuente: {fuente.url}")
            fallos += 1
        else:
            print(f"Obtenido y verificado: {fuente.ruta}")
    return 1 if fallos else 0


if __name__ == "__main__":
    raise SystemExit(main())
