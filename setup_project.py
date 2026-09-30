from pathlib import Path

folders = [
    "data/raw",
    "data/processed",
    "notebooks",
    "src",
    "models",
    "app",
    "reports/figures",
    "reports/tables",
    "docs"
]

for folder in folders:
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)

    # Permite que Git mantenga las carpetas vacías
    gitkeep = path / ".gitkeep"
    gitkeep.touch(exist_ok=True)

print("Estructura del proyecto creada correctamente.")