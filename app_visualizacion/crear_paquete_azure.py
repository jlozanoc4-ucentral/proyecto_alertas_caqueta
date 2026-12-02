"""Genera un ZIP de publicacion con una lista explicita de archivos."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

BASE = Path(__file__).resolve().parent
ARCHIVOS = ["app.py", "datos_app_v2.py", "requirements.txt", "startup.sh", "INSTRUCCIONES_AZURE.txt"]

def main():
    destino = BASE / "app_visualizacion_azure.zip"
    with ZipFile(destino, "w", ZIP_DEFLATED) as paquete:
        for nombre in ARCHIVOS:
            paquete.write(BASE / nombre, nombre)
        for carpeta in ["assets", "datos"]:
            for ruta in sorted((BASE / carpeta).rglob("*")):
                if ruta.is_file():
                    paquete.write(ruta, ruta.relative_to(BASE).as_posix())
    print(f"Paquete creado: {destino} ({destino.stat().st_size / 1024**2:.2f} MiB)")

if __name__ == "__main__":
    main()
