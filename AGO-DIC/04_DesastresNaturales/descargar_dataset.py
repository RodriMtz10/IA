"""Paso 1: descarga el dataset público de desastres y lo ordena en dataset/.

Uso:
    python descargar_dataset.py

1. Descarga train/, val/ y test/ del repositorio de Hugging Face (no pide cuenta).
2. Copia cada imagen a dataset/<division>/<clase>/, con nombres en español,
   convertida a JPEG RGB y reducida (lado máximo 320 px). Así se descartan
   archivos dañados o en formatos que TensorFlow no lee.

Si ya tienes tu propio dataset, ponlo directamente como
dataset/train/<clase>/, dataset/val/<clase>/ y dataset/test/<clase>/
con las clases de config.py, y sáltate este paso.
"""
import shutil
from collections import Counter

from PIL import Image

from config import (
    CARPETA_DATASET,
    CARPETA_DESCARGA,
    CLASES_ORIGINALES,
    LADO_MAXIMO_GUARDADO,
    REPO_DATASET,
)

DIVISIONES = {"train": "train", "val": "val", "valid": "val", "validation": "val", "test": "test"}
EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}


def descargar():
    from huggingface_hub import snapshot_download

    print(f"Descargando {REPO_DATASET} (puede tardar varios minutos)...")
    patrones = [f"{d}/*" for d in DIVISIONES]
    snapshot_download(
        repo_id=REPO_DATASET,
        repo_type="model",          # el autor lo subió como repositorio de modelo
        allow_patterns=patrones,
        local_dir=str(CARPETA_DESCARGA),
    )


def ordenar():
    if CARPETA_DATASET.exists():
        shutil.rmtree(CARPETA_DATASET)

    conteo = Counter()
    descartadas = 0
    divisiones_encontradas = [d for d in CARPETA_DESCARGA.iterdir() if d.is_dir() and d.name in DIVISIONES]
    if not divisiones_encontradas:
        raise SystemExit(f"No se encontraron carpetas train/val/test en {CARPETA_DESCARGA}")

    for carpeta_division in divisiones_encontradas:
        division = DIVISIONES[carpeta_division.name]
        for original, clase in CLASES_ORIGINALES.items():
            origen = carpeta_division / original
            if not origen.is_dir():
                print(f"  Aviso: falta {origen}")
                continue
            destino = CARPETA_DATASET / division / clase
            destino.mkdir(parents=True, exist_ok=True)
            for i, archivo in enumerate(sorted(origen.rglob("*"))):
                if archivo.suffix.lower() not in EXTENSIONES:
                    continue
                try:
                    with Image.open(archivo) as imagen:
                        imagen = imagen.convert("RGB")
                        imagen.thumbnail((LADO_MAXIMO_GUARDADO, LADO_MAXIMO_GUARDADO))
                        imagen.save(destino / f"{i:05d}.jpg", "JPEG", quality=90)
                    conteo[(division, clase)] += 1
                except Exception:
                    descartadas += 1

    print("\nImágenes por división y clase:")
    divisiones = sorted({d for d, _ in conteo})
    print(f"  {'clase':<24}" + "".join(f"{d:>8}" for d in divisiones))
    for clase in CLASES_ORIGINALES.values():
        print(f"  {clase:<24}" + "".join(f"{conteo[(d, clase)]:>8}" for d in divisiones))
    if descartadas:
        print(f"\nSe descartaron {descartadas} archivos que no se pudieron abrir.")

    faltantes = {"train", "val", "test"} - set(divisiones)
    if faltantes:
        print(f"\nAviso: no hay división {', '.join(sorted(faltantes))}. "
              "entrenar.py la reemplazará separando parte de train.")
    print(f"\nListo: {CARPETA_DATASET}")


def main():
    if not CARPETA_DESCARGA.exists() or not any(CARPETA_DESCARGA.iterdir()):
        descargar()
    else:
        print(f"Usando la descarga existente en {CARPETA_DESCARGA}")
    ordenar()


if __name__ == "__main__":
    main()
