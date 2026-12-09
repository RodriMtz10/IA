"""Agrega caras del dataset público LFW (Labeled Faces in the Wild) a dataset/.

Dos usos:

    python descargar_lfw.py --otros 400
        Crea la clase dataset/Otros/ con 400 caras de personas DISTINTAS
        (máximo 2 por persona). Sirve cuando solo tienes fotos tuyas: el modelo
        aprende "tú contra cualquier otra persona", y "Otros" se muestra como
        "Desconocido" al reconocer.

    python descargar_lfw.py --personas 50
        Agrega como clases a las personas de LFW con al menos 50 fotos.
        Sirve para probar el entrenamiento sin fotos propias (no para la demo
        en vivo: son personas públicas que no estarán frente a tu cámara).

Se copian las fotos originales completas (250x250), no recortes: así pasan por
el mismo recorte con YuNet que tus fotos en preparar_dataset.py, y el modelo no
puede distinguir las clases por el tipo de recorte.

La descarga (~230 MB) se hace la primera vez y queda en la carpeta lfw/.
"""
import argparse
import random
import shutil
from collections import defaultdict

from rostros import CARPETA, CARPETA_DATASET, CLASE_OTROS

CARPETA_LFW = CARPETA / "lfw"


def fotos_lfw():
    """Descarga LFW si hace falta y regresa {persona: [rutas .jpg]}."""
    from sklearn.datasets import fetch_lfw_people

    if not any(CARPETA_LFW.rglob("*.jpg")):
        print("Descargando LFW (~230 MB, solo la primera vez)...")
        # Solo se usa para que scikit-learn descargue y descomprima las fotos;
        # luego se leen directamente los archivos .jpg
        fetch_lfw_people(data_home=str(CARPETA_LFW), min_faces_per_person=100, resize=0.2)

    por_persona = defaultdict(list)
    for ruta in CARPETA_LFW.rglob("*.jpg"):
        por_persona[ruta.parent.name].append(ruta)
    if not por_persona:
        raise SystemExit(f"No se encontraron fotos de LFW en {CARPETA_LFW}")
    for lista in por_persona.values():
        lista.sort()
    return por_persona


def crear_otros(por_persona, cantidad, semilla=42):
    rng = random.Random(semilla)
    personas = sorted(por_persona)
    rng.shuffle(personas)

    destino = CARPETA_DATASET / CLASE_OTROS
    if destino.exists():
        shutil.rmtree(destino)
    destino.mkdir(parents=True)

    copiadas = 0
    usadas = 0
    for persona in personas:
        fotos = por_persona[persona]
        for ruta in rng.sample(fotos, min(2, len(fotos))):
            shutil.copy(ruta, destino / f"{persona}_{ruta.name}")
            copiadas += 1
        usadas += 1
        if copiadas >= cantidad:
            break
    print(f"dataset/{CLASE_OTROS}/: {copiadas} caras de {usadas} personas distintas.")


def agregar_personas(por_persona, minimo):
    agregadas = {}
    for persona, fotos in sorted(por_persona.items()):
        if len(fotos) < minimo:
            continue
        destino = CARPETA_DATASET / persona
        destino.mkdir(parents=True, exist_ok=True)
        for ruta in fotos:
            shutil.copy(ruta, destino / ruta.name)
        agregadas[persona] = len(fotos)
    print(f"{len(agregadas)} personas agregadas a dataset/:")
    for persona, n in sorted(agregadas.items(), key=lambda p: -p[1]):
        print(f"  {persona:<28} {n}")


def main():
    parser = argparse.ArgumentParser()
    grupo = parser.add_mutually_exclusive_group(required=True)
    grupo.add_argument("--otros", type=int, metavar="N", help="crear la clase Otros con N caras")
    grupo.add_argument("--personas", type=int, metavar="MIN", help="agregar personas con al menos MIN fotos")
    args = parser.parse_args()

    por_persona = fotos_lfw()
    print(f"LFW: {len(por_persona)} personas, {sum(map(len, por_persona.values()))} fotos.")
    if args.otros:
        crear_otros(por_persona, args.otros)
    else:
        agregar_personas(por_persona, args.personas)


if __name__ == "__main__":
    main()
