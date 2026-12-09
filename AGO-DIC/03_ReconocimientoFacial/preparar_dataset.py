"""Paso 1: convierte cada foto del dataset en un embedding de SFace (128 números).

Uso:
    python preparar_dataset.py

    dataset/<persona>/         -> embeddings.npz          (para entrenar)
    dataset_prueba/<persona>/  -> embeddings_prueba.npz   (opcional, solo para medir)

Por cada foto: YuNet encuentra la cara más grande -> se alinea (ojos horizontales,
112x112) -> SFace la convierte en 128 números. Las caras alineadas se guardan
en dataset_procesado/ para que puedas revisar que se recortaron bien.

dataset_prueba/ sirve para medir de verdad: pon ahí fotos tomadas OTRO día o
con OTRA cámara (por ejemplo, del celular) que NO estén en dataset/.
"""
import shutil

import numpy as np

from rostros import (
    CARPETA_DATASET,
    CARPETA_PROCESADA,
    CARPETA_PRUEBA,
    EXTENSIONES,
    RUTA_EMBEDDINGS,
    RUTA_EMBEDDINGS_PRUEBA,
    alinear,
    detectar_caras,
    embedding,
    guardar_imagen,
    leer_imagen,
)

MINIMO_POR_PERSONA = 5


def procesar(origen, ruta_salida, carpeta_caras=None):
    """Embeddings de origen/<persona>/*. Regresa {persona: cantidad}."""
    vectores, etiquetas, rutas = [], [], []
    sin_cara = []
    resumen = {}

    for persona in sorted(p for p in origen.iterdir() if p.is_dir()):
        archivos = sorted(f for f in persona.rglob("*") if f.suffix.lower() in EXTENSIONES)
        if carpeta_caras is not None:
            (carpeta_caras / persona.name).mkdir(parents=True, exist_ok=True)
        n = 0
        for archivo in archivos:
            imagen = leer_imagen(archivo)
            if imagen is None:
                sin_cara.append(f"{archivo} (no se pudo abrir)")
                continue
            caras = detectar_caras(imagen, tam_minimo=max(30, min(imagen.shape[:2]) // 10))
            if not caras:
                sin_cara.append(str(archivo))
                continue
            alineada = alinear(imagen, caras[0])          # la cara más grande
            vectores.append(embedding(alineada))
            etiquetas.append(persona.name)
            rutas.append(str(archivo.relative_to(origen)))
            if carpeta_caras is not None:
                guardar_imagen(carpeta_caras / persona.name / f"{n:05d}.jpg", alineada)
            n += 1
        resumen[persona.name] = (n, len(archivos))

    for nombre, (n, total) in resumen.items():
        aviso = "   <- muy pocas, agrega más fotos" if n < MINIMO_POR_PERSONA else ""
        print(f"  {nombre:<25} {n:>5} de {total}{aviso}")
    if sin_cara:
        print(f"  {len(sin_cara)} fotos sin cara detectada (se omitieron). Primeras 10:")
        for ruta in sin_cara[:10]:
            print("    ", ruta)

    np.savez(ruta_salida, X=np.array(vectores, dtype=np.float32), y=np.array(etiquetas), rutas=np.array(rutas))
    return {k: v[0] for k, v in resumen.items()}


def main():
    if not CARPETA_DATASET.exists():
        raise SystemExit(
            "No existe la carpeta dataset/.\n"
            "Pon una carpeta por persona (dataset/Ana/, dataset/Luis/, ...) o usa\n"
            "capturar_rostros.py / descargar_lfw.py para crearla."
        )

    if CARPETA_PROCESADA.exists():
        shutil.rmtree(CARPETA_PROCESADA)

    print("Entrenamiento (dataset/):")
    conteo = procesar(CARPETA_DATASET, RUTA_EMBEDDINGS, CARPETA_PROCESADA)
    validas = [p for p, n in conteo.items() if n >= MINIMO_POR_PERSONA]
    if len(validas) < 2:
        raise SystemExit("Se necesitan al menos 2 clases (por ejemplo tu nombre y Otros).")
    print(f"Guardado: {RUTA_EMBEDDINGS.name}  (caras alineadas en dataset_procesado/)")

    if CARPETA_PRUEBA.exists():
        print("\nPrueba (dataset_prueba/):")
        procesar(CARPETA_PRUEBA, RUTA_EMBEDDINGS_PRUEBA)
        print(f"Guardado: {RUTA_EMBEDDINGS_PRUEBA.name}")
    elif RUTA_EMBEDDINGS_PRUEBA.exists():
        RUTA_EMBEDDINGS_PRUEBA.unlink()


if __name__ == "__main__":
    main()
