"""Paso 2: entrena el clasificador de desastres con transfer learning (MobileNetV2).

Uso:
    python entrenar.py
    python entrenar.py --tam 160            # más rápido en computadoras sin GPU
    python entrenar.py --epocas1 6 --epocas2 6
"""
import argparse

import transferencia as tl
from config import CARPETA_DATASET, CARPETA_RESULTADOS, CLASES, NOMBRES, RUTA_INFO, RUTA_MODELO, TAM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tam", type=int, default=TAM)
    parser.add_argument("--epocas1", type=int, default=8, help="épocas con la base congelada")
    parser.add_argument("--epocas2", type=int, default=8, help="épocas de fine-tuning")
    parser.add_argument("--lote", type=int, default=32)
    args = parser.parse_args()

    train_dir = CARPETA_DATASET / "train"
    val_dir = CARPETA_DATASET / "val"
    test_dir = CARPETA_DATASET / "test"
    if not train_dir.exists():
        raise SystemExit("Primero ejecuta: python descargar_dataset.py")

    conteo = tl.contar_imagenes(train_dir, CLASES)
    print("Imágenes de entrenamiento:", conteo)

    if val_dir.exists():
        entrenamiento = tl.cargar_carpeta(train_dir, args.tam, args.lote, clases=CLASES)
        validacion = tl.cargar_carpeta(val_dir, args.tam, args.lote, clases=CLASES, mezclar=False)
    else:
        entrenamiento, validacion = tl.cargar_carpeta(
            train_dir, args.tam, args.lote, clases=CLASES, validacion=0.15
        )
    prueba = (
        tl.cargar_carpeta(test_dir, args.tam, args.lote, clases=CLASES, mezclar=False)
        if test_dir.exists() else validacion
    )

    modelo, base = tl.construir_modelo(len(CLASES), args.tam, nombre="clasificador_desastres")
    modelo.summary()

    historial = tl.entrenar_dos_fases(
        modelo, base, tl.acelerar(entrenamiento), tl.acelerar(validacion),
        epocas_fase1=args.epocas1, epocas_fase2=args.epocas2,
        capas_a_descongelar=40,
        pesos_clase=tl.pesos_por_clase(conteo, CLASES),
    )

    tl.graficar_historial(historial, CARPETA_RESULTADOS)
    print("\nEvaluación con imágenes de prueba (nunca vistas al entrenar):")
    tl.evaluar(modelo, prueba, [NOMBRES[c] for c in CLASES], CARPETA_RESULTADOS)
    tl.guardar(modelo, CLASES, args.tam, RUTA_MODELO, RUTA_INFO, nombres_mostrar=NOMBRES)
    print(f"\nModelo guardado en {RUTA_MODELO.name}. Gráficas en resultados/.")
    print("Ahora: python detectar.py")


if __name__ == "__main__":
    main()
