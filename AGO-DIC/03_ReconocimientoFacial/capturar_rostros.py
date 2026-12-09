"""Crea el dataset tomando fotos de tu cara con la cámara.

Uso:
    python capturar_rostros.py --nombre Ana
    python capturar_rostros.py --nombre Luis --cantidad 150 --camara 1

Mira a la cámara y mueve un poco la cabeza (de frente, a los lados, arriba,
abajo, con y sin lentes) para que el modelo vea variedad.
ESPACIO pausa/reanuda, Q termina.
"""
import argparse
import time

import cv2

from rostros import CARPETA_DATASET, caja, detectar_caras, guardar_imagen, recortar, sin_acentos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nombre", required=True, help="Nombre de la persona (será su carpeta)")
    parser.add_argument("--cantidad", type=int, default=120)
    parser.add_argument("--camara", type=int, default=0)
    parser.add_argument("--cada", type=float, default=0.15, help="segundos entre fotos")
    args = parser.parse_args()

    destino = CARPETA_DATASET / args.nombre
    destino.mkdir(parents=True, exist_ok=True)
    inicio = len(list(destino.glob("*.jpg")))

    camara = cv2.VideoCapture(args.camara)
    if not camara.isOpened():
        raise SystemExit(f"No se pudo abrir la cámara {args.camara}.")

    guardadas = 0
    pausado = False
    ultima = 0.0
    while guardadas < args.cantidad:
        ok, cuadro = camara.read()
        if not ok:
            break
        vista = cuadro.copy()
        rostros = [caja(c) for c in detectar_caras(cuadro)]

        if rostros:
            x, y, w, h = rostros[0]
            cv2.rectangle(vista, (x, y), (x + w, y + h), (0, 220, 0), 2)
            if not pausado and time.time() - ultima >= args.cada:
                nombre = destino / f"captura_{inicio + guardadas:05d}.jpg"
                if guardar_imagen(nombre, recortar(cuadro, rostros[0])):
                    guardadas += 1
                    ultima = time.time()

        estado = "PAUSA" if pausado else ("capturando" if rostros else "no veo un rostro")
        cv2.putText(vista, sin_acentos(f"{args.nombre}: {guardadas}/{args.cantidad}  ({estado})"), (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0) if rostros else (0, 0, 255), 2)
        cv2.putText(vista, "ESPACIO pausa  Q termina", (10, vista.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow("Capturar rostros", vista)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q"):
            break
        if tecla == ord(" "):
            pausado = not pausado

    camara.release()
    cv2.destroyAllWindows()
    print(f"Se guardaron {guardadas} fotos en {destino}")


if __name__ == "__main__":
    main()
