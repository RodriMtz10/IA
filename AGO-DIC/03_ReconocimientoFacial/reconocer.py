"""Paso 3: reconoce caras en tiempo real con la cámara (o en una imagen / video).

Uso:
    python reconocer.py                       # cámara 0
    python reconocer.py --camara 1
    python reconocer.py --imagen foto.jpg
    python reconocer.py --video clase.mp4
    python reconocer.py --cada 5              # identificar cada 5 cuadros (más FPS)
    python reconocer.py --similitud 0.45      # más estricto para decir un nombre

Q para salir, S para guardar una captura en resultados/.

En cada cuadro: YuNet detecta las caras (rápido). Cada `--cada` cuadros, o en
cuanto aparece o desaparece una cara: SFace saca el embedding de cada una y el
clasificador dice de quién es. Entre una y otra se conserva el nombre.
"""
import argparse
import time

import cv2
import numpy as np

from modelo import DESCONOCIDO, ReconocedorCaras
from rostros import (
    CARPETA_RESULTADOS,
    CLASE_OTROS,
    UMBRAL_PROBABILIDAD,
    UMBRAL_SIMILITUD,
    alinear,
    caja,
    detectar_caras,
    embedding,
    guardar_imagen,
    leer_imagen,
    sin_acentos,
)

VERDE = (60, 200, 60)
ROJO = (60, 60, 230)


def detectar(cuadro):
    """Detecciones ordenadas de izquierda a derecha (orden estable entre cuadros)."""
    caras = detectar_caras(cuadro, tam_minimo=max(40, min(cuadro.shape[:2]) // 12))
    return sorted(caras, key=lambda c: c[0])


def identificar(reconocedor, cuadro, caras, args):
    if not caras:
        return []
    vectores = np.stack([embedding(alinear(cuadro, c)) for c in caras])
    return reconocedor.identificar(vectores, args.probabilidad, args.similitud)


def dibujar(cuadro, caras, resultados):
    for cara, r in zip(caras, resultados):
        x, y, w, h = caja(cara)
        color = ROJO if r.nombre == DESCONOCIDO else VERDE
        cv2.rectangle(cuadro, (x, y), (x + w, y + h), color, 2)
        texto = sin_acentos(f"{r.nombre}  sim {r.similitud:.2f}")
        (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(cuadro, (x, max(0, y - th - 12)), (x + tw + 10, y), color, -1)
        cv2.putText(cuadro, texto, (x + 5, max(th, y - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return cuadro


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camara", type=int, default=0)
    parser.add_argument("--imagen")
    parser.add_argument("--video")
    parser.add_argument("--cada", type=int, default=3, help="identificar cada N cuadros")
    parser.add_argument("--probabilidad", type=float, default=UMBRAL_PROBABILIDAD)
    parser.add_argument("--similitud", type=float, default=UMBRAL_SIMILITUD)
    args = parser.parse_args()

    reconocedor = ReconocedorCaras.cargar()
    conocidas = [c for c in reconocedor.clases if c != CLASE_OTROS]
    print("Personas que conoce el modelo:", ", ".join(conocidas))

    if args.imagen:
        imagen = leer_imagen(args.imagen)
        if imagen is None:
            raise SystemExit(f"No se pudo abrir {args.imagen}")
        caras = detectar(imagen)
        resultados = identificar(reconocedor, imagen, caras, args)
        if not caras:
            print("  No se detectó ningún rostro.")
        for r in resultados:
            print(f"  {r.nombre:<14} (más parecido a: {r.clase}, prob {r.probabilidad:.2f}, similitud {r.similitud:.2f})")
        cv2.imshow("Reconocimiento facial", dibujar(imagen, caras, resultados))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    fuente = args.video if args.video else args.camara
    captura = cv2.VideoCapture(fuente)
    if not captura.isOpened():
        raise SystemExit(f"No se pudo abrir {fuente}.")

    resultados = []
    cuadro_n = 0
    anterior = time.time()
    fps = 0.0
    ms_deteccion = ms_reconocimiento = 0.0
    while True:
        ok, cuadro = captura.read()
        if not ok:
            break

        t0 = time.perf_counter()
        caras = detectar(cuadro)
        t1 = time.perf_counter()
        ms_deteccion = 0.9 * ms_deteccion + 0.1 * (t1 - t0) * 1000

        if cuadro_n % max(1, args.cada) == 0 or len(caras) != len(resultados):
            resultados = identificar(reconocedor, cuadro, caras, args)
            ms_reconocimiento = 0.7 * ms_reconocimiento + 0.3 * (time.perf_counter() - t1) * 1000
        cuadro_n += 1

        dibujar(cuadro, caras, resultados)

        ahora = time.time()
        fps = 0.9 * fps + 0.1 / max(ahora - anterior, 1e-6)
        anterior = ahora
        cv2.putText(cuadro, f"{fps:.0f} FPS | deteccion {ms_deteccion:.0f} ms | SFace {ms_reconocimiento:.0f} ms",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(cuadro, "Q salir  S captura", (10, cuadro.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.imshow("Reconocimiento facial", cuadro)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q"):
            break
        if tecla == ord("s"):
            CARPETA_RESULTADOS.mkdir(exist_ok=True)
            ruta = CARPETA_RESULTADOS / f"captura_{int(ahora)}.jpg"
            guardar_imagen(ruta, cuadro)
            print("Captura guardada:", ruta)

    captura.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
