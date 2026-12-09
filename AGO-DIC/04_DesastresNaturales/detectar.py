"""Paso 3: identifica en tiempo real qué tipo de desastre se ve.

Uso:
    python detectar.py                     # cámara 0
    python detectar.py --camara 1
    python detectar.py --video noticia.mp4
    python detectar.py --pantalla          # lo que se ve en tu monitor (p. ej. un video de YouTube)
    python detectar.py --imagen foto.jpg

Q para salir, S para guardar una captura en resultados/.

La predicción se suaviza entre cuadros (promedio móvil) para que la etiqueta
no salte de una clase a otra en cada cuadro del video.
"""
import argparse
import time

import cv2
import numpy as np

import transferencia as tl
from config import CARPETA_RESULTADOS, RUTA_INFO, RUTA_MODELO

SUAVIZADO = 0.8          # peso del historial: más alto = más estable, más lento en cambiar
CONFIANZA_MINIMA = 0.45  # debajo de esto se muestra "No estoy seguro"
ANCHO_VENTANA = 960

COLORES = {
    "incendio": (40, 90, 240),
    "inundacion": (230, 150, 40),
    "desastre_terrestre": (40, 110, 160),
    "infraestructura_danada": (150, 60, 200),
    "sin_desastre": (80, 190, 80),
}


def leer_imagen(ruta):
    datos = np.fromfile(str(ruta), dtype=np.uint8)
    return cv2.imdecode(datos, cv2.IMREAD_COLOR) if datos.size else None


def captura_pantalla():
    from PIL import ImageGrab
    imagen = ImageGrab.grab().convert("RGB")
    return cv2.cvtColor(np.asarray(imagen), cv2.COLOR_RGB2BGR)


def predecir(predictor, info, cuadro):
    lote = tl.preparar_para_red(cuadro, info["tam"])[None, ...]
    return predictor(lote)[0]


def dibujar_panel(cuadro, info, probabilidades, fps=None):
    """Etiqueta principal arriba y barras con las 3 clases más probables."""
    alto, ancho = cuadro.shape[:2]
    if ancho != ANCHO_VENTANA:
        cuadro = cv2.resize(cuadro, (ANCHO_VENTANA, int(alto * ANCHO_VENTANA / ancho)))
        alto, ancho = cuadro.shape[:2]

    clases = info["clases"]
    orden = np.argsort(probabilidades)[::-1]
    mejor = clases[orden[0]]
    confianza = float(probabilidades[orden[0]])
    color = COLORES.get(mejor, (200, 200, 200))
    titulo = info["nombres"].get(mejor, mejor) if confianza >= CONFIANZA_MINIMA else "No estoy seguro"

    # Fondo semitransparente del panel
    panel = cuadro.copy()
    cv2.rectangle(panel, (0, 0), (ancho, 150), (20, 20, 20), -1)
    cuadro = cv2.addWeighted(panel, 0.6, cuadro, 0.4, 0)

    cv2.putText(cuadro, tl.sin_acentos(f"{titulo}  {confianza:.0%}"), (16, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                color if confianza >= CONFIANZA_MINIMA else (200, 200, 200), 3)

    for k, i in enumerate(orden[:3]):
        y = 72 + k * 26
        p = float(probabilidades[i])
        nombre = info["nombres"].get(clases[i], clases[i])
        cv2.putText(cuadro, tl.sin_acentos(nombre), (16, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1)
        cv2.rectangle(cuadro, (240, y), (240 + 300, y + 18), (70, 70, 70), -1)
        cv2.rectangle(cuadro, (240, y), (240 + int(300 * p), y + 18), COLORES.get(clases[i], (200, 200, 200)), -1)
        cv2.putText(cuadro, f"{p:.0%}", (550, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1)

    if fps is not None:
        cv2.putText(cuadro, f"{fps:.0f} FPS | Q salir  S captura", (ancho - 300, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1)
    return cuadro


def guardar_captura(cuadro):
    CARPETA_RESULTADOS.mkdir(exist_ok=True)
    ruta = CARPETA_RESULTADOS / f"captura_{int(time.time())}.jpg"
    ok, datos = cv2.imencode(".jpg", cuadro)
    if ok:
        datos.tofile(str(ruta))
        print("Captura guardada:", ruta)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camara", type=int, default=0)
    parser.add_argument("--video")
    parser.add_argument("--imagen")
    parser.add_argument("--pantalla", action="store_true")
    args = parser.parse_args()

    modelo, info = tl.cargar(RUTA_MODELO, RUTA_INFO)
    print("Clases:", ", ".join(info["nombres"].values()))
    print("Preparando la red...")
    predictor = tl.crear_predictor(modelo, info["tam"])   # compilada una vez: más FPS

    if args.imagen:
        imagen = leer_imagen(args.imagen)
        if imagen is None:
            raise SystemExit(f"No se pudo abrir {args.imagen}")
        p = predecir(predictor, info, imagen)
        for i in np.argsort(p)[::-1]:
            print(f"  {info['nombres'][info['clases'][i]]:<24} {p[i]:.1%}")
        cv2.imshow("Desastres naturales", dibujar_panel(imagen, info, p))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    captura = None
    if not args.pantalla:
        fuente = args.video if args.video else args.camara
        captura = cv2.VideoCapture(fuente)
        if not captura.isOpened():
            raise SystemExit(f"No se pudo abrir {fuente}.")

    suavizadas = None
    anterior = time.time()
    fps = 0.0
    while True:
        if args.pantalla:
            cuadro = captura_pantalla()
        else:
            ok, cuadro = captura.read()
            if not ok:
                break

        p = predecir(predictor, info, cuadro)
        suavizadas = p if suavizadas is None else SUAVIZADO * suavizadas + (1 - SUAVIZADO) * p

        ahora = time.time()
        fps = 0.9 * fps + 0.1 / max(ahora - anterior, 1e-6)
        anterior = ahora

        vista = dibujar_panel(cuadro, info, suavizadas, fps)
        cv2.imshow("Desastres naturales", vista)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q"):
            break
        if tecla == ord("s"):
            guardar_captura(vista)

    if captura is not None:
        captura.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
