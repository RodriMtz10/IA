"""Detección (YuNet), alineación y descripción de caras (SFace) con OpenCV.

Dos redes ya entrenadas, incluidas en la carpeta modelos/:

- YuNet  (face_detection_yunet_2023mar.onnx, MIT): encuentra las caras y 5
  puntos clave (ojos, nariz, comisuras de la boca).
- SFace  (face_recognition_sface_2021dec.onnx, Apache 2.0): convierte cada
  cara en un EMBEDDING de 128 números. Fue entrenada con millones de caras
  para que dos fotos de la misma persona den vectores parecidos aunque cambie
  la luz, la cámara o el ángulo, y dos personas distintas den vectores distintos.
"""
import unicodedata
from pathlib import Path

import cv2
import numpy as np

CARPETA = Path(__file__).resolve().parent
CARPETA_DATASET = CARPETA / "dataset"                     # dataset/<persona>/*.jpg
CARPETA_PRUEBA = CARPETA / "dataset_prueba"               # opcional: fotos solo para medir
CARPETA_PROCESADA = CARPETA / "dataset_procesado"         # caras alineadas (para revisarlas)
CARPETA_RESULTADOS = CARPETA / "resultados"
RUTA_EMBEDDINGS = CARPETA / "embeddings.npz"
RUTA_EMBEDDINGS_PRUEBA = CARPETA / "embeddings_prueba.npz"
RUTA_MODELO = CARPETA / "modelo_caras.joblib"
RUTA_YUNET = CARPETA / "modelos" / "face_detection_yunet_2023mar.onnx"
RUTA_SFACE = CARPETA / "modelos" / "face_recognition_sface_2021dec.onnx"

EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp"}

# Clase con caras de muchas personas distintas: al reconocer se muestra como "Desconocido"
CLASE_OTROS = "Otros"

CONFIANZA_DETECCION = 0.8   # qué tan seguro debe estar YuNet de que es una cara
LADO_DETECCION = 640        # las imágenes grandes se reducen a esto para detectar (más rápido)

# Para decir un nombre se piden DOS cosas:
UMBRAL_PROBABILIDAD = 0.60  # el clasificador debe estar al menos así de seguro
UMBRAL_SIMILITUD = 0.363    # y la cara debe parecerse a alguna foto de esa persona
                            # (similitud coseno; 0.363 es el valor recomendado para SFace)

_detector = None
_sface = None


# ==============================
# MODELOS
# ==============================

def _cargar_onnx(ruta, nombre):
    if not ruta.exists():
        raise SystemExit(f"Falta el modelo {nombre}: {ruta}")


def detector():
    global _detector
    if _detector is None:
        _cargar_onnx(RUTA_YUNET, "YuNet")
        _detector = cv2.FaceDetectorYN.create(
            str(RUTA_YUNET), "", (320, 320), CONFIANZA_DETECCION, 0.3, 5000
        )
    return _detector


def sface():
    global _sface
    if _sface is None:
        _cargar_onnx(RUTA_SFACE, "SFace")
        _sface = cv2.FaceRecognizerSF.create(str(RUTA_SFACE), "")
    return _sface


# ==============================
# DETECCIÓN
# ==============================

def detectar_caras(imagen_bgr, tam_minimo=40):
    """Detecciones de YuNet, de la más grande a la más chica.

    Cada detección es un arreglo de 15 números: x, y, ancho, alto, los 5 puntos
    clave (x, y) y la confianza. Los puntos clave se usan para alinear la cara.
    """
    alto, ancho = imagen_bgr.shape[:2]
    escala = min(1.0, LADO_DETECCION / max(alto, ancho))
    imagen = imagen_bgr if escala == 1.0 else cv2.resize(imagen_bgr, None, fx=escala, fy=escala)

    d = detector()
    d.setInputSize((imagen.shape[1], imagen.shape[0]))
    _, caras = d.detect(imagen)
    if caras is None:
        return []

    detecciones = []
    for cara in caras:
        cara = cara.copy()
        cara[:14] /= escala          # caja y puntos clave a coordenadas de la imagen original
        if cara[2] >= tam_minimo and cara[3] >= tam_minimo:
            detecciones.append(cara)
    return sorted(detecciones, key=lambda c: c[2] * c[3], reverse=True)


def caja(deteccion):
    """(x, y, w, h) enteros, sin salirse por arriba/izquierda."""
    x, y, w, h = deteccion[:4]
    return max(0, int(x)), max(0, int(y)), int(w), int(h)


# ==============================
# EMBEDDINGS
# ==============================

def alinear(imagen_bgr, deteccion):
    """Recorta la cara y la rota para que los ojos queden horizontales (112x112)."""
    return sface().alignCrop(imagen_bgr, deteccion)


def embedding(cara_alineada):
    """Vector de 128 números, normalizado a longitud 1 (así el producto punto = similitud coseno)."""
    vector = sface().feature(cara_alineada).flatten().astype(np.float32)
    return vector / (np.linalg.norm(vector) + 1e-9)


# ==============================
# UTILIDADES
# ==============================

def leer_imagen(ruta):
    """cv2.imread no abre rutas con acentos en Windows; así sí."""
    datos = np.fromfile(str(ruta), dtype=np.uint8)
    return cv2.imdecode(datos, cv2.IMREAD_COLOR) if datos.size else None


def guardar_imagen(ruta, imagen_bgr):
    """cv2.imwrite tampoco acepta acentos en Windows."""
    ok, datos = cv2.imencode(".jpg", imagen_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if ok:
        datos.tofile(str(ruta))
    return ok


def recortar(imagen_bgr, caja_xywh, margen=0.25):
    """Recorte cuadrado con margen (para guardar capturas de la cámara)."""
    x, y, w, h = caja_xywh
    lado = int(max(w, h) * (1 + 2 * margen))
    cx, cy = x + w // 2, y + h // 2
    alto, ancho = imagen_bgr.shape[:2]
    x0, y0 = max(0, cx - lado // 2), max(0, cy - lado // 2)
    return imagen_bgr[y0:min(alto, y0 + lado), x0:min(ancho, x0 + lado)]


def sin_acentos(texto):
    """cv2.putText solo dibuja ASCII: 'José' -> 'Jose'."""
    return unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode("ascii")
