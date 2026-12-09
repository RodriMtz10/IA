"""Clasificador entrenado con TU dataset, sobre los embeddings de SFace.

SFace ya sabe DESCRIBIR una cara (128 números). Lo que se entrena aquí es la
parte que decide DE QUIÉN es cada descripción, usando las fotos de dataset/.

Para decir un nombre se piden dos condiciones:
1. El clasificador (regresión logística) elige a esa persona con
   probabilidad >= UMBRAL_PROBABILIDAD.
2. La cara se parece (similitud coseno >= UMBRAL_SIMILITUD) a al menos una
   foto de esa persona en el dataset. Esto evita ponerle nombre a alguien
   que nunca vio: el clasificador siempre elige a "alguien", la similitud no.
Si falla cualquiera de las dos, o la clase elegida es "Otros": "Desconocido".
"""
from dataclasses import dataclass

import joblib
import numpy as np

from rostros import CLASE_OTROS, RUTA_MODELO, UMBRAL_PROBABILIDAD, UMBRAL_SIMILITUD

DESCONOCIDO = "Desconocido"


@dataclass
class Resultado:
    nombre: str          # nombre a mostrar ("Desconocido" si no pasa los umbrales)
    clase: str           # clase más probable según el clasificador
    probabilidad: float
    similitud: float     # similitud coseno con la foto más parecida de esa clase


class ReconocedorCaras:
    def __init__(self, clasificador, referencias):
        self.clasificador = clasificador
        self.clases = [str(c) for c in clasificador.classes_]
        # referencias[clase] = embeddings de entrenamiento de esa persona (n x 128)
        self.referencias = {str(k): v for k, v in referencias.items()}

    def identificar(self, embeddings, umbral_probabilidad=UMBRAL_PROBABILIDAD,
                    umbral_similitud=UMBRAL_SIMILITUD):
        embeddings = np.atleast_2d(embeddings)
        probabilidades = self.clasificador.predict_proba(embeddings)
        resultados = []
        for emb, p in zip(embeddings, probabilidades):
            i = int(np.argmax(p))
            clase = self.clases[i]
            # Vectores normalizados: producto punto = similitud coseno
            similitud = float(np.max(self.referencias[clase] @ emb))
            conocido = (
                clase != CLASE_OTROS
                and p[i] >= umbral_probabilidad
                and similitud >= umbral_similitud
            )
            resultados.append(Resultado(clase if conocido else DESCONOCIDO, clase, float(p[i]), similitud))
        return resultados

    def guardar(self, ruta=RUTA_MODELO):
        joblib.dump({"clasificador": self.clasificador, "referencias": self.referencias}, ruta)

    @classmethod
    def cargar(cls, ruta=RUTA_MODELO):
        if not ruta.exists():
            raise SystemExit(f"No existe {ruta.name}. Primero ejecuta: python entrenar.py")
        datos = joblib.load(ruta)
        return cls(datos["clasificador"], datos["referencias"])
