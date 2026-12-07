"""Preparación de datos, validación y métricas compartidas por los modelos.

Puntos clave:
- Las entradas del modelo NO son las columnas crudas, sino las
  características calculadas en caracteristicas.py (trayectoria predicha,
  distancia mínima, paredes...). Las columnas move_dx, move_dy y accion
  son la respuesta, nunca una entrada.
- Los datos se separan por BLOQUES de juego (2 segundos de una misma vida),
  no por frame. Dos frames seguidos son casi iguales; si uno queda en
  entrenamiento y el otro en prueba, la precisión sale inflada.

Tres correcciones para que más datos no hagan a la IA más torpe:
1. PESO POR PELIGRO: casi todo el tiempo el jugador "pasea" sin peligro y
   esos frames no enseñan a esquivar. Cada frame pesa más mientras más
   cerca va a pasar una pelota o el ovni.
2. SIN ERRORES: se descartan los frames de los últimos 0.45 s antes de
   cada choque (lo que hizo el jugador ahí no funcionó).
3. TIEMPO DE REACCIÓN: la tecla que presionas responde a lo que viste unos
   frames antes. Se estima ese retraso y se empareja cada situación con
   la acción que tomaste después.
"""
import math
import warnings
from collections import Counter

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from caracteristicas import NOMBRES_CARACTERISTICAS, caracteristicas

MIN_REGISTROS = 1000          # ~22 segundos jugando a 45 FPS
MIN_EJEMPLOS_POR_ACCION = 8   # acciones con menos ejemplos se ignoran
FRAMES_POR_BLOQUE = 90        # 2 segundos
PARTICIONES_VALIDACION = 3

FRAMES_ANTES_CHOQUE = 20      # 0.45 s antes de un choque se descartan
RETRASOS_POSIBLES = [0, 3, 6, 9, 12]   # frames de reacción que se prueban
DISTANCIA_PELIGRO = 60        # px (base) para considerar un frame "de peligro"
PESO_MAXIMO_PELIGRO = 8.0     # un frame de peligro vale hasta 9 frames de paseo
RADIO_PERSEGUIDOR_BASE = 28

NOMBRES_ACCIONES = {
    0: "quieto", 1: "arriba", 2: "abajo", 3: "izq", 4: "der",
    5: "arr-izq", 6: "arr-der", 7: "aba-izq", 8: "aba-der",
}

DIRECCIONES = {
    0: (0, 0), 1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0),
    5: (-1, -1), 6: (1, -1), 7: (-1, 1), 8: (1, 1),
}


def amenaza(x):
    """Qué tan cerca (px base) va a estar el peligro más próximo, por fila de X."""
    x = np.asarray(x, dtype=float)
    i = NOMBRES_CARACTERISTICAS.index
    pelota = np.minimum(x[:, i("p1_dmin")], x[:, i("p2_dmin")])
    ovni = np.maximum(x[:, i("per_dist")] - RADIO_PERSEGUIDOR_BASE - 26, 0)
    return np.minimum(pelota, ovni)


def pesos_por_peligro(x):
    """1 para frames tranquilos, hasta 1 + PESO_MAXIMO_PELIGRO en peligro."""
    return 1.0 + PESO_MAXIMO_PELIGRO * np.exp(-amenaza(x) / 50.0)


def _vidas_ordenadas(registros):
    """Agrupa los registros por vida y los ordena por frame."""
    vidas = {}
    for r in registros:
        vidas.setdefault(int(r["id_vida"]), []).append(r)
    for lista in vidas.values():
        lista.sort(key=lambda r: int(r["frame"]))
    return vidas


def _emparejar(vidas, retraso):
    """Pares (situación en t, acción en t + retraso), sin los frames previos a un choque."""
    pares = []
    for id_vida, lista in vidas.items():
        fin_util = len(lista)
        if any(int(r.get("choque", 0)) for r in lista):
            fin_util = max(0, len(lista) - FRAMES_ANTES_CHOQUE)
        for k in range(fin_util - retraso):
            situacion = lista[k]
            despues = lista[k + retraso]
            # Solo frames consecutivos (por si hubo pausas o huecos)
            if int(despues["frame"]) - int(situacion["frame"]) != retraso:
                continue
            pares.append((situacion, int(despues["accion"]), id_vida, int(situacion["frame"])))
    return pares


def estimar_retraso(x_por_frame, vidas):
    """Prueba varios retrasos y se queda con el que hace más predecible la acción.

    Si la persona reacciona ~6 frames tarde, la acción en t+6 se explica
    mejor con la situación en t que la acción en t.
    """
    from sklearn.model_selection import cross_val_score
    from sklearn.tree import DecisionTreeClassifier

    mejor, mejor_puntaje = 0, -1.0
    for retraso in RETRASOS_POSIBLES:
        pares = _emparejar(vidas, retraso)
        if len(pares) < MIN_REGISTROS // 2:
            continue
        x = np.array([x_por_frame[id(p[0])] for p in pares])
        y = np.array([p[1] for p in pares])
        g = np.array([p[2] * 100000 + p[3] // FRAMES_POR_BLOQUE for p in pares])
        w = pesos_por_peligro(x)
        arbol = DecisionTreeClassifier(max_depth=8, min_samples_leaf=15, random_state=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            puntaje = cross_val_score(
                arbol, x, y, groups=g, cv=validacion_cruzada(g),
                scoring=puntaje_seleccion, params={"sample_weight": w},
            ).mean()
        if puntaje > mejor_puntaje:
            mejor, mejor_puntaje = retraso, puntaje
    return mejor


def preparar_datos(registros):
    """Regresa (ok, mensaje, X, y, grupos, pesos, retraso)."""
    nada = (None, None, None, None, None)
    if len(registros) < MIN_REGISTROS:
        return (False, f"Faltan datos: mínimo {MIN_REGISTROS} frames, tienes {len(registros)}.") + nada

    vidas = _vidas_ordenadas(registros)
    x_por_frame = {id(r): caracteristicas(r) for r in registros}

    retraso = estimar_retraso(x_por_frame, vidas)
    pares = _emparejar(vidas, retraso)

    conteo = Counter(p[1] for p in pares)
    validas = {a for a, n in conteo.items() if n >= MIN_EJEMPLOS_POR_ACCION}
    if len(validas) < 2:
        return (False, "Muévete más: se necesitan al menos 2 acciones distintas.") + nada

    pares = [p for p in pares if p[1] in validas]
    x = np.array([x_por_frame[id(p[0])] for p in pares], dtype=float)
    y = np.array([p[1] for p in pares], dtype=int)
    grupos = np.array([p[2] * 100000 + p[3] // FRAMES_POR_BLOQUE for p in pares], dtype=int)
    pesos = pesos_por_peligro(x)

    avisos = [
        f"Retraso de reacción estimado: {retraso} frames ({retraso / 45 * 1000:.0f} ms).",
        f"Frames usados: {len(pares)} de {len(registros)} "
        f"(se quitan los {FRAMES_ANTES_CHOQUE} previos a cada choque).",
        f"Frames de peligro: {np.mean(amenaza(x) < DISTANCIA_PELIGRO):.1%}.",
    ]
    ignoradas = sorted(set(conteo) - validas)
    if ignoradas:
        avisos.append("Ignoradas por tener pocos ejemplos: " + ", ".join(NOMBRES_ACCIONES[a] for a in ignoradas))

    return True, "\n".join(avisos), x, y, grupos, pesos, retraso


def dividir_por_bloques(x, y, grupos):
    """Índices de entrenamiento y prueba: ~80 % / ~20 % de los bloques."""
    indices = np.arange(len(y))
    if len(np.unique(grupos)) >= 10:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            divisor = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
            idx_train, idx_test = next(divisor.split(x, y, grupos))

        if set(np.unique(y[idx_train])) == set(np.unique(y)):
            return idx_train, idx_test

    idx_train, idx_test = train_test_split(indices, test_size=0.2, random_state=42, stratify=y)
    return idx_train, idx_test


def validacion_cruzada(grupos):
    n = min(PARTICIONES_VALIDACION, len(np.unique(grupos)))
    return StratifiedGroupKFold(n_splits=max(2, n), shuffle=True, random_state=42)


def _direccion_cercana(real, pred):
    """True si la dirección predicha está a 45° o menos de la real."""
    if real == pred:
        return True
    a, b = DIRECCIONES[real], DIRECCIONES[pred]
    if a == (0, 0) or b == (0, 0):
        return False
    angulo = math.degrees(abs(math.atan2(a[1], a[0]) - math.atan2(b[1], b[0])))
    return min(angulo, 360 - angulo) <= 45.01


def puntaje_seleccion(estimador, x, y):
    """Criterio para elegir hiperparámetros: dirección cercana, ponderada por peligro.

    Equivocarse mientras se pasea casi no importa; equivocarse cuando una
    pelota está por pegar es lo que hace perder.
    """
    pred = estimador.predict(x)
    aciertos = [_direccion_cercana(int(a), int(b)) for a, b in zip(y, pred)]
    return float(np.average(aciertos, weights=pesos_por_peligro(x)))


def calcular_metricas(y_real, y_pred, x=None):
    cercana = np.array([_direccion_cercana(int(a), int(b)) for a, b in zip(y_real, y_pred)])
    metricas = {
        "exactitud": accuracy_score(y_real, y_pred),
        "exactitud_balanceada": balanced_accuracy_score(y_real, y_pred),
        "f1_macro": f1_score(y_real, y_pred, average="macro", zero_division=0),
        "direccion_cercana": float(cercana.mean()),
    }
    if x is not None:
        peligro = amenaza(x) < DISTANCIA_PELIGRO
        if peligro.any():
            metricas["dir_cercana_en_peligro"] = float(cercana[peligro].mean())
    return metricas


def texto_reporte(y_real, y_pred, clases):
    nombres = [NOMBRES_ACCIONES[c] for c in clases]
    return classification_report(y_real, y_pred, labels=clases, target_names=nombres, zero_division=0)


# ------------------------------
# GUARDAR / CARGAR
# ------------------------------

def guardar(ruta, contenido):
    import joblib
    try:
        joblib.dump(contenido, ruta)
        return True
    except Exception as e:
        print(f"No se pudo guardar el modelo: {e}")
        return False


def cargar(ruta, nombres_esperados):
    import joblib

    if not ruta.exists():
        return None, ""

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            contenido = joblib.load(ruta)
    except Exception as e:
        return None, f"No se pudo cargar {ruta.name} ({e}). Entrena de nuevo."

    if contenido.get("caracteristicas") != nombres_esperados:
        return None, f"{ruta.name} es de otra versión. Entrena de nuevo."

    return contenido, f"Modelo cargado desde {ruta.name}."
