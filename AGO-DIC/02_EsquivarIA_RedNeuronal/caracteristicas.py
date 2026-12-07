"""Física de las pelotas, predicción de trayectorias y características para la IA.

La MISMA función `paso_pelota` mueve las pelotas en el juego y en la
predicción, así que la trayectoria que se dibuja (con rebotes incluidos)
es exactamente la que van a seguir.
"""
import math

# Frames que se predicen hacia adelante (60 frames = 1.3 s a 45 FPS)
HORIZONTE = 60

# Tamaño base de la pelota (el juego lo multiplica por la escala)
TAM_PELOTA_BASE = 22

# Distancias a las paredes mayores a esto se consideran "lejos"
LIMITE_PARED = 400.0

# "Espacio libre": cuántos frames se simula moverse en cada dirección
FRAMES_ESPACIO_LIBRE = 24
LIMITE_LIBRE = 120.0

# Medidas base del juego (se multiplican por la escala)
JUGADOR_BASE = (36, 52)
VELOCIDAD_JUGADOR_BASE = 6
RADIO_PERSEGUIDOR_BASE = 28
VELOCIDAD_PERSEGUIDOR_BASE = 2.8

DIRECCIONES = [(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (1, -1), (-1, 1), (1, 1)]
NOMBRES_DIRECCIONES = ["quieto", "arriba", "abajo", "izq", "der", "arr_izq", "arr_der", "aba_izq", "aba_der"]


# ==============================
# FÍSICA
# ==============================

def paso_pelota(x, y, vx, vy, ancho, alto, tam):
    """Avanza una pelota un frame. (x, y) es la esquina superior izquierda.

    Regresa (x, y, vx, vy, reboto).
    """
    x += vx
    y += vy
    reboto = False

    if x <= 0 or x + tam >= ancho:
        vx = -vx
        x = max(0.0, min(x, ancho - tam))
        reboto = True

    if y <= 0 or y + tam >= alto:
        vy = -vy
        y = max(0.0, min(y, alto - tam))
        reboto = True

    return x, y, vx, vy, reboto


def predecir_trayectoria(x, y, vx, vy, ancho, alto, tam, pasos=HORIZONTE):
    """Centros futuros de la pelota y puntos donde rebota."""
    centros = []
    rebotes = []
    for _ in range(pasos):
        x, y, vx, vy, reboto = paso_pelota(x, y, vx, vy, ancho, alto, tam)
        centro = (x + tam / 2, y + tam / 2)
        centros.append(centro)
        if reboto:
            rebotes.append(centro)
    return centros, rebotes


def mayor_acercamiento(centros, px, py):
    """Distancia mínima entre la trayectoria y el punto (px, py).

    Regresa (distancia, frame, (x, y) del punto más cercano).
    """
    mejor_d = float("inf")
    mejor_i = 0
    for i, (cx, cy) in enumerate(centros):
        d = math.hypot(cx - px, cy - py)
        if d < mejor_d:
            mejor_d = d
            mejor_i = i
    return mejor_d, mejor_i, centros[mejor_i]


# ==============================
# CARACTERÍSTICAS PARA EL MODELO
# ==============================
# Se calculan a partir de las columnas crudas del CSV del profesor
# (ball1_dx, ..., player_x, player_y) más el tamaño de la ventana y la
# escala. Todas las distancias se dividen entre la escala, para que el
# modelo funcione igual en ventana o en pantalla completa.

_POR_PELOTA = ["dx", "dy", "vx", "vy", "dist", "dmin", "tmin", "dx_min", "dy_min"]

NOMBRES_CARACTERISTICAS = (
    [f"p1_{n}" for n in _POR_PELOTA]        # p1 = la pelota MÁS peligrosa
    + [f"p2_{n}" for n in _POR_PELOTA]      # p2 = la otra
    + ["per_dx", "per_dy", "per_dist"]      # perseguidor
    + ["pared_izq", "pared_der", "pared_arr", "pared_aba"]
    + [f"libre_{n}" for n in NOMBRES_DIRECCIONES]   # espacio libre por dirección
)


def _caracteristicas_pelota(m, i, px, py, ancho, alto, escala):
    tam = int(TAM_PELOTA_BASE * escala)
    dx = float(m[f"ball{i}_dx"])
    dy = float(m[f"ball{i}_dy"])
    vx = float(m[f"ball{i}_vx"])
    vy = float(m[f"ball{i}_vy"])

    x = px + dx - tam / 2
    y = py + dy - tam / 2
    centros, _ = predecir_trayectoria(x, y, vx, vy, ancho, alto, tam)
    dmin, tmin, (mx, my) = mayor_acercamiento(centros, px, py)

    vector = [
        dx / escala,
        dy / escala,
        vx / escala,
        vy / escala,
        math.hypot(dx, dy) / escala,
        dmin / escala,                 # qué tan cerca va a pasar
        tmin / HORIZONTE,              # cuándo (0 = ya, 1 = en 1.3 s)
        (mx - px) / escala,            # por dónde va a pasar
        (my - py) / escala,
    ]
    return dmin, vector


def _hueco(cx, cy, medio_ancho, medio_alto, jx, jy, jmw, jmh):
    """Distancia entre dos rectángulos (0 si se tocan)."""
    gx = max(abs(cx - jx) - medio_ancho - jmw, 0.0)
    gy = max(abs(cy - jy) - medio_alto - jmh, 0.0)
    return math.hypot(gx, gy)


def espacio_libre(m, escala, ancho, alto, px, py):
    """Para cada una de las 9 direcciones: si me muevo así durante 24 frames,
    ¿qué tan cerca me pasa lo más peligroso? (px base, máximo 120).

    Es lo que una persona "ve" en la pantalla: hacia dónde hay hueco.
    No decide nada; solo es información para el modelo.
    """
    jmw = int(JUGADOR_BASE[0] * escala) / 2
    jmh = int(JUGADOR_BASE[1] * escala) / 2
    vel = max(3, int(VELOCIDAD_JUGADOR_BASE * escala))
    tam = int(TAM_PELOTA_BASE * escala)
    radio = RADIO_PERSEGUIDOR_BASE * escala
    vel_per = VELOCIDAD_PERSEGUIDOR_BASE * escala

    pelotas0 = []
    for i in (1, 2):
        pelotas0.append((
            px + float(m[f"ball{i}_dx"]) - tam / 2,
            py + float(m[f"ball{i}_dy"]) - tam / 2,
            float(m[f"ball{i}_vx"]),
            float(m[f"ball{i}_vy"]),
        ))
    per0 = (px + float(m["chase_dx"]), py + float(m["chase_dy"]))

    # Las pelotas no dependen del jugador: se simulan una sola vez
    rutas = []
    for x, y, vx, vy in pelotas0:
        ruta = []
        for _ in range(FRAMES_ESPACIO_LIBRE):
            x, y, vx, vy, _r = paso_pelota(x, y, vx, vy, ancho, alto, tam)
            ruta.append((x + tam / 2, y + tam / 2))
        rutas.append(ruta)

    resultado = []
    for dx, dy in DIRECCIONES:
        jx, jy = px, py
        cx, cy = per0
        libre = LIMITE_LIBRE * escala
        for k in range(FRAMES_ESPACIO_LIBRE):
            jx = min(max(jx + dx * vel, jmw), ancho - jmw)
            jy = min(max(jy + dy * vel, jmh), alto - jmh)
            for ruta in rutas:
                bx, by = ruta[k]
                libre = min(libre, _hueco(bx, by, tam / 2, tam / 2, jx, jy, jmw, jmh))
            ddx, ddy = jx - cx, jy - cy
            d = math.hypot(ddx, ddy) or 1.0
            cx += vel_per * ddx / d
            cy += vel_per * ddy / d
            libre = min(libre, _hueco(cx, cy, radio, radio, jx, jy, jmw, jmh))
        resultado.append(libre / escala)
    return resultado


def caracteristicas(m):
    """Vector de entrada del modelo a partir de un registro crudo (dict o similar)."""
    escala = float(m["escala"])
    ancho = float(m["ancho"])
    alto = float(m["alto"])
    px = float(m["player_x"])
    py = float(m["player_y"])

    pelotas = [_caracteristicas_pelota(m, i, px, py, ancho, alto, escala) for i in (1, 2)]
    # Ordenar por peligro: así "p1" siempre es la que más cerca va a pasar
    pelotas.sort(key=lambda p: p[0])

    cdx = float(m["chase_dx"])
    cdy = float(m["chase_dy"])

    vector = pelotas[0][1] + pelotas[1][1] + [
        cdx / escala,
        cdy / escala,
        math.hypot(cdx, cdy) / escala,
        min(px / escala, LIMITE_PARED),
        min((ancho - px) / escala, LIMITE_PARED),
        min(py / escala, LIMITE_PARED),
        min((alto - py) / escala, LIMITE_PARED),
    ]
    vector += espacio_libre(m, escala, ancho, alto, px, py)
    return vector
