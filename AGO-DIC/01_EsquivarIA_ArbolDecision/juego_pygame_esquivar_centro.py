#!/usr/bin/env python3
"""
Esquivar: movimiento en 8 direcciones + registro de datos + IA.

Basado en el cascarón del profesor. Se conservan los nombres de la clase
Juego y de sus métodos (construir_sample, registrar, exportar_csv,
entrenar_modelo, decision_auto, mostrar_menu, jugar, loop) y las columnas
del CSV. El modelo vive en modelo_ia.py.
"""

from __future__ import annotations

import csv
import math
import os
import random
import threading
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Deque, List, Optional, Tuple

import pygame

from caracteristicas import (
    HORIZONTE,
    TAM_PELOTA_BASE,
    caracteristicas,
    mayor_acercamiento,
    paso_pelota,
    predecir_trayectoria,
)
from modelo_ia import ModeloIA

BASE_W, BASE_H = 1280, 800
WINDOW_FRACTION = 0.90
N_PELOTAS = 2
FPS = 45
CSV_NAME = "datos_esquivar.csv"

ACCION_QUIETO = 0
ACCION_ARR = 1
ACCION_ABA = 2
ACCION_IZQ = 3
ACCION_DER = 4
ACCION_ARR_IZQ = 5
ACCION_ARR_DER = 6
ACCION_ABA_IZQ = 7
ACCION_ABA_DER = 8

ACCION_NOMBRES = {
    ACCION_QUIETO: "quieto",
    ACCION_ARR: "arriba",
    ACCION_ABA: "abajo",
    ACCION_IZQ: "izq",
    ACCION_DER: "der",
    ACCION_ARR_IZQ: "arr-izq",
    ACCION_ARR_DER: "arr-der",
    ACCION_ABA_IZQ: "aba-izq",
    ACCION_ABA_DER: "aba-der",
}

# Colores de cada pelota y del perseguidor
COLOR_PELOTA = [(175, 110, 255), (255, 150, 60)]
COLOR_PERSEGUIDOR = (235, 70, 70)
COLOR_CONTORNO = (15, 15, 25)

# Qué tan cerca (en px base) debe pasar una pelota para considerarse peligrosa
PELIGRO_ALTO = 45     # prácticamente choca
PELIGRO_MEDIO = 90

LARGO_ESTELA = 12


def dirs_a_accion(dx: int, dy: int) -> int:
    return {
        (0, 0): ACCION_QUIETO,
        (0, -1): ACCION_ARR,
        (0, 1): ACCION_ABA,
        (-1, 0): ACCION_IZQ,
        (1, 0): ACCION_DER,
        (-1, -1): ACCION_ARR_IZQ,
        (1, -1): ACCION_ARR_DER,
        (-1, 1): ACCION_ABA_IZQ,
        (1, 1): ACCION_ABA_DER,
    }.get((dx, dy), ACCION_QUIETO)


def accion_a_dirs(accion: int) -> Tuple[int, int]:
    return {
        ACCION_QUIETO: (0, 0),
        ACCION_ARR: (0, -1),
        ACCION_ABA: (0, 1),
        ACCION_IZQ: (-1, 0),
        ACCION_DER: (1, 0),
        ACCION_ARR_IZQ: (-1, -1),
        ACCION_ARR_DER: (1, -1),
        ACCION_ABA_IZQ: (-1, 1),
        ACCION_ABA_DER: (1, 1),
    }.get(accion, (0, 0))


def tamano_ventana() -> Tuple[int, int]:
    pygame.display.init()
    info = pygame.display.Info()
    sw = info.current_w or BASE_W
    sh = info.current_h or BASE_H
    w = min(max(BASE_W, int(sw * WINDOW_FRACTION)), max(640, sw - 40))
    h = min(max(BASE_H, int(sh * WINDOW_FRACTION)), max(480, sh - 80))
    return w, h


@dataclass
class Sample:
    ball1_dx: float
    ball1_dy: float
    ball1_vx: float
    ball1_vy: float
    ball2_dx: float
    ball2_dy: float
    ball2_vx: float
    ball2_vy: float
    chase_dx: float
    chase_dy: float
    player_x: float
    player_y: float
    move_dx: int
    move_dy: int
    accion: int
    # Columnas agregadas (al final, el formato original no cambia):
    ancho: int = 0        # tamaño de la ventana, para predecir rebotes
    alto: int = 0
    escala: float = 1.0   # para normalizar distancias
    id_vida: int = 0      # para separar entrenamiento/prueba por bloques
    frame: int = 0
    choque: int = 0       # 1 en el último frame de una vida que terminó en choque


FEATURE_NAMES = [
    "ball1_dx",
    "ball1_dy",
    "ball1_vx",
    "ball1_vy",
    "ball2_dx",
    "ball2_dy",
    "ball2_vx",
    "ball2_vy",
    "chase_dx",
    "chase_dy",
    "player_x",
    "player_y",
    "move_dx",
    "move_dy",
    "accion",
    "ancho",
    "alto",
    "escala",
    "id_vida",
    "frame",
    "choque",
]


@dataclass
class Pelota:
    x: float                     # esquina superior izquierda (flotante: trayectoria exacta)
    y: float
    vx: float
    vy: float
    tam: int
    rect: pygame.Rect = None
    estela: Deque[Tuple[int, int]] = field(default_factory=lambda: deque(maxlen=LARGO_ESTELA))

    def __post_init__(self):
        self.rect = pygame.Rect(round(self.x), round(self.y), self.tam, self.tam)

    @property
    def centro(self) -> Tuple[float, float]:
        return self.x + self.tam / 2, self.y + self.tam / 2


@dataclass
class Perseguidor:
    x: float
    y: float
    radio: float
    velocidad: float

    def hitbox(self) -> pygame.Rect:
        r = int(self.radio)
        return pygame.Rect(int(self.x) - r, int(self.y) - r, r * 2, r * 2)


class Juego:
    def __init__(self) -> None:
        pygame.init()
        self.w, self.h = tamano_ventana()
        self._ventana = (self.w, self.h)
        self.pantalla = pygame.display.set_mode(self._ventana)
        pygame.display.set_caption(f"Esquivar pelotas - {ModeloIA.NOMBRE}")
        self._fullscreen = False

        self.BLANCO = (255, 255, 255)
        self.NEGRO = (0, 0, 0)
        self.GRIS = (200, 200, 200)
        self.AMARILLO = (255, 220, 120)
        self.VERDE = (110, 230, 140)
        self.ROJO = (255, 90, 90)
        self.CIAN = (90, 230, 230)

        self.scale = max(1.0, min(self.w / BASE_W, self.h / BASE_H) * 1.15)
        self.speed = max(3, int(6 * self.scale))
        self.player_size = (int(36 * self.scale), int(52 * self.scale))
        self.ball_size = (int(TAM_PELOTA_BASE * self.scale), int(TAM_PELOTA_BASE * self.scale))

        self.fuente = pygame.font.SysFont("Arial", int(24 * self.scale))
        self.fuente_chica = pygame.font.SysFont("Arial", int(18 * self.scale))
        self.fuente_mini = pygame.font.SysFont("Arial", int(14 * self.scale))
        self._cargar_assets()
        self._cargar_sonidos()

        self.corriendo = True
        self.modo_auto = False
        self.datos: List[dict] = []
        self.colisiones = 0
        self.frames_vivos = 0
        self.frame_i = 0
        self.frame_tick = 0
        self.id_vida = 0
        self.mejor_vida = 0
        self.vidas_auto: List[int] = []     # frames que duró cada vida en modo auto
        self.vidas_manual: List[int] = []

        # Modelo (árbol o red, según el proyecto)
        self.modelo = ModeloIA()
        self.modelo_entrenado = False
        self.mensaje = ""
        ok, msg = self.modelo.cargar()
        self.modelo_entrenado = ok
        self.mensaje = msg

        self.entrenando = False
        self.resultado_entrenamiento: Optional[Tuple[bool, str]] = None

        # Suavizado de la decisión automática (evita que tiemble entre direcciones)
        self.suavizado = 0.5
        self.probs_suaves = {a: 0.0 for a in ACCION_NOMBRES}
        self.ultimas_probs = None
        self.ultimo_vector = None
        self.ultima_accion = ACCION_QUIETO

        # Visualización
        self.mostrar_trayectorias = True
        self.mostrar_hitbox = False
        self.mirando_izq = False

        self.jugador = pygame.Rect(0, 0, *self.player_size)
        self.pelotas: List[Pelota] = []
        self.perseguidor: Optional[Perseguidor] = None
        self._reset()

    # ==========================
    # RECURSOS
    # ==========================

    def _cargar_assets(self) -> None:
        def load(path: str, size: Optional[Tuple[int, int]], color=(180, 180, 180)) -> pygame.Surface:
            try:
                img = pygame.image.load(path).convert_alpha()
                return pygame.transform.smoothscale(img, size) if size else img
            except Exception:
                s = pygame.Surface(size or (64, 64), pygame.SRCALPHA)
                s.fill((*color, 255))
                return s

        base = os.path.dirname(os.path.abspath(__file__))
        sp = os.path.join(base, "assets", "sprites")
        gm = os.path.join(base, "assets", "game")

        self.frames = [
            load(os.path.join(sp, f"mono_frame_{i}.png"), self.player_size) for i in (1, 2, 3, 4)
        ]
        self.frames_izq = [pygame.transform.flip(f, True, False) for f in self.frames]

        self.ball_img = load(os.path.join(sp, "purple_ball.png"), self.ball_size, (160, 100, 255))
        self.ball_img2 = self.ball_img.copy()
        self.ball_img2.fill((255, 120, 40, 80), special_flags=pygame.BLEND_RGBA_ADD)

        diametro = int(2 * 28 * self.scale)
        self.ufo_img = load(os.path.join(gm, "ufo.png"), (int(diametro * 1.35), int(diametro * 0.82)), COLOR_PERSEGUIDOR)

        menu = load(os.path.join(gm, "menu.png"), None, (60, 40, 90))
        factor = 1.5 * self.scale
        self.menu_img = pygame.transform.smoothscale(
            menu, (int(menu.get_width() * factor), int(menu.get_height() * factor))
        )

        self._ruta_fondo = os.path.join(gm, "fondo2.png")
        self._fondo_original = load(self._ruta_fondo, None, (30, 35, 50))
        self._preparar_fondo()

    def _preparar_fondo(self) -> None:
        """Escala el fondo y lo oscurece un poco para que resalten las trayectorias."""
        self.fondo = pygame.transform.smoothscale(self._fondo_original, (self.w, self.h))
        velo = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        velo.fill((8, 10, 24, 120))
        self.fondo.blit(velo, (0, 0))

    def _cargar_sonidos(self) -> None:
        self.sonido_on = True
        self.sonidos = {}
        try:
            pygame.mixer.init()
            base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "audio")
            for nombre, archivo, volumen in (("golpe", "game_over.wav", 0.45), ("inicio", "jump.mp3", 0.5)):
                s = pygame.mixer.Sound(os.path.join(base, archivo))
                s.set_volume(volumen)
                self.sonidos[nombre] = s
        except Exception:
            self.sonidos = {}   # sin tarjeta de audio o sin archivos: el juego sigue sin sonido

    def _sonar(self, nombre: str) -> None:
        if self.sonido_on and nombre in self.sonidos:
            self.sonidos[nombre].play()

    # ==========================
    # REINICIO
    # ==========================

    def _reset(self) -> None:
        self.jugador.center = (self.w // 2, self.h // 2)
        self.frames_vivos = 0
        self.id_vida += 1
        self.probs_suaves = {a: 0.0 for a in ACCION_NOMBRES}
        self.pelotas.clear()
        tam = self.ball_size[0]
        for i in range(N_PELOTAS):
            side = -1 if i % 2 == 0 else 1
            x = int(self.w * 0.1) if side < 0 else int(self.w * 0.9)
            y = random.randint(40, self.h - 40 - tam)
            vx = random.uniform(3.5, 7.5) * self.scale * side
            vy = random.uniform(-5.0, 5.0) * self.scale
            if abs(vy) < 1.5 * self.scale:
                vy = 2.5 * self.scale * (1 if i % 2 == 0 else -1)
            self.pelotas.append(Pelota(float(x), float(y), vx, vy, tam))

        ang = random.uniform(0, math.tau)
        dist = min(self.w, self.h) * 0.35
        self.perseguidor = Perseguidor(
            x=self.w / 2 + math.cos(ang) * dist,
            y=self.h / 2 + math.sin(ang) * dist,
            radio=28 * self.scale,
            velocidad=2.8 * self.scale,
        )

    # ==========================
    # MOVIMIENTO
    # ==========================

    def _dir_teclado(self, keys) -> Tuple[int, int]:
        dx = dy = 0
        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            dx -= 1
        if keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            dx += 1
        if keys[pygame.K_UP] or keys[pygame.K_w]:
            dy -= 1
        if keys[pygame.K_DOWN] or keys[pygame.K_s]:
            dy += 1
        return max(-1, min(1, dx)), max(-1, min(1, dy))

    def _mover_jugador(self, dx: int, dy: int) -> None:
        self.jugador.x += dx * self.speed
        self.jugador.y += dy * self.speed
        self.jugador.clamp_ip(self.pantalla.get_rect())
        if dx:
            self.mirando_izq = dx < 0

    def _mover_pelotas(self) -> None:
        for p in self.pelotas:
            # Misma física que usa la predicción de trayectorias
            p.x, p.y, p.vx, p.vy, _ = paso_pelota(p.x, p.y, p.vx, p.vy, self.w, self.h, p.tam)
            p.rect.x = round(p.x)
            p.rect.y = round(p.y)
            p.estela.append(p.rect.center)

    def _mover_perseguidor(self) -> None:
        assert self.perseguidor is not None
        dx = self.jugador.centerx - self.perseguidor.x
        dy = self.jugador.centery - self.perseguidor.y
        dist = math.hypot(dx, dy) or 1.0
        self.perseguidor.x += self.perseguidor.velocidad * dx / dist
        self.perseguidor.y += self.perseguidor.velocidad * dy / dist
        r = self.perseguidor.radio
        self.perseguidor.x = max(r, min(self.w - r, self.perseguidor.x))
        self.perseguidor.y = max(r, min(self.h - r, self.perseguidor.y))

    def _colision(self) -> bool:
        assert self.perseguidor is not None
        if self.jugador.colliderect(self.perseguidor.hitbox()):
            return True
        return any(self.jugador.colliderect(p.rect) for p in self.pelotas)

    # ==========================
    # DATOS
    # ==========================

    def _feat_pelota(self, p: Pelota) -> Tuple[float, float, float, float]:
        cx, cy = p.centro
        return (
            float(cx - self.jugador.centerx),
            float(cy - self.jugador.centery),
            float(p.vx),
            float(p.vy),
        )

    def construir_sample(self, move_dx: int, move_dy: int) -> Sample:
        assert self.perseguidor is not None
        f: List[float] = []
        for i in range(2):
            if i < len(self.pelotas):
                f.extend(self._feat_pelota(self.pelotas[i]))
            else:
                f.extend([0.0, 0.0, 0.0, 0.0])
        return Sample(
            ball1_dx=f[0],
            ball1_dy=f[1],
            ball1_vx=f[2],
            ball1_vy=f[3],
            ball2_dx=f[4],
            ball2_dy=f[5],
            ball2_vx=f[6],
            ball2_vy=f[7],
            chase_dx=float(self.perseguidor.x - self.jugador.centerx),
            chase_dy=float(self.perseguidor.y - self.jugador.centery),
            player_x=float(self.jugador.centerx),
            player_y=float(self.jugador.centery),
            move_dx=int(move_dx),
            move_dy=int(move_dy),
            accion=dirs_a_accion(move_dx, move_dy),
            ancho=self.w,
            alto=self.h,
            escala=round(self.scale, 4),
            id_vida=self.id_vida,
            frame=self.frames_vivos,
        )

    def registrar(self, move_dx: int, move_dy: int) -> None:
        self.datos.append(asdict(self.construir_sample(move_dx, move_dy)))

    def exportar_csv(self) -> str:
        if not self.datos:
            return "No hay datos."
        ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), CSV_NAME)
        with open(ruta, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FEATURE_NAMES)
            w.writeheader()
            for s in self.datos:
                w.writerow(s)
        return f"Guardado {CSV_NAME} ({len(self.datos)} filas)."

    def cargar_csv(self) -> str:
        ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), CSV_NAME)
        if not os.path.exists(ruta):
            return f"No existe {CSV_NAME}. Exporta primero con C."
        with open(ruta, newline="", encoding="utf-8") as f:
            lector = csv.DictReader(f)
            opcionales = {"choque"}
            faltan = [c for c in FEATURE_NAMES if c not in (lector.fieldnames or []) and c not in opcionales]
            if faltan:
                return f"Al CSV le faltan columnas: {', '.join(faltan)}"
            # Los id de vida del archivo se desplazan para no mezclarse con los actuales
            base_id = self.id_vida + 1
            mayor = 0
            nuevos = 0
            for fila in lector:
                registro = {c: float(fila.get(c) or 0) for c in FEATURE_NAMES}
                for c in ("move_dx", "move_dy", "accion", "ancho", "alto", "id_vida", "frame", "choque"):
                    registro[c] = int(registro[c])
                registro["id_vida"] += base_id
                mayor = max(mayor, registro["id_vida"])
                self.datos.append(registro)
                nuevos += 1
            self.id_vida = max(self.id_vida, mayor)
        return f"{nuevos} filas cargadas desde {CSV_NAME}."

    # ==========================
    # MODELO
    # ==========================

    def entrenar_modelo(self) -> str:
        """Entrena en un hilo aparte para que la ventana no se congele."""
        if self.entrenando:
            return "Ya se está entrenando..."
        copia = list(self.datos)
        self.entrenando = True

        def tarea():
            try:
                resultado = self.modelo.entrenar(copia)
            except Exception as e:
                resultado = (False, f"Error al entrenar: {e}")
            self.resultado_entrenamiento = resultado
            self.entrenando = False

        threading.Thread(target=tarea, daemon=True).start()
        return f"Entrenando con {len(copia)} frames (buscando los mejores parámetros)..."

    def _revisar_entrenamiento(self) -> None:
        if self.resultado_entrenamiento is not None:
            ok, msg = self.resultado_entrenamiento
            self.resultado_entrenamiento = None
            if ok:
                self.modelo_entrenado = True
            self.mensaje = msg

    def _consultar_modelo(self) -> None:
        """Calcula las probabilidades del modelo para la situación actual."""
        if not self.modelo_entrenado or self.entrenando:
            self.ultimas_probs = None
            self.ultimo_vector = None
            return
        self.ultimo_vector = caracteristicas(asdict(self.construir_sample(0, 0)))
        self.ultimas_probs = self.modelo.probabilidades(self.ultimo_vector)

    def decision_auto(self) -> Tuple[int, int]:
        """Regresa (dx, dy) usando el modelo entrenado."""
        if not self.modelo_entrenado or self.entrenando:
            return 0, 0

        self._consultar_modelo()

        # Promedio móvil de las probabilidades: la decisión cambia solo
        # cuando el modelo "insiste", así el personaje no tiembla.
        a = self.suavizado
        for accion, p in self.ultimas_probs.items():
            self.probs_suaves[accion] = a * self.probs_suaves[accion] + (1 - a) * p

        self.ultima_accion = max(self.probs_suaves, key=self.probs_suaves.get)
        return accion_a_dirs(self.ultima_accion)

    # ==========================
    # MENÚ
    # ==========================

    def _rect_menu_img(self) -> pygame.Rect:
        r = self.menu_img.get_rect()
        r.midright = (self.w - int(70 * self.scale), self.h // 2)
        return r

    def _dibujar_menu(self, msg: str = "") -> None:
        self.pantalla.blit(self.fondo, (0, 0))
        velo = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        velo.fill((0, 0, 0, 120))
        self.pantalla.blit(velo, (0, 0))

        titulo = self.fuente.render(f"MENÚ — Esquivar  ({ModeloIA.NOMBRE})", True, self.BLANCO)
        self.pantalla.blit(titulo, (self.w // 2 - titulo.get_width() // 2, int(40 * self.scale)))

        # Imagen del menú: clic arriba = manual, clic abajo = auto
        self.pantalla.blit(self.menu_img, self._rect_menu_img())

        lineas = [
            "M — Manual (juegas tú y se guardan datos)",
            "A — Auto (juega la IA)",
            "T — Entrenar modelo",
            "C — Exportar CSV        L — Cargar CSV",
            "G — Generar gráficas",
            "R — Borrar datos",
            "F — Pantalla completa   N — Sonido on/off",
            "Q — Salir",
            "",
            "En juego: flechas/WASD, ESC = menú,",
            "V = trayectorias, H = hitbox",
        ]
        x0 = int(60 * self.scale)
        y = int(110 * self.scale)
        for op in lineas:
            self.pantalla.blit(self.fuente_chica.render(op, True, self.BLANCO), (x0, y))
            y += self.fuente_chica.get_linesize() + 4

        y += 10
        estado = [
            (f"Datos: {len(self.datos)} frames", self.GRIS),
            (f"Golpes totales: {self.colisiones}", self.GRIS),
            (f"Sonido: {'sí' if self.sonido_on else 'no'}", self.GRIS),
        ]
        if self.entrenando:
            puntos = "." * (1 + (pygame.time.get_ticks() // 400) % 3)
            estado.append((f"Entrenando{puntos}", self.AMARILLO))
        elif self.modelo_entrenado:
            m = self.modelo.metricas
            estado.append((
                f"Modelo listo — acierto en peligro {m.get('dir_cercana_en_peligro', 0):.0%}, "
                f"general {m['direccion_cercana']:.0%}",
                self.VERDE,
            ))
        else:
            estado.append(("Modelo sin entrenar", self.GRIS))

        if self.vidas_auto:
            prom = sum(self.vidas_auto) / len(self.vidas_auto) / FPS
            estado.append((f"IA: {prom:.1f} s por vida en promedio ({len(self.vidas_auto)} vidas)", self.CIAN))
        if self.vidas_manual:
            prom = sum(self.vidas_manual) / len(self.vidas_manual) / FPS
            estado.append((f"Tú: {prom:.1f} s por vida en promedio ({len(self.vidas_manual)} vidas)", self.CIAN))

        for texto, color in estado:
            self.pantalla.blit(self.fuente_chica.render(texto, True, color), (x0, y))
            y += self.fuente_chica.get_linesize() + 2

        if msg:
            self.pantalla.blit(self.fuente_chica.render(msg, True, self.AMARILLO), (x0, y + 10))
        pygame.display.flip()

    def _empezar(self, auto: bool) -> Optional[str]:
        if auto and self.entrenando:
            return "Espera a que termine el entrenamiento."
        if auto and not self.modelo_entrenado:
            return "Primero entrena el modelo (T)."
        self.modo_auto = auto
        self._reset()
        self._sonar("inicio")
        return None

    def mostrar_menu(self) -> None:
        msg = self.mensaje
        reloj = pygame.time.Clock()
        esperando = True
        while esperando and self.corriendo:
            self._revisar_entrenamiento()
            if self.mensaje != msg and self.mensaje:
                msg = self.mensaje
            self._dibujar_menu(msg)
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.corriendo = False
                    esperando = False
                elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                    r = self._rect_menu_img()
                    if r.collidepoint(e.pos):
                        auto = e.pos[1] > r.centery
                        error = self._empezar(auto)
                        if error:
                            msg = error
                        else:
                            esperando = False
                elif e.type == pygame.KEYDOWN:
                    if e.key == pygame.K_m:
                        self._empezar(False)
                        esperando = False
                    elif e.key == pygame.K_a:
                        error = self._empezar(True)
                        if error:
                            msg = error
                        else:
                            esperando = False
                    elif e.key == pygame.K_t:
                        msg = self.entrenar_modelo()
                        self.mensaje = msg
                    elif e.key == pygame.K_c:
                        msg = self.exportar_csv()
                    elif e.key == pygame.K_l:
                        msg = self.cargar_csv()
                    elif e.key == pygame.K_g:
                        msg = "Espera a que termine el entrenamiento." if self.entrenando else self.modelo.generar_graficas()[1]
                    elif e.key == pygame.K_r:
                        self.datos.clear()
                        msg = "Datos borrados (el modelo entrenado se conserva)."
                    elif e.key == pygame.K_n:
                        self.sonido_on = not self.sonido_on
                    elif e.key == pygame.K_f:
                        self._toggle_fs()
                    elif e.key == pygame.K_q:
                        self.corriendo = False
                        esperando = False
            reloj.tick(30)
        self.mensaje = ""

    def _toggle_fs(self) -> None:
        self._fullscreen = not self._fullscreen
        if self._fullscreen:
            info = pygame.display.Info()
            self.pantalla = pygame.display.set_mode(
                (info.current_w, info.current_h), pygame.FULLSCREEN
            )
        else:
            self.pantalla = pygame.display.set_mode(self._ventana)
        self.w, self.h = self.pantalla.get_size()
        self._preparar_fondo()
        self._reset()

    # ==========================
    # DIBUJO: utilidades
    # ==========================

    def _texto(self, texto, pos, color=None, fuente=None, contorno=True) -> None:
        fuente = fuente or self.fuente_chica
        color = color or self.BLANCO
        if contorno:
            sombra = fuente.render(texto, True, COLOR_CONTORNO)
            self.pantalla.blit(sombra, (pos[0] + 2, pos[1] + 2))
        self.pantalla.blit(fuente.render(texto, True, color), pos)

    def _linea(self, color, a, b, ancho=2) -> None:
        """Línea con contorno oscuro: se ve sobre cualquier fondo."""
        pygame.draw.line(self.pantalla, COLOR_CONTORNO, a, b, ancho + 3)
        pygame.draw.line(self.pantalla, color, a, b, ancho)

    def _flecha(self, color, origen, destino, ancho=3) -> None:
        self._linea(color, origen, destino, ancho)
        ang = math.atan2(destino[1] - origen[1], destino[0] - origen[0])
        largo = 10 * self.scale
        puntas = [
            (destino[0] - largo * math.cos(ang - 0.5), destino[1] - largo * math.sin(ang - 0.5)),
            (destino[0] - largo * math.cos(ang + 0.5), destino[1] - largo * math.sin(ang + 0.5)),
        ]
        pygame.draw.polygon(self.pantalla, COLOR_CONTORNO, [destino] + puntas, 0)
        pygame.draw.polygon(self.pantalla, color, [destino] + puntas, 0)

    def _color_peligro(self, dmin_base: float, color_base):
        if dmin_base < PELIGRO_ALTO:
            return self.ROJO
        if dmin_base < PELIGRO_MEDIO:
            return self.AMARILLO
        return color_base

    # ==========================
    # DIBUJO: trayectorias
    # ==========================

    def _dibujar_trayectorias(self) -> None:
        """Ruta futura de cada pelota (con rebotes) y el punto donde más se acerca."""
        px, py = self.jugador.center
        for i, p in enumerate(self.pelotas):
            centros, rebotes = predecir_trayectoria(p.x, p.y, p.vx, p.vy, self.w, self.h, p.tam)
            dmin, tmin, punto = mayor_acercamiento(centros, px, py)
            color = self._color_peligro(dmin / self.scale, COLOR_PELOTA[i])

            # Ruta: segmentos cada vez más delgados hacia el futuro
            anterior = p.centro
            for k in range(2, len(centros), 3):
                actual = centros[k]
                grosor = max(1, int((3 - 2 * k / HORIZONTE) * self.scale))
                self._linea(color, anterior, actual, grosor)
                anterior = actual

            # Rebotes
            for rx, ry in rebotes:
                r = int(6 * self.scale)
                pygame.draw.circle(self.pantalla, COLOR_CONTORNO, (int(rx), int(ry)), r + 2)
                pygame.draw.circle(self.pantalla, self.BLANCO, (int(rx), int(ry)), r, 2)

            # Punto de mayor acercamiento (si es peligroso)
            if dmin / self.scale < PELIGRO_MEDIO:
                q = (int(punto[0]), int(punto[1]))
                pygame.draw.circle(self.pantalla, COLOR_CONTORNO, q, int(p.tam * 0.75) + 2, 4)
                pygame.draw.circle(self.pantalla, color, q, int(p.tam * 0.75), 2)
                self._linea(color, q, (px, py), 1)
                self._texto(f"{tmin / FPS:.1f}s", (q[0] + p.tam, q[1] - p.tam), color, self.fuente_mini)

        # Perseguidor: hacia dónde va
        if self.perseguidor is not None:
            c = (self.perseguidor.x, self.perseguidor.y)
            dx, dy = px - c[0], py - c[1]
            d = math.hypot(dx, dy) or 1.0
            largo = min(d, 70 * self.scale)
            self._flecha(COLOR_PERSEGUIDOR, c, (c[0] + dx / d * largo, c[1] + dy / d * largo), 2)

    def _dibujar_estelas(self) -> None:
        for i, p in enumerate(self.pelotas):
            n = len(p.estela)
            for k, punto in enumerate(p.estela):
                t = (k + 1) / (n + 1)
                pygame.draw.circle(self.pantalla, COLOR_PELOTA[i], punto, max(1, int(p.tam * 0.35 * t)))

    # ==========================
    # DIBUJO: escena
    # ==========================

    def _dibujar(self) -> None:
        self.pantalla.blit(self.fondo, (0, 0))
        pygame.draw.line(
            self.pantalla, (255, 255, 255), (self.w // 2, self.h // 2 - 10), (self.w // 2, self.h // 2 + 10), 1
        )
        pygame.draw.line(
            self.pantalla, (255, 255, 255), (self.w // 2 - 10, self.h // 2), (self.w // 2 + 10, self.h // 2), 1
        )

        if self.mostrar_trayectorias:
            self._dibujar_trayectorias()
        self._dibujar_estelas()

        # Jugador (animado solo cuando se mueve)
        cuadros = self.frames_izq if self.mirando_izq else self.frames
        self.pantalla.blit(cuadros[self.frame_i], self.jugador.topleft)

        # Pelotas + flecha de velocidad
        for i, p in enumerate(self.pelotas):
            self.pantalla.blit(self.ball_img if i % 2 == 0 else self.ball_img2, p.rect.topleft)
            pygame.draw.circle(self.pantalla, COLOR_PELOTA[i], p.rect.center, p.tam // 2 + 3, 2)
            if self.mostrar_trayectorias:
                c = p.rect.center
                self._flecha(COLOR_PELOTA[i], c, (c[0] + p.vx * 5, c[1] + p.vy * 5), 2)

        # Perseguidor (ovni) con su zona de choque
        assert self.perseguidor is not None
        pc = (int(self.perseguidor.x), int(self.perseguidor.y))
        r = int(self.perseguidor.radio)
        pygame.draw.circle(self.pantalla, COLOR_PERSEGUIDOR, pc, r, 2)
        ufo = self.ufo_img.get_rect(center=pc)
        self.pantalla.blit(self.ufo_img, ufo)

        if self.mostrar_hitbox:
            pygame.draw.rect(self.pantalla, self.VERDE, self.jugador, 1)
            for p in self.pelotas:
                pygame.draw.rect(self.pantalla, self.ROJO, p.rect, 1)
            pygame.draw.rect(self.pantalla, self.ROJO, self.perseguidor.hitbox(), 1)

        self._dibujar_hud()
        self._dibujar_panel_ia()

    def _dibujar_hud(self) -> None:
        modo = "AUTO" if self.modo_auto else "MANUAL"
        segundos = self.frames_vivos / FPS
        lineas = [
            (f"[{modo}]  datos: {len(self.datos)}   golpes: {self.colisiones}", self.AMARILLO),
            (f"Vida actual: {segundos:.1f} s   mejor: {self.mejor_vida / FPS:.1f} s", self.BLANCO),
        ]
        vidas = self.vidas_auto if self.modo_auto else self.vidas_manual
        if vidas:
            lineas.append((f"Promedio por vida: {sum(vidas) / len(vidas) / FPS:.1f} s ({len(vidas)} vidas)", self.CIAN))
        if self.entrenando:
            lineas.append(("Entrenando en segundo plano...", self.AMARILLO))
        y = 8
        for texto, color in lineas:
            self._texto(texto, (10, y), color)
            y += self.fuente_chica.get_linesize()

        ayuda = "ESC menú   V trayectorias   H hitbox   F pantalla completa"
        self._texto(ayuda, (10, self.h - self.fuente_mini.get_linesize() - 6), self.GRIS, self.fuente_mini)

    def _dibujar_panel_ia(self) -> None:
        """Brújula 3x3 con la probabilidad de cada dirección + datos del modelo."""
        if not self.modelo_entrenado and not self.modo_auto:
            return

        celda = int(38 * self.scale)
        ancho = int(330 * self.scale)
        x0 = self.w - ancho - 10
        y0 = 10
        info = self.modelo.info_panel(self.ultimo_vector) if self.modelo_entrenado and not self.entrenando else []
        alto = int(60 * self.scale) + 3 * celda + len(info) * self.fuente_mini.get_linesize() + 10

        panel = pygame.Surface((ancho, alto), pygame.SRCALPHA)
        panel.fill((12, 14, 30, 205))
        self.pantalla.blit(panel, (x0, y0))
        pygame.draw.rect(self.pantalla, (170, 110, 255), (x0, y0, ancho, alto), 2, border_radius=8)

        titulo = ModeloIA.NOMBRE + ("" if self.modo_auto else "  (sugerencia)")
        self._texto(titulo, (x0 + 10, y0 + 6), (210, 175, 255), self.fuente_chica, False)

        probs = self.probs_suaves if self.modo_auto else (self.ultimas_probs or {})
        elegida = self.ultima_accion if self.modo_auto else max(probs, key=probs.get) if probs else None
        tu_accion = None if self.modo_auto else dirs_a_accion(*self._dir_teclado(pygame.key.get_pressed()))

        gx = x0 + 12
        gy = y0 + int(34 * self.scale)
        for accion in ACCION_NOMBRES:
            dx, dy = accion_a_dirs(accion)
            rx = gx + (dx + 1) * celda
            ry = gy + (dy + 1) * celda
            p = probs.get(accion, 0.0)
            fondo = tuple(int(30 + (c - 30) * p) for c in (170, 110, 255))
            pygame.draw.rect(self.pantalla, fondo, (rx, ry, celda - 3, celda - 3), border_radius=5)
            centro = (rx + (celda - 3) // 2, ry + (celda - 3) // 2)
            if accion == ACCION_QUIETO:
                pygame.draw.circle(self.pantalla, self.BLANCO, centro, 4)
            else:
                fin = (centro[0] + dx * celda * 0.3, centro[1] + dy * celda * 0.3)
                pygame.draw.line(self.pantalla, self.BLANCO, centro, fin, 2)
            if accion == elegida:
                pygame.draw.rect(self.pantalla, self.AMARILLO, (rx, ry, celda - 3, celda - 3), 3, border_radius=5)
            if accion == tu_accion:
                pygame.draw.rect(self.pantalla, self.CIAN, (rx + 4, ry + 4, celda - 11, celda - 11), 2, border_radius=4)
            self._texto(f"{p:.0%}", (rx + 3, ry + celda - 3 - self.fuente_mini.get_linesize()), self.BLANCO,
                        self.fuente_mini, False)

        # Leyenda junto a la brújula
        lx = gx + 3 * celda + 12
        self._texto("amarillo = IA", (lx, gy), self.AMARILLO, self.fuente_mini, False)
        if not self.modo_auto:
            self._texto("cian = tú", (lx, gy + self.fuente_mini.get_linesize()), self.CIAN, self.fuente_mini, False)
        if elegida is not None and probs:
            self._texto(f"IA: {ACCION_NOMBRES[elegida]}", (lx, gy + 2 * self.fuente_mini.get_linesize() + 4),
                        self.BLANCO, self.fuente_chica, False)

        y = gy + 3 * celda + 6
        for linea in info:
            self._texto(linea, (x0 + 12, y), self.BLANCO, self.fuente_mini, False)
            y += self.fuente_mini.get_linesize()

    # ==========================
    # LOOP
    # ==========================

    def _terminar_vida(self) -> None:
        # Marcar el choque: al entrenar se descartan los frames previos (fueron un error)
        if not self.modo_auto and self.datos and self.datos[-1]["id_vida"] == self.id_vida:
            self.datos[-1]["choque"] = 1
        self.colisiones += 1
        (self.vidas_auto if self.modo_auto else self.vidas_manual).append(self.frames_vivos)
        self.mejor_vida = max(self.mejor_vida, self.frames_vivos)
        self._sonar("golpe")
        self._reset()

    def paso(self, keys=None) -> None:
        """Un frame de juego (sin dibujar)."""
        self._revisar_entrenamiento()

        if self.modo_auto:
            dx, dy = self.decision_auto()
        else:
            dx, dy = self._dir_teclado(keys if keys is not None else pygame.key.get_pressed())
            self.registrar(dx, dy)
            if self.frames_vivos % 3 == 0:
                self._consultar_modelo()   # para mostrar la sugerencia de la IA

        self._mover_jugador(dx, dy)
        self._mover_pelotas()
        self._mover_perseguidor()
        self.frames_vivos += 1

        if dx or dy:
            self.frame_tick += 1
            if self.frame_tick >= 6:
                self.frame_i = (self.frame_i + 1) % len(self.frames)
                self.frame_tick = 0

        if self._colision():
            self._terminar_vida()

    def jugar(self) -> None:
        reloj = pygame.time.Clock()
        while self.corriendo:
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.corriendo = False
                    return
                if e.type == pygame.KEYDOWN:
                    if e.key in (pygame.K_ESCAPE, pygame.K_p):
                        return
                    if e.key == pygame.K_q:
                        self.corriendo = False
                        return
                    if e.key == pygame.K_f:
                        self._toggle_fs()
                    if e.key == pygame.K_v:
                        self.mostrar_trayectorias = not self.mostrar_trayectorias
                    if e.key == pygame.K_h:
                        self.mostrar_hitbox = not self.mostrar_hitbox

            self.paso()
            self._dibujar()
            pygame.display.flip()
            reloj.tick(FPS)

    def loop(self) -> None:
        while self.corriendo:
            self.mostrar_menu()
            if self.corriendo:
                self.jugar()
        pygame.quit()


if __name__ == "__main__":
    Juego().loop()
