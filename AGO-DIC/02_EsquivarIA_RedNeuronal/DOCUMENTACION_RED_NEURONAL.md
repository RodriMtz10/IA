# Documentación: Esquivar IA con Red Neuronal

## 1. Descripción general

Juego en Python + Pygame basado en el cascarón del profesor (`juego_pygame_esquivar_centro.py`). El personaje se mueve en 8 direcciones y debe esquivar:

* **2 pelotas** que viajan en línea recta y rebotan en los bordes.
* **1 perseguidor** (el ovni) que siempre avanza hacia el jugador, más lento que él.

Primero juegas tú (modo manual) y en cada frame se guarda la situación y la dirección que elegiste. Con esos datos se entrena una **red neuronal multicapa** (`MLPClassifier`) que después juega sola (modo auto).

Es el mismo juego que el proyecto 01; solo cambia `modelo_ia.py`.

## 2. Qué se completó del cascarón

| Hueco del cascarón | Qué se hizo |
|---|---|
| `entrenar_modelo()` → `"TODO"` | Entrena la red en segundo plano (la ventana no se congela), con búsqueda automática de hiperparámetros |
| `decision_auto()` → `(0, 0)` | Calcula las características, consulta a la red y regresa `(dx, dy)` |
| `self.modelo = None` | `ModeloIA` en `modelo_ia.py`, que se guarda y se carga solo (`modelo_red.joblib`) |

Se conservaron los nombres de la clase `Juego` y sus métodos, las teclas del menú y las columnas del CSV.

## 3. Estructura

```text
02_EsquivarIA_RedNeuronal/
├── juego_pygame_esquivar_centro.py   # juego, menú, dibujo (archivo principal)
├── caracteristicas.py                # física de pelotas, predicción de trayectorias, características
├── entrenamiento.py                  # preparación de datos, separación por bloques, métricas
├── modelo_ia.py                      # red neuronal
├── assets/                           # sprites, fondos, menú y sonidos del profesor
├── requirements.txt
├── README.md
└── DOCUMENTACION_RED_NEURONAL.md
```

Se generan al usar el juego: `datos_esquivar.csv` (tecla C), `modelo_red.joblib` (al entrenar) y `graficas/` (tecla G).

## 4. Trayectorias de las pelotas

En el cascarón las pelotas se movían con `rect.x += int(vx)`. Eso trunca la velocidad y la ruta real no coincide con la velocidad. Ahora cada pelota guarda su posición en **flotantes** y se mueve con `paso_pelota()`. **La misma función** predice el futuro, así que la ruta dibujada, con rebotes incluidos, es exactamente la que seguirá la pelota.

En pantalla (tecla **V** para ocultar o mostrar):

| Elemento | Significado |
|---|---|
| Línea que se adelgaza | Ruta de los próximos 60 frames (1.3 s) |
| Círculo blanco | Punto donde va a rebotar |
| Color de la ruta | Morado/naranja = lejos; **amarillo** = pasará a menos de 90 px; **rojo** = va a chocar |
| Anillo + texto `0.8s` | Punto donde más se acercará a ti y en cuánto tiempo |
| Estela | Por dónde acaba de pasar |
| Flecha sobre la pelota | Dirección y rapidez actual |
| Flecha roja del ovni | Hacia dónde se mueve el perseguidor |

El fondo se oscurece un poco para que las líneas resalten. La tecla **H** muestra las hitbox reales.

## 5. Datos que se guardan (CSV)

Las 15 columnas originales del profesor más 6 al final (`ancho`, `alto`, `escala`, `id_vida`, `frame`, `choque`), que sirven para predecir rebotes, normalizar distancias, separar los datos por bloques y quitar los frames previos a un choque. `move_dx`, `move_dy` y `accion` son la **respuesta**, nunca una entrada.

El CSV es igual en los proyectos 01 y 02: puedes copiar `datos_esquivar.csv` de uno al otro (tecla **L**) y comparar ambos modelos con los mismos datos.

## 6. Características (entradas de la red)

`caracteristicas.py` convierte cada frame en 34 valores:

| Grupo | Características | Idea |
|---|---|---|
| Pelota más peligrosa (`p1_`) | `dx, dy, vx, vy, dist` | Dónde está y a qué velocidad |
| | `dmin` | Qué tan cerca **va a pasar** (con rebotes) |
| | `tmin` | **Cuándo** (0 = ya, 1 = en 1.3 s) |
| | `dx_min, dy_min` | **Por dónde** va a pasar respecto a ti |
| La otra pelota (`p2_`) | las mismas 9 | |
| Perseguidor | `per_dx, per_dy, per_dist` | Dónde está el ovni |
| Paredes | `pared_izq, pared_der, pared_arr, pared_aba` | Para no quedar acorralado |
| **Espacio libre** | `libre_quieto, libre_arriba, …, libre_aba_der` | Si me muevo 24 frames en esa dirección, ¿qué tan cerca me pasa lo más peligroso? Es lo que una persona "ve": hacia dónde hay hueco |

* **Ordenar por peligro**: `p1` es siempre la pelota que más cerca va a pasar.
* **Normalizar por escala**: las distancias se dividen entre la escala para que la red sirva en ventana y en pantalla completa.

## Por qué la IA se volvía más torpe mientras más jugabas

Se revisó el árbol que entrenaste (unos 6 750 frames). En los frames de prueba:

* En el **74 %** no había nada cerca: estabas **paseando**.
* Solo el **5 %** eran momentos de **peligro**, y ahí el árbol acertaba apenas el **18 %**.

El modelo gastaba su capacidad en aprender cómo paseas, que es casi aleatorio, y casi nada en cómo esquivas. Mientras más jugabas, más paseo se acumulaba, junto con los frames justo antes de cada choque, que son errores. Se corrigió en `entrenamiento.py`:

| Corrección | Qué hace |
|---|---|
| **Peso por peligro** | Cada frame pesa `1 + 8·e^(−amenaza/50)`: un frame con una pelota a punto de pegarte vale hasta 9 frames de paseo (`sample_weight`) |
| **Sin errores** | Al chocar se marca `choque = 1`; al entrenar se quitan los 20 frames (0.45 s) previos a cada choque |
| **Tiempo de reacción** | Presionas la tecla unos frames después de ver el peligro. Se prueban retrasos de 0 a 12 frames y se usa el que hace más predecible tu acción. Aparece en pantalla como "Reacción: 200 ms" |
| **Espacio libre** | 9 características nuevas: cuánto espacio hay en cada dirección. Así el modelo puede aprender *hacia dónde* te mueves cuando esquivas |
| **Mejor criterio** | Los hiperparámetros se eligen por "dirección cercana" ponderada por peligro, no por exactitud general |

Resultado con un jugador simulado que pasea, reacciona 178 ms tarde y se equivoca el 3 % de las veces (él aguanta 13.9 s por vida):

| Frames de entrenamiento | Antes | Después |
|---|---|---|
| 6 000 | 5.8 s | 7.6 s |
| 20 000 | 6.8 s | 14.0 s |

Ahora **más datos sí ayudan**. El retraso estimado fue 200 ms (el real era 178 ms) y, con un jugador sin retraso, estimó 0 ms.

> Aviso honesto: el jugador simulado decide mirando el espacio libre, igual que la característica nueva, así que esta prueba favorece al modelo. Con una persona la mejora debería notarse, pero menos.

## 7. Red neuronal

```text
34 entradas  ──►  StandardScaler  ──►  capa oculta ReLU  ──►  capa oculta ReLU  ──►  9 salidas softmax
(características)   (media 0, desv. 1)     (64 o 128)            (32 o 64)           (una por dirección)
```

* **StandardScaler**: las redes son sensibles a la escala; sin esto, una distancia de 300 px dominaría a `tmin` (entre 0 y 1).
* **ReLU** (`max(0, x)`): permite aprender relaciones no lineales, como "si la pelota viene por abajo **y** el ovni está a la izquierda, sube a la derecha".
* **Softmax**: convierte las 9 salidas en probabilidades. Son los números de la brújula en pantalla.
* **Adam**: optimizador que ajusta los pesos por retropropagación minimizando la pérdida *log-loss*.
* **Early stopping**: la red aparta un 10 % de los datos de entrenamiento y deja de entrenar cuando ya no mejora ahí. Evita memorizar.

### Búsqueda de hiperparámetros

`GridSearchCV` prueba 4 combinaciones con validación cruzada, entrena con los pesos por peligro (`red__sample_weight`) y se queda con la de mejor "dirección cercana ponderada por peligro":

```python
REJILLA = {
    "red__hidden_layer_sizes": [(64, 32), (128, 64)],
    "red__alpha": [1e-3, 1e-2],   # regularización L2
}
```

### Separación honesta de los datos

Dos frames seguidos son casi idénticos; separarlos al azar inflaría la precisión. Por eso los datos se agrupan en **bloques de 2 segundos de una misma vida** y se separan por bloque (`StratifiedGroupKFold`): 80 % para entrenar y 20 % para probar.

### Métricas

| Métrica | Qué mide |
|---|---|
| Exactitud | % de frames con la misma dirección que el jugador |
| Exactitud balanceada | Igual, pero cada dirección pesa lo mismo |
| F1 macro | Promedio del F1 de cada dirección |
| Dirección cercana | % donde la red eligió la misma dirección o una a 45° |
| **Acierto en peligro** | Dirección cercana, pero solo en frames donde algo va a pasar a menos de 60 px. **Es la que importa** |

Imitar a una persona frame por frame nunca da 100 %. La métrica que importa de verdad es **cuánto sobrevive la IA**, que se muestra en el juego y en el menú.

## 8. Modo auto

En cada frame `decision_auto()`:

1. Construye la muestra con `construir_sample()` (igual que en manual).
2. Calcula las 34 características.
3. Pide a la red la probabilidad de cada dirección.
4. **Suaviza** las probabilidades con un promedio móvil (`suavizado = 0.5`) para que no tiemble entre dos direcciones.
5. Regresa la dirección más probable.

No hay reglas escritas a mano: todo lo decide la red.

**Panel de la IA** (arriba a la derecha): una brújula 3×3 con la probabilidad de cada dirección. El recuadro amarillo es la elección de la IA. En modo manual, el cian eres tú y el amarillo es lo que habría hecho la red. Debajo se muestran la arquitectura, `alpha`, las épocas y las métricas.

## 9. Controles

**Menú** (también puedes hacer clic en la imagen: arriba = manual, abajo = auto)

```text
M  Manual (juegas tú; los datos se acumulan)
A  Auto (juega la IA)
T  Entrenar
C  Exportar CSV        L  Cargar CSV
G  Generar gráficas
R  Borrar datos
F  Pantalla completa   N  Sonido on/off
Q  Salir
```

**En juego**: flechas/WASD para moverse, ESC o P para el menú, V trayectorias, H hitbox, F pantalla completa.

> Cambio respecto al cascarón: **M ya no borra los datos**. Para borrar está la tecla **R**.

## 10. Gráficas (tecla G)

| Archivo | Qué muestra |
|---|---|
| `curva_aprendizaje.png` | Pérdida por época y exactitud de validación (early stopping) |
| `matriz_confusion.png` | Aciertos y confusiones entre las 9 direcciones |
| `importancia_caracteristicas.png` | Importancia por permutación: cuánto empeora la red si se revuelve cada característica |

## 11. Cómo ejecutar

```powershell
C:\venvs\ia\Scripts\Activate.ps1
cd AGO-DIC\02_EsquivarIA_RedNeuronal
python juego_pygame_esquivar_centro.py
```

1. **M** y juega 2–4 minutos (mínimo 1 000 frames ≈ 22 s).
2. **ESC** para volver al menú y **T** para entrenar (de 10 a 40 s según cuántos datos tengas). En la terminal sale el reporte completo, incluido tu tiempo de reacción estimado.
3. **A** para ver jugar a la IA.
4. **C** para guardar tus datos y **G** para las gráficas.

## 12. Prueba realizada

Se probó con un jugador automático que imita a una persona: mira 22 frames hacia adelante, reacciona tarde el 20 % de las veces y se equivoca al azar el 3 %. Con 6 000 frames de sus datos (versión final):

| Quién juega | Segundos por vida |
|---|---|
| Quedarse quieto | 1.5 |
| Moverse al azar | 1.4 |
| **IA (red neuronal)** | **20.0** |
| Jugador imitado | 7.7 |

La red elegida fue `34 → 128 → 64 → 9` con `alpha = 0.001`. Con tus propios datos los números van a cambiar: la red aprende **tu** estilo.

## 13. Recomendaciones para entrenar

* Juega de forma consistente. La red copia también los errores.
* No te quedes en las esquinas.
* Junta varios minutos de juego.
* Compara con el proyecto 01 usando el mismo CSV.
