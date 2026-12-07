# Documentación: Esquivar IA con Árbol de Decisión

## 1. Descripción general

Juego en Python + Pygame basado en el cascarón del profesor (`juego_pygame_esquivar_centro.py`). El personaje se mueve en 8 direcciones y debe esquivar:

* **2 pelotas** que viajan en línea recta y rebotan en los bordes.
* **1 perseguidor** (el ovni) que siempre avanza hacia el jugador, más lento que él.

Primero juegas tú (modo manual) y en cada frame se guarda la situación y la dirección que elegiste. Con esos datos se entrena un **árbol de decisión** (`DecisionTreeClassifier`) que después juega solo (modo auto).

## 2. Qué se completó del cascarón

| Hueco del cascarón | Qué se hizo |
|---|---|
| `entrenar_modelo()` → `"TODO"` | Entrena el árbol en segundo plano (la ventana no se congela), con búsqueda automática de hiperparámetros |
| `decision_auto()` → `(0, 0)` | Calcula las características, consulta al árbol y regresa `(dx, dy)` |
| `self.modelo = None` | `ModeloIA` en `modelo_ia.py`, que se guarda y se carga solo (`modelo_arbol.joblib`) |

Se conservaron los nombres de la clase `Juego` y sus métodos, las teclas del menú y las columnas del CSV.

## 3. Estructura

```text
01_EsquivarIA_ArbolDecision/
├── juego_pygame_esquivar_centro.py   # juego, menú, dibujo (archivo principal)
├── caracteristicas.py                # física de pelotas, predicción de trayectorias, características
├── entrenamiento.py                  # preparación de datos, separación por bloques, métricas
├── modelo_ia.py                      # árbol de decisión
├── assets/                           # sprites, fondos, menú y sonidos del profesor
├── requirements.txt
├── README.md
└── DOCUMENTACION_ARBOL_DECISION.md
```

Se generan al usar el juego: `datos_esquivar.csv` (tecla C), `modelo_arbol.joblib` (al entrenar) y `graficas/` (tecla G).

## 4. Trayectorias de las pelotas

En el cascarón las pelotas se movían con `rect.x += int(vx)`. Eso trunca la velocidad (7.9 avanza 7) y la ruta real no coincide con la velocidad. Ahora:

* Cada pelota guarda su posición en **flotantes** y se mueve con la función `paso_pelota()`.
* **La misma función** se usa para predecir el futuro, así que la ruta dibujada, con rebotes incluidos, es exactamente la que seguirá la pelota.

En pantalla (tecla **V** para ocultar o mostrar):

| Elemento | Significado |
|---|---|
| Línea que se adelgaza | Ruta de los próximos 60 frames (1.3 s) |
| Círculo blanco | Punto donde la pelota va a rebotar |
| Color de la ruta | Morado/naranja = lejos; **amarillo** = pasará a menos de 90 px; **rojo** = va a chocar |
| Anillo + texto `0.8s` | Punto donde más se acercará a ti y en cuánto tiempo |
| Estela | Por dónde acaba de pasar |
| Flecha sobre la pelota | Dirección y rapidez actual |
| Flecha roja del ovni | Hacia dónde se mueve el perseguidor |

El fondo se oscurece un poco para que las líneas resalten. La tecla **H** muestra las hitbox reales.

## 5. Datos que se guardan (CSV)

Las 15 columnas originales del profesor:

```text
ball1_dx, ball1_dy, ball1_vx, ball1_vy, ball2_dx, ball2_dy, ball2_vx, ball2_vy,
chase_dx, chase_dy, player_x, player_y, move_dx, move_dy, accion
```

Más 6 columnas al final, necesarias para la IA:

| Columna | Para qué |
|---|---|
| `ancho`, `alto` | Tamaño de la ventana, para predecir rebotes |
| `escala` | Para normalizar distancias (ventana o pantalla completa) |
| `id_vida`, `frame` | Para separar entrenamiento y prueba por bloques de juego |
| `choque` | 1 en el último frame de una vida que terminó en choque |

`move_dx`, `move_dy` y `accion` son la **respuesta**, nunca una entrada. Si se usaran como entrada, el modelo solo copiaría la respuesta.

## 6. Características (entradas del modelo)

En lugar de darle al árbol las columnas crudas, `caracteristicas.py` calcula 34 valores más útiles:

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

Dos decisiones importantes:

* **Ordenar por peligro**: `p1` es siempre la pelota que más cerca va a pasar. Así el árbol no tiene que aprender lo mismo dos veces (para la pelota 1 y para la 2).
* **Normalizar por escala**: todas las distancias se dividen entre la escala, para que el modelo sirva igual en ventana y en pantalla completa.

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

## 7. Árbol de decisión

Un árbol hace preguntas de sí/no sobre las características hasta llegar a una hoja con la dirección. Por ejemplo:

```text
¿libre_quieto <= 38?  (¿si me quedo quieto me pegan?)
├── Sí: ¿libre_arriba > 40?  (¿hay hueco arriba?)
│   ├── Sí → arriba
│   └── No → ...
└── No: ¿per_dist <= 120?  (¿el ovni está cerca?)
    ...
```

En cada nodo el árbol elige la pregunta que más "purifica" los grupos, según el índice **Gini** (`1 − Σ pᵢ²`) o la **entropía**.

### Búsqueda de hiperparámetros

No se fija la profundidad a mano. `GridSearchCV` prueba **24 combinaciones** con validación cruzada, entrena con los pesos por peligro y se queda con la de mejor "dirección cercana ponderada por peligro":

```python
REJILLA = {
    "criterion": ["gini", "entropy"],
    "max_depth": [6, 10, 14, 18],
    "min_samples_leaf": [10, 40, 80],
}
```

### Separación honesta de los datos

Dos frames seguidos son casi idénticos. Si se separaran al azar, el árbol "vería" en entrenamiento casi los mismos frames que en prueba y la precisión saldría inflada. Por eso los datos se agrupan en **bloques de 2 segundos de una misma vida** y se separan por bloque (`StratifiedGroupKFold`): 80 % para entrenar y 20 % para probar.

### Métricas

| Métrica | Qué mide |
|---|---|
| Exactitud | % de frames con la misma dirección que el jugador |
| Exactitud balanceada | Igual, pero cada dirección pesa lo mismo |
| F1 macro | Promedio del F1 de cada dirección |
| Dirección cercana | % donde la IA eligió la misma dirección o una a 45° (ej. "arriba" vs "arr-der") |
| **Acierto en peligro** | Dirección cercana, pero solo en frames donde algo va a pasar a menos de 60 px. **Es la que importa** |

Imitar a una persona frame por frame nunca da 100 %: la misma situación a veces se esquiva por arriba y a veces por abajo. La métrica que importa de verdad es **cuánto sobrevive la IA**, que se muestra en el juego y en el menú.

## 8. Modo auto

En cada frame `decision_auto()`:

1. Construye la muestra con `construir_sample()` (igual que en manual).
2. Calcula las 34 características.
3. Pide al árbol la probabilidad de cada dirección.
4. **Suaviza** las probabilidades con un promedio móvil (`suavizado = 0.5`) para que el personaje no tiemble entre dos direcciones.
5. Regresa la dirección más probable.

No hay reglas escritas a mano: todo lo decide el árbol.

### Panel de la IA (arriba a la derecha)

* **Brújula 3×3**: probabilidad de cada dirección. El recuadro **amarillo** es lo que elige la IA.
* En modo manual también aparece, si ya hay un modelo: el recuadro **cian** eres tú y el amarillo es lo que habría hecho la IA.
* **Camino de la decisión**: las condiciones que revisó el árbol para el frame actual.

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

**En juego**

```text
Flechas / WASD   Moverse
ESC o P          Volver al menú
V                Mostrar/ocultar trayectorias
H                Mostrar hitbox
F                Pantalla completa
```

> Cambio respecto al cascarón: **M ya no borra los datos**. Así puedes jugar varias rondas y acumular. Para borrar está la tecla **R**.

## 10. Gráficas (tecla G)

| Archivo | Qué muestra |
|---|---|
| `arbol_decision.png` | Primeros 3 niveles del árbol |
| `reglas_arbol.txt` | El árbol completo en texto + parámetros elegidos |
| `importancia_caracteristicas.png` | Las 12 características que más usa |
| `matriz_confusion.png` | Aciertos y confusiones entre las 9 direcciones |

## 11. Cómo ejecutar

```powershell
C:\venvs\ia\Scripts\Activate.ps1
cd AGO-DIC\01_EsquivarIA_ArbolDecision
python juego_pygame_esquivar_centro.py
```

1. **M** y juega 2–4 minutos (mínimo 1 000 frames ≈ 22 s, pero más datos = mejor IA).
2. **ESC** para volver al menú y **T** para entrenar (de 5 a 25 s según cuántos datos tengas). En la terminal sale el reporte completo, incluido tu tiempo de reacción estimado.
3. **A** para ver jugar a la IA.
4. **C** para guardar tus datos y **G** para las gráficas.

## 12. Prueba realizada

Como no se puede jugar a mano aquí, se probó con un jugador automático que imita a una persona: mira 22 frames hacia adelante, reacciona tarde el 20 % de las veces y se equivoca al azar el 3 %. Con 6 000 frames de sus datos (versión final):

| Quién juega | Segundos por vida |
|---|---|
| Quedarse quieto | 1.5 |
| Moverse al azar | 1.4 |
| **IA (árbol)** | **20.0** |
| Jugador imitado | 7.7 |

La IA supera al jugador imitado porque no tiene su retraso ni sus errores, y porque las características de espacio libre se parecen a cómo decide ese jugador (ver el aviso de la sección anterior). En la primera versión, sin las correcciones, el árbol lograba 5.9 s y con columnas crudas 4.5 s. Con tus propios datos los números van a cambiar: la IA aprende **tu** estilo.

## 13. Recomendaciones para entrenar

* Juega "bien" y de forma consistente. El árbol copia también los errores.
* No te quedes en las esquinas: la IA aprenderá a quedarse ahí.
* Junta varios minutos de juego; con pocos datos el árbol sale muy simple.
* Si la IA falla en una situación, juega más en manual (los datos se suman) y vuelve a entrenar.
