# Documentación: Reconocimiento facial con embeddings (SFace)

## 1. Descripción

Programa que **reconoce a personas por su cara en tiempo real** con la cámara, en una foto o en un video. Se entrena con un dataset (una carpeta por persona). Si la cara no corresponde a nadie del dataset, muestra "Desconocido".

## 2. Cómo funciona

```text
imagen / cuadro de la cámara
  │
  ├─ 1. DETECTAR   YuNet (CNN)       ¿dónde hay caras? + 5 puntos clave (ojos, nariz, boca)
  ├─ 2. ALINEAR    con los 5 puntos  rota y recorta la cara a 112×112 con los ojos horizontales
  ├─ 3. DESCRIBIR  SFace (CNN)       convierte la cara en un EMBEDDING: 128 números
  └─ 4. DECIDIR    clasificador      ¿de quién es ese embedding?   ← entrenado con TU dataset
                   + similitud       ¿se parece de verdad a alguna foto de esa persona?
```

Los pasos 1 a 3 usan redes **ya entrenadas** que vienen en `modelos/`. El paso 4 se **entrena con el dataset**.

| Modelo | Archivo | Licencia | Qué hace |
|---|---|---|---|
| YuNet | `face_detection_yunet_2023mar.onnx` (230 KB) | MIT | Detecta caras y 5 puntos clave |
| SFace | `face_recognition_sface_2021dec.onnx` (37 MB) | Apache 2.0 | Cara → embedding de 128 números |
| Regresión logística | `modelo_caras.joblib` (se genera) | — | Embedding → persona |

## 3. ¿Qué es un embedding y por qué se usa?

SFace es una red convolucional entrenada con **millones de caras de miles de personas** con un solo objetivo: que dos fotos de la **misma persona** produzcan vectores parecidos, y dos personas **distintas** vectores diferentes, aunque cambien la luz, la cámara, la ropa o el ángulo.

Por eso este enfoque reconoce **la cara** y no las condiciones de la foto.

La primera versión del proyecto usaba MobileNetV2, una red entrenada para reconocer **objetos** (perros, coches, sillas). Con solo 120 fotos tomadas en una misma sesión, aprendía "la imagen de mi cámara" en vez de "mi cara", y no reconocía una foto del mismo usuario tomada otro día. Con SFace las características ya están hechas para distinguir personas.

Para comparar dos caras se usa la **similitud coseno** entre sus embeddings:

```latex
\text{similitud}(a, b) = \frac{a \cdot b}{\|a\|\,\|b\|}
```

Vale 1 si son idénticos y alrededor de 0 si no tienen relación. Para SFace, **0.363** es el umbral recomendado a partir del cual dos caras se consideran de la misma persona. La gráfica `resultados/similitudes.png` lo muestra con tus datos.

## 4. Qué se entrena con el dataset

Un **clasificador de regresión logística** que recibe los 128 números y da la probabilidad de cada persona.

* `class_weight="balanced"`: "Otros" tiene más fotos que cada persona; así no se sesga.
* Es un modelo pequeño: entrena en menos de un segundo, porque SFace ya hizo el trabajo difícil.

Para mostrar un nombre se piden **dos condiciones** (`modelo.py`):

1. El clasificador elige a esa persona con probabilidad **≥ 0.60**.
2. La cara tiene similitud **≥ 0.363** con al menos una foto de esa persona en el dataset.

Si falla cualquiera, o la clase elegida es "Otros", se muestra **"Desconocido"**. La segunda condición es importante: el clasificador **siempre** elige a alguien, incluso con una cara que nunca vio. La similitud comprueba que de verdad se parece.

## 5. El dataset

```text
dataset/
├── Rodrigo/   fotos de Rodrigo
├── Ana/       ...
└── Otros/     caras de muchas personas distintas (LFW)
```

| Cómo armarlo | Comando |
|---|---|
| Capturar con la cámara (~120 fotos) | `python capturar_rostros.py --nombre Ana` |
| Copiar fotos propias (celular, otros días) | Copiarlas a `dataset/<persona>/` |
| Clase "Otros" (400 caras de ~200 personas, dataset público LFW) | `python descargar_lfw.py --otros 400` |
| Probar sin fotos propias (personas de LFW) | `python descargar_lfw.py --personas 50` |

* **"Otros"** le enseña al clasificador cómo son las caras de gente que no conoce. Con una sola persona es indispensable, porque un clasificador necesita al menos 2 clases.
* Con embeddings bastan **20 a 50 fotos por persona**. Lo que más ayuda es la **variedad**: distintos días, luz y ángulos.
* **`dataset_prueba/<persona>/`** (opcional) son fotos que **no** se usan para entrenar, idealmente de otro día. `entrenar.py` las evalúa aparte: es la medición honesta.

## 6. Estructura

```text
03_ReconocimientoFacial/
├── rostros.py              # YuNet + SFace: detectar, alinear, embedding; rutas y umbrales
├── modelo.py               # clasificador + regla de "Desconocido"
├── capturar_rostros.py     # crea el dataset con la cámara
├── descargar_lfw.py        # caras de LFW: clase "Otros" o personas de prueba
├── preparar_dataset.py     # paso 1: fotos → embeddings
├── entrenar.py             # paso 2: entrena y evalúa
├── reconocer.py            # paso 3: cámara, imagen o video
├── modelos/                # YuNet y SFace (+ licencias)
├── requirements.txt
└── README.md
```

Se generan (no se suben a GitHub porque contienen fotos o datos de personas): `dataset/`, `dataset_prueba/`, `dataset_procesado/` (caras alineadas, para revisarlas), `lfw/`, `embeddings*.npz`, `modelo_caras.joblib` y `resultados/`.

## 7. Cómo ejecutar

```powershell
C:\venvs\ia\Scripts\Activate.ps1
cd AGO-DIC\03_ReconocimientoFacial
pip install -r requirements.txt

python capturar_rostros.py --nombre Rodrigo
python descargar_lfw.py --otros 400
python preparar_dataset.py
python entrenar.py
python reconocer.py
```

Opciones de `reconocer.py`:

```powershell
python reconocer.py --imagen foto.jpg      # una foto (mejor que enseñarla con el celular)
python reconocer.py --video clase.mp4
python reconocer.py --cada 5               # identificar cada 5 cuadros (más FPS)
python reconocer.py --similitud 0.45       # más estricto para decir un nombre
```

En la ventana, cada cara muestra el nombre y su similitud (`sim 0.72`). **Q** sale y **S** guarda una captura.

### Velocidad

YuNet detecta en todos los cuadros (~10 ms), así el recuadro sigue la cara sin retraso. SFace (~20 ms por cara) y el clasificador corren cada 3 cuadros, o en cuanto aparece o desaparece una cara. Arriba se muestran los FPS y los milisegundos de cada parte.

## 8. Resultados que genera `entrenar.py`

| Archivo | Contenido |
|---|---|
| `resultados/reporte.txt`, `matriz_confusion.png` | Validación cruzada en 5 partes con `dataset/` |
| `resultados/prueba_real/` | Evaluación con `dataset_prueba/`, foto por foto, con probabilidad y similitud |
| `resultados/embeddings_2d.png` | Los embeddings reducidos a 2D con PCA: cada punto es una cara y las de la misma persona forman un grupo |
| `resultados/similitudes.png` | Similitud entre fotos de la misma persona contra personas distintas, con el umbral 0.363 |

Si todas las fotos de una persona son de la misma sesión, la validación cruzada sale optimista; la prueba real no.

## 9. Prueba realizada

Con una muestra del dataset real (18 capturas de Rodrigo y 20 caras de "Otros" para entrenar):

| Prueba | Resultado |
|---|---|
| 7 capturas de Rodrigo no usadas al entrenar | 7/7 "Rodrigo" (similitud 0.50 a 0.85) |
| 5 personas de LFW que el modelo nunca vio | 5/5 "Desconocido" (similitud 0.17 a 0.30) |

Las capturas de prueba eran de la misma sesión. Falta probar con fotos de otro día en `dataset_prueba/`.

## 10. Limitaciones

* Caras muy de perfil, tapadas o muy pequeñas pueden no detectarse o dar baja similitud.
* Una foto enseñada con el celular a la cámara pierde calidad (reflejos, desenfoque). Para probar con fotos es mejor `--imagen`.
* Dos personas muy parecidas (por ejemplo, gemelos) pueden confundirse.
