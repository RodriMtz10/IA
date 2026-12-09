# Documentación: Reconocimiento de desastres naturales en tiempo real

## 1. Descripción

Programa que **identifica en tiempo real qué tipo de desastre natural aparece en un escenario**: incendio, inundación, desastre terrestre, infraestructura dañada o ningún desastre. Funciona con la cámara, con un video, con una imagen o **con lo que se ve en la pantalla**, por ejemplo un video de noticias reproduciéndose en el navegador.

Usa una red neuronal convolucional (MobileNetV2) adaptada con **transfer learning y fine-tuning** a un dataset público de imágenes de desastres.

## 2. Dataset

[Luwayy/disaster-images-dataset](https://huggingface.co/Luwayy/disaster-images-dataset) en Hugging Face (licencia MIT). Ya viene dividido en `train/`, `val/` y `test/` y se descarga sin cuenta.

| Carpeta original | Clase del proyecto |
|---|---|
| `Fire_Disaster` | Incendio |
| `Water_Disaster` | Inundación |
| `Land_Disaster` | Desastre terrestre |
| `Damaged_Infrastructure` | Infraestructura dañada |
| `Non_Damage` | Sin desastre |
| `Human_Damage` | *Excluida*: son personas heridas, no un tipo de desastre |

`descargar_dataset.py` descarga solo esas carpetas. Después vuelve a guardar cada imagen como JPEG RGB de máximo 320 px: el entrenamiento es más rápido y se descartan los archivos dañados. Las clases se cambian en `config.py`.

> Si el profesor les dio otro dataset, colócalo como `dataset/train/<clase>/`, `dataset/val/<clase>/` y `dataset/test/<clase>/`, y ajusta `CLASES` y `NOMBRES` en `config.py`.

## 3. Estructura

```text
04_DesastresNaturales/
├── config.py               # rutas, clases y nombres
├── transferencia.py        # MobileNetV2, entrenamiento en 2 fases, gráficas
├── descargar_dataset.py    # paso 1: descarga y ordena el dataset
├── entrenar.py             # paso 2: entrena y evalúa
├── detectar.py             # paso 3: detección en tiempo real
├── requirements.txt
└── README.md
```

## 4. Modelo: transfer learning + fine-tuning

```text
imagen 224×224
  → aumento de datos (volteo, rotación, zoom, desplazamiento,
     color, brillo, desenfoque, ruido)                    solo al entrenar
  → normalización a [-1, 1]
  → MobileNetV2 preentrenada en ImageNet                   1280 características
  → Dropout 30 %
  → Dense softmax (5 clases)
```

| Fase | Qué se entrena | Tasa de aprendizaje |
|---|---|---|
| 1. Extracción de características | Solo la capa nueva | 0.001 |
| 2. **Fine-tuning** | Últimas 40 capas de MobileNetV2 + capa nueva | 0.00001 |

* **¿Por qué transfer learning?** MobileNetV2 ya sabe reconocer fuego, agua, escombros, cielo y edificios porque los vio en ImageNet. Solo hay que enseñarle a agruparlos en nuestras 5 clases. Con unas miles de fotos se logra lo que desde cero requeriría cientos de miles.
* **¿Por qué MobileNetV2?** Es ligera (3.5 millones de parámetros), así que clasifica varios cuadros por segundo incluso sin GPU, que es lo que pide el "tiempo real".
* **Pesos por clase** compensan que unas clases tengan más fotos que otras.
* **EarlyStopping** detiene el entrenamiento si la validación deja de mejorar.
* La evaluación final se hace con **`test/`**, imágenes que el modelo nunca vio.

## 5. Tiempo real

`detectar.py` toma cada cuadro, lo reduce a 224×224 y lo clasifica:

* **Suavizado entre cuadros**: `p_mostrada = 0.8 · p_anterior + 0.2 · p_nueva`. Sin esto la etiqueta brincaría entre clases en cada cuadro.
* **Umbral de confianza**: si la clase más probable no llega al 45 %, muestra "No estoy seguro".
* **Panel**: la clase principal en grande y barras con las 3 más probables.

Fuentes de video:

```powershell
python detectar.py                    # cámara
python detectar.py --video noticia.mp4
python detectar.py --pantalla         # captura la pantalla
python detectar.py --imagen foto.jpg
```

Para la demostración, `--pantalla` es lo más práctico. Pon un video de un incendio o una inundación en el navegador y deja la ventana del detector a un lado. **Q** sale y **S** guarda una captura.

## 6. Cómo ejecutar

```powershell
C:\venvs\ia\Scripts\Activate.ps1
cd AGO-DIC\04_DesastresNaturales
pip install -r requirements.txt

python descargar_dataset.py
python entrenar.py              # en CPU puede tardar; prueba primero con --tam 160
python detectar.py --pantalla
```

## 7. Resultados que genera

| Archivo | Contenido |
|---|---|
| `resultados/curvas_entrenamiento.png` | Exactitud y pérdida por época, con la marca del inicio del fine-tuning |
| `resultados/matriz_confusion.png` | Confusiones entre clases en `test/` |
| `resultados/reporte.txt` | Precisión, recall y F1 por clase |

## 8. Limitaciones

* El modelo clasifica **la escena completa**: no dibuja recuadros donde está el fuego o el agua.
* "Desastre terrestre" y "Infraestructura dañada" se parecen (escombros, tierra), así que es normal que se confundan entre sí. La matriz de confusión lo muestra.
* TensorFlow en Windows entrena con el **CPU**. Con `--tam 160` y menos épocas (`--epocas1 5 --epocas2 5`) el entrenamiento es mucho más corto.
* Se probaron en el entorno de desarrollo la descarga y el ordenado del dataset (con datos simulados) y el panel en video, imagen y pantalla. El entrenamiento con Keras no se pudo ejecutar ahí; la primera vez revisa la salida de `entrenar.py`.
