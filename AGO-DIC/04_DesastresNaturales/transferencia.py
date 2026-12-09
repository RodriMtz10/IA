"""Transfer learning con MobileNetV2: construir, entrenar en dos fases, evaluar y graficar.

Se usa igual en el proyecto de caras y en el de desastres naturales.

Idea general
------------
MobileNetV2 ya fue entrenada con ImageNet (1.2 millones de fotos, 1000 clases):
sus capas convolucionales ya saben detectar bordes, texturas, formas y objetos.
En lugar de entrenar una CNN desde cero, se reutilizan esas capas y solo se
entrena una capa final nueva para nuestras clases.

1. Fase 1 (extracción de características): la base congelada, se entrena
   solo la capa de salida. Rápido y estable.
2. Fase 2 (fine-tuning): se descongelan las últimas capas de la base y se
   reentrenan con una tasa de aprendizaje muy baja, para adaptarlas a
   nuestras imágenes sin "olvidar" lo que ya sabían.
"""
import json
from pathlib import Path

import numpy as np

EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp"}


# ==============================
# DATOS
# ==============================

def contar_imagenes(carpeta, clases):
    """Cantidad de imágenes por clase dentro de carpeta/<clase>/."""
    carpeta = Path(carpeta)
    return {
        c: sum(1 for f in (carpeta / c).iterdir() if f.suffix.lower() in EXTENSIONES)
        for c in clases
        if (carpeta / c).is_dir()
    }


def pesos_por_clase(conteo, clases):
    """Peso inversamente proporcional a la cantidad de imágenes de cada clase."""
    total = sum(conteo.values())
    return {i: total / (len(clases) * max(conteo.get(c, 0), 1)) for i, c in enumerate(clases)}


def cargar_carpeta(carpeta, tam, lote, clases=None, validacion=None, semilla=42, mezclar=True):
    """Lee carpeta/<clase>/*.jpg con keras.utils.image_dataset_from_directory.

    Con `validacion` (p. ej. 0.2) regresa (entrenamiento, validación).
    """
    import keras

    parametros = dict(
        labels="inferred",
        label_mode="categorical",
        class_names=clases,
        image_size=(tam, tam),
        batch_size=lote,
        seed=semilla,
    )
    if validacion:
        return keras.utils.image_dataset_from_directory(
            str(carpeta), validation_split=validacion, subset="both", shuffle=True, **parametros
        )
    return keras.utils.image_dataset_from_directory(str(carpeta), shuffle=mezclar, **parametros)


def acelerar(dataset):
    """Prepara el siguiente lote mientras la red procesa el actual."""
    import tensorflow as tf
    return dataset.prefetch(tf.data.AUTOTUNE)


# ==============================
# MODELO
# ==============================

def construir_modelo(num_clases, tam, abandono=0.3, nombre="modelo"):
    """MobileNetV2 (ImageNet) + capa de salida nueva.

    Regresa (modelo, base). La base se regresa aparte para poder
    descongelarla en la fase 2.
    """
    import keras
    from keras import layers

    entradas = keras.Input(shape=(tam, tam, 3), name="imagen")

    # Aumento de datos: solo actúa al entrenar (en predicción no hace nada).
    # Genera variaciones de cada foto para que la red no memorice detalles
    # que no importan: la luz del cuarto, el color de la cámara, el enfoque.
    x = layers.RandomFlip("horizontal")(entradas)
    x = layers.RandomRotation(0.08)(x)
    x = layers.RandomZoom(0.15)(x)
    x = layers.RandomTranslation(0.08, 0.08)(x)
    x = layers.RandomColorJitter(            # luz y color distintos
        value_range=(0, 255), brightness_factor=0.3, contrast_factor=0.3,
        saturation_factor=(0.3, 0.7), hue_factor=0.05,
    )(x)
    x = layers.RandomGaussianBlur(            # fotos desenfocadas o movidas
        factor=(0.0, 1.0), kernel_size=5, sigma=(0.1, 1.0), value_range=(0, 255)
    )(x)
    x = layers.GaussianNoise(0.05)(x)          # ruido de cámaras de baja calidad

    # Preprocesamiento de MobileNetV2: píxeles de [0, 255] a [-1, 1]
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="normalizar")(x)

    base = keras.applications.MobileNetV2(
        input_shape=(tam, tam, 3), include_top=False, weights="imagenet", pooling="avg"
    )
    base.trainable = False

    # training=False: las capas BatchNormalization de la base siempre se
    # quedan en modo inferencia, también durante el fine-tuning.
    x = base(x, training=False)
    x = layers.Dropout(abandono)(x)
    salidas = layers.Dense(num_clases, activation="softmax", name="clases")(x)

    return keras.Model(entradas, salidas, name=nombre), base


def entrenar_dos_fases(modelo, base, entrenamiento, validacion, epocas_fase1=8, epocas_fase2=8,
                       capas_a_descongelar=40, pesos_clase=None):
    """Fase 1 con la base congelada y fase 2 de fine-tuning. Regresa el historial combinado."""
    import keras
    from keras import layers

    def parada_temprana():
        return keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

    # ---- Fase 1: solo la capa nueva ----
    modelo.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    print(f"\n=== Fase 1: base congelada ({epocas_fase1} épocas máx.) ===")
    h1 = modelo.fit(entrenamiento, validation_data=validacion, epochs=epocas_fase1,
                    class_weight=pesos_clase, callbacks=[parada_temprana()])

    # ---- Fase 2: fine-tuning de las últimas capas de la base ----
    base.trainable = True
    for capa in base.layers[:-capas_a_descongelar]:
        capa.trainable = False
    for capa in base.layers[-capas_a_descongelar:]:
        # BatchNormalization se queda congelada (recomendación de Keras)
        capa.trainable = not isinstance(capa, layers.BatchNormalization)

    # Hay que volver a compilar después de cambiar `trainable`
    modelo.compile(
        optimizer=keras.optimizers.Adam(1e-5),   # tasa muy baja: ajustes finos
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    inicio = len(h1.epoch)
    print(f"\n=== Fase 2: fine-tuning de las últimas {capas_a_descongelar} capas ===")
    h2 = modelo.fit(entrenamiento, validation_data=validacion, epochs=inicio + epocas_fase2,
                    initial_epoch=inicio, class_weight=pesos_clase, callbacks=[parada_temprana()])

    historial = {k: list(h1.history.get(k, [])) + list(h2.history.get(k, [])) for k in h1.history}
    historial["inicio_fine_tuning"] = inicio
    return historial


# ==============================
# EVALUACIÓN Y GRÁFICAS
# ==============================

def evaluar(modelo, dataset, clases, carpeta_salida):
    """Matriz de confusión y reporte por clase, en una sola pasada por el dataset."""
    from sklearn.metrics import classification_report, confusion_matrix

    reales, predichas = [], []
    for imagenes, etiquetas in dataset:
        probabilidades = modelo.predict_on_batch(imagenes)
        reales.extend(np.argmax(np.asarray(etiquetas), axis=1))
        predichas.extend(np.argmax(np.asarray(probabilidades), axis=1))

    reales = np.array(reales)
    predichas = np.array(predichas)
    indices = list(range(len(clases)))
    reporte = classification_report(reales, predichas, labels=indices, target_names=clases, zero_division=0)
    exactitud = float(np.mean(reales == predichas))

    carpeta_salida = Path(carpeta_salida)
    carpeta_salida.mkdir(exist_ok=True)
    (carpeta_salida / "reporte.txt").write_text(
        f"Exactitud: {exactitud:.3f}\n\n{reporte}", encoding="utf-8"
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    matriz = confusion_matrix(reales, predichas, labels=indices)
    lado = max(6, 0.7 * len(clases) + 3)
    fig, ax = plt.subplots(figsize=(lado, lado * 0.85))
    ConfusionMatrixDisplay(matriz, display_labels=clases).plot(
        ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45
    )
    ax.set_title(f"Matriz de confusión (exactitud {exactitud:.1%})")
    fig.savefig(carpeta_salida / "matriz_confusion.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    print(f"\nExactitud: {exactitud:.3f}\n{reporte}")
    return exactitud


def graficar_historial(historial, carpeta_salida):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    carpeta_salida = Path(carpeta_salida)
    carpeta_salida.mkdir(exist_ok=True)
    corte = historial.get("inicio_fine_tuning")
    epocas = range(1, len(historial["loss"]) + 1)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, clave, titulo in ((a1, "accuracy", "Exactitud"), (a2, "loss", "Pérdida")):
        ax.plot(epocas, historial[clave], label="entrenamiento")
        ax.plot(epocas, historial[f"val_{clave}"], label="validación")
        if corte:
            ax.axvline(corte + 0.5, color="gray", linestyle="--")
            ax.text(corte + 0.6, ax.get_ylim()[1], " fine-tuning", va="top", color="gray")
        ax.set_title(titulo)
        ax.set_xlabel("Época")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.savefig(carpeta_salida / "curvas_entrenamiento.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


# ==============================
# GUARDAR / CARGAR
# ==============================

def guardar(modelo, clases, tam, ruta_modelo, ruta_info, nombres_mostrar=None):
    modelo.save(str(ruta_modelo))
    Path(ruta_info).write_text(json.dumps({
        "clases": clases,
        "nombres": nombres_mostrar or {c: c for c in clases},
        "tam": tam,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def cargar(ruta_modelo, ruta_info):
    import keras

    if not Path(ruta_modelo).exists():
        raise SystemExit(f"No existe {Path(ruta_modelo).name}. Primero ejecuta: python entrenar.py")
    info = json.loads(Path(ruta_info).read_text(encoding="utf-8"))
    return keras.models.load_model(str(ruta_modelo)), info


def sin_acentos(texto):
    """cv2.putText solo dibuja ASCII: 'Inundación' -> 'Inundacion'."""
    import unicodedata
    return unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode("ascii")


def crear_predictor(modelo, tam):
    """Función de predicción rápida para tiempo real.

    `modelo.predict_on_batch()` tiene mucha sobrecarga con lotes pequeños y,
    cada vez que cambia el tamaño del lote (1 cara, 2 caras...), TensorFlow
    vuelve a compilar. Aquí se compila UNA vez una función que acepta
    cualquier número de imágenes.
    """
    import tensorflow as tf

    @tf.function(input_signature=[tf.TensorSpec([None, tam, tam, 3], tf.float32)])
    def _predecir(lote):
        return modelo(lote, training=False)

    def predecir(lote):
        return _predecir(tf.convert_to_tensor(lote, dtype=tf.float32)).numpy()

    predecir(np.zeros((1, tam, tam, 3), dtype="float32"))   # compila al inicio, no a media demo
    return predecir


def preparar_para_red(imagen_bgr, tam):
    """Imagen de OpenCV (BGR) -> lote de 1 en RGB, 0-255, del tamaño de la red."""
    import cv2
    rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (tam, tam), interpolation=cv2.INTER_AREA)
    return rgb.astype("float32")
